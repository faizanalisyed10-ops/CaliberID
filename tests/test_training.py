"""Synthetic functionality tests only; no real-world caliber performance claims."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from caliber_id.cli import main
from caliber_id.dataset import (
    DatasetError,
    FeatureDataset,
    ManifestRecord,
    digest,
    feature_names,
    load_dataset,
    read_manifest,
)
from caliber_id.features import FeatureConfig, extract_wav_features
from caliber_id.model_io import load_model
from caliber_id.prediction import predict_features, predict_wav
from caliber_id.training import (
    build_pipeline,
    evaluate_model,
    group_folds,
    make_split,
    train_model,
    validate_split,
)


def write_manifest(root: Path, rows: list[dict]) -> Path:
    path = root / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "recording_id",
                "watch_id",
                "caliber",
                "audio_path",
                "microphone",
                "duplicate_group",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def wave(
    path: Path, *, frequency: float = 1000, seed: int = 42, rate: int = 8000
) -> None:
    samples = np.random.default_rng(seed).normal(0, 0.0001, rate * 3)
    t = np.arange(round(0.025 * rate)) / rate
    pulse = 0.5 * np.exp(-t / 0.004) * np.sin(2 * np.pi * frequency * t)
    for time in np.arange(0.2, 2.9, 1 / 6):
        start = round(time * rate)
        samples[start : start + pulse.size] += pulse
    sf.write(path, samples, rate, subtype="FLOAT")


@pytest.fixture(scope="module")
def wav_dataset(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, FeatureDataset]:
    root = tmp_path_factory.mktemp("synthetic_watches")
    rows = []
    for label, frequency in (("SYNTH_A", 1000), ("SYNTH_B", 2500)):
        for watch in range(3):
            for recording in range(2):
                rid = f"{label}_{watch}_{recording}"
                wave(
                    root / f"{rid}.wav",
                    frequency=frequency + watch * 10,
                    seed=watch * 2 + recording,
                )
                rows.append(
                    {
                        "recording_id": rid,
                        "watch_id": f"{label}_watch{watch}",
                        "caliber": label,
                        "audio_path": f"{rid}.wav",
                        "microphone": "synthetic fixture",
                    }
                )
    path = write_manifest(root, rows)
    return path, load_dataset(path, data_kind="synthetic_functionality_only")


@pytest.fixture
def numeric_dataset() -> FeatureDataset:
    config = FeatureConfig()
    names = feature_names(config)
    records = tuple(
        ManifestRecord(
            f"r{i}",
            f"w{i // 2}",
            "SYNTH_A" if i < 8 else "SYNTH_B",
            Path(f"synthetic_{i}.wav"),
        )
        for i in range(16)
    )
    X = np.random.default_rng(42).normal(size=(16, len(names)))
    X[8:] += 2
    X[:, names.index("accepted_tick_count")] = 10
    X[::3, 12] = np.nan
    X[:, 13] = np.nan
    return FeatureDataset(
        records,
        X,
        names,
        8000,
        config,
        tuple(digest(str(i).encode()) for i in range(16)),
        digest(b"synthetic manifest"),
        data_kind="synthetic_functionality_only",
    )


@pytest.fixture(scope="module", params=["random_forest", "svm"])
def trained(
    request: pytest.FixtureRequest,
    wav_dataset: tuple[Path, FeatureDataset],
    tmp_path_factory: pytest.TempPathFactory,
):
    _, data = wav_dataset
    run = tmp_path_factory.mktemp(f"{request.param}_parent") / "run"
    model = train_model(data, run, algorithm=request.param)
    return model, run


def test_manifest_features_and_dimensions(wav_dataset) -> None:
    _, data = wav_dataset
    assert data.X.shape == (12, 93)
    assert len(set(data.groups)) == 6
    assert set(data.y) == {"SYNTH_A", "SYNTH_B"}
    assert len(set(data.audio_hashes)) == 12
    assert data.records[0].metadata["microphone"] == "synthetic fixture"
    assert not any("caliber" in name or "microphone" in name for name in data.names)


def test_watch_split_and_cross_validation(numeric_dataset) -> None:
    data = numeric_dataset
    train, test = make_split(data)
    assert not set(data.groups[train]) & set(data.groups[test])
    assert set(data.y[train]) == set(data.y[test]) == set(data.y)
    for a, b in group_folds(data, train):
        assert not set(data.groups[a]) & set(data.groups[b])
        assert not set(b) & set(test)
        assert set(data.y[a]) == set(data.y[b]) == set(data.y)
    again = make_split(data)
    np.testing.assert_array_equal(train, again[0])
    np.testing.assert_array_equal(test, again[1])


def test_recording_level_and_partial_splits_fail(numeric_dataset) -> None:
    data = numeric_dataset
    with pytest.raises(DatasetError, match="Watch-level leakage"):
        validate_split(data, np.arange(0, 16, 2), np.arange(1, 16, 2))
    train, test = make_split(data)
    with pytest.raises(DatasetError, match="partition"):
        validate_split(data, train[:-1], test)
    with pytest.raises(DatasetError):
        group_folds(data, train, 5)


@pytest.mark.parametrize(
    "fault",
    [
        "single_class",
        "few_watches",
        "duplicate_id",
        "duplicate_audio",
        "contradiction",
        "wrong_schema",
        "infinity",
        "no_ticks",
        "duplicate_group",
    ],
)
def test_inadequate_or_leaking_data_rejected(numeric_dataset, fault: str) -> None:
    data = numeric_dataset
    records = list(data.records)
    X = data.X.copy()
    if fault == "single_class":
        records = [replace(r, caliber="SYNTH_A") for r in records]
    elif fault == "few_watches":
        records = [replace(r, watch_id=f"{r.caliber}_only_watch") for r in records]
    elif fault == "duplicate_id":
        records[1] = replace(records[1], recording_id=records[0].recording_id)
    elif fault == "contradiction":
        records[1] = replace(records[1], caliber="SYNTH_B")
    elif fault == "duplicate_group":
        records[0] = replace(records[0], metadata={"duplicate_group": "same_source"})
        records[2] = replace(records[2], metadata={"duplicate_group": "same_source"})
    elif fault == "duplicate_audio":
        data = replace(data, audio_hashes=(data.audio_hashes[0],) * 16)
    elif fault == "wrong_schema":
        data = replace(data, names=tuple(reversed(data.names)))
    elif fault == "infinity":
        X[0, 10] = np.inf
    elif fault == "no_ticks":
        X[0, data.names.index("accepted_tick_count")] = 0
    with pytest.raises(DatasetError):
        make_split(replace(data, records=tuple(records), X=X))


@pytest.mark.parametrize("algorithm", ["random_forest", "svm"])
def test_missing_features_reproducibility_and_train_only_preprocessing(
    numeric_dataset, tmp_path: Path, algorithm: str
) -> None:
    data = numeric_dataset
    train, test = make_split(data)
    X = data.X.copy()
    X[test, 0] = 1e8  # Holdout extremes must not influence imputation/scaling.
    data = replace(data, X=X)
    first = train_model(data, tmp_path / "first", algorithm=algorithm)
    second = train_model(data, tmp_path / "second", algorithm=algorithm)
    imputer = first.pipeline.named_steps["imputer"]
    assert imputer.statistics_[0] == pytest.approx(np.median(X[train, 0]))
    assert imputer.statistics_[13] == 0  # Explicit sklearn all-missing placeholder.
    assert imputer.transform(X).shape == X.shape
    if algorithm == "svm":
        expected = imputer.transform(X[train]).mean(axis=0)
        np.testing.assert_allclose(first.pipeline.named_steps["scaler"].mean_, expected)
    np.testing.assert_array_equal(first.pipeline.predict(X), second.pipeline.predict(X))
    if algorithm == "random_forest":
        np.testing.assert_array_equal(
            first.pipeline.predict_proba(X), second.pipeline.predict_proba(X)
        )
    else:
        np.testing.assert_array_equal(
            first.pipeline.decision_function(X), second.pipeline.decision_function(X)
        )
    assert first.metadata["split"] == second.metadata["split"]
    assert (tmp_path / "first/split.json").exists()
    assert not (tmp_path / "first/evaluation.json").exists()
    with pytest.raises(DatasetError, match="overwritten"):
        train_model(data, tmp_path / "first", algorithm=algorithm)


def test_training_roundtrip_and_inference(trained, wav_dataset) -> None:
    model, run = trained
    _, data = wav_dataset
    restored = load_model(run, trusted_local=True)
    np.testing.assert_array_equal(
        model.pipeline.predict(data.X), restored.pipeline.predict(data.X)
    )
    assert set(restored.pipeline.predict(data.X)) <= set(data.y)
    result = predict_wav(restored, data.records[0].audio_path, probabilities=True)
    assert result.caliber in set(data.y)
    assert result.classes == tuple(sorted(set(data.y)))
    assert any("Closed-set" in warning for warning in result.warnings)
    if model.metadata["algorithm"] == "random_forest":
        assert set(result.class_probabilities) == set(data.y)
        assert sum(result.class_probabilities.values()) == pytest.approx(1)
        assert "uncalibrated" in result.probability_kind
    else:
        assert result.class_probabilities is None
        assert any("disabled" in warning for warning in result.warnings)


def test_evaluation_metrics_and_frozen_dataset(
    trained, wav_dataset, tmp_path: Path
) -> None:
    model, _ = trained
    _, data = wav_dataset
    report = evaluate_model(model, data, evaluation_dir=tmp_path / "eval")
    assert report["data_kind"] == "synthetic_functionality_only"
    assert report["test_unique_watches"] == 2
    assert report["train_unique_watches"] == 4
    assert np.asarray(report["confusion_matrix"]).shape == (2, 2)
    assert sum(report["test_class_recordings"].values()) == report["test_recordings"]
    assert 0 <= report["accuracy"] <= 1  # Never a performance-quality assertion.
    assert 0 <= report["balanced_accuracy"] <= 1
    for label in report["labels"]:
        assert {"precision", "recall", "f1-score", "support"} <= report[
            "classification_report"
        ][label].keys()
    assert report["majority_class_baseline"]["class_selected_from_training"] in set(
        data.y
    )
    changed = data.X.copy()
    changed[0, 10] += 1
    with pytest.raises(DatasetError, match="frozen"):
        evaluate_model(model, replace(data, X=changed), evaluation_dir=tmp_path / "bad")


def test_schema_invalid_audio_and_distribution_warnings(
    trained, wav_dataset, tmp_path: Path
) -> None:
    model, _ = trained
    _, data = wav_dataset
    result = extract_wav_features(data.records[0].audio_path)
    for bad in (
        replace(result, schema_version="unknown"),
        replace(result, sample_rate=16000),
        replace(result, normalized=True),
    ):
        with pytest.raises(DatasetError, match="match"):
            predict_features(model, bad)
    shifted = dict(result.features)
    shifted["rms__mean"] = 1e6
    assert (
        "rms__mean"
        in predict_features(
            model, replace(result, features=shifted)
        ).out_of_training_range
    )
    silent = tmp_path / "silent.wav"
    sf.write(silent, np.zeros(16000), 8000)
    with pytest.raises(DatasetError, match="reliable"):
        predict_wav(model, silent)


def test_local_trust_and_corrupt_artifacts(
    trained, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import skops.io as sio

    _, run = trained
    with pytest.raises(DatasetError, match="trusted_local"):
        load_model(run)
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "complete.json").write_bytes((run / "complete.json").read_bytes())
    meta = json.loads((run / "model.json").read_bytes())
    (copy / "model.json").write_text(json.dumps(meta))
    (copy / "model.skops").write_bytes(b"not a model")
    with pytest.raises(DatasetError, match="checksum"):
        load_model(copy, trusted_local=True)
    meta["estimator_sha256"] = digest(b"not a model")
    (copy / "model.json").write_text(json.dumps(meta))
    with pytest.raises(DatasetError, match="archive"):
        load_model(copy, trusted_local=True)
    (copy / "model.skops").write_bytes((run / "model.skops").read_bytes())
    meta["estimator_sha256"] = digest((copy / "model.skops").read_bytes())
    (copy / "model.json").write_text(json.dumps(meta))
    monkeypatch.setattr(sio, "get_untrusted_types", lambda **kwargs: ["untrusted.Type"])
    with pytest.raises(DatasetError, match="Unknown"):
        load_model(copy, trusted_local=True)


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate_id",
        "contradiction",
        "duplicate_path",
        "traversal",
        "absolute",
        "missing",
        "url",
        "duplicate_group",
    ],
)
def test_manifest_rejections(tmp_path: Path, fault: str) -> None:
    (tmp_path / "one.wav").touch()
    (tmp_path / "two.wav").touch()
    rows = [
        {
            "recording_id": "r1",
            "watch_id": "w1",
            "caliber": "A",
            "audio_path": "one.wav",
        },
        {
            "recording_id": "r2",
            "watch_id": "w2",
            "caliber": "B",
            "audio_path": "two.wav",
        },
    ]
    if fault == "duplicate_id":
        rows[1]["recording_id"] = "R1"
    if fault == "contradiction":
        rows[1]["watch_id"] = "W1"
    if fault == "duplicate_path":
        rows[1]["audio_path"] = "one.wav"
    if fault == "traversal":
        rows[1]["audio_path"] = "../one.wav"
    if fault == "absolute":
        rows[1]["audio_path"] = str(tmp_path / "one.wav")
    if fault == "missing":
        rows[1]["audio_path"] = "absent.wav"
    if fault == "url":
        rows[1]["audio_path"] = "https://example.com/one.wav"
    if fault == "duplicate_group":
        rows[0]["duplicate_group"] = rows[1]["duplicate_group"] = "shared"
    with pytest.raises(DatasetError):
        read_manifest(write_manifest(tmp_path, rows))


def test_duplicate_decoded_audio_rejected(tmp_path: Path) -> None:
    wave(tmp_path / "one.wav")
    samples, sr = sf.read(tmp_path / "one.wav")
    sf.write(tmp_path / "two.wav", samples, sr, subtype="DOUBLE")
    rows = [
        {
            "recording_id": f"r{i}",
            "watch_id": f"w{i}",
            "caliber": "SYNTH",
            "audio_path": name,
        }
        for i, name in enumerate(("one.wav", "two.wav"))
    ]
    with pytest.raises(DatasetError, match="Duplicate decoded"):
        load_dataset(write_manifest(tmp_path, rows))


@pytest.mark.parametrize(
    "content",
    [
        "",
        "wrong,headers\n1,2\n",
        "recording_id,watch_id,caliber,audio_path\n",
        "recording_id,recording_id,watch_id,caliber,audio_path\n",
    ],
)
def test_invalid_manifest_csv(tmp_path: Path, content: str) -> None:
    path = tmp_path / "manifest.csv"
    path.write_text(content)
    with pytest.raises(DatasetError):
        read_manifest(path)


def test_failed_run_is_recorded(
    numeric_dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import caliber_id.training as training

    def failure(*args, **kwargs):
        raise RuntimeError("synthetic injected failure")

    monkeypatch.setattr(training, "_fit", failure)
    with pytest.raises(RuntimeError):
        train_model(numeric_dataset, tmp_path / "failed")
    assert (tmp_path / "failed/split.json").exists()
    assert (
        json.loads((tmp_path / "failed/failed.json").read_bytes())["status"] == "failed"
    )
    assert not (tmp_path / "failed/complete.json").exists()


def test_cli_all_workflows(
    wav_dataset, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, data = wav_dataset
    assert main(["validate-dataset", str(path), "--synthetic"]) == 0
    assert json.loads(capsys.readouterr().out)["group_cv_folds"] == 2
    run = tmp_path / "cli_run"
    assert (
        main(
            [
                "train",
                str(path),
                "--run-dir",
                str(run),
                "--synthetic",
                "--algorithm",
                "svm",
            ]
        )
        == 0
    )
    assert "development watches only" in capsys.readouterr().out
    assert (
        main(
            [
                "evaluate",
                str(run),
                str(path),
                "--trusted-local",
                "--evaluation-dir",
                str(tmp_path / "eval"),
            ]
        )
        == 0
    )
    assert (
        json.loads(capsys.readouterr().out)["purpose"]
        == "frozen physical-watch holdout"
    )
    assert (
        main(["predict", str(run), str(data.records[0].audio_path), "--trusted-local"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["caliber"] in set(data.y)
    with pytest.raises(SystemExit) as caught:
        main(["predict", str(run), str(data.records[0].audio_path)])
    assert caught.value.code == 2


def test_pipeline_rejects_unknown_algorithm() -> None:
    with pytest.raises(DatasetError):
        build_pipeline("unknown")


@pytest.mark.parametrize("fault", ["schema", "environment", "incomplete"])
def test_stale_or_incomplete_models_fail(trained, tmp_path: Path, fault: str) -> None:
    _, run = trained
    meta = json.loads((run / "model.json").read_bytes())
    if fault == "schema":
        meta["feature_names"][0] = "incompatible"
    elif fault == "environment":
        meta["environment"]["packages"]["numpy"] = "incompatible"
    completed = json.loads((run / "complete.json").read_bytes())
    if fault == "incomplete":
        completed["status"] = "failed"
    (tmp_path / "model.skops").write_bytes((run / "model.skops").read_bytes())
    (tmp_path / "model.json").write_text(json.dumps(meta))
    (tmp_path / "complete.json").write_text(json.dumps(completed))
    with pytest.raises(DatasetError):
        load_model(tmp_path, trusted_local=True)


@pytest.mark.parametrize("fault", ["silent", "invalid", "mixed_rate"])
def test_loader_rejects_unusable_audio(tmp_path: Path, fault: str) -> None:
    wave(tmp_path / "one.wav")
    if fault == "silent":
        sf.write(tmp_path / "two.wav", np.zeros(16000), 8000)
    elif fault == "invalid":
        (tmp_path / "two.wav").write_bytes(b"not WAV")
    else:
        wave(tmp_path / "two.wav", rate=16000)
    rows = [
        {
            "recording_id": str(i),
            "watch_id": str(i),
            "caliber": "SYNTH",
            "audio_path": name,
        }
        for i, name in enumerate(("one.wav", "two.wav"))
    ]
    with pytest.raises(DatasetError):
        load_dataset(write_manifest(tmp_path, rows))


def test_split_with_missing_class_coverage_fails(numeric_dataset) -> None:
    with pytest.raises(DatasetError, match="cover all calibers"):
        validate_split(numeric_dataset, np.arange(8), np.arange(8, 16))
