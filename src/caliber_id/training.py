"""Reproducible supervised fitting with a frozen physical-watch holdout."""

from __future__ import annotations

import importlib.metadata
import math
import os
import platform
import subprocess
import uuid
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from caliber_id.audio import _sample_rate
from caliber_id.dataset import (
    DatasetError,
    FeatureDataset,
    digest,
    feature_names,
    json_bytes,
)
from caliber_id.features import SCHEMA_VERSION


@dataclass
class TrainedModel:
    pipeline: Pipeline
    metadata: dict


def environment() -> dict:
    names = ("numpy", "scipy", "librosa", "soundfile", "scikit-learn", "skops")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": {name: importlib.metadata.version(name) for name in names},
    }


def extractor_hash() -> str:
    root = Path(__file__).parent
    return digest(
        (root / "audio.py").read_bytes() + (root / "features.py").read_bytes()
    )


def _validate_dataset(data: FeatureDataset) -> None:
    _sample_rate(data.sample_rate)
    n = len(data.records)
    if (
        not 1 <= n <= 2000
        or data.X.shape != (n, len(data.names))
        or data.names != feature_names(data.config)
    ):
        raise DatasetError(
            "Dataset matrix/dimensions do not match the Phase 3 feature schema."
        )
    if data.X.dtype.kind != "f" or np.isinf(data.X).any():
        raise DatasetError(
            "Feature matrix must be floating point with finite values or NaN."
        )
    if len(data.audio_hashes) != n or len(set(data.audio_hashes)) != n:
        raise DatasetError(
            "Recording hashes must be present and unique; duplicate recordings are forbidden."
        )
    ids, watches, known_duplicates = set(), {}, {}
    for record in data.records:
        rid, wid = record.recording_id.casefold(), record.watch_id.casefold()
        if not rid or not wid or not record.caliber or rid in ids:
            raise DatasetError(
                "Recording IDs must be unique and identities/labels must be nonempty."
            )
        if wid in watches and watches[wid] != record.caliber:
            raise DatasetError("Contradictory physical-watch labels.")
        group = record.metadata.get("duplicate_group", "").casefold()
        if group and group in known_duplicates and known_duplicates[group] != wid:
            raise DatasetError("Known duplicate groups cannot cross physical watches.")
        known_duplicates[group] = wid
        ids.add(rid)
        watches[wid] = record.caliber
    accepted = data.X[:, data.names.index("accepted_tick_count")]
    if not np.isfinite(accepted).all() or np.any(accepted < 1):
        raise DatasetError(
            "Every recording must have reliable tick features; no silent exclusions."
        )


def validate_split(
    data: FeatureDataset,
    train: np.ndarray,
    test: np.ndarray,
    *,
    universe: np.ndarray | None = None,
) -> None:
    """Reject partial partitions, row overlap, watch leakage, and missing classes."""
    n = len(data.records)
    for indices in (train, test):
        if (
            indices.ndim != 1
            or indices.dtype.kind not in "iu"
            or not indices.size
            or np.any(indices < 0)
            or np.any(indices >= n)
            or len(set(indices)) != len(indices)
        ):
            raise DatasetError(
                "Split indices must be unique, nonempty, valid integer arrays."
            )
    expected = set(range(n)) if universe is None else set(universe)
    groups = np.array([r.watch_id.casefold() for r in data.records])
    if set(train) & set(test) or set(train) | set(test) != expected:
        raise DatasetError("Splits must partition the declared recordings exactly.")
    if set(groups[train]) & set(groups[test]):
        raise DatasetError(
            "Watch-level leakage: a physical watch occurs on both sides."
        )
    if set(data.y[train]) != set(data.y) or set(data.y[test]) != set(data.y):
        raise DatasetError(
            "Every training and evaluation partition must cover all calibers."
        )


def make_split(
    data: FeatureDataset, *, seed: int = 42, test_fraction: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    _validate_dataset(data)
    if (
        type(seed) is not int
        or not 0 <= seed < 2**32
        or not math.isfinite(test_fraction)
        or not 0 < test_fraction <= 0.5
    ):
        raise DatasetError("Use a uint32 seed and a test fraction in (0, 0.5].")
    if len(set(data.y)) < 2:
        raise DatasetError("Supervised evaluation needs at least two calibers.")
    rng = np.random.default_rng(seed)
    test_watches = set()
    for label in sorted(set(data.y)):
        watches = np.array(
            sorted({r.watch_id.casefold() for r in data.records if r.caliber == label})
        )
        holdout = max(1, math.ceil(len(watches) * test_fraction))
        if len(watches) - holdout < 2:
            raise DatasetError(
                f"Caliber {label!r} needs at least three independent watches and two remaining training watches; collect more watches or reduce holdout size."
            )
        test_watches.update(rng.permutation(watches)[:holdout])
    test = np.array(
        [
            i
            for i, r in enumerate(data.records)
            if r.watch_id.casefold() in test_watches
        ],
        dtype=int,
    )
    train = np.array(
        [i for i in range(len(data.records)) if i not in set(test)], dtype=int
    )
    validate_split(data, train, test)
    return train, test


def group_folds(
    data: FeatureDataset, train: np.ndarray, n_splits: int | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """StratifiedGroupKFold on unique watch units, mapped back to recordings."""
    watches = sorted({data.records[i].watch_id.casefold() for i in train})
    mapping = {r.watch_id.casefold(): r.caliber for r in data.records}
    labels = np.array([mapping[w] for w in watches])
    feasible = min(Counter(labels).values())
    folds = min(3, feasible) if n_splits is None else n_splits
    if type(folds) is not int or not 2 <= folds <= min(feasible, 5):
        raise DatasetError(
            "Group CV needs 2–5 folds with at least one independent watch per caliber per fold."
        )
    result = []
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=False)
    for a, b in splitter.split(np.zeros((len(watches), 1)), labels, groups=watches):
        fitting, validation = {watches[i] for i in a}, {watches[i] for i in b}
        left = np.array(
            [i for i in train if data.records[i].watch_id.casefold() in fitting],
            dtype=int,
        )
        right = np.array(
            [i for i in train if data.records[i].watch_id.casefold() in validation],
            dtype=int,
        )
        validate_split(data, left, right, universe=train)
        result.append((left, right))
    return result


def build_pipeline(algorithm: str, seed: int = 42) -> Pipeline:
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if algorithm == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        )
        return Pipeline([("imputer", imputer), ("classifier", classifier)])
    if algorithm == "svm":
        return Pipeline(
            [
                ("imputer", imputer),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        C=1.0,
                        kernel="rbf",
                        gamma="scale",
                        class_weight="balanced",
                        random_state=seed,
                        cache_size=128,
                        max_iter=100_000,
                    ),
                ),
            ]
        )
    raise DatasetError("Algorithm must be random_forest or svm.")


def _fit(pipeline: Pipeline, X: np.ndarray, y: np.ndarray) -> None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(X, y)
    except ConvergenceWarning as error:
        raise DatasetError(
            "Classifier failed to converge within its fitting budget; no successful model was produced."
        ) from error


def metric_report(
    data: FeatureDataset, train: np.ndarray, test: np.ndarray, predicted: np.ndarray
) -> dict:
    labels = sorted(set(data.y))
    majority = sorted(
        Counter(data.y[train]).items(), key=lambda pair: (-pair[1], pair[0])
    )[0][0]
    baseline = np.full(test.size, majority)
    return {
        "unit": "recording",
        "accuracy": float(accuracy_score(data.y[test], predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(data.y[test], predicted)),
        "classification_report": classification_report(
            data.y[test], predicted, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            data.y[test], predicted, labels=labels
        ).tolist(),
        "labels": labels,
        "majority_class_baseline": {
            "class_selected_from_training": majority,
            "accuracy": float(accuracy_score(data.y[test], baseline)),
            "balanced_accuracy": float(balanced_accuracy_score(data.y[test], baseline)),
        },
        "train_recordings": int(train.size),
        "test_recordings": int(test.size),
        "train_unique_watches": len(
            {data.records[i].watch_id.casefold() for i in train}
        ),
        "test_unique_watches": len({data.records[i].watch_id.casefold() for i in test}),
        "train_class_recordings": dict(sorted(Counter(data.y[train]).items())),
        "test_class_recordings": dict(sorted(Counter(data.y[test]).items())),
        "train_class_watches": {
            label: len(
                {
                    data.records[i].watch_id.casefold()
                    for i in train
                    if data.y[i] == label
                }
            )
            for label in labels
        },
        "test_class_watches": {
            label: len(
                {
                    data.records[i].watch_id.casefold()
                    for i in test
                    if data.y[i] == label
                }
            )
            for label in labels
        },
        "data_kind": data.data_kind,
        "limitations": "Few independent watches give unstable estimates. Metrics weight recordings; repeated recordings are correlated. Known-caliber evaluation cannot establish unseen-caliber recognition or authentication. Synthetic data tests functionality only.",
    }


def write_json(path: Path, value: object) -> None:
    with path.open("xb") as handle:
        handle.write(json_bytes(value))


def _new_directory(path: str | Path) -> Path:
    path = Path(path).absolute()
    if str(path).startswith(("\\\\", "//")) or any(
        p.is_symlink() or p.is_junction() for p in (path, *path.parents)
    ):
        raise DatasetError("Run directories must be local and must not traverse links.")
    try:
        path.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        raise DatasetError(
            "Use a new writable run directory; existing runs cannot be overwritten."
        ) from error
    return path


def _source_record() -> dict:
    root = Path(__file__).parent
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {
        "revision": revision,
        "dirty": dirty,
        "package_sha256": {
            p.name: digest(p.read_bytes()) for p in sorted(root.glob("*.py"))
        },
    }


def train_model(
    data: FeatureDataset,
    run_dir: str | Path,
    *,
    algorithm: str = "random_forest",
    seed: int = 42,
    test_fraction: float = 0.25,
    cv_folds: int | None = None,
) -> TrainedModel:
    """Persist split/config before fitting; CV uses development watches only.

    No test score is computed here. Hyperparameters are fixed in advance and
    no automatic selection is made between algorithms. Final fit uses only the
    development partition, leaving holdout watches untouched for evaluation.
    """
    train, test = make_split(data, seed=seed, test_fraction=test_fraction)
    folds = group_folds(data, train, cv_folds)
    pipeline = build_pipeline(algorithm, seed)
    directory = _new_directory(run_dir)
    assignments = [
        {
            "recording_id": r.recording_id,
            "watch_id": r.watch_id.casefold(),
            "caliber": r.caliber,
            "partition": "train" if i in set(train) else "test",
            "audio_sha256": data.audio_hashes[i],
            "metadata": r.metadata,
        }
        for i, r in enumerate(data.records)
    ]
    split = {
        "method": "per-caliber physical-watch holdout",
        "seed": seed,
        "test_fraction": test_fraction,
        "recordings": assignments,
        "cv": [
            {
                "train": [data.records[i].recording_id for i in a],
                "validation": [data.records[i].recording_id for i in b],
            }
            for a, b in folds
        ],
    }
    metadata = {
        "format_version": 1,
        "run_id": uuid.uuid4().hex,
        "created_utc": datetime.now(UTC).isoformat(),
        "algorithm": algorithm,
        "seed": seed,
        "hyperparameters": pipeline.named_steps["classifier"].get_params(deep=False),
        "feature_schema": SCHEMA_VERSION,
        "feature_names": data.names,
        "feature_config": asdict(data.config),
        "sample_rate": data.sample_rate,
        "apply_filter": data.apply_filter,
        "normalized": data.normalized,
        "dataset_fingerprint": data.fingerprint,
        "manifest_sha256": data.manifest_hash,
        "data_kind": data.data_kind,
        "split": split,
        "environment": environment(),
        "source": _source_record(),
        "extractor_sha256": extractor_hash(),
        "classes": sorted(set(data.y)),
    }
    write_json(directory / "split.json", split)
    write_json(directory / "configuration.json", metadata)
    # Snapshot package code so an uncommitted workspace remains reproducible.
    snapshot = directory / "source"
    snapshot.mkdir()
    for source in Path(__file__).parent.glob("*.py"):
        (snapshot / source.name).write_bytes(source.read_bytes())
    try:
        reports = []
        for a, b in folds:
            fold_pipeline = build_pipeline(algorithm, seed)
            _fit(fold_pipeline, data.X[a], data.y[a])
            reports.append(metric_report(data, a, b, fold_pipeline.predict(data.X[b])))
        write_json(
            directory / "cross_validation.json",
            {
                "purpose": "development CV only; not final holdout performance",
                "method": "StratifiedGroupKFold on independent watches",
                "folds": reports,
                "accuracy_mean": float(np.mean([r["accuracy"] for r in reports])),
                "accuracy_std": float(np.std([r["accuracy"] for r in reports])),
            },
        )
        _fit(pipeline, data.X[train], data.y[train])
        metadata["training_feature_ranges"] = [
            [float(np.min(v)), float(np.max(v))]
            if (v := column[np.isfinite(column)]).size
            else None
            for column in data.X[train].T
        ]
        model = TrainedModel(pipeline, metadata)
        from caliber_id.model_io import save_model

        save_model(model, directory)
        write_json(
            directory / "complete.json",
            {"status": "complete", "run_id": metadata["run_id"]},
        )
        return model
    except Exception as error:
        write_json(
            directory / "failed.json",
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


def evaluate_model(
    model: TrainedModel, data: FeatureDataset, *, evaluation_dir: str | Path
) -> dict:
    """Evaluate only the exact frozen holdout and write a new audit record."""
    from caliber_id.model_io import validate_model

    validate_model(model)
    _validate_dataset(data)
    meta = model.metadata
    if (
        data.fingerprint != meta["dataset_fingerprint"]
        or list(data.names) != list(meta["feature_names"])
        or data.sample_rate != meta["sample_rate"]
        or asdict(data.config) != meta["feature_config"]
        or data.apply_filter != meta["apply_filter"]
        or data.normalized != meta["normalized"]
    ):
        raise DatasetError(
            "Evaluation dataset, audio content, or extraction schema differs from the frozen run."
        )
    assignments = meta["split"]["recordings"]
    if [r.recording_id for r in data.records] != [
        r["recording_id"] for r in assignments
    ]:
        raise DatasetError("Evaluation recording order differs from the saved split.")
    train = np.array(
        [i for i, r in enumerate(assignments) if r["partition"] == "train"], dtype=int
    )
    test = np.array(
        [i for i, r in enumerate(assignments) if r["partition"] == "test"], dtype=int
    )
    validate_split(data, train, test)
    directory = _new_directory(evaluation_dir)
    report = metric_report(data, train, test, model.pipeline.predict(data.X[test]))
    report.update(
        purpose="frozen physical-watch holdout",
        evaluation_id=uuid.uuid4().hex,
        created_utc=datetime.now(UTC).isoformat(),
        run_id=meta["run_id"],
        dataset_fingerprint=data.fingerprint,
        test_recording_ids=[data.records[i].recording_id for i in test],
        warning="Every reuse of this holdout is another test evaluation; if results guide development, obtain a fresh holdout.",
    )
    write_json(directory / "evaluation.json", report)
    return report
