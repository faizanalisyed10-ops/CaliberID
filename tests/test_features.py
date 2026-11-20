"""Synthetic signal checks; these establish no real-watch classification claims."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import soundfile as sf

from caliber_id.audio import AudioRecording, AudioValidationError
from caliber_id.cli import main
from caliber_id.features import (
    FeatureConfig,
    aggregate_features,
    extract_recording_features,
    extract_tick_features,
    extract_wav_features,
    frequency_spectrum,
    plot_feature_comparison,
    plot_tick,
    segment_ticks,
    tick_feature_names,
)

RATE = 16_000


def sine(frequency: float, *, rate: int = RATE, duration: float = 0.05) -> np.ndarray:
    time = np.arange(round(rate * duration)) / rate
    return 0.5 * np.sin(2 * np.pi * frequency * time)


def tick_recording(
    *, rate: int = RATE, frequency: float = 2000, missing: bool = False
) -> AudioRecording:
    rng = np.random.default_rng(2026)
    samples = rng.normal(0, 0.0001, rate * 4)
    time = np.arange(round(0.025 * rate)) / rate
    pulse = 0.6 * np.exp(-time / 0.004) * np.sin(2 * np.pi * frequency * time)
    for index, timestamp in enumerate(np.arange(0.25, 3.9, 1 / 6)):
        if missing and index in (3, 8, 14):
            continue
        start = round(timestamp * rate)
        samples[start : start + pulse.size] += pulse
    return AudioRecording(samples, rate, 1)


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
@pytest.mark.parametrize("frequency", [500, 2000])
def test_known_frequency_features(rate: int, frequency: float) -> None:
    values = sine(frequency, rate=rate)
    features = extract_tick_features(values, rate)
    freq, power = frequency_spectrum(values, rate)
    assert power.sum() == pytest.approx(1)
    assert freq[-1] == rate / 2
    assert features["dominant_frequency_hz"] == pytest.approx(
        frequency, abs=rate / (2 * (power.size - 1))
    )
    assert features["spectral_centroid_hz"] == pytest.approx(frequency, abs=2)
    assert features["spectral_bandwidth_hz"] < 20
    assert features["spectral_rolloff_hz"] == pytest.approx(frequency, abs=40)
    assert features["spectral_flatness"] < 0.001
    assert features["rms"] == pytest.approx(0.5 / np.sqrt(2), rel=0.001)
    assert features["zero_crossing_rate"] == pytest.approx(
        2 * frequency / rate, abs=2 / values.size
    )
    assert all(math.isfinite(features[f"mfcc_{i:02d}"]) for i in range(13))


def test_two_frequencies_use_power_weighting() -> None:
    samples = sine(1000) + 0.5 * sine(3000)
    result = extract_tick_features(samples, RATE)
    # Power ratio is 4:1, hence (4*1000 + 3000)/5 = 1400 Hz.
    assert result["spectral_centroid_hz"] == pytest.approx(1400, abs=2)
    assert result["spectral_bandwidth_hz"] == pytest.approx(800, abs=2)
    assert result["spectral_rolloff_hz"] == pytest.approx(3000, abs=40)


def test_flatness_distinguishes_noise_from_tone() -> None:
    noise = np.random.default_rng(9).normal(0, 0.1, 800)
    noisy = extract_tick_features(noise, RATE)
    tonal = extract_tick_features(sine(2000), RATE)
    assert noisy["spectral_flatness"] > 0.2
    assert noisy["spectral_flatness"] > tonal["spectral_flatness"]


def test_gain_preserves_shape_but_changes_rms_and_mfcc_zero() -> None:
    samples = sine(1000)
    first = extract_tick_features(samples, RATE)
    second = extract_tick_features(samples * 0.5, RATE)
    assert second["rms"] == pytest.approx(first["rms"] / 2)
    assert second["spectral_centroid_hz"] == pytest.approx(
        first["spectral_centroid_hz"]
    )
    assert second["mfcc_00"] < first["mfcc_00"]


@pytest.mark.parametrize("n_mfcc", [1, 8, 13, 20])
def test_feature_schema_and_determinism(n_mfcc: int) -> None:
    config = FeatureConfig(n_mfcc=n_mfcc)
    samples = sine(2000)
    before = samples.copy()
    first = extract_tick_features(samples, RATE, config=config)
    second = extract_tick_features(samples, RATE, config=config)
    assert tuple(first) == tick_feature_names(config)
    assert len(first) == 9 + n_mfcc
    np.testing.assert_array_equal(list(first.values()), list(second.values()))
    np.testing.assert_array_equal(samples, before)


def test_silence_has_missing_spectral_measurements() -> None:
    result = extract_tick_features(np.zeros(800), RATE)
    assert result["rms"] == 0
    assert result["zero_crossing_rate"] == 0
    assert math.isnan(result["spectral_centroid_hz"])
    assert math.isnan(result["mfcc_00"])
    assert not frequency_spectrum(np.zeros(800), RATE)[1].any()


def test_envelope_known_attack_and_decay() -> None:
    times = np.arange(800) / RATE - 0.01
    attack = 0.003
    tau = 0.005
    envelope = np.zeros(times.size)
    rising = (times >= 0) & (times <= attack)
    envelope[rising] = times[rising] / attack
    envelope[times > attack] = np.exp(-(times[times > attack] - attack) / tau)
    samples = 0.5 * envelope * np.sin(2 * np.pi * 2000 * times)
    result = extract_tick_features(samples, RATE)
    assert result["envelope_rise_10_90_seconds"] == pytest.approx(
        0.8 * attack, abs=0.0006
    )
    assert result["envelope_decay_90_10_seconds"] == pytest.approx(
        tau * np.log(9), abs=0.0006
    )


def test_unresolved_envelope_is_missing() -> None:
    result = extract_tick_features(sine(2000), RATE)
    assert math.isnan(result["envelope_rise_10_90_seconds"])
    assert math.isnan(result["envelope_decay_90_10_seconds"])


def test_truncated_decay_is_not_extrapolated() -> None:
    time = np.arange(800) / RATE - 0.01
    envelope = np.where(time >= 0, np.exp(-np.maximum(time, 0) / 0.2), 0)
    result = extract_tick_features(envelope * np.sin(2 * np.pi * 2000 * time), RATE)
    assert math.isnan(result["envelope_decay_90_10_seconds"])


def test_segmentation_preserves_alignment_rate_and_samples() -> None:
    values = sine(1000, duration=0.2)
    original = values.copy()
    config = FeatureConfig(before_seconds=0.02, after_seconds=0.03)
    result = segment_ticks(values, RATE, [0.1], config=config)
    assert result.sample_rate == RATE
    assert result.window_samples == 800
    assert result.before_samples == 320
    segment = result.segments[0]
    assert segment.reliable
    assert segment.start_sample == round(0.08 * RATE)
    assert segment.timestamp_seconds == 0.1
    np.testing.assert_array_equal(segment.samples, values[1280:2080])
    segment.samples[:] = 0
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("boundary", ["reject", "pad"])
def test_boundary_windows_are_tracked(boundary: str) -> None:
    samples = sine(1000, duration=0.2)
    result = segment_ticks(
        samples, RATE, [0.001, 0.1, 0.199], config=FeatureConfig(boundary=boundary)
    )
    if boundary == "reject":
        assert len(result.segments) == 1
        assert len(result.rejected) == 2
        assert {r.reason for r in result.rejected} == {"incomplete_window"}
    else:
        assert len(result.segments) == 3
        assert all(s.samples.size == result.window_samples for s in result.segments)
        assert [s.reliable for s in result.segments] == [False, True, False]
        assert result.segments[0].issues == ("padded_window",)
        assert np.all(result.segments[0].samples[:144] == 0)


def test_rejection_reasons_and_unreliable_segments() -> None:
    samples = sine(1000, duration=0.2)
    result = segment_ticks(
        samples, RATE, [-0.1, 0.1, 0.11, 0.3], detection_reliable=False
    )
    assert len(result.rejected) == 2
    assert all(r.reason == "outside_recording" for r in result.rejected)
    assert all(not s.reliable for s in result.segments)
    assert "multiple_ticks_in_window" in result.segments[0].issues
    assert "unreliable_tick_detection" in result.segments[0].issues
    silent = segment_ticks(np.zeros(RATE), RATE, [0.1])
    assert silent.rejected[0].reason == "silent_or_constant_window"


def test_clipped_segments_are_flagged() -> None:
    result = segment_ticks(sine(1000, duration=0.2) * 2, RATE, [0.1])
    assert not result.segments[0].reliable
    assert "full_scale_samples" in result.segments[0].issues


def test_aggregation_matches_manual_population_statistics() -> None:
    segmentation = segment_ticks(sine(1000, duration=0.5), RATE, [0.1, 0.3])
    names = tick_feature_names()
    rows = [dict.fromkeys(names, 2.0), dict.fromkeys(names, 4.0)]
    rows[0]["envelope_rise_10_90_seconds"] = math.nan
    result = aggregate_features(segmentation, rows)
    assert result["rms__mean"] == 3
    assert result["rms__median"] == 3
    assert result["rms__std"] == 1
    assert result["rms__valid_count"] == 2
    assert result["envelope_rise_10_90_seconds__valid_count"] == 1
    assert result["envelope_rise_10_90_seconds__mean"] == 4


def test_unreliable_windows_are_excluded_from_aggregation() -> None:
    segmentation = segment_ticks(
        sine(1000, duration=0.2),
        RATE,
        [0.001, 0.1],
        config=FeatureConfig(boundary="pad"),
    )
    rows = [
        dict.fromkeys(tick_feature_names(), 500.0),
        dict.fromkeys(tick_feature_names(), 2.0),
    ]
    result = aggregate_features(segmentation, rows)
    assert result["rms__mean"] == 2
    assert result["accepted_tick_count"] == 1
    assert result["unreliable_tick_count"] == 1


@pytest.mark.parametrize("missing", [False, True])
def test_complete_pipeline_and_stable_recording_dimensions(missing: bool) -> None:
    recording = tick_recording(missing=missing)
    result = extract_recording_features(recording)
    assert result.detection.reliable
    assert result.features["accepted_tick_count"] > 10
    assert result.features["dominant_frequency_hz__mean"] == pytest.approx(2000, abs=60)
    assert result.as_array().shape == (1, 5 + 4 * (9 + 13))
    assert result.feature_names == tuple(result.features)
    assert result.schema_version == "1.0"
    assert not np.isinf(result.as_array()).any()
    assert len(result.tick_features) == len(result.segmentation.segments)
    if missing:
        assert any("missed" in w for w in result.warnings)


def test_complete_pipeline_is_deterministic_and_non_mutating() -> None:
    recording = tick_recording()
    original = recording.samples.copy()
    first = extract_recording_features(recording, apply_filter=True, normalize=True)
    second = extract_recording_features(recording, apply_filter=True, normalize=True)
    np.testing.assert_array_equal(first.as_array(), second.as_array())
    np.testing.assert_array_equal(recording.samples, original)
    assert first.apply_filter and first.normalized


def test_normalization_does_not_hide_source_clipping() -> None:
    recording = tick_recording()
    scale = np.max(np.abs(recording.samples))
    clipped = AudioRecording(np.clip(recording.samples * 3 / scale, -1, 1), RATE, 1)
    result = extract_recording_features(clipped, normalize=True)
    assert result.features["accepted_tick_count"] == 0
    assert result.features["unreliable_tick_count"] > 0
    assert all(
        "source_full_scale_samples" in s.issues for s in result.segmentation.segments
    )


@pytest.mark.parametrize("kind", ["silence", "noise", "short"])
def test_pipeline_with_no_reliable_ticks(kind: str) -> None:
    samples = {
        "silence": np.zeros(RATE * 2),
        "noise": np.random.default_rng(5).normal(0, 0.05, RATE * 2),
        "short": tick_recording().samples[: RATE // 2],
    }[kind]
    result = extract_recording_features(AudioRecording(samples, RATE, 1))
    assert result.features["accepted_tick_count"] == 0
    assert math.isnan(result.features["rms__mean"])
    assert result.features["rms__valid_count"] == 0
    assert result.as_array().shape == (1, 93)
    assert result.warnings


@pytest.mark.parametrize(
    "samples",
    [
        [],
        [[0.1]],
        [np.nan] * 100,
        [np.inf] * 100,
        [1j] * 100,
        ["bad"] * 100,
        [0.1] * 10,
    ],
)
def test_invalid_samples(samples: object) -> None:
    with pytest.raises(AudioValidationError):
        extract_tick_features(samples, RATE)


@pytest.mark.parametrize(
    "times", [[np.nan], [np.inf], [0.2, 0.1], [0.1, 0.1], [[0.1]], ["bad"]]
)
def test_invalid_timestamps(times: object) -> None:
    with pytest.raises(AudioValidationError):
        segment_ticks(sine(1000), RATE, times)


@pytest.mark.parametrize("rate", [0, 4000, 192000, True, 16000.1])
def test_invalid_sample_rate(rate: int) -> None:
    with pytest.raises(AudioValidationError):
        extract_tick_features(sine(1000), rate)


@pytest.mark.parametrize(
    "settings",
    [
        {"before_seconds": -1},
        {"after_seconds": 0},
        {"after_seconds": 2},
        {"after_seconds": np.nan},
        {"boundary": "truncate"},
        {"n_mfcc": 0},
        {"n_mfcc": 41},
        {"n_mfcc": True},
        {"n_mels": 129},
        {"max_ticks": 1001},
        {"rolloff_fraction": 1},
        {"min_rms": 0},
    ],
)
def test_invalid_configuration(settings: dict[str, object]) -> None:
    with pytest.raises(AudioValidationError):
        FeatureConfig(**settings)


def test_resource_limits_and_empty_timestamp_array() -> None:
    config = FeatureConfig(max_ticks=2)
    with pytest.raises(AudioValidationError, match="bounded"):
        segment_ticks(sine(1000), RATE, [0.1, 0.2, 0.3], config=config)
    with pytest.raises(AudioValidationError, match="budget"):
        segment_ticks(
            np.zeros(96_000),
            96_000,
            np.linspace(0, 0.9, 1000),
            config=FeatureConfig(after_seconds=0.24),
        )
    empty = segment_ticks(sine(1000), RATE, [])
    assert not empty.segments and not empty.rejected


def test_aggregation_schema_mismatch() -> None:
    segmentation = segment_ticks(sine(1000, duration=0.2), RATE, [0.1])
    with pytest.raises(AudioValidationError):
        aggregate_features(segmentation, [])
    with pytest.raises(AudioValidationError):
        aggregate_features(segmentation, [{"wrong": 1.0}])


def test_wav_pipeline_reuses_validation(tmp_path: Path) -> None:
    path = tmp_path / "ticks.wav"
    recording = tick_recording()
    sf.write(path, recording.samples, RATE, subtype="FLOAT")
    result = extract_wav_features(path)
    assert result.features["accepted_tick_count"] > 10
    invalid = tmp_path / "invalid.wav"
    invalid.write_bytes(b"not audio")
    with pytest.raises(AudioValidationError):
        extract_wav_features(invalid)


def test_visualizations_render() -> None:
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    first = extract_recording_features(tick_recording(frequency=1000))
    second = extract_recording_features(tick_recording(frequency=3000))
    figures = [
        plot_tick(first.segmentation.segments[0]),
        plot_feature_comparison({"A": first, "B": second}),
    ]
    try:
        for figure in figures:
            figure.canvas.draw()
        assert len(figures[0].axes) == 4  # waveform, spectrum, STFT, colorbar
        assert figures[0].axes[1].get_xlabel() == "Frequency (Hz)"
        assert len(figures[1].axes[0].containers) == 2
    finally:
        for figure in figures:
            plt.close(figure)


def test_comparison_validation_and_unavailable_annotation() -> None:
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    first = extract_recording_features(AudioRecording(np.zeros(RATE), RATE, 1))
    figure = plot_feature_comparison({"Silent": first})
    try:
        assert figure.axes[0].texts[0].get_text() == "Unavailable"
    finally:
        plt.close(figure)
    for recordings in (
        {},
        {"A": first, "B": replace(first, sample_rate=8000)},
        {"A": first, "B": replace(first, normalized=True)},
    ):
        with pytest.raises(AudioValidationError):
            plot_feature_comparison(recordings)
    with pytest.raises(AudioValidationError):
        plot_feature_comparison({"A": first}, feature="unknown")


def test_feature_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    recording = tick_recording()
    path = tmp_path / "features.wav"
    sf.write(path, recording.samples, RATE, subtype="FLOAT")
    assert (
        main([str(path), "--features", "--filter", "--normalize", "--mfcc-count", "8"])
        == 0
    )
    output = capsys.readouterr().out
    assert "Feature schema: 1.0" in output
    assert "spectral_centroid_hz__mean:" in output
    assert "mfcc_07__mean:" in output
    assert "mfcc_08__mean:" not in output


def test_feature_cli_invalid_window_and_silence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "silent.wav"
    sf.write(path, np.zeros(RATE), RATE)
    assert main([str(path), "--features"]) == 0
    assert "unavailable" in capsys.readouterr().out
    with pytest.raises(SystemExit) as caught:
        main([str(path), "--features", "--tick-after-ms", "0"])
    assert caught.value.code == 2
    assert "Audio error:" in capsys.readouterr().err


def test_feature_cli_plot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    path = tmp_path / "plot.wav"
    recording = tick_recording()
    sf.write(path, recording.samples, RATE, subtype="FLOAT")
    calls = []
    monkeypatch.setattr(plt, "show", lambda: calls.append(True))
    assert main([str(path), "--features", "--plot"]) == 0
    assert calls == [True]
