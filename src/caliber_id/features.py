"""Deterministic, label-independent acoustic fingerprints from local watch audio.

Missing measurements are NaN, never fabricated zeros. Aggregates exclude
unreliable segments. No scaler, imputer, classifier, or dataset split is fitted.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal
from scipy.ndimage import uniform_filter1d

from caliber_id.audio import (
    DEFAULT_LIMITS,
    AudioRecording,
    AudioValidationError,
    TickDetection,
    _sample_rate,
    _samples,
    detect_ticks,
    filter_noise,
    load_wav,
    normalize_amplitude,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

SCHEMA_VERSION = "1.0"
_BASE_NAMES = (
    "dominant_frequency_hz",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_rolloff_hz",
    "spectral_flatness",
    "rms",
    "zero_crossing_rate",
    "envelope_rise_10_90_seconds",
    "envelope_decay_90_10_seconds",
)


@dataclass(frozen=True)
class FeatureConfig:
    """Explicit extraction settings; windows are limited to 5–250 ms total."""

    before_seconds: float = 0.010
    after_seconds: float = 0.040
    boundary: str = "reject"
    n_mfcc: int = 13
    n_mels: int = 40
    rolloff_fraction: float = 0.85
    min_rms: float = 1e-6
    max_ticks: int = 1000

    def __post_init__(self) -> None:
        numeric = (
            self.before_seconds,
            self.after_seconds,
            self.rolloff_fraction,
            self.min_rms,
        )
        if not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in numeric
        ):
            raise AudioValidationError(
                "Feature parameters must be finite real numbers."
            )
        if (
            self.before_seconds < 0
            or self.after_seconds <= 0
            or not 0.005 <= self.before_seconds + self.after_seconds <= 0.250
            or self.boundary not in {"reject", "pad"}
            or not 0 < self.rolloff_fraction < 1
            or self.min_rms <= 0
        ):
            raise AudioValidationError(
                "Invalid feature window, boundary, rolloff, or RMS setting."
            )
        for value in (self.n_mfcc, self.n_mels, self.max_ticks):
            if not isinstance(value, Integral) or isinstance(value, bool):
                raise AudioValidationError(
                    "Feature dimensions and tick limits must be integers."
                )
        if not (1 <= self.n_mfcc <= self.n_mels <= 128 and 1 <= self.max_ticks <= 1000):
            raise AudioValidationError(
                "Require 1 <= MFCCs <= Mel bands <= 128 and 1–1000 ticks."
            )


@dataclass(frozen=True)
class TickSegment:
    """Fixed-size samples and quality metadata; start may be negative if padded."""

    samples: NDArray[np.float64]
    sample_rate: int
    timestamp_seconds: float
    start_sample: int
    reliable: bool
    issues: tuple[str, ...]


@dataclass(frozen=True)
class RejectedTick:
    timestamp_seconds: float
    reason: str


@dataclass(frozen=True)
class TickSegments:
    segments: tuple[TickSegment, ...]
    rejected: tuple[RejectedTick, ...]
    sample_rate: int
    window_samples: int
    before_samples: int


@dataclass(frozen=True)
class RecordingFeatures:
    """Feature rows plus quality/provenance metadata, without identities or labels."""

    sample_rate: int
    config: FeatureConfig
    detection: TickDetection
    segmentation: TickSegments
    tick_features: tuple[dict[str, float], ...]
    features: dict[str, float]
    warnings: tuple[str, ...]
    apply_filter: bool = False
    normalized: bool = False
    schema_version: str = SCHEMA_VERSION

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(self.features)

    def as_array(self) -> NDArray[np.float64]:
        """Return shape (1, n_features); missing values require downstream handling."""
        return np.array([list(self.features.values())], dtype=np.float64)


def tick_feature_names(config: FeatureConfig = FeatureConfig()) -> tuple[str, ...]:
    """Stable column order for a given schema version and MFCC count."""
    return (*_BASE_NAMES, *(f"mfcc_{i:02d}" for i in range(config.n_mfcc)))


def segment_ticks(
    samples: ArrayLike,
    sample_rate: int,
    timestamps_seconds: ArrayLike,
    *,
    config: FeatureConfig = FeatureConfig(),
    detection_reliable: bool = True,
) -> TickSegments:
    """Copy bounded fixed windows, retaining explicit rejections and quality flags.

    Reuse audio.py's package-internal validators. Timestamp arrays must be
    finite, strictly increasing, and bounded in count. Out-of-recording ticks,
    incomplete windows (by default), and near-silence are rejected. Padded,
    overlapping, clipped, and globally unreliable detections are flagged and
    excluded from recording aggregates, but remain available for inspection.
    """
    values = _samples(samples)
    _sample_rate(sample_rate)
    times = np.asarray(timestamps_seconds)
    if (
        times.ndim != 1
        or times.dtype.kind not in "fiu"
        or times.size > config.max_ticks
    ):
        raise AudioValidationError(
            "Expected a bounded one-dimensional tick timestamp array."
        )
    times = times.astype(np.float64)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise AudioValidationError(
            "Tick timestamps must be finite and strictly increasing."
        )
    before = round(config.before_seconds * sample_rate)
    after = round(config.after_seconds * sample_rate)
    size = before + after
    if times.size * size > DEFAULT_LIMITS.max_decoded_samples:
        raise AudioValidationError("Segment windows exceed the total sample budget.")
    segments, rejected = [], []
    for timestamp in times:
        if timestamp < 0 or timestamp >= values.size / sample_rate:
            rejected.append(RejectedTick(float(timestamp), "outside_recording"))
            continue
        center = round(timestamp * sample_rate)
        start, end = center - before, center + after
        incomplete = start < 0 or end > values.size
        if incomplete and config.boundary == "reject":
            rejected.append(RejectedTick(float(timestamp), "incomplete_window"))
            continue
        window = np.zeros(size, dtype=np.float64)
        left, right = max(0, start), min(values.size, end)
        window[left - start : right - start] = values[left:right]
        centered = window - np.mean(window)
        if np.sqrt(np.mean(centered**2)) < config.min_rms:
            rejected.append(RejectedTick(float(timestamp), "silent_or_constant_window"))
            continue
        issues = []
        if incomplete:
            issues.append("padded_window")
        if not detection_reliable:
            issues.append("unreliable_tick_detection")
        neighbors = np.count_nonzero(
            (times >= start / sample_rate) & (times < end / sample_rate)
        )
        if neighbors > 1:
            issues.append("multiple_ticks_in_window")
        if np.max(np.abs(window)) >= 0.999:
            issues.append("full_scale_samples")
        segments.append(
            TickSegment(
                window, sample_rate, float(timestamp), start, not issues, tuple(issues)
            )
        )
    return TickSegments(tuple(segments), tuple(rejected), sample_rate, size, before)


def frequency_spectrum(
    samples: ArrayLike, sample_rate: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return Hz bins and relative power of a DC-centered, Hann-windowed real FFT.

    At least 1024 FFT points, then next power of two; zero-padding interpolates
    bins but does not add physical frequency resolution. Power sums to one
    for nonsilent signals and zero for silence.
    """
    values = _samples(samples)
    _sample_rate(sample_rate)
    if not 32 <= values.size <= round(0.25 * sample_rate):
        raise AudioValidationError("Tick analysis requires 32 samples through 250 ms.")
    n_fft = max(1024, 1 << (values.size - 1).bit_length())
    windowed = (values - np.mean(values)) * signal.windows.hann(values.size, sym=False)
    power = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2
    # One-sided energy: double interior positive frequencies, not DC/Nyquist.
    power[1:-1] *= 2
    total = float(power.sum())
    if total > 0:
        power /= total
    return np.fft.rfftfreq(n_fft, 1 / sample_rate), power


def _envelope_times(
    values: NDArray[np.float64], sample_rate: int
) -> tuple[float, float]:
    """10–90% attack and 90–10% decay of a 0.5 ms RMS envelope.

    Require a quiet leading baseline, 5:1 peak/baseline ratio, resolved
    crossings, and no substantial later re-excitation. No extrapolation.
    """
    envelope = np.sqrt(
        np.maximum(
            uniform_filter1d(values**2, size=max(1, round(0.0005 * sample_rate))), 0
        )
    )
    baseline = float(np.median(envelope[: max(3, round(0.002 * sample_rate))]))
    peak = int(np.argmax(envelope))
    if envelope[peak] <= max(5 * baseline, 1e-10) or peak == 0:
        return math.nan, math.nan
    envelope = np.maximum(envelope - baseline, 0)
    height = envelope[peak]
    rise, decay = math.nan, math.nan
    low_before = np.flatnonzero(envelope[:peak] <= 0.1 * height)
    high_before = np.flatnonzero(envelope[:peak] <= 0.9 * height)
    if low_before.size and high_before.size:
        low, high = int(low_before[-1]), int(high_before[-1])
        if high > low and np.max(envelope[: low + 1]) <= 0.2 * height:
            rise = (high - low) / sample_rate
    high_after = np.flatnonzero(envelope[peak:] <= 0.9 * height)
    low_after = np.flatnonzero(envelope[peak:] <= 0.1 * height)
    if high_after.size and low_after.size:
        high, low = int(high_after[0]), int(low_after[0])
        if low > high and np.max(envelope[peak + low :]) <= 0.2 * height:
            decay = (low - high) / sample_rate
    return rise, decay


def extract_tick_features(
    samples: ArrayLike, sample_rate: int, *, config: FeatureConfig = FeatureConfig()
) -> dict[str, float]:
    """Extract power-weighted spectral moments and one whole-window MFCC vector.

    Spectral descriptors use relative one-sided power, not magnitude weights.
    MFCCs use absolute Hann-windowed FFT power, 40 Slaney-normalized Mel bands
    by default, log10 power in dB, and orthonormal DCT-II. No per-tick amplitude
    normalization is applied. Missing/silent spectral and envelope values are NaN.
    """
    values = _samples(samples)
    frequencies, power = frequency_spectrum(values, sample_rate)
    centered = values - np.mean(values)
    result = dict.fromkeys(tick_feature_names(config), math.nan)
    result["rms"] = float(np.sqrt(np.mean(values**2)))
    result["zero_crossing_rate"] = float(
        np.count_nonzero(np.diff(np.signbit(centered))) / (values.size - 1)
    )
    if np.sqrt(np.mean(centered**2)) < config.min_rms or not power.any():
        return result
    centroid = float(np.dot(frequencies, power))
    result.update(
        dominant_frequency_hz=float(frequencies[np.argmax(power)]),
        spectral_centroid_hz=centroid,
        spectral_bandwidth_hz=float(
            np.sqrt(np.dot((frequencies - centroid) ** 2, power))
        ),
        spectral_rolloff_hz=float(
            frequencies[
                min(
                    np.searchsorted(np.cumsum(power), config.rolloff_fraction),
                    power.size - 1,
                )
            ]
        ),
        spectral_flatness=float(
            np.exp(np.mean(np.log(np.maximum(power, 1e-20)))) / np.mean(power)
        ),
    )
    result["envelope_rise_10_90_seconds"], result["envelope_decay_90_10_seconds"] = (
        _envelope_times(centered, sample_rate)
    )
    import librosa

    n_fft = 2 * (power.size - 1)
    windowed = centered * signal.windows.hann(values.size, sym=False)
    # Retain absolute level for MFCCs; the relative spectrum above is only for moments.
    fft_power = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2 / np.sum(
        signal.windows.hann(values.size, sym=False) ** 2
    )
    mel = librosa.feature.melspectrogram(
        S=fft_power[:, None],
        sr=sample_rate,
        n_fft=n_fft,
        n_mels=config.n_mels,
        fmin=0,
        fmax=sample_rate / 2,
        htk=False,
        norm="slaney",
    )
    log_mel = librosa.power_to_db(mel, ref=1.0, amin=1e-12, top_db=None)
    mfcc = librosa.feature.mfcc(
        S=log_mel, n_mfcc=config.n_mfcc, dct_type=2, norm="ortho", lifter=0
    )[:, 0]
    for index, value in enumerate(mfcc):
        result[f"mfcc_{index:02d}"] = float(value)
    return result


def aggregate_features(
    segmentation: TickSegments,
    tick_features: Sequence[Mapping[str, float]],
    *,
    config: FeatureConfig = FeatureConfig(),
) -> dict[str, float]:
    """Mean, population standard deviation, median, and finite count per feature.

    An empty eligible set returns NaN statistics and zero counts in the same
    schema. Callers must handle missing values explicitly in future ML work.
    """
    if len(tick_features) != len(segmentation.segments):
        raise AudioValidationError("Each retained segment must have one feature row.")
    names = tick_feature_names(config)
    if any(set(row) != set(names) for row in tick_features):
        raise AudioValidationError(
            "Tick feature rows do not match the configured schema."
        )
    eligible = [
        row
        for segment, row in zip(segmentation.segments, tick_features, strict=True)
        if segment.reliable
    ]
    output = {
        "detected_tick_count": float(
            len(segmentation.segments) + len(segmentation.rejected)
        ),
        "segmented_tick_count": float(len(segmentation.segments)),
        "accepted_tick_count": float(len(eligible)),
        "rejected_tick_count": float(len(segmentation.rejected)),
        "unreliable_tick_count": float(len(segmentation.segments) - len(eligible)),
    }
    for name in names:
        values = np.array([row[name] for row in eligible], dtype=np.float64)
        finite = values[np.isfinite(values)]
        for statistic, value in (
            ("mean", float(np.mean(finite)) if finite.size else math.nan),
            ("std", float(np.std(finite, ddof=0)) if finite.size else math.nan),
            ("median", float(np.median(finite)) if finite.size else math.nan),
            ("valid_count", float(finite.size)),
        ):
            output[f"{name}__{statistic}"] = value
    return output


def extract_recording_features(
    recording: AudioRecording,
    *,
    config: FeatureConfig = FeatureConfig(),
    apply_filter: bool = False,
    normalize: bool = False,
) -> RecordingFeatures:
    """Reuse audio preprocessing/detection, then segment, extract, and aggregate.

    No rate resampling or identity/label lookup occurs. Preserve the config,
    sample rate, schema version, and preprocessing flags with any future dataset.
    """
    samples = _samples(recording.samples)
    _sample_rate(recording.sample_rate)
    if apply_filter:
        samples = filter_noise(samples, recording.sample_rate)
    if normalize:
        samples = normalize_amplitude(samples)
    detection = detect_ticks(samples, recording.sample_rate)
    segmentation = segment_ticks(
        samples,
        recording.sample_rate,
        detection.timestamps_seconds,
        config=config,
        detection_reliable=detection.reliable,
    )
    # Filtering or normalization must not conceal full-scale source samples.
    segments = []
    for segment in segmentation.segments:
        start = max(0, segment.start_sample)
        end = min(
            recording.samples.size, segment.start_sample + segmentation.window_samples
        )
        if np.any(np.abs(recording.samples[start:end]) >= 0.999):
            segment = replace(
                segment,
                reliable=False,
                issues=(*segment.issues, "source_full_scale_samples"),
            )
        segments.append(segment)
    segmentation = replace(segmentation, segments=tuple(segments))
    rows = tuple(
        extract_tick_features(segment.samples, segment.sample_rate, config=config)
        for segment in segmentation.segments
    )
    features = aggregate_features(segmentation, rows, config=config)
    warnings = list(detection.warnings)
    if segmentation.rejected:
        warnings.append(
            f"Rejected {len(segmentation.rejected)} tick windows; inspect rejection reasons."
        )
    if features["unreliable_tick_count"]:
        warnings.append("Unreliable tick windows were excluded from aggregation.")
    if not features["accepted_tick_count"]:
        warnings.append(
            "No reliable tick windows; recording feature statistics are unavailable."
        )
    return RecordingFeatures(
        recording.sample_rate,
        config,
        detection,
        segmentation,
        rows,
        features,
        tuple(warnings),
        apply_filter=apply_filter,
        normalized=normalize,
    )


def extract_wav_features(
    path: str | Path,
    *,
    config: FeatureConfig = FeatureConfig(),
    apply_filter: bool = False,
    normalize: bool = False,
) -> RecordingFeatures:
    """Local WAV convenience entry point using the existing secure loader."""
    return extract_recording_features(
        load_wav(path), config=config, apply_filter=apply_filter, normalize=normalize
    )


def plot_tick(segment: TickSegment) -> Figure:
    """Return waveform, power spectrum, and local STFT; caller shows/closes it."""
    from matplotlib import pyplot as plt

    values = _samples(segment.samples)
    frequencies, power = frequency_spectrum(values, segment.sample_rate)
    times = (
        np.arange(values.size) + segment.start_sample
    ) / segment.sample_rate - segment.timestamp_seconds
    figure, axes = plt.subplots(3, 1, figsize=(8, 8), constrained_layout=True)
    axes[0].plot(times * 1000, values)
    axes[0].set(
        xlabel="Time relative to tick (ms)", ylabel="Amplitude", title="Tick waveform"
    )
    axes[1].plot(frequencies, power)
    axes[1].set(xlabel="Frequency (Hz)", ylabel="Relative power", title="Tick spectrum")
    nperseg = min(256, values.size)
    freq, time, stft = signal.stft(
        values - np.mean(values),
        fs=segment.sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        boundary=None,
        padded=False,
    )
    mesh = axes[2].pcolormesh(
        (time + times[0]) * 1000,
        freq,
        10 * np.log10(np.maximum(np.abs(stft) ** 2, 1e-12)),
        shading="auto",
    )
    axes[2].set(
        xlabel="Time relative to tick (ms)",
        ylabel="Frequency (Hz)",
        title="Tick spectrogram",
    )
    figure.colorbar(mesh, ax=axes[2], label="Power (dB, STFT reference)")
    return figure


def plot_feature_comparison(
    recordings: Mapping[str, RecordingFeatures],
    *,
    feature: str = "spectral_centroid_hz",
) -> Figure:
    """Compare one feature's mean/std across 1–20 caller-named recordings.

    Names are display labels only and are not consumed by feature extraction.
    Missing values are annotated rather than drawn as zero. No mixed-unit chart.
    """
    from matplotlib import pyplot as plt

    if not 1 <= len(recordings) <= 20:
        raise AudioValidationError("Compare between 1 and 20 recordings.")
    settings = {
        (
            result.schema_version,
            result.sample_rate,
            result.config,
            result.apply_filter,
            result.normalized,
        )
        for result in recordings.values()
    }
    if len(settings) != 1:
        raise AudioValidationError(
            "Comparisons require the same schema, sample rate, and configuration."
        )
    first = next(iter(recordings.values()))
    if feature not in tick_feature_names(first.config):
        raise AudioValidationError("Unknown tick feature for comparison.")
    figure, axes = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for index, result in enumerate(recordings.values()):
        mean, std = (
            result.features[f"{feature}__mean"],
            result.features[f"{feature}__std"],
        )
        if math.isfinite(mean):
            axes.errorbar(index, mean, yerr=std, fmt="o", capsize=4)
        else:
            axes.text(
                index,
                0.5,
                "Unavailable",
                ha="center",
                transform=axes.get_xaxis_transform(),
            )
    axes.set_xticks(range(len(recordings)), list(recordings))
    axes.set(
        xlabel="Recording",
        ylabel=feature,
        title="Tick feature mean and population standard deviation",
    )
    return figure
