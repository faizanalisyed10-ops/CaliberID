"""Bounded local WAV ingestion and heuristic mechanical-watch tick analysis.

Each detected tick or tock represents one vibration, not a complete oscillation.
All timestamps are seconds relative to the start of the recording. No model is
loaded and no recording is transmitted or modified by these functions.
"""

from __future__ import annotations

import io
import math
import os
import stat
import struct
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
from numpy.typing import ArrayLike, NDArray
from scipy import signal
from scipy.ndimage import uniform_filter1d

if TYPE_CHECKING:
    from matplotlib.figure import Figure


class AudioValidationError(ValueError):
    """An audio input or processing parameter violates the supported contract."""


@dataclass(frozen=True)
class AudioLimits:
    """Resource limits checked before decoding; samples count all channels."""

    max_file_bytes: int = 64 * 1024 * 1024
    max_duration_seconds: float = 60.0
    min_sample_rate: int = 8_000
    max_sample_rate: int = 96_000
    max_decoded_samples: int = 6_000_000

    def __post_init__(self) -> None:
        for value in (
            self.max_file_bytes,
            self.min_sample_rate,
            self.max_sample_rate,
            self.max_decoded_samples,
        ):
            if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
                raise AudioValidationError("Audio limits must be positive integers.")
        if (
            not math.isfinite(self.max_duration_seconds)
            or self.max_duration_seconds <= 0
            or self.min_sample_rate > self.max_sample_rate
        ):
            raise AudioValidationError("Invalid duration or sample-rate limits.")


DEFAULT_LIMITS = AudioLimits()


@dataclass(frozen=True)
class AudioRecording:
    """Decoded mono samples, original sample rate, and original channel count."""

    samples: NDArray[np.float64]
    sample_rate: int
    source_channels: int

    @property
    def duration_seconds(self) -> float:
        return self.samples.size / self.sample_rate


@dataclass(frozen=True)
class TickDetection:
    """Observed events and intervals; VPH is withheld when evidence is inadequate.

    Missing events are never inserted into timestamps or the detected count.
    Warnings may describe occasional missing events even for a usable estimate.
    Reliability is a timing heuristic, not a calibrated probability or proof
    that the source is a watch.
    """

    timestamps_seconds: NDArray[np.float64]
    intervals_seconds: NDArray[np.float64]
    estimated_vph: float | None
    warnings: tuple[str, ...]

    @property
    def reliable(self) -> bool:
        return self.estimated_vph is not None


def _wav_data_bytes(payload: bytes) -> int:
    """Reject incomplete RIFF chunks before libsndfile can silently shorten them."""
    if (
        len(payload) < 12
        or payload[:4] != b"RIFF"
        or payload[8:12] != b"WAVE"
        or struct.unpack_from("<I", payload, 4)[0] + 8 != len(payload)
    ):
        raise AudioValidationError("Expected a complete little-endian RIFF/WAVE file.")
    offset = 12
    data_sizes = []
    while offset < len(payload):
        if offset + 8 > len(payload):
            raise AudioValidationError("Truncated WAV chunk header.")
        name = payload[offset : offset + 4]
        size = struct.unpack_from("<I", payload, offset + 4)[0]
        offset += 8 + size + size % 2
        if offset > len(payload):
            raise AudioValidationError("Truncated WAV chunk data.")
        if name == b"data":
            data_sizes.append(size)
    if len(data_sizes) != 1 or data_sizes[0] == 0:
        raise AudioValidationError("WAV must contain exactly one nonempty data chunk.")
    return data_sizes[0]


def load_wav(
    path: str | Path, *, limits: AudioLimits = DEFAULT_LIMITS
) -> AudioRecording:
    """Load a regular local .wav file as mono without trusting its extension.

    Only uncompressed PCM and floating-point RIFF/WAVE are supported. Symlinks
    and junction paths are rejected. A bounded snapshot of the opened file is
    validated and decoded, preventing a later path replacement from changing
    the decoded content. This is local ingestion, not a hostile-file sandbox.
    Floating-point samples must be finite and within [-1, 1].
    """
    source = Path(path).absolute()
    if str(source).startswith(("\\\\", "//")):
        raise AudioValidationError(
            "Network paths are unsupported; use a local WAV file."
        )
    if source.suffix.lower() != ".wav":
        raise AudioValidationError("Only .wav recordings are supported.")
    try:
        for component in (source, *source.parents):
            if component.is_symlink() or component.is_junction():
                raise AudioValidationError(
                    "Symlink and junction inputs are unsupported."
                )
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(source, flags), "rb") as handle:
            metadata = os.fstat(handle.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                raise AudioValidationError("Recording must be a regular file.")
            if not 0 < metadata.st_size <= limits.max_file_bytes:
                raise AudioValidationError(
                    "Recording exceeds the file-size limit or is empty."
                )
            payload = handle.read(limits.max_file_bytes + 1)
        if len(payload) > limits.max_file_bytes:
            raise AudioValidationError("Recording exceeds the file-size limit.")
        data_bytes = _wav_data_bytes(payload)
        with sf.SoundFile(io.BytesIO(payload)) as recording:
            widths = {
                "PCM_U8": 1,
                "PCM_16": 2,
                "PCM_24": 3,
                "PCM_32": 4,
                "FLOAT": 4,
                "DOUBLE": 8,
            }
            if (
                recording.format not in {"WAV", "WAVEX"}
                or recording.subtype not in widths
            ):
                raise AudioValidationError(
                    "Only uncompressed PCM/float WAV is supported."
                )
            rate, channels, frames = (
                recording.samplerate,
                recording.channels,
                recording.frames,
            )
            if not limits.min_sample_rate <= rate <= limits.max_sample_rate:
                raise AudioValidationError(
                    "Sample rate is outside the supported range."
                )
            if channels not in (1, 2):
                raise AudioValidationError(
                    "Only mono and stereo recordings are supported."
                )
            if frames <= 0 or frames / rate > limits.max_duration_seconds:
                raise AudioValidationError(
                    "Recording is empty or exceeds the duration limit."
                )
            if frames * channels > limits.max_decoded_samples:
                raise AudioValidationError(
                    "Recording exceeds the decoded-sample limit."
                )
            if data_bytes != frames * channels * widths[recording.subtype]:
                raise AudioValidationError(
                    "WAV sample data is incomplete or inconsistent."
                )
            decoded = recording.read(frames=frames, dtype="float32", always_2d=True)
            if decoded.shape != (frames, channels):
                raise AudioValidationError("WAV could not be decoded completely.")
        if not np.isfinite(decoded).all() or np.max(np.abs(decoded)) > 1.0:
            raise AudioValidationError(
                "WAV contains nonfinite or out-of-range samples."
            )
        mono = decoded.mean(axis=1, dtype=np.float64)
        return AudioRecording(mono, rate, channels)
    except (OSError, RuntimeError) as error:
        raise AudioValidationError(
            "Recording could not be opened or decoded."
        ) from error


def _samples(samples: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(samples)
    if (
        values.ndim != 1
        or not 0 < values.size <= DEFAULT_LIMITS.max_decoded_samples
        or values.dtype.kind not in "fiu"
    ):
        raise AudioValidationError(
            "Expected a bounded, nonempty, real mono sample array."
        )
    values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 1e6:
        raise AudioValidationError(
            "Samples must be finite and have reasonable amplitudes."
        )
    return values


def _sample_rate(sample_rate: int) -> None:
    if (
        not isinstance(sample_rate, Integral)
        or isinstance(sample_rate, bool)
        or not DEFAULT_LIMITS.min_sample_rate
        <= sample_rate
        <= DEFAULT_LIMITS.max_sample_rate
    ):
        raise AudioValidationError(
            "Sample rate must be an integer from 8000 to 96000 Hz."
        )


def normalize_amplitude(
    samples: ArrayLike, *, target_peak: float = 0.95
) -> NDArray[np.float64]:
    """Return a peak-normalized copy; silence stays silent. This is not denoising."""
    values = _samples(samples)
    if not math.isfinite(target_peak) or not 0 < target_peak <= 1:
        raise AudioValidationError("Target peak must be in (0, 1].")
    peak = float(np.max(np.abs(values)))
    return values.copy() if peak == 0 else values * (target_peak / peak)


def filter_noise(
    samples: ArrayLike,
    sample_rate: int,
    *,
    low_hz: float = 300.0,
    high_hz: float = 3000.0,
) -> NDArray[np.float64]:
    """Apply an optional fourth-order zero-phase Butterworth bandpass.

    This attenuates rumble and out-of-band noise, not all interference. Cutoffs
    must lie below Nyquist; very short inputs cannot support padded filtering.
    """
    values = _samples(samples)
    _sample_rate(sample_rate)
    if not (
        math.isfinite(low_hz)
        and math.isfinite(high_hz)
        and 0 < low_hz < high_hz < sample_rate / 2
    ):
        raise AudioValidationError(
            "Bandpass cutoffs must satisfy 0 < low < high < Nyquist."
        )
    sos = signal.butter(
        4, (low_hz, high_hz), btype="bandpass", fs=sample_rate, output="sos"
    )
    try:
        filtered = signal.sosfiltfilt(sos, values)
    except ValueError as error:
        raise AudioValidationError(
            "Recording is too short for bandpass filtering."
        ) from error
    return _samples(filtered)


def detect_ticks(
    samples: ArrayLike,
    sample_rate: int,
    *,
    min_vph: float = 14_400,
    max_vph: float = 43_200,
) -> TickDetection:
    """Detect transient peaks and estimate VPH without snapping to known calibers.

    A 3 ms RMS envelope uses a median/MAD noise threshold and a refractory
    distance of 90% of the shortest allowed beat interval. This merges nearby
    echoes/subimpacts. Up to four-period gaps may support an estimate, provided
    at least 60% of intervals are single periods and 85% fit the timing grid.
    Median timing deviation must be at most 4% of a period. Eight events
    spanning at least 1.5 seconds are required. Irregular or
    ambiguous evidence returns no VPH. Consistently absent alternating beats
    cannot be distinguished from a genuinely slower source by this heuristic.
    """
    values = _samples(samples)
    _sample_rate(sample_rate)
    if not (
        math.isfinite(min_vph)
        and math.isfinite(max_vph)
        and 3600 <= min_vph < max_vph <= 72_000
    ):
        raise AudioValidationError(
            "VPH bounds must satisfy 3600 <= min < max <= 72000."
        )
    centered = values - np.median(values)
    window = max(1, round(0.003 * sample_rate))
    envelope = np.sqrt(np.maximum(uniform_filter1d(centered**2, size=window), 0))
    floor = float(np.median(envelope))
    spread = 1.4826 * float(np.median(np.abs(envelope - floor)))
    threshold = max(floor + 6 * spread, floor * 3, float(envelope.max()) * 0.08, 1e-8)
    peaks, _ = signal.find_peaks(
        envelope,
        height=threshold,
        prominence=max(4 * spread, threshold * 0.4),
        distance=max(1, round(0.9 * 3600 / max_vph * sample_rate)),
    )
    times = peaks.astype(np.float64) / sample_rate
    intervals = np.diff(times)
    warnings: list[str] = []
    if times.size < 8 or times[-1] - times[0] < 1.5:
        warnings.append(
            "Insufficient distinct ticks: need at least 8 spanning 1.5 seconds."
        )
        return TickDetection(times, intervals, None, tuple(warnings))
    period = float(np.median(intervals))
    multiples = np.clip(np.rint(intervals / period), 1, 4)
    fits = np.abs(intervals / multiples - period) <= 0.12 * period
    if np.any(fits):
        period = float(np.median(intervals[fits] / multiples[fits]))
    fits = np.abs(intervals / multiples - period) <= 0.12 * period
    singles = fits & (multiples == 1)
    vph = 3600 / period
    coverage = times.size / (1 + (times[-1] - times[0]) / period)
    deviation = float(np.median(np.abs(intervals / multiples - period))) / period
    if (
        fits.mean() < 0.85
        or singles.mean() < 0.6
        or coverage < 0.7
        or deviation > 0.04
        or not min_vph <= vph <= max_vph
    ):
        warnings.append("Irregular tick timing or unsupported rate; VPH is unreliable.")
        vph = None
    if np.any(fits & (multiples > 1)):
        warnings.append(
            "Possible missed ticks; observed timestamps were not filled in."
        )
    if np.max(np.abs(values)) >= 0.999:
        warnings.append("Samples reach full scale; clipping may affect detection.")
    return TickDetection(times, intervals, vph, tuple(warnings))


def plot_waveform(
    samples: ArrayLike, sample_rate: int, detection: TickDetection | None = None
) -> Figure:
    """Create a local figure with an amplitude-preserving overview and tick markers.

    Does not show or save it; the caller owns the figure lifecycle. Min/max bins
    bound the plot size without losing narrow transients in long recordings.
    """
    from matplotlib import pyplot as plt

    values = _samples(samples)
    _sample_rate(sample_rate)
    block = max(1, math.ceil(values.size / 10_000))
    starts = np.arange(0, values.size, block)
    times = np.repeat(starts / sample_rate, 2)
    extremes = np.column_stack(
        (np.minimum.reduceat(values, starts), np.maximum.reduceat(values, starts))
    ).ravel()
    figure, axes = plt.subplots()
    axes.plot(times, extremes, linewidth=0.6, label="Waveform")
    if detection is not None and detection.timestamps_seconds.size:
        axes.vlines(
            detection.timestamps_seconds,
            values.min(),
            values.max(),
            color="tab:red",
            alpha=0.4,
            label="Detected ticks",
        )
    axes.set(xlabel="Time (s)", ylabel="Amplitude", title="Local watch recording")
    axes.legend()
    figure.tight_layout()
    return figure
