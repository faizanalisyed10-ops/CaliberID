"""Deterministic synthetic audio tests; no private recordings or ML results."""

from __future__ import annotations

import struct
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import soundfile as sf

from caliber_id.audio import (
    AudioLimits,
    AudioValidationError,
    detect_ticks,
    filter_noise,
    load_wav,
    normalize_amplitude,
    plot_waveform,
)
from caliber_id.cli import main

RATE = 16_000
DURATION = 5.0


def synthesize_ticks(
    vph: float = 21_600,
    *,
    noise: float = 0.001,
    missed: tuple[int, ...] = (),
    duplicates: bool = False,
    sample_rate: int = RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Damped 2 kHz impulses, seeded noise, and known beat onset times."""
    rng = np.random.default_rng(42)
    samples = rng.normal(0, noise, round(DURATION * sample_rate))
    times = np.arange(0.25, DURATION - 0.1, 3600 / vph)
    times = np.delete(times, missed)
    local_time = np.arange(round(0.012 * sample_rate)) / sample_rate
    pulse = 0.7 * np.exp(-local_time / 0.002) * np.cos(2 * np.pi * 2000 * local_time)
    for index, time in enumerate(times):
        start = round(time * sample_rate)
        samples[start : start + pulse.size] += pulse
        if duplicates and index % 4 == 0:
            echo_start = start + round(0.025 * sample_rate)
            samples[echo_start : echo_start + pulse.size] += 0.5 * pulse
    return samples, times


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = RATE) -> Path:
    sf.write(path, samples, sample_rate, subtype="FLOAT")
    return path


@pytest.mark.parametrize("vph", [21_600, 28_800])
@pytest.mark.parametrize("sample_rate", [8_000, 16_000, 44_100, 48_000])
def test_known_tick_rates(tmp_path: Path, vph: int, sample_rate: int) -> None:
    samples, expected = synthesize_ticks(vph, sample_rate=sample_rate)
    recording = load_wav(write_wav(tmp_path / "ticks.wav", samples, sample_rate))
    result = detect_ticks(recording.samples, recording.sample_rate)
    assert recording.duration_seconds == pytest.approx(DURATION)
    assert result.reliable
    assert result.estimated_vph == pytest.approx(vph, rel=0.005)
    assert result.timestamps_seconds.size == expected.size
    np.testing.assert_allclose(result.timestamps_seconds, expected, atol=0.005)
    np.testing.assert_allclose(
        result.intervals_seconds, np.diff(expected), atol=2 / sample_rate
    )


@pytest.mark.parametrize("kind", ["silence", "white_noise", "hum", "dc"])
def test_no_rhythm_does_not_produce_vph(kind: str) -> None:
    times = np.arange(round(RATE * DURATION)) / RATE
    samples = {
        "silence": np.zeros(times.size),
        "white_noise": np.random.default_rng(14).normal(0, 0.05, times.size),
        "hum": 0.3 * np.sin(2 * np.pi * 50 * times),
        "dc": np.full(times.size, 0.2),
    }[kind]
    result = detect_ticks(samples, RATE)
    assert not result.reliable
    assert result.estimated_vph is None
    assert result.warnings


@pytest.mark.parametrize("vph", [21_600, 28_800])
def test_ticks_in_background_noise(vph: int) -> None:
    samples, expected = synthesize_ticks(vph, noise=0.025)
    times = np.arange(samples.size) / RATE
    samples += 0.2 * np.sin(2 * np.pi * 60 * times)
    result = detect_ticks(filter_noise(samples, RATE), RATE)
    assert result.reliable
    assert result.estimated_vph == pytest.approx(vph, rel=0.01)
    assert result.timestamps_seconds.size == expected.size


@pytest.mark.parametrize("vph", [21_600, 28_800])
def test_missing_ticks_preserve_observed_intervals(vph: int) -> None:
    samples, expected = synthesize_ticks(vph, missed=(4, 10, 11, 20))
    result = detect_ticks(samples, RATE)
    assert result.reliable
    assert result.estimated_vph == pytest.approx(vph, rel=0.005)
    assert result.timestamps_seconds.size == expected.size
    assert np.max(result.intervals_seconds) > 2.5 * 3600 / vph
    assert any("missed" in warning for warning in result.warnings)


@pytest.mark.parametrize("vph", [21_600, 28_800])
def test_duplicate_impacts_are_merged(vph: int) -> None:
    samples, expected = synthesize_ticks(vph, duplicates=True)
    result = detect_ticks(samples, RATE)
    assert result.reliable
    assert result.estimated_vph == pytest.approx(vph, rel=0.005)
    assert result.timestamps_seconds.size == expected.size


def test_irregular_impacts_withhold_estimate() -> None:
    rng = np.random.default_rng(123)
    samples = np.zeros(RATE * 5)
    times = np.cumsum(rng.uniform(0.09, 0.31, 22))
    samples[(times[times < 4.9] * RATE).astype(int)] = 0.7
    result = detect_ticks(samples, RATE)
    assert result.timestamps_seconds.size >= 8
    assert result.estimated_vph is None
    assert any("Irregular" in warning for warning in result.warnings)


def test_short_recording_withholds_estimate() -> None:
    samples, _ = synthesize_ticks()
    result = detect_ticks(samples[:RATE], RATE)
    assert not result.reliable
    assert result.warnings


def test_stereo_is_averaged_without_changing_rate(tmp_path: Path) -> None:
    left, _ = synthesize_ticks()
    right = left * 0.3
    recording = load_wav(
        write_wav(tmp_path / "stereo.WAV", np.column_stack((left, right)))
    )
    assert recording.source_channels == 2
    assert recording.sample_rate == RATE
    assert recording.samples.ndim == 1
    np.testing.assert_allclose(recording.samples, (left + right) / 2, atol=1e-7)


def test_antiphase_stereo_fails_conservatively(tmp_path: Path) -> None:
    samples, _ = synthesize_ticks()
    recording = load_wav(
        write_wav(tmp_path / "antiphase.wav", np.column_stack((samples, -samples)))
    )
    assert not detect_ticks(recording.samples, RATE).reliable


@pytest.mark.parametrize(
    "subtype", ["PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"]
)
def test_supported_wav_encodings(tmp_path: Path, subtype: str) -> None:
    path = tmp_path / "encoded.wav"
    samples, _ = synthesize_ticks()
    sf.write(path, samples, RATE, subtype=subtype)
    assert load_wav(path).samples.size == samples.size


@pytest.mark.parametrize("contents", [b"", b"not audio", b"RIFF\x00\x00\x00\x00WAVE"])
def test_invalid_audio_bytes(tmp_path: Path, contents: bytes) -> None:
    path = tmp_path / "invalid.wav"
    path.write_bytes(contents)
    with pytest.raises(AudioValidationError):
        load_wav(path)


def test_wrong_extension_and_missing_input(tmp_path: Path) -> None:
    for path in (
        tmp_path / "missing.wav",
        tmp_path / "recording.mp3",
        tmp_path / "directory.wav",
    ):
        if path.name == "directory.wav":
            path.mkdir()
        with pytest.raises(AudioValidationError):
            load_wav(path)


def test_other_format_disguised_as_wav(tmp_path: Path) -> None:
    path = tmp_path / "disguised.wav"
    sf.write(path, np.zeros(100), RATE, format="FLAC")
    with pytest.raises(AudioValidationError, match="RIFF"):
        load_wav(path)


@pytest.mark.parametrize("repair_riff_size", [False, True])
def test_truncated_file_is_rejected(tmp_path: Path, repair_riff_size: bool) -> None:
    samples, _ = synthesize_ticks()
    path = write_wav(tmp_path / "truncated.wav", samples)
    payload = bytearray(path.read_bytes()[:-200])
    if repair_riff_size:
        struct.pack_into("<I", payload, 4, len(payload) - 8)
    path.write_bytes(payload)
    with pytest.raises(AudioValidationError):
        load_wav(path)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf, 1.5])
def test_invalid_float_audio(tmp_path: Path, bad_value: float) -> None:
    samples = np.zeros(100)
    samples[50] = bad_value
    with pytest.raises(AudioValidationError, match="nonfinite|out-of-range"):
        load_wav(write_wav(tmp_path / "bad_float.wav", samples))


@pytest.mark.parametrize("sample_rate,channels", [(4000, 1), (192000, 1), (16000, 3)])
def test_unsupported_metadata(tmp_path: Path, sample_rate: int, channels: int) -> None:
    path = write_wav(tmp_path / "metadata.wav", np.zeros((100, channels)), sample_rate)
    with pytest.raises(AudioValidationError):
        load_wav(path)


@pytest.mark.parametrize(
    "limits",
    [
        AudioLimits(max_file_bytes=100),
        AudioLimits(max_duration_seconds=0.1),
        AudioLimits(max_decoded_samples=100),
    ],
)
def test_resource_limits_prevent_decoding(
    tmp_path: Path, limits: AudioLimits, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_wav(tmp_path / "limited.wav", np.zeros(RATE))

    def unexpected_decode(*args: object, **kwargs: object) -> None:
        pytest.fail("Oversized inputs must be rejected before allocating decoded audio")

    monkeypatch.setattr(sf.SoundFile, "read", unexpected_decode)
    with pytest.raises(AudioValidationError):
        load_wav(path, limits=limits)


def test_empty_audio_data(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "empty.wav", np.zeros(0))
    with pytest.raises(AudioValidationError):
        load_wav(path)


def test_symlink_input_is_rejected(tmp_path: Path) -> None:
    source = write_wav(tmp_path / "original.wav", np.zeros(100))
    link = tmp_path / "link.wav"
    try:
        link.symlink_to(source)
    except OSError:
        pytest.skip("Creating symlinks requires OS permissions on this host")
    with pytest.raises(AudioValidationError, match="Symlink"):
        load_wav(link)


@pytest.mark.parametrize("link_check", ["is_symlink", "is_junction"])
def test_link_rejection_without_os_privileges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_check: str
) -> None:
    path = tmp_path / "link.wav"
    monkeypatch.setattr(Path, link_check, lambda self: self == path)
    with pytest.raises(AudioValidationError, match="Symlink|junction"):
        load_wav(path)


def test_compressed_wav_rejected(tmp_path: Path) -> None:
    path = tmp_path / "compressed.wav"
    sf.write(path, np.zeros(RATE), RATE, subtype="ULAW")
    with pytest.raises(AudioValidationError, match="uncompressed"):
        load_wav(path)


def test_small_timing_jitter_is_rejected_when_excessive() -> None:
    # Alternating +/-8% periods all fit a loose grid, but are not steady beats.
    times = 0.25 + np.cumsum(np.resize([0.153, 0.180], 27))
    samples = np.zeros(RATE * 5)
    samples[(times * RATE).astype(int)] = 0.7
    assert detect_ticks(samples, RATE).estimated_vph is None


def test_inverted_ticks_and_alternating_levels() -> None:
    samples, times = synthesize_ticks(noise=0)
    for time in times[::2]:
        start = round(time * RATE)
        samples[start : start + round(0.012 * RATE)] *= 0.3
    result = detect_ticks(-samples, RATE)
    assert result.timestamps_seconds.size == times.size
    assert result.estimated_vph == pytest.approx(21_600, rel=0.005)


def test_full_scale_warning() -> None:
    samples, _ = synthesize_ticks(noise=0)
    samples = normalize_amplitude(samples, target_peak=1)
    assert any(
        "full scale" in warning for warning in detect_ticks(samples, RATE).warnings
    )


@pytest.mark.parametrize("samples", [[], [[0.1]], [np.nan], [np.inf], [1j], ["bad"]])
def test_invalid_sample_arrays(samples: object) -> None:
    for operation in (
        normalize_amplitude,
        lambda x: filter_noise(x, RATE),
        lambda x: detect_ticks(x, RATE),
    ):
        with pytest.raises(AudioValidationError):
            operation(samples)


@pytest.mark.parametrize("rate", [0, -1, 16000.5, True, 192000])
def test_invalid_processing_sample_rate(rate: int) -> None:
    with pytest.raises(AudioValidationError):
        detect_ticks(np.zeros(100), rate)
    with pytest.raises(AudioValidationError):
        filter_noise(np.zeros(100), rate)


def test_normalization_is_non_mutating_and_handles_silence() -> None:
    samples = np.array([-0.2, 0.1, 0])
    before = samples.copy()
    normalized = normalize_amplitude(samples)
    assert np.max(np.abs(normalized)) == pytest.approx(0.95)
    np.testing.assert_array_equal(samples, before)
    np.testing.assert_array_equal(normalize_amplitude(np.zeros(100)), np.zeros(100))
    with pytest.raises(AudioValidationError):
        normalize_amplitude(samples, target_peak=0)


def test_filter_attenuates_hum_without_phase_shift() -> None:
    times = np.arange(RATE * 2) / RATE
    hum = np.sin(2 * np.pi * 60 * times)
    tone = np.sin(2 * np.pi * 2000 * times)
    filtered = filter_noise(hum + tone, RATE)
    interior = slice(1000, -1000)
    assert np.std(filtered[interior] - tone[interior]) < 0.01
    assert (
        np.argmax(
            np.correlate(filtered[interior][:1000], tone[interior][:1000], mode="full")
        )
        == 999
    )
    with pytest.raises(AudioValidationError):
        filter_noise(np.zeros(5), RATE)
    with pytest.raises(AudioValidationError):
        filter_noise(tone, RATE, high_hz=RATE / 2)


def test_invalid_detector_parameters() -> None:
    with pytest.raises(AudioValidationError):
        detect_ticks(np.zeros(100), RATE, min_vph=50_000)
    with pytest.raises(AudioValidationError):
        AudioLimits(max_decoded_samples=0)


def test_waveform_has_tick_markers_without_writing_files() -> None:
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    samples, _ = synthesize_ticks()
    result = detect_ticks(samples, RATE)
    figure = plot_waveform(samples, RATE, result)
    try:
        figure.canvas.draw()
        assert figure.axes[0].get_xlabel() == "Time (s)"
        assert len(figure.axes[0].collections) == 1
        assert len(figure.axes[0].lines[0].get_xdata()) <= 20_000
    finally:
        plt.close(figure)


def test_cli_success(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    samples, _ = synthesize_ticks(28_800)
    path = write_wav(tmp_path / "cli.wav", samples)
    assert main([str(path), "--filter", "--normalize"]) == 0
    output = capsys.readouterr().out
    assert "Recording duration: 5.000 s" in output
    assert "Sample rate: 16000 Hz" in output
    assert "Detected ticks:" in output
    assert "Estimated VPH: 28800" in output


def test_cli_silence_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_wav(tmp_path / "silence.wav", np.zeros(RATE * 2))
    assert main([str(path)]) == 0
    assert "unreliable" in capsys.readouterr().out


def test_cli_invalid_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main([str(tmp_path / "missing.wav")])
    assert caught.value.code == 2
    assert "Audio error:" in capsys.readouterr().err


def test_cli_optional_plot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    calls = []
    monkeypatch.setattr(plt, "show", lambda: calls.append(True))
    path = write_wav(tmp_path / "plot.wav", np.zeros(RATE * 2))
    assert main([str(path), "--plot"]) == 0
    assert calls == [True]
