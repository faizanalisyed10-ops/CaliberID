"""Local command-line adapter for audio analysis."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from caliber_id.audio import (
    AudioValidationError,
    detect_ticks,
    filter_noise,
    load_wav,
    normalize_amplitude,
    plot_waveform,
)


def main(argv: Sequence[str] | None = None) -> int:
    """Analyze one WAV; return 0 for completion or 2 for invalid input.

    Unreliable estimates are successful analyses with explicit warnings.
    Plotting is opt-in and never writes the recording or a figure to disk.
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    if tokens and tokens[0] in {"validate-dataset", "train", "evaluate", "predict"}:
        from caliber_id.ml_cli import main as ml_main

        return ml_main(tokens)
    parser = argparse.ArgumentParser(
        description="Analyze local mechanical-watch WAV ticks.",
        epilog="ML commands: validate-dataset, train, evaluate, predict. Use COMMAND --help for options.",
    )
    parser.add_argument("recording", help="Path to a local mono/stereo .wav file")
    parser.add_argument(
        "--filter", action="store_true", help="Apply a 300–3000 Hz bandpass"
    )
    parser.add_argument(
        "--normalize", action="store_true", help="Peak-normalize to 0.95"
    )
    parser.add_argument(
        "--plot", action="store_true", help="Show a local waveform with tick markers"
    )
    parser.add_argument(
        "--features", action="store_true", help="Extract and display acoustic features"
    )
    parser.add_argument(
        "--tick-before-ms",
        type=float,
        default=10.0,
        help="Feature window before each tick (default: 10 ms)",
    )
    parser.add_argument(
        "--tick-after-ms",
        type=float,
        default=40.0,
        help="Feature window after each tick (default: 40 ms)",
    )
    parser.add_argument(
        "--mfcc-count",
        type=int,
        default=13,
        help="MFCC coefficient count (default: 13)",
    )
    args = parser.parse_args(tokens)
    if args.features:
        return _feature_command(parser, args)
    try:
        recording = load_wav(args.recording)
        samples = recording.samples
        if args.filter:
            samples = filter_noise(samples, recording.sample_rate)
        if args.normalize:
            samples = normalize_amplitude(samples)
        detection = detect_ticks(samples, recording.sample_rate)
    except AudioValidationError as error:
        parser.exit(2, f"Audio error: {error}\n")
    print(f"Recording duration: {recording.duration_seconds:.3f} s")
    print(f"Sample rate: {recording.sample_rate} Hz")
    print(f"Detected ticks: {detection.timestamps_seconds.size}")
    if detection.reliable:
        print(f"Estimated VPH: {detection.estimated_vph:.0f}")
    else:
        print("Warning: VPH estimate is unreliable or unavailable.")
    for warning in detection.warnings:
        print(f"Warning: {warning}")
    if args.plot:
        from matplotlib import pyplot as plt

        figure = plot_waveform(samples, recording.sample_rate, detection)
        try:
            plt.show()
        finally:
            plt.close(figure)
    return 0


def _feature_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Reuse the feature pipeline without processing the recording twice."""
    import math

    from caliber_id.features import FeatureConfig, extract_wav_features, plot_tick

    try:
        config = FeatureConfig(
            before_seconds=args.tick_before_ms / 1000,
            after_seconds=args.tick_after_ms / 1000,
            n_mfcc=args.mfcc_count,
        )
        result = extract_wav_features(
            args.recording,
            config=config,
            apply_filter=args.filter,
            normalize=args.normalize,
        )
    except AudioValidationError as error:
        parser.exit(2, f"Audio error: {error}\n")
    print(f"Feature schema: {result.schema_version}")
    print(f"Sample rate: {result.sample_rate} Hz")
    print(f"Window: {result.segmentation.window_samples} samples")
    print("Acoustic features:")
    for name, value in result.features.items():
        rendered = f"{value:.8g}" if math.isfinite(value) else "unavailable"
        print(f"{name}: {rendered}")
    for warning in result.warnings:
        print(f"Warning: {warning}")
    if args.plot:
        if not result.segmentation.segments:
            print("Warning: No tick segment is available to plot.")
        else:
            from matplotlib import pyplot as plt

            segment = next(
                (s for s in result.segmentation.segments if s.reliable),
                result.segmentation.segments[0],
            )
            figure = plot_tick(segment)
            try:
                plt.show()
            finally:
                plt.close(figure)
    return 0
