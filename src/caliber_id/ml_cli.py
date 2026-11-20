"""Command-line adapter for local manifest, training, evaluation, and inference."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict

from caliber_id.audio import AudioValidationError
from caliber_id.dataset import DatasetError, json_bytes, load_dataset
from caliber_id.features import FeatureConfig
from caliber_id.model_io import load_model
from caliber_id.prediction import predict_wav
from caliber_id.training import evaluate_model, group_folds, make_split, train_model


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Local supervised CaliberID workflows")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate-dataset", "train"):
        command = commands.add_parser(name)
        command.add_argument("manifest")
        command.add_argument("--audio-root")
        command.add_argument(
            "--synthetic",
            action="store_true",
            help="Mark all scores as synthetic functionality tests only",
        )
        command.add_argument("--filter", action="store_true")
        command.add_argument("--normalize", action="store_true")
        command.add_argument("--tick-before-ms", type=float, default=10)
        command.add_argument("--tick-after-ms", type=float, default=40)
        command.add_argument("--mfcc-count", type=int, default=13)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--test-fraction", type=float, default=0.25)
        command.add_argument("--cv-folds", type=int)
        if name == "train":
            command.add_argument("--run-dir", required=True)
            command.add_argument(
                "--algorithm", choices=["random_forest", "svm"], default="random_forest"
            )
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("run_dir")
    evaluation.add_argument("manifest")
    evaluation.add_argument("--audio-root")
    evaluation.add_argument("--evaluation-dir", required=True)
    evaluation.add_argument("--trusted-local", action="store_true")
    prediction = commands.add_parser("predict")
    prediction.add_argument("run_dir")
    prediction.add_argument("recording")
    prediction.add_argument("--trusted-local", action="store_true")
    prediction.add_argument("--probabilities", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command in {"validate-dataset", "train"}:
            config = FeatureConfig(
                before_seconds=args.tick_before_ms / 1000,
                after_seconds=args.tick_after_ms / 1000,
                n_mfcc=args.mfcc_count,
            )
            data = load_dataset(
                args.manifest,
                audio_root=args.audio_root,
                config=config,
                apply_filter=args.filter,
                normalize=args.normalize,
                data_kind="synthetic_functionality_only"
                if args.synthetic
                else "unverified_recordings",
            )
            if args.command == "validate-dataset":
                train, test = make_split(
                    data, seed=args.seed, test_fraction=args.test_fraction
                )
                folds = group_folds(data, train, args.cv_folds)
                output = {
                    "status": "features and watch-separated evaluation validated",
                    "recordings": len(data.records),
                    "watches": len(set(data.groups)),
                    "class_recordings": dict(Counter(data.y)),
                    "sample_rate": data.sample_rate,
                    "features": len(data.names),
                    "development_watches": len(set(data.groups[train])),
                    "holdout_watches": len(set(data.groups[test])),
                    "group_cv_folds": len(folds),
                    "dataset_fingerprint": data.fingerprint,
                    "data_kind": data.data_kind,
                    "warning": "Near-duplicate absence and true physical identity require provenance review; small datasets cannot establish generalization.",
                }
            else:
                model = train_model(
                    data,
                    args.run_dir,
                    algorithm=args.algorithm,
                    seed=args.seed,
                    test_fraction=args.test_fraction,
                    cv_folds=args.cv_folds,
                )
                output = {
                    "status": "trained on development watches only",
                    "run_id": model.metadata["run_id"],
                    "algorithm": args.algorithm,
                    "data_kind": data.data_kind,
                    "warning": "Development CV is saved separately; no final holdout score has been computed.",
                }
        else:
            model = load_model(args.run_dir, trusted_local=args.trusted_local)
            if args.command == "predict":
                output = asdict(
                    predict_wav(model, args.recording, probabilities=args.probabilities)
                )
            else:
                meta = model.metadata
                data = load_dataset(
                    args.manifest,
                    audio_root=args.audio_root,
                    config=FeatureConfig(**meta["feature_config"]),
                    apply_filter=meta["apply_filter"],
                    normalize=meta["normalized"],
                    data_kind=meta["data_kind"],
                )
                output = evaluate_model(model, data, evaluation_dir=args.evaluation_dir)
    except (DatasetError, AudioValidationError, OSError) as error:
        parser.exit(2, f"ML error: {error}\n")
    print(json_bytes(output).decode("utf-8"))
    return 0
