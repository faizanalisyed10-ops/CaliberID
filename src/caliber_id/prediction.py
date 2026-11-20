"""Schema-checked local inference with explicit closed-set/OOD limitations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from caliber_id.dataset import DatasetError
from caliber_id.features import FeatureConfig, RecordingFeatures, extract_wav_features
from caliber_id.model_io import validate_model
from caliber_id.training import TrainedModel


@dataclass(frozen=True)
class Prediction:
    caliber: str
    classes: tuple[str, ...]
    class_probabilities: dict[str, float] | None
    probability_kind: str | None
    out_of_training_range: tuple[str, ...]
    warnings: tuple[str, ...]


def predict_features(
    model: TrainedModel, result: RecordingFeatures, *, probabilities: bool = False
) -> Prediction:
    validate_model(model)
    meta = model.metadata
    if (
        result.schema_version != meta["feature_schema"]
        or list(result.feature_names) != meta["feature_names"]
        or result.sample_rate != meta["sample_rate"]
        or asdict(result.config) != meta["feature_config"]
        or result.apply_filter != meta["apply_filter"]
        or result.normalized != meta["normalized"]
    ):
        raise DatasetError(
            "Prediction features/configuration/sample rate do not match training."
        )
    X = result.as_array()
    if result.features["accepted_tick_count"] < 1 or np.isinf(X).any():
        raise DatasetError(
            "Prediction requires reliable tick features; invalid/silent audio cannot be imputed into a prediction."
        )
    predicted = str(model.pipeline.predict(X)[0])
    outside = []
    for name, value, limits in zip(
        result.feature_names, X[0], meta["training_feature_ranges"], strict=True
    ):
        if np.isfinite(value) and (
            limits is None or value < limits[0] or value > limits[1]
        ):
            outside.append(name)
    warnings = [
        *result.warnings,
        "Closed-set candidate only: unknown calibers can receive known labels. No validated OOD rejection or authentication guarantee exists.",
    ]
    if outside:
        warnings.append(
            f"{len(outside)} features fall outside observed training ranges; this is an uncalibrated distribution-shift warning."
        )
    missing = np.isnan(X[0]) & np.array(
        [limits is not None for limits in meta["training_feature_ranges"]]
    )
    if missing.any():
        warnings.append(
            "Some previously observed features are missing and were imputed from training statistics."
        )
    scores, kind = None, None
    if probabilities:
        if meta["algorithm"] == "random_forest":
            values = model.pipeline.predict_proba(X)[0]
            scores = {
                str(label): float(value)
                for label, value in zip(model.pipeline.classes_, values, strict=True)
            }
            kind = "uncalibrated_random_forest_probability_estimates"
            warnings.append(
                "Forest probability estimates are uncalibrated; they are not probabilities of authenticity or validated confidence."
            )
        else:
            warnings.append(
                "SVC probability output is disabled; no watch-group-calibrated probability model was fitted."
            )
    return Prediction(
        predicted, tuple(meta["classes"]), scores, kind, tuple(outside), tuple(warnings)
    )


def predict_wav(
    model: TrainedModel, path: str | Path, *, probabilities: bool = False
) -> Prediction:
    validate_model(model)
    meta = model.metadata
    result = extract_wav_features(
        path,
        config=FeatureConfig(**meta["feature_config"]),
        apply_filter=meta["apply_filter"],
        normalize=meta["normalized"],
    )
    return predict_features(model, result, probabilities=probabilities)
