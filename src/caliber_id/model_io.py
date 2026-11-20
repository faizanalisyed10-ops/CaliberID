"""Restricted skops persistence for explicitly trusted local model runs.

No pickle/joblib deserialization and no automatic trust of artifact-supplied types.
Checksums detect accidental changes, not a maliciously replaced artifact pair.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from caliber_id.dataset import (
    DatasetError,
    digest,
    feature_names,
    json_bytes,
    read_local_bytes,
)
from caliber_id.features import SCHEMA_VERSION, FeatureConfig
from caliber_id.training import TrainedModel, environment, extractor_hash

# Required numeric-state serializers for the supported models. Tree state can
# crash native inference if maliciously crafted: explicit local trust remains
# mandatory. Never extend this list from artifact contents.
_REVIEWED_TYPES = ("numpy.dtype", "sklearn.tree._tree.Tree")


def _check_archive(payload: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            infos = archive.infolist()
            if (
                not 1 <= len(infos) <= 30_000
                or sum(i.file_size for i in infos) > 128 * 1024 * 1024
                or len({i.filename for i in infos}) != len(infos)
                or any(i.flag_bits & 1 for i in infos)
            ):
                raise DatasetError(
                    "Model archive exceeds resource limits or contains invalid entries."
                )
    except zipfile.BadZipFile as error:
        raise DatasetError(
            "Expected a skops archive, not pickle/joblib or arbitrary bytes."
        ) from error


def validate_model(model: TrainedModel) -> None:
    """Require the exact supported pipeline, extractor, schema, and dependencies."""
    try:
        meta = model.metadata
        config = FeatureConfig(**meta["feature_config"])
        if (
            meta["format_version"] != 1
            or meta["feature_schema"] != SCHEMA_VERSION
            or meta["feature_names"] != list(feature_names(config))
            or meta["extractor_sha256"] != extractor_hash()
        ):
            raise DatasetError(
                "Incompatible model format, feature schema, or extractor source."
            )
        if (
            meta["environment"]["packages"] != environment()["packages"]
            or meta["environment"]["python"] != environment()["python"]
        ):
            raise DatasetError(
                "Model library/Python versions differ; reproduce the recorded environment."
            )
        pipeline = model.pipeline
        expected = (
            ["imputer", "classifier"]
            if meta["algorithm"] == "random_forest"
            else ["imputer", "scaler", "classifier"]
        )
        if (
            type(pipeline) is not Pipeline
            or list(pipeline.named_steps) != expected
            or type(pipeline.named_steps["imputer"]) is not SimpleImputer
        ):
            raise DatasetError("Unsupported model pipeline.")
        imputer = pipeline.named_steps["imputer"]
        if (
            imputer.strategy != "median"
            or not imputer.keep_empty_features
            or imputer.add_indicator
        ):
            raise DatasetError("Incompatible imputation settings.")
        classifier = pipeline.named_steps["classifier"]
        if meta["algorithm"] == "random_forest":
            if type(classifier) is not RandomForestClassifier:
                raise DatasetError("Classifier type mismatch.")
            for estimator in classifier.estimators_:
                tree = estimator.tree_
                left, right = tree.children_left, tree.children_right
                branch = left != -1
                indices = np.arange(tree.node_count)
                if (
                    tree.node_count > 8191
                    or tree.n_features != pipeline.n_features_in_
                    or not np.isfinite(tree.value).all()
                    or not np.isfinite(tree.threshold).all()
                ):
                    raise DatasetError("Invalid forest numeric state.")
                if (
                    np.any((left == -1) != (right == -1))
                    or np.any(left[branch] <= indices[branch])
                    or np.any(right[branch] <= indices[branch])
                    or np.any(left[branch] >= tree.node_count)
                    or np.any(right[branch] >= tree.node_count)
                    or np.any(tree.feature[branch] < 0)
                    or np.any(tree.feature[branch] >= pipeline.n_features_in_)
                ):
                    raise DatasetError("Invalid forest child/feature indices.")
        elif meta["algorithm"] == "svm":
            if (
                type(classifier) is not SVC
                or classifier.kernel != "rbf"
                or getattr(classifier, "probability", False)
                not in (False, "deprecated")
                or type(pipeline.named_steps["scaler"]) is not StandardScaler
            ):
                raise DatasetError("Only uncalibrated RBF SVC pipelines are supported.")
        else:
            raise DatasetError("Unsupported classifier.")
        check_is_fitted(pipeline)
        if (
            pipeline.n_features_in_ != len(meta["feature_names"])
            or list(pipeline.classes_) != meta["classes"]
            or len(meta["training_feature_ranges"]) != pipeline.n_features_in_
        ):
            raise DatasetError("Model dimensions/classes do not match metadata.")
        if len(meta["classes"]) < 2 or not all(
            isinstance(c, str) and c for c in meta["classes"]
        ):
            raise DatasetError("Invalid model classes.")
        if (
            not isinstance(meta["sample_rate"], int)
            or not 8000 <= meta["sample_rate"] <= 96000
            or type(meta["apply_filter"]) is not bool
            or type(meta["normalized"]) is not bool
        ):
            raise DatasetError("Invalid model extraction settings.")
        for interval in meta["training_feature_ranges"]:
            if interval is not None and (
                len(interval) != 2
                or not np.isfinite(interval).all()
                or interval[0] > interval[1]
            ):
                raise DatasetError("Invalid training feature ranges.")
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        if isinstance(error, DatasetError):
            raise
        raise DatasetError(
            "Invalid or incompatible model metadata/pipeline."
        ) from error


def save_model(model: TrainedModel, directory: str | Path) -> None:
    import skops.io as sio

    # JSON-normalize tuples before performing the same checks used at load time.
    model.metadata = json.loads(json_bytes(model.metadata))
    validate_model(model)
    payload = sio.dumps(model.pipeline)
    if len(payload) > 64 * 1024 * 1024:
        raise DatasetError("Model exceeds the artifact size limit.")
    _check_archive(payload)
    if set(sio.get_untrusted_types(data=payload)) - set(_REVIEWED_TYPES):
        raise DatasetError(
            "Model requires unsupported skops types; refusing to whitelist them."
        )
    meta = {**model.metadata, "estimator_sha256": digest(payload)}
    encoded = json_bytes(meta)
    if len(encoded) > 2 * 1024 * 1024:
        raise DatasetError("Model metadata exceeds its size limit.")
    directory = Path(directory)
    with (directory / "model.skops").open("xb") as handle:
        handle.write(payload)
    with (directory / "model.json").open("xb") as handle:
        handle.write(encoded)
    model.metadata = meta


def load_model(directory: str | Path, *, trusted_local: bool = False) -> TrainedModel:
    """Explicit local trust is mandatory; never whitelist unknown types from a file."""
    if trusted_local is not True:
        raise DatasetError(
            "Model loading requires explicit trusted_local=True for a known local run."
        )
    import skops.io as sio

    directory = Path(directory)
    try:
        meta = json.loads(read_local_bytes(directory / "model.json", 2 * 1024 * 1024))
        completed = json.loads(read_local_bytes(directory / "complete.json", 4096))
        if (
            not isinstance(meta, dict)
            or not isinstance(completed, dict)
            or completed.get("status") != "complete"
            or completed.get("run_id") != meta.get("run_id")
        ):
            raise DatasetError(
                "Model run is incomplete or its completion record is inconsistent."
            )
        payload = read_local_bytes(directory / "model.skops", 64 * 1024 * 1024)
        if not isinstance(meta, dict) or digest(payload) != meta.get(
            "estimator_sha256"
        ):
            raise DatasetError("Model artifact checksum mismatch.")
        _check_archive(payload)
        if set(sio.get_untrusted_types(data=payload)) - set(_REVIEWED_TYPES):
            raise DatasetError(
                "Unknown skops types are forbidden, even for trusted local runs."
            )
        model = TrainedModel(sio.loads(payload, trusted=list(_REVIEWED_TYPES)), meta)
        validate_model(model)
        return model
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        zipfile.BadZipFile,
    ) as error:
        if isinstance(error, DatasetError):
            raise
        raise DatasetError(
            "Model artifact could not be safely read or validated."
        ) from error
