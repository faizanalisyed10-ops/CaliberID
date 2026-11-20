"""Local CSV manifests and label-independent feature dataset construction."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

import numpy as np
from numpy.typing import NDArray

from caliber_id.audio import AudioValidationError, load_wav
from caliber_id.features import (
    SCHEMA_VERSION,
    FeatureConfig,
    TickSegments,
    aggregate_features,
    extract_recording_features,
)

DEFAULT_FEATURE_CONFIG = FeatureConfig()


class DatasetError(ValueError):
    """Invalid data, provenance, or evaluation configuration."""


def read_local_bytes(path: str | Path, limit: int) -> bytes:
    """Read a bounded regular local file, rejecting symlinks and network paths."""
    path = Path(path).absolute()
    if str(path).startswith(("\\\\", "//")):
        raise DatasetError("Only local files are supported.")
    try:
        if any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)):
            raise DatasetError("Symlink/junction paths are unsupported.")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        with os.fdopen(os.open(path, flags), "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
                raise DatasetError(
                    "Expected a nonempty regular file within the size limit."
                )
            result = handle.read(limit + 1)
        if len(result) > limit:
            raise DatasetError("File exceeds the size limit.")
        return result
    except OSError as error:
        raise DatasetError("Local file could not be read.") from error


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, indent=2).encode("utf-8")


@dataclass(frozen=True)
class ManifestRecord:
    recording_id: str
    watch_id: str
    caliber: str
    audio_path: Path
    metadata: dict[str, str] = field(default_factory=dict)


def read_manifest(
    path: str | Path, *, audio_root: str | Path | None = None
) -> tuple[ManifestRecord, ...]:
    """Audio paths must be relative, local, and contained in the declared root.

    Optional duplicate_group declares known crops/derivatives/near duplicates;
    all members must have the same physical-watch identity. Other metadata is
    retained for audit only and never used as a predictor.
    """
    source = Path(path).absolute()
    root = Path(audio_root).absolute() if audio_root is not None else source.parent
    if str(root).startswith(("\\\\", "//")) or any(
        p.is_symlink() or p.is_junction() for p in (root, *root.parents)
    ):
        raise DatasetError("Audio root must be local and must not traverse links.")
    root = root.resolve()
    try:
        reader = csv.DictReader(
            io.StringIO(read_local_bytes(source, 2 * 1024 * 1024).decode("utf-8-sig"))
        )
        required = {"recording_id", "watch_id", "caliber", "audio_path"}
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or not required.issubset(headers):
            raise DatasetError(
                "Manifest requires unique recording_id, watch_id, caliber, audio_path columns."
            )
        records, ids, paths, watch_labels, duplicate_groups = [], set(), set(), {}, {}
        for line, row in enumerate(reader, 2):
            if (
                len(records) >= 2000
                or None in row
                or any(v is None or len(v) > 1024 for v in row.values())
            ):
                raise DatasetError(
                    f"Invalid or oversized manifest row {line} (maximum 2000 recordings)."
                )
            row = {k: v.strip() for k, v in row.items()}
            if any(not row[k] or len(row[k]) > 100 for k in required - {"audio_path"}):
                raise DatasetError(
                    f"Missing/oversized identifiers or label at row {line}."
                )
            if any(any(ord(c) < 32 for c in row[k]) for k in required):
                raise DatasetError(f"Control characters are unsupported at row {line}.")
            rid, wid, label = (
                row["recording_id"],
                row["watch_id"].casefold(),
                row["caliber"],
            )
            if rid.casefold() in ids:
                raise DatasetError(f"Duplicate recording_id at row {line}.")
            if wid in watch_labels and watch_labels[wid] != label:
                raise DatasetError(
                    f"Contradictory watch_id-to-caliber mapping at row {line}."
                )
            raw = row["audio_path"].replace("\\", "/")
            relative = Path(raw)
            if (
                not raw
                or relative.is_absolute()
                or PureWindowsPath(raw).drive
                or ".." in relative.parts
                or ":" in raw
            ):
                raise DatasetError(
                    f"Audio path must be a contained relative path at row {line}."
                )
            audio = root / relative
            if audio.suffix.lower() != ".wav" or any(
                p.is_symlink() or p.is_junction() for p in (audio, *audio.parents)
            ):
                raise DatasetError(f"Expected a nonlinked WAV path at row {line}.")
            audio = audio.resolve()
            if not audio.is_relative_to(root) or not audio.is_file() or audio in paths:
                raise DatasetError(
                    f"Missing, duplicate, or out-of-root audio path at row {line}."
                )
            group = row.get("duplicate_group", "").casefold()
            if group and group in duplicate_groups and duplicate_groups[group] != wid:
                raise DatasetError(
                    "Known duplicate groups must belong to one physical watch."
                )
            if group:
                duplicate_groups[group] = wid
            ids.add(rid.casefold())
            paths.add(audio)
            watch_labels[wid] = label
            records.append(
                ManifestRecord(
                    rid,
                    wid,
                    label,
                    audio,
                    {k: v for k, v in row.items() if k not in required},
                )
            )
        if not records:
            raise DatasetError("Manifest has no recordings.")
        return tuple(records)
    except (UnicodeError, csv.Error, OSError) as error:
        raise DatasetError(
            "Manifest must be readable UTF-8 CSV with valid local paths."
        ) from error


def feature_names(config: FeatureConfig) -> tuple[str, ...]:
    return tuple(
        aggregate_features(TickSegments((), (), 8000, 0, 0), [], config=config)
    )


@dataclass(frozen=True)
class FeatureDataset:
    records: tuple[ManifestRecord, ...]
    X: NDArray[np.float64]
    names: tuple[str, ...]
    sample_rate: int
    config: FeatureConfig
    audio_hashes: tuple[str, ...]
    manifest_hash: str
    apply_filter: bool = False
    normalized: bool = False
    data_kind: str = "unverified_recordings"

    @property
    def y(self) -> NDArray[np.str_]:
        return np.array([r.caliber for r in self.records])

    @property
    def groups(self) -> NDArray[np.str_]:
        return np.array([r.watch_id for r in self.records])

    @property
    def fingerprint(self) -> str:
        return digest(
            json_bytes(
                {
                    "manifest_sha256": self.manifest_hash,
                    "audio_sha256": self.audio_hashes,
                    "schema": SCHEMA_VERSION,
                    "names": self.names,
                    "records": [
                        {
                            "recording_id": r.recording_id,
                            "watch_id": r.watch_id.casefold(),
                            "caliber": r.caliber,
                            "metadata": r.metadata,
                        }
                        for r in self.records
                    ],
                    "sample_rate": self.sample_rate,
                    "config": self.config.__dict__,
                    "apply_filter": self.apply_filter,
                    "normalized": self.normalized,
                }
            )
            + np.asarray(self.X, dtype="<f8").tobytes()
        )


def load_dataset(
    manifest: str | Path,
    *,
    audio_root: str | Path | None = None,
    config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    apply_filter: bool = False,
    normalize: bool = False,
    data_kind: str = "unverified_recordings",
) -> FeatureDataset:
    """Extract each independent recording; never silently drop bad examples.

    Exact duplicates of decoded mono audio are rejected even when containers,
    filenames, or metadata differ. Undeclared near duplicates cannot be proven
    absent; provenance must assign them to the correct watch/duplicate_group.
    """
    if data_kind not in {"unverified_recordings", "synthetic_functionality_only"}:
        raise DatasetError("Unsupported dataset evidence designation.")
    manifest_payload = read_local_bytes(manifest, 2 * 1024 * 1024)
    records = read_manifest(manifest, audio_root=audio_root)
    rows, hashes, decoded_hashes, rates = [], [], set(), set()
    for record in records:
        try:
            before = digest(read_local_bytes(record.audio_path, 64 * 1024 * 1024))
            audio = load_wav(record.audio_path)
            content = digest(
                str(audio.sample_rate).encode() + audio.samples.astype("<f8").tobytes()
            )
            if content in decoded_hashes:
                raise DatasetError(
                    f"Duplicate decoded recording: {record.recording_id}."
                )
            decoded_hashes.add(content)
            result = extract_recording_features(
                audio, config=config, apply_filter=apply_filter, normalize=normalize
            )
            if result.features["accepted_tick_count"] < 1:
                raise DatasetError(
                    f"No reliable tick features: {record.recording_id}; improve the recording."
                )
            if before != digest(read_local_bytes(record.audio_path, 64 * 1024 * 1024)):
                raise DatasetError("Audio changed during feature extraction.")
            rates.add(audio.sample_rate)
            rows.append(result.as_array()[0])
            hashes.append(before)
        except AudioValidationError as error:
            raise DatasetError(
                f"Invalid audio for recording {record.recording_id}: {error}"
            ) from error
    if len(rates) != 1:
        raise DatasetError(
            "All recordings must share a sample rate; no implicit resampling is performed."
        )
    if manifest_payload != read_local_bytes(manifest, 2 * 1024 * 1024):
        raise DatasetError("Manifest changed during loading.")
    return FeatureDataset(
        records,
        np.array(rows),
        feature_names(config),
        rates.pop(),
        config,
        tuple(hashes),
        digest(manifest_payload),
        apply_filter,
        normalize,
        data_kind,
    )
