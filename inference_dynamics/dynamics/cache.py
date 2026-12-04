"""Atomic trace storage with provenance checks and physical-layer lookup."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from .scanner import DynamicsBatch


SCHEMA_VERSION = 1
REQUIRED_METADATA = {"manifest_fingerprint", "checkpoint_sha256", "split", "transform", "dynamics_config"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return _json_value(value.detach().cpu().tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _canonical(value: Any) -> str:
    return json.dumps(_json_value(value), sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def records_from_batch(
    ids: Sequence[str], batch: DynamicsBatch, source_ids: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    if len(ids) != batch.original_logits.shape[0] or len(ids) != len(set(ids)):
        raise ValueError("Batch IDs must be unique and match the batch size.")
    if source_ids is not None and len(source_ids) != len(ids):
        raise ValueError("source_ids must match the batch size.")
    batch = batch.to("cpu")
    records = []
    tensor_fields = [key for key, value in vars(batch).items() if isinstance(value, torch.Tensor)]
    for i, sample_id in enumerate(ids):
        record: dict[str, Any] = {
            "id": str(sample_id), "source_id": str(source_ids[i] if source_ids is not None else sample_id),
            "layer_ids": list(batch.layer_ids), "reason": batch.reasons[i],
        }
        record.update({key: _json_value(getattr(batch, key)[i]) for key in tensor_fields})
        records.append(record)
    return records


def _validate_metadata(metadata: Mapping[str, Any]) -> None:
    missing = REQUIRED_METADATA - set(metadata)
    if missing:
        raise ValueError(f"Missing cache provenance fields: {sorted(missing)}")
    if metadata["split"] not in {"train", "val", "test"}:
        raise ValueError("Cache split must be train, val, or test.")
    for field in ("manifest_fingerprint", "checkpoint_sha256"):
        digest = metadata[field]
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest.lower()):
            raise ValueError(f"{field} must be a SHA-256 hexadecimal digest.")


def write_scan(
    path: str | Path, records: Iterable[Mapping[str, Any]], metadata: Mapping[str, Any]
) -> Path:
    """Commit a full scan; .jsonl writes a metadata header followed by records."""
    _validate_metadata(metadata)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = [_json_value(record) for record in records]
    ids = [str(record["id"]) for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("A scan must have one record per image-cue ID.")
    for record in records:
        _validate_record(record)
    header = {"schema_version": SCHEMA_VERSION, "metadata": _json_value(metadata), "num_records": len(records)}
    handle, temporary_path = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            if path.suffix == ".jsonl":
                stream.write(_canonical(header) + "\n")
                for record in records:
                    stream.write(_canonical(record) + "\n")
            else:
                json.dump({**header, "records": records}, stream, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
    return path


def _validate_record(record: Mapping[str, Any]) -> None:
    required = {"id", "layer_ids", "target_layer", "lock_layer", "relevant", "locality", "withdrawability", "resetability"}
    missing = required - set(record)
    if missing:
        raise ValueError(f"Missing dynamics record fields: {sorted(missing)}")
    if not str(record["id"]):
        raise ValueError("Dynamics record IDs cannot be empty.")
    layers = record["layer_ids"]
    if not layers or list(layers) != sorted(set(layers)):
        raise ValueError("Dynamics record layers must be distinct and increasing.")
    for key in ("locality", "withdrawability", "resetability"):
        if len(record[key]) != len(layers):
            raise ValueError(f"Trace length mismatch in {key} for {record['id']}.")
    target = record["target_layer"]
    lock = record["lock_layer"]
    if target != -1 and (target not in layers or lock not in layers or target >= lock or not record["relevant"]):
        raise ValueError(f"Invalid physical-layer target for {record['id']}.")


class DynamicsCache:
    """Load traces only after verifying their classifier, preprocessing, and split."""

    def __init__(
        self, path: str | Path, expected_metadata: Mapping[str, Any] | None = None,
        split: str | None = None,
    ) -> None:
        self.path = Path(path)
        with self.path.open(encoding="utf-8") as stream:
            if self.path.suffix == ".jsonl":
                header = json.loads(stream.readline())
                records = [json.loads(line) for line in stream if line.strip()]
            else:
                header = json.load(stream)
                records = header.pop("records")
        if header.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported dynamics cache schema version.")
        self.metadata = header["metadata"]
        _validate_metadata(self.metadata)
        if len(records) != header["num_records"]:
            raise ValueError("Dynamics cache record count disagrees with its header.")
        self.records: dict[str, dict[str, Any]] = {}
        for record in records:
            _validate_record(record)
            sample_id = str(record["id"])
            if sample_id in self.records:
                raise ValueError(f"Duplicate dynamics ID: {sample_id}")
            self.records[sample_id] = record
        if expected_metadata is not None:
            self.validate(expected_metadata)
        if split is not None:
            self.validate({"split": split})

    @classmethod
    def load(
        cls, path: str | Path, expected_metadata: Mapping[str, Any] | None = None,
        split: str | None = None,
    ) -> "DynamicsCache":
        return cls(path, expected_metadata=expected_metadata, split=split)

    def validate(self, expected_metadata: Mapping[str, Any]) -> None:
        for key, expected in expected_metadata.items():
            if key not in self.metadata or _canonical(self.metadata[key]) != _canonical(expected):
                raise ValueError(f"Dynamics cache provenance mismatch in '{key}'. Regenerate the scan.")

    def targets(self, ids: Sequence[str], device: torch.device | str | None = None) -> torch.Tensor:
        missing = [str(sample_id) for sample_id in ids if str(sample_id) not in self.records]
        if missing:
            raise KeyError(f"Missing {len(missing)} cached pairs; first ID: {missing[0]}")
        return torch.tensor([self.records[str(sample_id)]["target_layer"] for sample_id in ids], dtype=torch.long, device=device)

    def require_ids(self, ids: Sequence[str], exact: bool = True) -> None:
        requested = set(str(sample_id) for sample_id in ids)
        stored = set(self.records)
        if requested - stored or (exact and stored - requested):
            raise ValueError(f"Cache ID coverage mismatch: missing={len(requested-stored)}, extra={len(stored-requested)}.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, sample_id: str) -> dict[str, Any]:
        return self.records[str(sample_id)]


save_scan = write_scan
