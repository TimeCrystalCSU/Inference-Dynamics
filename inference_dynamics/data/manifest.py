"""Versioned image-cue manifests with split and asset integrity checks."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
QUALITY_FIELDS = (
    "removal_valid",
    "class_preserved",
    "non_target_preserved",
    "artifact_free",
)
SPLITS = {"train", "val", "test", "reweight"}


def resolve_asset(manifest: str | Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path(manifest).resolve().parent / path).resolve()


def relative_asset(asset: str | Path, manifest: str | Path) -> str:
    return os.path.relpath(Path(asset).resolve(), Path(manifest).resolve().parent)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _nonempty_string(value: Any, field: str, line: int) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Line {line}: {field} must be a nonempty string")


def validate_record(record: dict[str, Any], line: int = 1) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"Line {line}: each record must be a JSON object")
    for field in ("id", "source_id", "image", "split", "cue_type"):
        _nonempty_string(record.get(field), field, line)
    if record["split"] not in SPLITS:
        raise ValueError(f"Line {line}: split must belong to {sorted(SPLITS)}")
    for field in ("label", "group"):
        value = record.get(field)
        if type(value) is not int or value < 0:
            raise ValueError(f"Line {line}: {field} must be a nonnegative integer")
    if type(record.get("aligned")) is not bool:
        raise ValueError(f"Line {line}: aligned must be a JSON boolean")
    if record.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError(f"Line {line}: unsupported schema_version")
    if record.get("reference") is not None:
        _nonempty_string(record["reference"], "reference", line)
        _nonempty_string(record.get("cue_mask"), "cue_mask", line)
        quality = record.get("quality")
        if not isinstance(quality, dict):
            raise ValueError(f"Line {line}: paired records require quality metadata")
        for field in QUALITY_FIELDS:
            if type(quality.get(field)) is not bool:
                raise ValueError(f"Line {line}: quality.{field} must be an explicit boolean")
    if record.get("cue_mask") is not None:
        _nonempty_string(record["cue_mask"], "cue_mask", line)
    if "metadata" in record and not isinstance(record["metadata"], dict):
        raise ValueError(f"Line {line}: metadata must be an object")


def read_manifest(
    path: str | Path,
    *,
    check_files: bool = True,
    require_reference: bool = False,
    require_approved: bool = False,
    check_reference_assets: bool = True,
) -> list[dict[str, Any]]:
    path = Path(path).resolve()
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    source_splits: dict[str, str] = {}
    image_splits: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc.msg}") from exc
            validate_record(record, line_number)
            if record["id"] in seen_ids:
                raise ValueError(f"Duplicate image-cue id: {record['id']}")
            seen_ids.add(record["id"])
            source_id, split = record["source_id"], record["split"]
            if source_id in source_splits and source_splits[source_id] != split:
                raise ValueError(f"Source {source_id} crosses split boundaries")
            source_splits[source_id] = split
            image_path = str(resolve_asset(path, record["image"]))
            if image_path in image_splits and image_splits[image_path] != split:
                raise ValueError(f"Image asset {image_path} crosses split boundaries")
            image_splits[image_path] = split
            if require_reference and not record.get("reference"):
                raise ValueError(f"Record {record['id']} has no cue-removed reference")
            if require_approved and record.get("reference"):
                failed = [k for k in QUALITY_FIELDS if record["quality"].get(k) is not True]
                if failed:
                    raise ValueError(f"Record {record['id']} lacks approved quality checks: {failed}")
            if check_files:
                for field in ("image", "reference", "cue_mask"):
                    if field == "reference" and not check_reference_assets:
                        continue
                    if record.get(field) and not resolve_asset(path, record[field]).is_file():
                        raise FileNotFoundError(f"Record {record['id']}: missing {field} asset {record[field]}")
            records.append(record)
    if not records:
        raise ValueError(f"Manifest is empty: {path}")
    return records


def write_manifest(path: str | Path, records: Iterable[dict[str, Any]]) -> Path:
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            count = 0
            for count, record in enumerate(records, 1):
                validate_record(record, count)
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            if count == 0:
                raise ValueError("Cannot write an empty manifest")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(destination)
    return destination


def rebase_record(record: dict[str, Any], source: str | Path, destination: str | Path) -> dict[str, Any]:
    result = dict(record)
    for field in ("image", "reference", "cue_mask"):
        if result.get(field):
            result[field] = relative_asset(resolve_asset(source, result[field]), destination)
    return result


def load_split_assignments(path: str | Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    return {
        record["source_id"]: record["split"]
        for record in read_manifest(path, check_reference_assets=False)
    }


def assigned_split(source_id: str, original_split: str, assignments: dict[str, str] | None) -> str:
    if assignments is None:
        return original_split
    if source_id not in assignments:
        raise ValueError(f"Source {source_id} has no split assignment")
    split = assignments[source_id]
    if original_split in {"val", "test"} and split != original_split:
        raise ValueError("Existing validation and test allocations must remain fixed")
    if original_split in {"train", "reweight"} and split not in {"train", "reweight"}:
        raise ValueError("Training sources may only be allocated to train or reweight")
    return split


def manifest_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "records": len(records),
        "sources": len({r["source_id"] for r in records}),
        "by_split": dict(sorted(Counter(r["split"] for r in records).items())),
        "by_cue": dict(sorted(Counter(r["cue_type"] for r in records).items())),
        "by_split_group": dict(sorted(Counter(f"{r['split']}/{r['group']}" for r in records).items())),
        "paired": sum(bool(r.get("reference")) for r in records),
        "quality_approved": sum(
            bool(r.get("reference")) and all(r.get("quality", {}).get(k) is True for k in QUALITY_FIELDS)
            for r in records
        ),
    }
