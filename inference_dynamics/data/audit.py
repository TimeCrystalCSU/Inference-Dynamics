"""Raw-pixel pair audits, review integration and review contact sheets."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .manifest import QUALITY_FIELDS, manifest_summary, read_manifest, rebase_record, resolve_asset, sha256_file, write_manifest


def audit_pair(manifest: str | Path, record: dict[str, Any], outside_tolerance: float = 0.0) -> dict[str, Any]:
    with Image.open(resolve_asset(manifest, record["image"])) as handle:
        image = np.asarray(handle.convert("RGB"), dtype=np.float32) / 255.0
    with Image.open(resolve_asset(manifest, record["reference"])) as handle:
        reference = np.asarray(handle.convert("RGB"), dtype=np.float32) / 255.0
    with Image.open(resolve_asset(manifest, record["cue_mask"])) as handle:
        raw_mask = np.asarray(handle.convert("L"))
    if image.shape != reference.shape or image.shape[:2] != raw_mask.shape:
        return {"id": record["id"], "passed": False, "failure": "geometry_mismatch"}
    binary = bool(np.isin(raw_mask, [0, 255]).all())
    mask = raw_mask >= 128
    difference = np.abs(image - reference)
    outside = difference[~mask]
    inside = difference[mask]
    outside_max = float(outside.max()) if outside.size else 0.0
    inside_mean = float(inside.mean()) if inside.size else 0.0
    unchanged_target = bool(outside_max <= outside_tolerance)
    result = {
        "id": record["id"],
        "passed": binary and bool(mask.any()) and bool((~mask).any()) and unchanged_target and inside_mean > 0,
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "mask_binary": binary,
        "cue_fraction": float(mask.mean()),
        "outside_mae": float(outside.mean()) if outside.size else 0.0,
        "outside_max_abs": outside_max,
        "outside_changed_pixels": int((difference.max(axis=2)[~mask] > outside_tolerance).sum()),
        "inside_mae": inside_mean,
        "non_target_preserved": unchanged_target,
        "quality_approved": all(record.get("quality", {}).get(key) is True for key in QUALITY_FIELDS),
        "asset_sha256": {field: sha256_file(resolve_asset(manifest, record[field])) for field in ("image", "reference", "cue_mask")},
    }
    return result


def audit_manifest(manifest: str | Path, output: str | Path | None = None, outside_tolerance: float = 0.0) -> dict[str, Any]:
    if outside_tolerance < 0:
        raise ValueError("outside_tolerance must be nonnegative")
    records = read_manifest(manifest)
    paired = [record for record in records if record.get("reference")]
    audits = [audit_pair(manifest, record, outside_tolerance) for record in paired]
    result = {
        "manifest": str(Path(manifest).resolve()),
        "manifest_sha256": sha256_file(manifest),
        "summary": manifest_summary(records),
        "automatic_checks": ["geometry", "binary_mask", "nonempty_support", "non_target_pixel_preservation", "nonzero_cue_change", "asset_hashes"],
        "review_checks": ["semantic_cue_removal", "class_preservation", "editing_artifacts"],
        "outside_tolerance": outside_tolerance,
        "pairs": audits,
        "failed": sum(not item["passed"] for item in audits),
    }
    if output is not None:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def apply_reviews(manifest: str | Path, reviews: str | Path, output: str | Path, *, keep_rejected: bool = False) -> Path:
    records = read_manifest(manifest)
    indexed: dict[str, dict] = {}
    with Path(reviews).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            review = json.loads(line)
            identity = review.get("id")
            if not identity or identity in indexed:
                raise ValueError("Every review requires a unique nonempty id")
            for key in QUALITY_FIELDS:
                if type(review.get(key)) is not bool:
                    raise ValueError(f"Review {identity} requires boolean {key}")
            if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
                raise ValueError(f"Review {identity} requires reviewer attribution")
            indexed[identity] = review
    known = {record["id"] for record in records}
    if unknown := set(indexed).difference(known):
        raise ValueError(f"Reviews contain unknown ids: {sorted(unknown)[:10]}")
    output_records = []
    for record in records:
        record = rebase_record(record, manifest, output)
        review = indexed.get(record["id"])
        if review is None:
            if keep_rejected:
                output_records.append(record)
            continue
        record["quality"] = {**record.get("quality", {}), **{key: review[key] for key in QUALITY_FIELDS}}
        record["quality"]["reviewer"] = review["reviewer"]
        record["quality"]["review_protocol"] = review.get("protocol", "visual_pair_review")
        record["quality"]["status"] = "approved" if all(record["quality"][key] for key in QUALITY_FIELDS) else "rejected"
        if all(record["quality"][key] for key in QUALITY_FIELDS):
            audit = audit_pair(output, record)
            if not audit["passed"]:
                raise ValueError(f"Approved record {record['id']} fails automatic integrity checks")
            record["quality"]["asset_sha256"] = audit["asset_sha256"]
            output_records.append(record)
        elif keep_rejected:
            output_records.append(record)
    return write_manifest(output, output_records)


def review_sheet(manifest: str | Path, output_dir: str | Path, *, page_size: int = 48) -> Path:
    if page_size < 1:
        raise ValueError("page_size must be positive")
    records = [record for record in read_manifest(manifest) if record.get("reference")]
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    pages = []
    for page_start in range(0, len(records), page_size):
        cells = []
        for record in records[page_start:page_start + page_size]:
            panels = []
            for field in ("image", "reference", "cue_mask"):
                with Image.open(resolve_asset(manifest, record[field])) as handle:
                    panel = handle.convert("RGB")
                panel.thumbnail((224, 224), Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", (224, 246), "white")
                canvas.paste(panel, ((224 - panel.width) // 2, 22 + (224 - panel.height) // 2))
                ImageDraw.Draw(canvas).text((8, 5), field, fill="black")
                panels.append(canvas)
            strip = Image.new("RGB", (672, 246), "white")
            for i, panel in enumerate(panels):
                strip.paste(panel, (224 * i, 0))
            name = __import__("hashlib").sha256(record["id"].encode()).hexdigest()[:20] + ".jpg"
            strip.save(destination / name, quality=90)
            cells.append(f'<article><h2>{html.escape(record["id"])}</h2><p>{html.escape(record["split"])} · group {record["group"]} · {html.escape(record["cue_type"])}</p><img src="{name}" alt="Paired image review"></article>')
        name = f"page-{page_start // page_size + 1:04d}.html"
        pages.append(name)
        markup = '<!doctype html><html lang="en"><meta charset="utf-8"><title>Cue pair review</title><style>body{font:15px sans-serif;background:#f4f4f1;margin:24px}article{background:white;margin:16px 0;padding:16px;break-inside:avoid}h2{font-size:16px}img{max-width:100%;height:auto}</style><h1>Cue pair review</h1>' + "\n".join(cells) + "</html>"
        (destination / name).write_text(markup, encoding="utf-8")
    links = "\n".join(f'<li><a href="{name}">Review page {i + 1}</a></li>' for i, name in enumerate(pages))
    index = destination / "index.html"
    index.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Cue pair review</title><h1>Cue pair review</h1><ul>{links}</ul></html>', encoding="utf-8")
    return index
