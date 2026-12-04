"""Waterbirds preparation from original metadata, CUB masks and Places images."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .manifest import assigned_split, load_split_assignments, relative_asset, write_manifest
from .transforms import item_seed


def native_background_fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Match the centered crop and LANCZOS resizing used to compose Waterbirds."""
    source = image.convert("RGB")
    target_w, target_h = size
    source_w, source_h = source.size
    if source_w < target_w or source_h < target_h:
        width_size = (target_w, int(target_w / source_w * source_h))
        if width_size[1] >= target_h:
            source = source.resize(width_size, Image.Resampling.LANCZOS)
        else:
            source = source.resize((int(target_h / source_h * source_w), target_h), Image.Resampling.LANCZOS)
        source_w, source_h = source.size
    if source_w / source_h > target_w / target_h:
        retained_width = int(target_w / target_h * source_h)
        offset = (source_w - retained_width) // 2
        box = offset, 0, source_w - offset, source_h
    else:
        retained_height = int(source_w / (target_w / target_h))
        offset = (source_h - retained_height) // 2
        box = 0, offset, source_w, source_h - offset
    return source.crop(box).resize(size, Image.Resampling.LANCZOS)


def _metadata(root: Path) -> list[dict]:
    with (root / "metadata.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for field in ("img_filename", "y", "place", "split"):
            if field not in row:
                raise ValueError(f"Waterbirds metadata lacks column {field}")
        if int(row["split"]) not in (0, 1, 2):
            raise ValueError("Waterbirds split must use 0=train, 1=val, 2=test")
        if int(row["y"]) not in (0, 1) or int(row["place"]) not in (0, 1):
            raise ValueError("Waterbirds y and place must be binary")
    return rows


def prepare_waterbirds(
    root: str | Path,
    output: str | Path,
    *,
    segmentations: str | Path | None = None,
    places_root: str | Path | None = None,
    seed: int = 17,
    foreground_margin: int = 1,
    paired: bool = True,
    split_assignments: str | Path | None = None,
) -> Path:
    root, output = Path(root).resolve(), Path(output).resolve()
    rows = _metadata(root)
    split_names = {0: "train", 1: "val", 2: "test"}
    assignments = load_split_assignments(split_assignments)

    def split_for(row: dict) -> str:
        return assigned_split(f"waterbirds/{row['img_filename']}", split_names[int(row["split"])], assignments)
    if foreground_margin < 0:
        raise ValueError("foreground_margin must be nonnegative")
    if paired and (segmentations is None or places_root is None):
        raise ValueError("Paired preparation requires CUB segmentations and Places data_large paths")
    segmentation_root = Path(segmentations).resolve() if segmentations else None
    places = Path(places_root).resolve() if places_root else None
    background_splits: dict[str, str] = {}
    pools: dict[str, dict[str, dict]] = defaultdict(dict)
    if paired:
        for row in rows:
            if not row.get("place_filename"):
                raise ValueError("Paired Waterbirds requires place_filename in the original metadata")
            background = str((places / row["place_filename"].lstrip("/")).resolve())
            split = split_for(row)
            if background in background_splits and background_splits[background] != split:
                raise ValueError(f"Background source crosses split boundaries: {background}")
            background_splits[background] = split
            pools[split][background] = row
    assets = output.parent / f"{output.stem}_assets"
    records = []
    for row in rows:
        filename = row["img_filename"]
        image_path = root / filename
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        label, place = int(row["y"]), int(row["place"])
        split = split_for(row)
        source_id = f"waterbirds/{filename}"
        record = {
            "schema_version": 1,
            "id": f"{source_id}/background",
            "source_id": source_id,
            "image": relative_asset(image_path, output),
            "label": label,
            "group": 2 * label + place,
            "aligned": label == place,
            "split": split,
            "cue_type": "background",
            "metadata": {"place": place, "source_img_id": row.get("img_id", row.get("", ""))},
        }
        if segmentation_root is not None:
            segmentation = segmentation_root / Path(filename).with_suffix(".png")
            with Image.open(image_path) as handle:
                image = handle.convert("RGB")
            with Image.open(segmentation) as handle:
                foreground = handle.convert("L")
            if foreground.size != image.size:
                raise ValueError(f"CUB segmentation is not aligned with {filename}")
            foreground = foreground.point(lambda value: 255 if value > 0 else 0)
            if foreground_margin:
                foreground = foreground.filter(ImageFilter.MaxFilter(2 * foreground_margin + 1))
            cue = np.asarray(foreground) == 0
            if not cue.any() or cue.all():
                raise ValueError(f"Invalid foreground/cue partition for {source_id}")
            identity = hashlib.sha256(source_id.encode()).hexdigest()[:24]
            pair_dir = assets / split
            pair_dir.mkdir(parents=True, exist_ok=True)
            mask_path = pair_dir / f"{identity}_cue.png"
            Image.fromarray(cue.astype(np.uint8) * 255).save(mask_path)
            record["cue_mask"] = relative_asset(mask_path, output)
        if paired:
            original_background = str((places / row["place_filename"].lstrip("/")).resolve())
            donors = sorted(path for path in pools[split] if path != original_background)
            if not donors:
                raise ValueError(f"No independent same-split donor exists for {source_id}")
            donor = random.Random(item_seed(seed, 0, source_id)).choice(donors)
            with Image.open(donor) as handle:
                replacement = np.array(native_background_fit(handle, image.size), copy=True)
            original = np.array(image, copy=True)
            reference = np.where(cue[..., None], replacement, original).astype(np.uint8)
            reference_path = pair_dir / f"{identity}_reference.png"
            Image.fromarray(reference).save(reference_path)
            record.update({
                "reference": relative_asset(reference_path, output),
                "cue_mask": relative_asset(mask_path, output),
                "quality": {"removal_valid": False, "class_preserved": True, "non_target_preserved": True, "artifact_free": False, "status": "pending_review"},
            })
            record["metadata"].update({
                "operator": "independent_background_resampling",
                "donor_image": donor,
                "donor_split": split,
                "donor_source_id": f"waterbirds/{pools[split][donor]['img_filename']}",
                "donor_label_independent": True,
                "seed": seed,
                "foreground_margin": foreground_margin,
                "segmentation_source": str(segmentation),
            })
        records.append(record)
    result = write_manifest(output, records)
    provenance = {"dataset": "Waterbirds", "operator": "independent_background_resampling" if paired else "metadata_import", "seed": seed, "source_metadata": str(root / "metadata.csv"), "reference_format": "PNG", "original_images_modified": False, "split_assignments": str(Path(split_assignments).resolve()) if split_assignments else None}
    output.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return result
