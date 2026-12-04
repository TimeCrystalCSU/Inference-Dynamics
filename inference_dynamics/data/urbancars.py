"""UrbanCars directory import and intervention on retained native components."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .manifest import assigned_split, load_split_assignments, relative_asset, resolve_asset, write_manifest
from .transforms import item_seed

GROUP_PATTERN = re.compile(r"obj-(urban|country)_bg-(urban|country)_co_occur_obj-(urban|country)")
CUE_TYPES = ("background", "coobject", "joint")


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as handle:
        return np.array(handle.convert("RGB"), dtype=np.uint8, copy=True)


def _read_alpha(path: Path) -> np.ndarray:
    with Image.open(path) as handle:
        return np.array(handle.convert("L"), dtype=np.float32, copy=True) / 255.0


def compose_native(background: np.ndarray, foreground: np.ndarray, foreground_alpha: np.ndarray, coobject: np.ndarray | None = None, coobject_alpha: np.ndarray | None = None) -> np.ndarray:
    if background.shape != foreground.shape or foreground_alpha.shape != background.shape[:2]:
        raise ValueError("Native component canvases must share geometry")
    for alpha in (foreground_alpha, coobject_alpha):
        if alpha is not None and (not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1):
            raise ValueError("Native component alpha must lie in [0, 1]")
    if (coobject is None) != (coobject_alpha is None):
        raise ValueError("Co-object RGB and alpha must be supplied together")
    base = background.astype(np.float32)
    if coobject is not None:
        if coobject.shape != background.shape or coobject_alpha.shape != background.shape[:2]:
            raise ValueError("Co-object canvas must match background geometry")
        alpha = coobject_alpha[..., None]
        base = alpha * coobject.astype(np.float32) + (1 - alpha) * base
    alpha = foreground_alpha[..., None]
    return np.clip(np.rint(alpha * foreground.astype(np.float32) + (1 - alpha) * base), 0, 255).astype(np.uint8)


def cue_support(foreground_alpha: np.ndarray, coobject_alpha: np.ndarray, cue_type: str) -> np.ndarray:
    if cue_type not in CUE_TYPES:
        raise ValueError(f"Unknown cue_type {cue_type}")
    valid = foreground_alpha == 0
    if cue_type == "background":
        valid &= coobject_alpha == 0
    elif cue_type == "coobject":
        valid &= coobject_alpha > 0
    return valid


def import_urbancars(root: str | Path, output: str | Path, *, cue_types: tuple[str, ...] = CUE_TYPES) -> Path:
    root, output = Path(root).resolve(), Path(output).resolve()
    if (root / "urbancars").is_dir():
        root = root / "urbancars"
    assets = output.parent / f"{output.stem}_masks"
    records = []
    for split in ("train", "val", "test"):
        ratio = "0.95" if split == "train" else "0.5"
        split_root = root / f"bg-{ratio}_co_occur_obj-{ratio}" / split
        if not split_root.is_dir():
            raise FileNotFoundError(split_root)
        for directory in sorted(split_root.iterdir()):
            match = GROUP_PATTERN.fullmatch(directory.name)
            if not match or not directory.is_dir():
                continue
            label, bg, co = (int(value == "country") for value in match.groups())
            for image_path in sorted(directory.glob("*.jpg")):
                foreground = _read_alpha(image_path.with_name(f"{image_path.stem}_mask.png"))
                coobject = _read_alpha(image_path.with_name(f"{image_path.stem}_co_occur_obj_mask.png"))
                source_id = f"urbancars/{split}/{directory.name}/{image_path.stem}"
                for cue_type in cue_types:
                    mask = cue_support(foreground, coobject, cue_type)
                    identity = hashlib.sha256(f"{source_id}/{cue_type}".encode()).hexdigest()[:24]
                    mask_path = assets / split / f"{identity}.png"
                    mask_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
                    records.append({
                        "schema_version": 1,
                        "id": f"{source_id}/{cue_type}",
                        "source_id": source_id,
                        "image": relative_asset(image_path, output),
                        "cue_mask": relative_asset(mask_path, output),
                        "label": label,
                        "group": 4 * label + 2 * bg + co,
                        "aligned": label == bg == co,
                        "split": split,
                        "cue_type": cue_type,
                        "metadata": {"background_label": bg, "coobject_label": co, "background_aligned": label == bg, "coobject_aligned": label == co},
                    })
    return write_manifest(output, records)


def prepare_urbancars_components(components: str | Path, output: str | Path, *, seed: int = 17, cue_types: tuple[str, ...] = CUE_TYPES, split_assignments: str | Path | None = None) -> Path:
    components, output = Path(components).resolve(), Path(output).resolve()
    with components.open(encoding="utf-8") as handle:
        source_records = [json.loads(line) for line in handle if line.strip()]
    if not source_records:
        raise ValueError("Component manifest is empty")
    assignments = load_split_assignments(split_assignments)
    pools: dict[str, list[dict]] = defaultdict(list)
    source_splits: dict[str, str] = {}
    background_splits: dict[str, str] = {}
    for record in source_records:
        required = ("source_id", "image", "split", "label", "background_label", "coobject_label", "background", "foreground", "foreground_mask", "coobject", "coobject_mask")
        missing = [key for key in required if key not in record]
        if missing:
            raise ValueError(f"Native component record lacks {missing}")
        if record["split"] not in {"train", "val", "test", "reweight"}:
            raise ValueError("Unknown component split")
        record["split"] = assigned_split(record["source_id"], record["split"], assignments)
        for key in ("label", "background_label", "coobject_label"):
            if type(record[key]) is not int or record[key] not in (0, 1):
                raise ValueError(f"Component {key} must be binary")
        identity = record["source_id"]
        if identity in source_splits:
            raise ValueError(f"Duplicated native source_id {identity}")
        source_splits[identity] = record["split"]
        background = str(resolve_asset(components, record["background"]))
        if background in background_splits and background_splits[background] != record["split"]:
            raise ValueError(f"Background asset crosses split boundaries: {background}")
        background_splits[background] = record["split"]
        pools[record["split"]].append(record)
    assets = output.parent / f"{output.stem}_assets"
    records = []
    for source in source_records:
        source_id, split = source["source_id"], source["split"]
        original = _read_rgb(resolve_asset(components, source["image"]))
        foreground = _read_rgb(resolve_asset(components, source["foreground"]))
        foreground_alpha = _read_alpha(resolve_asset(components, source["foreground_mask"]))
        coobject = _read_rgb(resolve_asset(components, source["coobject"]))
        coobject_alpha = _read_alpha(resolve_asset(components, source["coobject_mask"]))
        background = _read_rgb(resolve_asset(components, source["background"]))
        if any(array.shape[:2] != original.shape[:2] for array in (foreground, foreground_alpha, coobject, coobject_alpha, background)):
            raise ValueError(f"Component geometry mismatch for {source_id}")
        donors = [record for record in pools[split] if record["source_id"] != source_id and record["background"] != source["background"]]
        donor = None
        if "background" in cue_types or "joint" in cue_types:
            if not donors:
                raise ValueError(f"No independent background donor for {source_id}")
            donor = random.Random(item_seed(seed, 0, source_id)).choice(sorted(donors, key=lambda record: record["source_id"]))
            donor_background = _read_rgb(resolve_asset(components, donor["background"]))
            if donor_background.shape != background.shape:
                raise ValueError("UrbanCars donor backgrounds must share the native canvas size")
        for cue_type in cue_types:
            mask = cue_support(foreground_alpha, coobject_alpha, cue_type)
            if not mask.any() or mask.all():
                raise ValueError(f"Invalid cue support for {source_id}/{cue_type}")
            if cue_type == "background":
                changed = compose_native(donor_background, foreground, foreground_alpha, coobject, coobject_alpha)
            elif cue_type == "coobject":
                changed = compose_native(background, foreground, foreground_alpha)
            else:
                changed = compose_native(donor_background, foreground, foreground_alpha)
            reference = np.where(mask[..., None], changed, original).astype(np.uint8)
            identity = hashlib.sha256(f"{source_id}/{cue_type}".encode()).hexdigest()[:24]
            pair_dir = assets / split
            pair_dir.mkdir(parents=True, exist_ok=True)
            reference_path = pair_dir / f"{identity}_reference.png"
            mask_path = pair_dir / f"{identity}_cue.png"
            Image.fromarray(reference).save(reference_path)
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
            label, bg, co = source["label"], source["background_label"], source["coobject_label"]
            records.append({
                "schema_version": 1,
                "id": f"{source_id}/{cue_type}",
                "source_id": source_id,
                "image": relative_asset(resolve_asset(components, source["image"]), output),
                "reference": relative_asset(reference_path, output),
                "cue_mask": relative_asset(mask_path, output),
                "label": label,
                "group": 4 * label + 2 * bg + co,
                "aligned": label == bg == co,
                "split": split,
                "cue_type": cue_type,
                "quality": {"removal_valid": False, "class_preserved": True, "non_target_preserved": True, "artifact_free": False, "status": "pending_review"},
                "metadata": {
                    "operator": "native_components",
                    "background_label": bg,
                    "coobject_label": co,
                    "background_aligned": label == bg,
                    "coobject_aligned": label == co,
                    "donor_source_id": donor["source_id"] if cue_type != "coobject" else None,
                    "donor_split": split if cue_type != "coobject" else None,
                    "donor_label_independent": cue_type != "coobject",
                    "component_manifest": str(components),
                    "split_assignments": str(Path(split_assignments).resolve()) if split_assignments else None,
                    "seed": seed,
                },
            })
    return write_manifest(output, records)
