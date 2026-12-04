"""Retain native UrbanCars layers while using the official source loaders."""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image

from .manifest import relative_asset


@contextlib.contextmanager
def _repository_context(repository: Path):
    original_directory = Path.cwd()
    sys.path.insert(0, str(repository))
    os.chdir(repository)
    try:
        yield
    finally:
        os.chdir(original_directory)
        sys.path.remove(str(repository))


def _save_tensor(tensor, destination: Path, *, grayscale: bool = False) -> None:
    import torch

    value = tensor.detach().cpu().float()
    if value.ndim == 3:
        if grayscale:
            value = value[0]
        else:
            value = value.permute(1, 2, 0)
    if value.ndim not in (2, 3):
        raise ValueError("Native image tensor must have two or three dimensions")
    if not torch.isfinite(value).all():
        raise ValueError("Native image tensor contains non-finite values")
    array = (value.mul(255).add(0.5).clamp(0, 255).to(torch.uint8)).numpy()
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(array)).save(destination)


def export_native_urbancars(
    official_repo: str | Path,
    output: str | Path,
    *,
    splits: tuple[str, ...] = ("train", "val", "test"),
    num_train: int = 4000,
    num_val: int = 500,
    num_test: int = 500,
    image_size: int = 256,
) -> Path:
    """Export actual native canvases without replacing the official source sampling."""
    repository, output = Path(official_repo).resolve(), Path(output).resolve()
    required = repository / "create_datasets/urbancars/gen_urbancars.py"
    if not required.is_file():
        raise FileNotFoundError(required)
    if any(split not in {"train", "val", "test"} for split in splits):
        raise ValueError("Native generation supports train, val and test")
    if min(num_train, num_val, num_test, image_size) <= 0:
        raise ValueError("Native generation sizes must be positive")
    assets = output.parent / f"{output.stem}_native"
    temporary = output.with_suffix(output.suffix + ".partial")
    for existing in (output, temporary, assets):
        if existing.exists():
            raise FileExistsError(f"Native export destination already exists: {existing}. Choose a new output path to preserve the previous export.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with _repository_context(repository):
        native = importlib.import_module("create_datasets.urbancars.gen_urbancars")
        crop = native.crop_mask_and_img
        rescale = native.rescale_cropped_mask_and_img
        with temporary.open("w", encoding="utf-8") as sink:
            for split in splits:
                ratio = 0.95 if split == "train" else 0.5
                args = Namespace(
                    split=split,
                    meta_data_fpath=str(repository / "create_datasets/urbancars/metadata/urbancars/meta_data.json"),
                    gen_data_dir=str(assets / split),
                    num_train=num_train,
                    num_val=num_val,
                    num_test=num_test,
                    target_image_size=image_size,
                    bg_ratio=ratio,
                    co_occur_obj_ratio=ratio,
                    num_workers=0,
                )
                generator = native.UrbanCarsDataGen(args)
                generator.setup()
                per_class = {"train": num_train, "val": num_val, "test": num_test}[split]
                for y, bg, co in generator._composition_generator():
                    y_name = generator.obj_dict_list[y]["name"]
                    bg_name = generator.bg_dict_list[bg]["name"]
                    co_name = generator.co_occur_obj_dict_list[co]["name"]
                    count = max(1, int(per_class * (ratio if y == bg else 1 - ratio) * (ratio if y == co else 1 - ratio)))
                    group_name = f"obj-{y_name}_bg-{bg_name}_co_occur_obj-{co_name}"
                    car_loader = generator.obj_cat_name_to_iter_loader[y_name]
                    bg_loader = generator.bg_cat_name_to_iter_loader[bg_name]
                    co_loader = generator.co_occur_obj_cat_name_to_iter_loader[co_name]
                    for index in range(count):
                        car_record = next(car_loader)
                        car_mask, car_image = crop(car_record["mask"].squeeze(0), car_record["image"].squeeze(0))
                        car_mask, car_image = rescale(
                            cropped_mask=car_mask,
                            cropped_img=car_image,
                            scale=generator.obj_scale,
                            target_side_size=image_size,
                            object_center_pos=generator.object_center_pos,
                        )
                        bg_image = next(bg_loader).squeeze(0)
                        if tuple(bg_image.shape) != (3, image_size, image_size):
                            raise ValueError(
                                f"Official Places loader returned canvas {tuple(bg_image.shape)}; "
                                f"requested (3, {image_size}, {image_size}). "
                                "Prepare backgrounds at the requested native size or use --image-size 256 "
                                "with the official 256-pixel background assets."
                            )
                        co_image, co_mask = next(co_loader)
                        co_mask, co_image = crop(co_mask.squeeze(0), co_image.squeeze(0))
                        co_mask, co_image = rescale(
                            cropped_mask=co_mask,
                            cropped_img=co_image,
                            scale=generator.co_occur_obj_scale,
                            target_side_size=image_size,
                            object_center_pos=generator.co_occur_obj_center_pos,
                        )
                        mixed = co_mask * co_image + (1 - co_mask) * bg_image
                        image = car_mask * car_image + (1 - car_mask) * mixed
                        directory = assets / split / group_name / f"{index:05d}"
                        paths = {
                            "image": directory / "image.jpg",
                            "foreground": directory / "foreground.png",
                            "foreground_mask": directory / "foreground_mask.png",
                            "background": directory / "background.png",
                            "coobject": directory / "coobject.png",
                            "coobject_mask": directory / "coobject_mask.png",
                        }
                        for key, tensor in {"image": image, "foreground": car_image, "foreground_mask": car_mask, "background": bg_image, "coobject": co_image, "coobject_mask": co_mask}.items():
                            _save_tensor(tensor, paths[key], grayscale=key.endswith("mask"))
                        record = {
                            "source_id": f"urbancars/{split}/{group_name}/{index:05d}",
                            "split": split,
                            "label": y,
                            "background_label": bg,
                            "coobject_label": co,
                            "sampling_protocol": "official_UrbanCarsDataGen",
                            **{key: relative_asset(path, output) for key, path in paths.items()},
                        }
                        sink.write(json.dumps(record, sort_keys=True) + "\n")
                        sink.flush()
                del generator
    temporary.replace(output)
    return output
