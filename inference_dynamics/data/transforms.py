"""Joint geometry for an image, its reference, and its cue support."""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
from PIL import Image, ImageOps

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class TransformSpec:
    image_size: int = 224
    training: bool = False
    resize_ratio: float = 256 / 224
    crop_scale: tuple[float, float] = (0.7, 1.0)
    crop_ratio: tuple[float, float] = (0.75, 4 / 3)
    horizontal_flip_probability: float = 0.5
    interpolation: str = "bilinear"
    mask_interpolation: str = "bilinear_float32_positive_support"
    normalize_mean: tuple[float, float, float] = IMAGENET_MEAN
    normalize_std: tuple[float, float, float] = IMAGENET_STD
    version: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


def item_seed(seed: int, epoch: int, record_id: str) -> int:
    payload = f"{seed}\0{epoch}\0{record_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def rgb_tensor(image: Image.Image, normalize: bool = True) -> torch.Tensor:
    array = np.array(image.convert("RGB"), dtype=np.float32, copy=True) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    if normalize:
        mean = tensor.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = tensor.new_tensor(IMAGENET_STD).view(3, 1, 1)
        tensor = (tensor - mean) / std
    return tensor


def _training_box(width: int, height: int, rng: random.Random, spec: TransformSpec) -> tuple[int, int, int, int]:
    area = width * height
    for _ in range(10):
        target_area = area * rng.uniform(*spec.crop_scale)
        ratio = math.exp(rng.uniform(math.log(spec.crop_ratio[0]), math.log(spec.crop_ratio[1])))
        crop_width = round(math.sqrt(target_area * ratio))
        crop_height = round(math.sqrt(target_area / ratio))
        if 0 < crop_width <= width and 0 < crop_height <= height:
            left = rng.randint(0, width - crop_width)
            top = rng.randint(0, height - crop_height)
            return left, top, left + crop_width, top + crop_height
    ratio = width / height
    if ratio < spec.crop_ratio[0]:
        crop_width, crop_height = width, round(width / spec.crop_ratio[0])
    elif ratio > spec.crop_ratio[1]:
        crop_height, crop_width = height, round(height * spec.crop_ratio[1])
    else:
        crop_width, crop_height = width, height
    left, top = (width - crop_width) // 2, (height - crop_height) // 2
    return left, top, left + crop_width, top + crop_height


class PairedTransform:
    def __init__(self, image_size: int = 224, training: bool = False):
        if image_size < 16:
            raise ValueError("image_size must be at least 16")
        self.spec = TransformSpec(image_size=image_size, training=training)

    def __call__(
        self,
        image: Image.Image,
        mask: Image.Image,
        reference: Image.Image | None = None,
        *,
        seed: int = 0,
    ) -> dict[str, torch.Tensor]:
        if image.size != mask.size or (reference is not None and reference.size != image.size):
            raise ValueError("Image, cue mask and reference must have identical source geometry")
        images = [image.convert("RGB"), mask.convert("F")]
        if reference is not None:
            images.append(reference.convert("RGB"))
        spec, rng = self.spec, random.Random(seed)
        if spec.training:
            box = _training_box(*image.size, rng, spec)
            images = [im.crop(box) for im in images]
            images = [im.resize((spec.image_size, spec.image_size), Image.Resampling.BILINEAR) for im in images]
            if rng.random() < spec.horizontal_flip_probability:
                images = [ImageOps.mirror(im) for im in images]
        else:
            width, height = image.size
            short = round(spec.image_size * spec.resize_ratio)
            if width <= height:
                size = short, int(short * height / width)
            else:
                size = int(short * width / height), short
            images = [im.resize(size, Image.Resampling.BILINEAR) for im in images]
            left, top = round((size[0] - spec.image_size) / 2), round((size[1] - spec.image_size) / 2)
            box = left, top, left + spec.image_size, top + spec.image_size
            images = [im.crop(box) for im in images]
        mask_array = np.array(images[1], dtype=np.float32, copy=True)
        output = {
            "image": rgb_tensor(images[0]),
            "cue_mask": torch.from_numpy((mask_array > 0).astype(np.float32)).unsqueeze(0),
        }
        if reference is not None:
            output["reference"] = rgb_tensor(images[2])
        return output
