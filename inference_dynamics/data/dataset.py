"""Manifest-backed classification and paired-intervention datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .manifest import QUALITY_FIELDS, read_manifest, resolve_asset, sha256_file
from .transforms import PairedTransform, item_seed


class ManifestDataset(Dataset):
    def __init__(
        self,
        manifest: str | Path,
        split: str | None = None,
        image_size: int = 224,
        require_reference: bool = True,
        training: bool = False,
        seed: int = 17,
        cue_type: str | None = None,
    ):
        self.manifest = Path(manifest).resolve()
        self.require_reference = require_reference
        self.training = training
        self.seed = seed
        self.epoch = 0
        self.transform = PairedTransform(image_size=image_size, training=training)
        self.transform_spec = self.transform.spec.to_dict()
        self.records = [
            record for record in read_manifest(self.manifest, check_reference_assets=require_reference)
            if (split is None or record["split"] == split)
            and (cue_type is None or record["cue_type"] == cue_type)
        ]
        if not self.records:
            raise ValueError(f"No records match split={split}, cue_type={cue_type}")
        if require_reference:
            for record in self.records:
                if not record.get("reference"):
                    raise ValueError(f"Record {record['id']} has no reference")
                failed = [key for key in QUALITY_FIELDS if record["quality"].get(key) is not True]
                if failed:
                    raise ValueError(f"Record {record['id']} requires quality approval: {failed}")
                for field, expected in record["quality"].get("asset_sha256", {}).items():
                    if field not in ("image", "reference", "cue_mask"):
                        raise ValueError(f"Unknown approved asset field {field}")
                    if sha256_file(resolve_asset(self.manifest, record[field])) != expected:
                        raise ValueError(f"Record {record['id']} changed since quality approval: {field}")
        self.labels = [record["label"] for record in self.records]
        self.groups = [record["group"] for record in self.records]
        self.ids = [record["id"] for record in self.records]
        self.num_groups = max(self.groups) + 1
        metadata = {
            "transform": self.transform.spec.to_dict(),
            "split": split,
            "cue_type": cue_type,
            "require_reference": require_reference,
        }
        digest = hashlib.sha256(self.manifest.read_bytes())
        digest.update(json.dumps(metadata, sort_keys=True).encode())
        for record in self.records:
            for field in ("image", "reference", "cue_mask"):
                if field == "reference" and not require_reference:
                    continue
                if record.get(field):
                    asset = resolve_asset(self.manifest, record[field])
                    stat = asset.stat()
                    digest.update(f"{field}\0{asset}\0{stat.st_size}\0{stat.st_mtime_ns}\0".encode())
        self.fingerprint = digest.hexdigest()

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        with Image.open(resolve_asset(self.manifest, record["image"])) as stream:
            image = stream.convert("RGB")
        if record.get("cue_mask"):
            with Image.open(resolve_asset(self.manifest, record["cue_mask"])) as stream:
                mask = stream.convert("L")
        else:
            mask = Image.new("L", image.size, 0)
        reference = None
        if self.require_reference:
            with Image.open(resolve_asset(self.manifest, record["reference"])) as stream:
                reference = stream.convert("RGB")
        output = self.transform(image, mask, reference, seed=item_seed(self.seed, self.epoch, record["id"]))
        output.update({key: record[key] for key in ("id", "source_id", "label", "group", "aligned", "cue_type")})
        return output
