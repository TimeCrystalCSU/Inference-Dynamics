"""Strict configuration loading with recorded overrides."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    manifest: str = "data/waterbirds/manifest.jsonl"
    paired_manifest: str | None = "data/waterbirds/paired.jsonl"
    image_size: int = 224
    workers: int = 4
    batch_size: int = 32
    eval_batch_size: int = 32
    scan_batch_size: int = 8
    expected_groups: list[int] = field(default_factory=lambda: [0, 1, 2, 3])
    cue_type: str | None = "background"


@dataclass
class BackboneConfig:
    name: str = "resnet50"
    num_classes: int = 2
    pretrained: bool = True
    mask_threshold: float = 0.5


@dataclass
class OptimConfig:
    epochs: int = 50
    optimizer: str = "sgd"
    lr: float = 0.001
    weight_decay: float = 0.0001
    momentum: float = 0.9
    warmup_epochs: int = 5
    min_lr_ratio: float = 0.01
    accumulation_steps: int = 1
    grad_clip: float = 5.0
    precision: str = "bf16"


@dataclass
class ResetConfig:
    epochs: int = 30
    lr: float = 0.0001
    weight_decay: float = 0.0001
    selector_width: int = 32
    reset_width: int = 128
    reset_blocks: int = 2
    reset_heads: int = 4
    dropout: float = 0.0
    candidate_layers: list[int] | None = None
    lambda_cls: float = 1.0
    lambda_feat: float = 0.01
    lambda_pred: float = 1.0
    lambda_sel: float = 1.0
    strategy: str = "dynamic"
    fixed_layer: int | None = None


@dataclass
class AnalysisConfig:
    relevance_threshold: float = 0.1
    withdrawability_threshold: float = 0.2
    persistence: int = 2
    min_reset_score: float = 0.05
    epsilon: float = 1e-8


@dataclass
class ExperimentConfig:
    seed: int = 17
    device: str = "cuda"
    output_dir: str = "runs/waterbirds_resnet50/seed17"
    deterministic: bool = True
    log_every: int = 20
    selection_metric: str = "worst_group_accuracy"
    groupdro_eta: float = 0.01
    jtt_upweight: float = 100.0
    data: DataConfig = field(default_factory=DataConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    reset: ResetConfig = field(default_factory=ResetConfig)
    dynamics: AnalysisConfig = field(default_factory=AnalysisConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if self.backbone.name not in {"resnet50", "vit_b_16"}:
            raise ValueError("backbone.name must be resnet50 or vit_b_16")
        if self.backbone.num_classes < 2 or self.data.image_size < 32:
            raise ValueError("At least two classes and image_size >= 32 are required")
        if self.backbone.pretrained and self.backbone.name == "vit_b_16" and self.data.image_size != 224:
            raise ValueError("Pretrained ViT-B/16 uses image_size=224")
        if self.optim.precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("precision must be fp32, fp16, or bf16")
        for value in [self.optim.epochs, self.reset.epochs, self.optim.accumulation_steps,
                      self.data.batch_size, self.data.eval_batch_size, self.data.scan_batch_size]:
            if not isinstance(value, int) or value < 1:
                raise ValueError("Epochs, accumulation, and batch sizes must be positive integers")
        if self.optim.warmup_epochs < 0 or self.data.workers < 0:
            raise ValueError("Warmup epochs and workers must be nonnegative")
        if not 0 < self.backbone.mask_threshold <= 1:
            raise ValueError("mask_threshold must lie in (0,1]")
        if min(self.optim.lr, self.reset.lr, self.optim.grad_clip) <= 0:
            raise ValueError("Learning rates and grad_clip must be positive")
        if min(self.optim.weight_decay, self.reset.weight_decay) < 0:
            raise ValueError("Weight decay must be nonnegative")
        if not 0 <= self.optim.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must lie in [0,1]")
        if self.selection_metric not in {"worst_group_accuracy", "accuracy"}:
            raise ValueError("Unsupported checkpoint selection metric")
        if self.reset.strategy not in {"dynamic", "fixed", "random", "locality", "withdrawability", "without_no_reset"}:
            raise ValueError("Unsupported reset strategy")
        if self.reset.strategy == "fixed" and self.reset.fixed_layer is None:
            raise ValueError("Fixed reset training requires reset.fixed_layer")
        if min(self.reset.lambda_cls, self.reset.lambda_feat, self.reset.lambda_pred,
               self.reset.lambda_sel) < 0:
            raise ValueError("Loss weights must be nonnegative")
        if self.groupdro_eta <= 0 or self.jtt_upweight < 1:
            raise ValueError("Invalid GroupDRO or JTT parameters")


def _merge(base: dict, update: dict) -> dict:
    out = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _yaml_tree(path: Path, chain: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in chain:
        raise ValueError("Configuration inheritance contains a cycle")
    obj = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    parent = obj.pop("extends", None)
    if parent:
        return _merge(_yaml_tree(path.parent / parent, (*chain, path)), obj)
    return obj


def from_dict(values: dict[str, Any]) -> ExperimentConfig:
    values = deepcopy(values)
    kinds = {"data": DataConfig, "backbone": BackboneConfig, "optim": OptimConfig,
             "reset": ResetConfig, "dynamics": AnalysisConfig}
    allowed = {f.name for f in fields(ExperimentConfig)}
    extra = set(values) - allowed
    if extra:
        raise ValueError(f"Unknown configuration keys: {sorted(extra)}")
    for key, cls in kinds.items():
        if key in values:
            if not isinstance(values[key], dict):
                raise ValueError(f"{key} must be a mapping")
            extra = set(values[key]) - {f.name for f in fields(cls)}
            if extra:
                raise ValueError(f"Unknown {key} configuration keys: {sorted(extra)}")
            values[key] = cls(**values[key])
    cfg = ExperimentConfig(**values)
    cfg.validate()
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    values = _merge(ExperimentConfig().to_dict(), _yaml_tree(Path(path)))
    for expression in overrides or []:
        if "=" not in expression:
            raise ValueError("Overrides must have key=value form")
        key, raw = expression.split("=", 1)
        target = values
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                raise ValueError(f"Unknown override: {key}")
            target = target[part]
        if parts[-1] not in target:
            raise ValueError(f"Unknown override: {key}")
        target[parts[-1]] = yaml.safe_load(raw)
    return from_dict(values)
