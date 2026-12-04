"""Shared loaders, optimization schedules, and complete restart state."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from ..config import ExperimentConfig
from ..data import ManifestDataset
from ..runtime import (DistributedContext, EpochSampler, EvaluationSampler, atomic_json,
                       atomic_torch_save, environment_record, rng_state, restore_rng)


def dataset_for(cfg: ExperimentConfig, split: str, paired: bool = False) -> ManifestDataset:
    manifest = cfg.data.paired_manifest if paired and cfg.data.paired_manifest else cfg.data.manifest
    return ManifestDataset(manifest, split=split, image_size=cfg.data.image_size,
                           require_reference=paired, training=False, seed=cfg.seed,
                           cue_type=cfg.data.cue_type)


def unique_sources(dataset: ManifestDataset) -> Subset:
    seen, indices = {}, []
    for index, record in enumerate(dataset.records):
        key = record.get("source_id", record["id"])
        signature = (record["image"], record["label"], record["group"])
        if key in seen:
            if seen[key] != signature:
                raise ValueError(f"Conflicting classification records for source {key}")
        else:
            seen[key] = signature
            indices.append(index)
    return Subset(dataset, indices)


def dataset_records(dataset: Dataset) -> list[dict]:
    if isinstance(dataset, Subset):
        parent = dataset_records(dataset.dataset)
        return [parent[i] for i in dataset.indices]
    return dataset.records


def make_loader(dataset: Dataset, cfg: ExperimentConfig, context: DistributedContext,
                train: bool, weights: torch.Tensor | None = None, scan: bool = False):
    if len(dataset) == 0:
        raise ValueError("The requested dataset split is empty")
    sampler = (EpochSampler(len(dataset), context, cfg.seed, weights=weights) if train
               else EvaluationSampler(len(dataset), context))
    batch_size = (cfg.data.scan_batch_size if scan else
                  cfg.data.batch_size if train else cfg.data.eval_batch_size)
    generator = torch.Generator().manual_seed(cfg.seed + context.rank)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                        num_workers=cfg.data.workers, pin_memory=context.device.type == "cuda",
                        persistent_workers=cfg.data.workers > 0, generator=generator)
    return loader, sampler


def optimizer_for(parameters, cfg: ExperimentConfig, reset: bool = False):
    parameters = [parameter for parameter in parameters if parameter.requires_grad]
    if not parameters:
        raise ValueError("No trainable parameters were found")
    if reset or cfg.optim.optimizer == "adamw":
        return torch.optim.AdamW(parameters, lr=cfg.reset.lr if reset else cfg.optim.lr,
                                 weight_decay=cfg.reset.weight_decay if reset else cfg.optim.weight_decay)
    if cfg.optim.optimizer != "sgd":
        raise ValueError("optimizer must be sgd or adamw")
    return torch.optim.SGD(parameters, lr=cfg.optim.lr, momentum=cfg.optim.momentum,
                           weight_decay=cfg.optim.weight_decay)


def cosine_schedule(optimizer, total_steps: int, warmup_steps: int, min_ratio: float):
    warmup_steps = min(warmup_steps, max(0, total_steps - 1))

    def scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def initialize_run(output: Path, cfg: ExperimentConfig, context: DistributedContext,
                   provenance: dict, resume: bool = False) -> None:
    if context.primary:
        if not resume and (output / "last.pt").exists():
            raise FileExistsError(f"A training run already exists at {output}; use --resume")
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "config.json", cfg.to_dict())
        atomic_json(output / "environment.json", environment_record())
        atomic_json(output / "provenance.json", provenance)
    context.barrier()


def save_training_state(output: Path, *, model, optimizer, scheduler, scaler,
                        epoch: int, step: int, best: float, improved: bool,
                        cfg: ExperimentConfig, context: DistributedContext,
                        kind: str, provenance: dict, extra: dict | None = None) -> None:
    random_states = context.gather(rng_state())
    if context.primary:
        value = {"format_version": 1, "kind": kind, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch, "step": step,
                 "best": best, "config": cfg.to_dict(), "rng_states": random_states,
                 "world_size": context.world_size, "provenance": provenance, "extra": extra or {}}
        atomic_torch_save(output / "last.pt", value)
        if improved:
            atomic_torch_save(output / "best.pt", value)
    context.barrier()


def resume_state(checkpoint: dict, *, model, optimizer, scheduler, scaler,
                 context: DistributedContext, provenance: dict) -> tuple[int, int, float]:
    if checkpoint["provenance"] != provenance:
        raise ValueError("Resume provenance differs from the current training inputs")
    if checkpoint["world_size"] != context.world_size:
        raise ValueError("Exact restart requires the original process count")
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    restore_rng(checkpoint["rng_states"][context.rank])
    return checkpoint["epoch"] + 1, checkpoint["step"], checkpoint["best"]
