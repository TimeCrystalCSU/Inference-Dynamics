"""Re-score recorded traces and aggregate measured run outputs."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .config import ExperimentConfig
from .dynamics import (DynamicsCache, choose_reset_layers, resetability_score,
                       stable_lock_onset, write_scan)
from .runtime import atomic_json, sha256_file
from .workflows import dynamics_config


def rescore_cache(cfg: ExperimentConfig, *, cache_path: str, output: str) -> Path:
    cache = DynamicsCache(cache_path)
    settings = dynamics_config(cfg)
    if settings.epsilon != cache.metadata["dynamics_config"]["epsilon"]:
        raise ValueError("Changing epsilon requires a new scan; cached ratios and locality use the original tolerance")
    if cache.metadata.get("backbone", cfg.backbone.name) != cfg.backbone.name:
        raise ValueError("Re-scoring configuration names a different backbone")
    rows = list(cache.records.values())
    layers = rows[0]["layer_ids"]
    if any(row["layer_ids"] != layers for row in rows):
        raise ValueError("All traces must share the same network cuts")
    locality = torch.tensor([[float("nan") if v is None else v for v in row["locality"]] for row in rows])
    withdrawal = torch.tensor([[float("nan") if v is None else v for v in row["withdrawability"]] for row in rows])
    delta = torch.tensor([row["delta"] for row in rows])
    units = torch.tensor([row["mask_units"] for row in rows])
    relevant = (delta >= settings.relevance_threshold) & (delta > settings.epsilon) & (units[:, 0] > 0)
    lock = stable_lock_onset(withdrawal, layers, settings.withdrawability_threshold, settings.persistence, relevant)
    scores = resetability_score(locality, withdrawal, settings.score_mode)
    candidates = settings.candidate_layers or [layer for layer in layers if layer != 0]
    target, reasons = choose_reset_layers(scores, lock, relevant, units, layers, candidates, settings.min_reset_score)
    for i, row in enumerate(rows):
        row.update(relevant=bool(relevant[i]), stable_lock=bool(lock[i] >= 0), lock_layer=int(lock[i]),
                   target_layer=int(target[i]), reason=reasons[i], resetability=scores[i].tolist())
    metadata = deepcopy(cache.metadata)
    metadata["dynamics_config"] = settings.to_dict()
    metadata["parent_scan_sha256"] = sha256_file(cache_path)
    return write_scan(output, rows, metadata)


def aggregate_reports(paths: list[str], output: str) -> Path:
    if not paths:
        raise ValueError("At least one evaluation report is required")
    groups = defaultdict(list)
    for path in paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        required = {"metrics", "seed", "backbone", "method", "mode", "split", "evaluation_population"}
        if required - report.keys():
            raise ValueError(f"Incomplete evaluation report: {path}")
        key = tuple(report.get(field) for field in ("backbone", "cue_type", "method", "mode", "split", "evaluation_population"))
        groups[key].append((report, path))
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_names = ["accuracy", "worst_group_accuracy", "aligned_accuracy", "ncr", "reset_rate"]
    rows = []
    for key, values in sorted(groups.items(), key=lambda item: str(item[0])):
        seeds = [report["seed"] for report, _ in values]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Repeated seed in one experimental condition: {key}")
        if len({report["num_records"] for report, _ in values}) != 1:
            raise ValueError("Runs in one condition have different classification populations")
        def population(report, paired=False):
            holder = report.get("paired_analysis") if paired else report
            if holder is None:
                return None
            if "records" not in holder:
                raise ValueError("Aggregated reports must include their source-level prediction records")
            rows = holder["records"]
            if len({row["id"] for row in rows}) != len(rows):
                raise ValueError("A report contains repeated prediction IDs")
            return tuple(sorted((row["id"], row["source_id"], row["label"], row["group"],
                                 row["aligned"], row["cue_type"]) for row in rows))
        if len({population(report) for report, _ in values}) != 1:
            raise ValueError("Runs in one condition have different source populations or labels")
        if len({population(report, paired=True) for report, _ in values}) != 1:
            raise ValueError("Runs in one condition have different paired diagnostic populations")
        paired_fingerprints = {report.get("paired_manifest_fingerprint") for report, _ in values}
        if len(paired_fingerprints) != 1:
            raise ValueError("Paired reference definitions differ across runs in one condition")
        row = dict(zip(("backbone", "cue_type", "method", "mode", "split", "population"), key))
        row.update(seeds=sorted(seeds), num_runs=len(values), num_records=values[0][0]["num_records"],
                   source_reports=[str(Path(path).resolve()) for _, path in values], metrics={})
        for metric in metric_names:
            observed = [report["metrics"].get(metric) for report, _ in values]
            if all(value is not None for value in observed):
                array = np.asarray(observed, dtype=float)
                row["metrics"][metric] = {"mean": float(array.mean()),
                    "std": float(array.std(ddof=1)) if len(array) > 1 else None,
                    "num_runs": len(array), "values": observed}
            else:
                row["metrics"][metric] = {"mean": None, "std": None,
                                           "num_runs": sum(value is not None for value in observed)}
        rows.append(row)
    target = output_dir / "run_summary.json"
    atomic_json(target, {"standard_deviation": "sample_ddof_1", "conditions": rows})
    with (output_dir / "run_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["backbone", "cue_type", "method", "mode", "split", "population", "num_runs", "num_records"]
        columns = fields + [f"{metric}_{stat}" for metric in metric_names for stat in ("mean", "std")]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            flat = {field: row[field] for field in fields}
            for metric in metric_names:
                flat.update({f"{metric}_{stat}": row["metrics"][metric][stat] for stat in ("mean", "std")})
            writer.writerow(flat)
    return target


@torch.no_grad()
def profile_checkpoint(cfg: ExperimentConfig, *, checkpoint_path: str, output: str,
                       repetitions: int = 100, warmup: int = 10) -> Path:
    import time
    from .evaluation import forced_layers, model_from_checkpoint
    from .models import EvidenceReset
    from .runtime import DistributedContext, environment_record, load_checkpoint, seed_everything
    from .training.common import dataset_for, make_loader

    if repetitions < 2 or warmup < 1:
        raise ValueError("Profiling requires warmup>=1 and repetitions>=2")
    context = DistributedContext.initialize(cfg.device)
    try:
        if context.world_size != 1:
            raise ValueError("Latency profiling runs in one process")
        seed_everything(cfg.seed, cfg.deterministic)
        checkpoint = load_checkpoint(checkpoint_path)
        from .training.engine import _check_backbone_config
        _check_backbone_config(cfg, checkpoint)
        model, saved_cfg = model_from_checkpoint(checkpoint, context.device)
        dataset = dataset_for(cfg, "val", paired=False)
        loader, _ = make_loader(dataset, cfg, context, train=False)
        batch = next(iter(loader))
        images, masks = batch["image"].to(context.device), batch["cue_mask"].to(context.device)
        is_reset = isinstance(model, EvidenceReset)
        backbone = model.backbone if is_reset else model

        def run_reset():
            mode = saved_cfg.reset.strategy if saved_cfg.reset.strategy in {
                "fixed", "random", "without_no_reset"} else "dynamic"
            layers = forced_layers(model, mode, batch["id"], context.device,
                fixed_layer=saved_cfg.reset.fixed_layer, seed=saved_cfg.seed, images=images, masks=masks)
            return model(images, masks, selected_layers=layers)

        def measure(function):
            for _ in range(warmup):
                function()
            if context.device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(repetitions):
                start = time.perf_counter()
                function()
                if context.device.type == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1000)
            return {"mean_ms_per_batch": float(np.mean(times)), "median_ms_per_batch": float(np.median(times)),
                    "p95_ms_per_batch": float(np.quantile(times, .95)), "images_per_second": len(images) * 1000 / float(np.mean(times)),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated() if context.device.type == "cuda" else None}

        result = {"environment": environment_record(), "batch_size": len(images), "image_size": cfg.data.image_size,
                  "warmup": warmup, "repetitions": repetitions, "source_ids": batch["source_id"],
                  "backbone": measure(lambda: backbone(images)), "checkpoint_sha256": sha256_file(checkpoint_path)}
        if is_reset:
            result["evidence_reset"] = measure(run_reset)
            result["selected_layers"] = run_reset().selected_layers.tolist()
            result["strategy"] = saved_cfg.reset.strategy
            result["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        atomic_json(output, result)
        return Path(output)
    finally:
        context.close()
