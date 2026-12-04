"""Auditable scan, evaluation, depth-selection, and inference workflows."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch

from .config import ExperimentConfig
from .dynamics import (DynamicsCache, DynamicsConfig, DynamicsScanner,
                       records_from_batch, write_scan)
from .evaluation import evaluate_model, model_from_checkpoint
from .models import EvidenceReset
from .runtime import (DistributedContext, atomic_json, load_checkpoint, seed_everything, sha256_file)
from .training.common import dataset_for, make_loader, unique_sources


def dynamics_config(cfg: ExperimentConfig) -> DynamicsConfig:
    values = vars(cfg.dynamics).copy()
    values["candidate_layers"] = cfg.reset.candidate_layers
    values["score_mode"] = {"locality": "locality", "withdrawability": "withdrawability"}.get(
        cfg.reset.strategy, "joint")
    return DynamicsConfig(**values)


def scan_workflow(cfg: ExperimentConfig, *, checkpoint_path: str, split: str, output: str) -> Path:
    context = DistributedContext.initialize(cfg.device)
    try:
        seed_everything(cfg.seed, cfg.deterministic)
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint["kind"] == "reset":
            raise ValueError("Dynamics must be traced on the frozen source classifier")
        from .training.engine import _check_backbone_config
        _check_backbone_config(cfg, checkpoint)
        model, _ = model_from_checkpoint(checkpoint, context.device)
        dataset = dataset_for(cfg, split, paired=True)
        loader, _ = make_loader(dataset, cfg, context, train=False, scan=True)
        scanner = DynamicsScanner(model, dynamics_config(cfg))
        records = []
        for index, batch in enumerate(loader):
            result = scanner.scan(batch["image"].to(context.device), batch["reference"].to(context.device),
                                  batch["cue_mask"].to(context.device))
            rows = records_from_batch(batch["id"], result, batch["source_id"])
            for i, row in enumerate(rows):
                row.update(label=int(batch["label"][i]), group=int(batch["group"][i]),
                           aligned=bool(batch["aligned"][i]), cue_type=batch["cue_type"][i])
            records.extend(rows)
            if context.primary and index % max(1, cfg.log_every) == 0:
                print(f"scan split={split} batch={index+1}/{len(loader)} rank_records={len(records)}", flush=True)
        gathered = [row for shard in context.gather(records) for row in shard]
        gathered.sort(key=lambda row: row["id"])
        metadata = {"manifest_fingerprint": dataset.fingerprint, "checkpoint_sha256": sha256_file(checkpoint_path),
                    "split": split, "transform": dataset.transform_spec, "dynamics_config": dynamics_config(cfg).to_dict(),
                    "backbone": cfg.backbone.name, "seed": cfg.seed,
                    "layers": [{"index": spec.index, "name": spec.name, "kind": spec.kind,
                                "channels": spec.channels} for spec in model.layer_specs]}
        if context.primary:
            write_scan(output, gathered, metadata)
        context.barrier()
        return Path(output)
    finally:
        context.close()


def evaluate_workflow(cfg: ExperimentConfig, *, checkpoint_path: str, split: str, output: str,
                      mode: str = "dynamic", paired_metrics: bool = False,
                      cache_path: str | None = None, fixed_layer: int | None = None) -> Path:
    context = DistributedContext.initialize(cfg.device)
    try:
        seed_everything(cfg.seed, cfg.deterministic)
        checkpoint = load_checkpoint(checkpoint_path)
        model, saved_cfg = model_from_checkpoint(checkpoint, context.device)
        from .training.engine import _check_backbone_config
        _check_backbone_config(cfg, checkpoint)
        analysis_mode = mode in {"oracle", "input_removal"}
        dataset = dataset_for(cfg, split, paired=analysis_mode)
        evaluated_dataset = dataset if isinstance(model, EvidenceReset) or analysis_mode else unique_sources(dataset)
        loader, _ = make_loader(evaluated_dataset, cfg, context, train=False)
        cache = None
        if cache_path:
            if not isinstance(model, EvidenceReset):
                raise ValueError("Layer-label diagnostics require an Evidence Reset checkpoint")
            cache_dataset = dataset_for(cfg, split, paired=True)
            cache = DynamicsCache(cache_path, expected_metadata={
                "split": split, "manifest_fingerprint": cache_dataset.fingerprint,
                "transform": dataset.transform_spec,
                "dynamics_config": dynamics_config(saved_cfg).to_dict(),
                "checkpoint_sha256": checkpoint["provenance"]["backbone_checkpoint_sha256"]})
            cache.require_ids([r["id"] for r in cache_dataset.records])
        if mode == "dynamic" and isinstance(model, EvidenceReset):
            trained = saved_cfg.reset.strategy
            if trained in {"fixed", "random", "without_no_reset"}:
                mode = trained
                if fixed_layer is None:
                    fixed_layer = saved_cfg.reset.fixed_layer
        result = evaluate_model(model, loader, context, cfg, mode=mode,
                                cache=cache if analysis_mode else None,
                                fixed_layer=fixed_layer, paired_metrics=paired_metrics and analysis_mode,
                                allow_missing_groups=analysis_mode)
        result["evaluation_population"] = "approved_image_cue_pairs" if analysis_mode else "complete_original_split"
        if paired_metrics and not analysis_mode:
            paired_dataset = dataset_for(cfg, split, paired=True)
            full_sources = {record["source_id"]: (record["label"], record["group"])
                            for record in dataset.records}
            if any(full_sources.get(record["source_id"]) != (record["label"], record["group"])
                   for record in paired_dataset.records):
                raise ValueError("Paired diagnostics contain a source absent or inconsistent in the complete split")
            paired_loader, _ = make_loader(paired_dataset, cfg, context, train=False)
            diagnostics = evaluate_model(model, paired_loader, context, cfg, mode=mode, cache=cache,
                fixed_layer=fixed_layer, paired_metrics=True, allow_missing_groups=True)
            result["paired_analysis"] = diagnostics
            for key, value in diagnostics["metrics"].items():
                if key.startswith("ncr") or key in {"no_reset_precision", "layer_target_accuracy",
                    "layer_error_actionable_selected", "actionable_missed_reset_rate"}:
                    result["metrics"][key] = value
            result["paired_manifest_fingerprint"] = paired_dataset.fingerprint
            result["paired_population_count"] = len(paired_dataset)
            result["paired_population_coverage"] = len(paired_dataset) / len(evaluated_dataset)
            result["paired_diagnostics"] = True
        result.update(checkpoint_sha256=sha256_file(checkpoint_path), split=split,
                      manifest_fingerprint=dataset.fingerprint, seed=saved_cfg.seed,
                      backbone=saved_cfg.backbone.name, cue_type=cfg.data.cue_type,
                      method=saved_cfg.reset.strategy if isinstance(model, EvidenceReset)
                      else checkpoint.get("extra", {}).get("method", "erm"),
                      expected_groups=cfg.data.expected_groups)
        if context.primary:
            atomic_json(output, result)
            print(result["metrics"], flush=True)
        return Path(output)
    finally:
        context.close()


def fixed_layer_sweep(cfg: ExperimentConfig, *, backbone_checkpoint: str, train_cache: str,
                      layers: list[int] | None = None, output: str | None = None) -> Path:
    from .training.engine import train_reset

    if int(__import__("os").environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Launch fixed-layer sweeps as a single process; individual runs support torchrun")
    checkpoint = load_checkpoint(backbone_checkpoint)
    model, _ = model_from_checkpoint(checkpoint, torch.device("cpu"))
    candidates = cfg.reset.candidate_layers or model.candidate_layers
    layers = layers or list(candidates)
    if not layers or any(layer not in candidates for layer in layers) or len(set(layers)) != len(layers):
        raise ValueError("Fixed-layer sweep contains invalid or repeated candidate depths")
    del model
    root = Path(output or Path(cfg.output_dir) / "fixed_sweep")
    results = []
    for layer in layers:
        run_cfg = deepcopy(cfg)
        run_cfg.output_dir = str(root / f"layer_{layer:02d}")
        run_cfg.reset.strategy = "fixed"
        run_cfg.reset.fixed_layer = layer
        path = train_reset(run_cfg, backbone_checkpoint=backbone_checkpoint, train_cache=train_cache)
        import json
        metrics = json.loads((path.parent / "validation_best.json").read_text())["metrics"]
        results.append({"layer": layer, "checkpoint": str(path.resolve()), "metrics": metrics,
                        "checkpoint_sha256": sha256_file(path)})
        atomic_json(root / "validation_candidates.json", {"selection_split": "val", "candidates": results})
    chosen = max(results, key=lambda row: (row["metrics"][cfg.selection_metric],
                                           row["metrics"]["accuracy"], -row["layer"]))
    result = {"selection_split": "val", "selection_metric": cfg.selection_metric, "selected": chosen,
              "candidates": results, "seed": cfg.seed, "training_budget_per_layer": cfg.reset.epochs,
              "backbone_checkpoint_sha256": sha256_file(backbone_checkpoint)}
    target = root / "selection.json"
    atomic_json(target, result)
    return target


@torch.no_grad()
def infer_image(*, checkpoint_path: str, image_path: str, mask_path: str,
                device: str, output: str) -> Path:
    from PIL import Image
    from .data.transforms import PairedTransform

    checkpoint = load_checkpoint(checkpoint_path)
    context = DistributedContext.initialize(device)
    try:
        model, cfg = model_from_checkpoint(checkpoint, context.device)
        if not isinstance(model, EvidenceReset):
            raise ValueError("Single-image reset inference requires an Evidence Reset checkpoint")
        with Image.open(image_path) as stream:
            image = stream.convert("RGB")
        with Image.open(mask_path) as stream:
            mask = stream.convert("L")
        values = PairedTransform(image_size=cfg.data.image_size, training=False)(image, mask, None, seed=cfg.seed)
        images = values["image"].unsqueeze(0).to(context.device)
        masks = values["cue_mask"].unsqueeze(0).to(context.device)
        selected = None
        if cfg.reset.strategy == "fixed":
            selected = torch.tensor([cfg.reset.fixed_layer], device=context.device)
        elif cfg.reset.strategy == "without_no_reset":
            selected = model.target_to_layer(model.selector(images, masks)[:, :-1].argmax(1))
        elif cfg.reset.strategy == "random":
            from .evaluation import forced_layers
            selected = forced_layers(model, "random", [sha256_file(image_path)], context.device, seed=cfg.seed)
        result = model(images, masks, selected_layers=selected)
        probabilities = result.logits.softmax(-1)[0].cpu().tolist()
        selector_probabilities = result.selector_logits.softmax(-1)[0].cpu().tolist()
        payload = {"prediction": int(result.logits.argmax(-1)), "probabilities": probabilities,
                   "selected_layer": int(result.selected_layers[0]),
                   "selector_probabilities": selector_probabilities,
                   "selector_classes": [*model.candidate_layers, -1],
                   "checkpoint_sha256": sha256_file(checkpoint_path),
                   "image_sha256": sha256_file(image_path), "mask_sha256": sha256_file(mask_path)}
        if context.primary:
            atomic_json(output, payload)
        return Path(output)
    finally:
        context.close()
