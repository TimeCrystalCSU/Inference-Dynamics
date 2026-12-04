"""Backbone fitting and supervised Evidence Reset optimization."""

from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from ..config import ExperimentConfig
from ..dynamics import DynamicsCache
from ..evaluation import build_reset, evaluate_model, fresh_backbone, model_from_checkpoint
from ..models import reset_objective
from ..runtime import (DistributedContext, atomic_json, autocast_context, json_safe,
                       load_checkpoint, move_batch, seed_everything, sha256_file)
from .common import (cosine_schedule, dataset_for, dataset_records, initialize_run, make_loader,
                     optimizer_for, resume_state, save_training_state, unique_sources)
from .objectives import GroupDRO


def _wrap(model, context: DistributedContext, reset: bool = False):
    if context.world_size == 1:
        return model
    return DistributedDataParallel(model,
        device_ids=[context.device.index] if context.device.type == "cuda" else None,
        find_unused_parameters=reset, broadcast_buffers=False)


def _event(path: Path, context: DistributedContext, event: dict) -> None:
    if context.primary:
        text = json.dumps(json_safe(event), ensure_ascii=False, allow_nan=False)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")
        print(text, flush=True)


def _check_backbone_config(cfg: ExperimentConfig, checkpoint: dict) -> None:
    saved = checkpoint["config"]
    if (saved["backbone"]["name"] != cfg.backbone.name or
        saved["backbone"]["num_classes"] != cfg.backbone.num_classes or
        saved["data"]["image_size"] != cfg.data.image_size or
        saved["backbone"]["mask_threshold"] != cfg.backbone.mask_threshold):
        raise ValueError("Checkpoint backbone architecture or preprocessing differs from configuration")


def _target_classes(model, physical: torch.Tensor) -> torch.Tensor:
    return model.layer_to_target(physical)


def _training_layers(cfg: ExperimentConfig, model, cache: DynamicsCache, ids: list[str],
                     epoch: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    import hashlib

    target = cache.targets(ids, device=device)
    strategy = cfg.reset.strategy
    if strategy == "fixed":
        target.fill_(cfg.reset.fixed_layer)
    elif strategy == "random":
        target = torch.tensor([
            model.candidate_layers[int.from_bytes(hashlib.sha256(
                f"{cfg.seed}:{epoch}:{sample_id}".encode()).digest()[:8], "big") % len(model.candidate_layers)]
            for sample_id in ids], device=device)
    elif strategy == "without_no_reset":
        for i, sample_id in enumerate(ids):
            if target[i] < 0:
                record = cache[sample_id]
                scores = {layer: record["resetability"][j] for j, layer in enumerate(record["layer_ids"])}
                usable = [(float(scores[layer]), -layer, layer) for layer in model.candidate_layers
                          if scores.get(layer) is not None]
                target[i] = max(usable)[2] if usable else model.candidate_layers[0]
    for i, sample_id in enumerate(ids):
        if cache[sample_id]["mask_units"][0] == 0:
            target[i] = -1
    return target, _target_classes(model, target)


def _scan_metadata(cfg: ExperimentConfig, dataset, checkpoint_path: str | Path) -> dict:
    from ..workflows import dynamics_config
    return {"manifest_fingerprint": dataset.fingerprint,
            "checkpoint_sha256": sha256_file(checkpoint_path), "split": "train",
            "transform": dataset.transform_spec, "dynamics_config": dynamics_config(cfg).to_dict()}


def _fit(cfg: ExperimentConfig, context: DistributedContext, model, train_dataset, val_dataset,
         *, output: Path, kind: str, provenance: dict, method: str = "erm", cache=None,
         train_weights=None, resume: str | None = None) -> Path:
    is_reset = kind == "reset"
    loader, sampler = make_loader(train_dataset, cfg, context, train=True, weights=train_weights)
    val_loader, _ = make_loader(val_dataset, cfg, context, train=False)
    epochs = cfg.reset.epochs if is_reset else cfg.optim.epochs
    optimizer = optimizer_for(model.parameters(), cfg, reset=is_reset)
    updates_per_epoch = math.ceil(len(loader) / cfg.optim.accumulation_steps)
    scheduler = cosine_schedule(optimizer, epochs * updates_per_epoch,
                                cfg.optim.warmup_epochs * updates_per_epoch, cfg.optim.min_lr_ratio)
    scaler = torch.amp.GradScaler("cuda", enabled=context.device.type == "cuda" and cfg.optim.precision == "fp16")
    dro = GroupDRO(cfg.data.expected_groups, cfg.groupdro_eta).to(context.device) if method == "groupdro" else None
    start_epoch, global_step, best = 0, 0, -float("inf")
    if resume:
        checkpoint = load_checkpoint(resume)
        if checkpoint["config"] != cfg.to_dict():
            raise ValueError("Exact restart requires the saved configuration; use a new output for changed settings")
        start_epoch, global_step, best = resume_state(checkpoint, model=model, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler, context=context, provenance=provenance)
        if dro is not None:
            dro.load_state_dict(checkpoint["extra"]["groupdro"])
    initialize_run(output, cfg, context, provenance, resume=bool(resume))
    wrapped = _wrap(model, context, reset=is_reset)
    for epoch in range(start_epoch, epochs):
        epoch_start = time.perf_counter()
        sampler.set_epoch(epoch)
        model.train()
        window_size = cfg.data.batch_size * cfg.optim.accumulation_steps
        active_by_window = None
        if is_reset:
            record_order = dataset_records(train_dataset)
            index_order = list(iter(sampler))
            counts = []
            for start in range(0, len(index_order), window_size):
                ids = [record_order[i]["id"] for i in index_order[start:start+window_size]]
                layers, _ = _training_layers(cfg, model, cache, ids, epoch, context.device)
                counts.append(int((layers >= 0).sum()))
            active_by_window = torch.tensor(counts, device=context.device, dtype=torch.float32)
            if context.world_size > 1:
                dist.all_reduce(active_by_window)
        optimizer.zero_grad(set_to_none=True)
        totals, count = {}, 0
        has_gradients = False
        for batch_index, batch in enumerate(loader):
            batch = move_batch(batch, context.device)
            group_start = (batch_index // cfg.optim.accumulation_steps) * cfg.optim.accumulation_steps
            window_items = min(window_size, len(sampler) - group_start * cfg.data.batch_size)
            sample_weight = batch["label"].numel() / window_items
            last = batch_index + 1 == len(loader) or (batch_index + 1) % cfg.optim.accumulation_steps == 0
            sync = (wrapped.no_sync() if isinstance(wrapped, DistributedDataParallel) and not last
                    else contextlib.nullcontext())
            with sync, autocast_context(context.device, cfg.optim.precision):
                if is_reset:
                    physical, targets = _training_layers(cfg, model, cache, batch["id"], epoch, context.device)
                    output_batch = wrapped(batch["image"], batch["cue_mask"],
                                           selected_layers=physical, reference_images=batch["reference"])
                    with torch.no_grad():
                        reference_logits = model.backbone(batch["reference"])
                    result = reset_objective(output_batch, batch["label"], reference_logits, targets,
                        lambda_cls=cfg.reset.lambda_cls, lambda_feat=cfg.reset.lambda_feat,
                        lambda_pred=cfg.reset.lambda_pred, lambda_sel=cfg.reset.lambda_sel)
                    loss = result.total
                    components = {key: float(value.detach()) if isinstance(value, torch.Tensor) else value
                                  for key, value in result.as_dict().items()}
                    batch_active = (output_batch.selected_layers >= 0).sum().float()
                    if context.world_size > 1:
                        dist.all_reduce(batch_active)
                    window_active = active_by_window[batch_index // cfg.optim.accumulation_steps]
                    feature_weight = batch_active / window_active.clamp_min(1)
                    backward_loss = ((loss - cfg.reset.lambda_feat * result.feature) * sample_weight
                                     + cfg.reset.lambda_feat * result.feature * feature_weight)
                else:
                    logits = wrapped(batch["image"])
                    per_item = F.cross_entropy(logits.float(), batch["label"], reduction="none")
                    loss = dro(per_item, batch["group"]) if dro else per_item.mean()
                    components = {"loss": float(loss.detach())}
                    backward_loss = loss * sample_weight
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite objective at epoch={epoch}, batch={batch_index}")
                if loss.requires_grad:
                    scaler.scale(backward_loss).backward()
                    has_gradients = True
            size = batch["label"].numel()
            for key, value in components.items():
                totals[key] = totals.get(key, 0.0) + float(value) * size
            count += size
            if last:
                if has_gradients:
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], cfg.optim.grad_clip,
                        error_if_nonfinite=not scaler.is_enabled())
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        scheduler.step()
                        global_step += 1
                    if cfg.log_every > 0 and global_step % cfg.log_every == 0:
                        _event(output / "events.jsonl", context, {"type": "update", "epoch": epoch,
                            "step": global_step, "lr": optimizer.param_groups[0]["lr"],
                            "grad_norm": float(norm), **components})
                optimizer.zero_grad(set_to_none=True)
                has_gradients = False
        if context.world_size > 1:
            for buffer in model.buffers():
                dist.broadcast(buffer, src=0)
        mode = "dynamic"
        if is_reset and cfg.reset.strategy in {"fixed", "random", "without_no_reset"}:
            mode = cfg.reset.strategy
        validation = evaluate_model(model, val_loader, context, cfg, mode=mode,
            fixed_layer=cfg.reset.fixed_layer, paired_metrics=False)
        score = validation["metrics"][cfg.selection_metric]
        if score is None or not math.isfinite(score):
            raise ValueError("Validation metric is undefined; check group coverage")
        improved = score > best
        best = max(best, score)
        shards = context.gather({"totals": totals, "count": count})
        denominator = sum(shard["count"] for shard in shards)
        train_stats = {key: sum(shard["totals"].get(key, 0) for shard in shards) / denominator
                       for key in totals}
        _event(output / "events.jsonl", context, {"type": "epoch", "epoch": epoch, "step": global_step,
            "seconds": time.perf_counter() - epoch_start, "train": train_stats,
            "validation": validation["metrics"], "best": best})
        extra = {"method": method}
        if dro is not None:
            extra["groupdro"] = dro.state_dict()
        save_training_state(output, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            epoch=epoch, step=global_step, best=best, improved=improved, cfg=cfg, context=context,
            kind=kind, provenance=provenance, extra=extra)
        if context.primary:
            atomic_json(output / "validation_last.json", {k: v for k, v in validation.items() if k != "records"})
            if improved:
                atomic_json(output / "validation_best.json", validation)
    return output / "best.pt"


def train_backbone(cfg: ExperimentConfig, *, method: str = "erm", identify: str | None = None,
                   resume: str | None = None) -> Path:
    if method not in {"erm", "groupdro", "jtt"}:
        raise ValueError("method must be erm, groupdro, or jtt")
    context = DistributedContext.initialize(cfg.device)
    try:
        seed_everything(cfg.seed, cfg.deterministic)
        source_train = dataset_for(cfg, "train")
        source_val = dataset_for(cfg, "val")
        train_data, val_data = unique_sources(source_train), unique_sources(source_val)
        output = Path(cfg.output_dir) / method
        provenance = {"method": method, "train_fingerprint": source_train.fingerprint,
                      "val_fingerprint": source_val.fingerprint,
                      "train_source_ids": sorted({r["source_id"] for r in dataset_records(train_data)})}
        weights = None
        if method == "groupdro":
            groups = torch.tensor([r["group"] for r in dataset_records(train_data)])
            support = {group: int((groups == group).sum()) for group in cfg.data.expected_groups}
            if any(value == 0 for value in support.values()):
                raise ValueError("GroupDRO training requires all declared groups")
            weights = torch.tensor([1.0 / support[int(group)] for group in groups])
        if method == "jtt":
            if not identify:
                raise ValueError("JTT requires --identify from a separate initial ERM run")
            initial_checkpoint = load_checkpoint(identify)
            _check_backbone_config(cfg, initial_checkpoint)
            if initial_checkpoint.get("provenance", {}).get("train_source_ids") != provenance["train_source_ids"]:
                raise ValueError("JTT identification must use the same training source population")
            initial, _ = model_from_checkpoint(initial_checkpoint, context.device)
            train_loader, _ = make_loader(train_data, cfg, context, train=False)
            predictions = evaluate_model(initial, train_loader, context, cfg)["records"]
            error_ids = {r["source_id"] for r in predictions
                         if max(range(len(r["logits"])), key=r["logits"].__getitem__) != r["label"]}
            weights = torch.tensor([cfg.jtt_upweight if r["source_id"] in error_ids else 1.0
                                    for r in dataset_records(train_data)])
            provenance["identify_checkpoint_sha256"] = sha256_file(identify)
            provenance["identified_error_count"] = len(error_ids)
            if context.primary:
                atomic_json(output / "identification.json", {"error_source_ids": sorted(error_ids),
                            "checkpoint_sha256": provenance["identify_checkpoint_sha256"]})
            del initial
            seed_everything(cfg.seed, cfg.deterministic)
        model = fresh_backbone(cfg).to(context.device)
        return _fit(cfg, context, model, train_data, val_data, output=output, kind="backbone",
                    provenance=provenance, method=method, train_weights=weights, resume=resume)
    finally:
        context.close()


def train_reset(cfg: ExperimentConfig, *, backbone_checkpoint: str, train_cache: str,
                resume: str | None = None) -> Path:
    context = DistributedContext.initialize(cfg.device)
    try:
        seed_everything(cfg.seed, cfg.deterministic)
        checkpoint = load_checkpoint(backbone_checkpoint)
        _check_backbone_config(cfg, checkpoint)
        if checkpoint["kind"] == "reset":
            raise ValueError("Reset training must start from a classifier checkpoint")
        backbone, _ = model_from_checkpoint(checkpoint, context.device)
        train_data, val_data = dataset_for(cfg, "train", paired=True), dataset_for(cfg, "val", paired=False)
        cache = DynamicsCache(train_cache, expected_metadata=_scan_metadata(cfg, train_data, backbone_checkpoint))
        cache.require_ids([r["id"] for r in train_data.records])
        model = build_reset(backbone, cfg).to(context.device)
        if cfg.reset.strategy == "fixed" and cfg.reset.fixed_layer not in model.candidate_layers:
            raise ValueError("Configured fixed depth is absent from candidate layers")
        provenance = {"backbone_checkpoint_sha256": sha256_file(backbone_checkpoint),
                      "cache_sha256": sha256_file(train_cache), "train_fingerprint": train_data.fingerprint,
                      "val_fingerprint": val_data.fingerprint, "strategy": cfg.reset.strategy}
        return _fit(cfg, context, model, train_data, val_data, output=Path(cfg.output_dir) / "reset",
                    kind="reset", provenance=provenance, cache=cache, resume=resume)
    finally:
        context.close()
