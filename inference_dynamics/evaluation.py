"""Reference-free prediction and separately accounted paired diagnostics."""

from __future__ import annotations

import hashlib
import torch

from .config import ExperimentConfig, from_dict
from .metrics import evaluate_logits
from .models import EvidenceReset, build_backbone
from .runtime import DistributedContext, move_batch


def build_reset(backbone, cfg: ExperimentConfig) -> EvidenceReset:
    return EvidenceReset(backbone, candidate_layers=cfg.reset.candidate_layers,
                         selector_width=cfg.reset.selector_width, reset_width=cfg.reset.reset_width,
                         reset_blocks=cfg.reset.reset_blocks, reset_heads=cfg.reset.reset_heads,
                         dropout=cfg.reset.dropout)


def fresh_backbone(cfg: ExperimentConfig, pretrained: bool | None = None):
    return build_backbone(cfg.backbone.name, num_classes=cfg.backbone.num_classes,
                          pretrained=cfg.backbone.pretrained if pretrained is None else pretrained,
                          image_size=cfg.data.image_size, mask_threshold=cfg.backbone.mask_threshold)


def model_from_checkpoint(checkpoint: dict, device: torch.device):
    cfg = from_dict(checkpoint["config"])
    backbone = fresh_backbone(cfg, pretrained=False)
    model = build_reset(backbone, cfg) if checkpoint["kind"] == "reset" else backbone
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    return model, cfg


def forced_layers(model: EvidenceReset, mode: str, ids: list[str], device: torch.device,
                  *, cache=None, fixed_layer: int | None = None, seed: int = 17,
                  images=None, masks=None):
    if mode == "dynamic":
        return None
    if mode == "oracle":
        if cache is None:
            raise ValueError("Oracle evaluation requires a matching dynamics cache")
        return cache.targets(ids, device=device)
    if mode == "no_reset":
        return torch.full((len(ids),), -1, dtype=torch.long, device=device)
    if mode == "fixed":
        if fixed_layer not in model.candidate_layers:
            raise ValueError("The fixed depth must belong to the model's candidate layers")
        return torch.full((len(ids),), fixed_layer, dtype=torch.long, device=device)
    if mode == "random":
        layers = [model.candidate_layers[int.from_bytes(
            hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()[:8], "big"
        ) % len(model.candidate_layers)] for sample_id in ids]
        return torch.tensor(layers, dtype=torch.long, device=device)
    if mode == "without_no_reset":
        targets = model.selector(images, masks)[:, :-1].argmax(dim=1)
        return model.target_to_layer(targets)
    raise ValueError(f"Unsupported evaluation mode: {mode}")


@torch.no_grad()
def evaluate_model(model, loader, context: DistributedContext, cfg: ExperimentConfig,
                   *, mode: str = "dynamic", cache=None, fixed_layer: int | None = None,
                   paired_metrics: bool = False, allow_missing_groups: bool = False) -> dict:
    model.eval()
    records = []
    is_reset = isinstance(model, EvidenceReset)
    if not is_reset and mode not in {"dynamic", "input_removal"}:
        raise ValueError(f"Evaluation mode {mode} requires an Evidence Reset checkpoint")
    backbone = model.backbone if is_reset else model
    for batch in loader:
        batch = move_batch(batch, context.device)
        if mode == "input_removal":
            if "reference" not in batch:
                raise ValueError("Input-removal analysis requires matched reference images")
            logits = backbone(batch["reference"])
            selected = torch.full_like(batch["label"], -1)
        elif is_reset:
            layers = forced_layers(model, mode, batch["id"], context.device, cache=cache,
                                   fixed_layer=fixed_layer, seed=cfg.seed,
                                   images=batch["image"], masks=batch["cue_mask"])
            output = model(batch["image"], batch["cue_mask"], selected_layers=layers)
            logits, selected = output.logits, output.selected_layers
        else:
            logits = backbone(batch["image"])
            selected = torch.full_like(batch["label"], -1)
        original = reference = None
        if paired_metrics:
            if "reference" not in batch:
                raise ValueError("Paired diagnostics require reference images")
            original = backbone(batch["image"])
            reference = backbone(batch["reference"])
        for i, sample_id in enumerate(batch["id"]):
            record = {"id": sample_id, "source_id": batch["source_id"][i],
                      "cue_type": batch["cue_type"][i], "label": int(batch["label"][i]),
                      "group": int(batch["group"][i]), "aligned": bool(batch["aligned"][i]),
                      "logits": logits[i].float().cpu().tolist(), "selected_layer": int(selected[i])}
            if paired_metrics:
                record.update(original_logits=original[i].float().cpu().tolist(),
                              reference_logits=reference[i].float().cpu().tolist())
            if cache is not None:
                record["target_layer"] = cache[sample_id]["target_layer"]
            records.append(record)
    records = [record for shard in context.gather(records) for record in shard]
    records.sort(key=lambda record: record["id"])
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("Evaluation contains duplicate image-cue IDs")
    if len({record["cue_type"] for record in records}) != 1:
        raise ValueError("Evaluate one cue_type at a time; multi-cue conditions need separate reports")
    if len({record["source_id"] for record in records}) != len(records):
        raise ValueError("Classification evaluation needs one record per source for this cue condition")
    logits = torch.tensor([record["logits"] for record in records])
    labels = torch.tensor([record["label"] for record in records])
    groups = torch.tensor([record["group"] for record in records])
    aligned = torch.tensor([record["aligned"] for record in records])
    kwargs = {"expected_groups": cfg.data.expected_groups,
              "missing_groups": "report" if allow_missing_groups else "error",
              "source_ids": [record["source_id"] for record in records]}
    if paired_metrics:
        kwargs.update(reference_logits=torch.tensor([r["reference_logits"] for r in records]),
                      original_logits=torch.tensor([r["original_logits"] for r in records]))
    metrics = evaluate_logits(logits, labels, groups, aligned, **kwargs)
    if is_reset and mode != "input_removal":
        metrics["reset_rate"] = sum(r["selected_layer"] >= 0 for r in records) / len(records)
        reset_count = sum(r["selected_layer"] >= 0 for r in records)
        metrics["mean_selected_layer"] = (
            sum(r["selected_layer"] for r in records if r["selected_layer"] >= 0) /
            reset_count if reset_count else None)
    if cache is not None and is_reset and mode != "input_removal":
        predicted_none = [r for r in records if r["selected_layer"] == -1]
        actionable = [r for r in records if r["target_layer"] >= 0]
        metrics["no_reset_precision"] = (sum(r["target_layer"] == -1 for r in predicted_none)
                                         / len(predicted_none) if predicted_none else None)
        metrics["layer_target_accuracy"] = sum(r["selected_layer"] == r["target_layer"] for r in records) / len(records)
        selected_active = [r for r in actionable if r["selected_layer"] >= 0]
        metrics["layer_error_actionable_selected"] = (
            sum(abs(r["target_layer"] - r["selected_layer"]) / backbone.last_layer for r in selected_active)
            / len(selected_active) if selected_active else None)
        metrics["actionable_missed_reset_rate"] = (
            sum(r["selected_layer"] == -1 for r in actionable) / len(actionable) if actionable else None)
    return {"metrics": metrics, "records": records, "mode": mode,
            "paired_diagnostics": paired_metrics, "num_records": len(records)}
