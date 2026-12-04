"""Deep Feature Reweighting on an explicitly separated reweight split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..config import ExperimentConfig
from ..evaluation import evaluate_model, model_from_checkpoint
from ..runtime import (DistributedContext, atomic_json, atomic_torch_save,
                       load_checkpoint, seed_everything, sha256_file)
from .common import dataset_for, dataset_records, make_loader, unique_sources


@torch.no_grad()
def _features(model, loader, device):
    features, labels, groups = [], [], []
    model.eval()
    for batch in loader:
        features.append(model.get_features(batch["image"].to(device)).float().cpu().numpy())
        labels.extend(batch["label"].tolist())
        groups.extend(batch["group"].tolist())
    return np.concatenate(features), np.asarray(labels), np.asarray(groups)


def fit_dfr(cfg: ExperimentConfig, *, checkpoint_path: str,
            regularization: list[float] | None = None, repetitions: int = 5) -> Path:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if repetitions < 1:
        raise ValueError("DFR repetitions must be positive")
    regularization = regularization or [0.001, 0.01, 0.1, 1.0]
    if any(value <= 0 for value in regularization):
        raise ValueError("Inverse regularization strengths must be positive")
    context = DistributedContext.initialize(cfg.device)
    try:
        if context.world_size != 1:
            raise ValueError("DFR feature refitting runs in one process")
        seed_everything(cfg.seed, cfg.deterministic)
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint["kind"] != "backbone":
            raise ValueError("DFR requires an ERM classifier checkpoint")
        from .engine import _check_backbone_config
        _check_backbone_config(cfg, checkpoint)
        model, _ = model_from_checkpoint(checkpoint, context.device)
        model.freeze()
        fit_source, val_source = dataset_for(cfg, "reweight"), dataset_for(cfg, "val")
        fit_data, val_data = unique_sources(fit_source), unique_sources(val_source)
        fit_ids = {record["source_id"] for record in dataset_records(fit_data)}
        val_ids = {record["source_id"] for record in dataset_records(val_data)}
        if fit_ids & val_ids:
            raise ValueError("DFR refitting and validation must have disjoint source IDs")
        trained_sources = checkpoint.get("provenance", {}).get("train_source_ids")
        if trained_sources is None:
            raise ValueError("DFR requires a checkpoint with a recorded backbone training population")
        if fit_ids.intersection(trained_sources):
            raise ValueError("Reserve the reweight split before backbone training; refit sources overlap ERM training")
        fit_loader, _ = make_loader(fit_data, cfg, context, train=False)
        val_loader, _ = make_loader(val_data, cfg, context, train=False)
        x, y, groups = _features(model, fit_loader, context.device)
        if sorted(np.unique(y).tolist()) != list(range(cfg.backbone.num_classes)):
            raise ValueError("The DFR split must contain every classifier category")
        indices = {group: np.flatnonzero(groups == group) for group in cfg.data.expected_groups}
        if any(len(index) == 0 for index in indices.values()):
            raise ValueError("The DFR split must contain every declared group")
        per_group = min(len(index) for index in indices.values())
        scaler = StandardScaler().fit(x)
        standardized = scaler.transform(x)
        candidates = []
        best = -float("inf")
        output = Path(cfg.output_dir) / "dfr"
        if (output / "best.pt").exists():
            raise FileExistsError(f"A DFR run already exists at {output}")
        for strength in regularization:
            weights, biases = [], []
            for repeat in range(repetitions):
                rng = np.random.default_rng(cfg.seed + repeat)
                index = np.concatenate([rng.choice(group_index, per_group, replace=False)
                                        for group_index in indices.values()])
                estimator = LogisticRegression(C=strength, penalty="l1", max_iter=10000,
                    solver="liblinear" if cfg.backbone.num_classes == 2 else "saga",
                    random_state=cfg.seed + repeat, tol=1e-5)
                estimator.fit(standardized[index], y[index])
                if np.any(estimator.n_iter_ >= 10000):
                    raise RuntimeError("DFR logistic optimization did not converge")
                weight = estimator.coef_ / scaler.scale_[None, :]
                bias = estimator.intercept_ - weight @ scaler.mean_
                if cfg.backbone.num_classes == 2:
                    weight = np.concatenate((-weight / 2, weight / 2), axis=0)
                    bias = np.concatenate((-bias / 2, bias / 2), axis=0)
                weights.append(weight)
                biases.append(bias)
            head = model.get_classifier()
            if not isinstance(head, torch.nn.Linear):
                raise TypeError("DFR requires the classifier's final linear module")
            with torch.no_grad():
                head.weight.copy_(torch.tensor(np.mean(weights, axis=0), dtype=head.weight.dtype, device=context.device))
                head.bias.copy_(torch.tensor(np.mean(biases, axis=0), dtype=head.bias.dtype, device=context.device))
            result = evaluate_model(model, val_loader, context, cfg)
            score = result["metrics"][cfg.selection_metric]
            candidates.append({"C": strength, "metrics": result["metrics"]})
            if score > best:
                best = score
                atomic_torch_save(output / "best.pt", {"format_version": 1, "kind": "backbone",
                    "model": model.state_dict(), "config": cfg.to_dict(), "best": best,
                    "extra": {"method": "dfr", "C": strength, "repetitions": repetitions,
                              "per_group_refit_count": per_group},
                    "provenance": {"backbone_checkpoint_sha256": sha256_file(checkpoint_path),
                                   "reweight_fingerprint": fit_source.fingerprint,
                                   "val_fingerprint": val_source.fingerprint}})
                atomic_json(output / "validation_best.json", result)
        atomic_json(output / "regularization_selection.json", {"selection_split": "val", "candidates": candidates,
                    "reweight_sources": len(fit_ids), "per_group_refit_count": per_group})
        return output / "best.pt"
    finally:
        context.close()
