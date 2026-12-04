"""Independent layer interventions and evidence-withdrawal supervision."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class DynamicsConfig:
    """Thresholds and target construction for Equations (3), (13), and (15)."""

    relevance_threshold: float = 0.1
    withdrawability_threshold: float = 0.2
    persistence: int = 2
    min_reset_score: float = 0.05
    epsilon: float = 1e-8
    candidate_layers: tuple[int, ...] | None = None
    score_mode: str = "joint"

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (
            self.relevance_threshold, self.withdrawability_threshold, self.min_reset_score, self.epsilon,
        )):
            raise ValueError("Dynamics thresholds must be finite.")
        if self.relevance_threshold < 0:
            raise ValueError("relevance_threshold must be nonnegative.")
        if not 0 <= self.withdrawability_threshold <= 1:
            raise ValueError("withdrawability_threshold must lie in [0, 1].")
        if not isinstance(self.persistence, int) or isinstance(self.persistence, bool) or self.persistence < 1:
            raise ValueError("persistence must be a positive integer.")
        if not 0 <= self.min_reset_score <= 1:
            raise ValueError("min_reset_score must lie in [0, 1].")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive.")
        if self.score_mode not in {"joint", "locality", "withdrawability"}:
            raise ValueError("score_mode must be joint, locality, or withdrawability.")
        if self.candidate_layers is not None:
            candidates = tuple(int(layer) for layer in self.candidate_layers)
            if not candidates or len(candidates) != len(set(candidates)):
                raise ValueError("candidate_layers must contain distinct layer indices.")
            if any(layer < 0 for layer in candidates):
                raise ValueError("candidate_layers must be nonnegative.")
            object.__setattr__(self, "candidate_layers", candidates)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DynamicsBatch:
    """Per-pair traces; the last axis follows ``layer_ids``."""

    original_logits: Tensor
    reference_logits: Tensor
    withdrawal_logits: Tensor
    locality: Tensor
    withdrawability: Tensor
    resetability: Tensor
    delta: Tensor
    relevant: Tensor
    stable_lock: Tensor
    lock_layer: Tensor
    target_layer: Tensor
    reasons: list[str]
    layer_ids: tuple[int, ...]
    mask_units: Tensor
    original_class: Tensor

    def to(self, device: torch.device | str) -> "DynamicsBatch":
        values = {
            key: value.to(device) if isinstance(value, Tensor) else value
            for key, value in vars(self).items()
        }
        return DynamicsBatch(**values)


def evidence_locality(difference: Tensor, mask: Tensor, epsilon: float = 1e-8) -> Tensor:
    """Fraction of channel-L2 difference within the spatial cue support, Eq. (9)."""
    if difference.ndim == 4:
        if mask.shape != (difference.shape[0], 1, *difference.shape[2:]):
            raise ValueError("CNN masks must have shape [N, 1, H, W].")
        magnitude = torch.linalg.vector_norm(difference.float(), dim=1)
        support = mask[:, 0].float()
    elif difference.ndim == 3:
        if mask.shape != (*difference.shape[:2], 1):
            raise ValueError("Token masks must have shape [N, T, 1].")
        magnitude = torch.linalg.vector_norm(difference.float(), dim=-1)
        support = mask[..., 0].float()
    else:
        raise ValueError("Representations must have four spatial or three token dimensions.")
    numerator = (magnitude * support).flatten(1).sum(1)
    denominator = magnitude.flatten(1).sum(1)
    return numerator / (denominator + epsilon)


def normalized_withdrawability(
    original_logits: Tensor,
    reference_logits: Tensor,
    withdrawal_logits: Tensor,
    epsilon: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute Eq. (11) with the original predicted class held fixed."""
    if original_logits.ndim != 2 or reference_logits.shape != original_logits.shape:
        raise ValueError("Original and reference logits must have the same [N, C] shape.")
    if withdrawal_logits.ndim != 3:
        raise ValueError("Withdrawal logits must have shape [N, L, C].")
    if withdrawal_logits.shape[0] != original_logits.shape[0] or withdrawal_logits.shape[2] != original_logits.shape[1]:
        raise ValueError("Withdrawal logits do not match the original logits.")
    original_class = original_logits.argmax(dim=-1)
    gather_index = original_class[:, None]
    original_score = original_logits.float().gather(1, gather_index).squeeze(1)
    reference_score = reference_logits.float().gather(1, gather_index).squeeze(1)
    delta = original_score - reference_score
    withdrawn_score = withdrawal_logits.float().gather(
        2, gather_index[:, None].expand(-1, withdrawal_logits.shape[1], -1)
    ).squeeze(-1)
    valid_denominator = torch.isfinite(delta) & (delta.abs() > epsilon)
    safe_denominator = torch.where(valid_denominator, delta, torch.ones_like(delta))
    values = (original_score[:, None] - withdrawn_score) / safe_denominator[:, None]
    values = torch.where(valid_denominator[:, None], values, torch.full_like(values, torch.nan))
    return values, delta, original_class


def stable_lock_onset(
    withdrawability: Tensor,
    layer_ids: Sequence[int],
    threshold: float,
    persistence: int,
    eligible: Tensor | None = None,
) -> Tensor:
    """Earliest full consecutive run below threshold; absent onsets are -1."""
    if withdrawability.ndim != 2 or withdrawability.shape[1] != len(layer_ids):
        raise ValueError("Layer indices must match the withdrawal trajectory.")
    if persistence < 1:
        raise ValueError("persistence must be positive.")
    layer_ids = tuple(int(layer) for layer in layer_ids)
    if len(layer_ids) != len(set(layer_ids)) or list(layer_ids) != sorted(layer_ids):
        raise ValueError("layer_ids must be distinct and increasing.")
    n = withdrawability.shape[0]
    if eligible is None:
        eligible = torch.ones(n, dtype=torch.bool, device=withdrawability.device)
    if eligible.shape != (n,):
        raise ValueError("eligible must have one Boolean entry per trajectory.")
    eligible = eligible.to(device=withdrawability.device, dtype=torch.bool)
    onset = torch.full((n,), -1, dtype=torch.long, device=withdrawability.device)
    below = torch.isfinite(withdrawability) & (withdrawability <= threshold)
    for start in range(len(layer_ids) - persistence + 1):
        window = layer_ids[start : start + persistence]
        if any(b != a + 1 for a, b in zip(window, window[1:])):
            continue
        found = below[:, start : start + persistence].all(1) & eligible & (onset < 0)
        onset[found] = layer_ids[start]
    return onset


def resetability_score(locality: Tensor, withdrawability: Tensor, mode: str = "joint") -> Tensor:
    """Clip only the terms used for target selection, as in Eq. (14)."""
    if locality.shape != withdrawability.shape:
        raise ValueError("Locality and withdrawability must share the same shape.")
    local_term = 1 - locality.clamp(0, 1)
    withdrawal_term = withdrawability.clamp(0, 1)
    if mode == "joint":
        return local_term * withdrawal_term
    if mode == "locality":
        return local_term
    if mode == "withdrawability":
        return withdrawal_term
    raise ValueError(f"Unknown target score mode: {mode}")


def choose_reset_layers(
    scores: Tensor,
    lock_layer: Tensor,
    relevant: Tensor,
    mask_units: Tensor,
    layer_ids: Sequence[int],
    candidate_layers: Sequence[int],
    min_reset_score: float,
) -> tuple[Tensor, list[str]]:
    """Select the earliest maximum strictly before lock-in, or assign no reset."""
    if scores.ndim != 2 or mask_units.shape != scores.shape:
        raise ValueError("scores and mask_units must have matching [N, L] shapes.")
    layer_ids = tuple(int(layer) for layer in layer_ids)
    candidates = set(int(layer) for layer in candidate_layers)
    if not candidates.issubset(layer_ids):
        raise ValueError("Candidate layers must belong to the traced network.")
    physical_layers = torch.tensor(layer_ids, device=scores.device)
    candidate_mask = torch.tensor([layer in candidates for layer in layer_ids], device=scores.device)
    valid = (
        candidate_mask[None]
        & (physical_layers[None] < lock_layer[:, None])
        & (mask_units > 0)
        & torch.isfinite(scores)
    )
    masked_scores = scores.masked_fill(~valid, -torch.inf)
    best_score, best_index = masked_scores.max(dim=1)
    targets = torch.full_like(lock_layer, -1)
    actionable = relevant & (lock_layer >= 0) & valid.any(dim=1) & (best_score >= min_reset_score)
    targets[actionable] = physical_layers[best_index[actionable]]
    reasons: list[str] = []
    for i in range(scores.shape[0]):
        if not bool(relevant[i]):
            reasons.append("cue_effect_below_relevance_threshold")
        elif int(lock_layer[i]) < 0:
            reasons.append("no_stable_lock_interval")
        elif not bool(valid[i].any()):
            reasons.append("no_candidate_before_lock")
        elif not bool(actionable[i]):
            reasons.append("reset_score_below_actionability_threshold")
        else:
            reasons.append("actionable")
    return targets, reasons


class DynamicsScanner:
    """Run each intervention from intact paired traces with inference-time stochasticity disabled."""

    def __init__(self, backbone: nn.Module, config: DynamicsConfig | None = None) -> None:
        self.backbone = backbone
        self.config = config or DynamicsConfig()
        self.layer_ids = tuple(spec.index for spec in backbone.layer_specs)
        if self.layer_ids != tuple(range(len(self.layer_ids))):
            raise ValueError("The backbone must expose every successive cut from input layer zero.")
        candidates = self.config.candidate_layers
        if candidates is None:
            candidates = tuple(backbone.candidate_layers)
        self.candidate_layers = tuple(sorted(int(layer) for layer in candidates))
        if not self.candidate_layers or not set(self.candidate_layers).issubset(self.layer_ids):
            raise ValueError("Reset candidates must be nonempty and belong to the backbone.")
        if self.config.persistence > len(self.layer_ids):
            raise ValueError("persistence exceeds the number of network cuts.")

    @torch.inference_mode()
    def scan(self, images: Tensor, references: Tensor, cue_masks: Tensor) -> DynamicsBatch:
        if images.ndim != 4 or images.shape != references.shape:
            raise ValueError("Paired images must have the same [N, C, H, W] shape.")
        if cue_masks.shape != (images.shape[0], 1, *images.shape[2:]):
            raise ValueError("cue_masks must have shape [N, 1, H, W].")
        if images.shape[0] == 0:
            raise ValueError("A dynamics batch cannot be empty.")
        if not all(torch.isfinite(value).all() for value in (images, references, cue_masks)):
            raise ValueError("Paired tensors must be finite.")
        if bool(((cue_masks < 0) | (cue_masks > 1)).any()):
            raise ValueError("cue_masks must lie in [0, 1].")
        prior_modes = {module: module.training for module in self.backbone.modules()}
        self.backbone.eval()
        try:
            original_logits, original_states = self.backbone.trace(images)
            reference_logits, reference_states = self.backbone.trace(references)
            if len(original_states) != len(self.layer_ids) or len(reference_states) != len(self.layer_ids):
                raise ValueError("The backbone trace omitted one or more declared layers.")
            withdrawal_outputs, locality_values, mask_counts = [], [], []
            for layer, original, reference in zip(self.layer_ids, original_states, reference_states):
                if original.shape != reference.shape:
                    raise ValueError(f"Paired state shapes disagree at layer {layer}.")
                mask = self.backbone.mask_at(cue_masks, layer, original).to(original)
                difference = original.float() - reference.float()
                locality_values.append(evidence_locality(difference, mask, self.config.epsilon))
                mask_counts.append(mask.float().flatten(1).sum(1))
                withdrawn = (1 - mask) * original + mask * reference
                withdrawal_outputs.append(self.backbone.forward_suffix(withdrawn, layer).float())
            withdrawal_logits = torch.stack(withdrawal_outputs, dim=1)
            locality = torch.stack(locality_values, dim=1)
            mask_units = torch.stack(mask_counts, dim=1)
            if not all(torch.isfinite(value).all() for value in (original_logits, reference_logits, withdrawal_logits, locality)):
                raise FloatingPointError("The classifier returned a nonfinite dynamics trace.")
            withdrawability, delta, original_class = normalized_withdrawability(
                original_logits, reference_logits, withdrawal_logits, self.config.epsilon
            )
            input_support = cue_masks.flatten(1).sum(1) > 0
            relevant = (delta >= self.config.relevance_threshold) & (delta > self.config.epsilon) & input_support
            lock_layer = stable_lock_onset(
                withdrawability, self.layer_ids, self.config.withdrawability_threshold,
                self.config.persistence, relevant,
            )
            scores = resetability_score(locality, withdrawability, self.config.score_mode)
            targets, reasons = choose_reset_layers(
                scores, lock_layer, relevant, mask_units, self.layer_ids,
                self.candidate_layers, self.config.min_reset_score,
            )
            for index in (~input_support).nonzero().flatten().tolist():
                reasons[index] = "empty_input_support"
            for index in (delta.abs() <= self.config.epsilon).nonzero().flatten().tolist():
                reasons[index] = "undefined_withdrawability_denominator"
            return DynamicsBatch(
                original_logits=original_logits.float(), reference_logits=reference_logits.float(),
                withdrawal_logits=withdrawal_logits, locality=locality, withdrawability=withdrawability,
                resetability=scores, delta=delta, relevant=relevant, stable_lock=lock_layer >= 0,
                lock_layer=lock_layer, target_layer=targets, reasons=reasons, layer_ids=self.layer_ids,
                mask_units=mask_units, original_class=original_class,
            )
        finally:
            for module, training in prior_modes.items():
                module.training = training
