"""Evidence Reset objectives corresponding to equations 19 through 23."""

from __future__ import annotations

from dataclasses import dataclass

import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F

from .reset import ResetOutput


@dataclass
class ResetLoss:
    total: Tensor
    classification: Tensor
    feature: Tensor
    prediction: Tensor
    selector: Tensor

    def as_dict(self) -> dict[str, Tensor]:
        return {"loss": self.total, "classification": self.classification,
                "feature": self.feature, "prediction": self.prediction, "selector": self.selector}


def reset_objective(
    output: ResetOutput,
    labels: Tensor,
    reference_logits: Tensor,
    selector_targets: Tensor,
    lambda_feat: float = 1.0,
    lambda_pred: float = 1.0,
    lambda_sel: float = 1.0,
    lambda_cls: float = 1.0,
) -> ResetLoss:
    """Sum CE, spatial-unit-normalized L1, forward KL, and selector CE.

    L1 sums channels and divides by selected spatial units, matching the literal
    mask denominator in equation 20. Reference probabilities are detached. KL
    is D_KL(reference || reset), with no temperature rescaling.
    """
    if any(weight < 0 for weight in (lambda_feat, lambda_pred, lambda_sel, lambda_cls)):
        raise ValueError("Loss coefficients must be nonnegative.")
    classification = F.cross_entropy(output.logits.float(), labels)
    active = output.selected_layers >= 0
    active_count = active.sum().to(dtype=output.feature_loss_per_item.dtype)
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1:
        dist.all_reduce(active_count)
    # DDP averages parameter gradients; this factor yields the global active mean.
    feature = output.feature_loss_per_item[active].sum() * world_size / active_count.clamp_min(1)
    target_probabilities = reference_logits.detach().float().softmax(dim=-1)
    prediction = F.kl_div(
        output.logits.float().log_softmax(dim=-1), target_probabilities, reduction="batchmean"
    )
    selector = F.cross_entropy(output.selector_logits.float(), selector_targets)
    total = (lambda_cls * classification + lambda_feat * feature
             + lambda_pred * prediction + lambda_sel * selector)
    return ResetLoss(total, classification, feature, prediction, selector)
