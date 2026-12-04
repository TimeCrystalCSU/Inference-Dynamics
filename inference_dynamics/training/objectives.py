"""Group robust optimization and Evidence Reset loss accounting."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn


class GroupDRO(nn.Module):
    """Exponentiated-gradient group adversary with globally reduced risks."""

    def __init__(self, groups: list[int], eta: float = 0.01):
        super().__init__()
        if not groups or len(set(groups)) != len(groups) or eta <= 0:
            raise ValueError("Distinct groups and a positive adversary step are required")
        self.groups = tuple(sorted(groups))
        self.eta = eta
        self.register_buffer("log_weights", torch.zeros(len(groups)))

    def forward(self, losses: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        membership = groups[:, None] == torch.tensor(self.groups, device=groups.device)[None, :]
        if not membership.any(dim=1).all():
            raise ValueError("Training records contain an undeclared group")
        local_count = membership.sum(dim=0).to(losses.dtype)
        local_sum = (membership * losses[:, None]).sum(dim=0)
        global_count = local_count.detach().clone()
        global_sum = local_sum.detach().clone()
        world = dist.get_world_size() if dist.is_initialized() else 1
        if world > 1:
            dist.all_reduce(global_count)
            dist.all_reduce(global_sum)
        risks = global_sum / global_count.clamp_min(1)
        with torch.no_grad():
            self.log_weights.add_(self.eta * risks)
            self.log_weights.sub_(torch.logsumexp(self.log_weights, dim=0))
        weights = self.log_weights.exp().detach()
        # DDP averages gradients; recover the gradient of the global group risk.
        differentiable_risk = local_sum * world / global_count.clamp_min(1)
        return (weights * differentiable_risk).sum()
