"""Input-conditioned depth selection and masked, layer-conditioned state reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .backbones import InspectableClassifier, LayerSpec, _validate_mask


def _groups(channels: int) -> int:
    return math.gcd(channels, 8)


class LayerSelector(nn.Module):
    """Predict K reset depths and one no-reset outcome from RGB and cue support."""

    def __init__(self, num_layers: int, width: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        if width < 4 or num_layers < 1:
            raise ValueError("Selector width must be at least four and num_layers must be positive.")
        blocks: list[nn.Module] = []
        in_channels = 4
        for out_channels in (width, width * 2, width * 4, width * 4):
            blocks.extend((
                nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(_groups(out_channels), out_channels),
                nn.SiLU(inplace=False),
            ))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(in_channels * 3 + 1, in_channels), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(in_channels, num_layers + 1),
        )

    def forward(self, images: Tensor, cue_masks: Tensor) -> Tensor:
        masks = _validate_mask(cue_masks, images.shape[0]).to(device=images.device, dtype=images.dtype)
        if masks.shape[-2:] != images.shape[-2:]:
            raise ValueError("RGB and cue-mask resolutions must agree at selector input.")
        features = self.features(torch.cat((images, masks), dim=1))
        weights = F.adaptive_avg_pool2d(masks, features.shape[-2:])
        inside = (features * weights).sum((-2, -1)) / weights.sum((-2, -1)).clamp_min(1)
        outside_weights = 1 - weights
        outside = (features * outside_weights).sum((-2, -1)) / outside_weights.sum((-2, -1)).clamp_min(1)
        pooled = torch.cat((features.mean((-2, -1)), inside, outside, masks.mean((-2, -1))), dim=1)
        return self.head(pooled)


class MaskedStateReset(nn.Module):
    """Reconstruct selected states from local context and a global latent memory.

    Channel-specific projections are shared across cuts with equal channel width.
    A learned layer embedding conditions the shared reconstruction network. Latent
    cross-attention avoids quadratic attention over early convolutional maps.
    Valid-context weighted pooling never mixes selected cue states into memory.
    """

    def __init__(
        self,
        layer_specs: Sequence[LayerSpec],
        candidate_layers: Sequence[int],
        width: int = 128,
        blocks: int = 2,
        heads: int = 4,
        dropout: float = 0.0,
        num_latents: int = 32,
        context_grid: int = 16,
    ) -> None:
        super().__init__()
        if width < 8 or width % heads or blocks < 1 or num_latents < 1 or context_grid < 1:
            raise ValueError("Invalid reconstruction width, head count, block count, or memory dimensions.")
        self.specs = {spec.index: spec for spec in layer_specs}
        self.candidate_layers = tuple(candidate_layers)
        self.width = width
        self.context_grid = context_grid
        channels = sorted({self.specs[index].channels for index in candidate_layers})
        self.input_adapters = nn.ModuleDict({str(c): nn.Linear(c, width) for c in channels})
        self.output_adapters = nn.ModuleDict({str(c): nn.Linear(width, c) for c in channels})
        self.layer_embedding = nn.Embedding(max(self.specs) + 1, width)
        self.position_projection = nn.Sequential(nn.Linear(9, width), nn.GELU(), nn.Linear(width, width))
        self.latents = nn.Parameter(torch.randn(num_latents, width) * 0.02)
        self.null_context = nn.Parameter(torch.zeros(1, 1, width))
        self.query_token = nn.Parameter(torch.zeros(1, 1, width))
        self.context_norm = nn.LayerNorm(width)
        self.memory_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.memory_norm = nn.LayerNorm(width)
        self.memory_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                width, heads, dim_feedforward=width * 4, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(blocks)
        ])
        self.local_mixer = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.GroupNorm(_groups(width), width), nn.SiLU(),
            nn.Conv2d(width, width, 1),
        )
        self.decode_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.decode_norm = nn.LayerNorm(width)
        self.decode_mlp = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        self.output_norm = nn.LayerNorm(width)

    def _positions(self, grid: tuple[int, int], prefix: int, state: Tensor) -> Tensor:
        rows = torch.linspace(-1, 1, grid[0], device=state.device, dtype=torch.float32)
        cols = torch.linspace(-1, 1, grid[1], device=state.device, dtype=torch.float32)
        y, x = torch.meshgrid(rows, cols, indexing="ij")
        x, y = x.flatten(), y.flatten()
        coordinates = torch.stack((
            x, y, torch.sin(math.pi * x), torch.cos(math.pi * x),
            torch.sin(math.pi * y), torch.cos(math.pi * y),
            torch.sin(2 * math.pi * x), torch.sin(2 * math.pi * y), torch.zeros_like(x),
        ), dim=-1)
        if prefix:
            prefix_coordinates = coordinates.new_zeros(prefix, coordinates.shape[-1])
            prefix_coordinates[:, -1] = 1
            coordinates = torch.cat((prefix_coordinates, coordinates), dim=0)
        return self.position_projection(coordinates.to(dtype=state.dtype)).unsqueeze(0)

    def _context_memory(
        self, projected: Tensor, valid: Tensor, grid: tuple[int, int], prefix: int
    ) -> tuple[Tensor, Tensor, tuple[int, int]]:
        if grid[0] <= self.context_grid and grid[1] <= self.context_grid:
            return projected, valid.squeeze(-1) > 0, grid
        pooled_grid = (min(grid[0], self.context_grid), min(grid[1], self.context_grid))
        spatial = projected[:, prefix:].transpose(1, 2).reshape(projected.shape[0], self.width, *grid)
        validity = valid[:, prefix:].transpose(1, 2).reshape(projected.shape[0], 1, *grid)
        density = F.adaptive_avg_pool2d(validity, pooled_grid)
        numerator = F.adaptive_avg_pool2d(spatial * validity, pooled_grid)
        pooled = (numerator / density.clamp_min(1e-6)).flatten(2).transpose(1, 2)
        pooled_valid = density.flatten(2).transpose(1, 2) > 0
        if prefix:
            pooled = torch.cat((projected[:, :prefix], pooled), dim=1)
            pooled_valid = torch.cat((valid[:, :prefix] > 0, pooled_valid), dim=1)
        return pooled, pooled_valid.squeeze(-1), pooled_grid

    def forward(self, masked_context: Tensor, mask: Tensor, layer: int) -> Tensor:
        if layer not in self.candidate_layers:
            raise ValueError(f"Layer {layer} is not registered in the reset module.")
        spec = self.specs[layer]
        if spec.kind == "spatial":
            grid = tuple(masked_context.shape[-2:])
            tokens = masked_context.flatten(2).transpose(1, 2)
            token_mask = mask.flatten(2).transpose(1, 2)
        else:
            grid = spec.grid_size
            tokens, token_mask = masked_context, mask
        if grid is None:
            raise ValueError("Reconstruction requires the spatial dimensions of the representation.")
        valid = 1 - token_mask
        context = tokens * valid
        projected = self.input_adapters[str(spec.channels)](context)
        layer_code = self.layer_embedding.weight[layer].reshape(1, 1, -1)
        memory, memory_valid, memory_grid = self._context_memory(projected, valid, grid, spec.prefix_tokens)
        memory = self.context_norm(memory + self._positions(memory_grid, spec.prefix_tokens, projected) + layer_code)
        memory = torch.cat((memory, self.null_context.expand(memory.shape[0], -1, -1)), dim=1)
        memory_padding = torch.cat((~memory_valid, torch.zeros(
            memory_valid.shape[0], 1, dtype=torch.bool, device=memory_valid.device
        )), dim=1)
        latent_queries = self.latents.unsqueeze(0).expand(context.shape[0], -1, -1) + layer_code
        latent_update = self.memory_attention(
            latent_queries, memory, memory, key_padding_mask=memory_padding, need_weights=False
        )[0]
        latents = self.memory_norm(latent_queries + latent_update)
        for block in self.memory_blocks:
            latents = block(latents)
        spatial_projected = (projected * valid)[:, spec.prefix_tokens:]
        spatial_projected = spatial_projected.transpose(1, 2).reshape(context.shape[0], self.width, *grid)
        local = self.local_mixer(spatial_projected).flatten(2).transpose(1, 2)
        if spec.prefix_tokens:
            local = torch.cat((projected[:, :spec.prefix_tokens], local), dim=1)
        queries = local + self._positions(grid, spec.prefix_tokens, projected) + layer_code + self.query_token
        decoded = self.decode_attention(queries, latents, latents, need_weights=False)[0]
        decoded = self.decode_norm(queries + decoded)
        decoded = self.output_norm(decoded + self.decode_mlp(decoded))
        mean_context = context.sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        reconstructed = self.output_adapters[str(spec.channels)](decoded) + mean_context
        if spec.kind == "spatial":
            reconstructed = reconstructed.transpose(1, 2).reshape(masked_context.shape)
        return reconstructed


@dataclass
class ResetOutput:
    logits: Tensor
    selector_logits: Tensor
    selected_layers: Tensor
    feature_loss_per_item: Tensor


class EvidenceReset(nn.Module):
    """Run one original-image path with at most one cue-aligned state replacement."""

    def __init__(
        self,
        backbone: InspectableClassifier,
        candidate_layers: Sequence[int] | None = None,
        selector_width: int = 32,
        reset_width: int = 128,
        reset_blocks: int = 2,
        reset_heads: int = 4,
        dropout: float = 0.0,
        reset_latents: int = 32,
        context_grid: int = 16,
    ) -> None:
        super().__init__()
        self.backbone = backbone.freeze()
        self.candidate_layers = backbone.validate_candidate_layers(
            backbone.candidate_layers if candidate_layers is None else candidate_layers
        )
        self.no_reset_target = len(self.candidate_layers)
        self.selector = LayerSelector(len(self.candidate_layers), selector_width, dropout)
        self.reset_module = MaskedStateReset(
            backbone.layer_specs, self.candidate_layers, reset_width, reset_blocks,
            reset_heads, dropout, reset_latents, context_grid,
        )
        self.register_buffer("_target_layers", torch.tensor(self.candidate_layers + [-1], dtype=torch.long))

    def train(self, mode: bool = True) -> "EvidenceReset":
        super().train(mode)
        self.backbone.eval()
        return self

    def target_to_layer(self, targets: Tensor) -> Tensor:
        targets = torch.as_tensor(targets, device=self._target_layers.device, dtype=torch.long)
        if (targets < 0).any() or (targets > self.no_reset_target).any():
            raise ValueError("Selector targets lie outside the candidate-layer and no-reset classes.")
        return self._target_layers[targets]

    def layer_to_target(self, layers: Tensor) -> Tensor:
        layers = torch.as_tensor(layers, device=self._target_layers.device, dtype=torch.long)
        matches = layers.unsqueeze(-1) == self._target_layers
        if not matches.any(dim=-1).all():
            raise ValueError("A physical layer is neither a reset candidate nor -1.")
        return matches.long().argmax(dim=-1)

    def forward(
        self,
        images: Tensor,
        cue_masks: Tensor,
        selected_layers: Tensor | None = None,
        reference_images: Tensor | None = None,
    ) -> ResetOutput:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("RGB inputs must have shape [N, 3, H, W].")
        masks = _validate_mask(cue_masks, images.shape[0]).to(device=images.device, dtype=images.dtype)
        if masks.shape[-2:] != images.shape[-2:]:
            raise ValueError("Image and cue-mask resolutions differ.")
        if reference_images is not None and reference_images.shape != images.shape:
            raise ValueError("Original and reference image tensors must have identical shapes.")
        selector_logits = self.selector(images, masks)
        if selected_layers is None:
            layers = self.target_to_layer(selector_logits.argmax(dim=-1))
        else:
            layers = torch.as_tensor(selected_layers, device=images.device, dtype=torch.long)
            if layers.shape != (images.shape[0],):
                raise ValueError("selected_layers must contain one physical layer per input.")
            self.layer_to_target(layers)
        layers = torch.where(masks.flatten(1).sum(dim=1) > 0, layers, -torch.ones_like(layers))
        logits = images.new_zeros((images.shape[0], self.backbone.num_classes), dtype=torch.float32)
        feature_loss = images.new_zeros(images.shape[0], dtype=torch.float32)
        for layer in layers.unique(sorted=True).detach().tolist():
            indices = (layers == layer).nonzero(as_tuple=False).flatten()
            batch_images = images.index_select(0, indices)
            if layer == -1:
                with torch.no_grad():
                    group_logits = self.backbone(batch_images)
            else:
                with torch.no_grad():
                    state = self.backbone.forward_prefix(batch_images, layer)
                    mask = self.backbone.mask_at(masks.index_select(0, indices), layer, state)
                reconstructed = self.reset_module((1 - mask) * state, mask, layer)
                reset_state = (1 - mask) * state + mask * reconstructed
                group_logits = self.backbone.forward_suffix(reset_state, layer)
                if reference_images is not None:
                    with torch.no_grad():
                        target = self.backbone.forward_prefix(reference_images.index_select(0, indices), layer)
                    difference = (reconstructed.float() - target.float()).abs() * mask.float()
                    numerator = difference.flatten(1).sum(dim=1)
                    denominator = mask.float().flatten(1).sum(dim=1).clamp_min(1)
                    feature_loss = feature_loss.index_copy(0, indices, numerator / denominator)
            logits = logits.index_copy(0, indices, group_logits.float())
        return ResetOutput(logits, selector_logits, layers, feature_loss)
