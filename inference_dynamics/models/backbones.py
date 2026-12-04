"""Inspectable torchvision classifiers with explicit, reproducible intervention cuts."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import models
from torchvision.models.resnet import ResNet
from torchvision.models.vision_transformer import VisionTransformer


@dataclass(frozen=True)
class LayerSpec:
    index: int
    name: str
    kind: str
    channels: int
    grid_size: tuple[int, int] | None = None
    prefix_tokens: int = 0


def _validate_mask(mask: Tensor, batch_size: int) -> Tensor:
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.ndim != 4 or mask.shape[1] != 1 or mask.shape[0] != batch_size:
        raise ValueError("Cue masks must have shape [N, 1, H, W] or [N, H, W].")
    if not torch.isfinite(mask).all():
        raise ValueError("Cue masks contain non-finite values.")
    if (mask < 0).any() or (mask > 1).any():
        raise ValueError("Cue masks must lie in [0, 1].")
    return mask


class InspectableClassifier(nn.Module):
    """A classifier decomposed at input, embedding/stem, and residual-block boundaries.

    Layer zero is the normalized RGB input. ResNet-50 has cuts 1 through 17;
    ViT-B/16 has cuts 1 through 13. A cut is always *after* the named operation.
    The terminal pooling or transformer normalization remains in the suffix.
    """

    def __init__(
        self,
        network: ResNet | VisionTransformer,
        architecture: str,
        image_size: int = 224,
        mask_threshold: float = 0.5,
        preserve_support: bool = True,
    ) -> None:
        super().__init__()
        if not 0 < mask_threshold <= 1:
            raise ValueError("mask_threshold must be in (0, 1].")
        if image_size < 16:
            raise ValueError("image_size must be at least 16.")
        self.network = network
        self.architecture = architecture
        self.image_size = image_size
        self.mask_threshold = float(mask_threshold)
        self.preserve_support = bool(preserve_support)
        self._frozen = False
        self.layer_specs: list[LayerSpec] = [
            LayerSpec(0, "input", "spatial", 3, (image_size, image_size))
        ]
        if isinstance(network, ResNet):
            self._kind = "resnet"
            self._blocks = [block for stage in (
                network.layer1, network.layer2, network.layer3, network.layer4
            ) for block in stage]
            side = ceil(ceil(image_size / 2) / 2)
            self.layer_specs.append(LayerSpec(1, "stem", "spatial", 64, (side, side)))
            for stage_index, stage in enumerate(
                (network.layer1, network.layer2, network.layer3, network.layer4), 1
            ):
                for block_index, block in enumerate(stage):
                    stride = block.stride if isinstance(block.stride, int) else block.stride[0]
                    side = ceil(side / stride)
                    channels = block.conv3.out_channels if hasattr(block, "conv3") else block.conv2.out_channels
                    self.layer_specs.append(LayerSpec(
                        len(self.layer_specs), f"layer{stage_index}.{block_index}",
                        "spatial", channels, (side, side),
                    ))
            self.feature_dim = network.fc.in_features
            self.num_classes = network.fc.out_features
        elif isinstance(network, VisionTransformer):
            self._kind = "vit"
            self._blocks = list(network.encoder.layers)
            grid = (image_size // network.patch_size, image_size // network.patch_size)
            self.layer_specs.append(LayerSpec(1, "embedding", "tokens", network.hidden_dim, grid, 1))
            for index in range(len(self._blocks)):
                self.layer_specs.append(LayerSpec(
                    index + 2, f"encoder.layers.encoder_layer_{index}",
                    "tokens", network.hidden_dim, grid, 1,
                ))
            self.feature_dim = network.hidden_dim
            if len(network.heads) != 1 or not isinstance(getattr(network.heads, "head", None), nn.Linear):
                raise TypeError("The ViT adapter requires one linear head without an intermediate representation head.")
            head = network.heads.head
            self.num_classes = head.out_features
        else:
            raise TypeError("Only torchvision ResNet and VisionTransformer backbones are supported.")
        self.num_layers = len(self.layer_specs)
        self.last_layer = self.num_layers - 1
        self.candidate_layers = list(range(1, self.num_layers))

    def _validate_layer(self, layer: int) -> int:
        layer = int(layer)
        if layer < 0 or layer >= self.num_layers:
            raise IndexError(f"Layer {layer} is outside [0, {self.last_layer}].")
        return layer

    def _embedding(self, images: Tensor) -> Tensor:
        if self._kind == "resnet":
            net = self.network
            return net.maxpool(net.relu(net.bn1(net.conv1(images))))
        net = self.network
        patches = net._process_input(images)
        state = torch.cat((net.class_token.expand(images.shape[0], -1, -1), patches), dim=1)
        return net.encoder.dropout(state + net.encoder.pos_embedding)

    def _step(self, state: Tensor, layer: int) -> Tensor:
        if layer == 1:
            return self._embedding(state)
        return self._blocks[layer - 2](state)

    def _readout_features(self, state: Tensor) -> Tensor:
        if self._kind == "resnet":
            return torch.flatten(self.network.avgpool(state), 1)
        return self.network.encoder.ln(state)[:, 0]

    def _readout(self, state: Tensor) -> Tensor:
        return self.get_classifier()(self._readout_features(state))

    def forward(self, images: Tensor) -> Tensor:
        return self.network(images)

    def trace(self, images: Tensor) -> tuple[Tensor, list[Tensor]]:
        state = images
        states = [state]
        for layer in range(1, self.num_layers):
            state = self._step(state, layer)
            states.append(state)
        return self._readout(state), states

    def forward_prefix(self, images: Tensor, layer: int) -> Tensor:
        layer = self._validate_layer(layer)
        state = images
        for current in range(1, layer + 1):
            state = self._step(state, current)
        return state

    def forward_suffix(self, state: Tensor, layer: int) -> Tensor:
        layer = self._validate_layer(layer)
        for current in range(layer + 1, self.num_layers):
            state = self._step(state, current)
        return self._readout(state)

    def get_features(self, images: Tensor) -> Tensor:
        return self._readout_features(self.forward_prefix(images, self.last_layer))

    def forward_features(self, images: Tensor) -> Tensor:
        return self.get_features(images)

    def get_classifier(self) -> nn.Module:
        return self.network.fc if self._kind == "resnet" else self.network.heads.head

    def freeze(self) -> "InspectableClassifier":
        self._frozen = True
        self.requires_grad_(False)
        super().train(False)
        return self

    def unfreeze(self) -> "InspectableClassifier":
        self._frozen = False
        self.requires_grad_(True)
        return self

    def train(self, mode: bool = True) -> "InspectableClassifier":
        super().train(False if self._frozen else mode)
        return self

    def mask_at(self, cue_mask: Tensor, layer: int, state: Tensor) -> Tensor:
        layer = self._validate_layer(layer)
        cue_mask = _validate_mask(cue_mask, state.shape[0]).to(device=state.device, dtype=torch.float32)
        spec = self.layer_specs[layer]
        if spec.kind == "spatial":
            if state.ndim != 4:
                raise ValueError(f"Layer {layer} requires a four-dimensional spatial state.")
            grid = tuple(state.shape[-2:])
        else:
            if state.ndim != 3:
                raise ValueError(f"Layer {layer} requires a three-dimensional token state.")
            grid = spec.grid_size
            if grid is None or state.shape[1] != grid[0] * grid[1] + spec.prefix_tokens:
                raise ValueError(f"Token count does not match the patch grid for layer {layer}.")
        coverage = F.adaptive_avg_pool2d(cue_mask, grid)
        selected = coverage >= self.mask_threshold
        if self.preserve_support:
            has_input_support = cue_mask.flatten(1).sum(1) > 0
            lost_support = has_input_support & ~selected.flatten(1).any(1)
            if lost_support.any():
                flat = selected.flatten(1)
                rows = lost_support.nonzero(as_tuple=False).flatten()
                cols = coverage.flatten(1).argmax(1)[rows]
                flat[rows, cols] = True
                selected = flat.reshape_as(selected)
        mask = selected.to(dtype=state.dtype)
        if spec.kind == "tokens":
            mask = mask.flatten(2).transpose(1, 2)
            global_mask = mask.new_zeros(mask.shape[0], spec.prefix_tokens, 1)
            mask = torch.cat((global_mask, mask), dim=1)
        return mask

    def validate_candidate_layers(self, layers: Iterable[int]) -> list[int]:
        validated = [self._validate_layer(layer) for layer in layers]
        if not validated or len(set(validated)) != len(validated):
            raise ValueError("Candidate layers must form a nonempty list without duplicates.")
        return sorted(validated)


def build_backbone(
    name: str,
    num_classes: int = 2,
    pretrained: bool = True,
    image_size: int = 224,
    mask_threshold: float = 0.5,
    preserve_support: bool = True,
) -> InspectableClassifier:
    """Construct the paper's classifiers using a fixed ImageNet weight revision."""
    if num_classes < 2:
        raise ValueError("num_classes must be at least two.")
    normalized = name.lower().replace("-", "").replace("/", "_")
    if normalized in {"resnet50", "resnet_50"}:
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        network = models.resnet50(weights=weights)
        if num_classes != network.fc.out_features:
            network.fc = nn.Linear(network.fc.in_features, num_classes)
        architecture = "resnet50"
    elif normalized in {"vit_b_16", "vitb_16", "vitb16"}:
        if pretrained and image_size != 224:
            raise ValueError("The selected ViT ImageNet weights require image_size=224.")
        if image_size % 16:
            raise ValueError("ViT-B/16 image_size must be divisible by 16.")
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        network = models.vit_b_16(weights=weights, image_size=image_size)
        if num_classes != network.heads.head.out_features:
            network.heads.head = nn.Linear(network.hidden_dim, num_classes)
        architecture = "vit_b_16"
    else:
        raise ValueError(f"Unsupported backbone: {name}. Choose resnet50 or vit_b_16.")
    return InspectableClassifier(network, architecture, image_size, mask_threshold, preserve_support)
