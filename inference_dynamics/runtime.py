"""Reproducible execution, distributed reductions, and atomic artifacts."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return json_safe(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(json_safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_torch_save(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(value, name)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict:
    value = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(value, dict) or value.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    return value


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def rng_state() -> dict:
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy_name": state[0],
            "numpy_keys": torch.from_numpy(state[1].astype(np.int64)),
            "numpy_position": int(state[2]), "numpy_has_gauss": int(state[3]),
            "numpy_cached_gaussian": float(state[4]), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state((state["numpy_name"], state["numpy_keys"].numpy().astype(np.uint32),
                         state["numpy_position"], state["numpy_has_gauss"], state["numpy_cached_gaussian"]))
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def environment_record() -> dict:
    import torchvision
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}


@dataclass
class DistributedContext:
    device: torch.device
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def primary(self) -> bool:
        return self.rank == 0

    @classmethod
    def initialize(cls, requested_device: str) -> "DistributedContext":
        world = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local = int(os.environ.get("LOCAL_RANK", "0"))
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable. Set device=cpu for CPU execution.")
        device = torch.device(f"cuda:{local}" if world > 1 and requested_device.startswith("cuda") else requested_device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        if world > 1 and not dist.is_initialized():
            dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        return cls(device, rank, world, local)

    def barrier(self) -> None:
        if self.world_size > 1:
            dist.barrier()

    def gather(self, value: Any) -> list:
        if self.world_size == 1:
            return [value]
        results = [None] * self.world_size
        dist.all_gather_object(results, value)
        return results

    def close(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()


class EpochSampler(Sampler[int]):
    """One global seeded sample order, sharded evenly for training."""

    def __init__(self, size: int, context: DistributedContext, seed: int,
                 shuffle: bool = True, weights: torch.Tensor | None = None):
        if size < context.world_size:
            raise ValueError("Dataset size is smaller than the process count")
        self.size, self.context, self.seed = size, context, seed
        self.shuffle, self.weights, self.epoch = shuffle, weights, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.size // self.context.world_size

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        total = len(self) * self.context.world_size
        if self.weights is not None:
            indices = torch.multinomial(self.weights.double(), total, True, generator=generator).tolist()
        elif self.shuffle:
            indices = torch.randperm(self.size, generator=generator).tolist()[:total]
        else:
            indices = list(range(total))
        return iter(indices[self.context.rank::self.context.world_size])


class EvaluationSampler(Sampler[int]):
    """Disjoint shards without padding or duplicate evaluation records."""

    def __init__(self, size: int, context: DistributedContext):
        self.indices = list(range(context.rank, size, context.world_size))

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


def autocast_context(device: torch.device, precision: str):
    if precision == "fp32" or device.type != "cuda":
        return contextlib.nullcontext()
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16 is unsupported on this GPU; select fp16 or fp32")
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}
