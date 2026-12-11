from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    backend: str
    device: torch.device

    @classmethod
    def from_environment(
        cls,
        device: str | torch.device | None = "auto",
    ) -> "DistributedContext":
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        resolved_device = resolve_device(device, local_rank=local_rank)
        context = cls(
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            backend=_select_backend(resolved_device),
            device=resolved_device,
        )
        context._initialize_process_group()
        return context

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

    @property
    def _process_group_initialized(self) -> bool:
        return dist.is_available() and dist.is_initialized()

    def _initialize_process_group(self) -> None:
        if not self.is_distributed:
            return
        if not dist.is_available():
            raise RuntimeError(
                "torch.distributed is not available in this PyTorch build."
            )
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        if dist.is_initialized():
            return
        try:
            if self.device.type == "cuda":
                dist.init_process_group(backend=self.backend, device_id=self.device)
            else:
                dist.init_process_group(backend=self.backend)
        except TypeError:
            dist.init_process_group(backend=self.backend)

    def wrap_model(
        self,
        model: torch.nn.Module,
        ddp_options: dict | None = None,
    ) -> torch.nn.Module:
        if not self.is_distributed:
            return model
        options = dict(ddp_options or {})
        if self.device.type == "cuda":
            return DistributedDataParallel(
                model,
                device_ids=[self.device.index],
                output_device=self.device.index,
                **options,
            )
        return DistributedDataParallel(model, **options)

    def barrier(self) -> None:
        if not self._process_group_initialized:
            return
        if self.device.type == "cuda" and self.backend == "nccl":
            dist.barrier(device_ids=[self.device.index])
        else:
            dist.barrier()

    def broadcast_tensor(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        if self._process_group_initialized:
            dist.broadcast(tensor, src=src)
        return tensor

    def all_reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._process_group_initialized:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor

    def all_reduce_min(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._process_group_initialized:
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
        return tensor

    def all_reduce_max(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._process_group_initialized:
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return tensor

    def close(self) -> None:
        if self._process_group_initialized:
            dist.destroy_process_group()

    def describe(self) -> str:
        if not self.is_distributed:
            return "single-process"
        return (
            f"distributed rank={self.rank} local_rank={self.local_rank} "
            f"world_size={self.world_size} backend={self.backend}"
        )


def resolve_device(
    device: str | torch.device | None,
    local_rank: int = 0,
) -> torch.device:
    if device is None or str(device).lower() == "auto":
        return torch.device(
            f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        )

    requested = str(device).lower()
    if requested == "gpu":
        requested = "cuda"
    if requested == "cuda":
        requested = f"cuda:{local_rank}"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but torch.cuda.is_available() is False in this environment."
        )
    if requested == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError(
                "MPS was requested, but torch.backends.mps.is_available() "
                "is False in this environment."
            )
    return torch.device(requested)


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


class GradientSync:
    """Average gradients across ranks with one flat collective.

    Used by the CUDA-graph training path, which bypasses DistributedDataParallel
    hooks so captured graphs never contain NCCL operations.
    """

    def __init__(self, parameters, context: DistributedContext):
        self.parameters = [p for p in parameters if p.requires_grad]
        self.context = context
        self.numel = sum(p.numel() for p in self.parameters)
        self.flat = None

    def sync(self) -> None:
        if not self.context.is_distributed:
            return
        if self.flat is None:
            reference = next(
                p.grad for p in self.parameters if p.grad is not None
            )
            self.flat = torch.empty(
                self.numel, dtype=reference.dtype, device=reference.device
            )
        offset = 0
        for parameter in self.parameters:
            count = parameter.numel()
            target = self.flat[offset : offset + count]
            if parameter.grad is None:
                target.zero_()
            else:
                target.copy_(parameter.grad.reshape(-1))
            offset += count
        self.context.all_reduce_sum(self.flat)
        self.flat.mul_(1.0 / self.context.world_size)
        offset = 0
        for parameter in self.parameters:
            count = parameter.numel()
            source = self.flat[offset : offset + count]
            if parameter.grad is None:
                parameter.grad = source.view_as(parameter).clone()
            else:
                parameter.grad.reshape(-1).copy_(source)
            offset += count


def _select_backend(device: torch.device) -> str:
    return "nccl" if device.type == "cuda" else "gloo"
