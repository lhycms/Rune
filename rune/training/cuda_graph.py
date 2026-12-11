"""Static-shape CUDA graph execution of a Möbius training step.

Batches are bucketed by atom and edge counts; the padded atoms and edges form
isolated dummy clusters whose energies are masked out through ``atom_mask``.
The captured region covers the model forward, the masked loss and the
backward pass; the optimizer and gradient clipping stay eager so parameter
updates never need to be re-recorded.
"""

from __future__ import annotations

import torch

from ..mobius.pair_table import set_capture_safe


_ATOM_BUCKET = 1024
_RADIAL_EDGE_BUCKET = 32768
_ANGULAR_EDGE_BUCKET = 16384
_MIN_DUMMY_ATOMS = 64


def _zero_grads(parameters) -> None:
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.zero_()


class _Bucket:
    def __init__(self, n_cap, radial_cap, angular_cap, structures, device):
        self.n_cap = n_cap
        self.radial_cap = radial_cap
        self.angular_cap = angular_cap
        self.structures = structures
        g = device
        self.types = torch.zeros(n_cap, dtype=torch.long, device=g)
        self.positions = torch.zeros((n_cap, 3), device=g)
        self.positions[:, 0] = torch.arange(n_cap, device=g, dtype=torch.float32) * 2.5
        self.atom_mask = torch.zeros(n_cap, device=g)
        self.radial_center = torch.zeros(radial_cap, dtype=torch.long, device=g)
        self.radial_neighbor = torch.zeros(radial_cap, dtype=torch.long, device=g)
        self.radial_offsets = torch.zeros((radial_cap, 3), device=g)
        self.angular_center = torch.zeros(angular_cap, dtype=torch.long, device=g)
        self.angular_neighbor = torch.zeros(angular_cap, dtype=torch.long, device=g)
        self.angular_offsets = torch.zeros((angular_cap, 3), device=g)
        self.counts = torch.zeros(structures + 1, dtype=torch.long, device=g)
        self.energy = torch.zeros(structures + 1, device=g)
        self.is_energy = torch.zeros(structures + 1, device=g)
        self.forces = torch.zeros((n_cap, 3), device=g)
        self.virial = torch.zeros((structures + 1, 9), device=g)
        self.is_virial = torch.zeros(structures + 1, device=g)
        self.norm_counts = torch.ones(3, device=g)
        self.radial_tail = torch.arange(radial_cap, device=g)
        self.angular_tail = torch.arange(angular_cap, device=g)
        self.graph = None
        self.loss = None
        self.sums = None
        self.local_counts = None

    def static_batch(self) -> dict:
        return {
            "types": self.types,
            "positions": self.positions,
            "atom_mask": self.atom_mask,
            "radial_center": self.radial_center,
            "radial_neighbor": self.radial_neighbor,
            "radial_offsets": self.radial_offsets,
            "angular_center": self.angular_center,
            "angular_neighbor": self.angular_neighbor,
            "angular_offsets": self.angular_offsets,
            "n_atoms_per_structure": self.counts,
            "energy": self.energy,
            "is_energy": self.is_energy,
            "forces": self.forces,
            "virial": self.virial,
            "is_virial": self.is_virial,
            "compute_forces": True,
            "compute_virial": True,
        }

    def copy_inputs(self, batch: dict) -> None:
        missing = [
            key
            for key in ("energy", "is_energy", "forces", "virial", "is_virial")
            if key not in batch
        ]
        if missing:
            raise ValueError(
                "runtime.cuda_graph requires energy, force and virial labels in "
                f"every training batch; missing {missing}."
            )
        n_real = int(batch["types"].numel())
        radial_real = int(batch["radial_center"].numel())
        angular_real = int(batch["angular_center"].numel())
        structures_real = int(batch["n_atoms_per_structure"].numel())
        if (
            n_real > self.n_cap
            or radial_real > self.radial_cap
            or angular_real > self.angular_cap
            or structures_real > self.structures
        ):
            raise ValueError("Batch exceeds its CUDA graph bucket capacity.")
        device = self.types.device
        self.types[:n_real].copy_(batch["types"], non_blocking=True)
        self.positions[:n_real].copy_(batch["positions"], non_blocking=True)
        self.positions[n_real:, 0] = torch.arange(
            n_real, self.n_cap, device=device, dtype=torch.float32
        ) * 2.5
        self.positions[n_real:, 1:].zero_()
        self.atom_mask.zero_()
        self.atom_mask[:n_real] = 1.0
        self.radial_center[:radial_real].copy_(batch["radial_center"], non_blocking=True)
        self.radial_neighbor[:radial_real].copy_(batch["radial_neighbor"], non_blocking=True)
        self.radial_offsets[:radial_real].copy_(batch["radial_offsets"], non_blocking=True)
        self.angular_center[:angular_real].copy_(batch["angular_center"], non_blocking=True)
        self.angular_neighbor[:angular_real].copy_(batch["angular_neighbor"], non_blocking=True)
        self.angular_offsets[:angular_real].copy_(batch["angular_offsets"], non_blocking=True)
        dummies = self.n_cap - n_real
        if radial_real < self.radial_cap:
            relative = torch.remainder(self.radial_tail[radial_real:] - radial_real, dummies - 1)
            self.radial_center[radial_real:] = n_real + relative
            self.radial_neighbor[radial_real:] = n_real + relative + 1
            self.radial_offsets[radial_real:].zero_()
        if angular_real < self.angular_cap:
            relative = torch.remainder(self.angular_tail[angular_real:] - angular_real, dummies - 1)
            self.angular_center[angular_real:] = n_real + relative
            self.angular_neighbor[angular_real:] = n_real + relative + 1
            self.angular_offsets[angular_real:].zero_()
        self.counts.zero_()
        self.counts[:structures_real].copy_(batch["n_atoms_per_structure"], non_blocking=True)
        self.counts[self.structures] = self.n_cap - n_real
        self.energy.zero_()
        self.is_energy.zero_()
        self.energy[:structures_real].copy_(batch["energy"], non_blocking=True)
        self.is_energy[:structures_real].copy_(batch["is_energy"].float(), non_blocking=True)
        self.forces.zero_()
        self.forces[:n_real].copy_(batch["forces"], non_blocking=True)
        self.virial.zero_()
        self.is_virial.zero_()
        self.virial[:structures_real].copy_(batch["virial"], non_blocking=True)
        self.is_virial[:structures_real].copy_(batch["is_virial"].float(), non_blocking=True)


class GraphStepper:
    """Execute training micro-batches through captured CUDA graphs."""

    def __init__(
        self,
        model,
        structures: int,
        loss_weights,
        device,
        compile_descriptor: bool = True,
        world_size: int = 1,
    ):
        self.model = model
        self.structures = int(structures)
        self.device = device
        self.weights = torch.tensor(
            [
                float(loss_weights["energy"]),
                float(loss_weights["forces"]),
                float(loss_weights["virial"]),
            ],
            device=device,
        )
        # Distributed training keeps the DDP convention: scale the local loss
        # by the world size so the averaged gradient all-reduce yields the
        # global loss gradient.
        self.gradient_scale = float(max(1, int(world_size)))
        self.buckets: dict[tuple[int, int, int], _Bucket] = {}
        self.stream = torch.cuda.Stream(device=device)
        self.pool = torch.cuda.graph_pool_handle()
        self.parameters = list(model.parameters())
        self.compile_descriptor = compile_descriptor
        self.compiled = False
        self._eager_compute_state = None
        self._eager_contract = None

    def _install_compile(self) -> None:
        descriptor = getattr(self.model, "descriptor", None)
        if descriptor is None or not hasattr(descriptor, "compute_state"):
            return
        self._eager_compute_state = descriptor.compute_state
        self._eager_contract = descriptor.contract_forces
        try:
            descriptor.compute_state = torch.compile(
                self._eager_compute_state, dynamic=True
            )
            descriptor.contract_forces = torch.compile(
                self._eager_contract, dynamic=True
            )
            self.compiled = True
        except Exception:
            self._restore_eager()

    def _restore_eager(self) -> None:
        descriptor = getattr(self.model, "descriptor", None)
        if descriptor is not None and self._eager_compute_state is not None:
            descriptor.compute_state = self._eager_compute_state
            descriptor.contract_forces = self._eager_contract
        self.compiled = False

    def zero_grads(self) -> None:
        _zero_grads(self.parameters)

    def _bucket_for(self, batch: dict, normalization_counts: torch.Tensor) -> _Bucket:
        n_real = int(batch["types"].numel()) + _MIN_DUMMY_ATOMS
        n_cap = (n_real + _ATOM_BUCKET - 1) // _ATOM_BUCKET * _ATOM_BUCKET
        radial = int(batch["radial_center"].numel())
        angular = int(batch["angular_center"].numel())
        radial_cap = max(_RADIAL_EDGE_BUCKET, (radial + _RADIAL_EDGE_BUCKET - 1) // _RADIAL_EDGE_BUCKET * _RADIAL_EDGE_BUCKET)
        angular_cap = max(_ANGULAR_EDGE_BUCKET, (angular + _ANGULAR_EDGE_BUCKET - 1) // _ANGULAR_EDGE_BUCKET * _ANGULAR_EDGE_BUCKET)
        key = (n_cap, radial_cap, angular_cap)
        bucket = self.buckets.get(key)
        if bucket is None:
            bucket = _Bucket(n_cap, radial_cap, angular_cap, self.structures, self.device)
            self.buckets[key] = bucket
            self._capture(bucket, batch, normalization_counts)
        return bucket

    def _run_step(self, bucket: _Bucket):
        prediction = self.model(bucket.static_batch())
        n_atoms = bucket.counts.float().clamp_min(1.0)
        predicted_energy = prediction["energy"] / n_atoms
        target_energy = bucket.energy / n_atoms
        predicted_virial = prediction["virial"].reshape(-1, 3, 3)
        target_virial = bucket.virial.reshape(-1, 3, 3)
        predicted_components = torch.stack(
            (
                predicted_virial[:, 0, 0],
                predicted_virial[:, 1, 1],
                predicted_virial[:, 2, 2],
                predicted_virial[:, 0, 1],
                predicted_virial[:, 0, 2],
                predicted_virial[:, 1, 2],
            ),
            dim=-1,
        )
        target_components = torch.stack(
            (
                target_virial[:, 0, 0],
                target_virial[:, 1, 1],
                target_virial[:, 2, 2],
                target_virial[:, 0, 1],
                target_virial[:, 0, 2],
                target_virial[:, 1, 2],
            ),
            dim=-1,
        )
        per_atom = n_atoms.unsqueeze(-1)
        sums = torch.stack(
            (
                (torch.abs(predicted_energy - target_energy) * bucket.is_energy).sum(),
                (
                    torch.abs(prediction["forces"] - bucket.forces)
                    * bucket.atom_mask.unsqueeze(-1)
                ).sum(),
                (
                    torch.abs(predicted_components / per_atom - target_components / per_atom)
                    * bucket.is_virial.unsqueeze(-1)
                ).sum(),
            )
        )
        local_counts = torch.stack(
            (
                bucket.is_energy.sum(),
                bucket.atom_mask.sum() * 3.0,
                bucket.is_virial.sum() * 6.0,
            )
        )
        loss = (
            sums * self.weights / bucket.norm_counts.clamp_min(1.0)
        ).sum() * self.gradient_scale
        loss.backward()
        return loss, sums, local_counts

    def _capture(self, bucket: _Bucket, batch: dict, normalization_counts: torch.Tensor) -> None:
        bucket.norm_counts.copy_(normalization_counts)
        bucket.copy_inputs(batch)
        saved = [
            parameter.grad.detach().clone() if parameter.grad is not None else None
            for parameter in self.parameters
        ]
        if self.compile_descriptor and self._eager_compute_state is None:
            self._install_compile()
        set_capture_safe(True)
        try:
            stream = self.stream
            stream.wait_stream(torch.cuda.current_stream())
            self.zero_grads()
            with torch.cuda.stream(stream):
                try:
                    for _ in range(1):
                        self._run_step(bucket)
                        self.zero_grads()
                except Exception:
                    if not self.compiled:
                        raise
                    torch.cuda.synchronize()
                    self._restore_eager()
                    for _ in range(1):
                        self._run_step(bucket)
                        self.zero_grads()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self.zero_grads()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, pool=self.pool):
                bucket.loss, bucket.sums, bucket.local_counts = self._run_step(bucket)
            torch.cuda.synchronize()
            self.zero_grads()
            bucket.graph = graph
        finally:
            set_capture_safe(False)
        for parameter, previous in zip(self.parameters, saved):
            if parameter.grad is None:
                continue
            if previous is None:
                parameter.grad.zero_()
            else:
                parameter.grad.copy_(previous)

    def step(self, batch: dict, normalization_counts: torch.Tensor):
        bucket = self._bucket_for(batch, normalization_counts)
        bucket.norm_counts.copy_(normalization_counts)
        bucket.copy_inputs(batch)
        bucket.graph.replay()
        return bucket.sums.detach(), bucket.local_counts.detach()
