# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen routed NVFP4 experts and the shared MXFP8 expert."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from b12x.gemm import blockscaled
from b12x.moe import fused_moe
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.weights import MLPWeights
from .checkpoint_schema import TEXT_PREFIX
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import register_finalizer

from .weights import QwenWeightLoader
from ignition.preparation.rebuild_manifest import weight_container


@weight_container(('gate_up', 'down', 'gate'))
@dataclass(frozen=True)
class SharedExpertWeights:
    gate_up: blockscaled.Weight | torch.Tensor
    down: blockscaled.Weight | torch.Tensor
    gate: torch.Tensor

    @classmethod
    def load(cls, loader: QwenWeightLoader, layer: int) -> SharedExpertWeights:
        g = loader.geometry
        if type(layer) is not int or not 0 <= layer < g.num_hidden_layers:
            raise ValueError(f"decoder layer must be an integer in [0, {g.num_hidden_layers})")
        prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp"
        extent = loader.shard.partition(g.shared_expert_intermediate_size, alignment=32)
        return cls(
            loader.load_linear_group(tuple(f"{prefix}.shared_expert.{name}" for name in ("gate_proj", "up_proj")),
                                    row_ranges=(extent, extent)),
            loader.load_linear(f"{prefix}.shared_expert.down_proj", columns=extent),
            loader.load_tensor(f"{prefix}.shared_expert_gate.weight"),
        )

    @classmethod
    def load_replicated(
        cls,
        loader: QwenWeightLoader,
        layer: int,
        *,
        gate: torch.Tensor | None = None,
    ) -> SharedExpertWeights:
        """Load full unsharded shared expert weights for row-local prefill execution."""
        g = loader.geometry
        if type(layer) is not int or not 0 <= layer < g.num_hidden_layers:
            raise ValueError(f"decoder layer must be an integer in [0, {g.num_hidden_layers})")
        prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp"
        full = (0, g.shared_expert_intermediate_size)
        return cls(
            loader.load_linear_group(tuple(f"{prefix}.shared_expert.{name}" for name in ("gate_proj", "up_proj")),
                                    row_ranges=(full, full)),
            loader.load_linear(f"{prefix}.shared_expert.down_proj", columns=full),
            loader.load_tensor(f"{prefix}.shared_expert_gate.weight") if gate is None else gate,
        )


@weight_container(('router', 'experts', 'shared', 'shared_replicated'))
@dataclass(frozen=True)
class QwenMoeWeights:
    router: torch.Tensor
    experts: fused_moe.PreparedExperts | object
    shared: SharedExpertWeights
    experts_a4_prefill: bool = False
    shared_replicated: SharedExpertWeights | None = None

    @classmethod
    def load(
        cls,
        loader: QwenWeightLoader,
        layer: int,
        *,
        scale_scratch=None,
        tiered_packer=None,
        include_replicated_shared: bool = True,
    ) -> QwenMoeWeights:
        shared = SharedExpertWeights.load(loader, layer)
        router = loader.load_tensor(f"{TEXT_PREFIX}.layers.{layer}.mlp.gate.weight")
        experts = (
            tiered_packer.load_or_ingest(
                layer, lambda: loader.load_experts(layer, scale_scratch=scale_scratch), device=loader.device,
            )
            if tiered_packer is not None
            else loader.load_experts(layer, scale_scratch=scale_scratch)
        )
        device = torch.device(loader.device)
        is_sm120 = device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 0)
        shared_replicated = (
            SharedExpertWeights.load_replicated(loader, layer, gate=shared.gate)
            if (
                include_replicated_shared
                and is_sm120
                and tiered_packer is None
                and layer >= 1
                and loader.shard.world_size > 1
                and loader.force_moe_decode_a16
            )
            else None
        )
        return cls(
            router,
            experts,
            shared,
            experts_a4_prefill=loader.force_moe_decode_a16,
            shared_replicated=shared_replicated,
        )


@dataclass(frozen=True)
class SharedExpertScratch:
    gate_up: torch.Tensor
    intermediate: torch.Tensor
    projected: torch.Tensor
    gate_logits: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device, *, intermediate=640, hidden_size=2560) -> SharedExpertScratch:
        if tokens <= 0:
            raise ValueError("shared expert capacity must be positive")
        return cls(*(torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
                     for width in (2 * intermediate, intermediate, hidden_size, 1, hidden_size)))

    def rows(self, tokens: int) -> SharedExpertScratch:
        if not 0 < tokens <= self.gate_up.shape[0]:
            raise ValueError("shared expert rows exceed scratch capacity")
        return SharedExpertScratch(*(getattr(self, field)[:tokens] for field in self.__dataclass_fields__))


@dataclass(frozen=True)
class QwenMoeScratch:
    """Tensor examples for routed and shared expert preparation."""

    router_logits: torch.Tensor
    router: RouterScratch
    routed_output: torch.Tensor
    output: torch.Tensor
    shared: SharedExpertScratch

    @classmethod
    def allocate(
        cls, tokens: int, device, *, intermediate=640, hidden_size=2560, num_experts=512, top_k=10, output=None
    ) -> QwenMoeScratch:
        if tokens <= 0:
            raise ValueError("MoE capacity must be positive")
        def zeros(width):
            return torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
        return cls(zeros(num_experts), RouterScratch.allocate(tokens, device, experts=num_experts, top_k=top_k),
            zeros(hidden_size), zeros(hidden_size) if output is None else output,
            SharedExpertScratch.allocate(tokens, device, intermediate=intermediate, hidden_size=hidden_size))

    def rows(self, tokens: int) -> QwenMoeScratch:
        if not 0 < tokens <= self.router_logits.shape[0]:
            raise ValueError("MoE rows exceed scratch capacity")
        return QwenMoeScratch(self.router_logits[:tokens], self.router.rows(tokens),
            self.routed_output[:tokens], self.output[:tokens], self.shared.rows(tokens))


class PreparedSharedExpert(PreparedMLP):
    """MXFP8 or stored BF16 SwiGLU with BF16 SiLU and sigmoid boundaries."""

    def __init__(self, source, weights: SharedExpertWeights, *, session: PreparationSession, name: str,
                 scratch: SharedExpertScratch | None = None, projection_workspace: ScratchArena | torch.Tensor | None = None,
                 gate_source: torch.Tensor | None = None):
        if source.ndim != 2 or source.shape[1] not in (2048, 2560) or source.dtype != torch.bfloat16:
            raise ValueError("shared expert input must be BF16 [tokens, hidden_size]")
        hidden_size = source.shape[1]
        def geometry(weight):
            return tuple(reversed(weight.shape)) if isinstance(weight, torch.Tensor) else (weight.in_features, weight.out_features)

        intermediate = geometry(weights.down)[0]
        if geometry(weights.gate_up) != (hidden_size, 2 * intermediate):
            raise ValueError(f"shared gate/up projection must have geometry [2*intermediate,{hidden_size}]")
        if geometry(weights.down) != (intermediate, hidden_size):
            raise ValueError(f"shared down projection must have geometry [{hidden_size},intermediate]")
        if tuple(weights.gate.shape) != (1, hidden_size):
            raise ValueError(f"shared expert gate must have geometry [1, {hidden_size}]")
        tokens, device = source.shape[0], source.device
        scratch = SharedExpertScratch.allocate(tokens, device, intermediate=intermediate, hidden_size=hidden_size) if scratch is None else scratch.rows(tokens)
        for field, width in zip(scratch.__dataclass_fields__, (2 * intermediate, intermediate, hidden_size, 1, hidden_size), strict=True):
            tensor = getattr(scratch, field)
            if tensor.shape != (tokens, width) or tensor.dtype != torch.bfloat16 or tensor.device != device or not tensor.is_contiguous():
                raise ValueError(f"shared expert {field} requires contiguous BF16 [{tokens}, {width}] on {device}")
            setattr(self, field, tensor)
        self.scratch = scratch
        super().__init__(source, MLPWeights(weights.gate_up, weights.down), self.gate_up,
            self.intermediate, self.projected, session=session, name=name,
            workspace=projection_workspace, activation_mode="auto")
        self.output = scratch.output
        gate_input = source if gate_source is None else gate_source
        if (gate_input.ndim != 2 or gate_input.shape[1] != hidden_size or gate_input.dtype != torch.bfloat16
                or gate_input.device != device or not gate_input.is_contiguous()
                or not 0 < gate_input.shape[0] <= tokens):
            raise ValueError(f"shared expert gate input must be contiguous BF16 [<=tokens, {hidden_size}]")
        self.gate_projection = UnquantizedProjection(gate_input, weights.gate, self.gate_logits[:gate_input.shape[0]],
            session=session, name=f"{name}.shared_gate")

    def functional(self, *, session):
        super().functional(session=session)
        self.gate_projection.functional(session=session)
        self.scratch = self.gate_logits = self.projected = None
        return self

    def project_mlp_runtime(self, source):
        return super().__call__(source)

    def project_runtime(self, source):
        return super().__call__(source), self.gate_projection(source)

    @staticmethod
    def finish_runtime(projected, gate, routed=None):
        shared = projected * torch.sigmoid(gate)
        return shared if routed is None else routed + shared


class PreparedQwenMoe:
    """Native FP32 routing and shared-expert composition around routed experts.

    Preparation retains selected plans, weights, and tensor layouts. Calls
    allocate local outputs and workspaces before CUDA graph capture. Native
    replay executes the captured nodes without calling this Python object.
    """

    def __init__(self, source, weights: QwenMoeWeights, *, session: PreparationSession, name: str,
                 scratch: QwenMoeScratch | None = None, workspace: ScratchArena | torch.Tensor | None = None,
                 projection_workspace: ScratchArena | torch.Tensor | None = None, prefill: bool = False,
                 num_valid_tokens: torch.Tensor | None = None, reserve_sms: int = 0,
                 shard_source: torch.Tensor | None = None, allow_row_shard_a4: bool = False,
                 local_shared_scratch: SharedExpertScratch | None = None):
        num_experts, hidden_size = weights.experts.num_experts, weights.experts.hidden_size
        if (num_experts, hidden_size) not in ((512, 2560), (256, 2048)):
            raise ValueError("Qwen MoE requires all 512 experts (hidden 2560) or all 256 experts (hidden 2048)")
        top_k = 10 if num_experts == 512 else 8
        if tuple(weights.router.shape) != (num_experts, hidden_size):
            raise ValueError(f"Qwen router weight must have geometry [{num_experts}, {hidden_size}]")
        if source.ndim != 2 or source.shape[1] != hidden_size or source.dtype != torch.bfloat16:
            raise ValueError(f"Qwen MoE source must be BF16 [tokens, {hidden_size}]")
        if shard_source is not None and num_valid_tokens is not None:
            raise ValueError("sharded MoE routing does not accept full-chunk num_valid_tokens")
        self.hidden_size = hidden_size
        self.top_k = top_k
        self.source = source
        scratch = (
            QwenMoeScratch.allocate(
                source.shape[0], source.device, intermediate=weights.experts.intermediate_size,
                hidden_size=hidden_size, num_experts=num_experts, top_k=top_k,
            )
            if scratch is None else scratch.rows(source.shape[0])
        )
        for tensor, width in ((scratch.router_logits, num_experts), (scratch.routed_output, hidden_size), (scratch.output, hidden_size)):
            if tensor.shape != (source.shape[0], width) or tensor.dtype != torch.bfloat16 or tensor.device != source.device or not tensor.is_contiguous():
                raise ValueError("MoE scratch geometry, BF16 dtype and device must match source")
        self.scratch = scratch
        self.router_logits, self.router = scratch.router_logits, scratch.router
        self.routed_output, self.output = scratch.routed_output, scratch.output
        route_in = source if shard_source is None else shard_source
        if (route_in.ndim != 2 or route_in.shape[1] != hidden_size or route_in.dtype != torch.bfloat16
                or route_in.device != source.device or not route_in.is_contiguous()
                or not 0 < route_in.shape[0] <= source.shape[0]):
            raise ValueError(f"Qwen MoE shard source must be contiguous BF16 [<=tokens, {hidden_size}]")
        route_tokens = route_in.shape[0]
        self.router_projection = UnquantizedProjection(route_in, weights.router, self.router_logits[:route_tokens],
            session=session, name=f"{name}.router")
        self.routing = PreparedRouter(self.router_logits[:route_tokens], self.router.rows(route_tokens),
            session=session, name=f"{name}.route_topk", num_valid_tokens=num_valid_tokens)
        self.shared = PreparedSharedExpert(source, weights.shared, session=session, name=f"{name}.shared",
            scratch=scratch.shared, projection_workspace=projection_workspace, gate_source=shard_source)
        experts_plan = getattr(weights.experts, "plan", None)
        if experts_plan is None:
            staged_weights = getattr(getattr(weights.experts, "runtime", None), "staged_experts_weights", None)
            experts_plan = getattr(staged_weights, "plan", None)
        activation_mode = getattr(getattr(experts_plan, "activation", None), "mode", None)
        # Narrow packed NVFP4 A16 decode experts (rank-local intermediate <= 512)
        # benefit from two persistent CTAs per SM starting at M=3 to hide GDDR7
        # latency; M=1..2 stays at 1 CTA/SM where single-wave occupancy is faster.
        small_m_occupancy = (
            2
            if (
                not prefill
                and reserve_sms == 0
                and activation_mode == fused_moe.ActivationMode.A16
                and weights.experts.intermediate_size <= 512
                and source.shape[0] >= 3
            )
            else None
        )
        self.experts = PreparedRoutedExperts(source, weights.experts, self.router.ids,
            self.router.weights, self.routed_output, session=session, name=f"{name}.experts", workspace=workspace,
            router_plan=self.routing.plan, a4_prefill=prefill and weights.experts_a4_prefill,
            reserve_sms=reserve_sms, w4a16_small_m_occupancy=small_m_occupancy)
        tokens = int(source.shape[0])
        self.supports_row_shard_a4 = bool(
            allow_row_shard_a4
            and prefill
            and weights.shared_replicated is not None
            and route_tokens < tokens
            and getattr(self.experts, "supports_a4_prequant", False)
        )
        self.local_shared = (
            PreparedSharedExpert(
                route_in,
                weights.shared_replicated,
                session=session,
                name=f"{name}.local_shared",
                scratch=local_shared_scratch,
                projection_workspace=projection_workspace,
            )
            if self.supports_row_shard_a4
            else None
        )
        if self.supports_row_shard_a4:
            def verify_prequant_a4():
                from b12x.moe.fused_moe import supports_prequant_a4

                if not supports_prequant_a4(self.experts.plan, tokens):
                    raise RuntimeError(
                        f"{name}: row-sharded A4 prefill prepared without prequant A4 expert support"
                    )

            register_finalizer(session, verify_prequant_a4)
        self.concurrent_shared = None
        if (shard_source is None and source.shape[0] <= 256 and isinstance(workspace, ScratchArena)
                and workspace is projection_workspace and workspace.overlap):
            self.concurrent_shared = ConcurrentSharedExpert(self.shared,
                parallel_plans=(self.router_projection.plan, self.routing.plan, self.experts.plan),
                gate_projection=self.shared.gate_projection, session=session, workspace=workspace)

            def finalize_overlap():
                self.concurrent_shared.defer_launch = (
                    source.shape[0] <= 2 and getattr(self.experts.binding, "implementation", None) == "micro")

            register_finalizer(session, finalize_overlap, workspace=workspace)

    def functional(self, *, session):
        self.router_projection.functional(session=session)
        self.routing.functional(session=session)
        self.experts.functional(session=session)
        if self.concurrent_shared is None:
            self.shared.functional(session=session)
        else:
            self.concurrent_shared.functional(session=session)
        if self.local_shared is not None:
            self.local_shared.functional(session=session)
        self.source = self.scratch = self.router_logits = self.router = None
        self.routed_output = self.output = None
        return self

    def route_shard_runtime(self, shard_source: torch.Tensor, *, include_shared_gate: bool = True):
        logits = self.router_projection(shard_source)
        routes = self.routing(logits)
        gate = self.shared.gate_projection(shard_source) if include_shared_gate else None
        return routes.ids, routes.weights, gate

    def a4_quant_shard_runtime(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize a row-sharded BF16 token slice into A4-packed (x_q, x_sf)."""
        return self.experts.a4_quant_shard(source)

    def local_shared_runtime(self, source: torch.Tensor) -> torch.Tensor:
        """Run the replicated full-width shared expert on a row-sharded token slice."""
        if self.local_shared is None:
            raise RuntimeError("local_shared_runtime requires prepared replicated shared expert")
        projected, gate = self.local_shared.project_runtime(source)
        return self.local_shared.finish_runtime(projected, gate)

    def run_gathered_a4_runtime(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Execute routed experts from gathered A4-packed (x_q, x_sf) and routes (no shared expert)."""
        return self.experts.call_a4_prequant(x_q, x_sf, route_ids, route_weights)

    def run_gathered_runtime(self, source: torch.Tensor, route_ids: torch.Tensor,
                             route_weights: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        projected = self.shared.project_mlp_runtime(source)
        if getattr(self.experts, "reduces_into_shared", False):
            staged = self.experts.stage_rows(source, route_ids, route_weights)
            shared = self.shared.finish_runtime(projected, gate)
            return self.experts.reduce(shared, staged=staged)
        routed = self.experts(source, route_ids, route_weights)
        return self.shared.finish_runtime(projected, gate, routed)

    def parts_runtime(
        self,
        source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(routed, shared_projected, shared_gate)`` before gated addition."""
        if getattr(self.experts, "reduces_into_shared", False):
            raise ValueError("parts_runtime requires separate routed and shared expert outputs")
        if self.concurrent_shared is None:
            projected, gate = self.shared.project_runtime(source)
        else:
            pending = self.concurrent_shared.start(source)
        logits = self.router_projection(source)
        routes = (self.routing(logits) if num_valid_tokens is None
                  else self.routing(logits, num_valid_tokens=num_valid_tokens))
        routed = self.experts(source, routes.ids, routes.weights, num_valid_tokens=num_valid_tokens)
        if self.concurrent_shared is not None:
            projected = self.concurrent_shared.finish(pending, routed)
            gate = pending.gate
        return routed, projected, gate

    def _functional(self, source, *, num_valid_tokens=None, combine_output=True):
        if self.concurrent_shared is None:
            projected, gate = self.shared.project_runtime(source)
        else:
            pending = self.concurrent_shared.start(source)
        logits = self.router_projection(source)
        routes = (self.routing(logits) if num_valid_tokens is None
                  else self.routing(logits, num_valid_tokens=num_valid_tokens))
        if getattr(self.experts, "reduces_into_shared", False):
            staged = self.experts.stage_rows(source, routes.ids, routes.weights)
            if self.concurrent_shared is not None:
                projected = self.concurrent_shared.finish(pending, staged.rows)
                gate = pending.gate
            shared = self.shared.finish_runtime(projected, gate)
            return self.experts.reduce(shared, staged=staged)
        routed = self.experts(source, routes.ids, routes.weights, num_valid_tokens=num_valid_tokens)
        if self.concurrent_shared is not None:
            projected = self.concurrent_shared.finish(pending, routed)
            gate = pending.gate
        if not combine_output:
            return routed, self.shared.finish_runtime(projected, gate)
        return self.shared.finish_runtime(projected, gate, routed)

    def __call__(self, source: torch.Tensor, *, num_valid_tokens=None, combine_output=True) -> torch.Tensor:
        return self._functional(source, num_valid_tokens=num_valid_tokens, combine_output=combine_output)
