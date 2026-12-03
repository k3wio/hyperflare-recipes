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
        if type(layer) is not int or not 0 <= layer < 48:
            raise ValueError("decoder layer must be an integer in [0, 48)")
        prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp"
        extent = loader.shard.partition(640, alignment=32)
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
        """Load full unsharded [640] shared expert weights for row-local prefill execution."""
        if type(layer) is not int or not 0 <= layer < 48:
            raise ValueError("decoder layer must be an integer in [0, 48)")
        prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp"
        full = (0, 640)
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
    experts: fused_moe.PreparedExperts
    shared: SharedExpertWeights
    experts_a4_prefill: bool = False
    shared_replicated: SharedExpertWeights | None = None

    @classmethod
    def load(cls, loader: QwenWeightLoader, layer: int, *, scale_scratch=None) -> QwenMoeWeights:
        shared = SharedExpertWeights.load(loader, layer)
        shared_replicated = (
            SharedExpertWeights.load_replicated(loader, layer, gate=shared.gate)
            if layer >= 1 and loader.shard.world_size > 1 and loader.force_moe_decode_a16
            else None
        )
        return cls(
            loader.load_tensor(f"{TEXT_PREFIX}.layers.{layer}.mlp.gate.weight"),
            loader.load_experts(layer, scale_scratch=scale_scratch),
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
    def allocate(cls, tokens: int, device, *, intermediate=640) -> SharedExpertScratch:
        if tokens <= 0:
            raise ValueError("shared expert capacity must be positive")
        return cls(*(torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
                     for width in (2 * intermediate, intermediate, 2560, 1, 2560)))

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
    def allocate(cls, tokens: int, device, *, intermediate=640, output=None) -> QwenMoeScratch:
        if tokens <= 0:
            raise ValueError("MoE capacity must be positive")
        def zeros(width):
            return torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
        return cls(zeros(512), RouterScratch.allocate(tokens, device, experts=512, top_k=10),
            zeros(2560), zeros(2560) if output is None else output,
            SharedExpertScratch.allocate(tokens, device, intermediate=intermediate))

    def rows(self, tokens: int) -> QwenMoeScratch:
        if not 0 < tokens <= self.router_logits.shape[0]:
            raise ValueError("MoE rows exceed scratch capacity")
        return QwenMoeScratch(self.router_logits[:tokens], self.router.rows(tokens),
            self.routed_output[:tokens], self.output[:tokens], self.shared.rows(tokens))


class PreparedSharedExpert(PreparedMLP):
    """MXFP8 or stored BF16 SwiGLU with BF16 SiLU and sigmoid boundaries."""

    def __init__(self, source, weights: SharedExpertWeights, *, session: PreparationSession, name: str,
                 scratch: SharedExpertScratch | None = None, projection_workspace: ScratchArena | torch.Tensor | None = None,
                 input_encoded=None, gate_source: torch.Tensor | None = None):
        if source.ndim != 2 or source.shape[1] != 2560 or source.dtype != torch.bfloat16:
            raise ValueError("shared expert input must be BF16 [tokens, 2560]")
        def geometry(weight):
            return tuple(reversed(weight.shape)) if isinstance(weight, torch.Tensor) else (weight.in_features, weight.out_features)

        intermediate = geometry(weights.down)[0]
        if geometry(weights.gate_up) != (2560, 2 * intermediate):
            raise ValueError("shared gate/up projection must have geometry [2*intermediate,2560]")
        if geometry(weights.down) != (intermediate, 2560):
            raise ValueError("shared down projection must have geometry [2560,intermediate]")
        if tuple(weights.gate.shape) != (1, 2560):
            raise ValueError("shared expert gate must have geometry [1, 2560]")
        tokens, device = source.shape[0], source.device
        scratch = SharedExpertScratch.allocate(tokens, device, intermediate=intermediate) if scratch is None else scratch.rows(tokens)
        for field, width in zip(scratch.__dataclass_fields__, (2 * intermediate, intermediate, 2560, 1, 2560), strict=True):
            tensor = getattr(scratch, field)
            if tensor.shape != (tokens, width) or tensor.dtype != torch.bfloat16 or tensor.device != device or not tensor.is_contiguous():
                raise ValueError(f"shared expert {field} requires contiguous BF16 [{tokens}, {width}] on {device}")
            setattr(self, field, tensor)
        self.scratch = scratch
        from hyperflare_recipes.components import sm103

        self.accepts_input_encoded = (
            input_encoded is not None
            and not sm103.is_sm103(device)
            and projection_workspace is not None
            and isinstance(weights.gate_up, blockscaled.MXFP8LinearWeight)
        )
        super().__init__(source, MLPWeights(weights.gate_up, weights.down), self.gate_up,
            self.intermediate, self.projected, session=session, name=name,
            workspace=projection_workspace, activation_mode="auto",
            encoded=input_encoded if self.accepts_input_encoded else None)
        self.output = scratch.output
        gate_input = source if gate_source is None else gate_source
        if gate_input.ndim != 2 or gate_input.shape[1] != 2560 or gate_input.dtype != torch.bfloat16:
            raise ValueError("shared expert gate_source must be BF16 [gate_tokens, 2560]")
        gate_out = self.gate_logits[:gate_input.shape[0]]
        self.gate_projection = UnquantizedProjection(gate_input, weights.gate, gate_out,
            session=session, name=f"{name}.shared_gate")

    def functional(self, *, session):
        super().functional(session=session)
        self.gate_projection.functional(session=session)
        self.scratch = self.gate_logits = self.projected = None
        return self

    def project_mlp_runtime(self, source, *, encoded_bases=None):
        up_kw = {"encoded_bases": encoded_bases} if (self.accepts_input_encoded and encoded_bases is not None) else {}
        return super().__call__(source, **up_kw)

    def project_runtime(self, source, *, encoded_bases=None):
        return self.project_mlp_runtime(source, encoded_bases=encoded_bases), self.gate_projection(source)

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
                 input_encoded=None, router_tokens: int | None = None, reserve_sms: int = 0):
        if (weights.experts.num_experts, weights.experts.hidden_size) != (512, 2560):
            raise ValueError("Qwen MoE requires all 512 experts with hidden size 2560")
        if tuple(weights.router.shape) != (512, 2560):
            raise ValueError("Qwen router weight must have geometry [512, 2560]")
        if source.ndim != 2 or source.shape[1] != 2560 or source.dtype != torch.bfloat16:
            raise ValueError("Qwen MoE source must be BF16 [tokens, 2560]")
        if router_tokens is not None and (type(router_tokens) is not int or not 0 < router_tokens <= source.shape[0]):
            raise ValueError("router_tokens must be a positive integer within MoE token capacity")
        self.source = source
        self.router_tokens = source.shape[0] if router_tokens is None else router_tokens
        scratch = QwenMoeScratch.allocate(source.shape[0], source.device, intermediate=weights.experts.intermediate_size) if scratch is None else scratch.rows(source.shape[0])
        for tensor, width in ((scratch.router_logits, 512), (scratch.routed_output, 2560), (scratch.output, 2560)):
            if tensor.shape != (source.shape[0], width) or tensor.dtype != torch.bfloat16 or tensor.device != source.device or not tensor.is_contiguous():
                raise ValueError("MoE scratch geometry, BF16 dtype and device must match source")
        self.scratch = scratch
        router_source = source[:self.router_tokens]
        self.router_logits = scratch.router_logits[:self.router_tokens]
        self.router = scratch.router.rows(self.router_tokens)
        self.routed_output, self.output = scratch.routed_output, scratch.output
        self.router_projection = UnquantizedProjection(router_source, weights.router, self.router_logits,
            session=session, name=f"{name}.router")
        self.routing = PreparedRouter(self.router_logits, self.router, session=session, name=f"{name}.route_topk")
        will_concurrent_shared = (
            source.shape[0] <= 256 and self.router_tokens == source.shape[0]
            and isinstance(workspace, ScratchArena) and workspace is projection_workspace
            and workspace.overlap
        )
        self.shared = PreparedSharedExpert(source, weights.shared, session=session, name=f"{name}.shared",
            scratch=scratch.shared, projection_workspace=projection_workspace,
            input_encoded=None if will_concurrent_shared else input_encoded,
            gate_source=router_source if self.router_tokens < source.shape[0] else None)
        self.accepts_input_encoded = self.shared.accepts_input_encoded
        # Narrow packed NVFP4 A16 experts (I_tp2=320 <= 512) gain 1.13x-1.43x in cold
        # DRAM across M=3..64 with two resident W4A16 small-M CTAs per SM.
        activation_mode = getattr(
            getattr(getattr(weights.experts, "plan", None), "activation", None), "mode", None
        )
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
        self.experts = PreparedRoutedExperts(source, weights.experts, scratch.router.ids,
            scratch.router.weights, self.routed_output, session=session, name=f"{name}.experts", workspace=workspace,
            router_plan=self.routing.plan if self.router_tokens == source.shape[0] else None,
            a4_prefill=prefill and weights.experts_a4_prefill, reserve_sms=reserve_sms,
            w4a16_small_m_occupancy=small_m_occupancy)
        self.can_split_output = not getattr(self.experts, "reduces_into_shared", False)
        self._experts_accept_prequant = False
        tokens = int(source.shape[0])
        plan_q = getattr(self.experts.plan, "query", None)
        if plan_q is None and hasattr(self.experts.plan, "children"):
            child = self.experts.plan.children.get(tokens)
            plan_q = None if child is None else getattr(child, "query", None)
        controls = {} if plan_q is None else getattr(plan_q, "controls", {})
        experts_impl = getattr(weights.experts, "_impl", None)
        self.supports_row_shard_a4 = bool(
            prefill
            and weights.experts_a4_prefill
            and weights.shared_replicated is not None
            and self.router_tokens < tokens
            and bool(controls.get("w4a16_a4_prefill_enabled", False))
            and int(controls.get("w4a16_a4_prefill_terms", 1)) == 1
            and experts_impl is not None
            and getattr(experts_impl, "a4_prefill_scales", False)
            and getattr(experts_impl, "a1_gscale", None) is not None
        )
        self.local_shared = (
            PreparedSharedExpert(
                router_source,
                weights.shared_replicated,
                session=session,
                name=f"{name}.local_shared",
                projection_workspace=projection_workspace,
            )
            if self.supports_row_shard_a4
            else None
        )

        def finalize_prequant():
            try:
                from b12x.moe.fused_moe import supports_prequant_mxfp8
            except ImportError:
                return
            if not getattr(self.experts, "integrated_routing", False) and hasattr(self.experts, "plan"):
                self._experts_accept_prequant = bool(supports_prequant_mxfp8(self.experts.plan, tokens))
            if self.supports_row_shard_a4:
                from b12x.moe.fused_moe import supports_prequant_a4

                if not supports_prequant_a4(self.experts.plan, tokens):
                    raise RuntimeError(
                        f"{name}: row-sharded A4 prefill prepared without prequant A4 expert support"
                    )

        register_finalizer(session, finalize_prequant)
        self.concurrent_shared = None
        if will_concurrent_shared:
            self.concurrent_shared = ConcurrentSharedExpert(self.shared,
                parallel_plans=(self.router_projection.plan, self.routing.plan, self.experts.plan),
                gate_projection=self.shared.gate_projection, session=session, workspace=workspace,
                apply_gate=True)

            def finalize_overlap():
                self.concurrent_shared.defer_launch = (
                    source.shape[0] <= 2 and self.experts.binding.implementation == "micro")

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

    def route_shard_runtime(self, source: torch.Tensor):
        """Project and select top-k routes for a row-sharded or full token slice."""
        return self.routing(self.router_projection(source))

    def gate_shard_runtime(self, source: torch.Tensor) -> torch.Tensor:
        """Project the scalar shared-expert gate logit for a row-sharded token slice."""
        return self.shared.gate_projection(source)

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
                             route_weights: torch.Tensor, *,
                             shared_gate: torch.Tensor | None = None) -> torch.Tensor:
        """Execute shared and routed experts using precomputed top-k routes (and optional precomputed shared gate)."""
        if shared_gate is None:
            projected, gate = self.shared.project_runtime(source)
        else:
            projected = self.shared.project_mlp_runtime(source)
            gate = shared_gate
        if getattr(self.experts, "reduces_into_shared", False):
            staged = self.experts.stage_rows(source, route_ids, route_weights)
            shared = self.shared.finish_runtime(projected, gate)
            return self.experts.reduce(shared, staged=staged)
        routed = self.experts(source, route_ids, route_weights)
        return self.shared.finish_runtime(projected, gate, routed)

    def _functional(self, source, *, split_output: bool = False, input_encoded_bases=None,
                    prequant_a_values=None, prequant_a_scales=None):
        if self.concurrent_shared is None:
            projected, gate = self.shared.project_runtime(source, encoded_bases=input_encoded_bases)
        else:
            pending = self.concurrent_shared.start(source)
        routes = self.route_shard_runtime(source)
        if getattr(self.experts, "reduces_into_shared", False):
            if split_output:
                raise ValueError("split_output is unsupported when routed experts reduce into shared output")
            staged = self.experts.stage_rows(source, routes.ids, routes.weights)
            if self.concurrent_shared is not None:
                projected = self.concurrent_shared.finish(pending, staged.rows)
                if getattr(self.concurrent_shared, "apply_gate", False):
                    return self.experts.reduce(projected, staged=staged)
                gate = pending.gate
            shared = self.shared.finish_runtime(projected, gate)
            return self.experts.reduce(shared, staged=staged)
        expert_kw = {}
        if (
            prequant_a_values is not None
            and prequant_a_scales is not None
            and (getattr(self, "_experts_accept_prequant", False)
                 or getattr(self.experts, "accepts_prequant_mxfp8", False))
        ):
            expert_kw = dict(
                prequant_a_values=prequant_a_values.view(torch.uint8),
                prequant_a_scales=prequant_a_scales.view(torch.uint8),
            )
        routed = self.experts(source, routes.ids, routes.weights, **expert_kw)
        if self.concurrent_shared is not None:
            projected = self.concurrent_shared.finish(pending, routed)
            if getattr(self.concurrent_shared, "apply_gate", False):
                return (routed, projected) if split_output else routed + projected
            gate = pending.gate
        if split_output:
            shared = self.shared.finish_runtime(projected, gate)
            return routed, shared
        return self.shared.finish_runtime(projected, gate, routed)

    def __call__(self, source: torch.Tensor, *, split_output: bool = False, input_encoded_bases=None,
                 prequant_a_values=None, prequant_a_scales=None):
        return self._functional(
            source,
            split_output=split_output,
            input_encoded_bases=input_encoded_bases,
            prequant_a_values=prequant_a_values,
            prequant_a_scales=prequant_a_scales,
        )
