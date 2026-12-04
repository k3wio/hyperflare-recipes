# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen hyperconnection mixing and residual injection."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
from b12x.norm.hyperconnection import api as hc
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

from hyperflare_recipes.components.hyperconnection_combine import (
    launch_combine_norm,
    launch_tiled_combine_down,
    supports_tiled_combine_down,
    supports_triton_combine_norm,
    warmup_combine_norm,
    warmup_tiled_combine_down,
)
from hyperflare_recipes.components.hyperconnection_gate import (
    PreparedHyperconnectionGate,
    PreparedShardedHyperconnectionGate,
    supports_m1_triton_gate,
)
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.fixtures import hyperconnection as hc_fixtures
from ignition.preparation.tuning import declare, register_finalizer
from ignition.preparation.persistent import persistent_copy, persistent_zeros


def hyperconnection_extents(shard, sharded: bool, *, full_lowrank: int = 320):
    """Partition the lowrank axis while retaining normalization and injection weights."""
    if not sharded:
        return {}
    if shard.world_size < 2:
        raise ValueError("hyperconnection sharding requires tensor parallelism")
    lowrank = slice(*shard.partition(full_lowrank, alignment=16))
    return {"input_mix_weight_down.weight": lowrank,
            "input_mix_weight_up.weight": (slice(None), lowrank)}


def normalization_gain(module):
    """Retain one FP32 gain for every prepared use of an immutable mixer."""
    gain = getattr(module, "_flare_norm_gain", None)
    if gain is None:
        gain = persistent_copy((1.0 + module.hc_norm.weight.detach().float()).contiguous())
        module._flare_norm_gain = gain
    return gain


def make_mxfp8_encoded_bases(
    a_values: torch.Tensor,
    a_scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(values, scale_rows, scale_mma)`` bases from gate-emitted MXFP8 outputs."""
    from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma

    rows, hidden = a_values.shape
    scale_rows = a_scales.view(1, rows, hidden // 32)
    scale_mma = pack_mxfp8_scale_mma(a_scales, hidden)
    return a_values, scale_rows, scale_mma


def packed_down_projection(module: torch.nn.Module) -> torch.Tensor:
    if module.block_inject_weight is None:
        return module.input_mix_weight_down.weight
    packed = getattr(module, "packed_down_injection", None)
    if packed is None:
        down = module.input_mix_weight_down.weight
        injection = module.block_inject_weight.weight
        rows = down.shape[0] + injection.shape[0]
        packed = persistent_zeros(((rows + 15) // 16 * 16, down.shape[1]), dtype=down.dtype, device=down.device)
        with torch.no_grad():
            packed[:down.shape[0]].copy_(down)
            packed[down.shape[0]:rows].copy_(injection)
        module.input_mix_weight_down.weight = torch.nn.Parameter(packed[:down.shape[0]], requires_grad=False)
        module.block_inject_weight.weight = torch.nn.Parameter(packed[down.shape[0]:rows], requires_grad=False)
        module.register_buffer("packed_down_injection", packed, persistent=False)
    return packed


@dataclass(frozen=True)
class HyperconnectionScratch:
    """Shared activations and transient storage for serialized mixers.

    Gate workspace holds local partial logits for sharded mixers and private
    scratch for fused replicated mixers. Reduced logits have separate storage.
    """

    normalized: torch.Tensor
    projected_down: torch.Tensor
    bottleneck: torch.Tensor
    gate_workspace: torch.Tensor
    injection_logits: torch.Tensor
    block_input: torch.Tensor
    down_and_injection: torch.Tensor
    gate_logits: torch.Tensor | None = None

    @classmethod
    def allocate(cls, tokens: int, device: torch.device, *, projected=None,
                 block_input=None, lowrank: int = 320, hidden_size: int = 2560,
                 full_lowrank: int | None = None) -> HyperconnectionScratch:
        if tokens <= 0:
            raise ValueError("hyperconnection token capacity must be positive")
        if hidden_size not in (2048, 2560):
            raise ValueError("Qwen hyperconnection hidden_size must be 2048 or 2560")
        if full_lowrank is None:
            full_lowrank = 320 if hidden_size == 2560 else 256
        valid_lowranks = tuple(full_lowrank // ws for ws in (4, 2, 1))
        if lowrank not in valid_lowranks:
            raise ValueError(f"Qwen hyperconnection lowrank must be in {valid_lowranks}")
        residual_width = 4 * hidden_size
        def zeros(width):
            return torch.zeros((tokens, width), device=device, dtype=torch.bfloat16)
        normalized = zeros(residual_width)
        projected = zeros((lowrank + 4 + 15) // 16 * 16) if projected is None else projected
        bottleneck, gate_workspace = zeros(lowrank), zeros(residual_width)
        block_input = zeros(hidden_size) if block_input is None else block_input
        return cls(normalized, projected[:, :lowrank], bottleneck, gate_workspace,
                   projected[:, lowrank:lowrank + 4], block_input, projected,
                   zeros(residual_width) if lowrank < full_lowrank else None)

    def rows(self, tokens: int) -> HyperconnectionScratch:
        if not 0 < tokens <= self.normalized.shape[0]:
            raise ValueError("hyperconnection rows exceed scratch capacity")
        return HyperconnectionScratch(*(None if (value := getattr(self, field)) is None else value[:tokens]
                                       for field in self.__dataclass_fields__))

    def priming_arguments(self, source: torch.Tensor, norm_gain: torch.Tensor):
        """Borrow a zero-initialized source kept unchanged until preparation ends."""
        if (source.shape != self.normalized.shape or source.stride() != self.normalized.stride()
                or source.dtype != torch.bfloat16 or source.device != self.normalized.device
                or not source.is_contiguous()):
            raise ValueError("hyperconnection priming source must match normalized shape, stride, dtype and device")
        start, end = source.data_ptr(), source.data_ptr() + source.nbytes
        def overlaps(tensor):
            if tensor is None:
                return False
            extent = (1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))) * tensor.element_size()
            return tensor.numel() > 0 and start < tensor.data_ptr() + extent and tensor.data_ptr() < end
        if any(overlaps(getattr(self, field)) for field in self.__dataclass_fields__):
            raise ValueError("hyperconnection priming source requires storage separate from scratch outputs")
        return {
            "grouped_rmsnorm": (source, norm_gain, self.normalized),
            "scaled_silu": (self.projected_down, self.bottleneck),
            "combine": (source, self.block_input, self.injection_logits, self.normalized),
        }


class PreparedHyperconnection:
    """Use one shared scratch region during serialized decoder execution.

    ``mix`` returns the next block's input. Its injection logits remain live
    until ``combine``; another mixer must not overwrite the scratch in between.
    The final model mixer has no residual injection projection.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        scratch: HyperconnectionScratch,
        *,
        priming_state: torch.Tensor,
        session: PreparationSession,
        name: str,
        runtime=None,
        coordinator=None,
        allow_triton_gate: bool = False,
        emit_mxfp8: bool = False,
        a_values: torch.Tensor | None = None,
        a_scales: torch.Tensor | None = None,
        down_consumer_pdl: bool = False,
    ) -> None:
        if module.hc_count != 4 or module.hidden_size not in (2048, 2560):
            raise ValueError("Qwen hyperconnection requires four streams of width 2048 or 2560")
        self.hidden_size = module.hidden_size
        self.residual_width = 4 * self.hidden_size
        self.full_lowrank = 320 if self.hidden_size == 2560 else 256
        self.scratch = scratch
        self.eps = module.hc_norm.eps
        self.norm_gain = normalization_gain(module)
        device = scratch.normalized.device
        if self.norm_gain.device != device or device.type != "cuda":
            raise ValueError("hyperconnection weights and scratch must share a CUDA device")
        if tuple(self.norm_gain.shape) != (self.residual_width,):
            raise ValueError(f"hyperconnection norm weight must have {self.residual_width} elements")
        self.tokens = scratch.normalized.shape[0]
        self.lowrank = module.input_mix_weight_down.weight.shape[0]
        if scratch.bottleneck.shape[1] != self.lowrank:
            raise ValueError("hyperconnection weights and scratch have different lowrank widths")
        sharded = self.lowrank < self.full_lowrank
        if sharded and (runtime is None or self.lowrank * runtime.world_size != self.full_lowrank):
            raise ValueError("sharded hyperconnections require a matching TP collective")
        if sharded != (scratch.gate_logits is not None):
            raise ValueError("sharded hyperconnections require separate reduced-logit storage")
        is_sm120 = torch.cuda.get_device_capability(device) == (12, 0)
        self.emit_mxfp8 = bool(emit_mxfp8) and not sharded
        use_m1_triton_gate = (
            not sharded
            and supports_m1_triton_gate(
                self.tokens,
                self.lowrank,
                self.hidden_size,
                4,
                device,
                emit_mxfp8=self.emit_mxfp8,
                projected_down=scratch.projected_down,
            )
        )
        # On SM120 non-sharded decode (M <= 32), fuse ScaledSilu into down's epilogue
        # whenever the M=1 Triton gate is not already fusing ScaledSilu in registers,
        # so projection_gate reads scratch.projected_down directly without launching
        # hyperconnection_scaled_silu.
        self.down_fuses_scaled_silu = bool(
            is_sm120
            and not sharded
            and not use_m1_triton_gate
            and 1 <= self.tokens <= 32
            and (self.tokens <= 1 or scratch.projected_down.stride(0) % 16 == 0)
        )
        self.injection = None if module.block_inject_weight is None else scratch.injection_logits
        down_output = scratch.projected_down if self.injection is None else scratch.down_and_injection
        self.down = UnquantizedProjection(
            scratch.normalized,
            packed_down_projection(module),
            down_output,
            session=session,
            name=f"{name}.down",
            consumer_pdl=bool(down_consumer_pdl and is_sm120 and self.tokens <= 32),
            epilogue_scaled_silu_cols=self.lowrank if self.down_fuses_scaled_silu else 0,
            epilogue_scaled_silu_scale=0.25,
        )
        if sharded:
            self.gate = PreparedShardedHyperconnectionGate(scratch.bottleneck, module.input_mix_weight_up.weight,
                scratch.normalized, scratch.block_input, scratch.gate_workspace, scratch.gate_logits,
                runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.gate")
        else:
            gate_source = scratch.projected_down if self.down_fuses_scaled_silu else scratch.bottleneck
            self.gate = PreparedHyperconnectionGate(
                gate_source,
                module.input_mix_weight_up.weight,
                scratch.normalized,
                scratch.block_input,
                scratch.gate_workspace,
                session=session,
                name=f"{name}.gate",
                allow_triton_gate=allow_triton_gate,
                emit_mxfp8=self.emit_mxfp8,
                a_values=a_values if self.emit_mxfp8 else None,
                a_scales=a_scales if self.emit_mxfp8 else None,
                projected_down=None if self.down_fuses_scaled_silu else scratch.projected_down,
            )

        caps = hc.Caps(device=device, max_tokens=self.tokens, hidden_size=self.hidden_size, streams=4, lowrank=self.lowrank)
        self.plans = {}
        self.bindings = {}
        priming_arguments = scratch.priming_arguments(priming_state, self.norm_gain)
        invocations = {
            "grouped_rmsnorm": {"eps": self.eps, "zero_centered": False, "weight_dtype": "float32"},
        }
        if not self.down_fuses_scaled_silu and not getattr(self.gate, "fuses_scaled_silu", False):
            invocations["scaled_silu"] = {}
        if module.block_inject_weight is not None:
            invocations["combine"] = {"output_mode": "provided"}
        for operation, options in invocations.items():
            plan = hc.plan(caps, invocation=FrozenMapping({"operation": operation, **options}))
            arguments = priming_arguments[operation]
            kwargs = {"eps": self.eps} if operation == "grouped_rmsnorm" else {}
            declare(session, (plan.request(
                name=f"{name}.{operation}",
                prepare_call=lambda state, args=arguments, kw=kwargs: PreparedCall(run=lambda: state.launch(*args, **kw)),
                benchmark_call=partial(hc_fixtures.benchmark_call, operation=operation,
                                       arguments=arguments, kwargs=kwargs),
            ),))
            self.plans[operation] = plan
            if operation == "combine":
                continue

            def finalize(op=operation, selected_plan=plan):
                self.bindings[op] = hc.bind(selected_plan, tokens=self.tokens,
                    normalized=scratch.normalized, bottleneck=scratch.bottleneck, block_input=scratch.block_input)

            register_finalizer(session, finalize)

    def prepare_combine_norm(self, following: PreparedHyperconnection, *,
                             priming_state: torch.Tensor, session: PreparationSession,
                             name: str, fuse_mlp: bool = False,
                             allow_triton_combine_norm: bool = False,
                             allow_combine_mix: bool = False) -> None:
        if self.injection is None:
            raise ValueError("the final hyperconnection mixer has no residual injection")
        self.following = following
        combine_tokens = min(self.tokens, following.tokens)
        device = self.scratch.normalized.device
        self._triton_combine_norm = None
        self._triton_combine_norm_mlp = None
        self._triton_tiled_combine_down = None
        self._triton_tiled_combine_down_mlp = None
        if (
            allow_combine_mix
            and self.hidden_size == 2560
            and supports_tiled_combine_down(
                self.tokens,
                following.tokens,
                following.lowrank,
                following.down.weight,
                device,
                has_next_injection=following.injection is not None,
            )
        ):
            spec = warmup_tiled_combine_down(
                priming_state[:combine_tokens],
                self.scratch.block_input[:combine_tokens],
                self.scratch.injection_logits[:combine_tokens],
                following.norm_gain,
                following.down.weight,
                self.scratch.gate_workspace[:combine_tokens],
                following.scratch.normalized[:combine_tokens],
                following.scratch.bottleneck[:combine_tokens],
                eps=following.eps,
                has_next_injection=following.injection is not None,
                fuse_mlp=fuse_mlp,
            )
            if fuse_mlp:
                self._triton_tiled_combine_down_mlp = spec
            else:
                self._triton_tiled_combine_down = spec
            return
        if allow_triton_combine_norm and supports_triton_combine_norm(
            combine_tokens, device, hidden=self.hidden_size, fuse_mlp=fuse_mlp
        ):
            spec = warmup_combine_norm(
                priming_state[:combine_tokens],
                self.scratch.block_input[:combine_tokens],
                self.scratch.injection_logits[:combine_tokens],
                following.norm_gain,
                self.scratch.gate_workspace[:combine_tokens],
                following.scratch.normalized[:combine_tokens],
                eps=following.eps,
                fuse_mlp=fuse_mlp,
            )
            if fuse_mlp:
                self._triton_combine_norm_mlp = spec
            else:
                self._triton_combine_norm = spec
            return
        caps = hc.Caps(device=device, max_tokens=combine_tokens,
                       hidden_size=self.hidden_size, streams=4, lowrank=self.lowrank)
        plan = hc.plan(caps, invocation=FrozenMapping({"operation": "combine_norm",
            "eps": following.eps, "zero_centered": False, "weight_dtype": "float32",
            "output_mode": "provided"}))
        arguments = (priming_state[:combine_tokens], self.scratch.block_input[:combine_tokens],
                     self.scratch.injection_logits[:combine_tokens],
                     following.norm_gain, self.scratch.gate_workspace[:combine_tokens],
                     following.scratch.normalized[:combine_tokens])
        kwargs = {"eps": following.eps}
        declare(session, (plan.request(name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: state.launch(*arguments, **kwargs)),
            benchmark_call=partial(hc_fixtures.benchmark_call, operation="combine_norm",
                                   arguments=arguments, kwargs=kwargs)),))
        self.plans["combine_norm"] = plan

    def functional(self, *, session):
        self.has_injection = self.injection is not None
        self.down.functional(session=session)
        self.gate.functional(session=session)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.bindings.clear()
        self.scratch = self.injection = None

    def _prepare_gate_inputs(self, residual, normalized=None):
        if normalized is None:
            normalized = torch.empty((self.tokens, self.residual_width), dtype=torch.bfloat16, device=residual.device)
            torch.ops.b12x.hyperconnection_grouped_rmsnorm(
                residual, self.norm_gain, normalized, float(self.eps),
                self.plans["grouped_rmsnorm"].handle, False)
        projected = self.down(normalized)
        injection = projected[:, self.lowrank:self.lowrank + 4] if self.has_injection else None
        if getattr(self, "down_fuses_scaled_silu", False) or getattr(self.gate, "fuses_scaled_silu", False):
            gate_source = projected[:, :self.lowrank]
        else:
            gate_source = torch.empty((self.tokens, self.lowrank), dtype=torch.bfloat16, device=residual.device)
            torch.ops.b12x.hyperconnection_scaled_silu(
                projected[:, :self.lowrank], gate_source, self.plans["scaled_silu"].handle
            )
        return gate_source, normalized, injection

    def mix_runtime(self, residual, normalized=None):
        gate_source, normalized, injection = self._prepare_gate_inputs(residual, normalized)
        return self.gate(gate_source, normalized), injection

    def mix_runtime_mxfp8(self, residual, normalized=None):
        gate_source, normalized, injection = self._prepare_gate_inputs(residual, normalized)
        if getattr(self, "emit_mxfp8", False):
            mixed, a_values, a_scales = self.gate.call_mxfp8(gate_source, normalized)
            return mixed, injection, a_values, a_scales
        return self.gate(gate_source, normalized), injection, None, None

    def combine_runtime(self, residual, block_output, injection):
        combined = torch.empty_like(residual)
        return hc.run_combine(residual, block_output, injection, plan=self.plans["combine"], out=combined)

    def combine_norm_runtime(self, residual, block_output, injection):
        triton_cn = getattr(self, "_triton_combine_norm", None)
        if triton_cn is not None:
            grid, options = triton_cn
            return launch_combine_norm(
                residual, block_output, injection, self.following.norm_gain,
                grid=grid, options=options,
            )
        combined = torch.empty_like(residual)
        normalized = torch.empty_like(residual)
        return hc.run_combine_norm(residual, block_output, injection, self.following.norm_gain,
            eps=self.following.eps, zero_centered=False, plan=self.plans["combine_norm"],
            out=(combined, normalized))

    def combine_norm_mlp_runtime(self, residual, routed, shared_projected, shared_gate, injection):
        grid, options = self._triton_combine_norm_mlp
        return launch_combine_norm(
            residual, routed, injection, self.following.norm_gain,
            grid=grid, options=options,
            shared_projected=shared_projected, shared_gate=shared_gate,
        )

    @property
    def has_combine_mix(self) -> bool:
        return getattr(self, "_triton_tiled_combine_down", None) is not None

    @property
    def has_combine_mix_mlp(self) -> bool:
        return getattr(self, "_triton_tiled_combine_down_mlp", None) is not None

    def combine_mix_runtime(self, residual, block_output, injection):
        combined, normalized, bottleneck, next_injection = launch_tiled_combine_down(
            residual,
            block_output,
            injection,
            self.following.norm_gain,
            self.following.down.weight,
            spec=self._triton_tiled_combine_down,
        )
        return combined, self.following.gate(bottleneck, normalized), next_injection

    def combine_mix_runtime_mxfp8(self, residual, block_output, injection):
        combined, normalized, bottleneck, next_injection = launch_tiled_combine_down(
            residual,
            block_output,
            injection,
            self.following.norm_gain,
            self.following.down.weight,
            spec=self._triton_tiled_combine_down,
        )
        if getattr(self.following, "emit_mxfp8", False):
            mixed, a_values, a_scales = self.following.gate.call_mxfp8(bottleneck, normalized)
            return combined, mixed, next_injection, a_values, a_scales
        return combined, self.following.gate(bottleneck, normalized), next_injection, None, None

    def combine_mix_mlp_runtime(self, residual, routed, shared_projected, shared_gate, injection):
        combined, normalized, bottleneck, next_injection = launch_tiled_combine_down(
            residual,
            routed,
            injection,
            self.following.norm_gain,
            self.following.down.weight,
            spec=self._triton_tiled_combine_down_mlp,
            shared_projected=shared_projected,
            shared_gate=shared_gate,
        )
        return combined, self.following.gate(bottleneck, normalized), next_injection

    def combine_mix_mlp_runtime_mxfp8(self, residual, routed, shared_projected, shared_gate, injection):
        combined, normalized, bottleneck, next_injection = launch_tiled_combine_down(
            residual,
            routed,
            injection,
            self.following.norm_gain,
            self.following.down.weight,
            spec=self._triton_tiled_combine_down_mlp,
            shared_projected=shared_projected,
            shared_gate=shared_gate,
        )
        if getattr(self.following, "emit_mxfp8", False):
            mixed, a_values, a_scales = self.following.gate.call_mxfp8(bottleneck, normalized)
            return combined, mixed, next_injection, a_values, a_scales
        return combined, self.following.gate(bottleneck, normalized), next_injection, None, None
