# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen GDN projections, convolution, recurrence, and output gating."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from functools import cached_property
import math

import torch
from b12x.gemm.blockscaled import Weight
from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdn_decode, gdn_prefill, short_conv
from b12x.sequence.gdn_decode import gdn_decode_out
from b12x.sequence.gdn_prefill import gdn_prefill_out
from b12x.sequence.short_conv import short_conv_out

from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight
from hyperflare_recipes.components.recurrent import (
    DeltaMetadata,
    DeltaState,
    prepare_sequence_binding,
)
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import declare, register_finalizer

from hyperflare_recipes.components import sm103
from hyperflare_recipes.components.gdn_prefill_sm103 import PreparedGdnPrefill, PrefillBuffers

from .gdn_recovery import GDNRecords, PreparedRecoveredRecurrence


@dataclass(frozen=True)
class GDNState(DeltaState):
    """Persistent chronological convolution history and transposed FP32 recurrence.

    Recurrence slots have shape ``[slot, local_value_heads, 128, 128]``.
    The canonical Transformers cache transposes the final two dimensions.
    Slot zero is reserved as the recurrence null index. Fresh decode slots must
    be zeroed by cache maintenance before replay; prefill selects null initial
    state through metadata. Convolution fresh flags discard prior history.
    """

    @classmethod
    def allocate(
        cls, slots: int, device: torch.device, *, speculative_tokens: int = 0,
        world_size: int = 1, key_heads: int = 16, value_heads: int = 48,
    ) -> GDNState:
        if key_heads <= 0 or value_heads <= 0 or key_heads % world_size or value_heads % world_size:
            raise ValueError("GDN head counts must be positive multiples of world_size")
        local_k, local_v = key_heads // world_size, value_heads // world_size
        return super().allocate(slots, device, heads=local_v, channels=(2 * local_k + local_v) * 128,
                                speculative_tokens=speculative_tokens)


@dataclass(frozen=True)
class GDNScratch:
    """Caller-owned graph operands reusable across serialized decoder layers."""

    projected_qkv: torch.Tensor
    convolved_qkv: torch.Tensor
    z: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    recurrence: torch.Tensor
    gated: torch.Tensor
    output: torch.Tensor
    projected_qkvz: torch.Tensor
    projected_ba: torch.Tensor
    # Contiguous heads and gates for SM103's chunked prefill (see gdn_prefill_sm103.PrefillBuffers).
    prefill_query: torch.Tensor
    prefill_key: torch.Tensor
    prefill_value: torch.Tensor
    prefill_decay: torch.Tensor
    prefill_beta: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device: torch.device, *, world_size=1, hidden_size=2560,
                 key_heads=16, value_heads=48, buffers=None, output=None, pack_ba=False) -> GDNScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("GDN token capacity must be positive")
        if key_heads <= 0 or value_heads <= 0 or key_heads % world_size or value_heads % world_size:
            raise ValueError("GDN head counts must be positive multiples of world_size")
        local_k, local_v = key_heads // world_size, value_heads // world_size
        conv_dim = (2 * local_k + local_v) * 128
        v_dim = local_v * 128
        qkvz_dim = conv_dim + v_dim
        ba_dim = 2 * local_v
        def zeros(width):
            return (torch.zeros((tokens, width), device=device, dtype=torch.bfloat16) if buffers is None
                    else buffers.zeros((tokens, width), torch.bfloat16))
        if pack_ba:
            packed = zeros(qkvz_dim + ba_dim)
            qkvz, ba = packed.split((qkvz_dim, ba_dim), dim=-1)
        else:
            qkvz = zeros(qkvz_dim)
            ba = zeros(ba_dim)
        convolved, recurrence, gated = (
            zeros(width)
            for width in (conv_dim, v_dim, v_dim))
        output = zeros(hidden_size) if output is None else output
        prefill = PrefillBuffers.allocate(tokens if sm103.is_sm103(device) else 0, device,
                                         key_heads=local_k, value_heads=local_v,
                                         buffers=buffers)
        return cls(qkvz[:, :conv_dim], convolved, qkvz[:, conv_dim:], ba[:, local_v:], ba[:, :local_v],
                   recurrence, gated, output, qkvz, ba, prefill.query, prefill.key, prefill.value, prefill.decay,
                   prefill.beta)

    @cached_property
    def mxfp8_output(self):
        return self.allocate_mxfp8_output()

    def allocate_mxfp8_output(self, *, buffers=None):
        from b12x.quantization import mxfp8

        rows, columns = self.gated.shape
        shapes = mxfp8.dense_rows_storage_shapes(rows, columns)
        bases = tuple(torch.zeros(shape, dtype=dtype, device=self.gated.device) if buffers is None
                      else buffers.zeros(shape, dtype)
                      for shape, dtype in zip(shapes, (torch.float8_e4m3fn, torch.uint8, torch.uint8), strict=True))
        bases[1].fill_(127)
        bases[2].fill_(127)
        return mxfp8.dense_rows_from_bases(*bases)

    def rows(self, tokens: int) -> GDNScratch:
        if type(tokens) is not int or not 0 < tokens <= self.projected_qkv.shape[0]:
            raise ValueError("GDN rows exceed scratch capacity")
        return GDNScratch(
            *(getattr(self, field.name)[:tokens] for field in fields(self))
        )


def _validate_geometry(module: torch.nn.Module) -> None:
    key_heads = getattr(module, "num_k_heads", None)
    value_heads = getattr(module, "num_v_heads", None)
    if (
        type(key_heads) is not int
        or type(value_heads) is not int
        or key_heads <= 0
        or value_heads <= 0
        or value_heads % key_heads != 0
    ):
        raise ValueError("GDN geometry requires positive key/value head counts with value_heads divisible by key_heads")
    required = {
        "head_k_dim": 128,
        "head_v_dim": 128,
        "conv_dim": (2 * key_heads + value_heads) * 128,
        "conv_kernel_size": 4,
    }
    if any(getattr(module, name, None) != value for name, value in required.items()):
        raise ValueError("GDN geometry requires 128-element head dimensions, kernel size 4, and matching conv_dim")
    if module.activation != "silu" or module.norm.activation not in ("silu", "sigmoid"):
        raise ValueError(
            "Qwen GDN requires SiLU convolution and SiLU/sigmoid output gating"
        )
    if module.conv1d.bias is not None:
        raise ValueError("Qwen GDN convolution must not have bias")


class PreparedGDN:
    """One fixed-capacity decode or prefill pipeline over a canonical GDN module.

    The module supplies geometry and exact unquantized parameters. The projection
    mapping supplies calibrated QKV/Z and output weights with packed or BF16 B/A
    projections. Preparation
    requires zero live counts and must finish before graph capture. Bound calls
    retain caller scratch; ``functional`` keeps selected plans, weights, metadata,
    and persistent state while tracing allocations for sequence intermediates.

    ``workspace`` and ``projection_workspace`` may be shared by serialized
    layers and graph buckets. Their storage must cover every selected plan and
    remain live until all referencing graphs drain. Concurrent graph execution
    over either shared workspace is invalid.

    Prefill preserves the gated norm's BF16 rounding and optional MXFP8 output
    encoding. Captured execution requires no Python callback.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        projections: Mapping[str, Weight],
        source: torch.Tensor,
        scratch: GDNScratch,
        state: GDNState,
        metadata: DeltaMetadata,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        checkpoint_export: bool = False,
        workspace: torch.Tensor | None = None,
        projection_workspace: torch.Tensor | None = None,
        projection_staging: torch.Tensor | None = None,
        records: GDNRecords | None = None,
        in_place: bool = False,
        partitions=None,
        prepare_projections: bool = True,
        gdn_buffers=None,
        input_encoded=None,
    ) -> None:
        _validate_geometry(module)
        self.key_heads, self.value_heads = module.num_k_heads, module.num_v_heads
        self.conv_dim = (2 * self.key_heads + self.value_heads) * 128
        self.v_dim = self.value_heads * 128
        self.qkvz_dim = self.conv_dim + self.v_dim
        self.ba_dim = 2 * self.value_heads
        self.qkvzba_dim = self.qkvz_dim + self.ba_dim
        if mode not in ("decode", "prefill"):
            raise ValueError("GDN graph mode must be decode or prefill")
        self.module, self.scratch, self.state, self.metadata = (
            module,
            scratch,
            state,
            metadata,
        )
        self.mode = mode
        self._binding_workspace = workspace
        self.tokens, self.device = source.shape[0], source.device
        if (
            source.ndim != 2
            or source.shape[1] != module.hidden_size
            or source.dtype != torch.bfloat16
        ):
            raise ValueError("GDN source must be BF16 with the module's hidden width")
        if self.device.type != "cuda":
            raise ValueError("prepared GDN requires CUDA")
        widths = (
            self.conv_dim, self.conv_dim, self.v_dim, self.value_heads, self.value_heads,
            self.v_dim, self.v_dim, module.hidden_size, self.qkvz_dim, self.ba_dim,
        )
        qkvz_stride, ba_stride = scratch.projected_qkvz.stride(0), scratch.projected_ba.stride(0)
        if qkvz_stride < self.qkvz_dim or ba_stride < self.ba_dim:
            raise ValueError("GDN projection row strides must cover their complete outputs")
        strides = (qkvz_stride, self.conv_dim, qkvz_stride, ba_stride, ba_stride,
                   self.v_dim, self.v_dim, module.hidden_size, qkvz_stride, ba_stride)
        # Projection operands; the chunked-prefill buffers are validated where they are used.
        projected = [field for field in fields(scratch) if not field.name.startswith("prefill_")]
        for field, width, stride in zip(projected, widths, strides, strict=True):
            tensor = getattr(scratch, field.name)
            if (
                tensor.device != self.device
                or tensor.dtype != torch.bfloat16
                or tuple(tensor.shape) != (self.tokens, width)
                or tensor.stride() != (stride, 1)
            ):
                raise ValueError(
                    f"GDN scratch {field.name} has incompatible shape, dtype, or layout"
                )
        for tensor in (
            module.conv1d.weight,
            module.A_log,
            module.dt_bias,
            module.norm.weight,
        ):
            if tensor.device != self.device:
                raise ValueError(
                    "canonical GDN parameters and graph buffers must share a device"
                )
        if state.convolution.ndim != 3 or state.convolution.shape[1] != module.conv_dim:
            raise ValueError(
                f"GDN convolution history must have shape [slots, {module.conv_dim}, 3 + drafts]"
            )
        self.speculative_tokens = state.convolution.shape[2] - 3
        if not 0 <= self.speculative_tokens <= 15:
            raise ValueError(
                "GDN history supports zero through fifteen speculative tokens"
            )
        if state.recurrent.ndim != 4 or tuple(state.recurrent.shape[1:]) != (
            self.value_heads,
            128,
            128,
        ):
            raise ValueError(f"GDN recurrence must have shape [slots, {self.value_heads}, 128, 128]")
        self.sequences = metadata.query_start_loc.numel() - 1
        if (
            self.sequences <= 0
            or metadata.state_indices.ndim != 2
            or metadata.state_indices.shape[0] != self.sequences
        ):
            raise ValueError("GDN metadata capacities disagree")
        columns = metadata.state_indices.shape[1]
        if mode == "decode" and (
            self.tokens > self.sequences * columns
            or columns > self.speculative_tokens + 1
        ):
            raise ValueError(
                "decode token/verification capacity exceeds its convolution history"
            )
        if metadata.num_tokens.item() or metadata.num_seqs.item():
            raise ValueError(
                "GDN preparation requires zero live token and sequence counts"
            )
        self.fused_qkvzba = "in_proj_qkvzba" in projections
        self.fused_qkvz = "in_proj_qkvz" in projections
        expected = ({"in_proj_qkvzba"} if self.fused_qkvzba else
                    {"in_proj_qkvz", "in_proj_ba"} if self.fused_qkvz else
                    {"in_proj_qkv", "in_proj_z", "in_proj_ba"})
        expected.add("out_proj")
        if set(projections) != expected:
            raise ValueError("GDN requires QKV/Z, packed B/A, and output projection weights")

        from b12x.gemm.blockscaled import MXFP8LinearWeight

        self.output_encoding = None
        if (prepare_projections and mode == "prefill" and partitions is None
                and not sm103.is_sm103(self.device) and isinstance(projections["out_proj"], MXFP8LinearWeight)):
            self.output_encoding = (scratch.mxfp8_output if gdn_buffers is None
                                   else scratch.allocate_mxfp8_output(buffers=gdn_buffers))

        self.accepts_input_encoded = False
        self._input_encoded_keys: frozenset[str] = frozenset()
        will_parallel = (
            prepare_projections
            and self.fused_qkvz
            and mode == "decode"
            and self.tokens <= 16
            and isinstance(projection_workspace, ScratchArena)
            and projection_workspace.overlap
            and all(
                not isinstance(projections[key], (torch.Tensor, TensorFP8Weight))
                for key in ("in_proj_qkvz", "in_proj_ba")
            )
        )
        if prepare_projections:
            if self.fused_qkvzba:
                width = self.qkvzba_dim
                if (qkvz_stride != width or ba_stride != width
                        or scratch.projected_ba.data_ptr() != scratch.projected_qkvz.data_ptr() + 2 * self.qkvz_dim):
                    raise ValueError("combined GDN projection requires adjacent QKV/Z and B/A column views")
                packed = scratch.projected_qkvz.as_strided((self.tokens, width), (width, 1))
                inputs = (("in_proj_qkvzba", packed),)
            else:
                inputs = (("in_proj_qkvz", scratch.projected_qkvz),) if self.fused_qkvz else (
                    ("in_proj_qkv", scratch.projected_qkv), ("in_proj_z", scratch.z))
                inputs = (*inputs, ("in_proj_ba", scratch.projected_ba))
        else:
            inputs = ()
        mxfp8_input_keys = frozenset(
            key
            for key, output in inputs
            if isinstance(projections[key], MXFP8LinearWeight)
            and output.is_contiguous()
            and projections[key].padded_in_features == source.shape[1]
        )
        if (
            input_encoded is not None
            and prepare_projections
            and not will_parallel
            and not sm103.is_sm103(self.device)
            and projection_workspace is not None
            and mxfp8_input_keys
        ):
            self.accepts_input_encoded = True
            self._input_encoded_keys = mxfp8_input_keys

        def projection(key, inputs, output):
            weight = projections[key]
            options = dict(session=session, name=f"{name}.{key}")
            if isinstance(weight, TensorFP8Weight):
                return TensorFP8Projection(inputs, weight, output, staging=projection_staging, **options)
            if isinstance(weight, torch.Tensor):
                return UnquantizedProjection(inputs, weight, output, **options)
            encoded_arg = (
                self.output_encoding if key == "out_proj"
                else (input_encoded if key in self._input_encoded_keys else None)
            )
            return QuantizedProjection(inputs, weight, output, activation_mode="auto",
                                       allow_bf16_atomic_reduction=False if key == "in_proj_qkvzba" else None,
                                       workspace=projection_workspace, encoded=encoded_arg, **options)

        if prepare_projections:
            self.projections = {key: projection(key, source, output) for key, output in inputs}
            self.projections["out_proj"] = projection("out_proj", scratch.gated, scratch.output)
            self.parallel_projections = None
            if (self.fused_qkvz and mode == "decode" and self.tokens <= 16
                    and isinstance(projection_workspace, ScratchArena) and projection_workspace.overlap
                    and all(isinstance(self.projections[key], QuantizedProjection)
                            for key in ("in_proj_qkvz", "in_proj_ba"))):
                from hyperflare_recipes.components.linear import ParallelProjections

                self.parallel_projections = ParallelProjections(
                    self.projections["in_proj_qkvz"], self.projections["in_proj_ba"],
                    session=session, workspace=projection_workspace)
        self.partitions = partitions
        if partitions is not None:
            self.sequences_by_role = tuple(
                PreparedGDN(module, projections, part.scratch.output, part.scratch, state, part.metadata,
                    mode=part.mode, session=session, name=f"{name}.{part.mode}", workspace=workspace,
                    projection_workspace=projection_workspace, records=records if part.mode == "decode" else None,
                    in_place=in_place if part.mode == "decode" else False, prepare_projections=False)
                for part in partitions.parts)
            return
        self.conv_weight = module.conv1d.weight.squeeze(1)
        conv_args = {
            "x": scratch.projected_qkv,
            "conv_weight": self.conv_weight,
            "query_start_loc": metadata.query_start_loc,
            "state_slot_ids": metadata.convolution_slots,
            "state_is_fresh": metadata.fresh,
            "num_accepted_tokens": metadata.accepted_tokens,
            "num_seqs": metadata.num_seqs,
            "num_tokens": metadata.num_tokens,
            "conv_state": state.convolution,
            "out": scratch.convolved_qkv,
        }
        conv_ch_stride = int(state.convolution.stride(1))
        conv_pos_stride = int(state.convolution.stride(2))
        conv_depth = int(state.convolution.shape[2])
        use_fused_verify = (
            mode == "decode"
            and (records is not None or in_place or columns == 1)
            and 1 <= columns <= 8
            and (self.value_heads // self.key_heads) <= 8
            and state.recurrent.dtype == torch.float32
            and state.recurrent.stride()[1:] == (128 * 128, 128, 1)
            and state.convolution.dtype == torch.bfloat16
            and conv_ch_stride > 0
            and conv_pos_stride > 0
            and (
                conv_ch_stride >= conv_depth * conv_pos_stride
                or conv_pos_stride >= self.conv_dim * conv_ch_stride
            )
            and metadata.state_indices.dtype in (torch.int32, torch.int64)
            and metadata.convolution_slots.dtype in (torch.int32, torch.int64)
            and metadata.convolution_slots.is_contiguous()
            and self.conv_weight.is_contiguous()
            and self.conv_weight.dtype in (torch.bfloat16, torch.float32)
            and module.norm.weight.is_contiguous()
            and module.norm.weight.dtype in (torch.bfloat16, torch.float32)
            and math.isfinite(module.norm.variance_epsilon)
            and module.norm.variance_epsilon > 0
            and module.A_log.is_contiguous()
            and module.A_log.dtype in (torch.bfloat16, torch.float32)
            and module.dt_bias.is_contiguous()
            and module.dt_bias.dtype in (torch.bfloat16, torch.float32)
            and gdn_decode.is_qwen_fused_verify_supported(self.device)
        )
        fused_convolution = (
            not use_fused_verify
            and mode == "decode"
            and records is not None
            and metadata.state_indices.shape[1] > 1
        )
        self.conv_plan = None
        self.conv_binding = None
        if not use_fused_verify and not fused_convolution:
            conv_caps = short_conv.Caps(
                device=self.device,
                mode=mode,
                channels=module.conv_dim,
                kernel_size=4,
                max_tokens=self.tokens,
                max_seqs=self.sequences,
                max_state_slots=state.convolution.shape[0],
                max_speculative_tokens=self.speculative_tokens,
            )
            self.conv_plan = short_conv.plan(
                conv_caps,
                invocation=short_conv.invocation_from_tensors(**conv_args),
            )
            self.conv_binding = prepare_sequence_binding(
                self.conv_plan,
                conv_args,
                session=session,
                name=f"{name}.short_conv",
                public_bind=short_conv.bind,
                bind_plan=True,
                workspace=workspace,
                mode=mode,
                set_binding=lambda binding: setattr(self, "conv_binding", binding),
            )
        common = {
            "A_log": module.A_log,
            "dt_bias": module.dt_bias,
            "recurrent_state": state.recurrent,
            "num_seqs": metadata.num_seqs,
            "num_tokens": metadata.num_tokens,
            "output": (scratch.gated if mode == "decode" else scratch.recurrence).view(
                self.tokens, self.value_heads, 128),
            "a": scratch.a,
            "b": scratch.b,
        }
        self.fused_verify_plan = None
        self.recurrent_plan = None
        self.recurrent_binding = None
        self.workspace = None
        self._fused_verify_records = None
        self._fused_verify_in_place = False
        self._fused_verify_record_layout = None
        self.recovered = None
        self.chunked = None
        if use_fused_verify:
            if records is not None:
                if records.delta.ndim != 4 or records.keys.ndim != 4 or records.decay.ndim != 3:
                    raise ValueError(
                        "recovered GDN verification requires 4D delta/keys and 3D decay records"
                    )
                record_width = records.delta.shape[2]
                if (
                    records.delta.shape[1:] != (self.value_heads, record_width, 128)
                    or records.keys.shape[1:] != (self.key_heads, record_width, 128)
                    or records.decay.shape[1:] != (self.value_heads, record_width)
                    or records.keys.shape[0] != records.delta.shape[0]
                    or records.decay.shape[0] != records.delta.shape[0]
                    or records.delta.shape[0] < self.sequences
                    or not columns <= record_width <= 16
                    or any(
                        t.dtype != torch.float32 or not t.is_contiguous() or t.device != self.device
                        for t in (records.delta, records.keys, records.decay)
                    )
                ):
                    raise ValueError(
                        "recovered GDN verification requires contiguous FP32 per-request records for its head geometry"
                    )
            self._fused_verify_in_place = records is None
            self._fused_verify_records = records
            self._fused_verify_record_layout = (
                None
                if records is None
                else tuple(
                    (tuple(t.shape), tuple(t.stride()), t.dtype)
                    for t in (records.delta, records.keys, records.decay)
                )
            )
            self.fused_verify_plan = gdn_decode.plan_qwen_fused_verify(
                device=self.device,
                key_heads=self.key_heads,
                value_heads=self.value_heads,
                window=columns,
                max_speculative_tokens=self.speculative_tokens,
                conv_state=state.convolution,
                conv_weight=self.conv_weight,
                norm_weight=module.norm.weight,
                a_log=module.A_log,
                dt_bias=module.dt_bias,
                state_indices=metadata.state_indices,
                conv_slots=metadata.convolution_slots,
                in_place=self._fused_verify_in_place,
                gate_activation=module.norm.activation,
                null_state_index=0,
            )

            def prepare_fused(prepared):
                def run_prime():
                    prepared.run_tensors(
                        scratch.projected_qkv,
                        self.conv_weight,
                        metadata.convolution_slots,
                        metadata.fresh,
                        metadata.accepted_tokens,
                        state.convolution,
                        scratch.a,
                        scratch.b,
                        module.A_log,
                        module.dt_bias,
                        state.recurrent,
                        metadata.query_start_loc,
                        metadata.state_indices,
                        metadata.num_seqs,
                        metadata.num_tokens,
                        scratch.gated.view(self.tokens, self.value_heads, 128),
                        scratch.z.view(self.tokens, self.value_heads, 128),
                        module.norm.weight,
                        None if records is None else records.delta,
                        None if records is None else records.keys,
                        None if records is None else records.decay,
                        eps=module.norm.variance_epsilon,
                        scale=128 ** -0.5,
                    )

                return PreparedCall(run=run_prime)

            declare(
                session,
                (
                    self.fused_verify_plan.request(
                        name=f"{name}.qwen_fused_verify",
                        prepare_call=prepare_fused,
                    ),
                ),
            )
        elif mode == "decode" and (
            records is not None
            or in_place
            or (columns == 1 and self.value_heads not in (self.key_heads, 3 * self.key_heads))
        ):
            # Speculative verification records corrections and the round commits the accepted ones;
            # single-token rounds advance the committed state in place, including head ratios
            # (such as 2:1) that b12x's 1:1 / 3:1 gdn_decode fallback plan does not accept.
            self.recovered = PreparedRecoveredRecurrence(
                mixed_qkv=scratch.convolved_qkv, a=scratch.a, b=scratch.b, A_log=module.A_log,
                dt_bias=module.dt_bias, state=state.recurrent, metadata=metadata, output=scratch.recurrence,
                records=records, key_heads=self.key_heads, value_heads=self.value_heads,
                convolution=conv_args if fused_convolution else None, buffers=gdn_buffers)
        elif mode == "decode":
            caps = gdn_decode.Caps(
                device=self.device,
                max_tokens=self.tokens,
                max_seqs=self.sequences,
                max_state_slots=state.recurrent.shape[0],
                key_heads=self.key_heads,
                value_heads=self.value_heads,
                state_index_columns=columns,
                state_dtype=torch.float32,
                gate_activation=module.norm.activation,
                null_state_index=0,
            )
            args = dict(
                **common,
                mixed_qkv=scratch.convolved_qkv,
                z=scratch.z.view(self.tokens, self.value_heads, 128),
                norm_weight=module.norm.weight,
                query_start_loc=metadata.query_start_loc,
                num_accepted_tokens=metadata.accepted_tokens,
                state_indices=metadata.state_indices,
            )
            self.recurrent_plan = gdn_decode.plan(
                caps,
                invocation=gdn_decode.invocation_from_tensors(caps, **args),
            )
            operation = gdn_decode
        elif sm103.is_sm103(self.device) and not checkpoint_export:
            # FlashInfer's chunked delta rule replaces b12x's token-sequential prefill on SM103.
            self.chunked = PreparedGdnPrefill(
                mixed_qkv=scratch.convolved_qkv, a=scratch.a, b=scratch.b, A_log=module.A_log,
                dt_bias=module.dt_bias, state=state.recurrent, metadata=metadata,
                output=scratch.recurrence.view(self.tokens, self.value_heads, 128),
                key_heads=self.key_heads, value_heads=self.value_heads, session=session, name=f"{name}.prefill",
                buffers=PrefillBuffers(scratch.prefill_query, scratch.prefill_key, scratch.prefill_value,
                                       scratch.prefill_decay, scratch.prefill_beta))
        else:
            caps = gdn_prefill.Caps(
                device=self.device,
                max_tokens=self.tokens,
                max_seqs=self.sequences,
                max_state_slots=state.recurrent.shape[0],
                key_heads=self.key_heads,
                value_heads=self.value_heads,
                checkpoint_export=checkpoint_export,
                null_state_index=0,
                recurrence_policy="sequential_k1",
            )
            q, k, v = scratch.convolved_qkv.split(
                (self.key_heads * 128, self.key_heads * 128, self.v_dim), dim=-1
            )
            args = dict(
                **common,
                q=q.view(self.tokens, self.key_heads, 128),
                k=k.view(self.tokens, self.key_heads, 128),
                v=v.view(self.tokens, self.value_heads, 128),
                cu_seqlens=metadata.query_start_loc,
                initial_state_indices=metadata.initial_state_indices,
                final_state_indices=metadata.final_state_indices,
                checkpoint_state_indices=metadata.checkpoint_state_indices,
                checkpoint_offsets=metadata.checkpoint_offsets,
            )
            self.recurrent_plan = gdn_prefill.plan(
                caps,
                invocation=gdn_prefill.invocation_from_tensors(**args),
            )
            operation = gdn_prefill
        def set_recurrent_binding(binding):
            self.recurrent_binding = binding
            self.workspace = binding.scratch

        if self.recovered is None and self.chunked is None and self.fused_verify_plan is None:
            self.recurrent_binding = prepare_sequence_binding(
                self.recurrent_plan,
                args,
                session=session,
                name=f"{name}.{mode}",
                public_bind=operation.bind,
                workspace=workspace,
                mode=mode,
                set_binding=set_recurrent_binding,
                run_options={"eps": module.norm.variance_epsilon} if mode == "decode" else None,
            )
        if mode != "decode" or self.recovered is not None:
            # Qwen's gated norm, fused: it rounds normalized values to BF16 before weighting.
            self.output_norm = PreparedGatedRMSNorm(
                scratch.recurrence.view(self.tokens, self.value_heads, 128),
                scratch.z.view(self.tokens, self.value_heads, 128), module.norm.weight,
                None if self.output_encoding is not None else scratch.gated.view(self.tokens, self.value_heads, 128),
                metadata.num_tokens,
                eps=module.norm.variance_epsilon, round_normalized=True, activation=module.norm.activation,
                encoded=self.output_encoding)

    def functional(self, *, session, dynamic_metadata=False):
        """Keep selected kernels and persistent state while tracing intermediate allocations."""
        if getattr(self, "_functional_requested", False):
            return self
        self._functional_requested = True
        self._dynamic_metadata = dynamic_metadata
        self._has_partitions = self.partitions is not None
        self._functional_ready = False
        self.encoding_layout = ()
        if self.output_encoding is not None:
            from b12x.quantization import mxfp8

            self.encoding_layout = tuple((tuple(base.shape), base.dtype) for base in (
                self.output_encoding.values, self.output_encoding.scale_rows.view(torch.uint8),
                mxfp8.dense_scale_storage(self.output_encoding.scale_mma)))
        if hasattr(self, "projections"):
            for projection in self.projections.values():
                projection.functional(session=session)
            if self.parallel_projections is not None:
                self.parallel_projections.functional(session=session)
        if self.partitions is not None:
            if not dynamic_metadata:
                self.partitions = self.partitions.functional()
            for sequence in self.sequences_by_role:
                sequence.functional(session=session, dynamic_metadata=dynamic_metadata)
        elif self.recovered is not None:
            self.recovered.functional(dynamic_metadata=dynamic_metadata)
        elif self.chunked is not None:
            self.chunked.functional(session=session, dynamic_metadata=dynamic_metadata)
        if hasattr(self, "output_norm"):
            self.output_norm.functional(session=session, dynamic_live=dynamic_metadata)
        register_finalizer(session, self._finalize_functional, workspace=self._binding_workspace)
        return self

    def _finalize_functional(self):
        if getattr(self, "conv_binding", None) is not None:
            self.convolution_scratch = tuple((tuple(t.shape), tuple(t.stride()), t.dtype)
                                            for t in (self.conv_binding.gathered_state,
                                                      self.conv_binding.request_ids))
        if (self.partitions is None and self.recovered is None and self.chunked is None
                and self.mode == "prefill" and self.recurrent_binding is not None):
            scratch = self.recurrent_binding.scratch
            self.recurrence_scratch = (tuple(scratch.shape), tuple(scratch.stride()), scratch.dtype)
        self.conv_binding = None
        self.recurrent_binding = None
        self._fused_verify_records = None
        self.scratch = None
        self.output_encoding = None
        self.workspace = None
        self._binding_workspace = None
        if getattr(self, "_dynamic_metadata", False):
            self.metadata = None
            if self._has_partitions:
                self.partitions = None
        self._functional_ready = True

    def _functional_sequence(self, projected, z, a, b, *, records=None, metadata=None):
        runtime_metadata = metadata
        metadata = self.metadata if metadata is None else metadata
        if metadata is None:
            raise ValueError("functional GDN requires metadata at invocation")
        state, module = self.state, self.module
        fused_verify_plan = getattr(self, "fused_verify_plan", None)
        if fused_verify_plan is not None:
            if self._fused_verify_in_place:
                if records is not None:
                    raise ValueError("in-place GDN recurrence does not produce correction records")
                delta = keys = decay = None
            else:
                if records is None:
                    raise ValueError("functional GDN verification requires correction records")
                delta, keys, decay = records.delta, records.keys, records.decay
                layout = tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in (delta, keys, decay))
                if (
                    layout != self._fused_verify_record_layout
                    or any(t.device != state.recurrent.device for t in (delta, keys, decay))
                ):
                    raise ValueError("GDN correction records differ from the prepared layout")
            gated = torch.empty((self.tokens, self.value_heads, 128), dtype=torch.bfloat16, device=projected.device)
            gdn_decode.qwen_gdn_fused_verify_out(
                projected,
                self.conv_weight,
                metadata.convolution_slots,
                metadata.fresh,
                metadata.accepted_tokens,
                state.convolution,
                a,
                b,
                module.A_log,
                module.dt_bias,
                state.recurrent,
                metadata.query_start_loc,
                metadata.state_indices,
                metadata.num_seqs,
                metadata.num_tokens,
                gated,
                z.view_as(gated),
                module.norm.weight,
                module.norm.variance_epsilon,
                128 ** -0.5,
                fused_verify_plan.handle,
                delta=delta,
                keys=keys,
                decay=decay,
            )
            return gated.view(self.tokens, -1), None
        if records is not None and self.recovered is None:
            raise ValueError("GDN correction records require a prepared verification recurrence")
        convolved = torch.empty((self.tokens, module.conv_dim), dtype=torch.bfloat16, device=projected.device)
        if self.conv_plan is not None:
            gathered, request_ids = (torch.empty_strided(shape, stride, dtype=dtype, device=projected.device)
                                     for shape, stride, dtype in self.convolution_scratch)
            short_conv_out(projected, self.conv_weight, metadata.query_start_loc,
                metadata.convolution_slots, metadata.fresh, metadata.accepted_tokens, metadata.fresh,
                metadata.num_seqs, metadata.num_tokens, state.convolution, convolved,
                gathered, request_ids, None, self.conv_plan.handle)
        if self.recovered is not None:
            recurrence = self.recovered(convolved, a, b, projected=projected, records=records,
                                        metadata=runtime_metadata)
        elif self.chunked is not None:
            recurrence = self.chunked(convolved, a, b, metadata=runtime_metadata)
        elif self.mode == "decode":
            gated = torch.empty((self.tokens, self.value_heads, 128), dtype=torch.bfloat16, device=projected.device)
            gdn_decode_out(convolved, a, b, z.view_as(gated), module.A_log, module.dt_bias,
                module.norm.weight, state.recurrent, metadata.query_start_loc, metadata.accepted_tokens,
                metadata.state_indices, metadata.num_seqs, metadata.num_tokens, gated,
                module.norm.variance_epsilon, 128 ** -.5, 0., self.recurrent_plan.handle)
            return gated.view(self.tokens, -1), None
        else:
            # gdn_prefill_out writes every live row [0, num_tokens) and output_norm
            # masks inactive rows [num_tokens, self.tokens) without reading them.
            recurrence = torch.empty((self.tokens, self.value_heads, 128), dtype=torch.bfloat16,
                                     device=projected.device)
            q, k, v = convolved.split((self.key_heads * 128, self.key_heads * 128, self.value_heads * 128), dim=-1)
            shape, stride, dtype = self.recurrence_scratch
            workspace = torch.empty_strided(shape, stride, dtype=dtype, device=projected.device)
            gdn_prefill_out(workspace, q.view(self.tokens, self.key_heads, 128),
                k.view(self.tokens, self.key_heads, 128), v.view(self.tokens, self.value_heads, 128),
                a, b, module.A_log, module.dt_bias, state.recurrent, metadata.query_start_loc,
                metadata.initial_state_indices, metadata.final_state_indices,
                metadata.checkpoint_state_indices, metadata.checkpoint_offsets, metadata.num_seqs,
                metadata.num_tokens, recurrence, self.recurrent_plan.handle, 128 ** -.5, 1e-6, None, None)
        recurrence = recurrence.view(self.tokens, self.value_heads, 128)
        encoded = None
        if self.encoding_layout:
            # Values and ScaleRows are written completely by _gated_rms_norm_mxfp8; ScaleMma
            # has no padding bytes when rows are 128-aligned (groups = value_heads * 4 is 4-aligned).
            mma_unpadded = self.tokens % 128 == 0
            encoded = tuple(torch.empty(shape, dtype=dtype, device=projected.device)
                            if index < 2 or mma_unpadded
                            else torch.full(shape, 127, dtype=dtype, device=projected.device)
                            for index, (shape, dtype) in enumerate(self.encoding_layout))
        gated = self.output_norm(recurrence, z.view_as(recurrence), encoded_bases=encoded,
                                 live=metadata.num_tokens)
        return (recurrence if gated is None else gated).view(self.tokens, -1), encoded

    def _projection_widths(self):
        if hasattr(self, "conv_dim"):
            return self.conv_dim, self.v_dim, self.qkvz_dim, self.ba_dim
        world_size = getattr(self, "world_size", 1)
        return 10240 // world_size, 6144 // world_size, 16384 // world_size, 96 // world_size

    def project_input_runtime(self, source, *, input_encoded_bases=None):
        if not self._functional_ready:
            raise RuntimeError("functional GDN requires completed sequence binding finalization")
        conv_dim, v_dim, qkvz_dim, ba_dim = self._projection_widths()
        input_encoded_keys = getattr(self, "_input_encoded_keys", frozenset())

        def _run_input_proj(key):
            if input_encoded_bases is not None and key in input_encoded_keys:
                return self.projections[key](source, encoded_bases=input_encoded_bases)
            return self.projections[key](source)

        if self.fused_qkvzba:
            packed = _run_input_proj("in_proj_qkvzba")
            qkvz, ba = packed.split((qkvz_dim, ba_dim), dim=-1)
        elif self.parallel_projections is not None:
            qkvz, ba = self.parallel_projections(source)
        else:
            qkvz = _run_input_proj("in_proj_qkvz") if self.fused_qkvz else None
            if qkvz is None:
                projected = _run_input_proj("in_proj_qkv")
                z = _run_input_proj("in_proj_z")
            ba = _run_input_proj("in_proj_ba")
        if qkvz is not None:
            projected, z = qkvz.split((conv_dim, v_dim), dim=-1)
        b, a = ba.chunk(2, dim=-1)
        return projected, z, a, b, qkvz, ba

    def finish_sequence_runtime(self, projected, z, a, b, *, qkvz=None, ba=None,
                                records=None, metadata=None, partitions=None):
        if not self._has_partitions:
            if metadata is None:
                gated, encoded = self._functional_sequence(projected, z, a, b, records=records)
            else:
                gated, encoded = self._functional_sequence(projected, z, a, b, records=records, metadata=metadata)
        else:
            partitions = self.partitions if partitions is None else partitions
            if partitions is None:
                raise ValueError("functional partitioned GDN requires runtime partitions")
            qkvz = torch.cat((projected, z), dim=-1) if qkvz is None else qkvz
            conv_dim, v_dim, _, _ = self._projection_widths()
            outputs = []
            for part, sequence in zip(partitions.parts, self.sequences_by_role, strict=True):
                packed_qkvz, packed_ba = part.gather(qkvz), part.gather(ba)
                part_projected, part_z = packed_qkvz.split((conv_dim, v_dim), dim=-1)
                part_b, part_a = packed_ba.chunk(2, dim=-1)
                values, _ = sequence._functional_sequence(part_projected, part_z, part_a, part_b,
                    records=records if part.mode == "decode" else None, metadata=part.metadata)
                outputs.append(values)
            gated, encoded = partitions.combine(outputs), None
        if encoded is None:
            return self.projections["out_proj"](gated)
        return self.projections["out_proj"](gated, encoded_bases=encoded)

    def _functional(self, source, *, records=None, metadata=None, partitions=None, input_encoded_bases=None):
        projected, z, a, b, qkvz, ba = self.project_input_runtime(
            source, input_encoded_bases=input_encoded_bases
        )
        return self.finish_sequence_runtime(projected, z, a, b, qkvz=qkvz, ba=ba,
                                            records=records, metadata=metadata, partitions=partitions)

    def __call__(self, source: torch.Tensor, *, records=None, metadata=None, partitions=None,
                 input_encoded_bases=None) -> torch.Tensor:
        if getattr(self, "_functional_requested", False):
            return self._functional(source, records=records, metadata=metadata, partitions=partitions,
                                    input_encoded_bases=input_encoded_bases)
        if records is not None or metadata is not None or partitions is not None:
            raise ValueError("runtime GDN operands require functional execution")
        scratch = self.scratch
        if self.fused_qkvzba:
            self.projections["in_proj_qkvzba"](source)
        elif self.parallel_projections is None:
            if self.fused_qkvz:
                self.projections["in_proj_qkvz"](source)
            else:
                self.projections["in_proj_qkv"](source)
                self.projections["in_proj_z"](source)
            self.projections["in_proj_ba"](source)
        else:
            self.parallel_projections(source)
        if self.partitions is None:
            self.run_sequence()
        else:
            for part, sequence in zip(self.partitions.parts, self.sequences_by_role):
                part.gather(scratch.projected_qkvz, part.scratch.projected_qkvz)
                part.gather(scratch.projected_ba, part.scratch.projected_ba)
                sequence.run_sequence()
            self.partitions.combine(tuple(part.scratch.gated for part in self.partitions.parts), scratch.gated)
        return self.projections["out_proj"](scratch.gated)

    def run_sequence(self):
        scratch = self.scratch
        if getattr(self, "fused_verify_plan", None) is not None:
            records = self._fused_verify_records
            gdn_decode.qwen_gdn_fused_verify_out(
                scratch.projected_qkv,
                self.conv_weight,
                self.metadata.convolution_slots,
                self.metadata.fresh,
                self.metadata.accepted_tokens,
                self.state.convolution,
                scratch.a,
                scratch.b,
                self.module.A_log,
                self.module.dt_bias,
                self.state.recurrent,
                self.metadata.query_start_loc,
                self.metadata.state_indices,
                self.metadata.num_seqs,
                self.metadata.num_tokens,
                scratch.gated.view(self.tokens, self.value_heads, 128),
                scratch.z.view(self.tokens, self.value_heads, 128),
                self.module.norm.weight,
                self.module.norm.variance_epsilon,
                128 ** -0.5,
                self.fused_verify_plan.handle,
                delta=None if records is None else records.delta,
                keys=None if records is None else records.keys,
                decay=None if records is None else records.decay,
            )
            return
        if self.conv_binding is not None:
            short_conv.run(self.conv_binding)
        if self.recovered is not None:
            self.recovered()
            self.output_norm()
        elif self.mode == "decode":
            gdn_decode.run(
                self.recurrent_binding, eps=self.module.norm.variance_epsilon
            )
        else:
            scratch.recurrence.zero_()
            if self.chunked is not None:
                self.chunked()
            else:
                gdn_prefill.run(self.recurrent_binding)
            self.output_norm()


__all__ = [ "GDNScratch", "GDNState", "PreparedGDN"]
