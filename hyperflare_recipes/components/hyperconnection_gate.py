# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared gate projection and stream mean with caller-owned outputs."""

from functools import partial

import torch
import triton
import triton.language as tl
from b12x.gemm import hyperconnection_gate
from b12x.norm.hyperconnection import api as hc
from b12x.preparation import FrozenMapping, PreparedCall

from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.fixtures import hyperconnection as hc_fixtures
from hyperflare_recipes.fixtures.hyperconnection_gate import HyperconnectionGateInputs
from ignition.preparation.triton import warmup_triton
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer


@triton.autotune(
    configs=[triton.Config({}, num_warps=1, num_stages=2)],
    key=[],
)
@triton.jit
def _hc_gate_m1_gemv(
    PROJ,
    WEIGHT,
    NORM,
    OUT,
    H: tl.constexpr,
    BH: tl.constexpr,
):
    """Fused M=1 scaled-SiLU + 4-stream HC gate GEMV + stream mean for rank=320."""
    h_idx = tl.program_id(0) * BH + tl.arange(0, BH)
    k256 = tl.arange(0, 256)
    k64 = tl.arange(0, 64)

    r0 = tl.load(PROJ + k256).to(tl.float32)
    s0 = (r0 * 0.25).to(tl.bfloat16).to(tl.float32)
    x0 = (s0 * tl.sigmoid(s0)).to(tl.bfloat16).to(tl.float32)

    r1 = tl.load(PROJ + 256 + k64).to(tl.float32)
    s1 = (r1 * 0.25).to(tl.bfloat16).to(tl.float32)
    x1 = (s1 * tl.sigmoid(s1)).to(tl.bfloat16).to(tl.float32)

    total = tl.zeros((BH,), dtype=tl.float32)
    for stream in tl.static_range(4):
        row_w = (stream * H + h_idx).to(tl.int64)
        w0 = tl.load(
            WEIGHT + row_w[:, None] * 320 + k256[None, :], cache_modifier=".cs"
        ).to(tl.float32)
        w1 = tl.load(
            WEIGHT + row_w[:, None] * 320 + 256 + k64[None, :], cache_modifier=".cs"
        ).to(tl.float32)
        dot = tl.sum(w0 * x0[None, :], axis=1) + tl.sum(w1 * x1[None, :], axis=1)
        logit = dot.to(tl.bfloat16).to(tl.float32)
        gate = tl.sigmoid(logit).to(tl.bfloat16)
        norm_val = tl.load(NORM + row_w)
        prod = (gate.to(tl.float32) * norm_val.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += prod

    tl.store(OUT + h_idx, (total * 0.25).to(tl.bfloat16))


@triton.autotune(
    configs=[triton.Config({}, num_warps=4, num_stages=3)],
    key=[],
)
@triton.jit(do_not_specialize=["ROWS"])
def _hc_gate_bptr_4acc(
    X,
    WEIGHT,
    NORM,
    OUT,
    ROWS,
    H: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVICT_NORM: tl.constexpr,
):
    """4-stream HC gate matmul with contiguous 2D block pointers and 4 FP32 accumulators."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(ROWS, BM)
    num_pid_h = tl.cdiv(H, BH)
    num_pid_in_group = GROUP_M * num_pid_h
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_h = (pid % num_pid_in_group) // group_size_m

    x_ptr = tl.make_block_ptr(
        base=X,
        shape=(ROWS, R),
        strides=(R, 1),
        offsets=(pid_m * BM, 0),
        block_shape=(BM, BK),
        order=(1, 0),
    )
    w0_ptr = tl.make_block_ptr(
        base=WEIGHT,
        shape=(R, H),
        strides=(1, R),
        offsets=(0, pid_h * BH),
        block_shape=(BK, BH),
        order=(0, 1),
    )
    w1_ptr = tl.make_block_ptr(
        base=WEIGHT + H * R,
        shape=(R, H),
        strides=(1, R),
        offsets=(0, pid_h * BH),
        block_shape=(BK, BH),
        order=(0, 1),
    )
    w2_ptr = tl.make_block_ptr(
        base=WEIGHT + 2 * H * R,
        shape=(R, H),
        strides=(1, R),
        offsets=(0, pid_h * BH),
        block_shape=(BK, BH),
        order=(0, 1),
    )
    w3_ptr = tl.make_block_ptr(
        base=WEIGHT + 3 * H * R,
        shape=(R, H),
        strides=(1, R),
        offsets=(0, pid_h * BH),
        block_shape=(BK, BH),
        order=(0, 1),
    )

    acc0 = tl.zeros((BM, BH), dtype=tl.float32)
    acc1 = tl.zeros((BM, BH), dtype=tl.float32)
    acc2 = tl.zeros((BM, BH), dtype=tl.float32)
    acc3 = tl.zeros((BM, BH), dtype=tl.float32)
    for _ in range(0, R, BK):
        x = tl.load(x_ptr, boundary_check=(0,), padding_option="zero")
        acc0 = tl.dot(x, tl.load(w0_ptr), acc0)
        acc1 = tl.dot(x, tl.load(w1_ptr), acc1)
        acc2 = tl.dot(x, tl.load(w2_ptr), acc2)
        acc3 = tl.dot(x, tl.load(w3_ptr), acc3)
        x_ptr = tl.advance(x_ptr, (0, BK))
        w0_ptr = tl.advance(w0_ptr, (BK, 0))
        w1_ptr = tl.advance(w1_ptr, (BK, 0))
        w2_ptr = tl.advance(w2_ptr, (BK, 0))
        w3_ptr = tl.advance(w3_ptr, (BK, 0))

    m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    h = (pid_h * BH + tl.arange(0, BH)).to(tl.int64)
    row_mask = m[:, None] < ROWS
    norm_base = NORM + m[:, None] * (4 * H)

    g0 = tl.sigmoid(acc0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    v0 = tl.load(
        norm_base + h[None, :],
        mask=row_mask,
        other=0,
        eviction_policy="evict_first" if EVICT_NORM else "",
    )
    total = (g0.to(tl.float32) * v0.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    g1 = tl.sigmoid(acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    v1 = tl.load(
        norm_base + (H + h)[None, :],
        mask=row_mask,
        other=0,
        eviction_policy="evict_first" if EVICT_NORM else "",
    )
    total += (g1.to(tl.float32) * v1.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    g2 = tl.sigmoid(acc2.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    v2 = tl.load(
        norm_base + (2 * H + h)[None, :],
        mask=row_mask,
        other=0,
        eviction_policy="evict_first" if EVICT_NORM else "",
    )
    total += (g2.to(tl.float32) * v2.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    g3 = tl.sigmoid(acc3.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    v3 = tl.load(
        norm_base + (3 * H + h)[None, :],
        mask=row_mask,
        other=0,
        eviction_policy="evict_first" if EVICT_NORM else "",
    )
    total += (g3.to(tl.float32) * v3.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    tl.store(OUT + m[:, None] * H + h[None, :], (total * 0.25).to(tl.bfloat16), mask=row_mask)


@triton.autotune(
    configs=[triton.Config({}, num_warps=4, num_stages=3)],
    key=[],
)
@triton.jit(do_not_specialize=["ROWS"])
def _hc_gate_bptr_4acc_mxfp8_packed(
    X,
    WEIGHT,
    NORM,
    OUT,
    PACKED_U8,
    ROWS,
    H: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVICT_NORM: tl.constexpr,
    EMIT_BF16: tl.constexpr,
    PACK_STRIDE_B: tl.constexpr,
):
    """4-stream HC gate matmul emitting packed MXFP8 ([fp8_vals | ue8m0_scales]) directly into PACKED_U8."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(ROWS, BM)
    num_pid_h = tl.cdiv(H, BH)
    num_pid_in_group = GROUP_M * num_pid_h
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_h = (pid % num_pid_in_group) // group_size_m

    x_ptr = tl.make_block_ptr(
        base=X,
        shape=(ROWS, R),
        strides=(R, 1),
        offsets=(pid_m * BM, 0),
        block_shape=(BM, BK),
        order=(1, 0),
    )
    w0_ptr = tl.make_block_ptr(
        base=WEIGHT,
        shape=(R, H),
        strides=(1, R),
        offsets=(0, pid_h * BH),
        block_shape=(BK, BH),
        order=(0, 1),
    )
    w1_ptr = tl.make_block_ptr(
        base=WEIGHT + H * R,
        shape=(R, H),
        strides=(1, R),
        offsets=(0, pid_h * BH),
        block_shape=(BK, BH),
        order=(0, 1),
    )
    w2_ptr = tl.make_block_ptr(
        base=WEIGHT + 2 * H * R,
        shape=(R, H),
        strides=(1, R),
        offsets=(0, pid_h * BH),
        block_shape=(BK, BH),
        order=(0, 1),
    )
    w3_ptr = tl.make_block_ptr(
        base=WEIGHT + 3 * H * R,
        shape=(R, H),
        strides=(1, R),
        offsets=(0, pid_h * BH),
        block_shape=(BK, BH),
        order=(0, 1),
    )

    acc0 = tl.zeros((BM, BH), dtype=tl.float32)
    acc1 = tl.zeros((BM, BH), dtype=tl.float32)
    acc2 = tl.zeros((BM, BH), dtype=tl.float32)
    acc3 = tl.zeros((BM, BH), dtype=tl.float32)
    for _ in range(0, R, BK):
        x = tl.load(x_ptr, boundary_check=(0,), padding_option="zero")
        acc0 = tl.dot(x, tl.load(w0_ptr), acc0)
        acc1 = tl.dot(x, tl.load(w1_ptr), acc1)
        acc2 = tl.dot(x, tl.load(w2_ptr), acc2)
        acc3 = tl.dot(x, tl.load(w3_ptr), acc3)
        x_ptr = tl.advance(x_ptr, (0, BK))
        w0_ptr = tl.advance(w0_ptr, (BK, 0))
        w1_ptr = tl.advance(w1_ptr, (BK, 0))
        w2_ptr = tl.advance(w2_ptr, (BK, 0))
        w3_ptr = tl.advance(w3_ptr, (BK, 0))

    m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    h = (pid_h * BH + tl.arange(0, BH)).to(tl.int64)
    row_mask = m[:, None] < ROWS
    norm_base = NORM + m[:, None] * (4 * H)

    g0 = tl.sigmoid(acc0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    v0 = tl.load(
        norm_base + h[None, :],
        mask=row_mask,
        other=0,
        eviction_policy="evict_first" if EVICT_NORM else "",
    )
    total = (g0.to(tl.float32) * v0.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    g1 = tl.sigmoid(acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    v1 = tl.load(
        norm_base + (H + h)[None, :],
        mask=row_mask,
        other=0,
        eviction_policy="evict_first" if EVICT_NORM else "",
    )
    total += (g1.to(tl.float32) * v1.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    g2 = tl.sigmoid(acc2.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    v2 = tl.load(
        norm_base + (2 * H + h)[None, :],
        mask=row_mask,
        other=0,
        eviction_policy="evict_first" if EVICT_NORM else "",
    )
    total += (g2.to(tl.float32) * v2.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    g3 = tl.sigmoid(acc3.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    v3 = tl.load(
        norm_base + (3 * H + h)[None, :],
        mask=row_mask,
        other=0,
        eviction_policy="evict_first" if EVICT_NORM else "",
    )
    total += (g3.to(tl.float32) * v3.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    bf16_out = (total * 0.25).to(tl.bfloat16)
    if EMIT_BF16:
        tl.store(OUT + m[:, None] * H + h[None, :], bf16_out, mask=row_mask)

    # BH == 32 is one exact MXFP8 quantization group (bit-exact with b12x reference_mxfp8).
    vals_f = tl.where(row_mask, bf16_out.to(tl.float32), 0.0)
    max_abs = tl.max(tl.abs(vals_f), axis=1)
    raw_scale = max_abs * (1.0 / 448.0)
    bits = raw_scale.to(tl.uint32, bitcast=True)
    mant = bits & 0x007FFFFF
    rounded_bits = tl.where(mant != 0, (bits + 0x00800000) & 0x7F800000, bits)
    ue8m0_i32 = tl.where(
        max_abs == 0.0, 127, ((rounded_bits >> 23) & 0xFF).to(tl.int32)
    )
    ue8m0_i32 = tl.minimum(tl.maximum(ue8m0_i32, 1), 254)
    inv_scale = tl.exp2((127 - ue8m0_i32).to(tl.float32))
    q_vals_u8 = (
        tl.clamp(vals_f * inv_scale[:, None], -448.0, 448.0)
        .to(tl.float8e4nv)
        .to(tl.uint8, bitcast=True)
    )
    tl.store(
        PACKED_U8 + m[:, None] * PACK_STRIDE_B + h[None, :],
        q_vals_u8,
        mask=row_mask,
    )
    tl.store(
        PACKED_U8 + m * PACK_STRIDE_B + H + pid_h,
        ue8m0_i32.to(tl.uint8),
        mask=m < ROWS,
    )


class PreparedHyperconnectionGate:
    def __init__(self, source, weight, normalized, output, workspace, *, session, name,
                 emit_mxfp8: bool = False, projected_down=None,
                 mxfp8_pack_bf16_cols: int = 0, emit_bf16_with_mxfp8: bool = True):
        rows, rank = source.shape
        hidden = output.shape[1]
        streams, remainder = divmod(normalized.shape[1], hidden)
        if remainder:
            raise ValueError("normalized width must contain complete residual streams")
        self.emit_mxfp8 = bool(emit_mxfp8)
        self._mxfp8_pack_bf16_cols = int(mxfp8_pack_bf16_cols)
        self._emit_bf16_with_mxfp8 = bool(emit_bf16_with_mxfp8)
        if self.emit_mxfp8 and hidden % 32 != 0:
            raise ValueError("MXFP8 hyperconnection gate emission requires hidden % 32 == 0")
        self.weight, self.output, self.workspace = weight, output, workspace
        self._hidden, self._rank = int(hidden), int(rank)
        self.fuses_scaled_silu = False
        self._triton_mode = None
        self.implementation = "b12x"
        self.a_values = None
        self.a_scales = None

        is_sm120 = (
            source.device.type == "cuda"
            and torch.cuda.get_device_capability(source.device) == (12, 0)
        )
        triton_base = (
            is_sm120
            and streams == 4
            and source.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and normalized.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and weight.is_contiguous()
            and normalized.is_contiguous()
            and output.is_contiguous()
        )
        triton_eligible = triton_base and not self.emit_mxfp8
        if (
            triton_base
            and self.emit_mxfp8
            and self._mxfp8_pack_bf16_cols > 0
            and rows >= 1024
            and hidden % 32 == 0
            and rank % 32 == 0
        ):
            self._triton_mode = "bptr_4acc_mxfp8_packed"
            self.implementation = "triton_bptr_4acc_mxfp8_packed"
            self.plan = None
            grid = (triton.cdiv(rows, 64) * triton.cdiv(hidden, 32),)
            packed_dummy = torch.empty(
                (rows, self._mxfp8_pack_bf16_cols * 2), dtype=torch.uint8, device=source.device
            )
            warmup_triton(
                _hc_gate_bptr_4acc_mxfp8_packed.fn,
                (source, weight, normalized, output, packed_dummy, rows),
                grid,
                H=hidden,
                R=rank,
                BM=64,
                BH=32,
                BK=32,
                GROUP_M=8,
                EVICT_NORM=(rows >= 4096),
                EMIT_BF16=self._emit_bf16_with_mxfp8,
                PACK_STRIDE_B=self._mxfp8_pack_bf16_cols * 2,
                num_warps=4,
                num_stages=3,
            )
            return
        if (
            triton_eligible
            and rows == 1
            and rank == 320
            and hidden % 4 == 0
            and projected_down is not None
            and projected_down.stride(1) == 1
        ):
            self._triton_mode = "m1_gemv"
            self.fuses_scaled_silu = True
            self.implementation = "triton_m1_gemv"
            self.plan = None
            warmup_triton(
                _hc_gate_m1_gemv.fn,
                (projected_down[:, :rank].contiguous(), weight, normalized, output),
                (hidden // 4,),
                H=hidden,
                BH=4,
                num_warps=1,
                num_stages=2,
            )
            return
        if triton_eligible and rows >= 1024 and hidden % 32 == 0 and rank % 32 == 0:
            self._triton_mode = "bptr_4acc"
            self.implementation = "triton_bptr_4acc"
            self.plan = None
            grid = (triton.cdiv(rows, 64) * triton.cdiv(hidden, 32),)
            warmup_triton(
                _hc_gate_bptr_4acc.fn,
                (source, weight, normalized, output, rows),
                grid,
                H=hidden,
                R=rank,
                BM=64,
                BH=32,
                BK=32,
                GROUP_M=8,
                EVICT_NORM=(rows >= 4096),
                num_warps=4,
                num_stages=3,
            )
            return

        # Keep ScaledSilu separate on b12x: inlining tl.sigmoid inside the K-loop
        # of projection_gate stalls MMA issue at M=2..8 (+1.1 us) and causes hot-L2
        # autotuning to fall back to 3-kernel tc (+199 launches/round).
        invocation = FrozenMapping({"emit_mxfp8": True}) if self.emit_mxfp8 else FrozenMapping()
        self.plan = hyperconnection_gate.plan(
            hyperconnection_gate.Query(
                max_rows=rows, rank=rank, hidden_size=hidden, streams=streams
            ),
            invocation=invocation,
        )
        self.a_values = (
            torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn, device=source.device)
            if self.emit_mxfp8 else None
        )
        self.a_scales = (
            torch.full((rows, hidden // 32), 127, dtype=torch.uint8, device=source.device)
            if self.emit_mxfp8 else None
        )

        def benchmark(state):
            inputs = benchmark_resource(session,
                ("hyperconnection_gate", str(source.device), rows, rank, hidden, streams,
                 self.emit_mxfp8),
                lambda: HyperconnectionGateInputs(source, normalized, output, workspace, emit_mxfp8=self.emit_mxfp8))
            return inputs.call(state, weight)

        if self.emit_mxfp8:
            a_values, a_scales = self.a_values, self.a_scales
            prepare_call = lambda state: PreparedCall(
                run=lambda: state.run_mxfp8(
                    source, weight, normalized, output, a_values, a_scales, workspace
                )
            )
        else:
            prepare_call = lambda state: PreparedCall(
                run=lambda: state.run(source, weight, normalized, output, workspace)
            )

        declare(session, (self.plan.request(
            name=name,
            prepare_call=prepare_call,
            benchmark_call=benchmark,
        ),))

    def functional(self, *, session):
        del session
        self.output_shape, self.workspace_shape = tuple(self.output.shape), tuple(self.workspace.shape)
        if self.emit_mxfp8 and self.a_values is not None and self.a_scales is not None:
            self.a_values_shape = tuple(self.a_values.shape)
            self.a_scales_shape = tuple(self.a_scales.shape)
            self.a_values = self.a_scales = None
        self.output = self.workspace = None
        return self

    def __call__(self, source, normalized):
        output = torch.empty(self.output_shape, dtype=normalized.dtype, device=normalized.device)
        if self._triton_mode == "m1_gemv":
            torch.library.wrap_triton(_hc_gate_m1_gemv)[(self._hidden // 4,)](
                source.contiguous(), self.weight, normalized, output, H=self._hidden, BH=4,
            )
            return output
        if self._triton_mode == "bptr_4acc":
            rows = int(source.shape[0])
            grid = (triton.cdiv(rows, 64) * triton.cdiv(self._hidden, 32),)
            torch.library.wrap_triton(_hc_gate_bptr_4acc)[grid](
                source.contiguous(), self.weight, normalized, output, rows,
                H=self._hidden, R=self._rank, BM=64, BH=32, BK=32, GROUP_M=8,
                EVICT_NORM=(rows >= 4096),
            )
            return output
        workspace = torch.empty(self.workspace_shape, dtype=normalized.dtype, device=normalized.device)
        return hyperconnection_gate.run(source, self.weight, normalized, out=output,
                                       workspace=workspace, plan=self.plan)

    def call_mxfp8(self, source, normalized):
        if not self.emit_mxfp8:
            raise ValueError("PreparedHyperconnectionGate was not prepared with emit_mxfp8=True")
        output = torch.empty(self.output_shape, dtype=normalized.dtype, device=normalized.device)
        a_values = torch.empty(self.a_values_shape, dtype=torch.float8_e4m3fn, device=normalized.device)
        a_scales = torch.empty(self.a_scales_shape, dtype=torch.uint8, device=normalized.device)
        workspace = torch.empty(self.workspace_shape, dtype=normalized.dtype, device=normalized.device)
        return hyperconnection_gate.run_mxfp8(
            source,
            self.weight,
            normalized,
            out=output,
            a_values=a_values,
            a_scales=a_scales,
            workspace=workspace,
            plan=self.plan,
        )

    def call_mxfp8_packed(self, source, normalized, *, pack_bf16_cols: int):
        if not self.emit_mxfp8:
            raise ValueError("PreparedHyperconnectionGate was not prepared with emit_mxfp8=True")
        if self._triton_mode == "bptr_4acc_mxfp8_packed" and pack_bf16_cols == self._mxfp8_pack_bf16_cols:
            rows = int(source.shape[0])
            packed = torch.empty((rows, pack_bf16_cols), dtype=torch.bfloat16, device=normalized.device)
            output = (
                torch.empty(self.output_shape, dtype=normalized.dtype, device=normalized.device)
                if self._emit_bf16_with_mxfp8
                else torch.empty((1,), dtype=normalized.dtype, device=normalized.device)
            )
            grid = (triton.cdiv(rows, 64) * triton.cdiv(self._hidden, 32),)
            torch.library.wrap_triton(_hc_gate_bptr_4acc_mxfp8_packed)[grid](
                source.contiguous(),
                self.weight,
                normalized,
                output,
                packed.view(torch.uint8),
                rows,
                H=self._hidden,
                R=self._rank,
                BM=64,
                BH=32,
                BK=32,
                GROUP_M=8,
                EVICT_NORM=(rows >= 4096),
                EMIT_BF16=self._emit_bf16_with_mxfp8,
                PACK_STRIDE_B=pack_bf16_cols * 2,
            )
            return (output if self._emit_bf16_with_mxfp8 else None), packed

        from hyperflare_recipes.components.row_shard_pack import pack_mxfp8_rows

        output, a_values, a_scales = self.call_mxfp8(source, normalized)
        extra_bf16_cols = max(0, pack_bf16_cols - (self._hidden + self._hidden // 32 + 63) // 64 * 32)
        if extra_bf16_cols == 0:
            packed = pack_mxfp8_rows(a_values, a_scales)
        else:
            packed = torch.empty((int(source.shape[0]), pack_bf16_cols), dtype=torch.bfloat16, device=normalized.device)
            u8 = packed.view(torch.uint8)
            u8[:, : self._hidden].copy_(a_values.view(torch.uint8))
            u8[:, self._hidden : self._hidden + self._hidden // 32].copy_(a_scales)
        return output, packed


class PreparedShardedHyperconnectionGate:
    """Reduce BF16 partial gate logits before sigmoid and the residual stream mean.

    Each rank owns matching columns of the gate weight and bottleneck activation.
    Normalized residual streams are replicated; partial and reduced logits require
    separate caller-owned BF16 storage. Collectives execute in the same order on
    every rank, including inactive rows.
    """

    def __init__(self, source, weight, normalized, output, partial_logits, logits, *,
                 runtime, coordinator, session, name):
        rows, lowrank = source.shape
        hidden = output.shape[1]
        streams, remainder = divmod(normalized.shape[1], hidden)
        if remainder or runtime is None:
            raise ValueError("sharded gates require complete residual streams and a TP collective")
        self.up = UnquantizedProjection(source, weight, partial_logits,
            session=session, name=f"{name}.up")
        self.reduce = PreparedChunkedAllReduce(partial_logits, logits, runtime=runtime,
            session=session, coordinator=coordinator, name=f"{name}.reduce")
        self.logits, self.output = logits, output
        caps = hc.Caps(device=source.device, max_tokens=rows, hidden_size=hidden,
                       streams=streams, lowrank=lowrank)
        self.plan = hc.plan(caps, invocation=FrozenMapping({"operation": "gate_mean"}))
        arguments = (normalized, logits, output)
        declare(session, (self.plan.request(name=f"{name}.mean",
            prepare_call=lambda state: PreparedCall(run=lambda: state.launch(*arguments)),
            benchmark_call=partial(hc_fixtures.benchmark_call, operation="gate_mean",
                                   arguments=arguments, kwargs={})),))

        def finalize():
            self.binding = hc.bind(self.plan, tokens=rows, normalized=normalized,
                                   bottleneck=source, block_input=output)

        register_finalizer(session, finalize)

    def functional(self, *, session):
        self.output_shape = tuple(self.output.shape)
        self.up.functional(session=session)
        self.reduce.functional(session=session)
        self.logits = self.output = None
        register_finalizer(session, lambda: setattr(self, "binding", None))
        return self

    def __call__(self, source, normalized):
        logits = self.reduce(self.up(source))
        output = torch.empty(self.output_shape, dtype=normalized.dtype, device=normalized.device)
        torch.ops.b12x.hyperconnection_gate_mean(normalized, logits, output, self.plan.handle)
        return output
