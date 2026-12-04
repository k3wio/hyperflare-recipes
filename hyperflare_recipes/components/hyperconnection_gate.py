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

# Bind the fixed SM120 launch configuration to the kernel via a single-Config autotune decorator
# so warmup_triton and wrapped whole-forward launches share identical specialization options.
_BPTR_4ACC_CONFIG = triton.Config({}, num_warps=4, num_stages=3)


@triton.autotune(configs=[_BPTR_4ACC_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS"])
def _hc_gate_bptr_4acc(
    X,
    WEIGHT,
    NORM,
    OUT,
    ROWS,
    H: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    CHECK_M: tl.constexpr,
    EVICT_NORM: tl.constexpr,
):
    """Pipelined 4-accumulator affine block-pointer projection gate for 4 streams."""
    pid = tl.program_id(0)
    num_n = tl.cdiv(H, BH)
    pid_m = pid // num_n
    pid_n = pid % num_n

    m0 = pid_m * BM
    h0 = pid_n * BH
    x_ptr = tl.make_block_ptr(X, (ROWS, R), (R, 1), (m0, 0), (BM, BK), (1, 0))
    w0_ptr = tl.make_block_ptr(WEIGHT + 0 * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
    w1_ptr = tl.make_block_ptr(WEIGHT + 1 * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
    w2_ptr = tl.make_block_ptr(WEIGHT + 2 * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
    w3_ptr = tl.make_block_ptr(WEIGHT + 3 * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
    acc0 = tl.zeros((BM, BH), dtype=tl.float32)
    acc1 = tl.zeros((BM, BH), dtype=tl.float32)
    acc2 = tl.zeros((BM, BH), dtype=tl.float32)
    acc3 = tl.zeros((BM, BH), dtype=tl.float32)
    for _ in range(R // BK):
        if CHECK_M:
            x = tl.load(x_ptr, boundary_check=(0,), padding_option="zero")
        else:
            x = tl.load(x_ptr)
        acc0 = tl.dot(x, tl.load(w0_ptr), acc0)
        acc1 = tl.dot(x, tl.load(w1_ptr), acc1)
        acc2 = tl.dot(x, tl.load(w2_ptr), acc2)
        acc3 = tl.dot(x, tl.load(w3_ptr), acc3)
        x_ptr = tl.advance(x_ptr, (0, BK))
        w0_ptr = tl.advance(w0_ptr, (BK, 0))
        w1_ptr = tl.advance(w1_ptr, (BK, 0))
        w2_ptr = tl.advance(w2_ptr, (BK, 0))
        w3_ptr = tl.advance(w3_ptr, (BK, 0))

    m = (m0 + tl.arange(0, BM)).to(tl.int64)
    h = h0 + tl.arange(0, BH)
    mask = (m[:, None] < ROWS) & (h[None, :] < H)
    m_base = m[:, None] * (S * H)
    if EVICT_NORM:
        g0 = tl.sigmoid(acc0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total = (g0 * tl.load(NORM + m_base + (0 * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g1 = tl.sigmoid(acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g1 * tl.load(NORM + m_base + (1 * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g2 = tl.sigmoid(acc2.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g2 * tl.load(NORM + m_base + (2 * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g3 = tl.sigmoid(acc3.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g3 * tl.load(NORM + m_base + (3 * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    else:
        g0 = tl.sigmoid(acc0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total = (g0 * tl.load(NORM + m_base + (0 * H + h)[None, :], mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g1 = tl.sigmoid(acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g1 * tl.load(NORM + m_base + (1 * H + h)[None, :], mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g2 = tl.sigmoid(acc2.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g2 * tl.load(NORM + m_base + (2 * H + h)[None, :], mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g3 = tl.sigmoid(acc3.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g3 * tl.load(NORM + m_base + (3 * H + h)[None, :], mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + m[:, None] * H + h[None, :], (total * (1.0 / S)).to(tl.bfloat16), mask)


@triton.autotune(configs=[_BPTR_4ACC_CONFIG], key=[])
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
    ZERO_TAIL: tl.constexpr,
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
    exp_bits = bits & 0x7F800000
    mant = bits & 0x007FFFFF
    rounded_bits = tl.where(
        (mant != 0) & (exp_bits != 0x7F800000),
        (bits + 0x00800000) & 0x7F800000,
        bits,
    )
    ue8m0_i32 = tl.where(
        max_abs == 0.0, 127, ((rounded_bits >> 23) & 0xFF).to(tl.int32)
    )
    ue8m0_i32 = tl.minimum(tl.maximum(ue8m0_i32, 1), 254)
    inv_scale = tl.where(
        ue8m0_i32 == 254,
        0x00400000,
        (254 - ue8m0_i32) << 23,
    ).to(tl.float32, bitcast=True)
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
    if ZERO_TAIL and PACK_STRIDE_B > H + H // 32:
        tail_start: tl.constexpr = H + H // 32
        tail_bytes: tl.constexpr = PACK_STRIDE_B - tail_start
        if pid_h == num_pid_h - 1:
            for off in tl.static_range(0, tail_bytes, 32):
                t = (off + tl.arange(0, 32)).to(tl.int64)
                t_mask = row_mask & (t[None, :] < tail_bytes)
                tl.store(
                    PACKED_U8 + m[:, None] * PACK_STRIDE_B + tail_start + t[None, :],
                    tl.zeros((BM, 32), dtype=tl.uint8),
                    mask=t_mask,
                )


def _is_sm120(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 0)


class PreparedHyperconnectionGate:
    def __init__(self, source, weight, normalized, output, workspace, *, session, name,
                 allow_triton_gate: bool = False, emit_mxfp8: bool = False,
                 mxfp8_pack_bf16_cols: int = 0, emit_bf16_with_mxfp8: bool = True,
                 zero_mxfp8_tail: bool = True):
        rows, rank = source.shape
        hidden = output.shape[1]
        streams, remainder = divmod(normalized.shape[1], hidden)
        if remainder:
            raise ValueError("normalized width must contain complete residual streams")
        self.emit_mxfp8 = bool(emit_mxfp8)
        self._mxfp8_pack_bf16_cols = int(mxfp8_pack_bf16_cols)
        self._emit_bf16_with_mxfp8 = bool(emit_bf16_with_mxfp8)
        self._zero_mxfp8_tail = bool(zero_mxfp8_tail)
        if self.emit_mxfp8 and (hidden <= 0 or hidden % 32 != 0):
            raise ValueError("MXFP8 hyperconnection gate emission requires positive hidden % 32 == 0")
        self.weight, self.output, self.workspace = weight, output, workspace
        self.rows, self.rank, self.hidden, self.streams = rows, rank, hidden, streams
        self.plan = None
        self.implementation = None
        self._grid = None
        self._options = None

        triton_base = (
            _is_sm120(source.device)
            and streams == 4
            and hidden > 0
            and hidden % 32 == 0
            and tuple(weight.shape) == (streams * hidden, rank)
            and source.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and normalized.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and source.is_contiguous()
            and weight.is_contiguous()
            and normalized.is_contiguous()
            and output.is_contiguous()
        )
        if self.emit_mxfp8:
            if not allow_triton_gate:
                raise ValueError("MXFP8-packed hyperconnection gate requires allow_triton_gate=True")
            min_pack_bytes = hidden + hidden // 32
            if self._mxfp8_pack_bf16_cols * 2 < min_pack_bytes:
                raise ValueError(
                    f"mxfp8_pack_bf16_cols={self._mxfp8_pack_bf16_cols} is too small for hidden={hidden}"
                )
            if not (triton_base and rows >= 1 and rank > 0 and rank % 32 == 0):
                raise ValueError(
                    "MXFP8-packed hyperconnection gate requires SM120 4-stream contiguous BF16 "
                    "tensors with positive hidden % 32 == 0 and positive rank % 32 == 0"
                )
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
                ZERO_TAIL=self._zero_mxfp8_tail,
                num_warps=_BPTR_4ACC_CONFIG.num_warps,
                num_stages=_BPTR_4ACC_CONFIG.num_stages,
            )
            return

        triton_eligible = allow_triton_gate and triton_base and rank == 320 and rows >= 64
        if triton_eligible:
            self.implementation = "triton_bptr_4acc"
            bm = 128 if rows >= 512 else 64
            bh, bk = 32, 32
            self._grid = (triton.cdiv(rows, bm) * triton.cdiv(hidden, bh), 1, 1)
            self._options = {
                "H": hidden,
                "S": streams,
                "R": rank,
                "BM": bm,
                "BH": bh,
                "BK": bk,
                "CHECK_M": rows % bm != 0,
                "EVICT_NORM": rows >= 4096,
            }
            warmup_triton(
                _hc_gate_bptr_4acc.fn,
                (source, weight, normalized, output, rows),
                self._grid,
                num_warps=_BPTR_4ACC_CONFIG.num_warps,
                num_stages=_BPTR_4ACC_CONFIG.num_stages,
                **self._options,
            )
            return

        self.plan = hyperconnection_gate.plan(hyperconnection_gate.Query(
            max_rows=rows, rank=rank, hidden_size=hidden, streams=streams))

        def benchmark(state):
            inputs = benchmark_resource(session,
                ("hyperconnection_gate", str(source.device), rows, rank, hidden, streams),
                lambda: HyperconnectionGateInputs(source, normalized, output, workspace))
            return inputs.call(state, weight)

        declare(session, (self.plan.request(
            name=name,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(source, weight, normalized, output, workspace)),
            benchmark_call=benchmark,
        ),))

    def functional(self, *, session):
        self.output_shape, self.workspace_shape = tuple(self.output.shape), tuple(self.workspace.shape)
        self.output = self.workspace = None
        return self

    def __call__(self, source, normalized):
        if self.implementation == "triton_bptr_4acc_mxfp8_packed":
            raise RuntimeError("MXFP8-packed hyperconnection gate requires call_mxfp8_packed()")
        output = torch.empty(self.output_shape, dtype=normalized.dtype, device=normalized.device)
        if self.implementation == "triton_bptr_4acc":
            if (
                source.ndim != 2
                or tuple(source.shape) != (self.rows, self.rank)
                or source.dtype != torch.bfloat16
                or not source.is_contiguous()
            ):
                raise ValueError(
                    f"hyperconnection gate requires contiguous BF16 [{self.rows}, {self.rank}] source, "
                    f"got {tuple(source.shape)} {source.dtype}"
                )
            expected_norm = (self.rows, self.streams * self.hidden)
            if (
                normalized.ndim != 2
                or tuple(normalized.shape) != expected_norm
                or normalized.dtype != torch.bfloat16
                or not normalized.is_contiguous()
            ):
                raise ValueError(
                    f"hyperconnection gate requires contiguous BF16 {list(expected_norm)} normalized input, "
                    f"got {tuple(normalized.shape)} {normalized.dtype}"
                )
            torch.library.wrap_triton(_hc_gate_bptr_4acc)[self._grid](
                source, self.weight, normalized, output, source.shape[0], **self._options,
            )
            return output
        workspace = torch.empty(self.workspace_shape, dtype=normalized.dtype, device=normalized.device)
        return hyperconnection_gate.run(source, self.weight, normalized, out=output,
                                       workspace=workspace, plan=self.plan)

    def call_mxfp8_packed(self, source, normalized, *, pack_bf16_cols: int):
        if self.implementation != "triton_bptr_4acc_mxfp8_packed":
            raise RuntimeError("PreparedHyperconnectionGate was not prepared for MXFP8-packed output")
        if pack_bf16_cols != self._mxfp8_pack_bf16_cols:
            raise ValueError(
                f"expected pack_bf16_cols={self._mxfp8_pack_bf16_cols}, got {pack_bf16_cols}"
            )
        if (
            source.ndim != 2
            or tuple(source.shape) != (self.rows, self.rank)
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
        ):
            raise ValueError(
                f"hyperconnection gate requires contiguous BF16 [{self.rows}, {self.rank}] source, "
                f"got {tuple(source.shape)} {source.dtype}"
            )
        expected_norm = (self.rows, self.streams * self.hidden)
        if (
            normalized.ndim != 2
            or tuple(normalized.shape) != expected_norm
            or normalized.dtype != torch.bfloat16
            or not normalized.is_contiguous()
        ):
            raise ValueError(
                f"hyperconnection gate requires contiguous BF16 {list(expected_norm)} normalized input, "
                f"got {tuple(normalized.shape)} {normalized.dtype}"
            )
        rows = self.rows
        packed = torch.empty((rows, pack_bf16_cols), dtype=torch.bfloat16, device=normalized.device)
        if self._emit_bf16_with_mxfp8:
            output = torch.empty(self.output_shape, dtype=normalized.dtype, device=normalized.device)
        else:
            output = torch.empty((1,), dtype=normalized.dtype, device=normalized.device)
        grid = (triton.cdiv(rows, 64) * triton.cdiv(self.hidden, 32),)
        torch.library.wrap_triton(_hc_gate_bptr_4acc_mxfp8_packed)[grid](
            source,
            self.weight,
            normalized,
            output,
            packed.view(torch.uint8),
            rows,
            H=self.hidden,
            R=self.rank,
            BM=64,
            BH=32,
            BK=32,
            GROUP_M=8,
            EVICT_NORM=(rows >= 4096),
            EMIT_BF16=self._emit_bf16_with_mxfp8,
            PACK_STRIDE_B=pack_bf16_cols * 2,
            ZERO_TAIL=self._zero_mxfp8_tail,
        )
        return (output if self._emit_bf16_with_mxfp8 else None), packed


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
