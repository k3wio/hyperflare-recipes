# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Row-sharded BF16 activation and MoE route packing for single-collective gathers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Collective row transfers require 16-byte-aligned rows (8 BF16 elements).
PACKED_ROW_ALIGN_BYTES = 16
# Gate-extended rows pad to 64 bytes (32 BF16 elements) so Inductor preserves contiguous strides.
PACKED_GATE_ALIGN_BF16 = 32


def packed_bf16_route_columns(hidden: int, top_k: int, *, include_shared_gate: bool = False) -> int:
    """Return the BF16 column count for one packed [hidden, route_ids, route_weights(, shared_gate)] row."""
    if type(hidden) is not int or hidden <= 0 or (hidden * 2) % PACKED_ROW_ALIGN_BYTES:
        raise ValueError("packed BF16 rows require positive hidden size aligned to 8 elements (16 bytes)")
    if type(top_k) is not int or top_k <= 0 or (top_k * 8) % PACKED_ROW_ALIGN_BYTES:
        raise ValueError("packed route records require positive even top_k aligned to 16 bytes")
    base = hidden + 4 * top_k
    if not include_shared_gate:
        return base
    return ((base + 1 + PACKED_GATE_ALIGN_BF16 - 1) // PACKED_GATE_ALIGN_BF16) * PACKED_GATE_ALIGN_BF16


_PACK_TRITON_CONFIG = triton.Config({}, num_warps=4)


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit
def _pack_bf16_routes_kernel(
    HIDDEN,
    IDS,
    WEIGHTS,
    OUT,
    H_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Pack row-local BF16 activations, INT32 expert IDs, and FP32 route weights into one row."""
    row = tl.program_id(0).to(tl.int64)
    out_row = OUT + row * TOTAL_I32
    hid_row = HIDDEN + row * H_I32
    for off in tl.static_range(0, H_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < H_I32
        tl.store(out_row + idx, tl.load(hid_row + idx, mask=mask), mask=mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(out_row + H_I32 + k_idx, tl.load(IDS + row * K + k_idx, mask=k_mask), mask=k_mask)
    tl.store(out_row + H_I32 + K + k_idx, tl.load(WEIGHTS + row * K + k_idx, mask=k_mask), mask=k_mask)


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit
def _unpack_bf16_routes_kernel(
    PACKED,
    HIDDEN,
    IDS,
    WEIGHTS,
    H_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Unpack gathered BF16+route rows into contiguous BF16 activations and INT32/FP32 route tensors."""
    row = tl.program_id(0).to(tl.int64)
    in_row = PACKED + row * TOTAL_I32
    hid_row = HIDDEN + row * H_I32
    for off in tl.static_range(0, H_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < H_I32
        tl.store(hid_row + idx, tl.load(in_row + idx, mask=mask), mask=mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(IDS + row * K + k_idx, tl.load(in_row + H_I32 + k_idx, mask=k_mask), mask=k_mask)
    tl.store(WEIGHTS + row * K + k_idx, tl.load(in_row + H_I32 + K + k_idx, mask=k_mask), mask=k_mask)


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit
def _pack_bf16_routes_gate_kernel(
    HIDDEN,
    IDS,
    WEIGHTS,
    GATE,
    OUT,
    H_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Pack row-local BF16 activations, INT32 expert IDs, FP32 route weights, and BF16 shared gate."""
    row = tl.program_id(0).to(tl.int64)
    out_row = OUT + row * TOTAL_I32
    hid_row = HIDDEN + row * H_I32
    for off in tl.static_range(0, H_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < H_I32
        tl.store(out_row + idx, tl.load(hid_row + idx, mask=mask), mask=mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(out_row + H_I32 + k_idx, tl.load(IDS + row * K + k_idx, mask=k_mask), mask=k_mask)
    tl.store(out_row + H_I32 + K + k_idx, tl.load(WEIGHTS + row * K + k_idx, mask=k_mask), mask=k_mask)
    gate_bits = tl.load(GATE + row).to(tl.uint16, bitcast=True).to(tl.int32)
    tl.store(out_row + H_I32 + 2 * K, gate_bits)


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit
def _unpack_bf16_routes_gate_kernel(
    PACKED,
    HIDDEN,
    IDS,
    WEIGHTS,
    GATE,
    H_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Unpack gathered BF16+route+shared_gate rows into contiguous activations, routes, and gate."""
    row = tl.program_id(0).to(tl.int64)
    in_row = PACKED + row * TOTAL_I32
    hid_row = HIDDEN + row * H_I32
    for off in tl.static_range(0, H_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < H_I32
        tl.store(hid_row + idx, tl.load(in_row + idx, mask=mask), mask=mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(IDS + row * K + k_idx, tl.load(in_row + H_I32 + k_idx, mask=k_mask), mask=k_mask)
    tl.store(WEIGHTS + row * K + k_idx, tl.load(in_row + H_I32 + K + k_idx, mask=k_mask), mask=k_mask)
    gate_word = tl.load(in_row + H_I32 + 2 * K)
    gate_bf16 = (gate_word & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(GATE + row, gate_bf16)


def pack_bf16_routes(
    hidden: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    shared_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack [rows, hidden] BF16 activations with [rows, top_k] INT32 IDs, FP32 weights, and optional BF16 gate.

    Every bit of the BF16 activations, INT32 expert IDs, FP32 route weights, and
    optional BF16 shared-expert gate logit is preserved without arithmetic so one
    shard gather transports all operands.
    """
    if hidden.ndim != 2 or hidden.dtype is not torch.bfloat16 or not hidden.is_contiguous():
        raise ValueError("pack_bf16_routes requires contiguous 2D BF16 activations")
    rows, width = hidden.shape
    if route_ids.ndim != 2 or route_ids.shape[0] != rows or route_ids.dtype is not torch.int32 or not route_ids.is_contiguous():
        raise ValueError("pack_bf16_routes requires contiguous INT32 [rows, top_k] route IDs")
    top_k = route_ids.shape[1]
    if (route_weights.shape != (rows, top_k) or route_weights.dtype is not torch.float32
            or not route_weights.is_contiguous() or route_ids.device != hidden.device
            or route_weights.device != hidden.device):
        raise ValueError("pack_bf16_routes requires contiguous FP32 [rows, top_k] route weights on the same device")
    has_gate = shared_gate is not None
    if has_gate and (
        shared_gate.shape != (rows, 1)
        or shared_gate.dtype is not torch.bfloat16
        or not shared_gate.is_contiguous()
        or shared_gate.device != hidden.device
    ):
        raise ValueError("pack_bf16_routes requires contiguous BF16 [rows, 1] shared_gate on the same device")
    total_bf16_cols = packed_bf16_route_columns(width, top_k, include_shared_gate=has_gate)
    if not hidden.is_cuda:
        parts = [hidden, route_ids.view(torch.bfloat16), route_weights.view(torch.bfloat16)]
        if has_gate:
            parts.append(shared_gate)
            pad_cols = total_bf16_cols - (width + 4 * top_k + 1)
            if pad_cols > 0:
                parts.append(torch.zeros((rows, pad_cols), dtype=torch.bfloat16, device=hidden.device))
        return torch.cat(parts, dim=1)
    h_i32 = width // 2
    total_i32 = total_bf16_cols // 2
    out = torch.empty((rows, total_bf16_cols), dtype=torch.bfloat16, device=hidden.device)
    if has_gate:
        torch.library.wrap_triton(_pack_bf16_routes_gate_kernel)[(rows,)](
            hidden.view(torch.int32),
            route_ids,
            route_weights.view(torch.int32),
            shared_gate,
            out.view(torch.int32),
            h_i32,
            top_k,
            total_i32,
            triton.next_power_of_2(top_k),
        )
    else:
        torch.library.wrap_triton(_pack_bf16_routes_kernel)[(rows,)](
            hidden.view(torch.int32),
            route_ids,
            route_weights.view(torch.int32),
            out.view(torch.int32),
            h_i32,
            top_k,
            total_i32,
            triton.next_power_of_2(top_k),
        )
    return out


def unpack_bf16_routes(
    packed: torch.Tensor,
    *,
    hidden: int,
    top_k: int,
    has_shared_gate: bool = False,
):
    """Unpack gathered BF16+route(+gate) rows into contiguous activations, INT32 IDs, FP32 weights[, BF16 gate]."""
    total_bf16_cols = packed_bf16_route_columns(hidden, top_k, include_shared_gate=has_shared_gate)
    if (packed.ndim != 2 or packed.shape[1] != total_bf16_cols
            or packed.dtype is not torch.bfloat16 or not packed.is_contiguous()):
        raise ValueError(f"unpack_bf16_routes requires contiguous BF16 [rows, {total_bf16_cols}]")
    rows = packed.shape[0]
    base_cols = hidden + 4 * top_k
    if not packed.is_cuda:
        acts = packed[:, :hidden].contiguous()
        route_words = packed[:, hidden:base_cols].contiguous().view(torch.int32)
        ids = route_words[:, :top_k].contiguous()
        weights = route_words[:, top_k:].contiguous().view(torch.float32)
        if has_shared_gate:
            gate = packed[:, base_cols : base_cols + 1].contiguous()
            return acts, ids, weights, gate
        return acts, ids, weights
    h_i32 = hidden // 2
    total_i32 = total_bf16_cols // 2
    dev = packed.device
    acts = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
    weights = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    if has_shared_gate:
        gate = torch.empty((rows, 1), dtype=torch.bfloat16, device=dev)
        torch.library.wrap_triton(_unpack_bf16_routes_gate_kernel)[(rows,)](
            packed.view(torch.int32),
            acts.view(torch.int32),
            ids,
            weights.view(torch.int32),
            gate,
            h_i32,
            top_k,
            total_i32,
            triton.next_power_of_2(top_k),
        )
        return acts, ids, weights, gate
    torch.library.wrap_triton(_unpack_bf16_routes_kernel)[(rows,)](
        packed.view(torch.int32),
        acts.view(torch.int32),
        ids,
        weights.view(torch.int32),
        h_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(top_k),
    )
    return acts, ids, weights


def warmup_bf16_routes_gate(rows_sh: int, rows_full: int, *, hidden: int, top_k: int, device: torch.device) -> None:
    """Pre-warm pack/unpack shared-gate Triton kernels before CUDA graph capture."""
    from ignition.preparation.triton import warmup_triton

    total_bf16_cols = packed_bf16_route_columns(hidden, top_k, include_shared_gate=True)
    h_i32 = hidden // 2
    total_i32 = total_bf16_cols // 2
    k_pow2 = triton.next_power_of_2(top_k)
    acts_sh = torch.empty((rows_sh, h_i32), dtype=torch.int32, device=device)
    ids_sh = torch.empty((rows_sh, top_k), dtype=torch.int32, device=device)
    wts_sh = torch.empty((rows_sh, top_k), dtype=torch.int32, device=device)
    gate_sh = torch.empty((rows_sh, 1), dtype=torch.bfloat16, device=device)
    packed_sh = torch.empty((rows_sh, total_i32), dtype=torch.int32, device=device)
    warmup_triton(
        _pack_bf16_routes_gate_kernel.fn,
        (acts_sh, ids_sh, wts_sh, gate_sh, packed_sh),
        (rows_sh,),
        H_I32=h_i32,
        K=top_k,
        TOTAL_I32=total_i32,
        K_POW2=k_pow2,
        num_warps=4,
    )
    packed_full = torch.empty((rows_full, total_i32), dtype=torch.int32, device=device)
    acts_full = torch.empty((rows_full, h_i32), dtype=torch.int32, device=device)
    ids_full = torch.empty((rows_full, top_k), dtype=torch.int32, device=device)
    wts_full = torch.empty((rows_full, top_k), dtype=torch.int32, device=device)
    gate_full = torch.empty((rows_full, 1), dtype=torch.bfloat16, device=device)
    warmup_triton(
        _unpack_bf16_routes_gate_kernel.fn,
        (packed_full, acts_full, ids_full, wts_full, gate_full),
        (rows_full,),
        H_I32=h_i32,
        K=top_k,
        TOTAL_I32=total_i32,
        K_POW2=k_pow2,
        num_warps=4,
    )


def packed_mxfp8_columns(hidden: int, *, extra_bf16_cols: int = 0) -> int:
    """Return the 64B-aligned BF16 column count for one packed [fp8_vals, ue8m0_scales(, extra_bf16)] row."""
    if type(hidden) is not int or hidden <= 0 or hidden % 128 != 0:
        raise ValueError("packed MXFP8 rows require positive hidden size aligned to 128 elements")
    if type(extra_bf16_cols) is not int or extra_bf16_cols < 0 or extra_bf16_cols % 2 != 0:
        raise ValueError("extra_bf16_cols must be a non-negative even integer")
    raw_bytes = hidden + (hidden // 32) + extra_bf16_cols * 2
    aligned_bytes = ((raw_bytes + 63) // 64) * 64
    return aligned_bytes // 2


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit
def _pack_mxfp8_rows_kernel(
    A_VALUES,
    A_SCALES,
    OUT,
    H_I32: tl.constexpr,
    K_TILES: tl.constexpr,
    K_TILES_POW2: tl.constexpr,
    TOTAL_I32: tl.constexpr,
):
    """Pack [rows, hidden] FP8 values and [rows, hidden//32] UE8M0 scales into a 64B-aligned BF16 buffer."""
    row = tl.program_id(0).to(tl.int64)
    out_row = OUT + row * TOTAL_I32
    val_row = A_VALUES + row * H_I32
    for off in tl.static_range(0, H_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < H_I32
        tl.store(out_row + idx, tl.load(val_row + idx, mask=mask), mask=mask)
    kt = tl.arange(0, K_TILES_POW2)
    kt_mask = kt < K_TILES
    tl.store(out_row + H_I32 + kt, tl.load(A_SCALES + row * K_TILES + kt, mask=kt_mask), mask=kt_mask)


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit
def _pack_mxfp8_extra_kernel(
    A_VALUES,
    A_SCALES,
    EXTRA,
    OUT,
    H_I32: tl.constexpr,
    K_TILES: tl.constexpr,
    K_TILES_POW2: tl.constexpr,
    EXTRA_I32: tl.constexpr,
    EXTRA_POW2: tl.constexpr,
    TOTAL_I32: tl.constexpr,
):
    """Pack FP8 values, UE8M0 scales, and extra BF16 columns into a 64B-aligned BF16 buffer."""
    row = tl.program_id(0).to(tl.int64)
    out_row = OUT + row * TOTAL_I32
    val_row = A_VALUES + row * H_I32
    for off in tl.static_range(0, H_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < H_I32
        tl.store(out_row + idx, tl.load(val_row + idx, mask=mask), mask=mask)
    kt = tl.arange(0, K_TILES_POW2)
    kt_mask = kt < K_TILES
    tl.store(out_row + H_I32 + kt, tl.load(A_SCALES + row * K_TILES + kt, mask=kt_mask), mask=kt_mask)
    ex = tl.arange(0, EXTRA_POW2)
    ex_mask = ex < EXTRA_I32
    tl.store(
        out_row + H_I32 + K_TILES + ex,
        tl.load(EXTRA + row * EXTRA_I32 + ex, mask=ex_mask),
        mask=ex_mask,
    )


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit
def _write_extra_into_packed_mxfp8_kernel(
    EXTRA,
    PACKED,
    EXTRA_OFF_I32: tl.constexpr,
    EXTRA_I32: tl.constexpr,
    EXTRA_POW2: tl.constexpr,
    TOTAL_I32: tl.constexpr,
):
    """Write extra BF16 columns into an already-MXFP8-populated packed row buffer."""
    row = tl.program_id(0).to(tl.int64)
    ex = tl.arange(0, EXTRA_POW2)
    ex_mask = ex < EXTRA_I32
    tl.store(
        PACKED + row * TOTAL_I32 + EXTRA_OFF_I32 + ex,
        tl.load(EXTRA + row * EXTRA_I32 + ex, mask=ex_mask),
        mask=ex_mask,
    )


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit
def _unpack_mxfp8_to_bases_kernel(
    PACKED,
    A_VALUES,
    SCALE_ROWS,
    SCALE_MMA,
    ROWS: tl.constexpr,
    H_I32: tl.constexpr,
    K_TILES: tl.constexpr,
    K_TILES_POW2: tl.constexpr,
    TOTAL_I32: tl.constexpr,
):
    """Unpack gathered MXFP8 rows into (a_values, scale_rows, swizzled scale_mma) in one pass."""
    row = tl.program_id(0).to(tl.int64)
    m_tile = row // 128
    rem = row - m_tile * 128
    m_q = rem // 32
    m_r = rem - m_q * 32
    kt = tl.arange(0, K_TILES_POW2).to(tl.int64)
    kt_mask = kt < K_TILES
    mma_idx = ((m_tile * K_TILES + kt) * 32 + m_r) * 4 + m_q

    if row < ROWS:
        in_row = PACKED + row * TOTAL_I32
        val_row = A_VALUES + row * H_I32
        for off in tl.static_range(0, H_I32, 256):
            idx = off + tl.arange(0, 256)
            mask = idx < H_I32
            tl.store(val_row + idx, tl.load(in_row + idx, mask=mask), mask=mask)
        sc_words = tl.load(in_row + H_I32 + kt, mask=kt_mask)
        tl.store(SCALE_ROWS + row * K_TILES + kt, sc_words, mask=kt_mask)
        tl.store(SCALE_MMA + mma_idx, sc_words, mask=kt_mask)
    else:
        tl.store(SCALE_MMA + mma_idx, tl.full((K_TILES_POW2,), 0x7F7F7F7F, dtype=tl.int32), mask=kt_mask)


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit
def _unpack_mxfp8_extra_to_bases_kernel(
    PACKED,
    A_VALUES,
    SCALE_ROWS,
    SCALE_MMA,
    EXTRA_OUT,
    EXTRA_COL_OFF_I32_PTR,
    ROWS: tl.constexpr,
    H_I32: tl.constexpr,
    K_TILES: tl.constexpr,
    K_TILES_POW2: tl.constexpr,
    EXTRA_SLICE_I32: tl.constexpr,
    EXTRA_SLICE_POW2: tl.constexpr,
    TOTAL_I32: tl.constexpr,
):
    """Unpack gathered MXFP8+extra rows into (a_values, scale_rows, swizzled scale_mma, extra_slice)."""
    row = tl.program_id(0).to(tl.int64)
    m_tile = row // 128
    rem = row - m_tile * 128
    m_q = rem // 32
    m_r = rem - m_q * 32
    kt = tl.arange(0, K_TILES_POW2).to(tl.int64)
    kt_mask = kt < K_TILES
    mma_idx = ((m_tile * K_TILES + kt) * 32 + m_r) * 4 + m_q

    if row < ROWS:
        in_row = PACKED + row * TOTAL_I32
        val_row = A_VALUES + row * H_I32
        for off in tl.static_range(0, H_I32, 256):
            idx = off + tl.arange(0, 256)
            mask = idx < H_I32
            tl.store(val_row + idx, tl.load(in_row + idx, mask=mask), mask=mask)
        sc_words = tl.load(in_row + H_I32 + kt, mask=kt_mask)
        tl.store(SCALE_ROWS + row * K_TILES + kt, sc_words, mask=kt_mask)
        tl.store(SCALE_MMA + mma_idx, sc_words, mask=kt_mask)
        col_off = tl.load(EXTRA_COL_OFF_I32_PTR).to(tl.int64)
        ex = tl.arange(0, EXTRA_SLICE_POW2).to(tl.int64)
        ex_mask = ex < EXTRA_SLICE_I32
        tl.store(
            EXTRA_OUT + row * EXTRA_SLICE_I32 + ex,
            tl.load(in_row + H_I32 + K_TILES + col_off + ex, mask=ex_mask),
            mask=ex_mask,
        )
    else:
        tl.store(SCALE_MMA + mma_idx, tl.full((K_TILES_POW2,), 0x7F7F7F7F, dtype=tl.int32), mask=kt_mask)


def pack_mxfp8_rows(
    a_values: torch.Tensor,
    a_scales: torch.Tensor,
    *,
    extra_bf16: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack [rows, hidden] FP8 values, [rows, hidden//32] UE8M0 scales, and optional BF16 extra into BF16."""
    if a_values.ndim != 2 or a_values.dtype is not torch.float8_e4m3fn or not a_values.is_contiguous():
        raise ValueError("pack_mxfp8_rows requires contiguous 2D float8_e4m3fn a_values")
    rows, hidden = a_values.shape
    if (
        a_scales.shape != (rows, hidden // 32)
        or a_scales.dtype is not torch.uint8
        or not a_scales.is_contiguous()
        or a_scales.device != a_values.device
    ):
        raise ValueError("pack_mxfp8_rows requires contiguous uint8 [rows, hidden//32] a_scales")
    extra_cols = 0
    if extra_bf16 is not None:
        if (
            extra_bf16.ndim != 2
            or extra_bf16.shape[0] != rows
            or extra_bf16.dtype is not torch.bfloat16
            or not extra_bf16.is_contiguous()
            or extra_bf16.device != a_values.device
        ):
            raise ValueError("pack_mxfp8_rows requires contiguous 2D BF16 extra_bf16 on the same device")
        extra_cols = int(extra_bf16.shape[1])
    total_bf16_cols = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols)
    if not a_values.is_cuda:
        total_bytes = total_bf16_cols * 2
        out_u8 = torch.zeros((rows, total_bytes), dtype=torch.uint8, device=a_values.device)
        out_u8[:, :hidden].copy_(a_values.view(torch.uint8))
        sc_end = hidden + hidden // 32
        out_u8[:, hidden:sc_end].copy_(a_scales)
        if extra_bf16 is not None:
            ex_bytes = extra_cols * 2
            out_u8[:, sc_end : sc_end + ex_bytes].copy_(extra_bf16.view(torch.uint8))
        return out_u8.view(torch.bfloat16)

    h_i32 = hidden // 4
    k_tiles = hidden // 128
    total_i32 = total_bf16_cols // 2
    out = torch.empty((rows, total_bf16_cols), dtype=torch.bfloat16, device=a_values.device)
    if extra_bf16 is not None:
        ex_i32 = extra_cols // 2
        torch.library.wrap_triton(_pack_mxfp8_extra_kernel)[(rows,)](
            a_values.view(torch.int32),
            a_scales.view(torch.int32),
            extra_bf16.view(torch.int32),
            out.view(torch.int32),
            h_i32,
            k_tiles,
            triton.next_power_of_2(k_tiles),
            ex_i32,
            triton.next_power_of_2(ex_i32),
            total_i32,
        )
    else:
        torch.library.wrap_triton(_pack_mxfp8_rows_kernel)[(rows,)](
            a_values.view(torch.int32),
            a_scales.view(torch.int32),
            out.view(torch.int32),
            h_i32,
            k_tiles,
            triton.next_power_of_2(k_tiles),
            total_i32,
        )
    return out


def write_extra_into_packed_mxfp8(
    packed: torch.Tensor,
    extra_bf16: torch.Tensor,
    *,
    hidden: int,
) -> torch.Tensor:
    """Write [rows, extra_cols] BF16 into an already-MXFP8-populated packed buffer (in-place)."""
    rows = packed.shape[0]
    extra_cols = int(extra_bf16.shape[1])
    total_bf16_cols = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols)
    if packed.shape != (rows, total_bf16_cols) or packed.dtype is not torch.bfloat16 or not packed.is_contiguous():
        raise ValueError(f"packed buffer must be contiguous BF16 [{rows}, {total_bf16_cols}]")
    if (
        extra_bf16.shape != (rows, extra_cols)
        or extra_bf16.dtype is not torch.bfloat16
        or not extra_bf16.is_contiguous()
    ):
        raise ValueError("extra_bf16 must be contiguous BF16 [rows, extra_cols]")
    if not packed.is_cuda:
        sc_end = hidden + hidden // 32
        packed.view(torch.uint8)[:, sc_end : sc_end + extra_cols * 2].copy_(extra_bf16.view(torch.uint8))
        return packed
    ex_off_i32 = hidden // 4 + hidden // 128
    ex_i32 = extra_cols // 2
    torch.library.wrap_triton(_write_extra_into_packed_mxfp8_kernel)[(rows,)](
        extra_bf16.view(torch.int32),
        packed.view(torch.int32),
        ex_off_i32,
        ex_i32,
        triton.next_power_of_2(ex_i32),
        total_bf16_cols // 2,
    )
    return packed


def unpack_mxfp8_to_encoded_bases(
    packed: torch.Tensor,
    *,
    hidden: int,
    extra_bf16_cols: int = 0,
    extra_slice_cols: int = 0,
    extra_col_offset_i32: torch.Tensor | None = None,
):
    """Unpack gathered MXFP8(+extra) rows into (a_values, scale_rows, scale_mma)[, extra_slice]."""
    total_bf16_cols = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_bf16_cols)
    if (
        packed.ndim != 2
        or packed.shape[1] != total_bf16_cols
        or packed.dtype is not torch.bfloat16
        or not packed.is_contiguous()
    ):
        raise ValueError(f"unpack_mxfp8_to_encoded_bases requires contiguous BF16 [rows, {total_bf16_cols}]")
    rows = int(packed.shape[0])
    padded_rows = ((rows + 127) // 128) * 128
    m_tiles = padded_rows // 128
    k_tiles = hidden // 128
    has_extra = extra_slice_cols > 0
    if has_extra:
        if extra_slice_cols % 2 != 0 or extra_slice_cols > extra_bf16_cols:
            raise ValueError("extra_slice_cols must be even and <= extra_bf16_cols")
        if (
            extra_col_offset_i32 is None
            or extra_col_offset_i32.device != packed.device
            or extra_col_offset_i32.dtype is not torch.int32
            or extra_col_offset_i32.numel() != 1
        ):
            raise ValueError(
                "extra_col_offset_i32 must be a 1-element int32 tensor on packed.device when extra_slice_cols > 0"
            )

    if not packed.is_cuda:
        from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma

        u8 = packed.view(torch.uint8)
        a_values = u8[:, :hidden].contiguous().view(torch.float8_e4m3fn)
        sc_end = hidden + hidden // 32
        a_scales = u8[:, hidden:sc_end].contiguous()
        scale_rows = a_scales.view(1, rows, hidden // 32)
        scale_mma = pack_mxfp8_scale_mma(a_scales, hidden)
        bases = (a_values, scale_rows, scale_mma)
        if not has_extra:
            return bases
        off_bf16 = int(extra_col_offset_i32.item()) * 2
        ex_u8 = u8[:, sc_end + off_bf16 * 2 : sc_end + (off_bf16 + extra_slice_cols) * 2].contiguous()
        return bases, ex_u8.view(torch.bfloat16)

    dev = packed.device
    a_values = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=dev)
    scale_rows = torch.empty((1, rows, hidden // 32), dtype=torch.uint8, device=dev)
    scale_mma = torch.empty((1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
    h_i32 = hidden // 4
    total_i32 = total_bf16_cols // 2
    kt_pow2 = triton.next_power_of_2(k_tiles)
    if has_extra:
        ex_slice_i32 = extra_slice_cols // 2
        extra_out = torch.empty((rows, extra_slice_cols), dtype=torch.bfloat16, device=dev)
        torch.library.wrap_triton(_unpack_mxfp8_extra_to_bases_kernel)[(padded_rows,)](
            packed.view(torch.int32),
            a_values.view(torch.int32),
            scale_rows.view(torch.int32),
            scale_mma.view(torch.int32),
            extra_out.view(torch.int32),
            extra_col_offset_i32,
            rows,
            h_i32,
            k_tiles,
            kt_pow2,
            ex_slice_i32,
            triton.next_power_of_2(ex_slice_i32),
            total_i32,
        )
        return (a_values, scale_rows, scale_mma), extra_out

    torch.library.wrap_triton(_unpack_mxfp8_to_bases_kernel)[(padded_rows,)](
        packed.view(torch.int32),
        a_values.view(torch.int32),
        scale_rows.view(torch.int32),
        scale_mma.view(torch.int32),
        rows,
        h_i32,
        k_tiles,
        kt_pow2,
        total_i32,
    )
    return (a_values, scale_rows, scale_mma)


def warmup_mxfp8_pack(
    rows_sh: int,
    rows_full: int,
    *,
    hidden: int,
    extra_bf16_cols: int = 0,
    extra_slice_cols: int = 0,
    device: torch.device,
) -> None:
    """Pre-warm MXFP8 pack/unpack Triton kernels before CUDA graph capture."""
    from ignition.preparation.triton import warmup_triton

    total_bf16_cols = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_bf16_cols)
    h_i32 = hidden // 4
    k_tiles = hidden // 128
    kt_pow2 = triton.next_power_of_2(k_tiles)
    total_i32 = total_bf16_cols // 2
    padded_full = ((rows_full + 127) // 128) * 128
    m_tiles = padded_full // 128

    a_val_sh = torch.empty((rows_sh, h_i32), dtype=torch.int32, device=device)
    a_sc_sh = torch.empty((rows_sh, k_tiles), dtype=torch.int32, device=device)
    packed_sh = torch.empty((rows_sh, total_i32), dtype=torch.int32, device=device)
    if extra_bf16_cols > 0:
        ex_i32 = extra_bf16_cols // 2
        ex_pow2 = triton.next_power_of_2(ex_i32)
        ex_sh = torch.empty((rows_sh, ex_i32), dtype=torch.int32, device=device)
        warmup_triton(
            _pack_mxfp8_extra_kernel.fn,
            (a_val_sh, a_sc_sh, ex_sh, packed_sh),
            (rows_sh,),
            H_I32=h_i32,
            K_TILES=k_tiles,
            K_TILES_POW2=kt_pow2,
            EXTRA_I32=ex_i32,
            EXTRA_POW2=ex_pow2,
            TOTAL_I32=total_i32,
            num_warps=4,
        )
        warmup_triton(
            _write_extra_into_packed_mxfp8_kernel.fn,
            (ex_sh, packed_sh),
            (rows_sh,),
            EXTRA_OFF_I32=h_i32 + k_tiles,
            EXTRA_I32=ex_i32,
            EXTRA_POW2=ex_pow2,
            TOTAL_I32=total_i32,
            num_warps=4,
        )
    else:
        warmup_triton(
            _pack_mxfp8_rows_kernel.fn,
            (a_val_sh, a_sc_sh, packed_sh),
            (rows_sh,),
            H_I32=h_i32,
            K_TILES=k_tiles,
            K_TILES_POW2=kt_pow2,
            TOTAL_I32=total_i32,
            num_warps=4,
        )

    packed_full = torch.empty((rows_full, total_i32), dtype=torch.int32, device=device)
    a_val_full = torch.empty((rows_full, h_i32), dtype=torch.int32, device=device)
    sc_rows_full = torch.empty((rows_full, k_tiles), dtype=torch.int32, device=device)
    sc_mma_full = torch.empty((m_tiles, k_tiles, 32, 4), dtype=torch.int32, device=device)
    if extra_slice_cols > 0:
        ex_slice_i32 = extra_slice_cols // 2
        ex_out = torch.empty((rows_full, ex_slice_i32), dtype=torch.int32, device=device)
        off_ptr = torch.zeros((1,), dtype=torch.int32, device=device)
        warmup_triton(
            _unpack_mxfp8_extra_to_bases_kernel.fn,
            (packed_full, a_val_full, sc_rows_full, sc_mma_full, ex_out, off_ptr),
            (padded_full,),
            ROWS=rows_full,
            H_I32=h_i32,
            K_TILES=k_tiles,
            K_TILES_POW2=kt_pow2,
            EXTRA_SLICE_I32=ex_slice_i32,
            EXTRA_SLICE_POW2=triton.next_power_of_2(ex_slice_i32),
            TOTAL_I32=total_i32,
            num_warps=4,
        )
    else:
        warmup_triton(
            _unpack_mxfp8_to_bases_kernel.fn,
            (packed_full, a_val_full, sc_rows_full, sc_mma_full),
            (padded_full,),
            ROWS=rows_full,
            H_I32=h_i32,
            K_TILES=k_tiles,
            K_TILES_POW2=kt_pow2,
            TOTAL_I32=total_i32,
            num_warps=4,
        )


def packed_a4_route_columns(hidden: int, top_k: int) -> int:
    """Return 64B-aligned BF16 column count for [x_q | x_sf | ids | weights] (A4 terms == 1).

    For Qwen3.8 (hidden=2560, top_k=10):
      x_q      = 1280 B (320 int32)
      x_sf     =  160 B ( 40 int32)
      ids      =   40 B ( 10 int32)
      weights  =   40 B ( 10 int32)
      total    = 1520 B -> 64B-aligned 1536 B = 768 BF16 columns (384 int32).
    """
    if type(hidden) is not int or hidden <= 0 or hidden % 64 != 0:
        raise ValueError("packed A4 route rows require positive hidden size divisible by 64")
    if type(top_k) is not int or top_k <= 0 or (top_k * 8) % PACKED_ROW_ALIGN_BYTES != 0:
        raise ValueError("packed A4 route rows require positive even top_k aligned to 16 bytes")
    raw_bytes = (hidden // 2) + (hidden // 16) + 8 * top_k
    align_bytes = PACKED_GATE_ALIGN_BF16 * 2
    padded_bytes = ((raw_bytes + align_bytes - 1) // align_bytes) * align_bytes
    return padded_bytes // 2


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit
def _pack_a4_routes_kernel(
    X_Q,
    X_SF,
    IDS,
    WEIGHTS,
    OUT,
    Q_I32: tl.constexpr,
    Q_POW2: tl.constexpr,
    SF_I32: tl.constexpr,
    SF_POW2: tl.constexpr,
    K: tl.constexpr,
    K_POW2: tl.constexpr,
    TOTAL_I32: tl.constexpr,
):
    """Pack row-local A4 x_q, x_sf, INT32 expert IDs, and FP32 route weights into one row."""
    row = tl.program_id(0).to(tl.int64)
    out_row = OUT + row * TOTAL_I32
    q_idx = tl.arange(0, Q_POW2)
    q_mask = q_idx < Q_I32
    tl.store(
        out_row + q_idx,
        tl.load(X_Q + row * Q_I32 + q_idx, mask=q_mask, eviction_policy="evict_first"),
        mask=q_mask,
        eviction_policy="evict_first",
    )
    sf_idx = tl.arange(0, SF_POW2)
    sf_mask = sf_idx < SF_I32
    tl.store(
        out_row + Q_I32 + sf_idx,
        tl.load(X_SF + row * SF_I32 + sf_idx, mask=sf_mask, eviction_policy="evict_first"),
        mask=sf_mask,
        eviction_policy="evict_first",
    )
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(
        out_row + Q_I32 + SF_I32 + k_idx,
        tl.load(IDS + row * K + k_idx, mask=k_mask, eviction_policy="evict_first"),
        mask=k_mask,
        eviction_policy="evict_first",
    )
    tl.store(
        out_row + Q_I32 + SF_I32 + K + k_idx,
        tl.load(WEIGHTS + row * K + k_idx, mask=k_mask, eviction_policy="evict_first"),
        mask=k_mask,
        eviction_policy="evict_first",
    )


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit
def _unpack_a4_routes_kernel(
    PACKED,
    X_Q,
    X_SF,
    IDS,
    WEIGHTS,
    Q_I32: tl.constexpr,
    Q_POW2: tl.constexpr,
    SF_I32: tl.constexpr,
    SF_POW2: tl.constexpr,
    K: tl.constexpr,
    K_POW2: tl.constexpr,
    TOTAL_I32: tl.constexpr,
):
    """Unpack gathered A4+route rows into contiguous x_q, x_sf, expert IDs, and route weights."""
    row = tl.program_id(0).to(tl.int64)
    in_row = PACKED + row * TOTAL_I32
    q_idx = tl.arange(0, Q_POW2)
    q_mask = q_idx < Q_I32
    tl.store(
        X_Q + row * Q_I32 + q_idx,
        tl.load(in_row + q_idx, mask=q_mask, eviction_policy="evict_first"),
        mask=q_mask,
    )
    sf_idx = tl.arange(0, SF_POW2)
    sf_mask = sf_idx < SF_I32
    tl.store(
        X_SF + row * SF_I32 + sf_idx,
        tl.load(in_row + Q_I32 + sf_idx, mask=sf_mask, eviction_policy="evict_first"),
        mask=sf_mask,
    )
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(
        IDS + row * K + k_idx,
        tl.load(in_row + Q_I32 + SF_I32 + k_idx, mask=k_mask, eviction_policy="evict_first"),
        mask=k_mask,
    )
    tl.store(
        WEIGHTS + row * K + k_idx,
        tl.load(in_row + Q_I32 + SF_I32 + K + k_idx, mask=k_mask, eviction_policy="evict_first"),
        mask=k_mask,
    )


def pack_a4_routes(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
) -> torch.Tensor:
    """Pack [rows, K//8] x_q, [rows, K//64] x_sf, INT32 ids, and FP32 weights into contiguous BF16."""
    if x_q.ndim != 2 or x_q.dtype is not torch.int32 or not x_q.is_contiguous():
        raise ValueError("pack_a4_routes requires contiguous 2D int32 x_q")
    rows, q_i32 = int(x_q.shape[0]), int(x_q.shape[1])
    hidden = q_i32 * 8
    sf_i32 = hidden // 64
    if (
        x_sf.shape != (rows, sf_i32)
        or x_sf.dtype is not torch.int32
        or not x_sf.is_contiguous()
        or x_sf.device != x_q.device
    ):
        raise ValueError(f"pack_a4_routes requires contiguous int32 [{rows}, {sf_i32}] x_sf")
    if (
        route_ids.ndim != 2
        or route_ids.shape[0] != rows
        or route_ids.dtype is not torch.int32
        or not route_ids.is_contiguous()
        or route_ids.device != x_q.device
    ):
        raise ValueError("pack_a4_routes requires contiguous int32 [rows, top_k] route_ids")
    top_k = int(route_ids.shape[1])
    if (
        route_weights.shape != (rows, top_k)
        or route_weights.dtype is not torch.float32
        or not route_weights.is_contiguous()
        or route_weights.device != x_q.device
    ):
        raise ValueError("pack_a4_routes requires contiguous float32 [rows, top_k] route_weights")
    total_bf16_cols = packed_a4_route_columns(hidden, top_k)
    total_i32 = total_bf16_cols // 2
    if not x_q.is_cuda:
        out_i32 = torch.zeros((rows, total_i32), dtype=torch.int32, device=x_q.device)
        out_i32[:, :q_i32].copy_(x_q)
        out_i32[:, q_i32 : q_i32 + sf_i32].copy_(x_sf)
        out_i32[:, q_i32 + sf_i32 : q_i32 + sf_i32 + top_k].copy_(route_ids)
        out_i32[:, q_i32 + sf_i32 + top_k : q_i32 + sf_i32 + 2 * top_k].copy_(route_weights.view(torch.int32))
        return out_i32.view(torch.bfloat16)

    out = torch.empty((rows, total_bf16_cols), dtype=torch.bfloat16, device=x_q.device)
    torch.library.wrap_triton(_pack_a4_routes_kernel)[(rows,)](
        x_q,
        x_sf,
        route_ids,
        route_weights.view(torch.int32),
        out.view(torch.int32),
        q_i32,
        triton.next_power_of_2(q_i32),
        sf_i32,
        triton.next_power_of_2(sf_i32),
        top_k,
        triton.next_power_of_2(top_k),
        total_i32,
    )
    return out


def unpack_a4_routes(
    packed: torch.Tensor,
    *,
    hidden: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack gathered [rows, total_bf16_cols] BF16 rows into (x_q, x_sf, route_ids, route_weights)."""
    total_bf16_cols = packed_a4_route_columns(hidden, top_k)
    if (
        packed.ndim != 2
        or packed.shape[1] != total_bf16_cols
        or packed.dtype is not torch.bfloat16
        or not packed.is_contiguous()
    ):
        raise ValueError(f"unpack_a4_routes requires contiguous BF16 [rows, {total_bf16_cols}]")
    rows = int(packed.shape[0])
    q_i32 = hidden // 8
    sf_i32 = hidden // 64
    total_i32 = total_bf16_cols // 2
    if not packed.is_cuda:
        in_i32 = packed.view(torch.int32)
        x_q = in_i32[:, :q_i32].contiguous()
        x_sf = in_i32[:, q_i32 : q_i32 + sf_i32].contiguous()
        ids = in_i32[:, q_i32 + sf_i32 : q_i32 + sf_i32 + top_k].contiguous()
        wts = in_i32[:, q_i32 + sf_i32 + top_k : q_i32 + sf_i32 + 2 * top_k].contiguous().view(torch.float32)
        return x_q, x_sf, ids, wts

    x_q = torch.empty((rows, q_i32), dtype=torch.int32, device=packed.device)
    x_sf = torch.empty((rows, sf_i32), dtype=torch.int32, device=packed.device)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=packed.device)
    wts = torch.empty((rows, top_k), dtype=torch.float32, device=packed.device)
    torch.library.wrap_triton(_unpack_a4_routes_kernel)[(rows,)](
        packed.view(torch.int32),
        x_q,
        x_sf,
        ids,
        wts.view(torch.int32),
        q_i32,
        triton.next_power_of_2(q_i32),
        sf_i32,
        triton.next_power_of_2(sf_i32),
        top_k,
        triton.next_power_of_2(top_k),
        total_i32,
    )
    return x_q, x_sf, ids, wts


def warmup_a4_route_pack(
    rows_sh: int,
    rows_full: int,
    *,
    hidden: int,
    top_k: int,
    device: torch.device,
) -> None:
    """Pre-warm A4 route pack/unpack Triton kernels before CUDA graph capture."""
    from ignition.preparation.triton import warmup_triton

    total_bf16_cols = packed_a4_route_columns(hidden, top_k)
    q_i32 = hidden // 8
    sf_i32 = hidden // 64
    total_i32 = total_bf16_cols // 2
    q_pow2 = triton.next_power_of_2(q_i32)
    sf_pow2 = triton.next_power_of_2(sf_i32)
    k_pow2 = triton.next_power_of_2(top_k)

    xq_sh = torch.empty((rows_sh, q_i32), dtype=torch.int32, device=device)
    xsf_sh = torch.empty((rows_sh, sf_i32), dtype=torch.int32, device=device)
    ids_sh = torch.empty((rows_sh, top_k), dtype=torch.int32, device=device)
    wts_sh = torch.empty((rows_sh, top_k), dtype=torch.int32, device=device)
    packed_sh = torch.empty((rows_sh, total_i32), dtype=torch.int32, device=device)
    warmup_triton(
        _pack_a4_routes_kernel.fn,
        (xq_sh, xsf_sh, ids_sh, wts_sh, packed_sh),
        (rows_sh,),
        Q_I32=q_i32,
        Q_POW2=q_pow2,
        SF_I32=sf_i32,
        SF_POW2=sf_pow2,
        K=top_k,
        K_POW2=k_pow2,
        TOTAL_I32=total_i32,
        num_warps=4,
    )

    packed_full = torch.empty((rows_full, total_i32), dtype=torch.int32, device=device)
    xq_full = torch.empty((rows_full, q_i32), dtype=torch.int32, device=device)
    xsf_full = torch.empty((rows_full, sf_i32), dtype=torch.int32, device=device)
    ids_full = torch.empty((rows_full, top_k), dtype=torch.int32, device=device)
    wts_full = torch.empty((rows_full, top_k), dtype=torch.int32, device=device)
    warmup_triton(
        _unpack_a4_routes_kernel.fn,
        (packed_full, xq_full, xsf_full, ids_full, wts_full),
        (rows_full,),
        Q_I32=q_i32,
        Q_POW2=q_pow2,
        SF_I32=sf_i32,
        SF_POW2=sf_pow2,
        K=top_k,
        K_POW2=k_pow2,
        TOTAL_I32=total_i32,
        num_warps=4,
    )
