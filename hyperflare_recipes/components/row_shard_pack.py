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


def packed_bf16_route_columns(hidden: int, top_k: int) -> int:
    """Return the BF16 column count for one packed [hidden, route_ids, route_weights] row."""
    if type(hidden) is not int or hidden <= 0 or (hidden * 2) % PACKED_ROW_ALIGN_BYTES:
        raise ValueError("packed BF16 rows require positive hidden size aligned to 8 elements (16 bytes)")
    if type(top_k) is not int or top_k <= 0 or (top_k * 8) % PACKED_ROW_ALIGN_BYTES:
        raise ValueError("packed route records require positive even top_k aligned to 16 bytes")
    return hidden + 4 * top_k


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


def pack_bf16_routes(
    hidden: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
) -> torch.Tensor:
    """Pack [rows, hidden] BF16 activations with [rows, top_k] INT32 IDs and FP32 weights.

    Every bit of the BF16 activations, INT32 expert IDs, and FP32 route weights is
    preserved without arithmetic so one shard gather transports both operands.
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
    total_bf16_cols = packed_bf16_route_columns(width, top_k)
    if not hidden.is_cuda:
        return torch.cat(
            (hidden, route_ids.view(torch.bfloat16), route_weights.view(torch.bfloat16)),
            dim=1,
        )
    h_i32 = width // 2
    total_i32 = total_bf16_cols // 2
    out = torch.empty((rows, total_bf16_cols), dtype=torch.bfloat16, device=hidden.device)
    torch.library.wrap_triton(_pack_bf16_routes_kernel)[(rows,)](
        hidden.view(torch.int32),
        route_ids,
        route_weights.view(torch.int32),
        out.view(torch.int32),
        h_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return out


def unpack_bf16_routes(
    packed: torch.Tensor,
    *,
    hidden: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack [rows, hidden + 4 * top_k] BF16 rows into activations, INT32 IDs, and FP32 weights."""
    total_bf16_cols = packed_bf16_route_columns(hidden, top_k)
    if (packed.ndim != 2 or packed.shape[1] != total_bf16_cols
            or packed.dtype is not torch.bfloat16 or not packed.is_contiguous()):
        raise ValueError(f"unpack_bf16_routes requires contiguous BF16 [rows, {total_bf16_cols}]")
    rows = packed.shape[0]
    if not packed.is_cuda:
        acts = packed[:, :hidden].contiguous()
        route_words = packed[:, hidden:].contiguous().view(torch.int32)
        ids = route_words[:, :top_k].contiguous()
        weights = route_words[:, top_k:].contiguous().view(torch.float32)
        return acts, ids, weights
    h_i32 = hidden // 2
    total_i32 = total_bf16_cols // 2
    dev = packed.device
    acts = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
    weights = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    torch.library.wrap_triton(_unpack_bf16_routes_kernel)[(rows,)](
        packed.view(torch.int32),
        acts.view(torch.int32),
        ids,
        weights.view(torch.int32),
        h_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return acts, ids, weights
