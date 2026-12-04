# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Triton pack/unpack kernels for row-sharded PCIe AllGather payloads."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_PACK_TRITON_CONFIG = triton.Config({}, num_warps=4)
_PACKED_ALIGN_BYTES = 64


def packed_mxfp8_columns(hidden: int, *, extra_bf16_cols: int = 0) -> int:
    """Return the 64B-aligned BF16 column count for one packed [fp8_vals, ue8m0_scales(, extra_bf16)] row."""
    if type(hidden) is not int or hidden <= 0 or hidden % 128 != 0:
        raise ValueError("packed MXFP8 rows require positive hidden size aligned to 128 elements")
    if type(extra_bf16_cols) is not int or extra_bf16_cols < 0 or extra_bf16_cols % 2 != 0:
        raise ValueError("extra_bf16_cols must be a non-negative even integer")
    raw_bytes = hidden + (hidden // 32) + extra_bf16_cols * 2
    aligned_bytes = ((raw_bytes + _PACKED_ALIGN_BYTES - 1) // _PACKED_ALIGN_BYTES) * _PACKED_ALIGN_BYTES
    return aligned_bytes // 2


@triton.autotune(configs=[_PACK_TRITON_CONFIG], key=[])
@triton.jit(do_not_specialize_on_alignment=["EXTRA"])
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
    out_row = PACKED + row * TOTAL_I32
    ex = tl.arange(0, EXTRA_POW2)
    ex_mask = ex < EXTRA_I32
    tl.store(
        out_row + EXTRA_OFF_I32 + ex,
        tl.load(EXTRA + row * EXTRA_I32 + ex, mask=ex_mask),
        mask=ex_mask,
    )
    if TOTAL_I32 > EXTRA_OFF_I32 + EXTRA_I32:
        pad = tl.arange(0, 16)
        pad_mask = pad < (TOTAL_I32 - (EXTRA_OFF_I32 + EXTRA_I32))
        tl.store(
            out_row + EXTRA_OFF_I32 + EXTRA_I32 + pad,
            tl.zeros((16,), dtype=tl.int32),
            mask=pad_mask,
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
@triton.jit(do_not_specialize_on_alignment=["EXTRA_OUT", "EXTRA_COL_OFF_I32_PTR"])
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


def write_extra_into_packed_mxfp8(
    packed: torch.Tensor,
    extra_bf16: torch.Tensor,
    *,
    hidden: int,
) -> torch.Tensor:
    """Write [rows, extra_cols] BF16 into an already-MXFP8-populated packed buffer (in-place)."""
    if packed.ndim != 2 or extra_bf16.ndim != 2:
        raise ValueError("write_extra_into_packed_mxfp8 requires 2D packed and extra_bf16 tensors")
    if extra_bf16.device != packed.device:
        raise ValueError("write_extra_into_packed_mxfp8 requires packed and extra_bf16 on the same device")
    rows = int(packed.shape[0])
    extra_cols = int(extra_bf16.shape[1])
    if extra_cols <= 0:
        raise ValueError("write_extra_into_packed_mxfp8 requires extra_cols > 0")
    total_bf16_cols = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols)
    if packed.shape != (rows, total_bf16_cols) or packed.dtype is not torch.bfloat16 or not packed.is_contiguous():
        raise ValueError(f"packed buffer must be contiguous BF16 [{rows}, {total_bf16_cols}]")
    if (
        extra_bf16.shape != (rows, extra_cols)
        or extra_bf16.dtype is not torch.bfloat16
        or not extra_bf16.is_contiguous()
    ):
        raise ValueError("extra_bf16 must be contiguous BF16 [rows, extra_cols]")
    if rows == 0:
        return packed
    if not packed.is_cuda:
        sc_end = hidden + hidden // 32
        ex_end = sc_end + extra_cols * 2
        packed_u8 = packed.view(torch.uint8)
        packed_u8[:, sc_end:ex_end].copy_(extra_bf16.view(torch.uint8))
        if ex_end < total_bf16_cols * 2:
            packed_u8[:, ex_end:].zero_()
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
        if has_extra:
            off_bf16 = int(extra_col_offset_i32.item()) * 2
            if not 0 <= off_bf16 <= extra_bf16_cols - extra_slice_cols:
                raise ValueError(
                    f"extra_col_offset_i32 out of bounds: offset {off_bf16} BF16 cols "
                    f"with slice {extra_slice_cols} exceeds extra_bf16_cols={extra_bf16_cols}"
                )
        if rows == 0:
            bases = (
                torch.empty((0, hidden), dtype=torch.float8_e4m3fn, device=packed.device),
                torch.empty((1, 0, hidden // 32), dtype=torch.uint8, device=packed.device),
                torch.empty((1, 0, k_tiles, 32, 4, 4), dtype=torch.uint8, device=packed.device),
            )
            if not has_extra:
                return bases
            return bases, torch.empty((0, extra_slice_cols), dtype=torch.bfloat16, device=packed.device)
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
        ex_u8 = u8[:, sc_end + off_bf16 * 2 : sc_end + (off_bf16 + extra_slice_cols) * 2].contiguous()
        return bases, ex_u8.view(torch.bfloat16)

    dev = packed.device
    a_values = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=dev)
    scale_rows = torch.empty((1, rows, hidden // 32), dtype=torch.uint8, device=dev)
    scale_mma = torch.empty((1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8, device=dev)
    if rows == 0:
        if has_extra:
            return (a_values, scale_rows, scale_mma), torch.empty((0, extra_slice_cols), dtype=torch.bfloat16, device=dev)
        return (a_values, scale_rows, scale_mma)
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
    """Pre-warm MXFP8 extra-write and unpack Triton kernels before CUDA graph capture."""
    from ignition.preparation.triton import warmup_triton

    total_bf16_cols = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_bf16_cols)
    h_i32 = hidden // 4
    k_tiles = hidden // 128
    kt_pow2 = triton.next_power_of_2(k_tiles)
    total_i32 = total_bf16_cols // 2
    padded_full = ((rows_full + 127) // 128) * 128
    m_tiles = padded_full // 128

    if extra_bf16_cols > 0:
        ex_i32 = extra_bf16_cols // 2
        ex_pow2 = triton.next_power_of_2(ex_i32)
        ex_sh = torch.empty((rows_sh, ex_i32), dtype=torch.int32, device=device)
        packed_sh = torch.empty((rows_sh, total_i32), dtype=torch.int32, device=device)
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

