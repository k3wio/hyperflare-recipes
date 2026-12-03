# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA tests for row-sharded BF16 activation and MoE route packing."""

from __future__ import annotations

import os
import pytest
import torch

from hyperflare_recipes.components.row_shard_pack import (
    pack_a4_routes,
    pack_bf16_routes,
    pack_mxfp8_rows,
    packed_a4_route_columns,
    packed_bf16_route_columns,
    packed_mxfp8_columns,
    unpack_a4_routes,
    unpack_bf16_routes,
    unpack_mxfp8_to_encoded_bases,
    write_extra_into_packed_mxfp8,
)


def test_packed_bf16_route_columns_validation():
    assert packed_bf16_route_columns(2560, 10) == 2600
    assert packed_bf16_route_columns(2560, 10, include_shared_gate=True) == 2624
    assert packed_bf16_route_columns(128, 2) == 136
    for hidden, top_k in ((0, 10), (-16, 10), (2564, 10), (2560, 0), (2560, 1), (2560, 9)):
        with pytest.raises(ValueError):
            packed_bf16_route_columns(hidden, top_k)


def test_pack_unpack_bf16_routes_and_shared_gate_cpu_bit_exact():
    gen = torch.Generator(device="cpu").manual_seed(99)
    rows, hidden, top_k = 32, 2560, 10
    acts = (torch.randn((rows, hidden), generator=gen) * 0.5).bfloat16()
    ids = torch.randint(0, 512, (rows, top_k), generator=gen, dtype=torch.int32)
    weights = torch.randn((rows, top_k), generator=gen, dtype=torch.float32)
    gate = (torch.randn((rows, 1), generator=gen) * 2.0).bfloat16()
    gate[0, 0] = -0.0

    packed = pack_bf16_routes(acts, ids, weights, gate)
    assert packed.shape == (rows, 2624)
    assert packed.dtype is torch.bfloat16
    assert packed.is_contiguous()

    gathered = torch.cat((packed[:16], packed[16:]), dim=0)
    out_acts, out_ids, out_weights, out_gate = unpack_bf16_routes(
        gathered, hidden=hidden, top_k=top_k, has_shared_gate=True
    )

    assert torch.equal(out_acts.view(torch.uint16), acts.view(torch.uint16))
    assert torch.equal(out_ids, ids)
    assert torch.equal(out_weights.view(torch.int32), weights.view(torch.int32))
    assert torch.equal(out_gate.view(torch.uint16), gate.view(torch.uint16))


def test_pack_unpack_bf16_routes_cpu_bit_exact():
    gen = torch.Generator(device="cpu").manual_seed(42)
    rows, hidden, top_k = 32, 2560, 10
    acts = (torch.randn((rows, hidden), generator=gen) * 0.5).bfloat16()
    ids = torch.randint(0, 512, (rows, top_k), generator=gen, dtype=torch.int32)
    ids[-1].fill_(-1)  # inactive sentinel bits preserved
    weights = torch.randn((rows, top_k), generator=gen, dtype=torch.float32)

    packed = pack_bf16_routes(acts, ids, weights)
    assert packed.shape == (rows, 2600)
    assert packed.dtype is torch.bfloat16
    assert packed.is_contiguous()

    # Simulate TP2 gather by concatenating two rank shards along dim 0.
    gathered = torch.cat((packed[:16], packed[16:]), dim=0)
    out_acts, out_ids, out_weights = unpack_bf16_routes(gathered, hidden=hidden, top_k=top_k)

    assert torch.equal(out_acts.view(torch.uint16), acts.view(torch.uint16))
    assert torch.equal(out_ids, ids)
    assert torch.equal(out_weights.view(torch.int32), weights.view(torch.int32))


def test_pack_unpack_bf16_routes_input_guards():
    acts = torch.zeros((4, 2560), dtype=torch.bfloat16)
    ids = torch.zeros((4, 10), dtype=torch.int32)
    weights = torch.zeros((4, 10), dtype=torch.float32)
    with pytest.raises(ValueError):
        pack_bf16_routes(acts.float(), ids, weights)
    with pytest.raises(ValueError):
        pack_bf16_routes(acts, ids.long(), weights)
    with pytest.raises(ValueError):
        pack_bf16_routes(acts, ids, weights.bfloat16())
    with pytest.raises(ValueError):
        pack_bf16_routes(acts, ids[:2], weights[:2])
    with pytest.raises(ValueError):
        unpack_bf16_routes(torch.zeros((4, 2592), dtype=torch.bfloat16), hidden=2560, top_k=10)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
def test_pack_unpack_bf16_routes_cuda_bit_exact():
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device="cpu").manual_seed(123)
    rows, hidden, top_k = 1024, 2560, 10
    acts = (torch.randn((rows, hidden), generator=gen) * 1.5).bfloat16().to(dev)
    ids = torch.randint(0, 512, (rows, top_k), generator=gen, dtype=torch.int32).to(dev)
    ids[0, 0] = -1
    weights = torch.randn((rows, top_k), generator=gen, dtype=torch.float32).to(dev)
    weights[0, 0] = -0.0

    packed = pack_bf16_routes(acts, ids, weights)
    assert packed.shape == (rows, 2600)
    assert packed.dtype is torch.bfloat16
    out_acts, out_ids, out_weights = unpack_bf16_routes(packed, hidden=hidden, top_k=top_k)

    assert torch.equal(out_acts.view(torch.uint16), acts.view(torch.uint16))
    assert torch.equal(out_ids, ids)
    assert torch.equal(out_weights.view(torch.int32), weights.view(torch.int32))


def test_packed_mxfp8_columns_validation():
    assert packed_mxfp8_columns(2560) == 1344
    assert packed_mxfp8_columns(2560, extra_bf16_cols=96) == 1440
    assert packed_mxfp8_columns(128) == 96
    for hidden, extra in ((0, 0), (64, 0), (2560, -2), (2560, 3)):
        with pytest.raises(ValueError):
            packed_mxfp8_columns(hidden, extra_bf16_cols=extra)


@pytest.mark.parametrize("rows", [128, 130, 256])
def test_pack_unpack_mxfp8_and_extra_cpu_bit_exact(rows):
    from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma

    gen = torch.Generator(device="cpu").manual_seed(77 + rows)
    hidden = 2560
    a_vals = (torch.randn((rows, hidden), generator=gen) * 3.0).to(torch.float8_e4m3fn)
    a_scales = torch.randint(100, 150, (rows, hidden // 32), generator=gen, dtype=torch.uint8)
    expected_mma = pack_mxfp8_scale_mma(a_scales, hidden)

    packed = pack_mxfp8_rows(a_vals, a_scales)
    assert packed.shape == (rows, 1344)
    assert packed.dtype is torch.bfloat16
    out_vals, out_sc_rows, out_sc_mma = unpack_mxfp8_to_encoded_bases(packed, hidden=hidden)
    assert torch.equal(out_vals.view(torch.uint8), a_vals.view(torch.uint8))
    assert torch.equal(out_sc_rows, a_scales.view(1, rows, hidden // 32))
    assert torch.equal(out_sc_mma, expected_mma)

    extra = (torch.randn((rows, 96), generator=gen) * 0.5).bfloat16()
    packed_ex = pack_mxfp8_rows(a_vals, a_scales, extra_bf16=extra)
    assert packed_ex.shape == (rows, 1440)
    packed_ip = torch.zeros_like(packed_ex)
    packed_ip.view(torch.uint8)[:, :hidden].copy_(a_vals.view(torch.uint8))
    packed_ip.view(torch.uint8)[:, hidden : hidden + hidden // 32].copy_(a_scales)
    write_extra_into_packed_mxfp8(packed_ip, extra, hidden=hidden)
    assert torch.equal(packed_ip.view(torch.uint16), packed_ex.view(torch.uint16))

    for rank in (0, 1):
        off = torch.tensor([rank * 24], dtype=torch.int32)
        (v, sr, sm), ba_slice = unpack_mxfp8_to_encoded_bases(
            packed_ex, hidden=hidden, extra_bf16_cols=96, extra_slice_cols=48, extra_col_offset_i32=off
        )
        assert torch.equal(v.view(torch.uint8), a_vals.view(torch.uint8))
        assert torch.equal(sr, a_scales.view(1, rows, hidden // 32))
        assert torch.equal(sm, expected_mma)
        assert torch.equal(ba_slice.view(torch.uint16), extra[:, rank * 48 : (rank + 1) * 48].view(torch.uint16))

    with pytest.raises(ValueError, match="extra_col_offset_i32"):
        unpack_mxfp8_to_encoded_bases(
            packed_ex,
            hidden=hidden,
            extra_bf16_cols=96,
            extra_slice_cols=48,
            extra_col_offset_i32=torch.tensor([0], dtype=torch.int64),
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
@pytest.mark.parametrize("rows", [130, 2048])
def test_pack_unpack_mxfp8_and_extra_cuda_bit_exact(rows):
    from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma

    dev = torch.device("cuda", 0)
    gen = torch.Generator(device="cpu").manual_seed(321 + rows)
    hidden = 2560
    a_vals = (torch.randn((rows, hidden), generator=gen) * 3.0).to(torch.float8_e4m3fn).to(dev)
    a_scales = torch.randint(100, 150, (rows, hidden // 32), generator=gen, dtype=torch.uint8).to(dev)
    expected_mma = pack_mxfp8_scale_mma(a_scales, hidden)

    packed = pack_mxfp8_rows(a_vals, a_scales)
    out_vals, out_sc_rows, out_sc_mma = unpack_mxfp8_to_encoded_bases(packed, hidden=hidden)
    assert torch.equal(out_vals.view(torch.uint8), a_vals.view(torch.uint8))
    assert torch.equal(out_sc_rows, a_scales.view(1, rows, hidden // 32))
    assert torch.equal(out_sc_mma, expected_mma)

    extra = (torch.randn((rows, 96), generator=gen) * 0.5).bfloat16().to(dev)
    packed_ex = pack_mxfp8_rows(a_vals, a_scales, extra_bf16=extra)
    for rank in (0, 1):
        off = torch.tensor([rank * 24], dtype=torch.int32, device=dev)
        (v, sr, sm), ba_slice = unpack_mxfp8_to_encoded_bases(
            packed_ex, hidden=hidden, extra_bf16_cols=96, extra_slice_cols=48, extra_col_offset_i32=off
        )
        assert torch.equal(v.view(torch.uint8), a_vals.view(torch.uint8))
        assert torch.equal(sr, a_scales.view(1, rows, hidden // 32))
        assert torch.equal(sm, expected_mma)
        assert torch.equal(ba_slice.view(torch.uint16), extra[:, rank * 48 : (rank + 1) * 48].view(torch.uint16))

    with pytest.raises(ValueError, match="extra_col_offset_i32"):
        unpack_mxfp8_to_encoded_bases(
            packed_ex,
            hidden=hidden,
            extra_bf16_cols=96,
            extra_slice_cols=48,
            extra_col_offset_i32=torch.tensor([0], dtype=torch.int64),
        )


def test_packed_a4_route_columns_validation():
    assert packed_a4_route_columns(2560, 10) == 768
    for hidden, top_k in ((0, 10), (32, 10), (2560, 0), (2560, 1), (2560, 9)):
        with pytest.raises(ValueError):
            packed_a4_route_columns(hidden, top_k)


def test_pack_unpack_a4_routes_cpu_bit_exact():
    gen = torch.Generator(device="cpu").manual_seed(777)
    rows, hidden, top_k = 37, 2560, 10
    x_q = torch.randint(-2**31, 2**31 - 1, (rows, hidden // 8), generator=gen, dtype=torch.int32)
    x_sf = torch.randint(-2**31, 2**31 - 1, (rows, hidden // 64), generator=gen, dtype=torch.int32)
    ids = torch.randint(0, 512, (rows, top_k), generator=gen, dtype=torch.int32)
    wts = torch.randn((rows, top_k), generator=gen, dtype=torch.float32)

    packed = pack_a4_routes(x_q, x_sf, ids, wts)
    assert packed.shape == (rows, 768)
    assert packed.dtype is torch.bfloat16
    out_q, out_sf, out_ids, out_wts = unpack_a4_routes(packed, hidden=hidden, top_k=top_k)
    assert torch.equal(out_q, x_q)
    assert torch.equal(out_sf, x_sf)
    assert torch.equal(out_ids, ids)
    assert torch.equal(out_wts.view(torch.int32), wts.view(torch.int32))


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
@pytest.mark.parametrize("rows", [130, 1024, 2048])
def test_pack_unpack_a4_routes_cuda_bit_exact(rows):
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device="cpu").manual_seed(888 + rows)
    hidden, top_k = 2560, 10
    x_q = torch.randint(-2**31, 2**31 - 1, (rows, hidden // 8), generator=gen, dtype=torch.int32).to(dev)
    x_sf = torch.randint(-2**31, 2**31 - 1, (rows, hidden // 64), generator=gen, dtype=torch.int32).to(dev)
    ids = torch.randint(0, 512, (rows, top_k), generator=gen, dtype=torch.int32).to(dev)
    wts = torch.randn((rows, top_k), generator=gen, dtype=torch.float32).to(dev)

    packed = pack_a4_routes(x_q, x_sf, ids, wts)
    assert packed.shape == (rows, 768)
    out_q, out_sf, out_ids, out_wts = unpack_a4_routes(packed, hidden=hidden, top_k=top_k)
    assert torch.equal(out_q, x_q)
    assert torch.equal(out_sf, x_sf)
    assert torch.equal(out_ids, ids)
    assert torch.equal(out_wts.view(torch.int32), wts.view(torch.int32))
