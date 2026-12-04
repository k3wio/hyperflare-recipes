# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA tests for row-sharded MXFP8 attention and A4 MoE route AllGather packing."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.row_shard_pack import (
    packed_mxfp8_columns,
    unpack_mxfp8_to_encoded_bases,
    write_extra_into_packed_mxfp8,
)


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    return torch.device("cuda", 0)


def _require_sm120() -> torch.device:
    dev = _require_cuda()
    if torch.cuda.get_device_capability(dev) != (12, 0):
        pytest.skip("requires SM120 (compute capability 12.0)")
    return dev


def _populate_packed_mxfp8(
    a_vals: torch.Tensor,
    a_scales: torch.Tensor,
    *,
    extra_cols: int = 0,
    fill_byte: int = 0,
) -> torch.Tensor:
    """Build a 64B-aligned packed MXFP8 buffer matching _hc_gate_bptr_4acc_mxfp8_packed output."""
    rows, hidden = a_vals.shape
    total_cols = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols)
    packed_u8 = torch.full((rows, total_cols * 2), fill_byte, dtype=torch.uint8, device=a_vals.device)
    packed_u8[:, :hidden].copy_(a_vals.view(torch.uint8))
    packed_u8[:, hidden : hidden + hidden // 32].copy_(a_scales)
    return packed_u8.view(torch.bfloat16)


def test_packed_mxfp8_columns_validation():
    assert packed_mxfp8_columns(2560) == 1344
    assert packed_mxfp8_columns(2560, extra_bf16_cols=96) == 1440
    assert packed_mxfp8_columns(2048) == 1056
    assert packed_mxfp8_columns(2048, extra_bf16_cols=64) == 1120
    assert packed_mxfp8_columns(128) == 96
    for hidden, extra in ((0, 0), (64, 0), (2560, -2), (2560, 3)):
        with pytest.raises(ValueError):
            packed_mxfp8_columns(hidden, extra_bf16_cols=extra)


@pytest.mark.parametrize(
    "hidden,extra_cols,expected_cols,expected_extra_cols",
    [(2560, 96, 1344, 1440), (2048, 64, 1056, 1120)],
)
@pytest.mark.parametrize("rows", [0, 128, 130, 256])
def test_pack_unpack_mxfp8_and_extra_cpu_bit_exact(
    rows, hidden, extra_cols, expected_cols, expected_extra_cols
):
    from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma

    gen = torch.Generator(device="cpu").manual_seed(77 + rows + hidden)
    slice_cols = extra_cols // 2
    a_vals = (torch.randn((rows, hidden), generator=gen) * 3.0).to(torch.float8_e4m3fn)
    a_scales = torch.randint(100, 150, (rows, hidden // 32), generator=gen, dtype=torch.uint8)
    expected_mma = (
        torch.empty((1, 0, hidden // 128, 32, 4, 4), dtype=torch.uint8)
        if rows == 0
        else pack_mxfp8_scale_mma(a_scales, hidden)
    )

    packed = _populate_packed_mxfp8(a_vals, a_scales)
    assert packed.shape == (rows, expected_cols)
    assert packed.dtype is torch.bfloat16
    out_vals, out_sc_rows, out_sc_mma = unpack_mxfp8_to_encoded_bases(packed, hidden=hidden)
    assert torch.equal(out_vals.view(torch.uint8), a_vals.view(torch.uint8))
    assert torch.equal(out_sc_rows, a_scales.view(1, rows, hidden // 32))
    assert torch.equal(out_sc_mma, expected_mma)

    extra = (torch.randn((rows, extra_cols), generator=gen) * 0.5).bfloat16()
    packed_ip = _populate_packed_mxfp8(a_vals, a_scales, extra_cols=extra_cols, fill_byte=0xA5)
    assert packed_ip.shape == (rows, expected_extra_cols)
    write_extra_into_packed_mxfp8(packed_ip, extra, hidden=hidden)
    ex_end = hidden + hidden // 32 + extra_cols * 2
    if ex_end < expected_extra_cols * 2:
        assert torch.equal(
            packed_ip.view(torch.uint8)[:, ex_end:],
            torch.zeros((rows, expected_extra_cols * 2 - ex_end), dtype=torch.uint8),
        )

    for rank in (0, 1):
        off = torch.tensor([rank * (slice_cols // 2)], dtype=torch.int32)
        (v, sr, sm), ba_slice = unpack_mxfp8_to_encoded_bases(
            packed_ip,
            hidden=hidden,
            extra_bf16_cols=extra_cols,
            extra_slice_cols=slice_cols,
            extra_col_offset_i32=off,
        )
        assert torch.equal(v.view(torch.uint8), a_vals.view(torch.uint8))
        assert torch.equal(sr, a_scales.view(1, rows, hidden // 32))
        assert torch.equal(sm, expected_mma)
        assert torch.equal(
            ba_slice.view(torch.uint16),
            extra[:, rank * slice_cols : (rank + 1) * slice_cols].view(torch.uint16),
        )

    with pytest.raises(ValueError, match="extra_col_offset_i32"):
        unpack_mxfp8_to_encoded_bases(
            packed_ip,
            hidden=hidden,
            extra_bf16_cols=extra_cols,
            extra_slice_cols=slice_cols,
            extra_col_offset_i32=torch.tensor([0], dtype=torch.int64),
        )
    for bad_off in (-1, (extra_cols - slice_cols) // 2 + 1):
        with pytest.raises(ValueError, match="out of bounds"):
            unpack_mxfp8_to_encoded_bases(
                packed_ip,
                hidden=hidden,
                extra_bf16_cols=extra_cols,
                extra_slice_cols=slice_cols,
                extra_col_offset_i32=torch.tensor([bad_off], dtype=torch.int32),
            )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("hidden,extra_cols", [(2560, 96), (2048, 64)])
@pytest.mark.parametrize("rows", [0, 130, 2048])
def test_pack_unpack_mxfp8_and_extra_cuda_bit_exact(rows, hidden, extra_cols):
    from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma

    dev = _require_cuda()
    gen = torch.Generator(device="cpu").manual_seed(321 + rows + hidden)
    slice_cols = extra_cols // 2
    a_vals = (torch.randn((rows, hidden), generator=gen) * 3.0).to(torch.float8_e4m3fn).to(dev)
    a_scales = torch.randint(100, 150, (rows, hidden // 32), generator=gen, dtype=torch.uint8).to(dev)
    expected_mma = (
        torch.empty((1, 0, hidden // 128, 32, 4, 4), dtype=torch.uint8, device=dev)
        if rows == 0
        else pack_mxfp8_scale_mma(a_scales, hidden)
    )

    packed = _populate_packed_mxfp8(a_vals, a_scales)
    out_vals, out_sc_rows, out_sc_mma = unpack_mxfp8_to_encoded_bases(packed, hidden=hidden)
    assert torch.equal(out_vals.view(torch.uint8), a_vals.view(torch.uint8))
    assert torch.equal(out_sc_rows, a_scales.view(1, rows, hidden // 32))
    assert torch.equal(out_sc_mma, expected_mma)

    extra = (torch.randn((rows, extra_cols), generator=gen) * 0.5).bfloat16().to(dev)
    packed_ip = _populate_packed_mxfp8(a_vals, a_scales, extra_cols=extra_cols, fill_byte=0xA5)
    write_extra_into_packed_mxfp8(packed_ip, extra, hidden=hidden)
    ex_end = hidden + hidden // 32 + extra_cols * 2
    total_bytes = packed_mxfp8_columns(hidden, extra_bf16_cols=extra_cols) * 2
    if ex_end < total_bytes:
        assert torch.equal(
            packed_ip.view(torch.uint8)[:, ex_end:],
            torch.zeros((rows, total_bytes - ex_end), dtype=torch.uint8, device=dev),
        )

    for rank in (0, 1):
        off = torch.tensor([rank * (slice_cols // 2)], dtype=torch.int32, device=dev)
        (v, sr, sm), ba_slice = unpack_mxfp8_to_encoded_bases(
            packed_ip,
            hidden=hidden,
            extra_bf16_cols=extra_cols,
            extra_slice_cols=slice_cols,
            extra_col_offset_i32=off,
        )
        assert torch.equal(v.view(torch.uint8), a_vals.view(torch.uint8))
        assert torch.equal(sr, a_scales.view(1, rows, hidden // 32))
        assert torch.equal(sm, expected_mma)
        assert torch.equal(
            ba_slice.view(torch.uint16),
            extra[:, rank * slice_cols : (rank + 1) * slice_cols].view(torch.uint16),
        )

    with pytest.raises(ValueError, match="extra_col_offset_i32"):
        unpack_mxfp8_to_encoded_bases(
            packed_ip,
            hidden=hidden,
            extra_bf16_cols=extra_cols,
            extra_slice_cols=slice_cols,
            extra_col_offset_i32=torch.tensor([0], dtype=torch.int64, device=dev),
        )


def test_hc_gate_mxfp8_fail_closed_validation(monkeypatch):
    from hyperflare_recipes.components import hyperconnection_gate as hc_gate_mod
    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

    rows, rank, hidden = 64, 320, 2560
    src = torch.zeros((rows, rank), dtype=torch.bfloat16)
    weight = torch.zeros((4 * hidden, rank), dtype=torch.bfloat16)
    norm = torch.zeros((rows, 4 * hidden), dtype=torch.bfloat16)
    out = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    ws = torch.zeros((rows, 4 * hidden), dtype=torch.bfloat16)
    pack_cols = packed_mxfp8_columns(hidden)

    # allow_triton_gate=False rejected.
    with pytest.raises(ValueError, match="allow_triton_gate"):
        PreparedHyperconnectionGate(
            src, weight, norm, out, ws, session=None, name="hc_disallowed",
            allow_triton_gate=False, emit_mxfp8=True, mxfp8_pack_bf16_cols=pack_cols,
            emit_bf16_with_mxfp8=False,
        )
    # Non-SM120 (CPU) rejected.
    with pytest.raises(ValueError, match="SM120"):
        PreparedHyperconnectionGate(
            src, weight, norm, out, ws, session=None, name="hc_cpu",
            allow_triton_gate=True, emit_mxfp8=True, mxfp8_pack_bf16_cols=pack_cols,
            emit_bf16_with_mxfp8=False,
        )
    # hidden % 32 != 0 rejected.
    bad_h = 2564
    with pytest.raises(ValueError, match="hidden % 32"):
        PreparedHyperconnectionGate(
            src,
            torch.zeros((4 * bad_h, rank), dtype=torch.bfloat16),
            torch.zeros((rows, 4 * bad_h), dtype=torch.bfloat16),
            torch.zeros((rows, bad_h), dtype=torch.bfloat16),
            torch.zeros((rows, 4 * bad_h), dtype=torch.bfloat16),
            session=None, name="hc_bad_h", allow_triton_gate=True, emit_mxfp8=True,
            mxfp8_pack_bf16_cols=bad_h, emit_bf16_with_mxfp8=False,
        )
    # Undersized mxfp8_pack_bf16_cols rejected.
    with pytest.raises(ValueError, match="too small"):
        PreparedHyperconnectionGate(
            src, weight, norm, out, ws, session=None, name="hc_small_pack",
            allow_triton_gate=True, emit_mxfp8=True, mxfp8_pack_bf16_cols=hidden // 2,
            emit_bf16_with_mxfp8=False,
        )
    # Stub SM120 capability so rank % 32 != 0 and rank == 0 genuinely trip the rank guard
    # rather than failing on CPU _is_sm120.
    monkeypatch.setattr(hc_gate_mod, "_is_sm120", lambda _dev: True)
    for bad_r in (0, 30):
        with pytest.raises(ValueError, match="rank % 32"):
            PreparedHyperconnectionGate(
                torch.zeros((rows, bad_r), dtype=torch.bfloat16),
                torch.zeros((4 * hidden, bad_r), dtype=torch.bfloat16),
                norm, out, ws, session=None, name=f"hc_bad_r_{bad_r}",
                allow_triton_gate=True, emit_mxfp8=True, mxfp8_pack_bf16_cols=pack_cols,
                emit_bf16_with_mxfp8=False,
            )

    # __call__ rejects an MXFP8-packed gate.
    gate = object.__new__(PreparedHyperconnectionGate)
    gate.implementation = "triton_bptr_4acc_mxfp8_packed"
    gate._mxfp8_pack_bf16_cols = pack_cols
    gate.rows, gate.rank, gate.hidden, gate.streams = rows, rank, hidden, 4
    with pytest.raises(RuntimeError, match="call_mxfp8_packed"):
        gate(src, norm)

    # call_mxfp8_packed rejects non-MXFP8 gate, mismatched pack_bf16_cols, bad shape/dtype/contiguity.
    plain_gate = object.__new__(PreparedHyperconnectionGate)
    plain_gate.implementation = None
    with pytest.raises(RuntimeError, match="not prepared for MXFP8-packed"):
        plain_gate.call_mxfp8_packed(src, norm, pack_bf16_cols=pack_cols)

    with pytest.raises(ValueError, match="pack_bf16_cols"):
        gate.call_mxfp8_packed(src, norm, pack_bf16_cols=pack_cols + 32)
    with pytest.raises(ValueError, match="source"):
        gate.call_mxfp8_packed(src.float(), norm, pack_bf16_cols=pack_cols)
    with pytest.raises(ValueError, match="source"):
        gate.call_mxfp8_packed(src.t().contiguous().t(), norm, pack_bf16_cols=pack_cols)
    with pytest.raises(ValueError, match="source"):
        gate.call_mxfp8_packed(src[:-1], norm, pack_bf16_cols=pack_cols)
    with pytest.raises(ValueError, match="normalized"):
        gate.call_mxfp8_packed(src, norm.float(), pack_bf16_cols=pack_cols)
    with pytest.raises(ValueError, match="normalized"):
        gate.call_mxfp8_packed(src, norm.t().contiguous().t(), pack_bf16_cols=pack_cols)
    with pytest.raises(ValueError, match="normalized"):
        gate.call_mxfp8_packed(src, norm[:-1], pack_bf16_cols=pack_cols)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    "rows,hidden,rank,extra_cols,pack_cols,emit_bf16",
    [
        (130, 2560, 320, 96, 1344, False),
        (130, 2560, 320, 96, 1440, True),
        (1024, 2560, 320, 96, 1344, False),
        (1024, 2560, 320, 96, 1440, True),
        (130, 2048, 256, 64, 1056, False),
        (130, 2048, 256, 64, 1120, True),
        (1024, 2048, 256, 64, 1056, False),
        (1024, 2048, 256, 64, 1120, True),
    ],
)
def test_hc_gate_mxfp8_packed_bit_exact_and_fullgraph_compile(
    rows, hidden, rank, extra_cols, pack_cols, emit_bf16
):
    from b12x.preparation import PreparationSession
    from b12x.quantization import mxfp8

    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

    dev = _require_sm120()
    streams = 4
    slice_cols = extra_cols // 2
    gen = torch.Generator(device="cpu").manual_seed(900 + rows + pack_cols + hidden)
    src = (torch.randn((rows, rank), generator=gen) * 0.25).bfloat16().to(dev)
    weight = (torch.randn((streams * hidden, rank), generator=gen) * 0.05).bfloat16().to(dev)
    norm = (torch.randn((rows, streams * hidden), generator=gen) * 0.5).bfloat16().to(dev)
    extra = (torch.randn((rows, extra_cols), generator=gen) * 0.2).bfloat16().to(dev)
    off = torch.tensor([slice_cols // 2], dtype=torch.int32, device=dev)

    out_ref = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    ws_ref = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=dev)
    out_pack = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    ws_pack = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=dev)
    out_bf16_pack = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    ws_bf16_pack = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=dev)

    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        gate_bf16 = PreparedHyperconnectionGate(
            src, weight, norm, out_ref, ws_ref, session=session, name="hc_ref", allow_triton_gate=True
        )
        gate_pack = PreparedHyperconnectionGate(
            src,
            weight,
            norm,
            out_pack,
            ws_pack,
            session=session,
            name="hc_pack",
            allow_triton_gate=True,
            emit_mxfp8=True,
            mxfp8_pack_bf16_cols=pack_cols,
            emit_bf16_with_mxfp8=emit_bf16,
            zero_mxfp8_tail=not emit_bf16,
        )
        gate_triton_bf16 = PreparedHyperconnectionGate(
            src,
            weight,
            norm,
            out_bf16_pack,
            ws_bf16_pack,
            session=session,
            name="hc_pack_bf16",
            allow_triton_gate=True,
            emit_mxfp8=True,
            mxfp8_pack_bf16_cols=pack_cols,
            emit_bf16_with_mxfp8=True,
            zero_mxfp8_tail=True,
        )
        gate_bf16.functional(session=session)
        gate_pack.functional(session=session)
        gate_triton_bf16.functional(session=session)

    def _ref_triton_bf16(x, n):
        expected_bf16 = gate_bf16(x, n)
        triton_bf16, _ = gate_triton_bf16.call_mxfp8_packed(x, n, pack_bf16_cols=pack_cols)
        if gate_bf16.implementation == "triton_bptr_4acc":
            assert torch.equal(triton_bf16.view(torch.uint16), expected_bf16.view(torch.uint16))
        else:
            torch.testing.assert_close(triton_bf16, expected_bf16, atol=1e-2, rtol=1e-2)
        return triton_bf16

    def run_pipeline(x, n, ex):
        mixed, packed = gate_pack.call_mxfp8_packed(x, n, pack_bf16_cols=pack_cols)
        if emit_bf16:
            packed = write_extra_into_packed_mxfp8(packed, ex, hidden=hidden)
            bases, ex_slice = unpack_mxfp8_to_encoded_bases(
                packed,
                hidden=hidden,
                extra_bf16_cols=extra_cols,
                extra_slice_cols=slice_cols,
                extra_col_offset_i32=off,
            )
            return mixed, bases[0], bases[1], bases[2], ex_slice
        bases = unpack_mxfp8_to_encoded_bases(packed, hidden=hidden)
        return bases[0], bases[1], bases[2]

    def _assert_matches(res, expected_bf16, expected_extra):
        expected_mxfp8 = mxfp8.quantize_mxfp8_rows_torch(expected_bf16)
        expected_mma = mxfp8.dense_scale_storage(expected_mxfp8.scale_mma)
        if emit_bf16:
            mixed, vals, sc_rows, sc_mma, ex_slice = res
            assert torch.equal(mixed.view(torch.uint16), expected_bf16.view(torch.uint16))
            assert torch.equal(
                ex_slice.view(torch.uint16), expected_extra[:, slice_cols:extra_cols].view(torch.uint16)
            )
        else:
            vals, sc_rows, sc_mma = res
        assert torch.equal(vals.view(torch.uint8), expected_mxfp8.values.view(torch.uint8))
        assert torch.equal(sc_rows, expected_mxfp8.scale_rows.view(torch.uint8))
        assert torch.equal(sc_mma, expected_mma)

    if pack_cols * 2 > hidden + hidden // 32:
        # Poison a matching-size cached allocation so deterministic alignment-tail zeroing is
        # verified against dirty memory (for both EMIT_BF16=False and default ZERO_TAIL=True).
        poison = torch.full((rows, pack_cols * 2), 0xA5, dtype=torch.uint8, device=dev)
        del poison
        tail_gate = gate_triton_bf16 if emit_bf16 else gate_pack
        _, raw_packed = tail_gate.call_mxfp8_packed(src, norm, pack_bf16_cols=pack_cols)
        tail_start = hidden + hidden // 32
        assert torch.equal(
            raw_packed.view(torch.uint8)[:, tail_start:],
            torch.zeros((rows, pack_cols * 2 - tail_start), dtype=torch.uint8, device=dev),
        )

    if rows == 130 and hidden == 2560 and not emit_bf16:
        # Verify +/-Inf overflow saturates to +/-448.0 with ue8m0==254 (no 0.0f inv_scale NaN),
        # and NaN does not wrap exponent to ue8m0==1. Gate g0 = sigmoid(src @ weight[:32].T) is
        # strictly positive so g0 * (+/-Inf) preserves sign without 0 * Inf = NaN underflow.
        g0 = torch.sigmoid((src[:2].float() @ weight[:32].float().T).bfloat16().float()).bfloat16()
        assert (g0 > 0).all()
        norm_edge = norm.clone()
        norm_edge[0, :32] = float("inf")
        norm_edge[1, :32] = float("-inf")
        norm_edge[2, :32] = float("nan")
        _, edge_packed = gate_pack.call_mxfp8_packed(src, norm_edge, pack_bf16_cols=pack_cols)
        edge_vals, edge_sc, _ = unpack_mxfp8_to_encoded_bases(edge_packed, hidden=hidden)
        assert int(edge_sc[0, 0, 0].item()) == 254
        assert int(edge_sc[0, 1, 0].item()) == 254
        assert int(edge_sc[0, 2, 0].item()) == 254
        assert torch.equal(edge_vals[0, :32].float(), torch.full((32,), 448.0, device=dev))
        assert torch.equal(edge_vals[1, :32].float(), torch.full((32,), -448.0, device=dev))

    compiled = torch.compile(run_pipeline, fullgraph=True)
    _assert_matches(compiled(src, norm, extra), _ref_triton_bf16(src, norm), extra)

    # Verify CUDA graph capture + 2x replay with mutated inputs, poisoned outputs, and zero steady-state allocs.
    src_buf = src.clone()
    norm_buf = norm.clone()
    extra_buf = extra.clone()
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        _ = compiled(src_buf, norm_buf, extra_buf)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                g_res = compiled(src_buf, norm_buf, extra_buf)
        stream.synchronize()

        for step in range(2):
            step_gen = torch.Generator(device="cpu").manual_seed(1700 + rows + pack_cols + hidden + step * 37)
            src_buf.copy_((torch.randn((rows, rank), generator=step_gen) * 0.3).bfloat16().to(dev))
            norm_buf.copy_((torch.randn((rows, streams * hidden), generator=step_gen) * 0.4).bfloat16().to(dev))
            extra_buf.copy_((torch.randn((rows, extra_cols), generator=step_gen) * 0.25).bfloat16().to(dev))
            for tensor in g_res:
                tensor.view(torch.uint8).zero_()
            torch.cuda.synchronize(dev)
            mem_before = torch.cuda.memory_allocated(dev)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            assert torch.cuda.memory_allocated(dev) == mem_before
            _assert_matches(g_res, _ref_triton_bf16(src_buf, norm_buf), extra_buf)
    finally:
        stream.synchronize()
        graph.reset()

