# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, validation, and subspace-projection tests for recipe steering sidecars."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, RotaryBatchInputs
from hyperflare_recipes.components.steering import (
    bind_steering_contract,
    gather_token_steering_scale,
    project_subspace_steering,
)
from hyperflare_recipes.recipes.deepseek41 import contract as ds_contract
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer as DeepSeekPreparedLayer
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from hyperflare_recipes.recipes.deepseek41.steering import (
    DEFAULT_HIDDEN_SIZE as DS_HIDDEN,
    SteeringSidecar as DeepSeekSteeringSidecar,
    steer_attention as ds_steer_attention,
    steer_shared_expert as ds_steer_shared,
)
from hyperflare_recipes.recipes.qwen38 import contract as qw_contract
from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs as QwenDecoderInputs
from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters
from hyperflare_recipes.recipes.qwen38.steering import (
    DEFAULT_HIDDEN_SIZE as QW_HIDDEN,
    SUBSPACE_RANK as QW_RANK,
    SteeringSidecar as QwenSteeringSidecar,
    steer_attention as qw_steer_attention,
)

EXPECTED_TEXT_FORWARD_KINDS = (
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
)
EXPECTED_NON_STEERED_KINDS = ("init", "restore", "snapshot", "vision")


def _write_deepseek_sidecar(
    path: Path,
    *,
    layers: range = range(4, 37),
    bad_norm: bool = False,
    nonpos_alpha: bool = False,
) -> Path:
    g = torch.Generator().manual_seed(2026)
    tensors: dict[str, torch.Tensor] = {}
    for layer in layers:
        vec = torch.randn((DS_HIDDEN,), generator=g, dtype=torch.float32)
        vec = (vec / vec.norm()).to(torch.bfloat16)
        vec = (vec.float() / vec.float().norm()).to(torch.bfloat16)
        if bad_norm and layer == layers[0]:
            vec = vec * 2.0
        gain = torch.ones((DS_HIDDEN,), dtype=torch.bfloat16) + 0.02 * torch.randn(
            (DS_HIDDEN,), generator=g, dtype=torch.bfloat16
        )
        alpha = 0.0 if (nonpos_alpha and layer == layers[-1]) else (0.65 + 0.005 * layer)
        tensors[f"layers.{layer}.alpha"] = torch.tensor(alpha, dtype=torch.float32)
        tensors[f"layers.{layer}.direction"] = vec
        tensors[f"layers.{layer}.attn_row_gain"] = gain
    save_file(tensors, str(path))
    return path


def _write_qwen_sidecar(
    path: Path,
    *,
    num_layers: int = 48,
    bad_ortho: bool = False,
    neg_strength: bool = False,
    all_zero: bool = False,
    zero_basis_with_pos_strength: bool = False,
) -> Path:
    g = torch.Generator().manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(num_layers):
        raw = torch.randn((QW_RANK, QW_HIDDEN), generator=g, dtype=torch.float32)
        q, _ = torch.linalg.qr(raw.t(), mode="reduced")
        basis = q.t().contiguous()
        if bad_ortho and layer == 5:
            basis[1] = basis[0]
        if zero_basis_with_pos_strength and layer == 2:
            basis.zero_()
        if all_zero:
            strength = 0.0
        elif neg_strength and layer == 3:
            strength = -0.5
        else:
            strength = 0.0 if layer == 0 else (0.15 + 0.01 * layer)
        tensors[f"layers.{layer}.strength"] = torch.tensor(strength, dtype=torch.float32)
        tensors[f"layers.{layer}.basis"] = basis
    save_file(tensors, str(path))
    return path


def test_paged_batch_and_decoder_suffix_padding_and_live_scales() -> None:
    dev = torch.device("cpu")
    b_off = BatchInputs.allocate(16, 4, dev, capacity=4, steering=False)
    assert "steering_scales" not in b_off.buffers()
    r_off = RotaryBatchInputs.allocate(16, 4, dev, capacity=4)
    assert "prefill_positions" in r_off.buffers()
    assert "steering_scales" not in r_off.buffers()

    b_on = BatchInputs.allocate(16, 4, dev, capacity=4, steering=True)
    assert b_on.buffers()["steering_scales"].shape == (4,)
    assert b_on.buffers()["steering_scales"].dtype == torch.float32

    meta = Metadata.allocate(8, 2, 4, dev, steering=True)
    assert meta.steering_scale is not None and meta.steering_scale.shape == (8, 1)
    starts = torch.tensor([0, 10], dtype=torch.int64)
    lengths = torch.tensor([3, 2], dtype=torch.int32)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)
    pages = torch.zeros((2, 4), dtype=torch.int32)
    tokens = torch.arange(6, dtype=torch.int64).view(2, 3)
    scales = torch.tensor([0.25, 0.75], dtype=torch.float32)
    meta.set(starts, lengths, state_rows, pages, tokens, torch.tensor([2], dtype=torch.int32), steering_scales=scales)
    expected = torch.tensor([0.25, 0.25, 0.25, 0.75, 0.75, 0.0, 0.0, 0.0], dtype=torch.float32)
    assert torch.equal(meta.steering_scale.squeeze(1), expected)

    packed = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, torch.tensor([2], dtype=torch.int32),
        token_capacity=8, steering_scales=scales,
    )
    assert packed.steering_scale is not None
    assert torch.equal(packed.steering_scale.squeeze(1), expected)

    # Full suffix window (10 live tokens > window 8): all 8 suffix positions carry the request scale.
    prefill_full = Metadata.allocate(16, 1, 4, dev, steering=True)
    prefill_full.set(
        torch.tensor([0]), torch.tensor([10], dtype=torch.int32), torch.tensor([1]),
        torch.zeros((1, 4), dtype=torch.int32), torch.arange(10, dtype=torch.int64).view(1, 10),
        torch.tensor([1], dtype=torch.int32), steering_scales=torch.tensor([0.5], dtype=torch.float32),
    )
    suffix_full = PreparedDecoderSuffix(prefill_full, window=8).begin(prefill_full)
    assert suffix_full.metadata.steering_scale is not None
    assert torch.equal(suffix_full.metadata.steering_scale.squeeze(1), torch.full((8,), 0.5, dtype=torch.float32))

    # Partial suffix window (5 live tokens < window 8): positions 0..4 carry 0.5 and padded positions 5..7 are 0.0.
    prefill_short = Metadata.allocate(16, 1, 4, dev, steering=True)
    prefill_short.set(
        torch.tensor([0]), torch.tensor([5], dtype=torch.int32), torch.tensor([1]),
        torch.zeros((1, 4), dtype=torch.int32), torch.arange(5, dtype=torch.int64).view(1, 5),
        torch.tensor([1], dtype=torch.int32), steering_scales=torch.tensor([0.5], dtype=torch.float32),
    )
    suffix_short = PreparedDecoderSuffix(prefill_short, window=8).begin(prefill_short)
    assert suffix_short.metadata.steering_scale is not None
    assert torch.equal(
        suffix_short.metadata.steering_scale.squeeze(1),
        torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0], dtype=torch.float32),
    )


def test_deepseek41_sidecar_validation_layer_scale_guard_and_partial_sum_linearity(tmp_path: Path) -> None:
    syn = _write_deepseek_sidecar(tmp_path / "ds_ok.safetensors", layers=range(4, 12))
    sc = DeepSeekSteeringSidecar.load(syn, torch.device("cpu"))
    assert set(sc.layers) == set(range(4, 12))

    bad_key_path = tmp_path / "bad_key.safetensors"
    save_file({"unexpected.tensor": torch.zeros(4)}, str(bad_key_path))
    with pytest.raises(ValueError, match="unexpected DeepSeek V4.1 steering sidecar tensor key"):
        DeepSeekSteeringSidecar.load(bad_key_path, torch.device("cpu"))
    with pytest.raises(ValueError, match="non-unit-norm"):
        DeepSeekSteeringSidecar.load(_write_deepseek_sidecar(tmp_path / "bad_n.safetensors", bad_norm=True), torch.device("cpu"))
    with pytest.raises(ValueError, match="non-positive-alpha"):
        DeepSeekSteeringSidecar.load(_write_deepseek_sidecar(tmp_path / "bad_a.safetensors", nonpos_alpha=True), torch.device("cpu"))
    layer = sc.layers[6]
    # Execute PreparedLayer.__call__ up to the steering scale check when metadata omits steering_scale.
    stub_layer = SimpleNamespace(
        row_shard_dma=False,
        row_shard_roce=False,
        engram=None,
        pipelined_ffn=False,
        pipelined_attn=None,
        pipelined_attn_hc=False,
        split_mhc=False,
        attention_hc=lambda res, pre_mix=None: (res, res, res, res),
        attention=lambda norm, meta, sel, indices=None, window_cache=None: (norm, (), sel),
        has_image_mask=False,
        steering=layer,
    )
    with pytest.raises(ValueError, match="requires per-token scale"):
        DeepSeekPreparedLayer.__call__(
            stub_layer,
            (torch.zeros((2, DS_HIDDEN), dtype=torch.bfloat16),),
            torch.zeros((2, 4), dtype=torch.float32),
            SimpleNamespace(steering_scale=None),
            None,
            None,
            boundary=((torch.zeros((2, DS_HIDDEN)),) * 4, torch.zeros((2, 4))),
        )
    g = torch.Generator().manual_seed(42)
    attn_out = torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    scales = torch.tensor([-0.0, 0.0, 0.5, 1.0], dtype=torch.float32)
    ts = gather_token_steering_scale(scales, torch.tensor([0, 1, 2, 3], dtype=torch.int32))
    steered_attn = ds_steer_attention(attn_out, layer, ts)
    assert torch.equal(steered_attn[0].view(torch.uint16), attn_out[0].view(torch.uint16))
    assert torch.equal(steered_attn[1].view(torch.uint16), attn_out[1].view(torch.uint16))
    assert not torch.equal(steered_attn[3].view(torch.uint16), attn_out[3].view(torch.uint16))

    # Compare projection before and after summing four FP32 partials within floating-point tolerance.
    partials_fp32 = [torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.float32) for _ in range(4)]
    sum_then_steer = ds_steer_shared(sum(partials_fp32), layer, ts)
    steer_then_sum = sum(ds_steer_shared(p_r, layer, ts) for p_r in partials_fp32)
    assert torch.allclose(sum_then_steer, steer_then_sum, atol=1e-4, rtol=1e-4)

    ctx = ParameterContext(gpus=(), world_size=4, checkpoint=None, root=None)
    DeepSeek41Parameters(steering_sidecar=str(syn)).validate(ctx)
    DeepSeek41Parameters(steering_sidecar=str(syn), row_shard_prefill=True).validate(ctx)
    DeepSeek41Parameters(steering_sidecar=str(syn), row_shard_prefill=True, row_shard_attention=True).validate(ctx)
    with pytest.raises(UsageError, match="does not exist"):
        DeepSeek41Parameters(steering_sidecar=str(tmp_path / "nope.safetensors")).validate(ctx)


def test_deepseek41_row_shard_dma_roce_and_ffn_gathered_steering(tmp_path: Path) -> None:
    syn = _write_deepseek_sidecar(tmp_path / "ds_rs.safetensors", layers=range(4, 8))
    sc = DeepSeekSteeringSidecar.load(syn, torch.device("cpu"))
    layer = sc.layers[6]
    g = torch.Generator().manual_seed(777)

    # 1. _run_ffn_gathered must bypass supports_residual when steering is active so routed output is untouched.
    tokens = 8
    half = 4
    s_tok = 2
    routed_fixed = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    shared_fixed = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    ts_half = torch.tensor([[0.0], [0.5], [1.0], [0.0]], dtype=torch.float32)

    class _ResidualShared:
        supports_residual = True

        def __init__(self, out: torch.Tensor) -> None:
            self.out = out
            self.saw_residual = False

        def __call__(self, x: torch.Tensor, *, encoded_bases=None, residual=None) -> torch.Tensor:
            if residual is not None:
                self.saw_residual = True
                return self.out + residual
            return self.out

    shared_mock = _ResidualShared(shared_fixed)
    ffn_stub = SimpleNamespace(
        steering=layer,
        ffn_packed_gather=False,
        ffn_quantizer_plan=None,
        experts=lambda vals, rids, rw, **kw: routed_fixed,
        shared=shared_mock,
    )
    meta_packed = torch.zeros((half, 8), dtype=torch.bfloat16)
    vals_bf16 = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires per-token scale"):
        DeepSeekPreparedLayer._run_ffn_gathered(ffn_stub, vals_bf16, meta_packed, token_scale=None)
    out_steered, _ = DeepSeekPreparedLayer._run_ffn_gathered(ffn_stub, vals_bf16, meta_packed, token_scale=ts_half)
    assert not shared_mock.saw_residual
    expected_partial = routed_fixed + ds_steer_shared(shared_fixed, layer, ts_half)
    assert torch.equal(out_steered.view(torch.uint16), expected_partial.view(torch.uint16))

    # 2. _run_row_shard_dma (row_shard_attention=True & False): verify real gather_token_steering_scale
    #    with distinct per-request scales and a mixed live/padded trailing B shard (row 6 live, row 7 padded -> 0.0).
    req_scales = torch.tensor([0.25, 1.0, 0.5], dtype=torch.float32)
    tok_reqs = torch.tensor([0, 1, 2, 0, 1, 2, 1, 2], dtype=torch.int32)
    tok_pos = torch.tensor([0, 1, 0, 2, 3, 4, 5, -1], dtype=torch.int32)
    ts_full = gather_token_steering_scale(req_scales, tok_reqs, tok_pos >= 0)
    assert ts_full[6].item() == 1.0
    assert ts_full[7].item() == 0.0
    rank = 1
    shard_rows_a = torch.arange(rank * s_tok, (rank + 1) * s_tok, dtype=torch.int64)
    shard_rows_b = torch.arange(half + rank * s_tok, half + (rank + 1) * s_tok, dtype=torch.int64)
    raw_att_a = torch.randn((s_tok, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_att_b = torch.randn((s_tok, DS_HIDDEN), generator=g, dtype=torch.bfloat16)

    for use_row_shard_attn in (True, False):
        seen_ffn_hc_att: list[torch.Tensor] = []
        seen_ffn_scales: list[torch.Tensor] = []

        class _MockCR:
            def __init__(self, out: torch.Tensor) -> None:
                self._out = out

            def start(self, x, *, dependencies=(), copy_input=False):
                return SimpleNamespace(output=self._out)

            def finish(self, pending, dep):
                return pending.output

        def _ffn_hc(att, res, post, comb, *, pre_mix=None, pre_out=None):
            seen_ffn_hc_att.append(att)
            return res, post, comb, att

        def _run_ffn_gathered(vals, meta, *, token_scale=None):
            seen_ffn_scales.append(token_scale)
            return torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16), None

        attn_obj = SimpleNamespace(
            mode="decode",
            init_window_cache=lambda meta, dev: None,
            run_shard_qkv_q=lambda norm, **kw: (norm, norm, None),
            run_shard_mla_wo=lambda q, wv, *a, half_idx=0, **kw: raw_att_a if half_idx == 0 else raw_att_b,
            run_half=lambda src, *a, half_idx=0, **kw: raw_att_a if half_idx == 0 else raw_att_b,
        )
        dma_stub = SimpleNamespace(
            shard_tokens=s_tok,
            half_tokens=half,
            steering=layer,
            incoming_post=None,
            engram=None,
            has_image_mask=False,
            shard_rows_a=shard_rows_a,
            shard_rows_b=shard_rows_b,
            shard_offset_a=torch.tensor([rank * s_tok], dtype=torch.int32),
            shard_offset_b=torch.tensor([half + rank * s_tok], dtype=torch.int32),
            ffn_packed_gather=True,
            row_shard_attention=use_row_shard_attn,
            pipelined_attn="full",
            pipelined_attn_hc=False,
            p2p_kv_gather=False,
            defer_mlp_b=False,
            post=None,
            attention_hc=lambda src, *, pre_mix=None, pre_out=None: (src, src, src, src),
            _prepare_attn_shard=lambda x: x,
            _unpack_attn_gathered=lambda x: (x, None),
            attention=attn_obj,
            cr_kv_gather_0=_MockCR(torch.zeros((half, 512), dtype=torch.bfloat16)),
            cr_kv_gather_1=_MockCR(torch.zeros((half, 512), dtype=torch.bfloat16)),
            cr_attn_gather_0=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_attn_gather_1=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_att_0=_MockCR(raw_att_a),
            cr_att_1=_MockCR(raw_att_b),
            ffn_hc=_ffn_hc,
            _prepare_ffn_shard=lambda norm, mask, valid: norm,
            cr_ffn_packed_0=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_ffn_packed_1=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            _run_ffn_gathered=_run_ffn_gathered,
            cr_mlp_0=_MockCR(torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_mlp_1=_MockCR(torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
        )
        meta_missing = SimpleNamespace(steering_scale=None, live_counts=torch.tensor([tokens], dtype=torch.int32))
        with pytest.raises(ValueError, match="requires per-token scale"):
            DeepSeekPreparedLayer._run_row_shard_dma(
                dma_stub,
                (torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16), torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
                (torch.zeros((s_tok, 4), dtype=torch.float32), torch.zeros((s_tok, 4), dtype=torch.float32)),
                meta_missing, None, None,
            )
        meta_ok = SimpleNamespace(steering_scale=ts_full, live_counts=torch.tensor([tokens], dtype=torch.int32))
        DeepSeekPreparedLayer._run_row_shard_dma(
            dma_stub,
            (torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16), torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
            (torch.zeros((s_tok, 4), dtype=torch.float32), torch.zeros((s_tok, 4), dtype=torch.float32)),
            meta_ok, None, None,
        )
        assert len(seen_ffn_hc_att) == 2
        assert torch.equal(
            seen_ffn_hc_att[0].view(torch.uint16),
            ds_steer_attention(raw_att_a, layer, ts_full[shard_rows_a]).view(torch.uint16),
        )
        assert torch.equal(
            seen_ffn_hc_att[1].view(torch.uint16),
            ds_steer_attention(raw_att_b, layer, ts_full[shard_rows_b]).view(torch.uint16),
        )
        # Rank 1's B shard covers global row 6 (live, scale 1.0) and row 7 (padded, token_positions == -1 -> 0.0).
        assert not torch.equal(seen_ffn_hc_att[1][0].view(torch.uint16), raw_att_b[0].view(torch.uint16))
        assert torch.equal(seen_ffn_hc_att[1][1].view(torch.uint16), raw_att_b[1].view(torch.uint16))
        assert len(seen_ffn_scales) == 2
        assert torch.equal(seen_ffn_scales[0], ts_full[:half])
        assert torch.equal(seen_ffn_scales[1], ts_full[half:])

    # 3. _run_row_shard_roce (row_shard_attn=True & False): verify shard_rows attention & real 2-shard
    #    gathered FFN multiplication with full token_scale.
    roce_rows = torch.arange(2, 6, dtype=torch.int64)
    raw_roce_att = torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    roce_routed = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    roce_shared = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    for use_roce_attn in (True, False):
        seen_roce_att: list[torch.Tensor] = []
        seen_roce_mlp_in: list[torch.Tensor] = []
        roce_shared_mock = _ResidualShared(roce_shared)
        roce_stub = SimpleNamespace(
            shard_tokens=4,
            steering=layer,
            engram=None,
            row_shard_attn=use_roce_attn,
            has_image_mask=False,
            shard_rows=roce_rows,
            shard_offset=torch.tensor([2], dtype=torch.int32),
            post=None,
            ffn_packed_gather=False,
            ffn_quantizer_plan=None,
            ffn_shared_encoded=False,
            routed_meta=None,
            experts=lambda vals, *a, **kw: roce_routed,
            shared=roce_shared_mock,
            attention_hc=lambda src, *, pre_mix=None, pre_out=None: (src, src, src, src),
            attn_gather=lambda x: x,
            attention=lambda norm, *a, **kw: (raw_roce_att, (), None),
            attention_reduce=lambda x: x,
            ffn_hc=lambda att, r, p, c, *, pre_mix=None, pre_out=None: (seen_roce_att.append(att) or (r, p, c, att)),
            _prepare_ffn_shard=lambda norm, mask, valid: (norm, norm),
            ffn_vals_gather=lambda x: torch.cat([x, x], dim=0),
            ffn_meta_gather=lambda x: torch.cat([x, x], dim=0),
            mlp_reduce=lambda x: (seen_roce_mlp_in.append(x) or x[:4]),
        )
        roce_stub._run_ffn_gathered = lambda vf, mf, *, token_scale=None, _s=roce_stub: DeepSeekPreparedLayer._run_ffn_gathered(
            _s, vf, mf, token_scale=token_scale
        )
        meta_roce = SimpleNamespace(steering_scale=ts_full, live_counts=torch.tensor([tokens], dtype=torch.int32))
        DeepSeekPreparedLayer._run_row_shard_roce(
            roce_stub,
            (torch.zeros((4, DS_HIDDEN), dtype=torch.bfloat16),),
            torch.zeros((4, 4), dtype=torch.float32),
            meta_roce, None, None,
        )
        assert len(seen_roce_att) == 1
        assert torch.equal(
            seen_roce_att[0].view(torch.uint16),
            ds_steer_attention(raw_roce_att, layer, ts_full[roce_rows]).view(torch.uint16),
        )
        assert not roce_shared_mock.saw_residual
        assert len(seen_roce_mlp_in) == 1
        expected_roce_mlp = roce_routed + ds_steer_shared(roce_shared, layer, ts_full)
        assert torch.equal(seen_roce_mlp_in[0].view(torch.uint16), expected_roce_mlp.view(torch.uint16))
        # Live row 6 differs from unsteered partial; trailing padded row 7 preserves unsteered bits identically.
        assert not torch.equal(seen_roce_mlp_in[0][6].view(torch.uint16), (roce_routed + roce_shared)[6].view(torch.uint16))
        assert torch.equal(seen_roce_mlp_in[0][7:].view(torch.uint16), (roce_routed + roce_shared)[7:].view(torch.uint16))


def test_qwen38_sidecar_validation_nonzero_basis_and_rank2_projection(tmp_path: Path) -> None:
    syn = _write_qwen_sidecar(tmp_path / "qw_ok.safetensors")
    sc = QwenSteeringSidecar.load(syn, torch.device("cpu"))
    assert len(sc.layers) == 48
    assert sc.layers[0].strength == 0.0

    with pytest.raises(ValueError, match="orthogonal"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "bad_o.safetensors", bad_ortho=True), torch.device("cpu"))
    with pytest.raises(ValueError, match="negative-strength"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "bad_s.safetensors", neg_strength=True), torch.device("cpu"))
    with pytest.raises(ValueError, match="at least one positive-strength"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "zero.safetensors", all_zero=True), torch.device("cpu"))
    with pytest.raises(ValueError, match="all-zero basis"):
        QwenSteeringSidecar.load(
            _write_qwen_sidecar(tmp_path / "zero_basis.safetensors", zero_basis_with_pos_strength=True),
            torch.device("cpu"),
        )

    layer = sc.layers[7]
    scales = torch.tensor([-0.0, 1.0, 0.0, 0.5], dtype=torch.float32)
    req_ids = torch.tensor([0, 3, -1, 99, 1, 1], dtype=torch.int32)
    query_pos = torch.tensor([0, 5, -1, -1, 2, -1], dtype=torch.int32)
    ts = gather_token_steering_scale(scales, req_ids, query_pos >= 0)
    # Last token has req_ids==1 (scale 1.0) but query_pos==-1 (padded), so its scale is masked to 0.0.
    assert torch.equal(ts.squeeze(1), torch.tensor([0.0, 0.5, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32))

    g = torch.Generator().manual_seed(99)
    replicated_out = torch.randn((6, QW_HIDDEN), generator=g, dtype=torch.bfloat16)
    out = qw_steer_attention(replicated_out, layer, ts)
    for r in (0, 2, 3, 5):
        assert torch.equal(out[r].view(torch.uint16), replicated_out[r].view(torch.uint16))

    q = layer.basis
    p_mat = torch.eye(QW_HIDDEN, dtype=torch.float32) - layer.strength * (q.t() @ q)
    out_fp32 = project_subspace_steering(replicated_out.float(), q, layer.strength, ts)
    assert torch.allclose(out_fp32[4], replicated_out[4].float() @ p_mat.t(), atol=1e-5, rtol=1e-5)

    ctx = ParameterContext(gpus=(), world_size=4, checkpoint=None, root=None)
    Qwen38Parameters(steering_sidecar=str(syn)).validate(ctx)
    with pytest.raises(UsageError, match="cannot accompany --shard-hyperconnections"):
        Qwen38Parameters(steering_sidecar=str(syn), shard_hyperconnections=True).validate(ctx)


def _build_deepseek_bootstrap_signatures(steering: bool) -> tuple[dict[str, SimpleNamespace], dict[str, torch.Tensor]]:
    """Construct hand-built signatures mirroring the field lists in `deepseek41/bootstrap.py`."""
    dev = torch.device("cpu")
    inp = BatchInputs.allocate(64, 8, dev, capacity=4, steering=steering)
    buffers = dict(inp.buffers())
    buffers["state_pool"] = torch.zeros((8, 64), dtype=torch.uint8)
    buffers["request_pending_token"] = torch.zeros((4, 8), dtype=torch.uint8)
    buffers["cache.layer0.kv"] = torch.zeros((4, 16), dtype=torch.uint8)
    buffers["vision_patches"] = torch.zeros((256, 64), dtype=torch.float32)

    forward_inputs = (*inp.buffers(), "sampling_grammar_mask")
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    resume_inputs = (*row_inputs, "steering_scales", "sampling_grammar_mask") if steering else (*row_inputs, "sampling_grammar_mask")
    maintenance_base = tuple(c.text_inputs("init").keys())

    sigs: dict[str, SimpleNamespace] = {}
    for k in ("prefill", "terminal_prefill", "scored_prefill", "decode", "speculative", "mixed"):
        sigs[f"ds_{k}"] = SimpleNamespace(
            name=f"ds_{k}", kind=k, batch_size=4, token_count=64,
            token_capacity=6, speculation_enabled=True,
            inputs=forward_inputs, outputs=(),
        )
    sigs["ds_resume"] = SimpleNamespace(
        name="ds_resume", kind="resume", batch_size=4, token_count=1,
        token_capacity=1, speculation_enabled=False,
        inputs=resume_inputs, outputs=(),
    )
    for k in ("init", "restore", "snapshot"):
        fields = row_inputs if k == "snapshot" else maintenance_base
        sigs[f"ds_{k}"] = SimpleNamespace(
            name=f"ds_{k}", kind=k, batch_size=4, token_count=1,
            token_capacity=1, speculation_enabled=False,
            inputs=(*fields, "page_tables"), outputs=(),
        )
    sigs["ds_vision"] = SimpleNamespace(
        name="ds_vision", kind="vision", batch_size=1, token_count=256,
        token_capacity=1, speculation_enabled=False,
        inputs=("vision_patches",), outputs=(),
    )
    return sigs, buffers


def _build_qwen_bootstrap_signatures(steering: bool) -> tuple[dict[str, SimpleNamespace], dict[str, torch.Tensor]]:
    """Construct hand-built signatures mirroring the field lists in `qwen38/bootstrap.py`."""
    dev = torch.device("cpu")
    inp = QwenDecoderInputs.allocate(dev, context=4096, tokens=64, capacity=4, steering=steering)
    buffers = dict(inp.buffers())
    buffers["state_pool"] = torch.zeros((8, 64), dtype=torch.uint8)
    buffers["request_pending_token"] = torch.zeros((4, 8), dtype=torch.uint8)
    for k in ("state_source_slots", "state_destination_slots", "state_qsa_slots", "state_accepted_tokens"):
        buffers[k] = torch.zeros(4, dtype=torch.int32)
    buffers["vision_patches"] = torch.zeros((256, 64), dtype=torch.float32)

    forward_fields = (*inp.buffers(), "sampling_grammar_mask")
    state_fields = ("state_source_slots", "state_destination_slots", "state_qsa_slots", "state_accepted_tokens")
    admission_fields = tuple(k for k in c.text_inputs("init") if k not in state_fields)
    snapshot_fields = tuple(f for f in forward_fields if f != "steering_scales")

    sigs: dict[str, SimpleNamespace] = {}
    for k in EXPECTED_TEXT_FORWARD_KINDS:
        sigs[f"qw_{k}"] = SimpleNamespace(
            name=f"qw_{k}", kind=k, batch_size=4, token_count=64,
            token_capacity=6, speculation_enabled=(k != "resume"),
            inputs=forward_fields, outputs=(),
        )
    for k in ("init", "restore", "snapshot"):
        fields = state_fields + (snapshot_fields if k == "snapshot" else ("request_state_rows", *admission_fields))
        if k == "restore":
            fields += ("page_tables",)
        sigs[f"qw_{k}"] = SimpleNamespace(
            name=f"qw_{k}", kind=k, batch_size=4, token_count=1,
            token_capacity=1, speculation_enabled=False,
            inputs=fields, outputs=(),
        )
    sigs["qw_vision"] = SimpleNamespace(
        name="qw_vision", kind="vision", batch_size=1, token_count=256,
        token_capacity=1, speculation_enabled=False,
        inputs=("vision_patches",), outputs=(),
    )
    return sigs, buffers


def test_deepseek41_and_qwen38_contracts_bind_text_forwards_and_exclude_maintenance() -> None:
    pool_qw = SimpleNamespace(
        layout=SimpleNamespace(row_bytes=64, region=lambda _n: SimpleNamespace(offset=0, nbytes=8))
    )
    sigs_qw_off, bufs_qw_off = _build_qwen_bootstrap_signatures(steering=False)
    mc_qw_off = qw_contract.prepare(sigs_qw_off, bufs_qw_off, pool_qw, page_tokens=64, draft_lag=1, steering=False)
    assert "core_parameters" not in mc_qw_off
    for g in mc_qw_off["graphs"]:
        assert all(b["buffer"] != "steering_scales" for b in g["inputs"])

    sigs_qw_on, bufs_qw_on = _build_qwen_bootstrap_signatures(steering=True)
    mc_qw_on = qw_contract.prepare(sigs_qw_on, bufs_qw_on, pool_qw, page_tokens=64, draft_lag=1, steering=True)
    assert mc_qw_on["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    ]
    by_kind_qw = {sigs_qw_on[g["graph"]].kind: g for g in mc_qw_on["graphs"]}
    for fk in EXPECTED_TEXT_FORWARD_KINDS:
        sb = [b for b in by_kind_qw[fk]["inputs"] if b["buffer"] == "steering_scales"]
        assert len(sb) == 1 and sb[0]["source"] == p.CORE_PARAMETER and sb[0]["indexing"] == p.SUBMISSION_ROW
    for mk in EXPECTED_NON_STEERED_KINDS:
        assert [b for b in by_kind_qw[mk]["inputs"] if b["buffer"] == "steering_scales"] == []

    pool_ds = SimpleNamespace(
        pages={"layer0.kv": torch.zeros((4, 16), dtype=torch.uint8)},
        config=SimpleNamespace(text={"compress_ratios": [1]}),
        layout=SimpleNamespace(row_bytes=64, region=lambda _n: SimpleNamespace(offset=0, nbytes=8)),
    )
    sigs_ds_off, bufs_ds_off = _build_deepseek_bootstrap_signatures(steering=False)
    mc_ds_off = ds_contract.prepare(sigs_ds_off, bufs_ds_off, pool_ds, page_tokens=128, draft_lag=0, steering=False)
    assert "core_parameters" not in mc_ds_off

    sigs_ds_on, bufs_ds_on = _build_deepseek_bootstrap_signatures(steering=True)
    mc_ds_on = ds_contract.prepare(sigs_ds_on, bufs_ds_on, pool_ds, page_tokens=128, draft_lag=0, steering=True)
    assert mc_ds_on["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    ]
    by_kind_ds = {sigs_ds_on[g["graph"]].kind: g for g in mc_ds_on["graphs"]}
    for fk in EXPECTED_TEXT_FORWARD_KINDS:
        sb = [b for b in by_kind_ds[fk]["inputs"] if b["buffer"] == "steering_scales"]
        assert len(sb) == 1 and sb[0]["parameter"] == "steering_scale"
    for mk in EXPECTED_NON_STEERED_KINDS:
        assert [b for b in by_kind_ds[mk]["inputs"] if b["buffer"] == "steering_scales"] == []

    assert bind_steering_contract({"prefill": {}}, enabled=False) == ()


def test_qwen38_decoder_fused_gr_and_row_shard_dma_steering() -> None:
    """Verify Qwen3.8 steering wires into fused GR AllReduce and row-sharded DMA prefill."""
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata
    from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder, _RowShardLayerOps
    from hyperflare_recipes.recipes.qwen38.steering import (
        LayerSteering as QwenLayerSteering,
        SteeringSidecar as QwenSteeringSidecar,
    )

    tokens, half, shard_tokens, hidden = 8, 4, 2, QW_HIDDEN
    basis0 = torch.zeros((2, hidden), dtype=torch.float32)
    basis0[0, 0] = 1.0
    basis0[1, 1] = 1.0
    basis1 = torch.zeros((2, hidden), dtype=torch.float32)
    basis1[0, 2] = 1.0
    basis1[1, 3] = 1.0
    sidecar = QwenSteeringSidecar(
        layers={
            0: QwenLayerSteering(strength=0.75, basis=basis0),
            1: QwenLayerSteering(strength=0.5, basis=basis1),
        },
        sha256=b"\x00" * 32,
    )

    # 1. Fused GR path: gathers per-token scales from runtime.inputs.steering_scales.
    fused_calls: list[tuple[str, torch.Tensor | None]] = []

    class _FakeHC:
        def mix_runtime_mxfp8(self, residual, normalized=None):
            return (
                torch.zeros((residual.shape[0], hidden), dtype=torch.bfloat16),
                torch.zeros((residual.shape[0], 4), dtype=torch.bfloat16),
                None,
                None,
            )

        def mix_runtime(self, residual, normalized=None):
            return (
                torch.zeros((residual.shape[0], hidden), dtype=torch.bfloat16),
                torch.zeros((residual.shape[0], 4), dtype=torch.bfloat16),
            )

    class _FakeFused:
        def __init__(self, label: str, *, emit_norm: bool, has_steering: bool):
            self.label = label
            self.emit_norm = emit_norm
            self.has_addend = False
            self.has_steering = has_steering

        def __call__(self, x, residual, injection, *, input_addend=None, steering_token_scale=None):
            fused_calls.append((self.label, steering_token_scale))
            return residual, (torch.zeros_like(residual) if self.emit_norm else None)

    class _FakePLE:
        def __init__(self):
            self.embedding_lookup = SimpleNamespace(publish=lambda _p: None)

        def publish_lookahead(self, _p):
            return None

        def __call__(self, res, ple, part):
            return torch.zeros_like(res)

    dec = object.__new__(PreparedDecoder)
    dec.weights = SimpleNamespace(steering=sidecar)
    dec.steering = sidecar
    dec.ple = _FakePLE()
    dec.embedding = lambda **kw: torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    dec.embedding_injection = None
    dec.record_layout = None
    dec.context_capture = None
    dec.context_layers = ()
    dec.row_shard_dma = False
    dec.pipelined_prefill = False
    dec.layer_outputs = None
    dec.sample = True
    dec.scoring = None
    dec.sampler = None
    dec.reductions = []
    dec.layers = [
        (
            _FakeHC(),
            lambda mixed, *a, **kw: torch.zeros_like(mixed),
            _FakeHC(),
            lambda mixed, **kw: torch.zeros_like(mixed),
        )
        for _ in range(2)
    ]
    dec.fused_reductions = [
        (_FakeFused("L0.attn", emit_norm=True, has_steering=True), _FakeFused("L0.mlp", emit_norm=False, has_steering=False)),
        (_FakeFused("L1.attn", emit_norm=True, has_steering=False), _FakeFused("L1.mlp", emit_norm=True, has_steering=False)),
    ]
    dec.final_mixer = _FakeHC()
    dec.state = SimpleNamespace(finish_runtime=lambda rt, h, res: h[:1])
    dec.lm_head = lambda sample: torch.zeros((1, 16), dtype=torch.bfloat16)

    req_scales = torch.tensor([0.25, 1.0, 0.0, 0.5], dtype=torch.float32)
    req_ids = torch.tensor([0, 1, 2, 3, 1, 0, -1, 3], dtype=torch.int32)
    q_pos = torch.tensor([0, 1, 2, 3, 4, 5, -1, -1], dtype=torch.int32)
    runtime = SimpleNamespace(
        ple=SimpleNamespace(token_ids=torch.zeros(tokens, dtype=torch.int64)),
        gdn=SimpleNamespace(num_tokens=torch.tensor([tokens], dtype=torch.int32)),
        qsa=SimpleNamespace(request_ids=req_ids, query_positions=q_pos),
        inputs=SimpleNamespace(steering_scales=req_scales),
        capture_metadata=None,
    )
    dec(runtime)
    expected_scale = torch.tensor([0.25, 1.0, 0.0, 0.5, 1.0, 0.25, 0.0, 0.0], dtype=torch.float32).unsqueeze(1)
    assert fused_calls[0][0] == "L0.attn" and torch.equal(fused_calls[0][1], expected_scale)
    assert fused_calls[2][0] == "L1.attn" and fused_calls[2][1] is None

    # Missing steering_scales raises ValueError when sidecar is attached.
    runtime_missing = SimpleNamespace(
        ple=runtime.ple,
        gdn=runtime.gdn,
        qsa=runtime.qsa,
        inputs=SimpleNamespace(steering_scales=None),
        capture_metadata=None,
    )
    with pytest.raises(ValueError, match="steering_scales"):
        dec(runtime_missing)

    # 2. Row-sharded DMA prefill: Layer 0 full-half + Layer 1 sharded match reference bit-for-bit.
    g = torch.Generator().manual_seed(77)
    l0_out_a = torch.randn((half, hidden), generator=g, dtype=torch.bfloat16)
    l0_out_b = torch.randn((half, hidden), generator=g, dtype=torch.bfloat16)
    l1_out_a = torch.randn((half, hidden), generator=g, dtype=torch.bfloat16)
    l1_out_b = torch.randn((half, hidden), generator=g, dtype=torch.bfloat16)
    shard_rows_a = torch.tensor([2, 3], dtype=torch.int64)
    shard_rows_b = torch.tensor([6, 7], dtype=torch.int64)
    recorded_attn_blocks: dict[tuple[int, str], torch.Tensor] = {}

    class _RecordHC:
        def __init__(self, layer_idx: int):
            self.layer_idx = layer_idx
            self.call = 0

        def mix_runtime(self, residual, normalized=None):
            return (
                torch.zeros((residual.shape[0], hidden), dtype=torch.bfloat16),
                torch.zeros((residual.shape[0], 4), dtype=torch.bfloat16),
            )

        def combine_norm_runtime(self, residual, block, injection):
            tag = "a" if self.call == 0 else "b"
            self.call += 1
            recorded_attn_blocks[(self.layer_idx, tag)] = block.clone()
            return residual, torch.zeros_like(residual)

        def combine_runtime(self, residual, block, injection):
            return residual

    class _PassCollect:
        def __init__(self, transform):
            self.transform = transform

        def start(self, src, dependencies=(), clone=True):
            return self.transform(src)

        def finish(self, pending, dep):
            return pending

    class _FakeRowShardMoe:
        def __call__(self, mixed):
            return torch.zeros_like(mixed)

        def route_shard_runtime(self, mixed_sh):
            return SimpleNamespace(
                ids=torch.zeros((mixed_sh.shape[0], 10), dtype=torch.int32),
                weights=torch.zeros((mixed_sh.shape[0], 10), dtype=torch.float32),
            )

        def gate_shard_runtime(self, mixed_sh):
            return torch.zeros((mixed_sh.shape[0], 1), dtype=torch.bfloat16)

        def run_gathered_runtime(self, src, ids, wts, *, shared_gate=None):
            return torch.zeros((src.shape[0], hidden), dtype=torch.bfloat16)

    def _make_attn(out_a: torch.Tensor, out_b: torch.Tensor):
        state = {"n": 0}

        def _call(mixed, metadata=None, **kw):
            out = out_a if state["n"] == 0 else out_b
            state["n"] += 1
            return out

        return _call

    rs_dec = object.__new__(PreparedDecoder)
    rs_dec.weights = SimpleNamespace(steering=sidecar)
    rs_dec.steering = sidecar
    rs_dec.ple = _FakePLE()
    rs_dec.half_tokens = half
    rs_dec.shard_tokens = shard_tokens
    rs_dec.shard_rows_a = shard_rows_a
    rs_dec.shard_rows_b = shard_rows_b
    rs_dec.context_layers = ()
    rs_dec.sample = False
    rs_dec.layers = [
        (_RecordHC(0), _make_attn(l0_out_a, l0_out_b), _RecordHC(10), _FakeRowShardMoe()),
        (_RecordHC(1), _make_attn(l1_out_a, l1_out_b), _RecordHC(11), _FakeRowShardMoe()),
    ]
    rs_dec.pipelined_reductions = [
        (_PassCollect(lambda x: x), _PassCollect(lambda x: x), _PassCollect(lambda x: x), _PassCollect(lambda x: x)),
    ]
    rs_dec.row_shard_ops = [
        None,
        _RowShardLayerOps(
            ag_att_0=_PassCollect(lambda x: torch.cat((x, x), dim=0)),
            ag_att_1=_PassCollect(lambda x: torch.cat((x, x), dim=0)),
            rs_att_0=_PassCollect(lambda x: x[2:4]),
            rs_att_1=_PassCollect(lambda x: x[2:4]),
            ag_ffn_0=_PassCollect(lambda x: torch.cat((x, x), dim=0)),
            ag_ffn_1=_PassCollect(lambda x: torch.cat((x, x), dim=0)),
            rs_mlp_0=_PassCollect(lambda x: x[2:4]),
            rs_mlp_1=_PassCollect(lambda x: x[2:4]),
        ),
    ]
    rs_dec._row_shard_final_res_gather_0 = lambda x, dependencies=(): torch.cat((x, x), dim=0)
    rs_dec._row_shard_final_res_gather_1 = lambda x, dependencies=(): torch.cat((x, x), dim=0)

    gdn_meta = DeltaMetadata.allocate(1, torch.device("cpu"))
    gdn_meta.num_seqs.fill_(1)
    gdn_meta.num_tokens.fill_(tokens)
    qsa_meta = QSAMetadata.allocate(tokens=tokens, batch=1, context=64, device=torch.device("cpu"))
    qsa_meta.sequence_lengths.fill_(tokens)
    rs_runtime = SimpleNamespace(gdn=gdn_meta, qsa=qsa_meta, ple=SimpleNamespace())
    token_scale_all = torch.tensor([0.0, 0.5, 1.0, 0.25, 0.75, 0.0, 1.0, 0.5], dtype=torch.float32).unsqueeze(1)
    rs_dec._run_row_shard_dma(
        rs_runtime,
        torch.zeros((tokens, 10240), dtype=torch.bfloat16),
        None,
        steering=sidecar,
        token_scale=token_scale_all,
    )

    # Layer 0 full-half steered attention matches reference bit-for-bit.
    assert torch.equal(
        recorded_attn_blocks[(0, "a")].view(torch.uint16),
        qw_steer_attention(l0_out_a, sidecar.layers[0], token_scale_all[:half]).view(torch.uint16),
    )
    assert torch.equal(
        recorded_attn_blocks[(0, "b")].view(torch.uint16),
        qw_steer_attention(l0_out_b, sidecar.layers[0], token_scale_all[half:]).view(torch.uint16),
    )
    # Layer 1 row-sharded steered attention matches steering full output then slicing rows bit-for-bit.
    ref_l1_a = qw_steer_attention(l1_out_a, sidecar.layers[1], token_scale_all[:half])[2:4]
    ref_l1_b = qw_steer_attention(l1_out_b, sidecar.layers[1], token_scale_all[half:])[2:4]
    assert torch.equal(recorded_attn_blocks[(1, "a")].view(torch.uint16), ref_l1_a.view(torch.uint16))
    assert torch.equal(recorded_attn_blocks[(1, "b")].view(torch.uint16), ref_l1_b.view(torch.uint16))
