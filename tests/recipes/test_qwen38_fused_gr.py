# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120 TP-CUDA tests for Qwen3.8 fused GR AllReduce, addend fusion, and MXFP8 gate pre-quant."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate
from hyperflare_recipes.recipes.qwen38.hyperconnection import make_mxfp8_encoded_bases
from hyperflare_recipes.recipes.qwen38.moe import PreparedQwenMoe, PreparedSharedExpert


@pytest.mark.parametrize("rows", (1, 8, 64, 128, 2048))
def test_make_mxfp8_encoded_bases_shapes_and_padding(rows: int):
    hidden = 2560
    a_values = torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn)
    a_scales = torch.full((rows, hidden // 32), 129, dtype=torch.uint8)
    values, scale_rows, scale_mma = make_mxfp8_encoded_bases(a_values, a_scales)
    assert values is a_values
    assert scale_rows.shape == (1, rows, hidden // 32)
    m_tiles = (rows + 127) // 128
    assert scale_mma.shape == (1, m_tiles, hidden // 128, 32, 4, 4)
    assert scale_mma.dtype == torch.uint8
    # Unswizzle and verify live rows carry 129 while padded rows carry neutral UE8M0 127
    unswizzled = (
        scale_mma.view(m_tiles, hidden // 128, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(m_tiles * 128, hidden // 32)
    )
    assert torch.all(unswizzled[:rows] == 129)
    if rows < m_tiles * 128:
        assert torch.all(unswizzled[rows:] == 127)


def test_prepared_hyperconnection_gate_emit_mxfp8_lifecycle(monkeypatch):
    from b12x.gemm import hyperconnection_gate
    from b12x.preparation import FrozenMapping
    from hyperflare_recipes.components import hyperconnection_gate as gate_mod

    declared = []
    monkeypatch.setattr(gate_mod, "declare", lambda _session, reqs: declared.extend(reqs))

    rows, rank, hidden, streams = 8, 320, 2560, 4
    source = torch.zeros((rows, rank), dtype=torch.bfloat16)
    weight = torch.zeros((streams * hidden, rank), dtype=torch.bfloat16)
    normalized = torch.zeros((rows, streams * hidden), dtype=torch.bfloat16)
    output = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    workspace = torch.zeros((rows, streams * hidden), dtype=torch.bfloat16)

    gate = PreparedHyperconnectionGate(
        source,
        weight,
        normalized,
        output,
        workspace,
        session=SimpleNamespace(),
        name="layer0.attn_hc.gate",
        emit_mxfp8=True,
    )
    assert gate.emit_mxfp8 is True
    assert gate.plan.invocation == FrozenMapping({"emit_mxfp8": True})
    assert gate.a_values is not None and gate.a_scales is not None
    assert len(declared) == 1

    # functional() must release example buffers to avoid pinning VRAM
    gate.functional(session=SimpleNamespace())
    assert gate.output is None and gate.workspace is None
    assert gate.a_values is None and gate.a_scales is None
    assert gate.a_values_shape == (rows, hidden)
    assert gate.a_scales_shape == (rows, hidden // 32)

    captured = []
    monkeypatch.setattr(
        hyperconnection_gate,
        "run_mxfp8",
        lambda src, w, norm, *, out, a_values, a_scales, workspace, plan: (
            captured.append((src.shape, out.shape, a_values.shape, a_scales.shape, plan))
            or (out, a_values, a_scales)
        ),
    )
    out_t, av_t, as_t = gate.call_mxfp8(source, normalized)
    assert out_t.shape == (rows, hidden)
    assert av_t.shape == (rows, hidden) and av_t.dtype == torch.float8_e4m3fn
    assert as_t.shape == (rows, hidden // 32) and as_t.dtype == torch.uint8
    assert len(captured) == 1

    plain_gate = PreparedHyperconnectionGate(
        source,
        weight,
        normalized,
        output,
        workspace,
        session=SimpleNamespace(),
        name="layer0.plain.gate",
        emit_mxfp8=False,
    ).functional(session=SimpleNamespace())
    with pytest.raises(ValueError, match="emit_mxfp8=True"):
        plain_gate.call_mxfp8(source, normalized)


def test_prepared_hyperconnection_gate_sm120_triton_gating(monkeypatch):
    """SM120 Triton HC gate activates only for BF16 non-MXFP8 M=1 (with projected_down) and M>=1024; b12x fuses ScaledSilu."""
    from b12x.preparation import FrozenMapping
    from hyperflare_recipes.components import hyperconnection_gate as gate_mod

    declared = []
    warmed = []
    monkeypatch.setattr(gate_mod, "declare", lambda _session, reqs: declared.extend(reqs))
    monkeypatch.setattr(gate_mod, "warmup_triton", lambda fn, args, grid, **kw: warmed.append((fn, grid, kw)))

    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16, dev_type="cuda", row_stride=None):
            self.shape = shape
            self.dtype = dtype
            self.device = SimpleNamespace(type=dev_type)
            self._row_stride = shape[1] if row_stride is None else row_stride

        def __getitem__(self, item):
            return self

        def contiguous(self):
            return self

        def is_contiguous(self):
            return self._row_stride == self.shape[1]

        def stride(self, dim):
            return 1 if dim == 1 else self._row_stride

    rank, hidden, streams = 320, 2560, 4
    weight = _FakeCudaTensor((streams * hidden, rank))

    def _make(rows, *, emit_mxfp8=False, projected_down=None, capability=(12, 0)):
        declared.clear()
        warmed.clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: capability)
        src = _FakeCudaTensor((rows, rank))
        norm = _FakeCudaTensor((rows, streams * hidden))
        out = _FakeCudaTensor((rows, hidden))
        ws = _FakeCudaTensor((rows, streams * hidden))
        if emit_mxfp8 or capability != (12, 0):
            src = torch.zeros((rows, rank), dtype=torch.bfloat16)
            norm = torch.zeros((rows, streams * hidden), dtype=torch.bfloat16)
            out = torch.zeros((rows, hidden), dtype=torch.bfloat16)
            ws = torch.zeros((rows, streams * hidden), dtype=torch.bfloat16)
            w = torch.zeros((streams * hidden, rank), dtype=torch.bfloat16)
        else:
            w = weight
        return PreparedHyperconnectionGate(
            src, w, norm, out, ws, session=SimpleNamespace(), name="hc.gate",
            emit_mxfp8=emit_mxfp8, projected_down=projected_down,
        )

    # 1. SM120 M=1 with projected_down -> triton_m1_gemv, fuses_scaled_silu=True, no b12x plan
    g_m1 = _make(1, projected_down=_FakeCudaTensor((1, rank)))
    assert g_m1.implementation == "triton_m1_gemv"
    assert g_m1.fuses_scaled_silu is True
    assert g_m1.plan is None
    assert len(warmed) == 1 and warmed[0][1] == (hidden // 4,)
    assert len(declared) == 0

    # 2. SM120 M=64 stays on b12x (faster than triton_bptr_4acc inside CUDA graphs)
    #    with separate ScaledSilu so projection_gate stays on its 1-kernel fast path
    g_64 = _make(64, projected_down=_FakeCudaTensor((64, rank), row_stride=336))
    assert g_64.implementation == "b12x"
    assert g_64.fuses_scaled_silu is False
    assert g_64.plan is not None
    assert g_64.plan.invocation == FrozenMapping()
    assert len(declared) == 1 and len(warmed) == 0

    # 3. SM120 M=1024 and M=4096 -> triton_bptr_4acc with EVICT_NORM=(rows >= 4096)
    g_1024 = _make(1024)
    assert g_1024.implementation == "triton_bptr_4acc"
    assert g_1024.fuses_scaled_silu is False
    assert g_1024.plan is None
    assert len(warmed) == 1 and warmed[0][2]["EVICT_NORM"] is False

    g_4096 = _make(4096)
    assert g_4096.implementation == "triton_bptr_4acc"
    assert warmed[0][2]["EVICT_NORM"] is True

    # 4. emit_mxfp8=True stays on b12x with separate ScaledSilu
    proj_64 = torch.zeros((64, 336), dtype=torch.bfloat16)[:, :rank]
    g_mx = _make(64, emit_mxfp8=True, projected_down=proj_64)
    assert g_mx.implementation == "b12x"
    assert g_mx.fuses_scaled_silu is False
    assert g_mx.plan is not None
    assert g_mx.plan.invocation == FrozenMapping({"emit_mxfp8": True})
    assert len(declared) == 1 and len(warmed) == 0

    # 5. Non-SM120 (e.g. SM103) stays on b12x
    src_cpu = torch.zeros((2048, rank), dtype=torch.bfloat16)
    w_cpu = torch.zeros((streams * hidden, rank), dtype=torch.bfloat16)
    norm_cpu = torch.zeros((2048, streams * hidden), dtype=torch.bfloat16)
    out_cpu = torch.zeros((2048, hidden), dtype=torch.bfloat16)
    ws_cpu = torch.zeros((2048, streams * hidden), dtype=torch.bfloat16)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    declared.clear()
    warmed.clear()
    g_sm103 = PreparedHyperconnectionGate(
        src_cpu, w_cpu, norm_cpu, out_cpu, ws_cpu, session=SimpleNamespace(), name="hc.gate",
    )
    assert g_sm103.implementation == "b12x"
    assert g_sm103.plan is not None and len(warmed) == 0


def test_prepared_hyperconnection_mix_runtime_mxfp8_skips_scaled_silu_when_fused():
    from hyperflare_recipes.recipes.qwen38.hyperconnection import PreparedHyperconnection

    rows, lowrank, hidden = 8, 320, 2560
    projected = torch.randn((rows, 336), dtype=torch.bfloat16)
    normalized = torch.randn((rows, 4 * hidden), dtype=torch.bfloat16)
    residual = torch.zeros_like(normalized)
    out_dummy = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    av_dummy = torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn)
    as_dummy = torch.full((rows, hidden // 32), 127, dtype=torch.uint8)

    seen = []

    class _FakeGate:
        fuses_scaled_silu = True

        def call_mxfp8(self, source, norm):
            seen.append((source.shape, source.stride(), norm is normalized))
            return out_dummy, av_dummy, as_dummy

    hc_inst = object.__new__(PreparedHyperconnection)
    hc_inst.emit_mxfp8 = True
    hc_inst.tokens = rows
    hc_inst.lowrank = lowrank
    hc_inst.has_injection = True
    hc_inst.down = lambda _norm: projected
    hc_inst.gate = _FakeGate()
    hc_inst.plans = {}  # scaled_silu must not be looked up when fused

    mixed, injection, av, asc = hc_inst.mix_runtime_mxfp8(residual, normalized=normalized)
    assert mixed is out_dummy and av is av_dummy and asc is as_dummy
    assert injection.shape == (rows, 4)
    assert seen == [((rows, lowrank), (336, 1), True)]


def test_prepared_hyperconnection_down_fuses_scaled_silu_and_pdl_gating(monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import hyperconnection as hc_mod

    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16, row_stride=None):
            self.shape = shape
            self.dtype = dtype
            self.device = torch.device("cuda", 0)
            self._row_stride = shape[-1] if row_stride is None else row_stride

        def stride(self, dim=None):
            if dim is None:
                return (self._row_stride, 1) if len(self.shape) == 2 else (1,)
            return 1 if dim == 1 else self._row_stride

        def __getitem__(self, _item):
            return self

    seen_down = []
    seen_gate = []
    seen_ops = []

    class _FakeUnquantizedProjection:
        def __init__(self, _inp, _w, _out, **kw):
            seen_down.append(kw)

    class _FakeGate:
        fuses_scaled_silu = False

        def __init__(self, source, *_args, **kw):
            seen_gate.append((source, kw))

    monkeypatch.setattr(hc_mod, "UnquantizedProjection", _FakeUnquantizedProjection)
    monkeypatch.setattr(hc_mod, "PreparedHyperconnectionGate", _FakeGate)
    monkeypatch.setattr(hc_mod, "normalization_gain", lambda _m: _FakeCudaTensor((10240,), torch.float32))
    monkeypatch.setattr(hc_mod, "packed_down_projection", lambda _m: _FakeCudaTensor((336, 10240)))
    monkeypatch.setattr(hc_mod, "declare", lambda _s, reqs: None)
    monkeypatch.setattr(hc_mod, "register_finalizer", lambda _s, _fn: None)
    monkeypatch.setattr(
        hc_mod.hc,
        "plan",
        lambda _caps, invocation: (
            seen_ops.append(invocation["operation"])
            or SimpleNamespace(request=lambda **_kw: SimpleNamespace())
        ),
    )

    def _run_case(tokens, *, capability=(12, 0), down_consumer_pdl=True):
        seen_down.clear()
        seen_gate.clear()
        seen_ops.clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: capability)
        proj_down = _FakeCudaTensor((tokens, 320), row_stride=336)
        bottleneck = _FakeCudaTensor((tokens, 320))
        scratch = SimpleNamespace(
            normalized=_FakeCudaTensor((tokens, 10240)),
            bottleneck=bottleneck,
            projected_down=proj_down,
            down_and_injection=_FakeCudaTensor((tokens, 336)),
            injection_logits=_FakeCudaTensor((tokens, 4)),
            block_input=_FakeCudaTensor((tokens, 2560)),
            gate_workspace=_FakeCudaTensor((tokens, 10240)),
            gate_logits=None,
            priming_arguments=lambda *_a: {
                "grouped_rmsnorm": (),
                "scaled_silu": (),
                "combine": (),
            },
        )
        module = SimpleNamespace(
            hc_count=4,
            hidden_size=2560,
            hc_norm=SimpleNamespace(eps=1e-6),
            input_mix_weight_down=SimpleNamespace(weight=_FakeCudaTensor((320, 10240))),
            input_mix_weight_up=SimpleNamespace(weight=_FakeCudaTensor((10240, 320))),
            block_inject_weight=_FakeCudaTensor((4, 10240)),
        )
        inst = hc_mod.PreparedHyperconnection(
            module,
            scratch,
            priming_state=_FakeCudaTensor((tokens, 10240)),
            session=SimpleNamespace(),
            name="layer0.mlp_hc",
            down_consumer_pdl=down_consumer_pdl,
        )
        return inst, seen_down[-1], seen_gate[-1], list(seen_ops), proj_down, bottleneck

    # SM120 M=1: consumer_pdl=True, down_fuses_scaled_silu=False (M=1 uses triton_m1_gemv)
    inst, down_kw, (g_src, _), ops, _pd, bn = _run_case(1)
    assert inst.down_fuses_scaled_silu is False
    assert down_kw["consumer_pdl"] is True
    assert down_kw["epilogue_scaled_silu_cols"] == 0
    assert g_src is bn and "scaled_silu" in ops

    # SM120 M=8: both consumer_pdl=True and down_fuses_scaled_silu=True
    inst, down_kw, (g_src, _), ops, pd, _bn = _run_case(8)
    assert inst.down_fuses_scaled_silu is True
    assert down_kw["consumer_pdl"] is True
    assert down_kw["epilogue_scaled_silu_cols"] == 320
    assert down_kw["epilogue_scaled_silu_scale"] == 0.25
    assert g_src is pd and "scaled_silu" not in ops

    # SM120 M=32: down_fuses_scaled_silu=True, consumer_pdl=False (avoids M=32 cluster spill)
    inst, down_kw, (g_src, _), ops, pd, _bn = _run_case(32)
    assert inst.down_fuses_scaled_silu is True
    assert down_kw["consumer_pdl"] is False
    assert down_kw["epilogue_scaled_silu_cols"] == 320
    assert g_src is pd and "scaled_silu" not in ops

    # SM120 M=64 and non-SM120 M=8: both disabled
    inst, down_kw, (g_src, _), ops, _pd, bn = _run_case(64)
    assert inst.down_fuses_scaled_silu is False and down_kw["consumer_pdl"] is False
    assert g_src is bn and "scaled_silu" in ops

    inst, down_kw, (g_src, _), ops, _pd, bn = _run_case(8, capability=(10, 3))
    assert inst.down_fuses_scaled_silu is False and down_kw["consumer_pdl"] is False
    assert g_src is bn and "scaled_silu" in ops


def test_qwen_moe_split_output_matches_combined_and_guards_reduces_into_shared():
    torch.manual_seed(0)
    tokens, hidden = 8, 2560
    source = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    projected = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    gate = torch.randn((tokens, 1), dtype=torch.bfloat16)
    routed_val = torch.randn((tokens, hidden), dtype=torch.bfloat16)

    moe = object.__new__(PreparedQwenMoe)
    moe.concurrent_shared = None
    moe.shared = SimpleNamespace(
        project_runtime=lambda src, encoded_bases=None: (projected, gate),
        finish_runtime=PreparedSharedExpert.finish_runtime,
    )
    moe.router_projection = lambda src: torch.zeros((tokens, 512), dtype=torch.bfloat16)
    moe.routing = lambda logits: SimpleNamespace(
        ids=torch.zeros((tokens, 10), dtype=torch.int32),
        weights=torch.full((tokens, 10), 0.1, dtype=torch.float32),
    )
    class _FakeExperts:
        reduces_into_shared = False
        accepts_prequant_mxfp8 = True

        def __init__(self):
            self.last_kwargs = None

        def __call__(self, src, ids, weights, **kw):
            self.last_kwargs = kw
            return routed_val

    moe.experts = _FakeExperts()
    combined = moe(source)
    av = torch.zeros((tokens, hidden), dtype=torch.float8_e4m3fn)
    asc = torch.full((tokens, hidden // 32), 127, dtype=torch.uint8)
    routed, shared = moe(source, split_output=True, prequant_a_values=av, prequant_a_scales=asc)
    assert torch.equal(routed, routed_val)
    assert torch.equal((routed + shared).to(torch.bfloat16), combined)
    assert moe.experts.last_kwargs["prequant_a_values"].dtype == torch.uint8
    assert moe.experts.last_kwargs["prequant_a_values"].data_ptr() == av.data_ptr()
    assert moe.experts.last_kwargs["prequant_a_scales"].dtype == torch.uint8
    assert moe.experts.last_kwargs["prequant_a_scales"].data_ptr() == asc.data_ptr()

    # Guard when routed experts reduce directly into shared (SM103 path)
    moe.experts.reduces_into_shared = True
    with pytest.raises(ValueError, match="split_output"):
        moe(source, split_output=True)


def test_qwen_decoder_fused_reduction_wiring_and_fallback(monkeypatch):
    """Verify PreparedDecoder.__call__ routes through fused GR reductions and addend=shared."""
    from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder

    tokens, hidden = 8, 2560
    trace = []

    class _FakeHC:
        def __init__(self, label):
            self.label = label

        def mix_runtime_mxfp8(self, residual, normalized=None):
            trace.append(("mix", self.label, normalized is not None))
            return (
                torch.zeros((tokens, hidden), dtype=torch.bfloat16),
                torch.zeros((tokens, 4), dtype=torch.bfloat16),
                None,
                None,
            )

        def mix_runtime(self, residual, normalized=None):
            return torch.zeros((tokens, hidden), dtype=torch.bfloat16), None

        def combine_runtime(self, residual, block, injection):
            trace.append(("combine", self.label))
            return residual

        def combine_norm_runtime(self, residual, block, injection):
            trace.append(("combine_norm", self.label))
            return residual, torch.zeros_like(residual)

    class _FakeFused:
        def __init__(self, label, *, emit_norm=True, has_addend=False, has_steering=False):
            self.label = label
            self.emit_norm = emit_norm
            self.has_addend = has_addend
            self.has_steering = has_steering

        def __call__(self, x, residual, injection, *, input_addend=None, steering_token_scale=None):
            trace.append(
                (
                    "fused",
                    self.label,
                    self.emit_norm,
                    input_addend is not None,
                    steering_token_scale is not None,
                )
            )
            return residual, (torch.zeros_like(residual) if self.emit_norm else None)

    class _FakeMoe:
        def __call__(self, mixed, *, split_output=False, **kw):
            trace.append(("moe", split_output))
            if split_output:
                return (
                    torch.zeros((tokens, hidden), dtype=torch.bfloat16),
                    torch.zeros((tokens, hidden), dtype=torch.bfloat16),
                )
            return torch.zeros((tokens, hidden), dtype=torch.bfloat16)

    class _FakePLE:
        def __init__(self):
            self.embedding_lookup = SimpleNamespace(publish=lambda _p: None)

        def publish_lookahead(self, _p):
            return None

        def __call__(self, res, ple, part):
            return torch.zeros_like(res)

    class _FakeAttention:
        def __init__(self, *, accepts_input_encoded=False):
            self.accepts_input_encoded = accepts_input_encoded

        def __call__(self, mixed, *a, **kw):
            trace.append(("attn", kw.get("input_encoded") is not None))
            return torch.zeros((tokens, hidden), dtype=torch.bfloat16)

    dec = object.__new__(PreparedDecoder)
    dec.ple = _FakePLE()
    dec.embedding = lambda **kw: torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    dec.embedding_injection = None
    dec.record_layout = None
    dec.context_capture = None
    dec.context_layers = ()
    dec.pipelined_prefill = False
    dec.layer_outputs = None
    dec.sample = True
    dec.scoring = None
    dec.sampler = None
    dec.steering = None
    dec.reductions = []
    dec.layers = [
        (
            _FakeHC(f"L{i}.attn"),
            _FakeAttention(accepts_input_encoded=False),
            _FakeHC(f"L{i}.mlp"),
            _FakeMoe(),
        )
        for i in range(2)
    ]
    dec.fused_reductions = [
        (
            _FakeFused("L0.attn", emit_norm=True, has_steering=True),
            _FakeFused("L0.mlp", emit_norm=False, has_addend=True),
        ),
        (
            _FakeFused("L1.attn", emit_norm=True, has_steering=False),
            _FakeFused("L1.mlp", emit_norm=True, has_addend=True),
        ),
    ]
    dec.final_mixer = _FakeHC("final")
    dec.state = SimpleNamespace(finish_runtime=lambda rt, h, res: h[:1])
    dec.lm_head = lambda sample: torch.zeros((1, 16), dtype=torch.bfloat16)

    runtime = SimpleNamespace(
        ple=SimpleNamespace(token_ids=torch.zeros(tokens, dtype=torch.int64)),
        gdn=SimpleNamespace(num_tokens=torch.tensor([tokens], dtype=torch.int32)),
        qsa=SimpleNamespace(),
        capture_metadata=None,
        token_steering_scale=torch.ones((tokens, 1), dtype=torch.float32),
    )
    dec(runtime)

    assert ("fused", "L0.attn", True, False, True) in trace
    assert ("moe", True) in trace
    assert ("fused", "L0.mlp", False, True, False) in trace
    assert ("fused", "L1.attn", True, False, False) in trace
    assert ("fused", "L1.mlp", True, True, False) in trace
    # Layer 1 attn mix receives normalized=None because PLE injected at layer 1
    assert ("mix", "L1.attn", False) in trace
    # Layer 1 mlp mix reuses normalized emitted by L1.attn fused reduction
    assert ("mix", "L1.mlp", True) in trace

    # Verify non-fused fallback path with addend=shared and steering sidecar
    trace.clear()

    class _FakeAllReduce:
        def __init__(self, label, *, has_addend=False):
            self.label = label
            self.fused_addend = has_addend

        def __call__(self, x, addend=None):
            trace.append(("allreduce", self.label, addend is not None))
            return x if addend is None else (x + addend)

    dec.fused_reductions = []
    dec.reductions = [
        (_FakeAllReduce("L0.attn"), _FakeAllReduce("L0.mlp", has_addend=True)),
        (_FakeAllReduce("L1.attn"), _FakeAllReduce("L1.mlp", has_addend=True)),
    ]
    dec.steering = SimpleNamespace(
        layers={
            0: SimpleNamespace(
                basis=torch.zeros((2, hidden), dtype=torch.float32),
                strength=0.5,
            )
        }
    )
    dec(runtime)

    assert ("allreduce", "L0.attn", False) in trace
    assert ("combine_norm", "L0.attn") in trace
    assert ("allreduce", "L0.mlp", True) in trace
    assert ("combine", "L0.mlp") in trace
    assert ("combine_norm", "L1.mlp") in trace


def test_qwen_moe_prequant_forwarding_casts_uint8_only_when_supported():
    """Verify PreparedQwenMoe forwards uint8 prequant views only when experts accept them."""
    from hyperflare_recipes.recipes.qwen38.moe import PreparedQwenMoe

    tokens, hidden = 8, 2560
    captured = []

    moe = object.__new__(PreparedQwenMoe)
    moe.concurrent_shared = None
    moe.shared = SimpleNamespace(
        project_runtime=lambda src, encoded_bases=None: (
            torch.zeros((tokens, hidden), dtype=torch.bfloat16),
            torch.zeros((tokens, 1), dtype=torch.bfloat16),
        ),
        finish_runtime=lambda proj, gate, routed=None: proj if routed is None else proj + routed,
    )
    moe.router_projection = lambda src: torch.zeros((tokens, 512), dtype=torch.bfloat16)
    moe.routing = lambda logits: SimpleNamespace(
        ids=torch.zeros((tokens, 8), dtype=torch.int32),
        weights=torch.zeros((tokens, 8), dtype=torch.float32),
    )

    def _fake_experts(src, ids, weights, **kw):
        captured.append(kw)
        return torch.zeros((tokens, hidden), dtype=torch.bfloat16)

    moe.experts = _fake_experts
    src = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    av = torch.zeros((tokens, hidden), dtype=torch.float8_e4m3fn)
    asc = torch.full((tokens, hidden // 32), 127, dtype=torch.uint8)

    moe._experts_accept_prequant = False
    moe(src, prequant_a_values=av, prequant_a_scales=asc)
    assert captured[-1] == {}

    moe._experts_accept_prequant = True
    moe(src, prequant_a_values=av, prequant_a_scales=asc)
    assert captured[-1]["prequant_a_values"].dtype == torch.uint8
    assert captured[-1]["prequant_a_scales"].dtype == torch.uint8
    assert captured[-1]["prequant_a_values"].shape == (tokens, hidden)


def _tp2_prepared_fused_gr_worker(rank: int, port: int, queue):
    from datetime import timedelta
    import traceback

    import torch.distributed as dist
    from b12x.norm.hyperconnection import reference as hc_ref
    from hyperflare_recipes.components.collectives import (
        PreparedAllReduce,
        create_all_reduce_runtime,
    )
    from hyperflare_recipes.components.hyperconnection_overlap import (
        PreparedFusedGrAllReduceCombineNorm,
    )
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=2),
    )
    runtime = None
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        runtime = create_all_reduce_runtime(
            dist.group.WORLD, device, max_tokens=64, hidden_size=2560
        )
        tokens, hidden = 8, 2560
        ar_in = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        ar_out = torch.empty_like(ar_in)
        ar_result = torch.empty_like(ar_in)
        x_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        a_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        res_buf = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16, device=device)
        packed_buf = torch.zeros((tokens, 336), dtype=torch.bfloat16, device=device)
        logits_buf = packed_buf[:, 320:324]
        nw_buf = torch.ones((4 * hidden,), dtype=torch.float32, device=device)
        basis_gen = torch.Generator(device="cpu").manual_seed(707)
        q, _ = torch.linalg.qr(torch.randn((hidden, 2), generator=basis_gen, dtype=torch.float32))
        basis_cpu = q.T.contiguous()
        basis_buf = basis_cpu.to(device)
        tscale_cpu = torch.tensor(
            [0.0 if i % 2 == 0 else 1.0 for i in range(tokens)], dtype=torch.float32
        ).unsqueeze(1)
        tscale_buf = tscale_cpu.to(device)
        comb_out = torch.empty_like(res_buf)
        norm_out = torch.empty_like(res_buf)

        with RecordedPreparationSession(
            device=device,
            checkpoint="qwen38-fused-gr",
            workload_schema="tp2-fused-gr-addend-steering",
            numerical_policy="bf16-fp32",
            coordinator=coordinator,
            compile_workers=2,
        ) as session:
            # Share the single-channel PCIe runtime between a standalone PreparedAllReduce
            # (slot_bias=0) and PreparedFusedGrAllReduceCombineNorm (slot_bias=1) to verify
            # Lamport double-buffer epoch interoperability inside one captured CUDA graph.
            standalone_ar = PreparedAllReduce(
                ar_in,
                ar_out,
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name="standalone_ar",
            ).functional(session=session)
            op = PreparedFusedGrAllReduceCombineNorm(
                res_buf,
                runtime=runtime,
                session=session,
                hidden=hidden,
                streams=4,
                norm_weight=nw_buf,
                norm_eps=1e-6,
                zero_centered=False,
                emit_norm=True,
                has_addend=True,
                steering_basis=basis_buf,
                steering_strength=0.6,
                release_dependents=True,
            ).functional(session=session)
            session.tune(show_progress=False)

            def forward():
                ar_result.copy_(standalone_ar(ar_in))
                c, n = op(
                    x_buf,
                    res_buf,
                    logits_buf,
                    input_addend=a_buf,
                    steering_token_scale=tscale_buf,
                )
                comb_out.copy_(c)
                norm_out.copy_(n)

            compiled = compile_forward(forward)

            # Warmup eager compiled execution, then capture and replay across Lamport epochs.
            gen = torch.Generator().manual_seed(99)
            ar_all = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) for _ in range(2)]
            x_all = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) for _ in range(2)]
            a_all = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) for _ in range(2)]
            res_cpu = torch.randn((tokens, 4 * hidden), generator=gen, dtype=torch.bfloat16)
            packed_cpu = torch.randn((tokens, 336), generator=gen, dtype=torch.bfloat16)
            nw_cpu = torch.randn((4 * hidden,), generator=gen, dtype=torch.float32)

            ar_in.copy_(ar_all[rank])
            x_buf.copy_(x_all[rank])
            a_buf.copy_(a_all[rank])
            res_buf.copy_(res_cpu)
            packed_buf.copy_(packed_cpu)
            nw_buf.copy_(nw_cpu)
            torch.cuda.synchronize(device)
            dist.barrier()
            compiled()
            torch.cuda.synchronize(device)

            ar_ref = (ar_all[0].float() + ar_all[1].float()).to(torch.bfloat16)
            torch.testing.assert_close(ar_result.cpu(), ar_ref, rtol=1e-2, atol=1e-2)
            comb_ref, norm_ref = hc_ref.fused_allreduce_combine_norm(
                x_all,
                res_cpu,
                packed_cpu[:, 320:324],
                nw_cpu,
                streams=4,
                eps=1e-6,
                zero_centered=False,
                emit_norm=True,
                rank_addends=a_all,
                steering_basis=basis_cpu,
                steering_token_scale=tscale_cpu,
                steering_strength=0.6,
            )
            torch.testing.assert_close(comb_out.cpu(), comb_ref, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(norm_out.cpu(), norm_ref, rtol=2e-2, atol=2e-2)

            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            graph = torch.cuda.CUDAGraph()
            dist.barrier()
            with runtime.capture(stream=stream), session.capture(), torch.cuda.graph(graph, stream=stream):
                compiled()
            stream.synchronize()
            session.freeze()

            for step in range(4):
                gen = torch.Generator().manual_seed(200 + step)
                ar_all = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) for _ in range(2)]
                x_all = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) for _ in range(2)]
                a_all = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) for _ in range(2)]
                res_cpu = torch.randn((tokens, 4 * hidden), generator=gen, dtype=torch.bfloat16)
                packed_cpu = torch.randn((tokens, 336), generator=gen, dtype=torch.bfloat16)
                nw_cpu = torch.randn((4 * hidden,), generator=gen, dtype=torch.float32)
                ar_in.copy_(ar_all[rank])
                x_buf.copy_(x_all[rank])
                a_buf.copy_(a_all[rank])
                res_buf.copy_(res_cpu)
                packed_buf.copy_(packed_cpu)
                nw_buf.copy_(nw_cpu)
                torch.cuda.synchronize(device)
                dist.barrier()
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                ar_ref = (ar_all[0].float() + ar_all[1].float()).to(torch.bfloat16)
                torch.testing.assert_close(ar_result.cpu(), ar_ref, rtol=1e-2, atol=1e-2)
                comb_ref, norm_ref = hc_ref.fused_allreduce_combine_norm(
                    x_all,
                    res_cpu,
                    packed_cpu[:, 320:324],
                    nw_cpu,
                    streams=4,
                    eps=1e-6,
                    zero_centered=False,
                    emit_norm=True,
                    rank_addends=a_all,
                    steering_basis=basis_cpu,
                    steering_token_scale=tscale_cpu,
                    steering_strength=0.6,
                )
                torch.testing.assert_close(comb_out.cpu(), comb_ref, rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(norm_out.cpu(), norm_ref, rtol=2e-2, atol=2e-2)
        queue.put((rank, None))
    except BaseException:
        queue.put((rank, traceback.format_exc()))
    finally:
        if runtime is not None:
            runtime.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or torch.cuda.get_device_capability(0)[0] < 12,
    reason="requires FLARE_RUN_CUDA_TESTS=1, FLARE_RUN_TP_CUDA_TESTS=1, and >=2 SM120+ GPUs",
)
def test_tp2_prepared_fused_gr_allreduce_cuda():
    """End-to-end TP2 SM120 parity for PreparedFusedGrAllReduceCombineNorm."""
    import socket
    import torch.multiprocessing as mp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    mp.spawn(_tp2_prepared_fused_gr_worker, args=(port, queue), nprocs=2, join=True)
    for _ in range(2):
        rank, err = queue.get()
        assert err is None, f"rank {rank} failed: {err}"
