# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120 TP-CUDA tests for Qwen3.8/Qwen4 fused GR AllReduce, addend fusion, and MXFP8 gate pre-quant."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.gated_delta import PreparedGDN
from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate
from hyperflare_recipes.recipes.qwen38.attention import PreparedAttention
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY, QWEN38_GEOMETRY
from hyperflare_recipes.recipes.qwen38.hyperconnection import make_mxfp8_encoded_bases
from hyperflare_recipes.recipes.qwen38.moe import PreparedQwenMoe, PreparedSharedExpert


def _requires_sm120_plus_cuda() -> None:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("requires SM120+ GPU")


def _requires_sm120_cuda() -> None:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    if torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("requires SM120 GPU")


def _requires_tp2_fused_gr_cuda() -> None:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 and FLARE_RUN_TP_CUDA_TESTS=1")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires >=2 CUDA devices")
    if not all(torch.cuda.get_device_capability(i)[0] >= 12 for i in (0, 1)):
        pytest.skip("requires SM120+ GPUs on ranks 0 and 1")
    if not (torch.cuda.can_device_access_peer(0, 1) and torch.cuda.can_device_access_peer(1, 0)):
        pytest.skip("requires bidirectional PCIe P2P access between GPUs 0 and 1")
    from b12x.norm.hyperconnection import supports_fused_allreduce_combine_norm

    for ordinal in (0, 1):
        if not supports_fused_allreduce_combine_norm(
            torch.device("cuda", ordinal), 8, 2560, torch.float32, 2
        ):
            pytest.skip(f"GPU {ordinal} does not support fused GR AllReduce + CombineNorm")


@pytest.mark.parametrize("hidden", (2048, 2560))
@pytest.mark.parametrize("rows", (1, 8, 64, 128, 2048))
def test_make_mxfp8_encoded_bases_shapes_and_padding(hidden: int, rows: int):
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

    rows, rank, hidden, streams = 64, 320, 2560, 4
    source = torch.zeros((rows, rank), dtype=torch.bfloat16)
    weight = torch.zeros((streams * hidden, rank), dtype=torch.bfloat16)
    normalized = torch.zeros((rows, streams * hidden), dtype=torch.bfloat16)
    output = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    workspace = torch.zeros((rows, streams * hidden), dtype=torch.bfloat16)

    # Even with allow_triton_gate=True, emit_mxfp8=True must select b12x hyperconnection_gate.
    gate = PreparedHyperconnectionGate(
        source,
        weight,
        normalized,
        output,
        workspace,
        session=SimpleNamespace(),
        name="layer0.attn_hc.gate",
        allow_triton_gate=True,
        emit_mxfp8=True,
    )
    assert gate.emit_mxfp8 is True
    assert gate.implementation is None
    assert gate.plan is not None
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

    # Shared priming a_values/a_scales reuse across gates avoids per-layer priming allocation.
    shared_av = torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn)
    shared_as = torch.full((rows, hidden // 32), 127, dtype=torch.uint8)
    gate_a = PreparedHyperconnectionGate(
        source,
        weight,
        normalized,
        output,
        workspace,
        session=SimpleNamespace(),
        name="layer0.shared_a.gate",
        emit_mxfp8=True,
        a_values=shared_av,
        a_scales=shared_as,
    )
    gate_b = PreparedHyperconnectionGate(
        source,
        weight,
        normalized,
        output,
        workspace,
        session=SimpleNamespace(),
        name="layer1.shared_b.gate",
        emit_mxfp8=True,
        a_values=shared_av,
        a_scales=shared_as,
    )
    assert gate_a.a_values is shared_av and gate_b.a_values is shared_av
    assert gate_a.a_scales is shared_as and gate_b.a_scales is shared_as
    with pytest.raises(ValueError, match="require emit_mxfp8=True"):
        PreparedHyperconnectionGate(
            source,
            weight,
            normalized,
            output,
            workspace,
            session=SimpleNamespace(),
            name="layer0.bad_plain.gate",
            emit_mxfp8=False,
            a_values=shared_av,
        )
    with pytest.raises(ValueError, match="a_values requires"):
        PreparedHyperconnectionGate(
            source,
            weight,
            normalized,
            output,
            workspace,
            session=SimpleNamespace(),
            name="layer0.bad_shape.gate",
            emit_mxfp8=True,
            a_values=torch.zeros((rows, hidden // 2), dtype=torch.float8_e4m3fn),
        )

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


def test_qwen_moe_combine_output_false_matches_combined_and_guards_reduces_into_shared():
    torch.manual_seed(0)
    tokens, hidden = 8, 2560
    source = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    projected = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    gate = torch.randn((tokens, 1), dtype=torch.bfloat16)
    routed_val = torch.randn((tokens, hidden), dtype=torch.bfloat16)

    moe = object.__new__(PreparedQwenMoe)
    moe.concurrent_shared = None
    moe.shared = SimpleNamespace(
        accepts_input_encoded=False,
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
    routed, shared = moe(
        source,
        combine_output=False,
        prequant_a_values=av,
        prequant_a_scales=asc,
    )
    assert torch.equal(routed, routed_val)
    assert torch.equal((routed + shared).to(torch.bfloat16), combined)
    assert moe.experts.last_kwargs["prequant_a_values"].dtype == torch.uint8
    assert moe.experts.last_kwargs["prequant_a_values"].data_ptr() == av.data_ptr()
    assert moe.experts.last_kwargs["prequant_a_scales"].dtype == torch.uint8
    assert moe.experts.last_kwargs["prequant_a_scales"].data_ptr() == asc.data_ptr()

    # Guard when routed experts reduce directly into shared (SM103 path)
    moe.experts.reduces_into_shared = True
    with pytest.raises(ValueError, match="combine_output=False"):
        moe(source, combine_output=False)


def test_qwen_moe_prequant_forwarding_casts_uint8_only_when_supported(monkeypatch):
    """Verify PreparedQwenMoe forwards uint8 prequant views only when experts accept them and stays SM103-safe."""
    from hyperflare_recipes.recipes.qwen38 import moe as qmoe

    tokens, hidden = 8, 2560
    captured = []

    moe = object.__new__(PreparedQwenMoe)
    moe.concurrent_shared = None
    moe.shared = SimpleNamespace(
        accepts_input_encoded=False,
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

    class _FakeExperts:
        accepts_prequant_mxfp8 = False

        def __call__(self, src, ids, weights, **kw):
            captured.append(kw)
            return torch.zeros((tokens, hidden), dtype=torch.bfloat16)

    moe.experts = _FakeExperts()
    src = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    av = torch.zeros((tokens, hidden), dtype=torch.float8_e4m3fn)
    asc = torch.full((tokens, hidden // 32), 127, dtype=torch.uint8)

    moe(src, prequant_a_values=av, prequant_a_scales=asc)
    assert captured[-1] == {}

    moe.experts.accepts_prequant_mxfp8 = True
    moe(src, prequant_a_values=av, prequant_a_scales=asc)
    assert captured[-1]["prequant_a_values"].dtype == torch.uint8
    assert captured[-1]["prequant_a_scales"].dtype == torch.uint8
    assert captured[-1]["prequant_a_values"].shape == (tokens, hidden)

    # Negative regression: SM103-like experts whose .plan._prepared.state lacks .config must not
    # register a finalizer calling supports_prequant_mxfp8 or crash during session finalization.
    finalizers = []
    monkeypatch.setattr(
        qmoe, "register_finalizer", lambda _s, fn, **_kw: finalizers.append(fn)
    )

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.plan = object()

    class _Sm103LikeExperts:
        reduces_into_shared = False

        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace(_prepared=SimpleNamespace(state=object()))

        def __call__(self, src_in, ids, weights, **kw):
            captured.append(kw)
            return torch.zeros((tokens, hidden), dtype=torch.bfloat16)

    monkeypatch.setattr(qmoe, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(qmoe, "PreparedRouter", _StubOp)
    monkeypatch.setattr(qmoe, "PreparedSharedExpert", _StubOp)
    monkeypatch.setattr(qmoe, "PreparedRoutedExperts", _Sm103LikeExperts)

    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    scratch = qmoe.QwenMoeScratch.allocate(tokens, "cpu", intermediate=320)
    weights = SimpleNamespace(
        router=torch.zeros((512, hidden), dtype=torch.bfloat16),
        experts=SimpleNamespace(num_experts=512, hidden_size=hidden, intermediate_size=320),
        shared=SimpleNamespace(),
        experts_a4_prefill=False,
    )
    sm103_moe = qmoe.PreparedQwenMoe(
        source, weights, session=SimpleNamespace(), name="sm103.moe", scratch=scratch
    )
    for fn in finalizers:
        fn()
    sm103_moe.shared = moe.shared
    sm103_moe.router_projection = moe.router_projection
    sm103_moe.routing = moe.routing
    sm103_moe(source, prequant_a_values=av, prequant_a_scales=asc)
    assert captured[-1] == {}


def test_mixed_mxfp8_input_encoded_keys_for_gdn_and_attention():
    """Verify per-projection _input_encoded_keys feeds MXFP8 bases only to MXFP8 projections."""
    tokens, hidden = 8, 2560
    src = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    sentinel_bases = (object(), object(), object())

    # 1. PreparedGDN mixed projections: in_proj_qkvz is MXFP8, in_proj_ba is BF16.
    gdn_calls: list[tuple[str, bool]] = []
    gdn = object.__new__(PreparedGDN)
    gdn._functional_ready = True
    gdn.fused_qkvzba = False
    gdn.fused_qkvz = True
    gdn.parallel_projections = None
    gdn.conv_dim = 5120
    gdn.v_dim = 3072
    gdn.qkvz_dim = 8192
    gdn.ba_dim = 48
    gdn._input_encoded_keys = frozenset({"in_proj_qkvz"})

    def _make_proj(name: str, width: int):
        def _call(x, **kw):
            gdn_calls.append((name, "encoded_bases" in kw))
            return torch.zeros((x.shape[0], width), dtype=torch.bfloat16)

        return _call

    gdn.projections = {
        "in_proj_qkvz": _make_proj("in_proj_qkvz", gdn.qkvz_dim),
        "in_proj_ba": _make_proj("in_proj_ba", gdn.ba_dim),
    }
    gdn.project_input_runtime(src, input_encoded_bases=sentinel_bases)
    assert gdn_calls == [("in_proj_qkvz", True), ("in_proj_ba", False)]

    # 2. PreparedAttention mixed projections: qkv_proj is MXFP8, indexer.index_qk_proj is BF16.
    attn_calls: list[tuple[str, bool]] = []
    attn = object.__new__(PreparedAttention)
    attn._input_encoded_keys = frozenset({"qkv_proj"})

    def _make_attn_proj(name: str):
        def _call(x, **kw):
            attn_calls.append((name, "encoded_bases" in kw))
            return x

        return _call

    attn.projections = {
        "qkv_proj": _make_attn_proj("qkv_proj"),
        "indexer.index_qk_proj": _make_attn_proj("indexer.index_qk_proj"),
    }
    attn._run_input_proj("qkv_proj", src, sentinel_bases)
    attn._run_input_proj("indexer.index_qk_proj", src, sentinel_bases)
    assert attn_calls == [("qkv_proj", True), ("indexer.index_qk_proj", False)]


@pytest.mark.parametrize("geometry", (QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY))
def test_qwen_decoder_fused_reduction_wiring_and_fallback(geometry):
    """Verify PreparedDecoder.__call__ routes through fused GR reductions and addend=shared."""
    from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder

    tokens, hidden = 8, geometry.hidden_size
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
        def __init__(self, label, *, emit_norm=True, has_addend=False):
            self.label = label
            self.emit_norm = emit_norm
            self.has_addend = has_addend

        def __call__(self, x, residual, injection, *, input_addend=None):
            trace.append(
                (
                    "fused",
                    self.label,
                    self.emit_norm,
                    input_addend is not None,
                )
            )
            return residual, (torch.zeros_like(residual) if self.emit_norm else None)

    class _FakeMoe:
        experts = SimpleNamespace(reduces_into_shared=False)

        def __call__(self, mixed, *, combine_output=True, **kw):
            trace.append(("moe", not combine_output))
            if not combine_output:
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
            trace.append(("attn", kw.get("input_encoded_bases") is not None))
            return torch.zeros((tokens, hidden), dtype=torch.bfloat16)

    dec = object.__new__(PreparedDecoder)
    dec.geometry = geometry
    dec._tiered_moe = None
    dec.row_shard_dma = False
    dec.last_layer_single_row_tail = False
    dec._single_row_final_mixer = False
    dec.completion_recorder = None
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
            _FakeFused("L0.attn", emit_norm=True),
            _FakeFused("L0.mlp", emit_norm=False, has_addend=True),
        ),
        (
            _FakeFused("L1.attn", emit_norm=True),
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
    )
    dec(runtime)

    assert ("fused", "L0.attn", True, False) in trace
    assert ("moe", True) in trace
    assert ("fused", "L0.mlp", False, True) in trace
    assert ("fused", "L1.attn", True, False) in trace
    assert ("fused", "L1.mlp", True, True) in trace
    # Layer 1 attn mix receives normalized=None because PLE injected at layer 1
    assert ("mix", "L1.attn", False) in trace
    # Layer 1 mlp mix reuses normalized emitted by L1.attn fused reduction
    assert ("mix", "L1.mlp", True) in trace

    # Verify non-fused fallback path with addend=shared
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
    dec(runtime)

    assert ("allreduce", "L0.attn", False) in trace
    assert ("combine_norm", "L0.attn") in trace
    assert ("allreduce", "L0.mlp", True) in trace
    assert ("combine", "L0.mlp") in trace
    assert ("combine_norm", "L1.mlp") in trace


def _tp2_prepared_fused_gr_worker(rank: int, rendezvous: str, queue):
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
        supports_fused_gr_allreduce,
    )
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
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
        supported = torch.tensor(
            [int(supports_fused_gr_allreduce(runtime, 8, 2560, torch.float32, device=device))],
            dtype=torch.int32,
        )
        dist.all_reduce(supported, op=dist.ReduceOp.MIN)
        if supported.item() == 0:
            queue.put((rank, ("SKIP", "runtime does not support fused GR AllReduce")))
            return
        # Exercise both Qwen3.8 (hidden=2560, lowrank=320) and Qwen4-35B (hidden=2048, lowrank=256).
        for hidden, lowrank in ((2560, 320), (2048, 256)):
            tokens = 8
            packed_width = ((lowrank + 4 + 15) // 16) * 16
            ar_in = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
            ar_out = torch.empty_like(ar_in)
            ar_result = torch.empty_like(ar_in)
            x_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
            a_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
            res_buf = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16, device=device)
            packed_buf = torch.zeros((tokens, packed_width), dtype=torch.bfloat16, device=device)
            logits_buf = packed_buf[:, lowrank : lowrank + 4]
            nw_buf = torch.ones((4 * hidden,), dtype=torch.float32, device=device)
            comb_out = torch.empty_like(res_buf)
            norm_out = torch.empty_like(res_buf)

            with RecordedPreparationSession(
                device=device,
                checkpoint=f"qwen38-fused-gr-{hidden}",
                workload_schema="tp2-fused-gr-addend",
                numerical_policy="bf16-fp32",
                coordinator=coordinator,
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
                    name=f"standalone_ar_{hidden}",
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
                    )
                    comb_out.copy_(c)
                    norm_out.copy_(n)

                compiled = compile_forward(forward)

                # Warmup eager compiled execution, then capture and replay across Lamport epochs.
                gen = torch.Generator().manual_seed(99 + hidden)
                ar_all = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) for _ in range(2)]
                x_all = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) for _ in range(2)]
                a_all = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) for _ in range(2)]
                res_cpu = torch.randn((tokens, 4 * hidden), generator=gen, dtype=torch.bfloat16)
                packed_cpu = torch.randn((tokens, packed_width), generator=gen, dtype=torch.bfloat16)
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
                    packed_cpu[:, lowrank : lowrank + 4],
                    nw_cpu,
                    streams=4,
                    eps=1e-6,
                    zero_centered=False,
                    emit_norm=True,
                    rank_addends=a_all,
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
                    gen = torch.Generator().manual_seed(200 + hidden + step)
                    ar_all = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) for _ in range(2)]
                    x_all = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) for _ in range(2)]
                    a_all = [torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16) for _ in range(2)]
                    res_cpu = torch.randn((tokens, 4 * hidden), generator=gen, dtype=torch.bfloat16)
                    packed_cpu = torch.randn((tokens, packed_width), generator=gen, dtype=torch.bfloat16)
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
                        packed_cpu[:, lowrank : lowrank + 4],
                        nw_cpu,
                        streams=4,
                        eps=1e-6,
                        zero_centered=False,
                        emit_norm=True,
                        rank_addends=a_all,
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


def test_tp2_prepared_fused_gr_allreduce_cuda(tmp_path):
    """End-to-end TP2 SM120 parity for PreparedFusedGrAllReduceCombineNorm across Qwen3.8 & Qwen4 widths."""
    _requires_tp2_fused_gr_cuda()
    import torch.multiprocessing as mp

    rendezvous = (tmp_path / "rendezvous").as_uri()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    mp.spawn(_tp2_prepared_fused_gr_worker, args=(rendezvous, queue), nprocs=2, join=True)
    results = [queue.get() for _ in range(2)]
    for _rank, status in results:
        if isinstance(status, tuple) and status[0] == "SKIP":
            pytest.skip(status[1])
    for rank, err in results:
        assert err is None, f"rank {rank} failed: {err}"


@pytest.mark.parametrize("hidden,lowrank", [(2560, 320), (2048, 256)])
def test_mxfp8_gate_prequant_projection_bit_exact_cuda(hidden: int, lowrank: int):
    """Verify gate-emitted MXFP8 bases match standalone QuantizedProjection bit-for-bit on SM120."""
    _requires_sm120_plus_cuda()
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    rows, out_features, streams = 8, 512, 4
    gen = torch.Generator(device="cpu").manual_seed(123 + hidden)
    src_val = (torch.randn((rows, lowrank), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)
    gate_w = (torch.randn((streams * hidden, lowrank), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)
    norm_val = (torch.randn((rows, streams * hidden), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)
    lin_w_bf16 = (torch.randn((out_features, hidden), generator=gen, dtype=torch.bfloat16) * 0.125).to(device)
    lin_w = quantize_bf16_linear_as_mxfp8(lin_w_bf16)

    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-mxfp8-gate-parity-{hidden}",
        workload_schema="mxfp8-gate-parity",
        numerical_policy="bf16",
        autotune_effort="off",
        native_dense_activations=True,
    ) as session:
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)
        src_ex = torch.zeros_like(src_val)
        norm_ex = torch.zeros_like(norm_val)
        gate_out_ex = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
        gate_ws_ex = torch.zeros((rows, streams * hidden), dtype=torch.bfloat16, device=device)
        proj_out_ex = torch.zeros((rows, out_features), dtype=torch.bfloat16, device=device)

        shapes = mxfp8.dense_rows_storage_shapes(rows, hidden)
        bases_ex = (
            torch.zeros(shapes[0], dtype=torch.float8_e4m3fn, device=device),
            torch.full(shapes[1], 127, dtype=torch.uint8, device=device),
            torch.full(shapes[2], 127, dtype=torch.uint8, device=device),
        )
        encoded_ex = mxfp8.dense_rows_from_bases(*bases_ex)

        gate_op = PreparedHyperconnectionGate(
            src_ex,
            gate_w,
            norm_ex,
            gate_out_ex,
            gate_ws_ex,
            session=session,
            name="gate_mxfp8",
            emit_mxfp8=True,
        ).functional(session=session)
        preencoded_proj = QuantizedProjection(
            gate_out_ex,
            lin_w,
            proj_out_ex,
            session=session,
            name="proj_preencoded",
            activation_mode="auto",
            workspace=arena,
            encoded=encoded_ex,
        ).functional(session=session)
        standalone_proj = QuantizedProjection(
            gate_out_ex,
            lin_w,
            proj_out_ex,
            session=session,
            name="proj_standalone",
            activation_mode="auto",
            mxfp8_min_amax=0.0,
            workspace=arena,
        ).functional(session=session)
        session.tune(show_progress=False)

        mixed, av, asc = gate_op.call_mxfp8(src_val, norm_val)
        enc_bases = make_mxfp8_encoded_bases(av, asc)
        y_pre = preencoded_proj(mixed, encoded_bases=enc_bases)
        y_ref = standalone_proj(mixed)
        torch.cuda.synchronize(device)
        assert torch.equal(y_pre, y_ref), (
            f"max_abs={(y_pre.float() - y_ref.float()).abs().max().item()}"
        )

    # Verify native_dense_activations=False leaves activation_mode="auto" untouched.
    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-mxfp8-auto-untouched-{hidden}",
        workload_schema="mxfp8-auto-untouched",
        numerical_policy="bf16",
        autotune_effort="off",
        native_dense_activations=False,
    ) as session_auto:
        arena_auto = ScratchArena(device, overlap=False)
        gate_out_ex = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
        proj_out_ex = torch.zeros((rows, out_features), dtype=torch.bfloat16, device=device)
        auto_proj = QuantizedProjection(
            gate_out_ex,
            lin_w,
            proj_out_ex,
            session=session_auto,
            name="proj_auto",
            activation_mode="auto",
            workspace=arena_auto,
        )
        assert auto_proj.activation_mode == "auto"
        assert auto_proj.encoded is None


@pytest.mark.parametrize("hidden,lowrank,row_stride", [(2560, 320, 336), (2048, 256, 272)])
def test_prepared_hyperconnection_down_fuses_scaled_silu_and_pdl_gating(
    monkeypatch, hidden: int, lowrank: int, row_stride: int
):
    from hyperflare_recipes.recipes.qwen38 import hyperconnection as hc_mod

    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16, stride0=None, data_ptr=0):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = torch.device("cuda", 0)
            self._row_stride = shape[-1] if stride0 is None else stride0
            self._data_ptr = data_ptr

        def stride(self, dim=None):
            if dim is None:
                return (self._row_stride, 1) if len(self.shape) == 2 else (1,)
            return 1 if dim == 1 else self._row_stride

        def data_ptr(self) -> int:
            return self._data_ptr

        def __getitem__(self, _item):
            return self

    seen_down = []
    seen_gate = []
    seen_ops = []

    class _FakeUnquantizedProjection:
        def __init__(self, _inp, _w, _out, **kw):
            seen_down.append(kw)

    class _FakeGate:
        def __init__(self, source, *_args, **kw):
            self.fuses_scaled_silu = bool(
                kw.get("projected_down") is not None
                and source.shape[0] == 1
                and not kw.get("emit_mxfp8", False)
                and torch.cuda.get_device_capability(source.device) == (12, 0)
            )
            seen_gate.append((source, kw))

    residual_width = 4 * hidden
    monkeypatch.setattr(hc_mod, "UnquantizedProjection", _FakeUnquantizedProjection)
    monkeypatch.setattr(hc_mod, "PreparedHyperconnectionGate", _FakeGate)
    monkeypatch.setattr(hc_mod, "normalization_gain", lambda _m: _FakeCudaTensor((residual_width,), torch.float32))
    monkeypatch.setattr(hc_mod, "packed_down_projection", lambda _m: _FakeCudaTensor((row_stride, residual_width)))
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

    def _run_case(tokens, *, capability=(12, 0), down_consumer_pdl=True, emit_mxfp8=False):
        seen_down.clear()
        seen_gate.clear()
        seen_ops.clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: capability)
        proj_down = _FakeCudaTensor((tokens, lowrank), stride0=row_stride)
        bottleneck = _FakeCudaTensor((tokens, lowrank))
        scratch = SimpleNamespace(
            normalized=_FakeCudaTensor((tokens, residual_width)),
            bottleneck=bottleneck,
            projected_down=proj_down,
            down_and_injection=_FakeCudaTensor((tokens, row_stride)),
            injection_logits=_FakeCudaTensor((tokens, 4)),
            block_input=_FakeCudaTensor((tokens, hidden)),
            gate_workspace=_FakeCudaTensor((tokens, residual_width)),
            gate_logits=None,
            priming_arguments=lambda *_a: {
                "grouped_rmsnorm": (),
                "scaled_silu": (),
                "combine": (),
            },
        )
        module = SimpleNamespace(
            hc_count=4,
            hidden_size=hidden,
            hc_norm=SimpleNamespace(eps=1e-6),
            input_mix_weight_down=SimpleNamespace(weight=_FakeCudaTensor((lowrank, residual_width))),
            input_mix_weight_up=SimpleNamespace(weight=_FakeCudaTensor((residual_width, lowrank))),
            block_inject_weight=_FakeCudaTensor((4, residual_width)),
        )
        inst = hc_mod.PreparedHyperconnection(
            module,
            scratch,
            priming_state=_FakeCudaTensor((tokens, residual_width)),
            session=SimpleNamespace(),
            name="layer0.mlp_hc",
            emit_mxfp8=emit_mxfp8,
            down_consumer_pdl=down_consumer_pdl,
        )
        return inst, seen_down[-1], seen_gate[-1], list(seen_ops), proj_down, bottleneck

    # SM120 M=1 non-MXFP8: M=1 Triton gate fuses ScaledSilu; down keeps epilogue off & consumer_pdl=True.
    inst, down_kw, (g_src, g_kw), ops, pd, bn = _run_case(1, emit_mxfp8=False)
    assert inst.down_fuses_scaled_silu is False
    assert inst.gate.fuses_scaled_silu is True
    assert down_kw["consumer_pdl"] is True
    assert down_kw["epilogue_scaled_silu_cols"] == 0
    assert g_src is bn and g_kw["projected_down"] is pd and "scaled_silu" not in ops

    # SM120 M=1 emit_mxfp8=True: b12x MXFP8 gate runs; down fuses ScaledSilu & suppresses projected_down.
    inst, down_kw, (g_src, g_kw), ops, pd, _bn = _run_case(1, emit_mxfp8=True)
    assert inst.down_fuses_scaled_silu is True
    assert inst.gate.fuses_scaled_silu is False
    assert down_kw["consumer_pdl"] is True
    assert down_kw["epilogue_scaled_silu_cols"] == lowrank
    assert g_src is pd and g_kw["projected_down"] is None and "scaled_silu" not in ops

    # SM120 M in (2, 8, 32): both down_fuses_scaled_silu=True and consumer_pdl=True.
    for tokens in (2, 8, 32):
        inst, down_kw, (g_src, g_kw), ops, pd, _bn = _run_case(tokens)
        assert inst.down_fuses_scaled_silu is True
        assert inst.gate.fuses_scaled_silu is False
        assert down_kw["consumer_pdl"] is True
        assert down_kw["epilogue_scaled_silu_cols"] == lowrank
        assert down_kw["epilogue_scaled_silu_scale"] == 0.25
        assert g_src is pd and g_kw["projected_down"] is None and "scaled_silu" not in ops

    # down_consumer_pdl=False leaves epilogue ScaledSilu active but keeps consumer_pdl=False.
    inst, down_kw, (g_src, _), ops, pd, _bn = _run_case(8, down_consumer_pdl=False)
    assert inst.down_fuses_scaled_silu is True
    assert down_kw["consumer_pdl"] is False
    assert g_src is pd and "scaled_silu" not in ops

    # SM120 M=64 and non-SM120 (SM103 / SM121): both disabled.
    inst, down_kw, (g_src, _), ops, _pd, bn = _run_case(64)
    assert inst.down_fuses_scaled_silu is False and down_kw["consumer_pdl"] is False
    assert g_src is bn and "scaled_silu" in ops

    for cap in ((10, 3), (12, 1)):
        inst, down_kw, (g_src, _), ops, _pd, bn = _run_case(8, capability=cap)
        assert inst.down_fuses_scaled_silu is False and down_kw["consumer_pdl"] is False
        assert g_src is bn and "scaled_silu" in ops


def test_unquantized_projection_sm103_dense_bypassed_for_epilogue_scaled_silu(monkeypatch):
    from hyperflare_recipes.components import linear as linear_mod

    seen_gemv = []
    seen_dense = []
    monkeypatch.setattr(linear_mod.sm103_projection, "is_sm103", lambda _d: True)
    monkeypatch.setattr(linear_mod.sm103_projection, "dense_serves", lambda _r, _n: True)
    monkeypatch.setattr(
        linear_mod.sm103_projection,
        "dense_plan",
        lambda q, _d: seen_dense.append(q) or SimpleNamespace(request=lambda **_kw: SimpleNamespace()),
    )
    monkeypatch.setattr(
        linear_mod.bf16_gemv,
        "query_from_call",
        lambda src, w, **kw: seen_gemv.append(kw) or SimpleNamespace(),
    )
    monkeypatch.setattr(
        linear_mod.bf16_gemv,
        "plan",
        lambda _q: SimpleNamespace(request=lambda **_kw: SimpleNamespace()),
    )
    monkeypatch.setattr(linear_mod, "declare", lambda *_a, **_kw: None)
    monkeypatch.setattr(linear_mod, "record_numeric_tensor", lambda _t: None)

    src = torch.zeros((8, 10240), dtype=torch.bfloat16)
    w = torch.zeros((336, 10240), dtype=torch.bfloat16)
    out = torch.zeros((8, 336), dtype=torch.bfloat16)

    plain = linear_mod.UnquantizedProjection(src, w, out, session=SimpleNamespace(), name="plain")
    assert plain.dense is True and len(seen_dense) == 1 and len(seen_gemv) == 0

    fused = linear_mod.UnquantizedProjection(
        src, w, out, session=SimpleNamespace(), name="fused",
        consumer_pdl=True, epilogue_scaled_silu_cols=320, epilogue_scaled_silu_scale=0.25,
    )
    assert fused.dense is False and len(seen_dense) == 1 and len(seen_gemv) == 1
    assert seen_gemv[0]["consumer_pdl"] is True
    assert seen_gemv[0]["epilogue_scaled_silu_cols"] == 320
    assert seen_gemv[0]["epilogue_scaled_silu_scale"] == 0.25


def test_prepared_hyperconnection_gate_m1_triton_gating_and_runtime_bypass(monkeypatch):
    from hyperflare_recipes.components import hyperconnection_gate as gate_mod
    from hyperflare_recipes.recipes.qwen38.hyperconnection import PreparedHyperconnection

    device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))

    class _FakeProjDown:
        def __init__(self, shape=(1, 320), dtype=torch.bfloat16, dev=device, stride1=1, data_ptr=0):
            self.shape = shape
            self.dtype = dtype
            self.device = dev
            self._s1 = stride1
            self._data_ptr = data_ptr

        def stride(self, dim):
            return self._s1 if dim == 1 else 336

        def data_ptr(self) -> int:
            return self._data_ptr

    assert gate_mod.supports_m1_triton_gate(1, 320, 2560, 4, device, projected_down=_FakeProjDown((1, 320))) is True
    assert gate_mod.supports_m1_triton_gate(1, 256, 2048, 4, device, projected_down=_FakeProjDown((1, 256))) is True
    assert gate_mod.supports_m1_triton_gate(1, 320, 2560, 4, device, emit_mxfp8=True, projected_down=_FakeProjDown()) is False
    assert gate_mod.supports_m1_triton_gate(2, 320, 2560, 4, device, projected_down=_FakeProjDown((2, 320))) is False
    assert gate_mod.supports_m1_triton_gate(1, 320, 2560, 4, device, projected_down=None) is False
    assert gate_mod.supports_m1_triton_gate(1, 320, 2560, 4, device, projected_down=_FakeProjDown(stride1=2)) is False
    assert gate_mod.supports_m1_triton_gate(1, 320, 2560, 4, device, projected_down=_FakeProjDown(data_ptr=2)) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (10, 3))
    assert gate_mod.supports_m1_triton_gate(1, 320, 2560, 4, device, projected_down=_FakeProjDown()) is False

    # Validate runtime checks on triton_m1_gemv (including 16B alignment & device match)
    gate = object.__new__(PreparedHyperconnectionGate)
    gate.implementation = "triton_m1_gemv"
    gate.rows, gate.rank, gate.hidden, gate.streams = 1, 320, 2560, 4
    gate.output_shape = (1, 2560)
    gate.weight = torch.empty((10240, 320), dtype=torch.bfloat16, device="cpu")
    good_src = torch.empty((1, 336), dtype=torch.bfloat16, device="cpu")[:, :320]
    good_norm = torch.empty((1, 10240), dtype=torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="source"):
        gate(torch.empty((2, 320), dtype=torch.bfloat16, device="cpu"), good_norm)
    with pytest.raises(ValueError, match="source"):
        gate(torch.empty((1, 320), dtype=torch.float32, device="cpu"), good_norm)
    with pytest.raises(ValueError, match="source"):
        gate(torch.empty((320, 2), dtype=torch.bfloat16, device="cpu").t()[:1], good_norm)
    with pytest.raises(ValueError, match="source"):
        gate(torch.empty((1, 336), dtype=torch.bfloat16, device="cpu")[:, 1:321], good_norm)
    with pytest.raises(ValueError, match="source"):
        gate(torch.empty((1, 320), dtype=torch.bfloat16, device="meta"), good_norm)
    with pytest.raises(ValueError, match="normalized"):
        gate(good_src, torch.empty((1, 5120), dtype=torch.bfloat16, device="cpu"))
    with pytest.raises(ValueError, match="normalized"):
        gate(good_src, torch.empty((10240, 2), dtype=torch.bfloat16, device="cpu").t()[:1])
    with pytest.raises(ValueError, match="normalized"):
        gate(good_src, torch.empty((1, 10248), dtype=torch.bfloat16, device="cpu")[:, 1:10241])
    with pytest.raises(ValueError, match="normalized"):
        gate(good_src, torch.empty((1, 10240), dtype=torch.bfloat16, device="meta"))

    # Verify mix_runtime & mix_runtime_mxfp8 skip scaled_silu and honor emit_mxfp8=False vs True
    for emit_mxfp8 in (False, True):
        hc = object.__new__(PreparedHyperconnection)
        hc.tokens, hc.hidden_size, hc.residual_width, hc.lowrank = 8, 2560, 10240, 320
        hc.has_injection = True
        hc.down_fuses_scaled_silu = True
        hc.emit_mxfp8 = emit_mxfp8
        hc.plans = {}  # scaled_silu intentionally absent
        projected = torch.zeros((8, 336), dtype=torch.bfloat16)
        hc.down = lambda _norm: projected
        calls = []

        class _GateStub:
            fuses_scaled_silu = False

            def __call__(self, src, _norm):
                calls.append(("plain", tuple(src.shape), src.stride()))
                return torch.zeros((8, 2560), dtype=torch.bfloat16)

            def call_mxfp8(self, src, _norm):
                calls.append(("mxfp8", tuple(src.shape), src.stride()))
                return (
                    torch.zeros((8, 2560), dtype=torch.bfloat16),
                    torch.zeros((8, 2560), dtype=torch.float8_e4m3fn),
                    torch.full((8, 80), 127, dtype=torch.uint8),
                )

        hc.gate = _GateStub()
        norm = torch.zeros((8, 10240), dtype=torch.bfloat16)
        mixed, inj, av, asc = hc.mix_runtime_mxfp8(norm, norm)
        assert mixed.shape == (8, 2560) and inj.shape == (8, 4)
        if emit_mxfp8:
            assert av is not None and asc is not None
            assert calls == [("mxfp8", (8, 320), (336, 1))]
        else:
            assert av is None and asc is None
            assert calls == [("plain", (8, 320), (336, 1))]


def test_decoder_capture_context_disables_pdl_and_sm103_seams_proxy_guard(monkeypatch):
    from hyperflare_recipes.components import dflash2 as dflash2_mod
    from hyperflare_recipes.components import sm103_inkling2_seams_kernel as seams_mod
    from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder

    # 1. PreparedDecoder.capture_context disables mlp_fused.release_dependents on target_layers only.
    dec = object.__new__(PreparedDecoder)
    dec._functional_requested = False
    dec.last_layer_cache_only = False
    dec.last_layer_single_row_tail = False
    dec.geometry = QWEN38_GEOMETRY
    dec.layers = [object() for _ in range(4)]
    dec.fused_reductions = [
        (SimpleNamespace(release_dependents=True), SimpleNamespace(release_dependents=True))
        for _ in range(4)
    ]

    class _FakeCapture:
        def __init__(self, _meta, width, _window, *, compact_prefill=False):
            self.shape = (1, width)
            self.device = torch.device("cpu")

    monkeypatch.setattr(dflash2_mod, "PreparedContextCapture", _FakeCapture)
    draft_cfg = SimpleNamespace(target_layers=(1, 3), attention=SimpleNamespace(window=8))
    dec.capture_context(SimpleNamespace(), draft_cfg)
    assert [pair[1].release_dependents for pair in dec.fused_reductions] == [True, False, True, False]
    assert all(pair[0].release_dependents is True for pair in dec.fused_reductions)

    # 1b. Mutating release_dependents on an already-finalized PreparedFusedGrAllReduceCombineNorm
    # (e.g. standalone PreparationSession) invalidates stale _runners and re-finalizes, while
    # deferred pre-finalization mutation does not trigger premature finalization.
    from hyperflare_recipes.components.hyperconnection_overlap import PreparedFusedGrAllReduceCombineNorm

    recompiled = []
    op_deferred = object.__new__(PreparedFusedGrAllReduceCombineNorm)
    op_deferred._release_dependents = True
    op_deferred._runners = {}
    op_deferred._finalize = lambda: recompiled.append(("deferred", op_deferred.release_dependents))
    op_deferred.release_dependents = False
    assert op_deferred.release_dependents is False
    assert recompiled == []

    op_finalized = object.__new__(PreparedFusedGrAllReduceCombineNorm)
    op_finalized._release_dependents = True
    stale_runner = object()
    op_finalized._runners = {(False, 0): stale_runner}

    def _refinalize():
        assert op_finalized._runners == {}
        recompiled.append(("finalized", op_finalized.release_dependents))
        op_finalized._runners[(False, 0)] = ("rebuilt", op_finalized.release_dependents)

    op_finalized._finalize = _refinalize
    op_finalized.release_dependents = True  # unchanged -> no-op
    assert op_finalized._runners[(False, 0)] is stale_runner and recompiled == []
    op_finalized.release_dependents = False
    assert op_finalized.release_dependents is False
    assert recompiled == [("finalized", False)]
    assert op_finalized._runners[(False, 0)] == ("rebuilt", False)

    # 2. loaded_if_ready returns None under compiler/proxy mode even when _LOADED_MODULE is populated.
    import torch.fx.experimental.proxy_tensor as proxy_tensor_mod

    sentinel = object()
    monkeypatch.setattr(seams_mod, "_LOADED_MODULE", sentinel)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(proxy_tensor_mod, "get_proxy_mode", lambda: None)
    assert seams_mod.loaded_if_ready() is sentinel

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert seams_mod.loaded_if_ready() is None

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(proxy_tensor_mod, "get_proxy_mode", lambda: object())
    assert seams_mod.loaded_if_ready() is None


def test_prepared_hyperconnection_combine_mix_runtime_mxfp8(monkeypatch):
    """Verify combine_mix_runtime_mxfp8 and combine_mix_mlp_runtime_mxfp8 dispatch emit_mxfp8 cleanly."""
    from hyperflare_recipes.recipes.qwen38 import hyperconnection as hc_mod

    tokens, hidden, lowrank = 8, 2560, 320
    residual = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    block = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    shared_proj = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    shared_gate = torch.zeros((tokens, 1), dtype=torch.bfloat16)
    injection = torch.zeros((tokens, 4), dtype=torch.bfloat16)
    launched = []

    def _fake_tiled(*args, **kwargs):
        launched.append((args, kwargs))
        return (
            torch.zeros_like(residual),
            torch.zeros_like(residual),
            torch.zeros((tokens, lowrank), dtype=torch.bfloat16),
            torch.zeros((tokens, 4), dtype=torch.bfloat16),
        )

    monkeypatch.setattr(hc_mod, "launch_tiled_combine_down", _fake_tiled)

    for emit_mxfp8 in (False, True):
        gate_calls = []

        class _GateStub:
            def __call__(self, bn, norm):
                gate_calls.append(("plain", tuple(bn.shape), tuple(norm.shape)))
                return torch.zeros((tokens, hidden), dtype=torch.bfloat16)

            def call_mxfp8(self, bn, norm):
                gate_calls.append(("mxfp8", tuple(bn.shape), tuple(norm.shape)))
                return (
                    torch.zeros((tokens, hidden), dtype=torch.bfloat16),
                    torch.zeros((tokens, hidden), dtype=torch.float8_e4m3fn),
                    torch.full((tokens, hidden // 32), 127, dtype=torch.uint8),
                )

        hc = object.__new__(hc_mod.PreparedHyperconnection)
        hc._triton_tiled_combine_down = ("spec_attn",)
        hc._triton_tiled_combine_down_mlp = ("spec_mlp",)
        hc.following = SimpleNamespace(
            norm_gain=torch.ones(4 * hidden, dtype=torch.float32),
            down=SimpleNamespace(weight=torch.zeros((lowrank, 4 * hidden), dtype=torch.bfloat16)),
            emit_mxfp8=emit_mxfp8,
            gate=_GateStub(),
        )

        comb, mixed, next_inj, av, asc = hc.combine_mix_runtime_mxfp8(residual, block, injection)
        assert comb.shape == (tokens, 4 * hidden) and mixed.shape == (tokens, hidden) and next_inj.shape == (tokens, 4)
        assert (av is not None and asc is not None) is emit_mxfp8

        comb_m, mixed_m, next_inj_m, av_m, asc_m = hc.combine_mix_mlp_runtime_mxfp8(
            residual, block, shared_proj, shared_gate, injection
        )
        assert comb_m.shape == (tokens, 4 * hidden) and mixed_m.shape == (tokens, hidden) and next_inj_m.shape == (tokens, 4)
        assert (av_m is not None and asc_m is not None) is emit_mxfp8
        expected_kind = "mxfp8" if emit_mxfp8 else "plain"
        assert gate_calls == [
            (expected_kind, (tokens, lowrank), (tokens, 4 * hidden)),
            (expected_kind, (tokens, lowrank), (tokens, 4 * hidden)),
        ]
    assert len(launched) == 4


def test_prepared_gdn_input_encoded_keys_filters_non_contiguous_and_padded(monkeypatch):
    """PreparedGDN excludes non-contiguous scratch outputs and padded_in_features mismatches from _input_encoded_keys."""
    from b12x.gemm import blockscaled
    from hyperflare_recipes.components import gated_delta as gd_mod

    device = torch.device("cuda", 0)

    class _FakeCudaTensor:
        def __init__(self, shape, dtype=torch.bfloat16, stride=None, data_ptr=0, value=0):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = device
            self._data_ptr = data_ptr
            self._value = value
            if stride is None:
                s = [1] * len(shape)
                for i in range(len(shape) - 2, -1, -1):
                    s[i] = s[i + 1] * shape[i + 1]
                self._stride = tuple(s)
            else:
                self._stride = stride

        def stride(self, dim=None):
            return self._stride if dim is None else self._stride[dim]

        def is_contiguous(self) -> bool:
            expected = [1] * len(self.shape)
            for i in range(len(self.shape) - 2, -1, -1):
                expected[i] = expected[i + 1] * self.shape[i + 1]
            return self._stride == tuple(expected)

        def data_ptr(self) -> int:
            return self._data_ptr

        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n

        def item(self):
            return self._value

        def squeeze(self, _dim):
            return self

    def _mxfp8_weight(padded_in_features: int):
        return blockscaled.MXFP8LinearWeight(
            weight=None,
            in_features=hidden,
            padded_in_features=padded_in_features,
            out_features=128,
        )

    seen_encoded: dict[str, object] = {}

    class _StubQuantProj:
        def __init__(self, _inp, _w, _out, *, name, encoded=None, **_kw):
            seen_encoded[name] = encoded

    monkeypatch.setattr(gd_mod.sm103, "is_sm103", lambda _d: False)
    monkeypatch.setattr(gd_mod, "QuantizedProjection", _StubQuantProj)
    monkeypatch.setattr(gd_mod, "UnquantizedProjection", lambda *a, **kw: SimpleNamespace())

    tokens, seqs, kh, vh, hidden = 4, 4, 2, 6, 2560
    conv_dim = (2 * kh + vh) * 128
    v_dim = vh * 128
    qkvz_dim = conv_dim + v_dim
    ba_dim = 2 * vh
    module = SimpleNamespace(
        num_k_heads=kh,
        num_v_heads=vh,
        head_k_dim=128,
        head_v_dim=128,
        conv_dim=conv_dim,
        conv_kernel_size=4,
        hidden_size=hidden,
        activation="silu",
        conv1d=SimpleNamespace(weight=_FakeCudaTensor((conv_dim, 1, 4)), bias=None),
        A_log=_FakeCudaTensor((vh,), torch.float32),
        dt_bias=_FakeCudaTensor((vh,), torch.float32),
        norm=SimpleNamespace(weight=_FakeCudaTensor((128,), torch.float32), variance_epsilon=1e-6, activation="sigmoid"),
    )
    state = gd_mod.GDNState(
        _FakeCudaTensor((5, conv_dim, 3)),
        _FakeCudaTensor((5, vh, 128, 128), torch.float32),
    )
    metadata = SimpleNamespace(
        query_start_loc=_FakeCudaTensor((seqs + 1,), torch.int32),
        convolution_slots=_FakeCudaTensor((seqs,), torch.int64),
        fresh=_FakeCudaTensor((seqs,), torch.bool),
        accepted_tokens=_FakeCudaTensor((seqs,), torch.int32, value=1),
        state_indices=_FakeCudaTensor((seqs, 1), torch.int64),
        num_seqs=_FakeCudaTensor((1,), torch.int32, value=0),
        num_tokens=_FakeCudaTensor((1,), torch.int32, value=0),
    )
    source = _FakeCudaTensor((tokens, hidden))
    sentinel_enc = object()

    def _make_scratch(*, pack_ba: bool):
        qkvz_stride = (qkvz_dim + ba_dim) if pack_ba else qkvz_dim
        ba_stride = (qkvz_dim + ba_dim) if pack_ba else ba_dim
        return gd_mod.GDNScratch(
            projected_qkv=_FakeCudaTensor((tokens, conv_dim), stride=(qkvz_stride, 1)),
            convolved_qkv=_FakeCudaTensor((tokens, conv_dim)),
            z=_FakeCudaTensor((tokens, v_dim), stride=(qkvz_stride, 1)),
            a=_FakeCudaTensor((tokens, vh), stride=(ba_stride, 1)),
            b=_FakeCudaTensor((tokens, vh), stride=(ba_stride, 1)),
            recurrence=_FakeCudaTensor((tokens, v_dim)),
            gated=_FakeCudaTensor((tokens, v_dim)),
            output=_FakeCudaTensor((tokens, hidden)),
            projected_qkvz=_FakeCudaTensor((tokens, qkvz_dim), stride=(qkvz_stride, 1)),
            projected_ba=_FakeCudaTensor((tokens, ba_dim), stride=(ba_stride, 1)),
            prefill_query=_FakeCudaTensor((0,)),
            prefill_key=_FakeCudaTensor((0,)),
            prefill_value=_FakeCudaTensor((0,)),
            prefill_decay=_FakeCudaTensor((0,)),
            prefill_beta=_FakeCudaTensor((0,)),
        )

    # 1) Unfused in_proj_qkv + in_proj_z with pack_ba=False: qkv/z are non-contiguous views, only in_proj_ba is contiguous.
    seen_encoded.clear()
    gdn_unfused = PreparedGDN(
        module,
        {
            "in_proj_qkv": _mxfp8_weight(hidden),
            "in_proj_z": _mxfp8_weight(hidden),
            "in_proj_ba": _mxfp8_weight(hidden),
            "out_proj": torch.zeros((hidden, v_dim), dtype=torch.bfloat16),
        },
        source,
        _make_scratch(pack_ba=False),
        state,
        metadata,
        mode="decode",
        session=SimpleNamespace(),
        name="unfused",
        projection_workspace=object(),
        partitions=SimpleNamespace(parts=()),
        input_encoded=sentinel_enc,
    )
    assert gdn_unfused.accepts_input_encoded is True
    assert gdn_unfused._input_encoded_keys == frozenset({"in_proj_ba"})
    assert seen_encoded["unfused.in_proj_qkv"] is None
    assert seen_encoded["unfused.in_proj_z"] is None
    assert seen_encoded["unfused.in_proj_ba"] is sentinel_enc

    # 2) pack_ba=True at tokens > 1: both projected_qkvz and projected_ba are non-contiguous column views.
    seen_encoded.clear()
    gdn_pack_ba = PreparedGDN(
        module,
        {
            "in_proj_qkvz": _mxfp8_weight(hidden),
            "in_proj_ba": _mxfp8_weight(hidden),
            "out_proj": torch.zeros((hidden, v_dim), dtype=torch.bfloat16),
        },
        source,
        _make_scratch(pack_ba=True),
        state,
        metadata,
        mode="decode",
        session=SimpleNamespace(),
        name="pack_ba",
        projection_workspace=object(),
        partitions=SimpleNamespace(parts=()),
        input_encoded=sentinel_enc,
    )
    assert gdn_pack_ba.accepts_input_encoded is False
    assert gdn_pack_ba._input_encoded_keys == frozenset()
    assert seen_encoded["pack_ba.in_proj_qkvz"] is None
    assert seen_encoded["pack_ba.in_proj_ba"] is None

    # 3) Contiguous in_proj_qkvz + in_proj_ba with padded_in_features mismatch on in_proj_ba.
    seen_encoded.clear()
    gdn_padded = PreparedGDN(
        module,
        {
            "in_proj_qkvz": _mxfp8_weight(hidden),
            "in_proj_ba": _mxfp8_weight(hidden + 128),
            "out_proj": torch.zeros((hidden, v_dim), dtype=torch.bfloat16),
        },
        source,
        _make_scratch(pack_ba=False),
        state,
        metadata,
        mode="decode",
        session=SimpleNamespace(),
        name="padded",
        projection_workspace=object(),
        partitions=SimpleNamespace(parts=()),
        input_encoded=sentinel_enc,
    )
    assert gdn_padded.accepts_input_encoded is True
    assert gdn_padded._input_encoded_keys == frozenset({"in_proj_qkvz"})
    assert seen_encoded["padded.in_proj_qkvz"] is sentinel_enc
    assert seen_encoded["padded.in_proj_ba"] is None


def test_prepared_decoder_init_fused_gr_pdl_layer_outputs_and_single_row_tail(monkeypatch):
    """Exercise PreparedDecoder.__init__ PDL, layer_outputs, and single-row-tail fused-GR wiring."""
    from dataclasses import dataclass, replace

    import hyperflare_recipes.components.collectives as collectives_mod
    import hyperflare_recipes.components.embedding as embedding_mod
    import hyperflare_recipes.components.gated_delta as gdn_mod
    import hyperflare_recipes.components.hyperconnection_overlap as hc_overlap_mod
    import hyperflare_recipes.components.linear as linear_mod
    import hyperflare_recipes.recipes.qwen38.attention as attention_mod
    import hyperflare_recipes.recipes.qwen38.decoder as decoder_mod
    import hyperflare_recipes.recipes.qwen38.decoder_state as decoder_state_mod
    import hyperflare_recipes.recipes.qwen38.hyperconnection as hc_mod
    import hyperflare_recipes.recipes.qwen38.moe as moe_mod
    import hyperflare_recipes.recipes.qwen38.ple as ple_mod
    import ignition.components.sampling as sampling_mod

    geom = replace(QWEN38_GEOMETRY, num_hidden_layers=4)
    hc_records: dict[str, dict] = {}
    fused_records: list[dict] = []
    fits_calls: list[tuple] = []

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.scratch = SimpleNamespace(output=torch.zeros((1, 1)))
            self.output = torch.zeros((1, 1))
            self.plan = SimpleNamespace(name=kwargs.get("name", "op"))
            self.plans = {}
            self.experts = SimpleNamespace(reduces_into_shared=False)
            self.accepts_input_encoded = False

    class _StubHC(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.norm_gain = torch.ones(geom.residual_width, dtype=torch.float32)
            self.eps = 1e-6
            hc_records[kwargs["name"]] = dict(kwargs)

        def prepare_combine_norm(self, *args, **kwargs):
            pass

    class _StubFused:
        @staticmethod
        def fits(runtime, tokens, hidden, norm_dtype, *, streams=4, device=None):
            fits_calls.append((runtime, tokens, hidden, norm_dtype, streams))
            return True

        def __init__(self, residual, **kwargs):
            self.tokens = int(residual.shape[0])
            self.emit_norm = kwargs["emit_norm"]
            self.has_addend = kwargs["has_addend"]
            self.release_dependents = kwargs["release_dependents"]
            self.runtime = kwargs["runtime"]
            fused_records.append(
                {
                    "tokens": self.tokens,
                    "emit_norm": self.emit_norm,
                    "has_addend": self.has_addend,
                    "release_dependents": self.release_dependents,
                    "runtime": self.runtime,
                }
            )

    class _StubSampling:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self):
            pass

    monkeypatch.setattr(embedding_mod, "PreparedEmbedding", _StubOp)
    monkeypatch.setattr(gdn_mod, "PreparedGDN", _StubOp)
    monkeypatch.setattr(attention_mod, "PreparedAttention", _StubOp)
    monkeypatch.setattr(moe_mod, "PreparedQwenMoe", _StubOp)
    monkeypatch.setattr(ple_mod, "PreparedPLE", _StubOp)
    monkeypatch.setattr(linear_mod, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(hc_mod, "PreparedHyperconnection", _StubHC)
    monkeypatch.setattr(hc_overlap_mod, "PreparedFusedGrAllReduceCombineNorm", _StubFused)
    monkeypatch.setattr(sampling_mod, "PreparedSampling", _StubSampling)
    monkeypatch.setattr(collectives_mod, "prepare_sampling_broadcast", lambda *a, **kw: None)

    def _make_layer():
        hc_w = SimpleNamespace(
            input_mix_weight_down=SimpleNamespace(weight=torch.zeros((geom.hc_lowrank, geom.residual_width)))
        )
        return SimpleNamespace(
            attn_hyper_connection=hc_w,
            mlp_hyper_connection=hc_w,
            linear_attn=object(),
            self_attn=object(),
            ple=SimpleNamespace(
                key_proj=SimpleNamespace(weight=None),
                value_proj=SimpleNamespace(weight=None),
            ),
        )

    language = SimpleNamespace(
        embed_tokens=SimpleNamespace(weight=None),
        layers=[_make_layer() for _ in range(4)],
        hyper_connection_mixer=object(),
    )
    weights = SimpleNamespace(
        geometry=geom,
        tree=SimpleNamespace(model=SimpleNamespace(language_model=language), lm_head=SimpleNamespace(weight=None)),
        layers=[SimpleNamespace(attention={}, moe=None) for _ in range(4)],
    )

    @dataclass(frozen=True)
    class _DummyHCScratch:
        block_input: torch.Tensor

    def _make_scratch(tokens: int):
        sc = SimpleNamespace(
            embedding=torch.zeros((tokens, geom.hidden_size), dtype=torch.bfloat16),
            residual=torch.zeros((tokens, geom.residual_width), dtype=torch.bfloat16),
            hidden=torch.zeros((tokens, geom.hidden_size), dtype=torch.bfloat16),
            sample_hidden=torch.zeros((1, geom.hidden_size), dtype=torch.bfloat16),
            logits=torch.zeros((1, 16), dtype=torch.bfloat16),
            local_logits=torch.zeros((1, 8), dtype=torch.bfloat16),
            hyperconnection=_DummyHCScratch(block_input=torch.zeros((tokens, geom.hidden_size), dtype=torch.bfloat16)),
            gdn=object(),
            qsa=SimpleNamespace(output=torch.zeros((tokens, geom.hidden_size), dtype=torch.bfloat16)),
            ple=object(),
            moe=object(),
        )
        sc.rows = lambda t, _r: _make_scratch(t)
        return sc

    def _make_state(*, mode: str, tokens: int, as_prepared_state: bool = False):
        st = object.__new__(decoder_state_mod.PreparedDecoderState) if as_prepared_state else SimpleNamespace()
        st.tokens = tokens
        st.rows = 1
        st.mode = mode
        st.maintain_draft_state = False
        st.ple = SimpleNamespace(token_ids=None)
        st.gdn = SimpleNamespace(num_tokens=None)
        st.qsa = None
        st.pool = SimpleNamespace(
            layout=SimpleNamespace(speculative_tokens=0),
            gdn={i: None for i in range(4) if i % 4 != 3},
            ple_convolution=None,
        )
        st.requests = None
        st.inputs = SimpleNamespace(
            row_slot_ids=torch.zeros(1, dtype=torch.int32),
            row_generations=torch.zeros(1, dtype=torch.int64),
            live_rows=torch.ones(1, dtype=torch.int32),
            sample_enabled=torch.ones(1, dtype=torch.bool),
        )
        st.prepare_hidden = lambda *a, **kw: None
        st.prepare_residual = lambda *a, **kw: None
        return st

    qsa_states = {3: None}
    main_rt = object()
    tail_rt = object()

    # Case 1: decode with layer_outputs=None -> attn_hc PDL on index >= 2, mlp_hc PDL on all, final_mixer PDL=True.
    hc_records.clear()
    fused_records.clear()
    fits_calls.clear()
    dec_decode = decoder_mod.PreparedDecoder(
        weights, _make_scratch(8), _make_state(mode="decode", tokens=8), qsa_states,
        None, None, None, None, None, None,
        session=None, name="dec", verification=True, runtime=main_rt,
    )
    assert dec_decode.use_fused_gr_allreduce is True
    assert [hc_records[f"dec.layer{i}.attn_hc"]["down_consumer_pdl"] for i in range(4)] == [False, False, True, True]
    assert [hc_records[f"dec.layer{i}.mlp_hc"]["down_consumer_pdl"] for i in range(4)] == [True, True, True, True]
    assert hc_records["dec.final_mixer"]["down_consumer_pdl"] is True
    assert [dec_decode.fused_reductions[i][1].release_dependents for i in range(4)] == [False, True, True, True]

    # Case 2: decode with layer_outputs != None -> attn_hc, final_mixer, and mlp_fused disable PDL consistently.
    hc_records.clear()
    fused_records.clear()
    layer_out = torch.zeros((4, 8, geom.residual_width), dtype=torch.bfloat16)
    dec_traced = decoder_mod.PreparedDecoder(
        weights, _make_scratch(8), _make_state(mode="decode", tokens=8), qsa_states,
        None, None, None, None, None, None,
        session=None, name="traced", verification=True, runtime=main_rt, layer_outputs=layer_out,
    )
    assert [hc_records[f"traced.layer{i}.attn_hc"]["down_consumer_pdl"] for i in range(4)] == [False, False, False, False]
    assert [hc_records[f"traced.layer{i}.mlp_hc"]["down_consumer_pdl"] for i in range(4)] == [True, True, True, True]
    assert hc_records["traced.final_mixer"]["down_consumer_pdl"] is False
    assert [dec_traced.fused_reductions[i][1].release_dependents for i in range(4)] == [False, False, False, False]

    # Case 3: last_layer_single_row_tail=True with fused GR -> tail_runtime checked at tokens=1, final_mixer PDL=False.
    hc_records.clear()
    fused_records.clear()
    fits_calls.clear()
    dec_tail = decoder_mod.PreparedDecoder(
        weights, _make_scratch(8), _make_state(mode="prefill", tokens=8, as_prepared_state=True), qsa_states,
        None, None, None, None, None, None,
        session=None, name="tail", verification=False, runtime=main_rt, barrier_runtime=tail_rt,
    )
    assert dec_tail.last_layer_single_row_tail is True
    assert dec_tail.use_fused_gr_allreduce is True
    assert (main_rt, 8, geom.hidden_size, torch.float32, 4) in fits_calls
    assert (tail_rt, 1, geom.hidden_size, torch.float32, 4) in fits_calls
    assert hc_records["tail.final_mixer"]["down_consumer_pdl"] is False
    # Final layer fused reductions run at tokens=1 on tail_rt with emit_norm=False and release_dependents=False on mlp_fused.
    last_attn_fused, last_mlp_fused = dec_tail.fused_reductions[3]
    assert last_attn_fused.tokens == 1 and last_attn_fused.runtime is tail_rt
    assert last_mlp_fused.tokens == 1 and last_mlp_fused.runtime is tail_rt
    assert last_mlp_fused.emit_norm is False and last_mlp_fused.release_dependents is False


@pytest.mark.parametrize(
    "hidden,lowrank,rows,has_injection,emit_mxfp8",
    [
        (2560, 320, 1, True, False),
        (2560, 320, 1, False, False),
        (2560, 320, 1, True, True),
        (2560, 320, 2, True, False),
        (2560, 320, 8, True, False),
        (2560, 320, 8, False, False),
        (2560, 320, 8, True, True),
        (2560, 320, 32, True, False),
        (2048, 256, 1, True, False),
        (2048, 256, 8, True, False),
        (2048, 256, 8, True, True),
    ],
)
def test_sm120_hc_down_epilogue_and_m1_triton_gate_cuda_parity_and_graph(
    hidden: int, lowrank: int, rows: int, has_injection: bool, emit_mxfp8: bool
):
    _requires_sm120_cuda()
    from b12x.norm.hyperconnection import reference as hc_ref
    from b12x.quantization import mxfp8
    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
    )
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    residual_width = 4 * hidden
    gen = torch.Generator(device="cpu").manual_seed(4200 + hidden + rows * 17 + int(has_injection) * 3 + int(emit_mxfp8))

    module = torch.nn.Module()
    module.hc_count = 4
    module.hidden_size = hidden
    module.hc_norm = torch.nn.Module()
    module.hc_norm.weight = torch.nn.Parameter(
        (torch.randn(residual_width, generator=gen) * 0.05).to(device), requires_grad=False
    )
    module.hc_norm.eps = 1e-6
    module.input_mix_weight_down = torch.nn.Module()
    module.input_mix_weight_down.weight = torch.nn.Parameter(
        (torch.randn(lowrank, residual_width, generator=gen) * 0.01).bfloat16().to(device), requires_grad=False
    )
    module.input_mix_weight_up = torch.nn.Module()
    module.input_mix_weight_up.weight = torch.nn.Parameter(
        (torch.randn(residual_width, lowrank, generator=gen) * 0.05).bfloat16().to(device), requires_grad=False
    )
    if has_injection:
        module.block_inject_weight = torch.nn.Module()
        module.block_inject_weight.weight = torch.nn.Parameter(
            (torch.randn(4, residual_width, generator=gen) * 0.01).bfloat16().to(device), requires_grad=False
        )
    else:
        module.block_inject_weight = None

    def _ref_mix(res_t):
        norm_t = hc_ref.grouped_rmsnorm(res_t, module.hc_norm.weight, streams=4, eps=1e-6)
        down_t = torch.nn.functional.linear(norm_t, module.input_mix_weight_down.weight)
        bn_t = hc_ref.scaled_silu(down_t, streams=4)
        logits_t = torch.nn.functional.linear(bn_t, module.input_mix_weight_up.weight)
        mixed_t = hc_ref.gate_mean(norm_t, logits_t, streams=4)
        inj_t = (
            torch.nn.functional.linear(norm_t, module.block_inject_weight.weight)
            if has_injection
            else None
        )
        return mixed_t, inj_t

    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-epilogue-m1-{hidden}-{rows}-{int(has_injection)}-{int(emit_mxfp8)}",
        workload_schema="test-hc-epilogue-m1",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        scratch = HyperconnectionScratch.allocate(
            rows, device, lowrank=lowrank, hidden_size=hidden, full_lowrank=lowrank,
        )
        priming = torch.zeros_like(scratch.normalized)
        hc = PreparedHyperconnection(
            module,
            scratch,
            priming_state=priming,
            session=session,
            name="hc",
            emit_mxfp8=emit_mxfp8,
            down_consumer_pdl=True,
        )
        assert hc.down.plan.query.consumer_pdl is True
        assert "scaled_silu" not in hc.plans
        if rows == 1 and not emit_mxfp8:
            assert hc.gate.implementation == "triton_m1_gemv"
            assert hc.gate.fuses_scaled_silu is True
            assert hc.down_fuses_scaled_silu is False
            assert hc.down.plan.query.epilogue_scaled_silu_cols == 0
        else:
            assert hc.down_fuses_scaled_silu is True
            assert hc.gate.fuses_scaled_silu is False
            assert hc.down.plan.query.epilogue_scaled_silu_cols == lowrank
            assert hc.gate.plan is not None
        hc.functional(session=session)
        session.tune(show_progress=False)

        res_buf = (torch.randn((rows, residual_width), generator=gen) * 0.25).bfloat16().to(device).contiguous()
        out_mixed = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=device)
        out_inj = (
            torch.full((rows, 4), float("nan"), dtype=torch.bfloat16, device=device)
            if has_injection
            else None
        )
        out_av = (
            torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
            if emit_mxfp8
            else None
        )
        out_as = (
            torch.zeros((rows, hidden // 32), dtype=torch.uint8, device=device)
            if emit_mxfp8
            else None
        )

        def forward():
            mixed, inj, av, asc = hc.mix_runtime_mxfp8(res_buf)
            out_mixed.copy_(mixed)
            if inj is not None:
                out_inj.copy_(inj)
            if av is not None:
                out_av.copy_(av)
                out_as.copy_(asc)

        compiled = aot_forward(forward)
        compiled(forward)
        torch.cuda.synchronize(device)
        exp_mixed, exp_inj = _ref_mix(res_buf)
        torch.testing.assert_close(out_mixed, exp_mixed, rtol=2e-2, atol=2e-2)
        if has_injection:
            torch.testing.assert_close(out_inj, exp_inj, rtol=2e-2, atol=2e-2)
        if emit_mxfp8:
            ref_encoded = mxfp8.quantize_mxfp8_rows_torch(out_mixed)
            assert torch.equal(out_av, ref_encoded.values)
            assert torch.equal(out_as, ref_encoded.scale_rows.view(torch.uint8).reshape(rows, hidden // 32))

        if rows in (1, 8):
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                compiled(forward)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph, stream=stream):
                    compiled(forward)
                session.freeze()
                for step in range(2):
                    next_res = (
                        torch.randn((rows, residual_width), generator=gen) * (0.2 + 0.1 * step)
                    ).bfloat16().to(device)
                    res_buf.copy_(next_res)
                    out_mixed.fill_(float("nan"))
                    if out_inj is not None:
                        out_inj.fill_(float("nan"))
                    torch.cuda.synchronize(device)
                    before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    with torch.cuda.stream(stream):
                        graph.replay()
                    stream.synchronize()
                    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
                    exp_mixed, exp_inj = _ref_mix(res_buf)
                    torch.testing.assert_close(out_mixed, exp_mixed, rtol=2e-2, atol=2e-2)
                    if has_injection:
                        torch.testing.assert_close(out_inj, exp_inj, rtol=2e-2, atol=2e-2)
            finally:
                stream.synchronize()
                graph.reset()
