# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import moe
from hyperflare_recipes.components.moe import PreparedRouter, RouterScratch
from hyperflare_recipes.recipes.qwen38.moe import PreparedQwenMoe, QwenMoeScratch, QwenMoeWeights


@pytest.mark.parametrize("tokens", [1, 4, 17, 4096])
def test_router_declares_exact_fixed_library_abi(tokens):
    logits = torch.zeros((tokens, 512), dtype=torch.bfloat16)
    scratch = RouterScratch.allocate(tokens, "cpu", experts=512, top_k=10)
    requests = []
    session = SimpleNamespace(prepare=lambda batch: requests.extend(batch))
    router = PreparedRouter(logits, scratch, session=session, name="router")
    query = router.plan.query
    assert router.plan.component_id == "moe.route_topk"
    assert (query.num_tokens, query.num_experts, query.top_k) == (tokens, 512, 10)
    assert query.renormalize and query.score_func == "softmax" and query.routed_scaling_factor == 1
    assert (query.logits_row_stride, query.topk_row_stride, query.ids_row_stride, query.weights_row_stride) == (512, 10, 10, 10)
    assert not query.has_correction_bias and not query.has_image_correction_bias and not query.has_image_mask
    assert len(requests) == 1 and requests[0].benchmark_call is None
    primed = []
    call = requests[0].prepare_call(SimpleNamespace(run=lambda *args: primed.append(args)))
    call.run()
    assert primed[0] == (logits, scratch.selected_logits, scratch.ids, scratch.weights)
    assert call.owners == (logits, scratch)
    assert set(scratch.__dataclass_fields__) == {"selected_logits", "ids", "weights"}
    assert scratch.selected_logits.dtype == scratch.weights.dtype == torch.float32
    assert scratch.ids.dtype == torch.int32


def test_router_reuses_preallocated_buffers_through_public_entrypoint(monkeypatch):
    scratch = RouterScratch.allocate(2, "cpu", experts=512, top_k=10)
    pointers = tuple(getattr(scratch, name).data_ptr() for name in scratch.__dataclass_fields__)
    logits = torch.zeros(2, 512, dtype=torch.bfloat16)
    router = PreparedRouter(logits, scratch, session=SimpleNamespace(prepare=lambda _: None), name="router")
    calls = []
    monkeypatch.setattr(moe.fused_moe, "route_topk", lambda *args: calls.append(args))
    router(logits)
    logits.fill_(3)
    router(logits)
    assert len(calls) == 2
    assert all(call == (router.plan, logits, scratch.selected_logits, scratch.ids, scratch.weights) for call in calls)
    assert pointers == tuple(getattr(scratch, name).data_ptr() for name in scratch.__dataclass_fields__)


@pytest.mark.parametrize("experts,top_k", [(0, 1), (5, 10), (512, 0), (1025, 10), (512, True)])
def test_router_rejects_invalid_geometry(experts, top_k):
    with pytest.raises(ValueError, match="router requires"):
        RouterScratch.allocate(1, "cpu", experts=experts, top_k=top_k)


def test_router_rejects_changed_precision():
    scratch = RouterScratch.allocate(1, "cpu", experts=512, top_k=10)
    router = PreparedRouter(torch.zeros(1, 512, dtype=torch.bfloat16), scratch,
        session=SimpleNamespace(prepare=lambda _: None), name="router")
    with pytest.raises(ValueError, match="prepared dtype"):
        router(torch.zeros(1, 512, dtype=torch.float32))


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                   reason="requires an explicitly assigned CUDA device")
@pytest.mark.parametrize("tokens,experts", [(1, 512), (8, 512), (17, 384)])
def test_native_router_ties_fp32_weights_and_changed_input_graph(tokens, experts):
    from b12x.preparation import PreparationSession

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    device = torch.device("cuda", 0)
    logits = torch.zeros((tokens, experts), dtype=torch.bfloat16, device=device)
    scratch = RouterScratch.allocate(tokens, device, experts=experts, top_k=10)
    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        router = PreparedRouter(logits, scratch, session=session, name="router")
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            router(logits)
        stream.synchronize()
        try:
            with session.capture(), torch.cuda.graph(graph, stream=stream):
                router(logits)
            session.freeze()
            for iteration in range(2):
                values = torch.randn((tokens, experts), generator=torch.Generator().manual_seed(13 + iteration)).bfloat16()
                values[0].zero_()
                if tokens > 1:
                    values[1, :32] = 10
                if iteration:
                    values[:, -16:] = 20
                logits.copy_(values)
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_stats(device)
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                after = torch.cuda.memory_stats(device)
                assert before["allocation.all.allocated"] == after["allocation.all.allocated"]
                expected_ids = experts - 1 - torch.argsort(values.flip(1).float(), dim=-1, descending=True, stable=True)[:, :10]
                selected = values.gather(1, expected_ids).float()
                expected_weights = selected.softmax(-1)
                assert torch.equal(scratch.ids.cpu(), expected_ids.int())
                assert torch.equal(scratch.selected_logits.cpu(), selected)
                torch.testing.assert_close(scratch.weights.cpu(), expected_weights, rtol=2e-6, atol=1e-7)
                assert not torch.equal(scratch.weights, scratch.weights.bfloat16().float())
        finally:
            stream.synchronize()
            graph.reset()


def test_complete_recipe_rejects_component_expert_subsets():
    experts = SimpleNamespace(num_experts=2, hidden_size=2560, intermediate_size=640)
    weights = QwenMoeWeights(torch.empty((512, 2560), device="meta"), experts, None)
    with pytest.raises(ValueError, match="all 512 experts"):
        PreparedQwenMoe(torch.empty((1, 2560), device="meta", dtype=torch.bfloat16),
                        weights, session=None, name="invalid-subset")


def test_moe_capacity_views_share_all_serial_layer_intermediates():
    scratch = QwenMoeScratch.allocate(16, "cpu")
    rows = scratch.rows(4)
    assert rows.output.shape == (4, 2560)
    assert rows.output.data_ptr() == scratch.output.data_ptr()
    assert rows.routed_output.data_ptr() == scratch.routed_output.data_ptr()
    assert rows.router.ids.data_ptr() == scratch.router.ids.data_ptr()
    assert rows.shared.gate_up.data_ptr() == scratch.shared.gate_up.data_ptr()
    assert rows.shared.output.data_ptr() != rows.routed_output.data_ptr()
    for capacity in (0, 17):
        with pytest.raises(ValueError, match="capacity"):
            scratch.rows(capacity)


def test_qwen_moe_w4a16_small_m_occupancy_gating_and_validation(monkeypatch):
    from b12x.moe import fused_moe
    from hyperflare_recipes.components import moe as comp_moe
    from hyperflare_recipes.components import moe_sm103
    from hyperflare_recipes.components import tiered_moe_offload
    from hyperflare_recipes.recipes.qwen38 import moe as qwen_moe

    captured = []

    class _DummyProj:
        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace()
            self.accepts_input_encoded = False
            self.gate_projection = SimpleNamespace()

    class _DummyRouter:
        def __init__(self, *args, **kwargs):
            self.plan = SimpleNamespace()

    class _DummyExperts:
        def __init__(self, *args, **kwargs):
            captured.append(kwargs.get("w4a16_small_m_occupancy"))
            self.reduces_into_shared = False
            self.integrated_routing = False
            self.plan = SimpleNamespace()

    monkeypatch.setattr(qwen_moe, "UnquantizedProjection", _DummyProj)
    monkeypatch.setattr(qwen_moe, "PreparedRouter", _DummyRouter)
    monkeypatch.setattr(qwen_moe, "PreparedSharedExpert", _DummyProj)
    monkeypatch.setattr(qwen_moe, "PreparedRoutedExperts", _DummyExperts)
    monkeypatch.setattr(qwen_moe, "register_finalizer", lambda *a, **kw: None)

    def _run_case(
        *,
        tokens,
        num_experts=512,
        hidden=2560,
        intermediate=320,
        prefill=False,
        reserve_sms=0,
        mode=fused_moe.ActivationMode.A16,
        tiered=False,
        sm103_like=False,
    ):
        captured.clear()
        if sm103_like:
            experts = SimpleNamespace(
                num_experts=num_experts,
                hidden_size=hidden,
                intermediate_size=intermediate,
            )
        elif tiered:
            experts = SimpleNamespace(
                num_experts=num_experts,
                hidden_size=hidden,
                intermediate_size=intermediate,
                runtime=SimpleNamespace(
                    staged_experts_weights=SimpleNamespace(
                        plan=SimpleNamespace(activation=SimpleNamespace(mode=mode))
                    )
                ),
            )
        else:
            experts = SimpleNamespace(
                num_experts=num_experts,
                hidden_size=hidden,
                intermediate_size=intermediate,
                plan=SimpleNamespace(activation=SimpleNamespace(mode=mode)),
            )
        weights = qwen_moe.QwenMoeWeights(
            router=torch.empty((num_experts, hidden), dtype=torch.bfloat16),
            experts=experts,
            shared=SimpleNamespace(),
            experts_a4_prefill=(mode == fused_moe.ActivationMode.A16),
        )
        source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
        qwen_moe.PreparedQwenMoe(
            source,
            weights,
            session=SimpleNamespace(),
            name="moe",
            prefill=prefill,
            reserve_sms=reserve_sms,
        )
        assert len(captured) == 1
        return captured[0]

    # Qwen3.8 TP2 narrow A16 experts (I=320)
    assert _run_case(tokens=3) == 2
    assert _run_case(tokens=8) == 2
    assert _run_case(tokens=64) == 2
    assert _run_case(tokens=1) is None
    assert _run_case(tokens=2) is None
    assert _run_case(tokens=64, prefill=True) is None
    assert _run_case(tokens=64, reserve_sms=2) is None
    assert _run_case(tokens=64, intermediate=640) is None
    assert _run_case(tokens=64, mode=fused_moe.ActivationMode.A4) is None
    assert _run_case(tokens=64, sm103_like=True) is None

    # Qwen4-35B geometry (E=256, H=2048, I_tp2=256 and I_tp1=512)
    assert _run_case(tokens=3, num_experts=256, hidden=2048, intermediate=256) == 2
    assert _run_case(tokens=8, num_experts=256, hidden=2048, intermediate=512) == 2
    assert _run_case(tokens=2, num_experts=256, hidden=2048, intermediate=256) is None

    # Tiered OffloadedLayerScales plan lookup
    assert _run_case(tokens=8, tiered=True, mode=fused_moe.ActivationMode.A16) == 2
    assert _run_case(tokens=2, tiered=True, mode=fused_moe.ActivationMode.A16) is None
    assert _run_case(tokens=8, tiered=True, mode=fused_moe.ActivationMode.A4) is None

    # PreparedRoutedExperts validation & scale_invocation isolation
    scale_invs, exec_invs = [], []
    fake_experts = SimpleNamespace(
        num_experts=512,
        has_csf_blocks=True,
        w1_fp4=torch.empty(0), w2_fp4=torch.empty(0),
        w1_blockscale=torch.empty(0), w2_blockscale=torch.empty(0),
        w1_alphas=torch.empty(0), w2_alphas=torch.empty(0),
        a1_gscale=torch.empty(0), a2_gscale=torch.empty(0),
        representation=None,
        nvfp4_csf=None,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="none")),
    )
    monkeypatch.setattr(fused_moe, "materialize_scale_templates", lambda _e: None)
    monkeypatch.setattr(comp_moe, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(comp_moe, "declare", lambda *_a, **_kw: None)
    monkeypatch.setattr(comp_moe, "register_finalizer", lambda *_a, **_kw: None)

    class _FakePlan:
        def request(self, **kw):
            return SimpleNamespace(name=kw["name"])

    def _fake_plan_scale(*_a, **kw):
        scale_invs.append(kw["invocation"])
        return _FakePlan()

    def _fake_plan_exec(*_a, **kw):
        exec_invs.append(kw["invocation"])
        return _FakePlan()

    monkeypatch.setattr(fused_moe, "plan_scale_expansion", _fake_plan_scale)
    monkeypatch.setattr(fused_moe, "plan_execution", _fake_plan_exec)

    src = torch.zeros((8, 2560), dtype=torch.bfloat16)
    ids = torch.zeros((8, 10), dtype=torch.int32)
    wts = torch.full((8, 10), 0.1, dtype=torch.float32)
    out = torch.zeros((8, 2560), dtype=torch.bfloat16)
    for bad in (True, False, 0, 3, "2"):
        with pytest.raises(ValueError, match="w4a16_small_m_occupancy must be 1 or 2"):
            comp_moe.PreparedRoutedExperts(
                src, fake_experts, ids, wts, out, session=SimpleNamespace(), name="m",
                w4a16_small_m_occupancy=bad,
            )
    comp_moe.PreparedRoutedExperts(
        src, fake_experts, ids, wts, out, session=SimpleNamespace(), name="m",
        w4a16_small_m_occupancy=2,
    )
    assert "w4a16_small_m_occupancy" not in scale_invs[0]
    assert exec_invs[0]["w4a16_small_m_occupancy"] == 2

    # Sm103RoutedExperts validates w4a16_small_m_occupancy as a no-op
    for bad in (True, 0, 3):
        with pytest.raises(ValueError, match="w4a16_small_m_occupancy must be 1 or 2"):
            moe_sm103.Sm103RoutedExperts(
                src, SimpleNamespace(hidden_size=2560), ids, wts, out,
                session=SimpleNamespace(), name="sm103", w4a16_small_m_occupancy=bad,
            )

    # PreparedTieredRoutedExperts validates and forwards w4a16_small_m_occupancy to staged
    tiered_seen = []

    class _FakeStagedExperts:
        def __init__(self, *args, **kwargs):
            tiered_seen.append(kwargs.get("w4a16_small_m_occupancy"))
            self.plan = SimpleNamespace()

    monkeypatch.setattr(tiered_moe_offload, "PreparedRoutedExperts", _FakeStagedExperts)
    fake_layer_scales = SimpleNamespace(
        a1_gscale=torch.empty(0), w1_alphas=torch.empty(0),
        a2_gscale=torch.empty(0), w2_alphas=torch.empty(0),
    )
    fake_runtime = SimpleNamespace(
        stream_handle=0,
        layout=SimpleNamespace(slab_bytes=0, b_w1=0, b_w2=0, b_w1s=0, b_w2s=0),
        config=SimpleNamespace(s_active_decode=64, s_active_prefill=64, predictor_mode="none"),
        layer_scales=[fake_layer_scales],
        horizons_for_layer=lambda _l: (-1, -1),
        router_weights=[],
        router_biases=[],
        staged_experts_weights=SimpleNamespace(),
    )
    fake_offloaded = SimpleNamespace(runtime=fake_runtime, layer=0)
    for bad in (True, 0, 3):
        with pytest.raises(ValueError, match="w4a16_small_m_occupancy must be 1 or 2"):
            tiered_moe_offload.PreparedTieredRoutedExperts.from_offloaded_scales(
                src, fake_offloaded, ids, wts, out,
                session=SimpleNamespace(), name="tiered", w4a16_small_m_occupancy=bad,
            )
    tiered_moe_offload.PreparedTieredRoutedExperts.from_offloaded_scales(
        src, fake_offloaded, ids, wts, out,
        session=SimpleNamespace(), name="tiered", w4a16_small_m_occupancy=2,
    )
    assert tiered_seen == [2]


def _requires_sm120_cuda() -> None:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    if torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("requires SM120 GPU")


@pytest.mark.parametrize("tokens", [8, 32])
def test_prepared_routed_experts_w4a16_small_m_occupancy_2_cuda_parity(tokens: int):
    _requires_sm120_cuda()
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.moe import fused_moe
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    num_experts, hidden, intermediate, top_k = 32, 512, 320, 4
    gen = torch.Generator(device="cpu").manual_seed(6100 + tokens)
    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=intermediate,
        ),
    )
    w13 = torch.randint(0, 256, (num_experts, 2 * intermediate, hidden // 2), generator=gen, dtype=torch.uint8).to(device)
    w2 = torch.randint(0, 256, (num_experts, hidden, intermediate // 2), generator=gen, dtype=torch.uint8).to(device)
    s13 = torch.full((num_experts, 2 * intermediate, hidden // 16), 0.25, dtype=torch.float8_e4m3fn, device=device)
    s2 = torch.full((num_experts, hidden, intermediate // 16), 0.25, dtype=torch.float8_e4m3fn, device=device)
    g13 = torch.full((num_experts,), 0.01, dtype=torch.float32, device=device)
    g2 = torch.full((num_experts,), 0.01, dtype=torch.float32, device=device)
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    packed = fused_moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=swizzle_block_scale(s13),
        w2_block_scales=swizzle_block_scale(s2),
        w13_global_scales=g13,
        w2_global_scales=g2,
        input_scale=ones,
        intermediate_scale=ones,
        immutable_input_scales=True,
    )
    experts = fused_moe.prepare_weights(plan=weight_plan, weights=packed)

    src = (torch.randn((tokens, hidden), generator=gen) * 0.25).bfloat16().to(device).contiguous()
    ids = torch.stack([torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(tokens)]).to(
        device=device, dtype=torch.int32
    ).contiguous()
    wts = torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    ).contiguous()

    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-w4a16-occ2-{tokens}",
        workload_schema="test-w4a16-occ2",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)
        src_ex = torch.zeros_like(src)
        ids_ex = torch.zeros_like(ids)
        wts_ex = torch.full_like(wts, 1.0 / top_k)
        out_ex1 = torch.zeros_like(src)
        out_ex2 = torch.zeros_like(src)
        op_occ1 = PreparedRoutedExperts(
            src_ex, experts, ids_ex, wts_ex, out_ex1,
            session=session, name="occ1", workspace=arena, w4a16_small_m_occupancy=1,
        ).functional(session=session)
        op_occ2 = PreparedRoutedExperts(
            src_ex, experts, ids_ex, wts_ex, out_ex2,
            session=session, name="occ2", workspace=arena, w4a16_small_m_occupancy=2,
        ).functional(session=session)
        assert op_occ1.plan.query.controls["w4a16_small_m_occupancy"] == 1
        assert op_occ2.plan.query.controls["w4a16_small_m_occupancy"] == 2
        session.tune(show_progress=False)
        arena.release_preparation()

        out1 = torch.full_like(src, float("nan"))
        out2 = torch.full_like(src, float("nan"))

        def run():
            out1.copy_(op_occ1(src, ids, wts))
            out2.copy_(op_occ2(src, ids, wts))

        aot_forward(run)(run)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out1).all() and torch.isfinite(out2).all()
        torch.testing.assert_close(out2, out1, rtol=1e-2, atol=1e-2)
