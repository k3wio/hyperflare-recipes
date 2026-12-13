# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA numerical parity, overlap, route-packing, and CUDA-graph tests for active MoE experts."""

from __future__ import annotations

import os

import pytest
import torch

from hyperflare_recipes.components.moe import PreparedRouter, RouteRecord, RouterScratch
from hyperflare_recipes.components.row_shard_pack import pack_a4_routes, unpack_a4_routes
from hyperflare_recipes.recipes.qwen38.moe import (
    PreparedQwenMoe,
    QwenMoeWeights,
    SharedExpertWeights,
    calibrate_route_weights,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an explicitly assigned CUDA device",
)


def _cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    return torch.device("cuda", 0)


def _reference_token_alpha_fp64(
    router_logits: torch.Tensor,
    *,
    trained_top_k: int,
    active_experts: int,
    valid_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent FP64 token_alpha reference matching b12x descending top-k tie-break and zero padding."""
    rows, experts = router_logits.shape
    logits64 = router_logits.cpu().double()
    safe = torch.where(torch.isnan(logits64), torch.full_like(logits64, float("-inf")), logits64)
    order = experts - 1 - torch.argsort(safe.flip(1), dim=-1, descending=True, stable=True)
    top_r_ids = order[:, :active_experts].int()
    top_r_vals = safe.gather(1, top_r_ids.long())
    top_k_vals = safe.gather(1, order[:, :trained_top_k])

    def _masked_exp(vals: torch.Tensor, ref_max: torch.Tensor) -> torch.Tensor:
        valid = torch.isfinite(vals) & torch.isfinite(ref_max)
        shifted = torch.where(valid, vals - ref_max, torch.zeros_like(vals))
        return torch.where(valid, torch.exp(shifted), torch.zeros_like(vals))

    max_all = torch.maximum(
        top_r_vals.max(dim=-1, keepdim=True).values,
        top_k_vals.max(dim=-1, keepdim=True).values,
    )
    r_exp = _masked_exp(top_r_vals, max_all)
    k_exp = _masked_exp(top_k_vals, max_all)
    r_sum = r_exp.sum(dim=-1, keepdim=True)
    k_sum = k_exp.sum(dim=-1, keepdim=True)
    raw = torch.where(r_sum > 0, r_exp / r_sum.clamp_min(1e-30), torch.zeros_like(r_exp))
    alpha = torch.where(k_sum > 0, r_sum / k_sum.clamp_min(1e-30), torch.zeros_like(r_sum))
    calibrated = raw * alpha
    if valid_rows < rows:
        top_r_ids[valid_rows:] = -1
        raw[valid_rows:] = 0.0
        calibrated[valid_rows:] = 0.0
    return top_r_ids, raw.float(), calibrated.float()


def _make_synthetic_nvfp4_moe_weights(
    device: torch.device,
    *,
    num_experts: int,
    hidden: int,
    intermediate: int,
    seed: int = 123,
    packed_router_gate: bool = True,
) -> QwenMoeWeights:
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.gemm.blockscaled import pack_weight
    from b12x.moe import fused_moe

    gen = torch.Generator(device="cpu").manual_seed(seed)
    plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=intermediate
        ),
    )
    w13 = torch.randint(0, 256, (num_experts, 2 * intermediate, hidden // 2), generator=gen, dtype=torch.uint8).to(device)
    w2 = torch.randint(0, 256, (num_experts, hidden, intermediate // 2), generator=gen, dtype=torch.uint8).to(device)
    s13 = torch.full((num_experts, 2 * intermediate, hidden // 16), 0.25, dtype=torch.float8_e4m3fn, device=device)
    s2 = torch.full((num_experts, hidden, intermediate // 16), 0.25, dtype=torch.float8_e4m3fn, device=device)
    g13 = torch.full((num_experts,), 0.2, dtype=torch.float32, device=device)
    g2 = torch.full((num_experts,), 0.2, dtype=torch.float32, device=device)
    a1 = torch.full((num_experts,), 1.0, dtype=torch.float32, device=device)
    a2 = torch.full((num_experts,), 1.0, dtype=torch.float32, device=device)
    packed = fused_moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=swizzle_block_scale(s13),
        w2_block_scales=swizzle_block_scale(s2),
        w13_global_scales=g13,
        w2_global_scales=g2,
        input_scale=a1,
        intermediate_scale=a2,
        immutable_input_scales=True,
    )
    experts = fused_moe.prepare_weights(plan=plan, weights=packed)
    router = (torch.randn((num_experts, hidden), generator=gen) * 0.05).bfloat16().to(device)
    gate = (torch.randn((1, hidden), generator=gen) * 0.05).bfloat16().to(device)
    router_and_gate = None
    if packed_router_gate and num_experts % 16 == 0:
        pad = torch.zeros((15, hidden), dtype=torch.bfloat16, device=device)
        router_and_gate = torch.cat((router, gate, pad), dim=0).contiguous()
        router = router_and_gate[:num_experts]
        gate = router_and_gate[num_experts:num_experts + 1]
    w_gu = (torch.randn((2 * intermediate, hidden), generator=gen) * 0.02).to(torch.float8_e4m3fn).to(device)
    w_dn = (torch.randn((hidden, intermediate), generator=gen) * 0.02).to(torch.float8_e4m3fn).to(device)
    shared = SharedExpertWeights(
        gate_up=pack_weight(w_gu, torch.full((2 * intermediate, hidden // 32), 127, dtype=torch.uint8, device=device), recipe="mxfp8"),
        down=pack_weight(w_dn, torch.full((hidden, intermediate // 32), 127, dtype=torch.uint8, device=device), recipe="mxfp8"),
        gate=gate,
    )
    return QwenMoeWeights(router=router, experts=experts, shared=shared, router_and_gate=router_and_gate)


@pytest.mark.parametrize(
    "num_experts,trained_top_k,active_experts",
    [
        (512, 10, 1),
        (512, 10, 4),
        (512, 10, 5),
        (512, 10, 10),
        (512, 10, 16),
        (512, 10, 20),
        (256, 8, 1),
        (256, 8, 3),
        (256, 8, 4),
        (256, 8, 8),
        (256, 8, 12),
        (256, 8, 16),
    ],
)
@pytest.mark.parametrize("compiled", [False, True])
@torch.no_grad()
def test_cuda_router_and_calibrate_parity_and_graph_replay(
    num_experts: int, trained_top_k: int, active_experts: int, compiled: bool
):
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward

    device = _cuda_device()
    tokens = 16
    # Use a packed [tokens, num_experts + 16] backing buffer so router_logits is strided just like _packed_router_gate.
    packed_logits = torch.zeros((tokens, num_experts + 16), dtype=torch.bfloat16, device=device)
    logits = packed_logits[:, :num_experts]
    num_valid = torch.tensor([tokens], dtype=torch.int32, device=device)
    route_top_k = max(active_experts, trained_top_k)
    scratch = RouterScratch.allocate(tokens, device, experts=num_experts, top_k=route_top_k)
    out_ids = torch.empty((tokens, active_experts), dtype=torch.int32, device=device)
    out_raw = torch.empty_like(scratch.weights)
    out_cal = torch.empty((tokens, active_experts), dtype=torch.float32, device=device)

    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        router = PreparedRouter(
            logits, scratch, session=session, name="router", num_valid_tokens=num_valid
        )
        router.functional(session=session)

        def step():
            routes = router(logits, num_valid_tokens=num_valid)
            ids = routes.ids[:, :active_experts].contiguous() if active_experts < trained_top_k else routes.ids
            cal = calibrate_route_weights(
                routes.weights,
                trained_top_k=trained_top_k,
                active_experts=active_experts,
            )
            out_ids.copy_(ids)
            out_raw.copy_(routes.weights)
            out_cal.copy_(cal)

        call = compile_forward(step) if compiled else step
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            call()
        stream.synchronize()
        try:
            with session.capture(), torch.cuda.graph(graph, stream=stream):
                call()
            session.freeze()

            # Replays: full batch (with ties), partial batch (poisoned/NaN/Inf padded rows), zero valid rows,
            # then repeat partial batch to check bit-exact determinism across graph replays.
            gen0 = torch.Generator().manual_seed(101 + active_experts)
            case_full = (torch.randn((tokens, num_experts), generator=gen0) * 2.5).bfloat16()
            case_full[0].zero_()
            case_full[1, :32] = 8.0

            gen1 = torch.Generator().manual_seed(202 + active_experts)
            case_partial = (torch.randn((tokens, num_experts), generator=gen1) * 2.5).bfloat16()
            case_partial[7:, :] = 12.0
            case_partial[8, :] = float("nan")
            case_partial[9, :] = float("inf")
            case_partial[10, :] = float("-inf")

            case_empty = torch.full((tokens, num_experts), float("nan"), dtype=torch.bfloat16)
            case_empty[0, :] = 5.0

            saved_partial = None
            for idx, (values, valid) in enumerate(
                ((case_full, tokens), (case_partial, 7), (case_empty, 0), (case_partial, 7))
            ):
                logits.copy_(values)
                num_valid.fill_(valid)
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                assert after == before

                exp_ids, exp_raw, exp_cal = _reference_token_alpha_fp64(
                    values,
                    trained_top_k=trained_top_k,
                    active_experts=active_experts,
                    valid_rows=valid,
                )
                got_ids = out_ids.cpu()
                got_raw = out_raw.cpu()
                got_cal = out_cal.cpu()
                assert torch.equal(got_ids, exp_ids)
                assert torch.isfinite(got_cal).all()
                if valid < tokens:
                    assert torch.equal(got_ids[valid:], torch.full_like(got_ids[valid:], -1))
                    assert torch.equal(got_cal[valid:], torch.zeros_like(got_cal[valid:]))
                if active_experts == trained_top_k:
                    assert torch.equal(got_cal, got_raw)
                elif valid > 0:
                    torch.testing.assert_close(got_cal[:valid], exp_cal[:valid], rtol=5e-5, atol=5e-6)
                if idx == 1:
                    saved_partial = (got_ids.clone(), got_cal.clone())
                elif idx == 3:
                    assert torch.equal(got_ids, saved_partial[0])
                    assert torch.equal(got_cal, saved_partial[1])
        finally:
            stream.synchronize()
            graph.reset()


def _assert_bf16_reduction_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Verify BF16 MoE output within multi-CTA atomic scatter-reduce repeatability."""
    a = actual.float()
    e = expected.float()
    rel_l2 = ((a - e).norm() / e.norm().clamp_min(1e-6)).item()
    cosine = torch.nn.functional.cosine_similarity(a.reshape(-1), e.reshape(-1), dim=0).item()
    assert rel_l2 <= 0.025, f"rel_l2={rel_l2:.6f} exceeds BF16 atomic reduction bound"
    assert cosine >= 0.999, f"cosine={cosine:.6f} below BF16 atomic reduction bound"
    torch.testing.assert_close(actual, expected, rtol=6e-2, atol=6e-2)


@pytest.mark.parametrize(
    "num_experts,trained_top_k,hidden,intermediate,active_list",
    [
        (512, 10, 2560, 640, (4, 10, 16)),
        (256, 8, 2048, 512, (4, 8, 12)),
    ],
    ids=["qwen38", "qwen4_35b"],
)
@pytest.mark.parametrize("overlap", [True, False])
@torch.no_grad()
def test_cuda_prepared_qwen_moe_overlap_calibration_and_shared_invariance(
    num_experts: int,
    trained_top_k: int,
    hidden: int,
    intermediate: int,
    active_list: tuple[int, ...],
    overlap: bool,
):
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = _cuda_device()
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120/SM121 for NVFP4 routed experts")

    rows = 8
    weights = _make_synthetic_nvfp4_moe_weights(
        device, num_experts=num_experts, hidden=hidden, intermediate=intermediate, seed=77
    )
    gen = torch.Generator(device="cpu").manual_seed(314)
    source = (torch.randn((rows, hidden), generator=gen) * 0.1).bfloat16().to(device)
    baseline_shared = None

    for active in active_list:
        routed_by_norm: dict[str | None, torch.Tensor] = {}
        outputs_by_norm: dict[str | None, torch.Tensor] = {}
        for topk_norm in ((None,) if active == trained_top_k else ("token_alpha", "none")):
            arena = ScratchArena(device, overlap=overlap)
            input_copy = torch.empty_like(source)
            routed_copy = torch.empty_like(source)
            output_copy = torch.empty_like(source)
            shared_copy = torch.empty_like(source)
            with RecordedPreparationSession(
                device=device,
                checkpoint=f"synthetic-moe-{num_experts}-k{active}-{topk_norm}",
                workload_schema="qwen38-moe-active-experts",
                numerical_policy="b12x",
                autotune_effort="off",
                compile_workers=1,
            ) as session:
                session.register_scratch(arena)
                moe = PreparedQwenMoe(
                    input_copy,
                    weights,
                    session=session,
                    name="moe",
                    workspace=arena,
                    projection_workspace=arena,
                    active_experts=active,
                    topk_norm=topk_norm,
                )
                moe.functional(session=session)
                session.tune()
                arena.release_preparation()
                assert (moe.concurrent_shared is not None) == overlap
                assert moe._packed_router_gate is True
                assert moe.top_k == active
                assert moe._calibrate_token_alpha == (active != trained_top_k and topk_norm == "token_alpha")
                assert moe._slice_trained_routes == (active < trained_top_k and topk_norm == "token_alpha")
                assert moe.routing.plan.query.top_k == (
                    max(active, trained_top_k) if moe._calibrate_token_alpha else active
                )
                assert moe.experts.top_k == active

                # Compute reference shared & routed outputs eagerly before graph replay.
                input_copy.copy_(source)
                combined = moe.router_projection(input_copy)
                logits = combined[:, :num_experts]
                gate = combined[:, num_experts:num_experts + 1]
                projected = moe.shared.project_mlp_runtime(input_copy)
                expected_shared = moe.shared.finish_runtime(projected, gate)
                routes = moe.routing(logits)
                expected_ids = routes.ids[:, :active].contiguous() if moe._slice_trained_routes else routes.ids
                expected_weights = (
                    calibrate_route_weights(
                        routes.weights,
                        trained_top_k=trained_top_k,
                        active_experts=active,
                    )
                    if moe._calibrate_token_alpha
                    else routes.weights
                )
                assert expected_ids.shape == (rows, active) and expected_ids.is_contiguous()
                assert expected_weights.shape == (rows, active) and expected_weights.is_contiguous()
                if moe._calibrate_token_alpha:
                    ref_ids, _, ref_cal = _reference_token_alpha_fp64(
                        logits, trained_top_k=trained_top_k, active_experts=active, valid_rows=rows
                    )
                    assert torch.equal(expected_ids.cpu(), ref_ids)
                    torch.testing.assert_close(expected_weights.cpu(), ref_cal, rtol=5e-5, atol=5e-6)
                expected_routed = moe.experts(input_copy, expected_ids, expected_weights)
                expected_out = expected_routed + expected_shared
                if baseline_shared is None:
                    baseline_shared = expected_shared.clone()
                else:
                    torch.testing.assert_close(expected_shared, baseline_shared, rtol=0, atol=0)

                def forward():
                    input_copy.copy_(source)
                    routed, proj, g = moe.parts_runtime(input_copy)
                    routed_copy.copy_(routed)
                    shared_copy.copy_(moe.shared.finish_runtime(proj, g))
                    output_copy.copy_(moe.shared.finish_runtime(proj, g, routed))

                call = compile_forward(forward)
                call()
                torch.cuda.synchronize(device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    call()
                session.freeze()
                try:
                    before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    graph.replay()
                    torch.cuda.synchronize(device)
                    after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    assert after == before
                    # Routed branch carries meaningful signal well above BF16 tolerance.
                    assert routed_copy.abs().max().item() > 1e-2
                    # Shared expert branch is bit-identical across every active expert count and norm mode.
                    torch.testing.assert_close(shared_copy, baseline_shared, rtol=0, atol=0)
                    _assert_bf16_reduction_close(routed_copy, expected_routed)
                    _assert_bf16_reduction_close(output_copy, expected_out)
                    routed_by_norm[topk_norm] = routed_copy.clone()
                    outputs_by_norm[topk_norm] = output_copy.clone()
                finally:
                    torch.cuda.synchronize(device)
                    graph.reset()
        if active != trained_top_k:
            assert (routed_by_norm["token_alpha"].float() - routed_by_norm["none"].float()).abs().max().item() > 0.1
            assert (outputs_by_norm["token_alpha"].float() - outputs_by_norm["none"].float()).abs().max().item() > 0.1


@pytest.mark.parametrize("top_k", [1, 4, 5, 8, 10, 16, 20])
@torch.no_grad()
def test_cuda_a4_route_pack_and_route_record_roundtrip(top_k: int):
    device = _cuda_device()
    rows, hidden = 32, 2560
    gen = torch.Generator().manual_seed(500 + top_k)
    x_q = torch.randint(-1000, 1000, (rows, hidden // 8), generator=gen, dtype=torch.int32).to(device)
    x_sf = torch.randint(-1000, 1000, (rows, hidden // 64), generator=gen, dtype=torch.int32).to(device)
    ids = torch.randint(0, 512, (rows, top_k), generator=gen, dtype=torch.int32).to(device)
    weights = (torch.rand((rows, top_k), generator=gen, dtype=torch.float32) * 1.5).to(device)
    # Include padded rows with id=-1 and exact 0.0 weights.
    ids[-4:] = -1
    weights[-4:] = 0.0

    packed = pack_a4_routes(x_q, x_sf, ids, weights)
    got_q, got_sf, got_ids, got_weights = unpack_a4_routes(packed, hidden=hidden, top_k=top_k)
    assert torch.equal(got_q, x_q)
    assert torch.equal(got_sf, x_sf)
    assert torch.equal(got_ids, ids)
    assert torch.equal(got_weights, weights)

    if top_k % 2 == 0:
        rec = RouteRecord.allocate(rows, top_k, device)
        rec.write(ids, weights)
        out_ids = torch.empty_like(ids)
        out_weights = torch.empty_like(weights)
        rec.read(out_ids, out_weights)
        assert torch.equal(out_ids, ids)
        assert torch.equal(out_weights, weights)
    else:
        with pytest.raises(ValueError, match="16-byte"):
            RouteRecord.allocate(rows, top_k, device)


_CUDA_ROW_SHARD_STATES: dict[int, dict[str, object]] = {}


@torch.library.custom_op("test_qwen38_cuda_row_shard::start", mutates_args=("out",))
def _cuda_row_shard_start(src: torch.Tensor, out: torch.Tensor, deps: list[torch.Tensor], handle: int) -> None:
    state = _CUDA_ROW_SHARD_STATES[handle]
    state["start_contiguous"] = src.is_contiguous()
    state["start_stride"] = tuple(src.stride())
    state["start_ptr"] = src.data_ptr()
    state["start_nbytes"] = src.numel() * src.element_size()
    state["start_ref"] = src


@_cuda_row_shard_start.register_fake
def _fake_cuda_row_shard_start(src, out, deps, handle):
    pass


@torch.library.custom_op("test_qwen38_cuda_row_shard::mid_poison", mutates_args=("mid",))
def _cuda_row_shard_mid_poison(inp: torch.Tensor, mid: torch.Tensor, handle: int) -> None:
    state = _CUDA_ROW_SHARD_STATES[handle]
    mid.view(torch.uint16).fill_(0x7FC0)
    state["mid_ptr"] = mid.data_ptr()
    state["mid_nbytes"] = mid.numel() * mid.element_size()


@_cuda_row_shard_mid_poison.register_fake
def _fake_cuda_row_shard_mid_poison(inp, mid, handle):
    pass


@torch.library.custom_op("test_qwen38_cuda_row_shard::mid_consume", mutates_args=("out",))
def _cuda_row_shard_mid_consume(mid: torch.Tensor, out: torch.Tensor) -> None:
    out.zero_()


@_cuda_row_shard_mid_consume.register_fake
def _fake_cuda_row_shard_mid_consume(mid, out):
    pass


@torch.library.custom_op("test_qwen38_cuda_row_shard::join", mutates_args=("out",))
def _cuda_row_shard_join(
    src: torch.Tensor,
    out: torch.Tensor,
    deps: list[torch.Tensor],
    dep: torch.Tensor,
    handle: int,
) -> None:
    state = _CUDA_ROW_SHARD_STATES[handle]
    start_ref = state["start_ref"]
    state["join_ptr"] = src.data_ptr()
    st = start_ref.shape[0]
    # Reading start_ref at join deterministically observes any pool reuse written by mid_poison.
    out[:st].copy_(start_ref)
    out[st:].copy_(start_ref)


@_cuda_row_shard_join.register_fake
def _fake_cuda_row_shard_join(src, out, deps, dep, handle):
    pass


@pytest.mark.parametrize(
    "hidden,num_experts,trained_top_k,top_k,calibrate",
    [
        (2560, 512, 10, 6, True),
        (2560, 512, 10, 10, False),
        (2560, 512, 10, 20, False),
        (2560, 512, 10, 20, True),
        (2560, 512, 10, 32, True),
        (2048, 256, 8, 20, True),
    ],
    ids=["qwen38-r6-alpha", "qwen38-r10", "qwen38-r20-none", "qwen38-r20-alpha", "qwen38-r32-alpha", "qwen4-r20-alpha"],
)
@torch.no_grad()
def test_cuda_row_shard_ffn_pack_compiled_overlap_preserves_send_buffer(
    hidden: int, num_experts: int, trained_top_k: int, top_k: int, calibrate: bool
):
    """Compiled CUDA row-sharded FFN packing must stay 128B-aligned so Inductor keeps one send buffer across start/join."""
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder
    from ignition.preparation.compilation import compile_forward

    device = _cuda_device()
    st, half = 1024, 2048
    pack_cols = qwen_decoder._ffn_pack_cols(hidden, top_k)
    assert pack_cols % 64 == 0
    route_top_k = max(top_k, trained_top_k) if calibrate else top_k

    gen = torch.Generator(device="cpu").manual_seed(9100 + hidden + top_k + int(calibrate))
    mixed_in = torch.randn((st, hidden), generator=gen, dtype=torch.bfloat16).to(device)
    logits_in = torch.randn((st, num_experts), generator=gen, dtype=torch.bfloat16).to(device)
    topv, topi = torch.topk(logits_in.float(), k=route_top_k, dim=-1, sorted=True)
    raw_ids = topi.to(torch.int32).contiguous()
    raw_weights = torch.softmax(topv, dim=-1).to(torch.float32).contiguous()
    gate_in = torch.randn((st, 1), generator=gen, dtype=torch.bfloat16).to(device)
    proj_in = torch.randn((st, hidden), generator=gen, dtype=torch.bfloat16).to(device)

    out_mixed = torch.empty((half, hidden), dtype=torch.bfloat16, device=device)
    out_ids = torch.empty((half, top_k), dtype=torch.int32, device=device)
    out_wts = torch.empty((half, top_k), dtype=torch.float32, device=device)
    out_gate = torch.empty((half, 1), dtype=torch.bfloat16, device=device)

    def _route_shard(_src):
        ids = raw_ids[:, :top_k].contiguous() if route_top_k != top_k else raw_ids
        weights = (
            calibrate_route_weights(
                raw_weights,
                trained_top_k=trained_top_k,
                active_experts=top_k,
            )
            if calibrate
            else raw_weights
        )
        return ids, weights, gate_in

    def _run_gathered(m, i, w, g):
        out_mixed.copy_(m)
        out_ids.copy_(i)
        out_wts.copy_(w)
        out_gate.copy_(g)
        return m

    stub_moe = SimpleNamespace(
        hidden_size=hidden,
        top_k=top_k,
        route_shard_runtime=_route_shard,
        run_gathered_runtime=_run_gathered,
    )

    handle = hash((hidden, num_experts, top_k, calibrate)) & 0x7FFFFFFF
    _CUDA_ROW_SHARD_STATES[handle] = {}

    def forward():
        ffn_send = qwen_decoder.PreparedDecoder._prepare_ffn_shard(stub_moe, mixed_in)
        send = ffn_send.clone()
        gathered = torch.empty_strided((half, pack_cols), (pack_cols, 1), dtype=torch.bfloat16, device=device)
        _cuda_row_shard_start(send, gathered, [proj_in, ffn_send], handle)
        mid = torch.empty((st, hidden), dtype=torch.bfloat16, device=device)
        _cuda_row_shard_mid_poison(proj_in, mid, handle)
        tmp_out = torch.empty((half, hidden), dtype=torch.bfloat16, device=device)
        _cuda_row_shard_mid_consume(mid, tmp_out)
        _cuda_row_shard_join(send, gathered, [proj_in, ffn_send], tmp_out, handle)
        return qwen_decoder.PreparedDecoder._run_ffn_gathered(stub_moe, gathered)

    graph = torch.cuda.CUDAGraph()
    try:
        call = compile_forward(forward)
        torch.cuda.synchronize(device)
        state = _CUDA_ROW_SHARD_STATES[handle]
        assert state["start_contiguous"] is True
        assert state["start_stride"] == (pack_cols, 1)
        assert state["start_ptr"] == state["join_ptr"]
        overlaps = (
            state["start_ptr"] < state["mid_ptr"] + state["mid_nbytes"]
            and state["mid_ptr"] < state["start_ptr"] + state["start_nbytes"]
        )
        assert not overlaps

        with torch.cuda.graph(graph):
            call()
        out_mixed.zero_()
        out_ids.zero_()
        out_wts.zero_()
        out_gate.zero_()
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert after == before

        expected_weights = (
            calibrate_route_weights(
                raw_weights,
                trained_top_k=trained_top_k,
                active_experts=top_k,
            )
            if calibrate
            else raw_weights
        )
        assert torch.equal(out_mixed[:st], mixed_in)
        assert torch.equal(out_mixed[st:], mixed_in)
        assert torch.equal(out_ids[:st], raw_ids[:, :top_k])
        assert torch.equal(out_ids[st:], raw_ids[:, :top_k])
        assert torch.isfinite(out_wts).all()
        torch.testing.assert_close(out_wts[:st], expected_weights, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out_wts[st:], expected_weights, atol=1e-6, rtol=1e-6)
        assert torch.equal(out_gate[:st], gate_in)
        assert torch.equal(out_gate[st:], gate_in)
    finally:
        torch.cuda.synchronize(device)
        graph.reset()
        _CUDA_ROW_SHARD_STATES.pop(handle, None)
