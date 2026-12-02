# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8 NVFP4 QSA KV cache contract, state layout, and SM120 replay tests."""

from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext

from hyperflare_recipes.fixtures.qsa import QSABenchmarkInputs
from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata, QSAState
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, _identity
from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters, RECIPE
from hyperflare_recipes.recipes.qwen38.state import HybridStateLayout, QSA_LAYERS

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)


def _gpu_context(capability: tuple[int, int], world_size: int = 2) -> ParameterContext:
    gpus = tuple(SimpleNamespace(capability=capability) for _ in range(world_size))
    return ParameterContext(gpus=gpus, world_size=world_size, checkpoint=RECIPE.checkpoints[0])


def test_qwen38_parameters_kv_cache_dtype_validation():
    default = Qwen38Parameters()
    assert default.kv_cache_dtype == "float8_e4m3fn"
    default.validate(_gpu_context((12, 0)))
    default.validate(_gpu_context((10, 3)))

    nvfp4 = replace(default, kv_cache_dtype="nvfp4")
    nvfp4.validate(_gpu_context((12, 0)))
    nvfp4.validate(_gpu_context((12, 1)))
    with pytest.raises(UsageError, match="SM120/121"):
        nvfp4.validate(_gpu_context((10, 3)))


def test_qwen38_identity_and_state_layout_for_nvfp4_kv():
    manifest = SimpleNamespace(
        headers_sha256="headers-digest",
        metadata_sha256={"config.json": "config-digest"},
    )
    fp8_config = PreparationConfig()
    nvfp4_config = PreparationConfig(
        parameters=replace(fp8_config.parameters, kv_cache_dtype="nvfp4")
    )
    assert fp8_config.kv_cache_dtype == "float8_e4m3fn"
    assert nvfp4_config.kv_cache_dtype == "nvfp4"
    assert _identity(manifest, world_size=2, config=fp8_config) != _identity(
        manifest, world_size=2, config=nvfp4_config
    )

    fp8_state = QSAState.allocate(pages=4, slots=2, device=torch.device("cpu"), kv_heads=1)
    nv_state = QSAState.allocate(
        pages=4, slots=2, device=torch.device("cpu"), kv_heads=1, kv_dtype="nvfp4"
    )
    assert fp8_state.main_k_cache.shape == (4, 64, 1, 256)
    assert nv_state.main_k_cache.shape == (4, 64, 1, 144)
    assert nv_state.main_v_cache.shape == (4, 64, 1, 144)
    assert nv_state.main_k_cache.dtype == nv_state.main_v_cache.dtype == torch.uint8
    assert nv_state.compressed_k_cache.dtype == torch.bfloat16
    assert nv_state.compressed_k_cache.shape == fp8_state.compressed_k_cache.shape
    assert fp8_state.main_k_cache.nbytes / nv_state.main_k_cache.nbytes == pytest.approx(256 / 144)

    fp8_layout = HybridStateLayout.build(speculative_tokens=7, world_size=2)
    nv_layout = HybridStateLayout.build(speculative_tokens=7, world_size=2, kv_dtype="nvfp4")
    for layer in QSA_LAYERS:
        k_reg = nv_layout.region(f"qsa.{layer}.boundary_key")
        v_reg = nv_layout.region(f"qsa.{layer}.boundary_value")
        s_reg = nv_layout.region(f"qsa.{layer}.boundary_selector")
        assert k_reg.shape == (64, 1, 144) and k_reg.dtype == torch.uint8
        assert v_reg.shape == (64, 1, 144) and v_reg.dtype == torch.uint8
        assert s_reg.shape == (16, 128) and s_reg.dtype == torch.bfloat16
    assert nv_layout.row_bytes < fp8_layout.row_bytes


@CUDA
def test_qsa_benchmark_fixture_and_nvfp4_cuda_graph_replay():
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in ((12, 0), (12, 1)):
        pytest.skip(f"SM120/121 required, got SM{major}{minor}")

    from b12x.attention import qsa
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda:0")
    batch, tokens, context, pages = 1, 8, 1024, 18
    metadata = QSAMetadata.allocate(tokens=tokens, batch=batch, context=context, device=device)
    state = QSAState.allocate(
        pages=pages, slots=batch + 1, device=device, draft_tokens=7, kv_heads=1, kv_dtype="nvfp4"
    )
    caps = qsa.Caps(
        device=device,
        max_batch=batch,
        kv_dtype=state.main_k_cache.dtype,
        max_raw_state_slots=state.raw_k_ring.shape[0],
        max_q_rows=tokens,
        max_seq_len=context,
        num_main_cache_pages=pages,
        num_compressed_cache_pages=pages,
        main_page_size=64,
        compressed_page_size=16,
        max_speculative_tokens=7,
        position_axes=3,
        q_heads=12,
        kv_heads=1,
        mrope_sections=(11, 11, 10),
        mrope_interleaved=True,
        rms_norm_eps=1e-6,
    )
    query = torch.zeros(tokens, 12, 256, dtype=torch.bfloat16, device=device)
    index_query = torch.zeros(tokens, 4, 128, dtype=torch.bfloat16, device=device)
    index_key = torch.zeros(tokens, 128, dtype=torch.bfloat16, device=device)
    attended = torch.zeros_like(query)
    selected = torch.full((tokens, caps.selection_width), -1, dtype=torch.int32, device=device)
    ones = torch.ones(1, dtype=torch.float32, device=device)
    binding_kw = {
        **{field: getattr(state, field) for field in state.__dataclass_fields__},
        **{
            field: getattr(metadata, field)
            for field in ("main_block_table", "compressed_block_table", "raw_state_slot_ids")
        },
        "index_q_norm_weight": torch.ones(128, dtype=torch.float32, device=device),
        "index_k_norm_weight": torch.ones(128, dtype=torch.float32, device=device),
        "rope_cos": torch.ones(context, 32, dtype=torch.bfloat16, device=device),
        "rope_sin": torch.zeros(context, 32, dtype=torch.bfloat16, device=device),
        "output": attended,
        "selected_positions": selected,
        "k_descale": ones,
        "v_descale": ones,
    }
    dynamic = {
        "query": query,
        "index_query": index_query,
        "raw_index_key": index_key,
        "request_ids": metadata.request_ids,
        "query_positions": metadata.query_positions,
        "rope_positions": metadata.rope_positions,
        "sequence_lengths": metadata.sequence_lengths,
        "query_start_loc": metadata.query_start_loc,
        "num_accepted_tokens": metadata.num_accepted_tokens,
        "is_prefilling": metadata.is_prefilling,
    }
    fixture = QSABenchmarkInputs(caps, binding_kw, dynamic)
    assert fixture.binding["main_k_cache"].dtype == torch.uint8
    assert (fixture.binding["main_k_cache"][..., 128:] == 0x38).all()

    inv_operands = {
        k: fixture.binding[k]
        for k in fixture.binding
        if k not in ("output", "selected_positions", "k_descale", "v_descale")
    }
    inv = qsa.invocation_from_tensors(
        caps,
        request_ids=fixture.dynamic["request_ids"],
        rope_positions=fixture.dynamic["rope_positions"],
        index_query=fixture.dynamic["index_query"],
        raw_index_key=fixture.dynamic["raw_index_key"],
        **inv_operands,
    )
    plan = qsa.plan(caps, invocation=inv)
    with PreparationSession(device=device, compile_workers=1, autotune=False) as sess:
        def prep(mat):
            scr = {
                s.name: torch.empty(s.nbytes, dtype=torch.uint8, device=device)
                for s in mat.scratch_specs()
            }
            b = mat.bind_for_preparation(scratch=scr, **fixture.binding)
            return PreparedCall(run=lambda: mat.run_for_preparation(b, **fixture.dynamic))

        sess.prepare((plan.request(name="qwen38_nvfp4_qsa", prepare_call=prep),))
        scr = {
            s.name: torch.empty(s.nbytes, dtype=torch.uint8, device=device)
            for s in plan.scratch_specs()
        }
        binding = qsa.bind(plan, scratch=scr, **fixture.binding)
        qsa.run(binding, **fixture.dynamic)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            qsa.run(binding, **fixture.dynamic)
        fixture.binding["output"].fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(fixture.binding["output"]).all()
