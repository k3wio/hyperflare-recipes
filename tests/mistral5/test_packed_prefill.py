# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and CUDA execution tests for Mistral 5 packed multi-request terminal prefill."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes import recipes
from hyperflare_recipes.components.collectives import DMA_PREFILL_TOKENS
from hyperflare_recipes.components.packed_prefill import packed_prefill_graph_name
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import PackedPrefillParameters
from hyperflare_recipes.recipes.mistral5 import bootstrap as bmod
from hyperflare_recipes.recipes.mistral5 import contract, frontend
from hyperflare_recipes.recipes.mistral5.attention import SparseMQAMetadata
from hyperflare_recipes.recipes.mistral5.bootstrap import (
    BatchInputs,
    MISTRAL5_PACKED_PREFILL_CANDIDATES,
    MISTRAL5_SMALL_BATCH_PACKED_PREFILL_CANDIDATES,
    PreparationConfig,
    _Mistral5Batch,
    _PreparedMTPPrefill,
    _PreparedTextGeneration,
    _absorb_capacities,
    _decoder_needs_token_page_table,
    _one_shot_all_reduce_tokens,
    _preparation_identities,
)
from hyperflare_recipes.recipes.mistral5.decoder import (
    Mistral5Metadata,
    PreparedMistral5Decoder,
    _expand_embedding_kernel,
    _gather_rows_bf16_kernel,
    _num_warps_for_block,
)
from hyperflare_recipes.recipes.mistral5.frontend import VOCABULARY
from hyperflare_recipes.recipes.mistral5.mtp import MTP_PAGE_SIZE, PreparedMistral5MTP
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS
from hyperflare_recipes.recipes.mistral5.recipe import RECIPE, Mistral5Parameters
from ignition.components.capacity import serving_modes, speculative_token_capacity
from ignition.components.completion import (
    CompletionOutputs,
    EMITTED_COUNT_FIELD,
    TOKEN_FIELD,
    VECTOR_TOKENS_FIELD,
)
from ignition.components.sampling import (
    ERROR,
    RUNNING,
    DeviceRequestState,
    RequestAdmission,
)
from ignition.parameters import ParameterContext
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda", 0)


def _with_packed(params: Mistral5Parameters, enabled: bool, **overrides) -> Mistral5Parameters:
    return replace(params, packed_prefill=PackedPrefillParameters(enabled=enabled), **overrides)


def test_packed_prefill_parameters_and_shape_catalog_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Packed prefill defaults off, round-trips CLI parameters, and filters Contract 3 shapes."""
    default_cfg = PreparationConfig()
    assert default_cfg.packed_prefill is False
    assert default_cfg.packed_prefill_shapes == ()
    assert default_cfg.packed_prefill_max_tokens == 0
    assert default_cfg.packed_prefill_max_batch == 1

    with pytest.raises(TypeError):
        PackedPrefillParameters(enabled=1)  # type: ignore[arg-type]

    ckpt = recipes.resolve("nemochonk-nano").checkpoint
    ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=1)
    assert "--packed-prefill" not in RECIPE.parameters.reproduction_args(ctx)
    enabled_params = _with_packed(RECIPE.parameters, True)
    assert "--packed-prefill" in enabled_params.reproduction_args(ctx)
    assert enabled_params.to_dict(ctx)["packed_prefill"] is True
    assert RECIPE.parameters.to_dict(ctx)["packed_prefill"] is False

    # Small-batch and standard-batch shape selection across concurrency and chunk limits.
    cases = [
        (1, 4096, ()),
        (2, 4096, MISTRAL5_SMALL_BATCH_PACKED_PREFILL_CANDIDATES),
        (2, 512, ((2, 128, 256), (2, 256, 512))),
        (4, 4096, ((4, 128, 512), (4, 256, 1024), (4, 512, 2048))),
        (
            8,
            4096,
            (
                (4, 128, 512),
                (8, 128, 1024),
                (4, 256, 1024),
                (8, 256, 2048),
                (4, 512, 2048),
                (8, 512, 4096),
            ),
        ),
        (16, 4096, MISTRAL5_PACKED_PREFILL_CANDIDATES),
        (
            16,
            2048,
            (
                (4, 128, 512),
                (8, 128, 1024),
                (16, 128, 1024),
                (16, 128, 2048),
                (4, 256, 1024),
                (8, 256, 2048),
                (4, 512, 2048),
            ),
        ),
    ]
    for max_active, chunk, expected in cases:
        cfg = PreparationConfig(
            parameters=_with_packed(
                default_cfg.parameters,
                True,
                max_concurrency=max_active,
                prefill_chunk=chunk,
            )
        )
        assert cfg.packed_prefill is True
        assert cfg.packed_prefill_shapes == expected
        for batch, width, packed in cfg.packed_prefill_shapes:
            assert 2 <= batch <= cfg.request_capacity
            assert 1 <= width <= packed
            assert max(64, batch) <= packed <= batch * width
            assert packed % 64 == 0
            assert packed <= cfg.prefill_chunk_size
        if expected:
            assert cfg.packed_prefill_max_tokens == max(p_tok for _, _, p_tok in expected)
            assert cfg.packed_prefill_max_batch == max(b for b, _, _ in expected)
        else:
            assert cfg.packed_prefill_max_tokens == 0
            assert cfg.packed_prefill_max_batch == 1

    # Missing TERMINAL_PREFILL support rejects --packed-prefill but allows default off.
    monkeypatch.setattr("hyperflare_recipes.components.packed_prefill.has_terminal_prefill_op", lambda: False)
    PreparationConfig(parameters=_with_packed(default_cfg.parameters, False, max_concurrency=4))
    with pytest.raises(ValueError, match="TERMINAL_PREFILL"):
        PreparationConfig(parameters=_with_packed(default_cfg.parameters, True, max_concurrency=4))


def test_packed_prefill_identities_and_sizing_helpers_cpu() -> None:
    """Packed prefill preserves tuning_identity for --reuse-weights and updates absorb/all-reduce bounds."""
    base = PreparationConfig().parameters
    cfg_off = PreparationConfig(parameters=_with_packed(base, False, max_concurrency=8, prefill_chunk=4096))
    cfg_on = PreparationConfig(parameters=_with_packed(base, True, max_concurrency=8, prefill_chunk=4096))

    params_json = {"dim": 4096, "n_layers": 32}
    shards = ["aa" * 32]
    tune_off, ns_off, id_off = _preparation_identities(params_json, shards, cfg_off, world_size=1)
    tune_on, ns_on, id_on = _preparation_identities(params_json, shards, cfg_on, world_size=1)

    assert tune_off == tune_on
    assert "packed_prefill" not in ns_off
    assert ns_on["packed_prefill"] is True
    assert id_off != id_on

    # MTP absorb capacities include every packed token capacity (including 256 for C=2).
    cfg_c2 = PreparationConfig(parameters=_with_packed(base, True, max_concurrency=2, prefill_chunk=1024))
    absorb_c2 = _absorb_capacities(cfg_c2, cfg_c2.request_capacity)
    assert {256, 512, 1024} <= set(absorb_c2)

    absorb_c8 = _absorb_capacities(cfg_on, cfg_on.request_capacity)
    assert {512, 1024, 2048, 4096} <= set(absorb_c8)

    # One-shot all-reduce bound covers packed shapes below DMA_PREFILL_TOKENS (1024) when DMA is active,
    # and the full prefill chunk when DMA is disabled.
    cfg_small_chunk = PreparationConfig(
        parameters=_with_packed(base, True, max_concurrency=4, prefill_chunk=1024)
    )
    assert _one_shot_all_reduce_tokens(
        cfg_small_chunk, cfg_small_chunk.request_capacity, uses_prefill_dma=False
    ) >= 1024
    one_shot_dma = _one_shot_all_reduce_tokens(
        cfg_on, cfg_on.request_capacity, uses_prefill_dma=True
    )
    assert 512 <= one_shot_dma < DMA_PREFILL_TOKENS


def test_shared_token_page_table_and_decoder_needs_helper_cpu() -> None:
    """Packed shapes share one token_page_table slice and skip copying when all indexers use grouped request IDs."""
    blocks = 16
    shared_backing = torch.zeros((2048, blocks), dtype=torch.int32)
    meta_a = Mistral5Metadata.allocate(
        512,
        4,
        blocks,
        "cpu",
        shared_page_table=False,
        token_page_table=shared_backing[:512],
        logit_rows=4,
    )
    meta_b = Mistral5Metadata.allocate(
        2048,
        8,
        blocks,
        "cpu",
        shared_page_table=False,
        token_page_table=shared_backing[:2048],
        logit_rows=8,
    )
    assert meta_a.sparse_mqa.shared_page_table is False
    assert meta_b.sparse_mqa.shared_page_table is False
    assert meta_a.sparse_mqa.token_page_table.data_ptr() == shared_backing.data_ptr()
    assert meta_b.sparse_mqa.token_page_table.data_ptr() == shared_backing.data_ptr()
    assert tuple(meta_a.logit_row_indices.shape) == (4,)
    assert tuple(meta_b.logit_row_indices.shape) == (8,)

    with pytest.raises(ValueError, match="cannot be combined"):
        SparseMQAMetadata.allocate(
            512, 1, blocks, "cpu", shared_page_table=True, token_page_table=shared_backing[:512]
        )
    with pytest.raises(ValueError, match="contiguous int32"):
        SparseMQAMetadata.allocate(
            512, 4, blocks, "cpu", token_page_table=shared_backing[:256]
        )
    with pytest.raises(ValueError, match="contiguous int32"):
        SparseMQAMetadata.allocate(
            512, 4, blocks, "cpu", token_page_table=torch.zeros((512, blocks), dtype=torch.int64)
        )
    with pytest.raises(ValueError, match="contiguous int32"):
        SparseMQAMetadata.allocate(
            512, 4, blocks, "cpu", token_page_table=shared_backing[:1024:2]
        )

    def _make_decoder(grouped_flags: tuple[bool, ...]):
        blocks_list = [
            SimpleNamespace(spec=SimpleNamespace(is_sparse_mqa=False), mixer=object()),
            *[
                SimpleNamespace(
                    spec=SimpleNamespace(is_sparse_mqa=True),
                    mixer=SimpleNamespace(indexer=SimpleNamespace(_use_grouped_request_ids=flag)),
                )
                for flag in grouped_flags
            ],
        ]
        return SimpleNamespace(blocks=tuple(blocks_list))

    # Empty indexers, any ungrouped indexer, or DCP shards all require materializing token_page_table.
    assert _decoder_needs_token_page_table(_make_decoder(()), shards=None) is True
    assert _decoder_needs_token_page_table(_make_decoder((False,)), shards=None) is True
    assert _decoder_needs_token_page_table(_make_decoder((True, False)), shards=None) is True
    assert _decoder_needs_token_page_table(_make_decoder((True, True)), shards=object()) is True
    # Only when every SparseMQA indexer uses grouped request_ids on non-DCP can the copy be skipped.
    assert _decoder_needs_token_page_table(_make_decoder((True, True)), shards=None) is False


def test_packed_batch_init_guards_and_mtp_vmm_dispatch_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """_Mistral5Batch guards packed prefill args and _PreparedMTPPrefill clamps against VMM capacity."""
    meta_packed = Mistral5Metadata.allocate(32, 4, 4, "cpu", logit_rows=4)
    fake_inputs = SimpleNamespace(
        page_tables=torch.full((4, 4), -1, dtype=torch.int32),
        row_slot_ids=torch.full((4,), -1, dtype=torch.int32),
        row_generations=torch.zeros(4, dtype=torch.int64),
        live_rows=torch.zeros(1, dtype=torch.int32),
    )
    fake_requests = SimpleNamespace(capacity=4, generation=torch.zeros(4, dtype=torch.int64))
    pages = torch.tensor([16], dtype=torch.int64)

    with pytest.raises(ValueError, match="forbid vision validators"):
        _Mistral5Batch(
            fake_inputs,
            fake_requests,
            meta_packed,
            mode="prefill",
            shard=TensorParallelShard(0, 1),
            pages=pages,
            validate_prefill=lambda t, l: torch.ones(1, dtype=torch.bool),
            max_query_tokens=16,
        )
    for bad_max_q in (None, 0, -4, 33):
        with pytest.raises(ValueError, match="max_query_tokens"):
            _Mistral5Batch(
                fake_inputs,
                fake_requests,
                meta_packed,
                mode="prefill",
                shard=TensorParallelShard(0, 1),
                pages=pages,
                max_query_tokens=bad_max_q,
            )

    # _PreparedMTPPrefill with b.rows > 1 clamps state rows against pool.memory_capacity[0] - 1
    # (preserving dynamic VMM growth past export-time last_hidden.shape[0]) and dispatches absorb_packed.
    dim, batch_rows, packed_tokens = 8, 4, 16
    gathered_indices: list[list[int]] = []

    def _capture_gather(src, row_indices, dst):
        gathered_indices.append(row_indices.tolist())
        # Fill deterministic rows indexed by row_indices without indexing past export-time src.shape[0].
        for i, r_idx in enumerate(row_indices.tolist()):
            dst[i].fill_(float(r_idx + 1))

    monkeypatch.setattr(bmod, "gather_rows", _capture_gather)

    batch = SimpleNamespace(
        rows=batch_rows,
        tokens=packed_tokens,
        capacity=8,
        requests=SimpleNamespace(generation=torch.zeros(8, dtype=torch.int64)),
        inputs=SimpleNamespace(
            row_slot_ids=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            # Row 1 uses a dynamically grown VMM state row (25 > export-time shape[0]=10, < mem_cap=64).
            # Row 2 exceeds mem_cap (99 -> clamped to 63); Row 3 is negative (-5 -> clamped to 0).
            request_state_rows=torch.tensor(
                [[2], [25], [99], [-5], [0], [0], [0], [0]], dtype=torch.int64
            ),
        ),
        metadata=SimpleNamespace(
            gdp=SimpleNamespace(query_start_loc=torch.tensor([0, 4, 9, 9, 9], dtype=torch.int32)),
            sparse_mqa=SimpleNamespace(
                request_ids=torch.tensor(
                    [0, 0, 0, 0, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1], dtype=torch.int32
                )
            ),
        ),
        token_ids_i64=torch.arange(packed_tokens, dtype=torch.int64),
    )
    pool = SimpleNamespace(
        last_hidden=torch.zeros((10, dim), dtype=torch.bfloat16),
        memory_capacity=torch.tensor([64, 128], dtype=torch.int64),
    )
    final_hidden = torch.arange(packed_tokens * dim, dtype=torch.bfloat16).reshape(packed_tokens, dim)
    active = torch.tensor([True, True, False, False])
    starts = torch.tensor([0, 10, 0, 0], dtype=torch.int64)
    safe_slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    draft_tables = torch.arange(32, dtype=torch.int32).reshape(8, 4)

    packed_calls: list[dict[str, object]] = []

    class _FakeMTP:
        def absorb_packed(
            self,
            token_ids,
            hidden_states,
            previous_hidden,
            *,
            row_ids,
            row_starts,
            start_positions,
            active,
            page_tables,
        ):
            packed_calls.append(
                dict(
                    token_ids=token_ids,
                    hidden_states=hidden_states,
                    previous_hidden=previous_hidden,
                    row_ids=row_ids,
                    row_starts=row_starts,
                    start_positions=start_positions,
                    active=active,
                    page_tables=page_tables,
                )
            )

        def absorb_batch(self, *args, **kwargs):
            raise AssertionError("packed prefill must dispatch to absorb_packed, not absorb_batch")

    gen = SimpleNamespace(
        batch=batch,
        pool=pool,
        decoder=SimpleNamespace(config=SimpleNamespace(dim=dim)),
        forward=lambda *, draft_tables=None: (final_hidden, active, starts, safe_slots),
    )
    op = _PreparedMTPPrefill(gen, _FakeMTP(), draft_tables)
    op()

    assert gathered_indices == [[2, 25, 63, 0]]
    assert len(packed_calls) == 1
    call = packed_calls[0]
    assert call["token_ids"] is batch.token_ids_i64
    assert call["hidden_states"] is final_hidden
    assert call["previous_hidden"].shape == (batch_rows, dim)
    assert float(call["previous_hidden"][1, 0].item()) == 26.0
    assert call["row_ids"] is batch.metadata.sparse_mqa.request_ids
    assert call["row_starts"].tolist() == [0, 4, 9, 9]
    assert call["start_positions"] is starts
    assert call["active"] is active
    assert torch.equal(call["page_tables"], draft_tables[safe_slots])


@pytest.mark.parametrize("include_vision", [True, False])
@pytest.mark.parametrize("include_mtp", [True, False])
@pytest.mark.parametrize("steering", [False, True])
def test_packed_prefill_contract_text_only_bindings_cpu(
    include_vision: bool,
    include_mtp: bool,
    steering: bool,
) -> None:
    """Packed terminal_prefill graphs bind Contract 3 metadata and omit all vision bindings."""
    cfg = PreparationConfig(
        parameters=_with_packed(
            PreparationConfig().parameters,
            True,
            max_concurrency=8,
            prefill_chunk=4096,
            speculation=RECIPE.parameters.speculation if include_mtp else None,
        )
    )
    slots = cfg.request_capacity
    blocks = 4
    pages = 8
    steer_field = ("steering_scales",) if steering else ()
    base_prefill = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "token_ids",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
        *steer_field,
    )
    buffers: dict[str, torch.Tensor] = {
        "request_state_rows": torch.zeros((slots, 8), dtype=torch.int64),
        "row_slot_ids": torch.full((slots,), -1, dtype=torch.int32),
        "row_generations": torch.zeros(slots, dtype=torch.int64),
        "live_rows": torch.zeros(1, dtype=torch.int32),
        "query_lengths": torch.zeros(slots, dtype=torch.int32),
        "token_ids": torch.zeros(cfg.prefill_chunk_size, dtype=torch.int64),
        "page_tables": torch.full((slots, blocks), -1, dtype=torch.int32),
        "sample_enabled": torch.zeros(slots, dtype=torch.int32),
        "sampling_grammar_mask": torch.full((slots, (VOCABULARY + 31) // 32), -1, dtype=torch.int32),
        "state_pool": torch.zeros((slots + 2, 1024), dtype=torch.uint8),
        "request_pending_token": torch.full((slots,), -1, dtype=torch.int64),
    }
    if steering:
        buffers["steering_scales"] = torch.zeros(slots, dtype=torch.float32)
    if include_mtp:
        buffers["draft_page_tables"] = torch.full((slots, blocks), -1, dtype=torch.int32)
    if include_vision:
        buffers["vision_token_indices"] = torch.full((cfg.prefill_chunk_size,), -1, dtype=torch.int32)
        buffers["vision_feature_slot"] = torch.full((1,), -1, dtype=torch.int32)

    signatures: dict[str, GraphSignature] = {}
    for enabled in serving_modes(include_mtp, False):
        suffix = "-no-mtp" if include_mtp and not enabled else ""
        for b_rows, req_tokens, packed_tokens in cfg.packed_prefill_shapes:
            fields = list(base_prefill)
            if enabled:
                fields.append("draft_page_tables")
            signatures[packed_prefill_graph_name(b_rows, req_tokens, packed_tokens, suffix=suffix)] = GraphSignature(
                "terminal_prefill",
                b_rows,
                req_tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed_tokens,
            )

    fake_layout = SimpleNamespace(
        row_bytes=1024,
        region=lambda name: SimpleNamespace(offset=0, nbytes=8, dtype=torch.int64, shape=(1,)),
        regions=(),
    )
    fake_pool = SimpleNamespace(
        layout=fake_layout,
        backing=buffers["state_pool"],
        pages={"block0.key": torch.zeros((pages, 64), dtype=torch.uint8)},
        config=None,
    )
    model_contract = contract.prepare(
        signatures,
        buffers,
        fake_pool,
        include_vision=include_vision,
        draft_lag=1 if include_mtp else None,
        page_tokens=PAGE_TOKENS,
        steering=steering,
    )

    expected_count = len(cfg.packed_prefill_shapes) * (2 if include_mtp else 1)
    assert len(model_contract["graphs"]) == expected_count
    for entry in model_contract["graphs"]:
        assert entry["graph"].startswith("packed-terminal-prefill-")
        assert entry["kind"] == p.TERMINAL_PREFILL
        bound = {inp["buffer"] for inp in entry["inputs"]}
        assert {"token_ids", "query_lengths", "page_tables", "sample_enabled"} <= bound
        assert ("steering_scales" in bound) == steering
        # Contract 3 forbids vision bindings on B >= 2 packed prefill graphs even for multimodal builds.
        assert "vision_token_indices" not in bound
        assert "vision_feature_slot" not in bound
        is_no_mtp = entry["graph"].endswith("-no-mtp")
        assert ("draft_page_tables" in bound) == (include_mtp and not is_no_mtp)


@pytest.mark.parametrize("max_concurrency", [2, 4, 8])
@pytest.mark.parametrize(
    ("include_vision", "include_mtp"),
    [(True, True), (False, True), (True, False), (False, False)],
)
def test_packed_prefill_native_helios_catalog_validation_cpu(
    tmp_path: Path,
    max_concurrency: int,
    include_vision: bool,
    include_mtp: bool,
) -> None:
    """Rust Helios validate_prepared_contract and validate_prepared_catalog accept packed prefill catalogs."""
    import flare_heliopause

    validate_contract = getattr(flare_heliopause, "validate_prepared_contract", None)
    validate_catalog = getattr(flare_heliopause, "validate_prepared_catalog", None)
    if validate_contract is None or validate_catalog is None:
        pytest.skip("requires flare_heliopause built with the qualification feature")

    from tests.mistral5.test_bootstrap import _require_snapshot, _synthetic_catalog

    snap = _require_snapshot()
    cfg, model_contract, manifest = _synthetic_catalog(
        snap,
        include_vision=include_vision,
        include_mtp=include_mtp,
        packed_prefill=True,
        max_concurrency=max_concurrency,
        prefill_chunk=4096,
    )
    assert cfg.packed_prefill is True
    assert len(cfg.packed_prefill_shapes) >= 3
    validate_contract(manifest, json.dumps(model_contract))

    fe_settings = frontend.prepare(snap, language_model_only=not include_vision)
    assets = frontend.runtime_assets(snap)
    file_assets: dict[str, dict[str, str]] = {}
    for asset_name, payload in assets.items():
        dest = tmp_path / f"{asset_name}.asset"
        dest.write_text(payload["text"], encoding="utf-8")
        file_assets[asset_name] = {"path": str(dest), "sha256": payload["sha256"]}
    server_config: dict[str, object] = {
        "identity": "00" * 32,
        "model_id": RECIPE.served_model_name,
        "max_sequence_tokens": cfg.context,
        "prefill_chunk_size": cfg.prefill_chunk_size,
        "pages": 4096,
        "state_rows": cfg.request_capacity + 8,
        "snapshots": 8,
        "page_tokens": PAGE_TOKENS,
        "frontend": fe_settings,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": file_assets,
        "model_contract": model_contract,
    }
    if include_mtp:
        server_config.update(
            speculative_widths=list(cfg.speculative_widths),
            speculative_token_capacity=speculative_token_capacity(
                cfg.max_active,
                max(cfg.speculative_widths),
                cfg.speculative_token_capacity,
            ),
            speculative_fixed_width=cfg.speculative_fixed_width,
        )
    validate_catalog(manifest, json.dumps(server_config))


def test_packed_prefill_batch_validation_compaction_and_request_ids_cuda() -> None:
    """Real CUDA _Mistral5Batch packed validation, source_starts compaction, request_ids=-1 tail, and skip-copy."""
    device = _require_cuda()
    vocab, cap, rows, max_query, packed_tokens, blocks = 4096, 8, 4, 16, 32, 4
    pages_cap = torch.tensor([32], dtype=torch.int64, device=device)
    state_cap = torch.tensor([16], dtype=torch.int64, device=device)

    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=cap)
    inputs = BatchInputs.allocate(packed_tokens, blocks, device, capacity=cap, steering=True)
    draft_tables = torch.full((cap, blocks), -1, dtype=torch.int32, device=device)
    shared_tpt = torch.zeros((packed_tokens, blocks), dtype=torch.int32, device=device)
    meta = Mistral5Metadata.allocate(
        packed_tokens,
        rows,
        blocks,
        device,
        shared_page_table=False,
        token_page_table=shared_tpt,
        logit_rows=rows,
        steering=True,
    )
    batch = _Mistral5Batch(
        inputs,
        requests,
        meta,
        mode="prefill",
        shard=TensorParallelShard(0, 1),
        pages=pages_cap,
        state_capacity=state_cap,
        max_query_tokens=max_query,
        populate_token_page_table=True,
    )

    def _run_step(*, use_draft: bool = True):
        val_in, present = batch.validate(draft_tables=draft_tables if use_draft else None)
        return batch.begin(val_in, present)

    # 1) Mixed fresh (slot 0, pos=0, len=5) + continuing (slot 2, pos=10, len=7) + inactive tail (live_rows=2).
    tok_lane0 = [101, 102, 103, 104, 105]
    tok_lane1 = [201, 202, 203, 204, 205, 206, 207]
    requests.admit(
        0,
        RequestAdmission(generation=1, seed=1, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
        tok_lane0,
        consumed_tokens=0,
    )
    requests.admit(
        2,
        RequestAdmission(generation=3, seed=2, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
        list(range(10)) + tok_lane1,
        consumed_tokens=10,
    )
    inputs.request_state_rows[0, 0] = 3
    inputs.request_state_rows[2, 0] = 5
    inputs.page_tables[0, 0] = 4
    inputs.page_tables[2, 0] = 7
    draft_tables[0, 0] = 10
    draft_tables[2, 0] = 12
    inputs.row_slot_ids[:rows].copy_(torch.tensor([0, 2, -1, -1], dtype=torch.int32, device=device))
    inputs.row_generations[:rows].copy_(torch.tensor([1, 3, 0, 0], dtype=torch.int64, device=device))
    inputs.live_rows[0] = 2
    inputs.query_lengths[:rows].copy_(torch.tensor([5, 7, 0, 0], dtype=torch.int32, device=device))
    inputs.token_ids[:12].copy_(torch.tensor(tok_lane0 + tok_lane1, dtype=torch.int64, device=device))
    assert inputs.steering_scales is not None
    inputs.steering_scales[:rows].copy_(torch.tensor([0.25, -0.5, 0.0, 0.0], dtype=torch.float32, device=device))

    active, starts_pos, safe_slots = _run_step(use_draft=True)
    torch.cuda.synchronize()

    assert active.tolist() == [True, True, False, False]
    assert starts_pos[:2].tolist() == [0, 10]
    assert safe_slots[:2].tolist() == [0, 2]
    assert meta.gdp.query_start_loc.tolist() == [0, 5, 12, 12, 12]
    assert meta.gdp.state_slot_ids.tolist() == [3, 5, -1, -1]
    assert meta.gdp.state_is_fresh[:2].tolist() == [True, False]
    assert meta.gdp.initial_state_indices.tolist() == [0, 5, 0, 0]
    assert meta.gdp.final_state_indices.tolist() == [3, 5, 0, 0]
    assert int(meta.gdp.num_seqs.item()) == 2
    assert int(meta.gdp.num_tokens.item()) == 12
    assert meta.sparse_mqa.request_ids[:5].tolist() == [0] * 5
    assert meta.sparse_mqa.request_ids[5:12].tolist() == [1] * 7
    assert meta.sparse_mqa.request_ids[12:].tolist() == [-1] * (packed_tokens - 12)
    assert meta.sparse_mqa.positions[:12].tolist() == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16]
    assert meta.sparse_mqa.positions[12:].tolist() == [-1] * (packed_tokens - 12)
    assert meta.sparse_mqa.slots[:5].tolist() == [4 * PAGE_TOKENS + i for i in range(5)]
    assert meta.sparse_mqa.slots[5:12].tolist() == [7 * PAGE_TOKENS + 10 + i for i in range(7)]
    assert meta.sparse_mqa.slots[12:].tolist() == [-1] * (packed_tokens - 12)
    assert meta.sparse_mqa.cache_lengths[:12].tolist() == [1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16, 17]
    assert meta.sparse_mqa.cache_lengths[12:].tolist() == [0] * (packed_tokens - 12)
    assert meta.sparse_mqa.token_page_table[0, 0].item() == 4
    assert meta.sparse_mqa.token_page_table[5, 0].item() == 7
    assert meta.sparse_mqa.page_table[2].tolist() == [-1] * blocks
    assert batch.token_ids_i64[:12].tolist() == tok_lane0 + tok_lane1
    assert batch.token_ids_i64[12:].tolist() == [0] * (packed_tokens - 12)
    assert meta.logit_row_indices is not None and meta.logit_row_indices[:2].tolist() == [4, 11]
    assert meta.steering_scale is not None
    assert meta.steering_scale[:5, 0].tolist() == pytest.approx([0.25] * 5)
    assert meta.steering_scale[5:12, 0].tolist() == pytest.approx([-0.5] * 7)
    assert meta.steering_scale[12:, 0].tolist() == pytest.approx([0.0] * (packed_tokens - 12))

    # 2) Lane 0 rejected (out-of-range token) while lane 1 is valid: lane 1's tokens must NOT shift onto lane 0.
    bad_tok_lane0 = [101, vocab + 5, 103, 104, 105]
    inputs.token_ids[:12].copy_(torch.tensor(bad_tok_lane0 + tok_lane1, dtype=torch.int64, device=device))
    active2, _, _ = _run_step(use_draft=True)
    torch.cuda.synchronize()

    assert int(requests.status[0].item()) == ERROR
    assert int(requests.error_code[0].item()) == 32
    assert int(requests.status[2].item()) == RUNNING
    assert active2.tolist() == [False, True, False, False]
    assert meta.gdp.query_start_loc.tolist() == [0, 0, 7, 7, 7]
    assert meta.gdp.state_slot_ids.tolist() == [-1, 5, -1, -1]
    assert meta.gdp.initial_state_indices.tolist() == [0, 5, 0, 0]
    assert meta.gdp.final_state_indices.tolist() == [0, 5, 0, 0]
    assert int(meta.gdp.num_tokens.item()) == 7
    assert batch.token_ids_i64[:7].tolist() == tok_lane1
    assert batch.token_ids_i64[7:].tolist() == [0] * (packed_tokens - 7)
    assert meta.sparse_mqa.request_ids[:7].tolist() == [1] * 7
    assert meta.sparse_mqa.request_ids[7:].tolist() == [-1] * (packed_tokens - 7)
    assert meta.logit_row_indices[1].item() == 6

    # 3) Lane 0 rejected for exceeding max_query_tokens, state_row == 0, or missing draft page.
    for failure_kind in ("over_max_query", "zero_state_row", "over_state_cap", "missing_draft_page"):
        requests.admit(
            1,
            RequestAdmission(generation=10, seed=3, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
            list(range(20)),
            consumed_tokens=0,
        )
        inputs.request_state_rows[1, 0] = (
            0 if failure_kind == "zero_state_row" else (16 if failure_kind == "over_state_cap" else 4)
        )
        inputs.page_tables[1, 0] = 5
        draft_tables[1, 0] = -1 if failure_kind == "missing_draft_page" else 11
        inputs.row_slot_ids[:rows].copy_(torch.tensor([1, 2, -1, -1], dtype=torch.int32, device=device))
        inputs.row_generations[:rows].copy_(torch.tensor([10, 3, 0, 0], dtype=torch.int64, device=device))
        inputs.live_rows[0] = 2
        len0 = max_query + 1 if failure_kind == "over_max_query" else 4
        inputs.query_lengths[:rows].copy_(torch.tensor([len0, 7, 0, 0], dtype=torch.int32, device=device))
        inputs.token_ids[: len0 + 7].copy_(
            torch.tensor([50] * len0 + tok_lane1, dtype=torch.int64, device=device)
        )
        act_f, _, _ = _run_step(use_draft=True)
        torch.cuda.synchronize()
        assert int(requests.status[1].item()) == ERROR, failure_kind
        assert int(requests.status[2].item()) == RUNNING, failure_kind
        assert act_f.tolist() == [False, True, False, False], failure_kind
        assert batch.token_ids_i64[:7].tolist() == tok_lane1, failure_kind

    # 4) Framing overflow (sum(query_lengths) > packed_tokens) rejects all resident lanes cleanly.
    requests.admit(
        3,
        RequestAdmission(generation=20, seed=4, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
        list(range(20)),
        consumed_tokens=0,
    )
    requests.admit(
        4,
        RequestAdmission(generation=21, seed=5, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
        list(range(20)),
        consumed_tokens=0,
    )
    requests.admit(
        5,
        RequestAdmission(generation=22, seed=6, max_new_tokens=4, temperature=1.0, top_k=1, top_p=1.0),
        list(range(20)),
        consumed_tokens=0,
    )
    for idx, slot in enumerate((3, 4, 5)):
        inputs.request_state_rows[slot, 0] = 6 + idx
        inputs.page_tables[slot, 0] = 8 + idx
        draft_tables[slot, 0] = 14 + idx
    inputs.row_slot_ids[:rows].copy_(torch.tensor([3, 4, 5, -1], dtype=torch.int32, device=device))
    inputs.row_generations[:rows].copy_(torch.tensor([20, 21, 22, 0], dtype=torch.int64, device=device))
    inputs.live_rows[0] = 3
    inputs.query_lengths[:rows].copy_(torch.tensor([12, 12, 12, 0], dtype=torch.int32, device=device))  # 36 > 32
    inputs.token_ids[:packed_tokens].fill_(9)
    act_ovf, _, _ = _run_step(use_draft=True)
    torch.cuda.synchronize()
    assert act_ovf.tolist() == [False, False, False, False]
    assert int(meta.gdp.num_tokens.item()) == 0
    assert meta.sparse_mqa.request_ids.tolist() == [-1] * packed_tokens
    assert all(int(requests.status[s].item()) == ERROR for s in (3, 4, 5))

    # 5) Empty submission (live_rows == 0) produces zero tokens and request_ids == -1 everywhere.
    inputs.live_rows[0] = 0
    act_empty, _, _ = _run_step(use_draft=True)
    torch.cuda.synchronize()
    assert act_empty.tolist() == [False, False, False, False]
    assert int(meta.gdp.num_seqs.item()) == 0
    assert int(meta.gdp.num_tokens.item()) == 0
    assert meta.sparse_mqa.request_ids.tolist() == [-1] * packed_tokens
    assert meta.sparse_mqa.slots.tolist() == [-1] * packed_tokens

    # 6) populate_token_page_table=False skips copying token_page_table while preserving page_table and request_ids.
    batch_skip = _Mistral5Batch(
        inputs,
        requests,
        meta,
        mode="prefill",
        shard=TensorParallelShard(0, 1),
        pages=pages_cap,
        state_capacity=state_cap,
        max_query_tokens=max_query,
        populate_token_page_table=False,
    )
    meta.sparse_mqa.token_page_table.fill_(-77)
    inputs.row_slot_ids[:rows].copy_(torch.tensor([2, -1, -1, -1], dtype=torch.int32, device=device))
    inputs.row_generations[:rows].copy_(torch.tensor([3, 0, 0, 0], dtype=torch.int64, device=device))
    inputs.live_rows[0] = 1
    inputs.query_lengths[:rows].copy_(torch.tensor([7, 0, 0, 0], dtype=torch.int32, device=device))
    inputs.token_ids[:7].copy_(torch.tensor(tok_lane1, dtype=torch.int64, device=device))
    v_skip, p_skip = batch_skip.validate(draft_tables=draft_tables)
    act_skip, _, _ = batch_skip.begin(v_skip, p_skip)
    torch.cuda.synchronize()
    assert act_skip.tolist() == [True, False, False, False]
    assert (meta.sparse_mqa.token_page_table == -77).all()
    assert meta.sparse_mqa.page_table[0, 0].item() == 7
    assert meta.sparse_mqa.request_ids[:7].tolist() == [0] * 7
    assert meta.sparse_mqa.request_ids[7:].tolist() == [-1] * (packed_tokens - 7)


def test_packed_prefill_generation_and_absorb_packed_cudagraph_cuda() -> None:
    """Real CUDA packed _PreparedTextGeneration + _PreparedMTPPrefill + absorb_packed in a 0-alloc CUDAGraph."""
    import triton
    from b12x.preparation import PreparationSession
    from ignition.preparation.triton import prepare_triton

    device = _require_cuda()
    vocab, dim, rows, max_query, packed_tokens, cap, blocks = 4096, 256, 4, 16, 32, 8, 4
    state_rows = 16

    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=cap)
    inputs = BatchInputs.allocate(packed_tokens, blocks, device, capacity=cap)
    draft_tables = torch.full((cap, blocks), -1, dtype=torch.int32, device=device)
    completion = CompletionOutputs.allocate((2, cap, VECTOR_TOKENS_FIELD + 1), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.tensor([11], dtype=torch.int64, device=device)
    pages_cap = torch.tensor([32], dtype=torch.int64, device=device)
    state_cap = torch.tensor([state_rows], dtype=torch.int64, device=device)

    meta = Mistral5Metadata.allocate(
        packed_tokens,
        rows,
        blocks,
        device,
        shared_page_table=False,
        logit_rows=rows,
    )
    pool = SimpleNamespace(
        last_hidden=torch.zeros((state_rows, dim), dtype=torch.bfloat16, device=device),
        memory_capacity=torch.tensor([state_rows, 32], dtype=torch.int64, device=device),
    )

    streams = torch.zeros((packed_tokens, 3, dim), dtype=torch.bfloat16, device=device)
    final_hidden = torch.zeros((packed_tokens, dim), dtype=torch.bfloat16, device=device)
    selected_hidden = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
    logits_buf = torch.zeros((rows, vocab), dtype=torch.float32, device=device)

    # Distinct one-hot-ish weight signatures so each lane's selected hidden row samples a distinct token.
    target_tokens = (311, 722, 1533)
    lm_head_weight = torch.zeros((vocab, dim), dtype=torch.bfloat16, device=device)
    for lane_idx, tok in enumerate(target_tokens):
        lm_head_weight[tok, lane_idx] = 8.0

    expand_block = triton.next_power_of_2(dim)
    expand_grid = (packed_tokens, 1, 1)
    expand_options = dict(
        HIDDEN_SIZE=dim,
        NUM_STREAMS=3,
        BLOCK_SIZE=expand_block,
        num_warps=_num_warps_for_block(expand_block, packed_tokens),
    )
    expand_compiled = prepare_triton(
        _expand_embedding_kernel,
        (final_hidden, streams, int(final_hidden.stride(0)), int(streams.stride(0)), int(streams.stride(1))),
        expand_grid,
        **expand_options,
    ).compiled

    gather_block = triton.next_power_of_2(dim)
    gather_grid = (rows, 1, 1)
    gather_options = dict(
        src_row_stride=int(final_hidden.stride(0)),
        dst_row_stride=int(selected_hidden.stride(0)),
        SRC_ROWS=packed_tokens,
        HIDDEN=dim,
        BLOCK=gather_block,
        num_warps=_num_warps_for_block(gather_block),
    )
    gather_compiled = prepare_triton(
        _gather_rows_bf16_kernel,
        (final_hidden, meta.logit_row_indices, selected_hidden),
        gather_grid,
        **gather_options,
    ).compiled

    def _run_lm_head(inp: torch.Tensor) -> torch.Tensor:
        torch.matmul(inp.float(), lm_head_weight.float().T, out=logits_buf)
        return logits_buf

    decoder = object.__new__(PreparedMistral5Decoder)
    decoder.config = SimpleNamespace(dim=dim)
    decoder.metadata = meta
    decoder.gdp_records = None
    decoder.scratch = SimpleNamespace(
        streams=streams,
        mixer_in=final_hidden,
        mixer_mx=None,
        shortcut_in=torch.zeros((packed_tokens, dim), dtype=torch.bfloat16, device=device),
        final_hidden=final_hidden,
        selected_hidden=selected_hidden,
        logits=logits_buf,
    )
    decoder._expand_compiled = expand_compiled
    decoder._expand_grid = expand_grid
    decoder._expand_options = expand_options
    decoder._gather_compiled = gather_compiled
    decoder._gather_grid = gather_grid
    decoder._gather_options = gather_options
    decoder._first_emit_mixer_mxfp8 = False
    decoder._first_has_shortcut = False
    decoder.entry_read = lambda s, **kw: (s, (final_hidden, None), None)
    decoder.blocks = ()
    decoder.lm_head = _run_lm_head
    decoder.embedding = lambda: final_hidden

    batch = _Mistral5Batch(
        inputs,
        requests,
        meta,
        mode="prefill",
        shard=TensorParallelShard(0, 1),
        pages=pages_cap,
        state_capacity=state_cap,
        max_query_tokens=max_query,
    )

    # Real PreparedMistral5MTP.absorb_packed + _pack_absorb_packed_kernel capturing output buffers.
    lane_rows = packed_tokens
    absorb_lane = SimpleNamespace(
        rows=lane_rows,
        token_ids=torch.full((lane_rows,), -9, dtype=torch.int64, device=device),
        input_hidden=torch.full((lane_rows, dim), -9.0, dtype=torch.bfloat16, device=device),
        slot_mapping=torch.full((lane_rows,), -9, dtype=torch.int64, device=device),
        run_cache_write=lambda: None,
    )
    mtp = object.__new__(PreparedMistral5MTP)
    mtp.config = SimpleNamespace(dim=dim)
    mtp.max_prefill_tokens = packed_tokens
    mtp.max_pages_per_seq = blocks
    mtp._dcp_world = 1
    mtp._dcp_rank_index = torch.zeros((1,), dtype=torch.int32, device=device)
    mtp._pack_absorb_packed_cache = {}
    mtp.absorb_lane = lambda n: absorb_lane

    with PreparationSession(device=device, autotune=False) as session:
        gen = _PreparedTextGeneration(
            decoder,
            batch,
            pool,
            completion,
            frame,
            sequence,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="packed-terminal-prefill-b4-w16-p32.gen",
            sample=True,
        )
        mtp_prefill = _PreparedMTPPrefill(gen, mtp, draft_tables)
        session.freeze()

        # Warmup on empty submission (compiles _pack_absorb_packed_kernel before CUDAGraph capture).
        inputs.live_rows[0] = 0
        mtp_prefill()
        torch.cuda.synchronize()

        # Capture full packed generation + MTP absorb_packed inside one CUDAGraph.
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            mtp_prefill()

        # Populate 3 active lanes + 1 inactive lane:
        # - lane 0 (slot 0, state 2): fresh pos=0, len=6 -> emits t=1..5 at draft_pos 0..4 (skips t=0)
        # - lane 1 (slot 1, state 3): continuing pos=12, len=5 -> t=6 pairs with prev_hidden at draft_pos 11; t=7..10 at 12..15
        # - lane 2 (slot 4, state 5): fresh pos=0, len=1 -> emits 0 MTP tokens (t=11 skipped), still samples token!
        # - lane 3: inactive
        tok0 = [10, 11, 12, 13, 14, 15]
        tok1 = [20, 21, 22, 23, 24]
        tok2 = [30]
        requests.admit(
            0,
            RequestAdmission(generation=1, seed=10, max_new_tokens=8, temperature=1.0, top_k=1, top_p=1.0),
            tok0,
            consumed_tokens=0,
        )
        requests.admit(
            1,
            RequestAdmission(generation=2, seed=20, max_new_tokens=8, temperature=1.0, top_k=1, top_p=1.0),
            list(range(12)) + tok1,
            consumed_tokens=12,
        )
        requests.admit(
            4,
            RequestAdmission(generation=3, seed=30, max_new_tokens=8, temperature=1.0, top_k=1, top_p=1.0),
            tok2,
            consumed_tokens=0,
        )
        prev_lane1_hidden = torch.full((dim,), 7.5, dtype=torch.bfloat16, device=device)
        pool.last_hidden[3].copy_(prev_lane1_hidden)
        untouched_hidden = torch.full((dim,), -3.25, dtype=torch.bfloat16, device=device)
        pool.last_hidden[9].copy_(untouched_hidden)

        inputs.request_state_rows[0, 0] = 2
        inputs.request_state_rows[1, 0] = 3
        inputs.request_state_rows[4, 0] = 5
        inputs.page_tables[0, 0] = 1
        inputs.page_tables[1, 0] = 2
        inputs.page_tables[4, 0] = 3
        draft_tables[0, 0] = 6
        draft_tables[1, 0] = 7
        draft_tables[4, 0] = 8
        inputs.row_slot_ids[:rows].copy_(torch.tensor([0, 1, 4, -1], dtype=torch.int32, device=device))
        inputs.row_generations[:rows].copy_(torch.tensor([1, 2, 3, 0], dtype=torch.int64, device=device))
        inputs.live_rows[0] = 3
        inputs.query_lengths[:rows].copy_(torch.tensor([6, 5, 1, 0], dtype=torch.int32, device=device))
        inputs.sample_enabled[:rows].copy_(torch.tensor([1, 1, 1, 0], dtype=torch.int32, device=device))
        inputs.token_ids[:12].copy_(torch.tensor(tok0 + tok1 + tok2, dtype=torch.int64, device=device))

        # Populate distinct hidden rows for t=0..11; set last token of each lane to activate its target_token.
        final_hidden.zero_()
        for t in range(12):
            final_hidden[t].fill_(float(t + 1) * 0.25)
        final_hidden[5].zero_()
        final_hidden[5, 0] = 2.0
        final_hidden[10].zero_()
        final_hidden[10, 1] = 2.0
        final_hidden[11].zero_()
        final_hidden[11, 2] = 2.0

        frame[0] = 0
        sequence[0] = 202
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]

        assert alloc_after == alloc_before
        # Text generation: per-lane saved hidden, consumed_tokens, and deterministic sampled tokens.
        assert torch.equal(pool.last_hidden[2], final_hidden[5])
        assert torch.equal(pool.last_hidden[3], final_hidden[10])
        assert torch.equal(pool.last_hidden[5], final_hidden[11])
        assert torch.equal(pool.last_hidden[9], untouched_hidden)
        assert int(requests.consumed_tokens[0].item()) == 6
        assert int(requests.consumed_tokens[1].item()) == 17
        assert int(requests.consumed_tokens[4].item()) == 1
        for slot, expected_tok in zip((0, 1, 4), target_tokens, strict=True):
            assert int(completion.records[0, slot, EMITTED_COUNT_FIELD].item()) == 1
            assert int(completion.records[0, slot, TOKEN_FIELD].item()) == expected_tok

        # MTP absorb_packed exact lag-1 pairing & slot mapping across fresh, continuing, 1-token, and padded rows.
        expected_slots = (
            [-1]
            + [6 * MTP_PAGE_SIZE + p for p in range(5)]
            + [7 * MTP_PAGE_SIZE + p for p in range(11, 16)]
            + [-1]
            + [-1] * (packed_tokens - 12)
        )
        expected_tokens = [0] + tok0[1:] + tok1 + [0] + [0] * (packed_tokens - 12)
        assert absorb_lane.slot_mapping.tolist() == expected_slots
        assert absorb_lane.token_ids.tolist() == expected_tokens
        assert torch.equal(absorb_lane.input_hidden[0], torch.zeros(dim, dtype=torch.bfloat16, device=device))
        for t in range(1, 6):
            assert torch.equal(absorb_lane.input_hidden[t], final_hidden[t - 1])
        assert torch.equal(absorb_lane.input_hidden[6], prev_lane1_hidden)
        for t in range(7, 11):
            assert torch.equal(absorb_lane.input_hidden[t], final_hidden[t - 1])
        assert torch.equal(absorb_lane.input_hidden[11], torch.zeros(dim, dtype=torch.bfloat16, device=device))
        assert torch.equal(
            absorb_lane.input_hidden[12:],
            torch.zeros((packed_tokens - 12, dim), dtype=torch.bfloat16, device=device),
        )

    # Verify DCP WORLD=2 ownership sharding in absorb_packed (rank 0 owns even draft_pos, rank 1 owns odd).
    for rank in (0, 1):
        mtp._dcp_world = 2
        mtp._dcp_rank_index = torch.tensor([rank], dtype=torch.int32, device=device)
        mtp._pack_absorb_packed_cache.clear()
        prev_buf = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
        prev_buf[1].copy_(prev_lane1_hidden)
        mtp.absorb_packed(
            batch.token_ids_i64,
            final_hidden,
            prev_buf,
            row_ids=meta.sparse_mqa.request_ids,
            row_starts=meta.gdp.query_start_loc[:-1],
            start_positions=torch.tensor([0, 12, 0, 0], dtype=torch.int64, device=device),
            active=torch.tensor([True, True, True, False], device=device),
            page_tables=draft_tables[torch.tensor([0, 1, 4, 0], dtype=torch.int64, device=device)],
        )
        torch.cuda.synchronize()
        expected_dcp_slots = [-1] * packed_tokens
        for local_i in range(1, 6):
            draft_pos = local_i - 1
            if draft_pos % 2 == rank:
                expected_dcp_slots[local_i] = 6 * MTP_PAGE_SIZE + (draft_pos // 2)
        for local_i in range(5):
            draft_pos = 12 + local_i - 1
            if draft_pos % 2 == rank:
                expected_dcp_slots[6 + local_i] = 7 * MTP_PAGE_SIZE + (draft_pos // 2)
        assert absorb_lane.slot_mapping.tolist() == expected_dcp_slots

    # Contiguity guard rejects strided 1D inputs cleanly.
    with pytest.raises(ValueError, match="contiguous"):
        mtp.absorb_packed(
            torch.zeros((packed_tokens * 2,), dtype=torch.int64, device=device)[::2],
            final_hidden,
            torch.zeros((rows, dim), dtype=torch.bfloat16, device=device),
            row_ids=meta.sparse_mqa.request_ids,
            row_starts=meta.gdp.query_start_loc[:-1],
            start_positions=torch.zeros((rows,), dtype=torch.int64, device=device),
            active=torch.zeros((rows,), dtype=torch.bool, device=device),
            page_tables=torch.zeros((rows, blocks), dtype=torch.int32, device=device),
        )
