# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit, parity, fallback, CUDA graph, and AOT cache tests for fused Qwen GDN decode/verify."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import PreparationSession
from b12x.sequence import gdn_decode
from hyperflare_recipes.components.gated_delta import GDNScratch, GDNState, PreparedGDN
from hyperflare_recipes.components.gdn_recovery import (
    GDNLayerRecords,
    GDNRecords,
    PreparedGDNCommit,
)
from hyperflare_recipes.components.recurrent import DeltaMetadata

def _requires_fused_verify_cuda() -> None:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    if not gdn_decode.is_qwen_fused_verify_supported():
        pytest.skip("requires SM90+ CUDA device supporting fused Qwen GDN verify")


def _synthetic_gdn_module(
    device: torch.device,
    *,
    total_key_heads: int = 16,
    total_value_heads: int = 48,
    world_size: int = 2,
    hidden_size: int = 2560,
    activation: str = "sigmoid",
    norm_dtype: torch.dtype = torch.float32,
    seed: int = 42,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    key_heads = total_key_heads // world_size
    value_heads = total_value_heads // world_size
    conv_dim = (2 * key_heads + value_heads) * 128
    v_dim = value_heads * 128
    qkvzba_dim = conv_dim + v_dim + 2 * value_heads
    module = SimpleNamespace(
        num_k_heads=key_heads,
        num_v_heads=value_heads,
        head_k_dim=128,
        head_v_dim=128,
        conv_dim=conv_dim,
        conv_kernel_size=4,
        hidden_size=hidden_size,
        activation="silu",
        conv1d=SimpleNamespace(
            weight=(torch.randn((conv_dim, 1, 4), generator=gen, device=device) * 0.2).bfloat16(),
            bias=None,
        ),
        A_log=torch.rand(value_heads, generator=gen, device=device) * 0.5,
        dt_bias=torch.randn(value_heads, generator=gen, device=device) * 0.1,
        norm=SimpleNamespace(
            weight=(1.0 + 0.2 * torch.randn(128, generator=gen, device=device)).to(norm_dtype),
            variance_epsilon=1e-6,
            activation=activation,
        ),
    )
    projections = {
        "in_proj_qkvzba": (
            torch.randn((qkvzba_dim, hidden_size), generator=gen, device=device) * 0.02
        ).bfloat16(),
        "out_proj": (
            torch.randn((hidden_size, v_dim), generator=gen, device=device) * 0.02
        ).bfloat16(),
    }
    return module, projections


def test_functional_fused_verify_dispatch_and_record_validation(monkeypatch):
    """CPU contract check for PreparedGDN._functional_sequence fused verify dispatch."""
    calls = []

    def fake_fused_out(*args, delta=None, keys=None, decay=None):
        calls.append((args, delta, keys, decay))
        output = args[15]
        output.fill_(3.0)

    monkeypatch.setattr(gdn_decode, "qwen_gdn_fused_verify_out", fake_fused_out)

    tokens, seqs, key_heads, value_heads, width = 4, 2, 2, 6, 2
    conv_dim = (2 * key_heads + value_heads) * 128
    v_dim = value_heads * 128
    device = torch.device("cpu")

    owner = object.__new__(PreparedGDN)
    owner.tokens = tokens
    owner.key_heads = key_heads
    owner.value_heads = value_heads
    owner.conv_weight = torch.zeros((conv_dim, 4), dtype=torch.bfloat16, device=device)
    owner.state = GDNState(
        torch.zeros((3, conv_dim, 5), dtype=torch.bfloat16, device=device),
        torch.zeros((3, value_heads, 128, 128), dtype=torch.float32, device=device),
    )
    owner.metadata = DeltaMetadata.allocate(seqs, device, verification_columns=width)
    owner.module = SimpleNamespace(
        A_log=torch.zeros(value_heads, device=device),
        dt_bias=torch.zeros(value_heads, device=device),
        norm=SimpleNamespace(weight=torch.ones(128, device=device), variance_epsilon=1e-6),
    )
    owner.fused_verify_plan = SimpleNamespace(handle=77)
    owner._fused_verify_in_place = True
    owner._fused_verify_record_layout = None

    projected = torch.zeros((tokens, conv_dim), dtype=torch.bfloat16, device=device)
    z = torch.zeros((tokens, v_dim), dtype=torch.bfloat16, device=device)
    a = torch.zeros((tokens, value_heads), dtype=torch.bfloat16, device=device)
    b = torch.zeros((tokens, value_heads), dtype=torch.bfloat16, device=device)

    out, enc = owner._functional_sequence(projected, z, a, b)
    assert enc is None
    assert out.shape == (tokens, v_dim)
    assert torch.all(out == 3.0)
    assert len(calls) == 1
    args, delta, keys, decay = calls[0]
    assert args[20] == 77
    assert delta is None and keys is None and decay is None

    rec_layer = GDNLayerRecords.allocate(
        (0,), seqs, device, key_heads=key_heads, value_heads=value_heads, width=width
    )[0]
    with pytest.raises(ValueError, match="in-place GDN recurrence does not produce correction records"):
        owner._functional_sequence(projected, z, a, b, records=rec_layer)

    # Recorded mode requires matching record layout.
    owner._fused_verify_in_place = False
    owner._fused_verify_record_layout = tuple(
        (tuple(t.shape), tuple(t.stride()), t.dtype)
        for t in (rec_layer.delta, rec_layer.keys, rec_layer.decay)
    )
    with pytest.raises(ValueError, match="requires correction records"):
        owner._functional_sequence(projected, z, a, b, records=None)

    bad_records = GDNRecords(
        rec_layer.delta.transpose(1, 2), rec_layer.keys, rec_layer.decay
    )
    with pytest.raises(ValueError, match="differ from the prepared layout"):
        owner._functional_sequence(projected, z, a, b, records=bad_records)

    calls.clear()
    out_rec, enc_rec = owner._functional_sequence(projected, z, a, b, records=rec_layer)
    assert enc_rec is None
    assert out_rec.shape == (tokens, v_dim)
    assert len(calls) == 1
    _, delta, keys, decay = calls[0]
    assert delta is rec_layer.delta and keys is rec_layer.keys and decay is rec_layer.decay


def test_decoder_state_begin_runtime_gdn_metadata_layout():
    """Verify PreparedDecoderState.begin_runtime allocates all 11 DeltaMetadata fields cleanly."""
    from hyperflare_recipes.recipes.qwen38.decoder_state import PreparedDecoderState

    rows, tokens, pages = 8, 8, 4
    device = torch.device("cpu")
    state = object.__new__(PreparedDecoderState)
    state.rows = rows
    state.tokens = tokens
    state._runtime_validate = None
    state._validate = lambda: None
    state.token_state = SimpleNamespace(
        gather=lambda: (
            torch.zeros(rows, dtype=torch.int64, device=device),
            torch.zeros(rows, dtype=torch.int32, device=device),
            torch.zeros((rows, 2), dtype=torch.int64, device=device),
            torch.ones(rows, dtype=torch.int32, device=device),
        )
    )
    state.inputs = SimpleNamespace(
        row_slot_ids=torch.zeros(rows, dtype=torch.int32, device=device),
        row_generations=torch.zeros(rows, dtype=torch.int64, device=device),
        live_rows=torch.ones(1, dtype=torch.int32, device=device),
        query_lengths=torch.ones(rows, dtype=torch.int32, device=device),
        token_ids=torch.zeros(tokens, dtype=torch.int64, device=device),
        prefill_positions=torch.zeros((tokens, 3), dtype=torch.int64, device=device),
        page_tables=torch.zeros((rows, pages), dtype=torch.int32, device=device),
    )
    launched = []
    state._runtime_metadata = object()
    state._launch_runtime = lambda call, values: launched.append((call, values))

    runtime = state.begin_runtime()
    assert len(launched) == 1
    assert launched[0][0] is state._runtime_metadata
    gdn = runtime.gdn
    assert gdn.query_start_loc.shape == (rows + 1,) and gdn.query_start_loc.dtype == torch.int32
    assert gdn.convolution_slots.shape == (rows,) and gdn.convolution_slots.dtype == torch.int64
    assert gdn.fresh.shape == (rows,) and gdn.fresh.dtype == torch.bool
    assert gdn.accepted_tokens.shape == (rows,) and gdn.accepted_tokens.dtype == torch.int32
    assert torch.all(gdn.accepted_tokens == 1)
    assert gdn.state_indices.shape == (rows, 1) and gdn.state_indices.dtype == torch.int64
    assert gdn.initial_state_indices.shape == (rows,) and gdn.initial_state_indices.dtype == torch.int64
    assert gdn.final_state_indices.shape == (rows,) and gdn.final_state_indices.dtype == torch.int64
    assert gdn.checkpoint_state_indices.shape == (rows,) and gdn.checkpoint_state_indices.dtype == torch.int64
    assert gdn.checkpoint_offsets.shape == (rows,) and gdn.checkpoint_offsets.dtype == torch.int32
    assert gdn.num_seqs.shape == (1,) and gdn.num_seqs.dtype == torch.int32
    assert gdn.num_tokens.shape == (1,) and gdn.num_tokens.dtype == torch.int32


@pytest.mark.parametrize(
    "label,total_k,total_v,hidden,norm_dtype,window,spec_tokens,in_place,use_records,functional",
    [
        # Qwen3.8 TP2 (kh=8, vh=24, group_size=3, hidden=2560, fp32 norm):
        # 1) Standard non-speculative W=1 decode (columns == 1, records=None, in_place=False)
        ("qwen38_w1_cols1_bound", 16, 48, 2560, torch.float32, 1, 0, False, False, False),
        ("qwen38_w1_cols1_func", 16, 48, 2560, torch.float32, 1, 0, False, False, True),
        # 2) Explicit in-place W=1 decode with speculative conv history
        ("qwen38_w1_inplace_bound", 16, 48, 2560, torch.float32, 1, 7, True, False, False),
        ("qwen38_w1_inplace_func", 16, 48, 2560, torch.float32, 1, 7, True, False, True),
        # 3) Recorded speculative verification W=4 and W=8 (bound + functional + commit replay)
        ("qwen38_w4_rec_func", 16, 48, 2560, torch.float32, 4, 7, False, True, True),
        ("qwen38_w8_rec_bound", 16, 48, 2560, torch.float32, 8, 7, False, True, False),
        ("qwen38_w8_rec_func", 16, 48, 2560, torch.float32, 8, 7, False, True, True),
        # Qwen4-35B TP2 (kh=8, vh=16, group_size=2, hidden=2048, bf16 norm):
        ("qwen4_w1_cols1_func", 16, 32, 2048, torch.bfloat16, 1, 0, False, False, True),
        ("qwen4_w8_rec_func", 16, 32, 2048, torch.bfloat16, 8, 7, False, True, True),
    ],
)
def test_prepared_gdn_one_launch_fused_verify_and_decode_parity(
    monkeypatch,
    label,
    total_k,
    total_v,
    hidden,
    norm_dtype,
    window,
    spec_tokens,
    in_place,
    use_records,
    functional,
):
    _requires_fused_verify_cuda()
    del label
    device = torch.device("cuda", 0)
    world_size = 2
    key_heads, value_heads = total_k // world_size, total_v // world_size
    seqs = 3
    tokens = seqs * window
    slots = 1 + seqs * 2
    module, projections = _synthetic_gdn_module(
        device,
        total_key_heads=total_k,
        total_value_heads=total_v,
        world_size=world_size,
        hidden_size=hidden,
        norm_dtype=norm_dtype,
        seed=11 + total_v + window,
    )

    gen = torch.Generator(device=device).manual_seed(99 + window + hidden)
    source = (torch.randn((tokens, hidden), generator=gen, device=device) * 0.5).bfloat16()
    init_conv = (
        torch.randn((slots, module.conv_dim, 3 + spec_tokens), generator=gen, device=device) * 0.3
    ).bfloat16()
    init_rec = torch.randn((slots, value_heads, 128, 128), generator=gen, device=device) * 0.05
    init_rec[0].zero_()

    # Leave the final sequence inactive to verify zeroed tail rows too.
    live_seqs = 2
    lengths = (1, 1) if window == 1 else (window, max(1, window - 3))
    live_tokens = sum(lengths)

    def run_variant(enable_fused: bool):
        monkeypatch.setattr(
            gdn_decode,
            "is_qwen_fused_verify_supported",
            lambda _dev=None: enable_fused,
        )
        state = GDNState(init_conv.clone(), init_rec.clone())
        metadata = DeltaMetadata.allocate(seqs, device, verification_columns=window)
        scratch = GDNScratch.allocate(
            tokens,
            device,
            world_size=world_size,
            hidden_size=hidden,
            key_heads=total_k,
            value_heads=total_v,
            pack_ba=True,
        )
        records = (
            GDNLayerRecords.allocate(
                (0,), seqs, device, key_heads=key_heads, value_heads=value_heads, width=window
            )
            if use_records
            else None
        )
        with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
            prepared = PreparedGDN(
                module,
                projections,
                source,
                scratch,
                state,
                metadata,
                mode="decode",
                session=session,
                name="gdn",
                records=None if records is None else records[0],
                in_place=in_place,
            )
            if functional:
                prepared.functional(session=session)
            if enable_fused:
                assert prepared.fused_verify_plan is not None
                assert prepared.conv_plan is None
                assert prepared.recovered is None
                assert prepared.workspace is None
                assert not hasattr(prepared, "output_norm")
            else:
                assert prepared.fused_verify_plan is None
                if (
                    use_records
                    or in_place
                    or (window == 1 and value_heads not in (key_heads, 3 * key_heads))
                ):
                    assert prepared.recovered is not None
                    assert hasattr(prepared, "output_norm")
                else:
                    assert prepared.conv_plan is not None
                    assert prepared.recurrent_plan is not None

            metadata.query_start_loc.copy_(
                torch.tensor([0, lengths[0], live_tokens, live_tokens], dtype=torch.int32, device=device)
            )
            metadata.convolution_slots.copy_(torch.tensor([1, 2, -1], dtype=torch.int64, device=device))
            metadata.fresh.copy_(torch.tensor([False, True, False], dtype=torch.bool, device=device))
            accepted_first = 3 if spec_tokens >= 2 else 1
            metadata.accepted_tokens.copy_(
                torch.tensor([accepted_first, 1, 1], dtype=torch.int32, device=device)
            )
            metadata.state_indices[:, 0].copy_(torch.tensor([1, 2, 0], dtype=torch.int64, device=device))
            metadata.num_seqs.fill_(live_seqs)
            metadata.num_tokens.fill_(live_tokens)

            if functional:
                out = prepared(source, records=None if records is None else records[0])
            else:
                out = prepared(source).clone()

            if use_records:
                # Verify recorded deltas/keys/decays replay identically through PreparedGDNCommit.
                counts = torch.tensor(
                    [min(5, lengths[0]), min(3, lengths[1]), 0], dtype=torch.int32, device=device
                )
                backing = state.recurrent.view(slots, -1).view(torch.uint8)
                commit = PreparedGDNCommit(
                    backing,
                    {0: state.recurrent},
                    records,
                    metadata,
                    counts,
                    key_heads=key_heads,
                    value_heads=value_heads,
                )
                commit()
            torch.cuda.synchronize(device)
            return out, state.convolution, state.recurrent

    out_fused, conv_fused, rec_fused = run_variant(True)
    out_ref, conv_ref, rec_ref = run_variant(False)

    assert torch.equal(conv_fused, conv_ref)
    torch.testing.assert_close(rec_fused, rec_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out_fused[:live_tokens], out_ref[:live_tokens], rtol=2**-5, atol=2e-2)
    assert torch.count_nonzero(out_fused[live_tokens:]) == 0


def test_prepared_gdn_fallbacks_for_wide_window_non_cluster_and_checkpoint_columns(monkeypatch):
    """Verify W > 8, non-cluster GPUs, and checkpointing columns > 1 stay on fallback paths."""
    _requires_fused_verify_cuda()
    device = torch.device("cuda", 0)
    world_size = 2
    key_heads, value_heads = 16 // world_size, 48 // world_size
    module, projections = _synthetic_gdn_module(device, world_size=world_size, seed=7)

    # 1) W = 12 (> 8) falls back cleanly to PreparedRecoveredRecurrence + PreparedGatedRMSNorm.
    seqs, window, spec_tokens = 1, 12, 11
    tokens = seqs * window
    source = torch.zeros((tokens, module.hidden_size), dtype=torch.bfloat16, device=device)
    state = GDNState(
        torch.zeros((3, module.conv_dim, 3 + spec_tokens), dtype=torch.bfloat16, device=device),
        torch.zeros((3, value_heads, 128, 128), dtype=torch.float32, device=device),
    )
    metadata = DeltaMetadata.allocate(seqs, device, verification_columns=window)
    scratch = GDNScratch.allocate(tokens, device, world_size=world_size, pack_ba=True)
    records = GDNLayerRecords.allocate(
        (0,), seqs, device, key_heads=key_heads, value_heads=value_heads, width=16
    )
    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        prepared_wide = PreparedGDN(
            module,
            projections,
            source,
            scratch,
            state,
            metadata,
            mode="decode",
            session=session,
            name="gdn_wide",
            records=records[0],
        )
    assert prepared_wide.fused_verify_plan is None
    assert prepared_wide.recovered is not None
    assert hasattr(prepared_wide, "output_norm")

    # 2) Non-cluster device falls back to PreparedRecoveredRecurrence for W=8 recorded verify.
    monkeypatch.setattr(gdn_decode, "is_qwen_fused_verify_supported", lambda _dev=None: False)
    window8 = 8
    source8 = torch.zeros((window8, module.hidden_size), dtype=torch.bfloat16, device=device)
    state8 = GDNState(
        torch.zeros((3, module.conv_dim, 3 + 7), dtype=torch.bfloat16, device=device),
        torch.zeros((3, value_heads, 128, 128), dtype=torch.float32, device=device),
    )
    meta8 = DeltaMetadata.allocate(1, device, verification_columns=window8)
    scratch8 = GDNScratch.allocate(window8, device, world_size=world_size, pack_ba=True)
    records8 = GDNLayerRecords.allocate(
        (0,), 1, device, key_heads=key_heads, value_heads=value_heads, width=window8
    )
    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        prepared_noncluster = PreparedGDN(
            module,
            projections,
            source8,
            scratch8,
            state8,
            meta8,
            mode="decode",
            session=session,
            name="gdn_noncluster",
            records=records8[0],
        )
    assert prepared_noncluster.fused_verify_plan is None
    assert prepared_noncluster.recovered is not None
    assert hasattr(prepared_noncluster, "output_norm")

    # 3) Per-token checkpointing decode (columns=3, records=None, in_place=False) stays on gdn_decode even on SM90+.
    monkeypatch.undo()
    cols = 3
    source3 = torch.zeros((cols, module.hidden_size), dtype=torch.bfloat16, device=device)
    state3 = GDNState.allocate(5, device, speculative_tokens=2, world_size=world_size)
    meta3 = DeltaMetadata.allocate(1, device, verification_columns=cols)
    scratch3 = GDNScratch.allocate(cols, device, world_size=world_size, pack_ba=True)
    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        prepared_ckpt = PreparedGDN(
            module,
            projections,
            source3,
            scratch3,
            state3,
            meta3,
            mode="decode",
            session=session,
            name="gdn_ckpt",
        )
    assert prepared_ckpt.fused_verify_plan is None
    assert prepared_ckpt.conv_plan is not None
    assert prepared_ckpt.recurrent_plan is not None

    # 4) Non-positive variance_epsilon falls back cleanly instead of failing inside plan_qwen_fused_verify.
    orig_eps = module.norm.variance_epsilon
    module.norm.variance_epsilon = 0.0
    try:
        with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
            prepared_eps0 = PreparedGDN(
                module,
                projections,
                source8,
                scratch8,
                state8,
                meta8,
                mode="decode",
                session=session,
                name="gdn_eps0",
                records=records8[0],
            )
    finally:
        module.norm.variance_epsilon = orig_eps
    assert prepared_eps0.fused_verify_plan is None
    assert prepared_eps0.recovered is not None
    assert hasattr(prepared_eps0, "output_norm")


@pytest.mark.parametrize("mode_kind", ["decode_w1", "verify_w8"])
def test_prepared_gdn_fused_verify_torch_compile_and_poison_cuda_graph_replay(mode_kind):
    """Verify fullgraph torch.compile and zero-alloc poisoned CUDA graph replay across mutations."""
    _requires_fused_verify_cuda()
    device = torch.device("cuda", 0)
    world_size = 2
    key_heads, value_heads = 16 // world_size, 48 // world_size
    seqs = 2
    is_decode = mode_kind == "decode_w1"
    window = 1 if is_decode else 8
    spec_tokens = 0 if is_decode else 7
    tokens = seqs * window
    slots = 1 + seqs * 2
    module, projections = _synthetic_gdn_module(device, world_size=world_size, seed=53 + window)

    state = GDNState(
        torch.zeros((slots, module.conv_dim, 3 + spec_tokens), dtype=torch.bfloat16, device=device),
        torch.zeros((slots, value_heads, 128, 128), dtype=torch.float32, device=device),
    )
    metadata = DeltaMetadata.allocate(seqs, device, verification_columns=window)
    scratch = GDNScratch.allocate(tokens, device, world_size=world_size, pack_ba=True)
    source = torch.zeros((tokens, module.hidden_size), dtype=torch.bfloat16, device=device)
    output = torch.empty((tokens, module.hidden_size), dtype=torch.bfloat16, device=device)
    records = (
        None
        if is_decode
        else GDNLayerRecords.allocate(
            (0,), seqs, device, key_heads=key_heads, value_heads=value_heads, width=window
        )
    )
    layer_records = None if records is None else records[0]

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        prepared = PreparedGDN(
            module,
            projections,
            source,
            scratch,
            state,
            metadata,
            mode="decode",
            session=session,
            name=f"gdn_graph_{mode_kind}",
            records=layer_records,
        )
        prepared.functional(session=session)
        assert prepared.fused_verify_plan is not None

        def step():
            output.copy_(prepared(source, records=layer_records))

        compiled = torch.compile(step, fullgraph=True)
        # Warmup compiled execution on the capture stream before freezing so cuBLAS
        # workspaces are initialized on that stream prior to CUDA graph capture.
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            compiled()
        stream.synchronize()
        session.freeze()

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph, stream=stream):
            compiled()
        stream.synchronize()

        scenarios = (
            ((1, 1), (1, 2), (False, True), (1, 1), (1, 2)),
            ((1, 0), (2, -1), (True, False), (1, 1), (2, 0)),
        ) if is_decode else (
            ((8, 5), (1, 2), (False, True), (3, 1), (1, 2)),
            ((4, 7), (2, 1), (True, False), (1, 4), (2, 0)),
        )

        for step_idx, (lengths, conv_slots, fresh_flags, accepted, state_slots) in enumerate(scenarios):
            gen = torch.Generator(device=device).manual_seed(300 + step_idx * 17 + window)
            src_val = (torch.randn((tokens, module.hidden_size), generator=gen, device=device) * 0.5).bfloat16()
            init_conv = (
                torch.randn((slots, module.conv_dim, 3 + spec_tokens), generator=gen, device=device) * 0.3
            ).bfloat16()
            init_rec = torch.randn((slots, value_heads, 128, 128), generator=gen, device=device) * 0.05
            init_rec[0].zero_()

            live_tokens = sum(lengths)
            metadata.query_start_loc.copy_(
                torch.tensor([0, lengths[0], live_tokens], dtype=torch.int32, device=device)
            )
            metadata.convolution_slots.copy_(torch.tensor(conv_slots, dtype=torch.int64, device=device))
            metadata.fresh.copy_(torch.tensor(fresh_flags, dtype=torch.bool, device=device))
            metadata.accepted_tokens.copy_(torch.tensor(accepted, dtype=torch.int32, device=device))
            metadata.state_indices[:, 0].copy_(torch.tensor(state_slots, dtype=torch.int64, device=device))
            metadata.num_seqs.fill_(seqs)
            metadata.num_tokens.fill_(live_tokens)
            source.copy_(src_val)

            # Eager reference run
            state.convolution.copy_(init_conv)
            state.recurrent.copy_(init_rec)
            out_ref = prepared(source, records=layer_records).clone()
            conv_ref = state.convolution.clone()
            rec_ref = state.recurrent.clone()
            delta_ref = None if layer_records is None else layer_records.delta.clone()
            keys_ref = None if layer_records is None else layer_records.keys.clone()
            decay_ref = None if layer_records is None else layer_records.decay.clone()

            # Poison outputs & records, then replay captured graph and assert 0 steady-state allocs.
            state.convolution.copy_(init_conv)
            state.recurrent.copy_(init_rec)
            output.fill_(float("nan"))
            if layer_records is not None:
                layer_records.delta.fill_(float("nan"))
                layer_records.keys.fill_(float("nan"))
                layer_records.decay.fill_(float("nan"))
            torch.cuda.synchronize(device)
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            assert alloc_after == alloc_before

            assert torch.equal(state.convolution, conv_ref)
            assert torch.equal(state.recurrent, rec_ref)
            torch.testing.assert_close(output, out_ref, rtol=1e-4, atol=1e-4)
            if layer_records is not None:
                for row, (length, slot) in enumerate(zip(lengths, state_slots)):
                    if slot > 0 and length > 0:
                        assert torch.equal(
                            layer_records.delta[row, :, :length], delta_ref[row, :, :length]
                        )
                        assert torch.equal(
                            layer_records.keys[row, :, :length], keys_ref[row, :, :length]
                        )
                        assert torch.equal(
                            layer_records.decay[row, :, :length], decay_ref[row, :, :length]
                        )
        graph.reset()


class _CompiledGDNForward:
    def __init__(self, prepared: PreparedGDN, source: torch.Tensor, output: torch.Tensor, records=None):
        self.prepared = prepared
        self.source = source
        self.output = output
        self.records = records

    def __call__(self):
        self.output.copy_(self.prepared(self.source, records=self.records))


@pytest.mark.parametrize("mode_kind", ["decode_w1", "verify_w8"])
def test_prepared_gdn_fused_verify_compiles_with_forward_cache(tmp_path, mode_kind):
    """Verify cold and cache-hit ForwardCache AOT Inductor rebinding of fused_verify_plan.handle."""
    _requires_fused_verify_cuda()
    from ignition.preparation.aot import ForwardCache
    from ignition.preparation.execution import GraphSignature

    device = torch.device("cuda", 0)
    world_size = 2
    key_heads, value_heads = 16 // world_size, 48 // world_size
    seqs = 2
    is_decode = mode_kind == "decode_w1"
    window = 1 if is_decode else 8
    spec_tokens = 0 if is_decode else 7
    tokens = seqs * window
    slots = 1 + seqs * 2
    module, projections = _synthetic_gdn_module(device, world_size=world_size, seed=29 + window)

    gen = torch.Generator(device=device).manual_seed(101 + window)
    source = (torch.randn((tokens, module.hidden_size), generator=gen, device=device) * 0.5).bfloat16()
    init_conv = (
        torch.randn((slots, module.conv_dim, 3 + spec_tokens), generator=gen, device=device) * 0.3
    ).bfloat16()
    init_rec = torch.randn((slots, value_heads, 128, 128), generator=gen, device=device) * 0.05
    init_rec[0].zero_()

    cache = ForwardCache(namespace={"test": f"gdn-fused-verify-{mode_kind}"}, device=device, root=tmp_path)
    signature = GraphSignature("decode", tokens, seqs)
    lengths = (1, 1) if is_decode else (8, 5)

    def _populate_metadata(meta: DeltaMetadata) -> None:
        meta.query_start_loc.copy_(
            torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32, device=device)
        )
        meta.convolution_slots.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        meta.fresh.copy_(torch.tensor([False, True], dtype=torch.bool, device=device))
        meta.accepted_tokens.copy_(torch.tensor([1, 1], dtype=torch.int32, device=device))
        meta.state_indices[:, 0].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        meta.num_seqs.fill_(seqs)
        meta.num_tokens.fill_(sum(lengths))

    # Session 1: cold AOT compilation + parity against eager inside the active session.
    state1 = GDNState(init_conv.clone(), init_rec.clone())
    metadata1 = DeltaMetadata.allocate(seqs, device, verification_columns=window)
    scratch1 = GDNScratch.allocate(tokens, device, world_size=world_size, pack_ba=True)
    records1 = (
        None
        if is_decode
        else GDNLayerRecords.allocate(
            (0,), seqs, device, key_heads=key_heads, value_heads=value_heads, width=window
        )
    )
    output1 = torch.empty((tokens, module.hidden_size), dtype=torch.bfloat16, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=1) as session1:
        prepared1 = PreparedGDN(
            module,
            projections,
            source,
            scratch1,
            state1,
            metadata1,
            mode="decode",
            session=session1,
            name=f"gdn_aot_{mode_kind}",
            records=None if records1 is None else records1[0],
        )
        prepared1.functional(session=session1)
        assert prepared1.fused_verify_plan is not None
        handle1 = prepared1.fused_verify_plan.handle

        forward1 = _CompiledGDNForward(prepared1, source, output1, None if records1 is None else records1[0])
        compiled = cache.prepare(forward1, name="decode", signature=signature)
        assert not compiled.cache_hit

        _populate_metadata(metadata1)
        state1.convolution.copy_(init_conv)
        state1.recurrent.copy_(init_rec)
        out_eager = prepared1(source, records=None if records1 is None else records1[0]).clone()
        conv_eager = state1.convolution.clone()
        rec_eager = state1.recurrent.clone()

        state1.convolution.copy_(init_conv)
        state1.recurrent.copy_(init_rec)
        output1.zero_()
        compiled()
        torch.cuda.synchronize(device)

        assert torch.equal(state1.convolution, conv_eager)
        assert torch.equal(state1.recurrent, rec_eager)
        torch.testing.assert_close(output1, out_eager, rtol=1e-4, atol=1e-4)

    # Session 2: fresh PreparationSession + PreparedGDN gets a distinct fused_verify_plan.handle
    # and exercises cross-session ForwardCache cache-hit handle rebinding.
    state2 = GDNState(init_conv.clone(), init_rec.clone())
    metadata2 = DeltaMetadata.allocate(seqs, device, verification_columns=window)
    scratch2 = GDNScratch.allocate(tokens, device, world_size=world_size, pack_ba=True)
    records2 = (
        None
        if is_decode
        else GDNLayerRecords.allocate(
            (0,), seqs, device, key_heads=key_heads, value_heads=value_heads, width=window
        )
    )
    output2 = torch.empty((tokens, module.hidden_size), dtype=torch.bfloat16, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=1) as session2:
        prepared2 = PreparedGDN(
            module,
            projections,
            source,
            scratch2,
            state2,
            metadata2,
            mode="decode",
            session=session2,
            name=f"gdn_aot_{mode_kind}",
            records=None if records2 is None else records2[0],
        )
        prepared2.functional(session=session2)
        assert prepared2.fused_verify_plan is not None
        assert prepared2.fused_verify_plan.handle != handle1

        forward2 = _CompiledGDNForward(prepared2, source, output2, None if records2 is None else records2[0])
        compiled_hit = cache.prepare(forward2, name="decode", signature=signature)
        assert compiled_hit.cache_hit

        _populate_metadata(metadata2)
        state2.convolution.copy_(init_conv)
        state2.recurrent.copy_(init_rec)
        output2.zero_()
        compiled_hit()
        torch.cuda.synchronize(device)
        assert torch.equal(state2.convolution, conv_eager)
        assert torch.equal(state2.recurrent, rec_eager)
        torch.testing.assert_close(output2, out_eager, rtol=1e-4, atol=1e-4)
