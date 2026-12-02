# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PreparedGDN one-launch fused verify/decode tests (bound, functional, fallback, commit)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import PreparationSession
from b12x.sequence import gdn_decode
from hyperflare_recipes.components.gated_delta import GDNScratch, GDNState, PreparedGDN
from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, PreparedGDNCommit
from hyperflare_recipes.components.recurrent import DeltaMetadata

CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or not getattr(gdn_decode, "is_qwen_fused_verify_supported", lambda: False)(),
    reason="requires SM90+ CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


def _synthetic_gdn_module(
    device: torch.device,
    *,
    world_size: int = 2,
    hidden_size: int = 2560,
    activation: str = "sigmoid",
    norm_dtype: torch.dtype = torch.float32,
    seed: int = 42,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    key_heads = 16 // world_size
    value_heads = 48 // world_size
    conv_dim = 10240 // world_size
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
            torch.randn((16480 // world_size, hidden_size), generator=gen, device=device) * 0.02
        ).bfloat16(),
        "out_proj": (
            torch.randn((hidden_size, 6144 // world_size), generator=gen, device=device) * 0.02
        ).bfloat16(),
    }
    return module, projections


@CUDA
@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("in_place", [False, True])
def test_prepared_gdn_uses_one_launch_fused_verify_and_matches_unfused(
    monkeypatch, functional, in_place
):
    device = torch.device("cuda")
    world_size = 2
    key_heads, value_heads = 16 // world_size, 48 // world_size
    seqs = 2
    window = 1 if in_place else 8
    spec_tokens = 7
    tokens = seqs * window
    slots = 1 + seqs * 2
    module, projections = _synthetic_gdn_module(device, world_size=world_size, seed=11)

    gen = torch.Generator(device=device).manual_seed(99)
    source = (torch.randn((tokens, module.hidden_size), generator=gen, device=device) * 0.5).bfloat16()
    init_conv = (torch.randn((slots, module.conv_dim, 3 + spec_tokens), generator=gen, device=device) * 0.3).bfloat16()
    init_rec = torch.randn((slots, value_heads, 128, 128), generator=gen, device=device) * 0.05
    init_rec[0].zero_()

    def run_variant(enable_fused: bool):
        monkeypatch.setattr(
            gdn_decode,
            "is_qwen_fused_verify_supported",
            lambda _dev=None: enable_fused,
        )
        state = GDNState(init_conv.clone(), init_rec.clone())
        metadata = DeltaMetadata.allocate(seqs, device, verification_columns=window)
        scratch = GDNScratch.allocate(tokens, device, world_size=world_size, pack_ba=True)
        records = (
            None
            if in_place
            else GDNLayerRecords.allocate((0,), seqs, device, key_heads=key_heads, value_heads=value_heads, width=window)
        )
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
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
            assert not hasattr(prepared, "output_norm")
        else:
            assert prepared.fused_verify_plan is None
            assert prepared.recovered is not None
            assert hasattr(prepared, "output_norm")

        lengths = (1, 1) if in_place else (8, 5)
        metadata.query_start_loc.copy_(torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32, device=device))
        metadata.convolution_slots.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        metadata.fresh.copy_(torch.tensor([False, True], dtype=torch.bool, device=device))
        metadata.accepted_tokens.copy_(torch.tensor([3 if not in_place else 1, 1], dtype=torch.int32, device=device))
        metadata.state_indices[:, 0].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        metadata.num_seqs.fill_(seqs)
        metadata.num_tokens.fill_(sum(lengths))

        if functional:
            out = prepared(source, records=None if records is None else records[0])
        else:
            out = prepared(source).clone()

        if not in_place:
            # Verify records replay cleanly through PreparedGDNCommit.
            counts = torch.tensor([5, 3], dtype=torch.int32, device=device)
            backing = state.recurrent.view(slots, -1).view(torch.uint8)
            commit = PreparedGDNCommit(
                backing, {0: state.recurrent}, records, metadata, counts,
                key_heads=key_heads, value_heads=value_heads,
            )
            commit()
        torch.cuda.synchronize()
        return out, state.convolution, state.recurrent

    out_fused, conv_fused, rec_fused = run_variant(True)
    out_ref, conv_ref, rec_ref = run_variant(False)

    assert torch.equal(conv_fused, conv_ref)
    torch.testing.assert_close(rec_fused, rec_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out_fused, out_ref, rtol=2**-5, atol=2e-2)


@CUDA
def test_prepared_gdn_falls_back_to_triton_for_width_gt_8():
    device = torch.device("cuda")
    world_size = 2
    key_heads, value_heads = 16 // world_size, 48 // world_size
    seqs, window, spec_tokens = 1, 12, 11
    tokens = seqs * window
    module, projections = _synthetic_gdn_module(device, world_size=world_size, seed=7)
    source = torch.zeros((tokens, module.hidden_size), dtype=torch.bfloat16, device=device)
    state = GDNState(
        torch.zeros((3, module.conv_dim, 3 + spec_tokens), dtype=torch.bfloat16, device=device),
        torch.zeros((3, value_heads, 128, 128), dtype=torch.float32, device=device),
    )
    metadata = DeltaMetadata.allocate(seqs, device, verification_columns=window)
    scratch = GDNScratch.allocate(tokens, device, world_size=world_size, pack_ba=True)
    records = GDNLayerRecords.allocate((0,), seqs, device, key_heads=key_heads, value_heads=value_heads, width=16)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        prepared = PreparedGDN(
            module, projections, source, scratch, state, metadata,
            mode="decode", session=session, name="gdn_wide", records=records[0],
        )
    assert prepared.fused_verify_plan is None
    assert prepared.recovered is not None
    assert hasattr(prepared, "output_norm")


class _CompiledGDNForward:
    def __init__(self, prepared: PreparedGDN, source: torch.Tensor, output: torch.Tensor, records=None):
        self.prepared = prepared
        self.source = source
        self.output = output
        self.records = records

    def __call__(self):
        self.output.copy_(self.prepared(self.source, records=self.records))


@CUDA
@pytest.mark.parametrize("in_place", [False, True])
def test_prepared_gdn_fused_verify_compiles_with_forward_cache(tmp_path, in_place):
    from ignition.preparation.aot import ForwardCache
    from ignition.preparation.execution import GraphSignature

    device = torch.device("cuda:0")
    world_size = 2
    key_heads, value_heads = 16 // world_size, 48 // world_size
    seqs = 2
    window = 1 if in_place else 8
    spec_tokens = 7
    tokens = seqs * window
    slots = 1 + seqs * 2
    module, projections = _synthetic_gdn_module(device, world_size=world_size, seed=29)

    gen = torch.Generator(device=device).manual_seed(101)
    source = (torch.randn((tokens, module.hidden_size), generator=gen, device=device) * 0.5).bfloat16()
    init_conv = (torch.randn((slots, module.conv_dim, 3 + spec_tokens), generator=gen, device=device) * 0.3).bfloat16()
    init_rec = torch.randn((slots, value_heads, 128, 128), generator=gen, device=device) * 0.05
    init_rec[0].zero_()

    state = GDNState(init_conv.clone(), init_rec.clone())
    metadata = DeltaMetadata.allocate(seqs, device, verification_columns=window)
    scratch = GDNScratch.allocate(tokens, device, world_size=world_size, pack_ba=True)
    records = (
        None
        if in_place
        else GDNLayerRecords.allocate((0,), seqs, device, key_heads=key_heads, value_heads=value_heads, width=window)
    )
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        prepared = PreparedGDN(
            module,
            projections,
            source,
            scratch,
            state,
            metadata,
            mode="decode",
            session=session,
            name="gdn_aot",
            records=None if records is None else records[0],
            in_place=in_place,
        )
        prepared.functional(session=session)
    assert prepared.fused_verify_plan is not None

    output = torch.empty((tokens, module.hidden_size), dtype=torch.bfloat16, device=device)
    forward = _CompiledGDNForward(prepared, source, output, None if records is None else records[0])
    cache = ForwardCache(namespace={"test": f"gdn-fused-verify-{int(in_place)}"}, device=device, root=tmp_path)
    signature = GraphSignature("decode", tokens, seqs)
    compiled = cache.prepare(forward, name="decode", signature=signature)
    assert not compiled.cache_hit

    lengths = (1, 1) if in_place else (8, 5)
    metadata.query_start_loc.copy_(torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32, device=device))
    metadata.convolution_slots.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
    metadata.fresh.copy_(torch.tensor([False, True], dtype=torch.bool, device=device))
    metadata.accepted_tokens.copy_(torch.tensor([1, 1], dtype=torch.int32, device=device))
    metadata.state_indices[:, 0].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
    metadata.num_seqs.fill_(seqs)
    metadata.num_tokens.fill_(sum(lengths))

    state.convolution.copy_(init_conv)
    state.recurrent.copy_(init_rec)
    out_eager = prepared(source, records=None if records is None else records[0]).clone()
    conv_eager = state.convolution.clone()
    rec_eager = state.recurrent.clone()

    state.convolution.copy_(init_conv)
    state.recurrent.copy_(init_rec)
    output.zero_()
    compiled()
    torch.cuda.synchronize()

    assert torch.equal(state.convolution, conv_eager)
    assert torch.equal(state.recurrent, rec_eager)
    torch.testing.assert_close(output, out_eager, rtol=1e-4, atol=1e-4)

    # Cache hit restores and rebinds fused_verify_plan.handle cleanly.
    compiled_hit = cache.prepare(forward, name="decode", signature=signature)
    assert compiled_hit.cache_hit
    state.convolution.copy_(init_conv)
    state.recurrent.copy_(init_rec)
    output.zero_()
    compiled_hit()
    torch.cuda.synchronize()
    assert torch.equal(state.convolution, conv_eager)
    assert torch.equal(state.recurrent, rec_eager)
    torch.testing.assert_close(output, out_eager, rtol=1e-4, atol=1e-4)

