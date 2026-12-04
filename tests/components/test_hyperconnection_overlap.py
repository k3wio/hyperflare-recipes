# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and contract tests for fused PCIe AllReduce + 4-stream HyperConnection CombineNorm."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import hyperconnection_overlap as hc_overlap
from hyperflare_recipes.components.hyperconnection_overlap import (
    PreparedFusedGrAllReduceCombineNorm,
    supports_fused_gr_allreduce,
)


def _fake_oneshot_runtime(
    *,
    world_size: int = 2,
    rank: int = 0,
    eager_buffer_bytes: int = 1 << 20,
    ready_packs: int = 16,
    max_size: int = 1 << 20,
    algorithm: str = "oneshot",
    single_channel: bool = True,
    device: torch.device | None = None,
):
    target_device = torch.device("cpu") if device is None else device
    state = SimpleNamespace(
        eager_tables=(0x1000, 0x2000),
        eager_buffer_bytes=eager_buffer_bytes,
        plain_payload_ready_region_packs=ready_packs,
        signal_table_address=0x3000,
    )
    ext = SimpleNamespace(_state=lambda _ptr: state)
    channel = SimpleNamespace(
        _ext=ext,
        _ptr=42,
        world_size=world_size,
        max_size=max_size,
        device=target_device,
    )
    return SimpleNamespace(
        algorithm=algorithm,
        single_channel=single_channel,
        world_size=world_size,
        rank=rank,
        max_size=max_size,
        device=target_device,
        for_stream=lambda: channel,
    )


class _DummySession:
    def __init__(self):
        self.finalizers = []

    def add_finalizer(self, fn):
        self.finalizers.append(fn)


def test_supports_fused_gr_allreduce_eligibility(monkeypatch):
    import b12x.norm.hyperconnection as _hc

    monkeypatch.setattr(
        _hc,
        "supports_fused_allreduce_combine_norm",
        lambda device, tokens, hidden, norm_dtype, world_size, *, streams=4: True,
    )

    rt = _fake_oneshot_runtime()
    for hidden in (2048, 2560):
        assert supports_fused_gr_allreduce(rt, 8, hidden, torch.float32, device=torch.device("cpu"))
        assert supports_fused_gr_allreduce(rt, 32, hidden, torch.float32, device=torch.device("cpu"))
        assert not supports_fused_gr_allreduce(rt, 33, hidden, torch.float32, device=torch.device("cpu"))
        assert not supports_fused_gr_allreduce(rt, 64, hidden, torch.float32, device=torch.device("cpu"))

    # Rejection cases
    assert not supports_fused_gr_allreduce(None, 8, 2560, torch.float32)
    assert not supports_fused_gr_allreduce(
        _fake_oneshot_runtime(algorithm="hierarchical"), 8, 2560, torch.float32
    )
    assert not supports_fused_gr_allreduce(
        _fake_oneshot_runtime(single_channel=False), 8, 2560, torch.float32
    )
    assert not supports_fused_gr_allreduce(
        _fake_oneshot_runtime(world_size=1), 8, 2560, torch.float32
    )
    assert not supports_fused_gr_allreduce(
        _fake_oneshot_runtime(ready_packs=0), 8, 2560, torch.float32
    )
    assert not supports_fused_gr_allreduce(
        _fake_oneshot_runtime(eager_buffer_bytes=1024), 8, 2560, torch.float32
    )
    assert not supports_fused_gr_allreduce(
        _fake_oneshot_runtime(max_size=1024), 8, 2560, torch.float32
    )
    assert not supports_fused_gr_allreduce(rt, 0, 2560, torch.float32)
    assert not supports_fused_gr_allreduce(rt, 129, 2560, torch.float32)
    assert not supports_fused_gr_allreduce(rt, 8, 2564, torch.float32)


@pytest.mark.parametrize("hidden,lowrank", [(2560, 320), (2048, 256)])
def test_prepared_fused_gr_finalizes_all_phase_variants_and_launches(monkeypatch, hidden, lowrank):
    import b12x.norm.hyperconnection as _hc
    import b12x.preparation as _prep

    monkeypatch.setattr(
        _hc,
        "supports_fused_allreduce_combine_norm",
        lambda device, tokens, hidden_i, norm_dtype, world_size, *, streams=4: True,
    )
    compiled_variants = []
    launched_calls = []

    def fake_compile(
        ordinal,
        hidden_i,
        world_size,
        rank,
        norm_eps,
        norm_dtype,
        *,
        streams=4,
        zero_centered=False,
        emit_norm=True,
        has_addend=False,
        device_slot_selection=True,
        slot_bias=0,
        release_dependents=False,
        transport="auto",
    ):
        variant = (
            ordinal,
            hidden_i,
            streams,
            world_size,
            rank,
            emit_norm,
            has_addend,
            device_slot_selection,
            slot_bias,
            release_dependents,
            transport,
        )
        compiled_variants.append(variant)

        def _runner(*args, **kwargs):
            launched_calls.append((variant, args, kwargs))

        return _runner

    monkeypatch.setattr(_hc, "compile_fused_allreduce_combine_norm", fake_compile)
    monkeypatch.setattr(_prep, "load_programs", lambda _runner: None)
    monkeypatch.setattr(
        _hc,
        "oneshot_channel_sentinel_params",
        lambda _channel: (0x1000, 0x3000, 65536, 16, True, 1),
    )

    finalizers = []
    monkeypatch.setattr(
        hc_overlap,
        "register_finalizer",
        lambda _session, fn: finalizers.append(fn),
    )

    tokens = 8
    residual = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    norm_weight = torch.ones((4 * hidden,), dtype=torch.float32)
    rt = _fake_oneshot_runtime()

    # Pass hidden=None on hidden=2048 to verify implicit inference from residual.shape[1].
    op = PreparedFusedGrAllReduceCombineNorm(
        residual,
        runtime=rt,
        session=_DummySession(),
        hidden=None if hidden == 2048 else hidden,
        streams=4,
        norm_weight=norm_weight,
        norm_eps=1e-6,
        emit_norm=True,
        has_addend=True,
        release_dependents=True,
    )
    assert op.hidden == hidden
    assert len(finalizers) == 1

    x = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    addend = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    packed_width = ((lowrank + 4 + 15) // 16) * 16
    packed_proj = torch.randn((tokens, packed_width), dtype=torch.bfloat16)
    logits = packed_proj[:, lowrank : lowrank + 4]  # non-contiguous slice, unit col stride

    # Launching before finalization must fail closed (no runtime compilation).
    with pytest.raises(RuntimeError, match="requires finalization before launch"):
        op(x, residual, logits, input_addend=addend)

    finalizers[0]()
    # Must pre-compile all 3 Lamport double-buffer phase variants with transport="auto"
    assert set(op._runners.keys()) == {(False, 0), (True, 0), (True, 1)}
    assert len(compiled_variants) == 3
    assert all(variant[-1] == "auto" for variant in compiled_variants)

    combined, normalized = op(
        x,
        residual,
        logits,
        input_addend=addend,
    )
    assert combined.shape == (tokens, 4 * hidden)
    assert normalized is not None and normalized.shape == (tokens, 4 * hidden)
    assert len(launched_calls) == 1
    variant, args, kwargs = launched_calls[0]
    # Selected the (device_slot_selection=True, slot_bias=1) runner with matching hidden width
    assert variant[1] == hidden
    assert variant[7] is True and variant[8] == 1
    assert variant[10] == "auto"
    assert args[0] == 0x1000 and args[1] == 0x3000
    assert kwargs["input_addend"] is addend

    # Validation error on mismatched addend
    with pytest.raises(ValueError, match="requires input_addend"):
        op(x, residual, logits)


def test_prepared_fused_gr_emit_norm_false_skips_normalized(monkeypatch):
    import b12x.norm.hyperconnection as _hc
    import b12x.preparation as _prep

    monkeypatch.setattr(
        _hc,
        "supports_fused_allreduce_combine_norm",
        lambda device, tokens, hidden, norm_dtype, world_size, *, streams=4: True,
    )
    called = []
    monkeypatch.setattr(
        _hc,
        "compile_fused_allreduce_combine_norm",
        lambda *args, **kwargs: (lambda *a, **kw: called.append(kw)),
    )
    monkeypatch.setattr(_prep, "load_programs", lambda _runner: None)
    monkeypatch.setattr(
        _hc,
        "oneshot_channel_sentinel_params",
        lambda _channel: (0x1000, 0x3000, 65536, 16, False, 0),
    )
    finalizers = []
    monkeypatch.setattr(
        hc_overlap,
        "register_finalizer",
        lambda _session, fn: finalizers.append(fn),
    )

    tokens, hidden = 8, 2560
    residual = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    rt = _fake_oneshot_runtime()
    # Non-contiguous norm_weight on emit_norm=True and non-None norm_weight on emit_norm=False must fail closed.
    non_contig_nw = torch.ones((4 * hidden * 2,), dtype=torch.float32)[::2]
    with pytest.raises(ValueError, match="norm_weight"):
        PreparedFusedGrAllReduceCombineNorm(
            residual,
            runtime=rt,
            session=_DummySession(),
            hidden=hidden,
            streams=4,
            norm_weight=non_contig_nw,
            emit_norm=True,
        )
    with pytest.raises(ValueError, match="emit_norm=False does not accept norm_weight"):
        PreparedFusedGrAllReduceCombineNorm(
            residual,
            runtime=rt,
            session=_DummySession(),
            hidden=hidden,
            streams=4,
            norm_weight=torch.ones((4 * hidden,), dtype=torch.float32),
            emit_norm=False,
        )

    op = PreparedFusedGrAllReduceCombineNorm(
        residual,
        runtime=rt,
        session=_DummySession(),
        hidden=hidden,
        streams=4,
        norm_weight=None,
        emit_norm=False,
        has_addend=False,
    )
    finalizers[0]()
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    logits = torch.randn((tokens, 4), dtype=torch.bfloat16)
    combined, normalized = op(x, residual, logits)
    assert combined.shape == (tokens, 4 * hidden)
    assert normalized is None
    assert len(called) == 1
    assert called[0]["norm_weight"] is None
    assert called[0]["normalized"] is None


@pytest.mark.parametrize("emit_norm", (True, False))
def test_prepared_fused_gr_traces_cleanly_with_make_fx_and_compile(monkeypatch, emit_norm):
    """Verify flare::gr_allreduce_combine_norm traces cleanly under make_fx and fullgraph compile."""
    import b12x.norm.hyperconnection as _hc
    import b12x.preparation as _prep
    from torch.fx.experimental.proxy_tensor import make_fx

    monkeypatch.setattr(
        _hc,
        "supports_fused_allreduce_combine_norm",
        lambda device, tokens, hidden, norm_dtype, world_size, *, streams=4: True,
    )
    launched = []
    monkeypatch.setattr(
        _hc,
        "compile_fused_allreduce_combine_norm",
        lambda *args, **kwargs: (lambda *a, **kw: launched.append((a, kw))),
    )
    monkeypatch.setattr(_prep, "load_programs", lambda _runner: None)
    monkeypatch.setattr(
        _hc,
        "oneshot_channel_sentinel_params",
        lambda _channel: (0x1000, 0x3000, 65536, 16, True, 0),
    )
    finalizers = []
    monkeypatch.setattr(
        hc_overlap,
        "register_finalizer",
        lambda _session, fn: finalizers.append(fn),
    )

    tokens, hidden = 8, 2560
    residual = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    nw = torch.ones((4 * hidden,), dtype=torch.float32) if emit_norm else None
    rt = _fake_oneshot_runtime()
    op = PreparedFusedGrAllReduceCombineNorm(
        residual,
        runtime=rt,
        session=_DummySession(),
        hidden=hidden,
        streams=4,
        norm_weight=nw,
        emit_norm=emit_norm,
        has_addend=True,
    )
    finalizers[0]()

    x = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    addend = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    logits = torch.randn((tokens, 4), dtype=torch.bfloat16)

    def _fn(x_in, add_in, res_in, log_in):
        return op(x_in, res_in, log_in, input_addend=add_in)

    gm = make_fx(_fn)(x, addend, residual, logits)
    assert any(
        getattr(node.target, "name", lambda: "")() == "flare::gr_allreduce_combine_norm"
        for node in gm.graph.nodes
    )

    compiled = torch.compile(_fn, fullgraph=True, backend="eager")
    comb, norm = compiled(x, addend, residual, logits)
    assert comb.shape == (tokens, 4 * hidden)
    assert (norm is not None) is emit_norm
    assert len(launched) >= 1


def test_prepared_fused_gr_resolves_unindexed_cuda_device(monkeypatch):
    """Unindexed torch.device('cuda') resolves via torch.cuda.current_device()."""
    import b12x.norm.hyperconnection as _hc
    import b12x.preparation as _prep

    seen_devices = []
    seen_ordinals = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(
        _hc,
        "supports_fused_allreduce_combine_norm",
        lambda device, tokens, hidden, norm_dtype, world_size, *, streams=4: (
            seen_devices.append(device) or True
        ),
    )
    monkeypatch.setattr(
        _hc,
        "compile_fused_allreduce_combine_norm",
        lambda ordinal, *args, **kwargs: (seen_ordinals.append(ordinal) or (lambda *a, **kw: None)),
    )
    monkeypatch.setattr(_prep, "load_programs", lambda _runner: None)
    finalizers = []
    monkeypatch.setattr(hc_overlap, "register_finalizer", lambda _s, fn: finalizers.append(fn))

    class _FakeUnindexedCudaTensor:
        ndim = 2
        shape = (8, 4 * 2560)
        dtype = torch.bfloat16
        device = torch.device("cuda")

    rt = _fake_oneshot_runtime(device=torch.device("cuda"))
    op = PreparedFusedGrAllReduceCombineNorm(
        _FakeUnindexedCudaTensor(),
        runtime=rt,
        session=_DummySession(),
        hidden=2560,
        streams=4,
        emit_norm=False,
    )
    assert op.device == torch.device("cuda", 1)
    assert seen_devices == [torch.device("cuda", 1)]
    finalizers[0]()
    assert seen_ordinals == [1, 1, 1]
