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
    apply_rank2_steering,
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


def _orthonormal_rank2(hidden: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn((hidden, 2), generator=gen, dtype=torch.float32))
    return q.T.contiguous()


def test_supports_fused_gr_allreduce_eligibility(monkeypatch):
    import b12x.norm.hyperconnection as _hc

    monkeypatch.setattr(
        _hc,
        "supports_fused_allreduce_combine_norm",
        lambda device, tokens, hidden, norm_dtype, world_size, *, streams=4: True,
    )

    rt = _fake_oneshot_runtime()
    assert supports_fused_gr_allreduce(rt, 8, 2560, torch.float32, device=torch.device("cpu"))
    assert supports_fused_gr_allreduce(rt, 64, 2560, torch.float32, device=torch.device("cpu"))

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


def test_prepared_fused_gr_finalizes_all_phase_variants_and_launches(monkeypatch):
    import b12x.norm.hyperconnection as _hc
    import b12x.preparation as _prep

    monkeypatch.setattr(
        _hc,
        "supports_fused_allreduce_combine_norm",
        lambda device, tokens, hidden, norm_dtype, world_size, *, streams=4: True,
    )
    compiled_variants = []
    launched_calls = []

    def fake_compile(
        ordinal,
        hidden,
        world_size,
        rank,
        norm_eps,
        norm_dtype,
        *,
        streams=4,
        zero_centered=False,
        emit_norm=True,
        has_addend=False,
        has_steering=False,
        device_slot_selection=True,
        slot_bias=0,
        release_dependents=False,
        transport="auto",
    ):
        variant = (
            hidden,
            streams,
            world_size,
            rank,
            emit_norm,
            has_addend,
            has_steering,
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

    tokens, hidden = 8, 2560
    residual = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    norm_weight = torch.ones((4 * hidden,), dtype=torch.float32)
    basis = _orthonormal_rank2(hidden, seed=5)
    rt = _fake_oneshot_runtime()

    op = PreparedFusedGrAllReduceCombineNorm(
        residual,
        runtime=rt,
        session=_DummySession(),
        hidden=hidden,
        streams=4,
        norm_weight=norm_weight,
        norm_eps=1e-6,
        emit_norm=True,
        has_addend=True,
        steering_basis=basis,
        steering_strength=0.6,
        release_dependents=True,
    )
    assert len(finalizers) == 1
    finalizers[0]()
    # Must pre-compile all 3 Lamport double-buffer phase variants
    assert set(op._runners.keys()) == {(False, 0), (True, 0), (True, 1)}
    assert len(compiled_variants) == 3

    x = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    addend = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    packed_proj = torch.randn((tokens, 336), dtype=torch.bfloat16)
    logits = packed_proj[:, 320:324]  # non-contiguous slice, stride=(336, 1)
    tscale = torch.ones((tokens, 1), dtype=torch.float32)

    combined, normalized = op(
        x,
        residual,
        logits,
        input_addend=addend,
        steering_token_scale=tscale,
    )
    assert combined.shape == (tokens, 4 * hidden)
    assert normalized is not None and normalized.shape == (tokens, 4 * hidden)
    assert len(launched_calls) == 1
    variant, args, kwargs = launched_calls[0]
    # Selected the (device_slot_selection=True, slot_bias=1) runner
    assert variant[7] is True and variant[8] == 1
    assert args[0] == 0x1000 and args[1] == 0x3000
    assert kwargs["input_addend"] is addend
    assert kwargs["steering_basis"] is basis
    assert kwargs["steering_token_scale"] is tscale
    assert kwargs["steering_strength"] == pytest.approx(0.6)

    # Validation errors on mismatched addend / steering
    with pytest.raises(ValueError, match="requires input_addend"):
        op(x, residual, logits, steering_token_scale=tscale)
    with pytest.raises(ValueError, match="requires steering_token_scale"):
        op(x, residual, logits, input_addend=addend)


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


def test_apply_rank2_steering_zero_scale_bit_exact_and_fullgraph():
    torch.manual_seed(19)
    tokens, hidden = 8, 2560
    block = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    block[0, 0] = torch.tensor(-0.0, dtype=torch.bfloat16)
    basis = _orthonormal_rank2(hidden, seed=23)

    # strength == 0.0 short-circuit
    out_s0 = apply_rank2_steering(block, basis, 0.0, torch.ones((tokens, 1)))
    assert out_s0 is block

    # scale == 0.0 preserves exact BF16 bits (including -0.0)
    scales = torch.tensor([0.0, 1.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.25], dtype=torch.float32).unsqueeze(1)
    out = apply_rank2_steering(block, basis, 1.0, scales)
    for r in (0, 2, 4, 6):
        assert torch.equal(out[r].view(torch.uint16), block[r].view(torch.uint16))
    for r in (1, 5):
        assert abs(torch.dot(out[r].float(), basis[0]).item()) < 5e-2
        assert abs(torch.dot(out[r].float(), basis[1]).item()) < 5e-2

    # Must trace with zero graph breaks under torch.compile(fullgraph=True)
    compiled = torch.compile(apply_rank2_steering, fullgraph=True, backend="eager")
    out_c = compiled(block, basis, 1.0, scales)
    assert torch.equal(out_c.view(torch.uint16), out.view(torch.uint16))
