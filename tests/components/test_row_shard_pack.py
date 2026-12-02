# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA tests for row-sharded BF16 activation and MoE route packing."""

from __future__ import annotations

import os
import pytest
import torch

from hyperflare_recipes.components.row_shard_pack import (
    pack_bf16_routes,
    packed_bf16_route_columns,
    unpack_bf16_routes,
)


def test_packed_bf16_route_columns_validation():
    assert packed_bf16_route_columns(2560, 10) == 2600
    assert packed_bf16_route_columns(2560, 10, include_shared_gate=True) == 2624
    assert packed_bf16_route_columns(128, 2) == 136
    for hidden, top_k in ((0, 10), (-16, 10), (2564, 10), (2560, 0), (2560, 1), (2560, 9)):
        with pytest.raises(ValueError):
            packed_bf16_route_columns(hidden, top_k)


def test_pack_unpack_bf16_routes_and_shared_gate_cpu_bit_exact():
    gen = torch.Generator(device="cpu").manual_seed(99)
    rows, hidden, top_k = 32, 2560, 10
    acts = (torch.randn((rows, hidden), generator=gen) * 0.5).bfloat16()
    ids = torch.randint(0, 512, (rows, top_k), generator=gen, dtype=torch.int32)
    weights = torch.randn((rows, top_k), generator=gen, dtype=torch.float32)
    gate = (torch.randn((rows, 1), generator=gen) * 2.0).bfloat16()
    gate[0, 0] = -0.0

    packed = pack_bf16_routes(acts, ids, weights, gate)
    assert packed.shape == (rows, 2624)
    assert packed.dtype is torch.bfloat16
    assert packed.is_contiguous()

    gathered = torch.cat((packed[:16], packed[16:]), dim=0)
    out_acts, out_ids, out_weights, out_gate = unpack_bf16_routes(
        gathered, hidden=hidden, top_k=top_k, has_shared_gate=True
    )

    assert torch.equal(out_acts.view(torch.uint16), acts.view(torch.uint16))
    assert torch.equal(out_ids, ids)
    assert torch.equal(out_weights.view(torch.int32), weights.view(torch.int32))
    assert torch.equal(out_gate.view(torch.uint16), gate.view(torch.uint16))


def test_pack_unpack_bf16_routes_cpu_bit_exact():
    gen = torch.Generator(device="cpu").manual_seed(42)
    rows, hidden, top_k = 32, 2560, 10
    acts = (torch.randn((rows, hidden), generator=gen) * 0.5).bfloat16()
    ids = torch.randint(0, 512, (rows, top_k), generator=gen, dtype=torch.int32)
    ids[-1].fill_(-1)  # inactive sentinel bits preserved
    weights = torch.randn((rows, top_k), generator=gen, dtype=torch.float32)

    packed = pack_bf16_routes(acts, ids, weights)
    assert packed.shape == (rows, 2600)
    assert packed.dtype is torch.bfloat16
    assert packed.is_contiguous()

    # Simulate TP2 gather by concatenating two rank shards along dim 0.
    gathered = torch.cat((packed[:16], packed[16:]), dim=0)
    out_acts, out_ids, out_weights = unpack_bf16_routes(gathered, hidden=hidden, top_k=top_k)

    assert torch.equal(out_acts.view(torch.uint16), acts.view(torch.uint16))
    assert torch.equal(out_ids, ids)
    assert torch.equal(out_weights.view(torch.int32), weights.view(torch.int32))


def test_pack_unpack_bf16_routes_input_guards():
    acts = torch.zeros((4, 2560), dtype=torch.bfloat16)
    ids = torch.zeros((4, 10), dtype=torch.int32)
    weights = torch.zeros((4, 10), dtype=torch.float32)
    with pytest.raises(ValueError):
        pack_bf16_routes(acts.float(), ids, weights)
    with pytest.raises(ValueError):
        pack_bf16_routes(acts, ids.long(), weights)
    with pytest.raises(ValueError):
        pack_bf16_routes(acts, ids, weights.bfloat16())
    with pytest.raises(ValueError):
        pack_bf16_routes(acts, ids[:2], weights[:2])
    with pytest.raises(ValueError):
        unpack_bf16_routes(torch.zeros((4, 2592), dtype=torch.bfloat16), hidden=2560, top_k=10)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
def test_pack_unpack_bf16_routes_cuda_bit_exact():
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device="cpu").manual_seed(123)
    rows, hidden, top_k = 1024, 2560, 10
    acts = (torch.randn((rows, hidden), generator=gen) * 1.5).bfloat16().to(dev)
    ids = torch.randint(0, 512, (rows, top_k), generator=gen, dtype=torch.int32).to(dev)
    ids[0, 0] = -1
    weights = torch.randn((rows, top_k), generator=gen, dtype=torch.float32).to(dev)
    weights[0, 0] = -0.0

    packed = pack_bf16_routes(acts, ids, weights)
    assert packed.shape == (rows, 2600)
    assert packed.dtype is torch.bfloat16
    out_acts, out_ids, out_weights = unpack_bf16_routes(packed, hidden=hidden, top_k=top_k)

    assert torch.equal(out_acts.view(torch.uint16), acts.view(torch.uint16))
    assert torch.equal(out_ids, ids)
    assert torch.equal(out_weights.view(torch.int32), weights.view(torch.int32))
