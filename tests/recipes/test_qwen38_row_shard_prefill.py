# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit gating tests for Qwen3.8 row-sharded DMA prefill."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tests.recipes.test_qwen38_bootstrap import _build_stub_decoder_env


def test_qwen38_decoder_row_shard_dma_gating(monkeypatch):
    """PreparedDecoder enables row-sharded DMA prefill only when every collective and shape guard holds."""
    from hyperflare_recipes.components import collectives as collectives_mod
    from ignition.preparation.scratch import ScratchArena

    class FakeStream:
        cuda_stream = 12345

    class FakeArena(ScratchArena):
        def __init__(self, overlap):
            self.overlap = overlap
            self._aux = FakeStream() if overlap else None
            self.parallel_pairs = []

        @property
        def auxiliary_stream(self):
            return self._aux

        def register_parallel(self, a, b):
            self.parallel_pairs.append((a, b))

    class FakeRowShardDMA:
        def __init__(self, *, world_size=2, max_bytes=4096 * 2560 * 2, supports_row_shard=True):
            self.world_size = world_size
            self.max_bytes = max_bytes
            self.supports_row_shard = supports_row_shard

        def should_allreduce(self, tensor):
            return tensor.numel() * tensor.element_size() <= self.max_bytes

        def should_reduce_scatter(self, tensor):
            return self.supports_row_shard and tensor.numel() * tensor.element_size() <= self.max_bytes

        def should_all_gather(self, tensor):
            return self.supports_row_shard and tensor.numel() * tensor.element_size() * self.world_size <= self.max_bytes

    class StubOp:
        def __init__(self, source, output, *, name, **_kwargs):
            self.source = source
            self.output = output
            self.name = name
            self.single = False
            self.plan = object()
            self.handle = 1

        def functional(self, *, session):
            return self

    class StubConcurrentGather:
        def __init__(self, gather, *, workspace, session, parallel_plans):
            self.gather = gather
            for plan in parallel_plans:
                workspace.register_parallel(gather.plan, plan)

        def functional(self, *, session):
            self.gather.functional(session=session)
            return self

    class StubConcurrentReduce:
        def __init__(self, reduce_scatter, *, workspace, session, parallel_plans):
            self.reduce = reduce_scatter
            for plan in parallel_plans:
                workspace.register_parallel(reduce_scatter.plan, plan)

        def functional(self, *, session):
            self.reduce.functional(session=session)
            return self

    @dataclass(frozen=True)
    class BF16HCScratch:
        block_input: torch.Tensor

        def rows(self, n):
            return BF16HCScratch(self.block_input[:n])

    class BF16Scratch:
        def __init__(self, n, rows=1):
            self.embedding = torch.zeros((n, 2560), dtype=torch.bfloat16)
            self.residual = torch.zeros((n, 10240), dtype=torch.bfloat16)
            self.hidden = torch.zeros((n, 2560), dtype=torch.bfloat16)
            self.sample_hidden = torch.zeros((rows, 2560), dtype=torch.bfloat16)
            self.logits = torch.zeros((rows, 16), dtype=torch.bfloat16)
            self.local_logits = torch.zeros((rows, 8), dtype=torch.bfloat16)
            self.hyperconnection = BF16HCScratch(block_input=torch.zeros((n, 2560), dtype=torch.bfloat16))
            self.gdn = object()
            self.qsa = object()
            self.ple = object()
            self.moe = object()

        def rows(self, n, seqs):
            return BF16Scratch(n, seqs)

    def build(*, tokens=4096, world_size=2, supports_row_shard=True, layer_outputs=None,
              sample=True, overlap=True, maintain_draft_state=False):
        decoder_mod, weights, _scratch, state, qsa_states, _ = _build_stub_decoder_env(
            monkeypatch, tokens=tokens, rows=1, hc_lowrank=320, world_size=world_size,
        )
        state.maintain_draft_state = maintain_draft_state
        scratch = BF16Scratch(tokens, rows=1)
        monkeypatch.setattr(decoder_mod, "_is_dma_runtime", lambda rt: isinstance(rt, FakeRowShardDMA))
        monkeypatch.setattr(collectives_mod, "_dma", lambda rt: isinstance(rt, FakeRowShardDMA))
        monkeypatch.setattr(collectives_mod, "row_shard_surfaces", lambda rt: isinstance(rt, FakeRowShardDMA) and rt.supports_row_shard)
        monkeypatch.setattr(collectives_mod, "_row_shard_capacity_bytes", lambda rt: rt.max_bytes)

        class StubReduceScatter(StubOp):
            fits = staticmethod(collectives_mod.PreparedReduceScatter.fits)

        class StubGatherShards(StubOp):
            fits = staticmethod(collectives_mod.PreparedGatherShards.fits)

        class StubChunkedGatherShards(StubOp):
            fits = staticmethod(collectives_mod.PreparedChunkedGatherShards.fits)

        monkeypatch.setattr(collectives_mod, "PreparedReduceScatter", StubReduceScatter)
        monkeypatch.setattr(collectives_mod, "PreparedGatherShards", StubGatherShards)
        monkeypatch.setattr(collectives_mod, "PreparedChunkedGatherShards", StubChunkedGatherShards)
        monkeypatch.setattr(collectives_mod, "ConcurrentGatherShards", StubConcurrentGather)
        monkeypatch.setattr(collectives_mod, "ConcurrentReduceScatter", StubConcurrentReduce)
        arena = FakeArena(overlap=overlap)
        runtime = FakeRowShardDMA(world_size=world_size, supports_row_shard=supports_row_shard)
        dec = decoder_mod.PreparedDecoder(
            weights, scratch, state, qsa_states, None, None, arena,
            None, None, None, session=None, name=f"rs_{tokens}",
            verification=sample, sample=sample, runtime=runtime,
            layer_outputs=layer_outputs,
        )
        return dec, arena

    dec_tp2, arena_tp2 = build(tokens=4096, world_size=2)
    assert dec_tp2.pipelined_prefill is True
    assert dec_tp2.row_shard_dma is True
    assert dec_tp2.half_tokens == 2048
    assert dec_tp2.shard_tokens == 1024
    # Layer 0 uses pipelined AllReduce; layers 1..47 use row-sharded DMA.
    assert len(dec_tp2.pipelined_reductions) == 1
    assert dec_tp2.row_shard_ops[0] is None
    assert len(dec_tp2.row_shard_ops) == 48
    assert all(op is not None for op in dec_tp2.row_shard_ops[1:])
    assert dec_tp2._row_shard_final_hidden_gather_0 is not None
    assert dec_tp2._row_shard_final_res_gather_0 is not None
    assert dec_tp2.shard_rows_a.tolist() == list(range(1024))
    assert dec_tp2.shard_rows_b.tolist() == list(range(2048, 3072))
    assert arena_tp2.parallel_pairs

    # Non-sampling prefill without draft residual state runs the final QSA layer
    # cache-only, skipping both final hidden and final residual gathers.
    dec_nosample, _ = build(tokens=4096, world_size=2, sample=False)
    assert dec_nosample.row_shard_dma is True
    assert dec_nosample.last_layer_cache_only is True
    assert dec_nosample.final_mixer is None
    assert dec_nosample.layers[-1][2] is None
    assert dec_nosample.row_shard_ops[-1].rs_att_0 is None
    assert dec_nosample._row_shard_final_hidden_gather_0 is None
    assert dec_nosample._row_shard_final_res_gather_0 is None

    # Non-sampling prefill that preserves draft residual state (classic MTP)
    # runs the final layer normally and retains final_res_gather.
    dec_nosample_mtp, _ = build(tokens=4096, world_size=2, sample=False, maintain_draft_state=True)
    assert dec_nosample_mtp.row_shard_dma is True
    assert dec_nosample_mtp.last_layer_cache_only is False
    assert dec_nosample_mtp.final_mixer is None
    assert dec_nosample_mtp.layers[-1][2] is not None
    assert dec_nosample_mtp._row_shard_final_hidden_gather_0 is None
    assert dec_nosample_mtp._row_shard_final_res_gather_0 is not None

    # layer_outputs trace disables row-sharded DMA and falls back to full-half pipelined AllReduce.
    trace = torch.zeros((48, 4096, 10240), dtype=torch.bfloat16)
    dec_trace, _ = build(tokens=4096, world_size=2, layer_outputs=trace)
    assert dec_trace.pipelined_prefill is True
    assert dec_trace.row_shard_dma is False
    assert len(dec_trace.pipelined_reductions) == 48

    # Runtime without row-shard surfaces falls back to full-half pipelined AllReduce.
    dec_no_rs, _ = build(tokens=4096, world_size=2, supports_row_shard=False)
    assert dec_no_rs.pipelined_prefill is True
    assert dec_no_rs.row_shard_dma is False
    assert len(dec_no_rs.pipelined_reductions) == 48

    # Single-rank world_size=1 disables row-sharded DMA.
    dec_tp1, _ = build(tokens=4096, world_size=1)
    assert dec_tp1.pipelined_prefill is True
    assert dec_tp1.row_shard_dma is False


def _tp2_row_shard_parity_worker(rank: int, world: int, port: int, tokens: int, cache_dir: str, error_queue):
    import os
    from functools import partial
    from types import SimpleNamespace
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(cache_dir, f"inductor_{rank}")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    group = dist.group.WORLD

    from tests.recipes.test_qwen38_pipelined_prefill_cuda import (
        _make_mini_model_weights,
        _make_synthetic_ple_table,
        _run_decoder_with_capture,
    )
    from hyperflare_recipes.components import collectives as cmod
    from hyperflare_recipes.components.collectives import (
        create_all_gather_runtime,
        create_all_reduce_runtime,
        create_dma_all_reduce_runtime,
    )
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.attention import QSAState, RotaryTables
    from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch, PreparedDecoder
    from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
    from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState
    from hyperflare_recipes.recipes.qwen38.state import HybridStatePool
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.readiness import ReadinessTimings
    from ignition.preparation.aot import ForwardCache
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    collective = dma_rt = vocab_rt = qsa_gather_rt = None
    sessions = []
    orig_rs_fits = cmod.PreparedReduceScatter.__dict__["fits"]
    try:
        coordinator = CollectivePreparation(group)
        shard = TensorParallelShard(rank, world)
        weights = _make_mini_model_weights(device, shard, num_layers=5)
        context, num_pages, slots = 16384, 256, 4
        collective = create_all_reduce_runtime(group, device, max_tokens=tokens, hidden_size=2560)
        dma_rt = create_dma_all_reduce_runtime(group, device, max_tokens=tokens, hidden_size=2560)
        vocab_rt = create_all_gather_runtime(group, device, max_rows=1, columns=248320)
        qsa_gather_rt = create_all_gather_runtime(group, device, max_rows=tokens // world, columns=1024 * world)
        table = _make_synthetic_ple_table(device, tokens=tokens)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        table.sequence = sequence
        table.timings = ReadinessTimings.allocate(frame, 1)
        rotary = RotaryTables.allocate(weights.tree.config.text_config, context, device)
        draft_config = SimpleNamespace(target_layers=(0, 1, 2, 3, 4), attention=SimpleNamespace(window=512))

        def build_env():
            pool = HybridStatePool.allocate(slots + 1, device, speculative_tokens=0, world_size=world)
            requests = DeviceRequestState.allocate(device, capacity=slots)
            inputs = DecoderInputs.allocate(device, context=context, tokens=tokens, capacity=slots)
            cache = {3: QSAState.allocate(pages=1, slots=slots + 1, device=device, draft_tokens=0, kv_heads=1)}
            completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
            state = PreparedDecoderState(inputs, requests, pool, tokens=tokens, rows=1, mode="prefill", maintain_draft_state=False)
            scratch = DecoderScratch.allocate(tokens, device, sample_rows=1, world_size=world)
            return pool, requests, inputs, cache, completion, state, scratch

        base_pool, base_req, base_in, base_cache, base_comp, base_state, base_scratch = build_env()
        rs_pool, rs_req, rs_in, rs_cache, rs_comp, rs_state, rs_scratch = build_env()

        # Reference: full-half 2-microbatch pipelined AllReduce (row_shard_dma=False).
        cmod.PreparedReduceScatter.fits = staticmethod(lambda *a, **k: False)
        base_sess = RecordedPreparationSession(
            device=device, checkpoint=f"base_{tokens}", workload_schema=f"base_{tokens}",
            numerical_policy="default", coordinator=coordinator, autotune_effort="off", compile_workers=world,
        )
        base_sess.__enter__()
        sessions.append(base_sess)
        base_arena = ScratchArena(device, overlap=True)
        base_sess.register_scratch(base_arena)
        base_dec = PreparedDecoder(
            weights, base_scratch, base_state, base_cache, rotary, table, base_arena,
            base_comp, frame, sequence, session=base_sess, name=f"base_{tokens}",
            max_cache_pages=num_pages, verification=True,
            runtime=dma_rt, barrier_runtime=collective, vocabulary_runtime=vocab_rt,
            qsa_gather_runtime=qsa_gather_rt, qsa_shard_mode="row", coordinator=coordinator,
        )
        assert base_dec.pipelined_prefill is True and base_dec.row_shard_dma is False
        s = base_dec.state
        base_dec.capture_context(
            SimpleNamespace(positions=s.qsa.query_positions, starts=s.token_state.positions,
                            lengths=s.inputs.query_lengths[:1], requests=s.qsa.request_ids,
                            state_rows=s.gdn.convolution_slots, query_start_loc=s.gdn.query_start_loc),
            draft_config, compact_prefill=True,
        )
        base_dec.functional(session=base_sess)
        base_dec.release_outputs()
        base_sess.tune(show_progress=False)
        base_arena.release_preparation()
        cmod.PreparedReduceScatter.fits = orig_rs_fits

        # Candidate: row-sharded DMA prefill (row_shard_dma=True).
        rs_sess = RecordedPreparationSession(
            device=device, checkpoint=f"rs_{tokens}", workload_schema=f"rs_{tokens}",
            numerical_policy="default", coordinator=coordinator, autotune_effort="off", compile_workers=world,
        )
        rs_sess.__enter__()
        sessions.append(rs_sess)
        rs_arena = ScratchArena(device, overlap=True)
        rs_sess.register_scratch(rs_arena)
        rs_dec = PreparedDecoder(
            weights, rs_scratch, rs_state, rs_cache, rotary, table, rs_arena,
            rs_comp, frame, sequence, session=rs_sess, name=f"rs_{tokens}",
            max_cache_pages=num_pages, verification=True,
            runtime=dma_rt, barrier_runtime=collective, vocabulary_runtime=vocab_rt,
            qsa_gather_runtime=qsa_gather_rt, qsa_shard_mode="row", coordinator=coordinator,
        )
        assert rs_dec.pipelined_prefill is True and rs_dec.row_shard_dma is True
        s = rs_dec.state
        rs_dec.capture_context(
            SimpleNamespace(positions=s.qsa.query_positions, starts=s.token_state.positions,
                            lengths=s.inputs.query_lengths[:1], requests=s.qsa.request_ids,
                            state_rows=s.gdn.convolution_slots, query_start_loc=s.gdn.query_start_loc),
            draft_config, compact_prefill=True,
        )
        rs_dec.functional(session=rs_sess)
        rs_dec.release_outputs()
        rs_sess.tune(show_progress=False)
        rs_arena.release_preparation()

        final_base_cache = {3: base_cache[3].resize_pages_for_preparation(num_pages)}
        final_rs_cache = {3: rs_cache[3].resize_pages_for_preparation(num_pages)}
        base_dec.layers[3][1].rebind_pages_for_preparation(final_base_cache[3])
        rs_dec.layers[3][1].rebind_pages_for_preparation(final_rs_cache[3])

        fwd_cache = ForwardCache(
            namespace=f"test_qwen38_row_shard_{tokens}",
            device=device,
            root=os.path.join(cache_dir, "aot"),
            compile_workers=1,
        )
        compiled_rs = fwd_cache.prepare_many(
            {"rs": partial(_run_decoder_with_capture, rs_dec)},
            {"rs": ("rs", tokens)},
            coordinator=coordinator,
        )["rs"]

        stream = torch.cuda.Stream(device=device)
        dist.barrier(group)
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                g_sample, g_logits, g_residual, g_draft = compiled_rs()
            stream.synchronize()

        half = tokens // 2
        scenarios = [
            ("full_chunk", True, tokens),
            ("first_half_only", True, half - 100),
            ("cross_half_plus_1", True, half + 1),
            ("cross_half_plus_3", True, half + 3),
            ("continuation_non_4_aligned", False, half + 88),
            ("inactive_zero", False, 0),
        ]

        def setup_request(req, inp, pool, qsa_st, *, reset, consumed, live_len, token_values):
            if reset:
                pool.backing.zero_()
                qsa_st.main_k_cache.zero_()
                qsa_st.main_v_cache.zero_()
                qsa_st.compressed_k_cache.zero_()
                qsa_st.raw_k_ring.zero_()
                qsa_st.raw_logical_positions.fill_(-1)
                qsa_st.raw_rope_positions.fill_(-1)
                qsa_st.raw_interval_start_positions.fill_(-1)
            req.status.zero_()
            req.error_code.zero_()
            req.generation.zero_()
            req.consumed_tokens.zero_()
            req.pending_token.fill_(-1)
            req.ple_history.fill_(248044)
            inp.row_slot_ids.fill_(-1)
            inp.row_generations.zero_()
            inp.live_rows.zero_()
            inp.query_lengths.zero_()
            inp.sample_enabled.zero_()
            inp.token_ids.zero_()
            inp.prefill_positions.fill_(-1)
            inp.page_tables.fill_(-1)
            inp.request_state_rows.fill_(0)
            if live_len > 0:
                req.status[0] = 1
                req.generation[0] = 1
                req.consumed_tokens[0] = consumed
                inp.row_slot_ids[0] = 0
                inp.row_generations[0] = 1
                inp.live_rows[0] = 1
                inp.query_lengths[0] = live_len
                inp.sample_enabled[0] = 1
                inp.request_state_rows[0, 0] = 1
                inp.token_ids[:live_len].copy_(token_values)
                pos = torch.arange(consumed, consumed + live_len, dtype=torch.int64, device=device)
                inp.prefill_positions[:live_len].copy_(pos[:, None].expand(-1, 3))
                pages_needed = (consumed + live_len + 63) // 64
                inp.page_tables[0, :pages_needed].copy_(torch.arange(pages_needed, dtype=torch.int32, device=device))

        def snapshot(pool, qsa_st):
            return (
                pool.backing.clone(),
                qsa_st.main_k_cache.clone(),
                qsa_st.main_v_cache.clone(),
                qsa_st.compressed_k_cache.clone(),
                qsa_st.raw_k_ring.clone(),
                qsa_st.raw_logical_positions.clone(),
                qsa_st.raw_rope_positions.clone(),
                qsa_st.raw_interval_start_positions.clone(),
            )

        def restore(pool, qsa_st, snap):
            pool.backing.copy_(snap[0])
            qsa_st.main_k_cache.copy_(snap[1])
            qsa_st.main_v_cache.copy_(snap[2])
            qsa_st.compressed_k_cache.copy_(snap[3])
            qsa_st.raw_k_ring.copy_(snap[4])
            qsa_st.raw_logical_positions.copy_(snap[5])
            qsa_st.raw_rope_positions.copy_(snap[6])
            qsa_st.raw_interval_start_positions.copy_(snap[7])

        def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
            diff = (a.float() - b.float()).norm().item()
            denom = max(b.float().norm().item(), 1e-6)
            return diff / denom

        consumed = 0
        try:
            for idx_s, (label, reset, live_len) in enumerate(scenarios):
                if reset:
                    consumed = 0
                gen_tok = torch.Generator(device="cpu").manual_seed(7777 + idx_s)
                tok_vals = (
                    torch.randint(10, 50000, (live_len,), generator=gen_tok, dtype=torch.int32).to(device)
                    if live_len > 0 else torch.empty((0,), dtype=torch.int32, device=device)
                )
                setup_request(base_req, base_in, base_pool, final_base_cache[3],
                              reset=reset, consumed=consumed, live_len=live_len, token_values=tok_vals)
                setup_request(rs_req, rs_in, rs_pool, final_rs_cache[3],
                              reset=reset, consumed=consumed, live_len=live_len, token_values=tok_vals)
                pre_base = snapshot(base_pool, final_base_cache[3])
                pre_rs = snapshot(rs_pool, final_rs_cache[3])

                dist.barrier(group)
                with torch.cuda.stream(stream):
                    _, base_logits_2, base_res_2, base_draft_2 = _run_decoder_with_capture(base_dec)
                stream.synchronize()
                restore(base_pool, final_base_cache[3], pre_base)
                setup_request(base_req, base_in, base_pool, final_base_cache[3],
                              reset=False, consumed=consumed, live_len=live_len, token_values=tok_vals)
                dist.barrier(group)
                with torch.cuda.stream(stream):
                    _, base_logits, base_res, base_draft = _run_decoder_with_capture(base_dec)
                    graph.replay()
                stream.synchronize()
                consumed += live_len

                local_res = g_residual.cpu()
                gathered_res = [torch.empty_like(local_res) for _ in range(world)]
                dist.all_gather(gathered_res, local_res, group=group)
                assert torch.equal(gathered_res[0], gathered_res[1]), f"{label}: TP ranks diverged"

                if live_len == 0:
                    post_rs = snapshot(rs_pool, final_rs_cache[3])
                    for pre_t, post_t in zip(pre_rs, post_rs, strict=True):
                        assert torch.equal(post_t, pre_t), f"{label}: inactive replay mutated persistent state"
                    continue

                assert torch.isfinite(g_logits).all() and torch.isfinite(g_residual[:live_len]).all()
                res_rep = rel_l2(base_res_2[:live_len], base_res[:live_len])
                res_rel = rel_l2(g_residual[:live_len], base_res[:live_len])
                assert res_rel <= max(2e-3, 2.5 * res_rep) and res_rel < 0.15, (
                    f"{label}: residual rel_l2={res_rel:.6f} (repeat={res_rep:.6f})"
                )
                logit_rep = rel_l2(base_logits_2, base_logits)
                logit_rel = rel_l2(g_logits, base_logits)
                assert logit_rel <= max(2e-3, 2.5 * logit_rep) and logit_rel < 0.15, (
                    f"{label}: logits rel_l2={logit_rel:.6f} (repeat={logit_rep:.6f})"
                )
                draft_rep = rel_l2(base_draft_2, base_draft)
                draft_rel = rel_l2(g_draft, base_draft)
                assert draft_rel <= max(2e-3, 2.5 * draft_rep) and draft_rel < 0.15, (
                    f"{label}: draft rel_l2={draft_rel:.6f} (repeat={draft_rep:.6f})"
                )
                q_base, q_rs = final_base_cache[3], final_rs_cache[3]
                assert torch.equal(q_rs.raw_logical_positions, q_base.raw_logical_positions), f"{label}: raw tags"
                assert torch.equal(q_rs.raw_rope_positions, q_base.raw_rope_positions), f"{label}: raw rope"
                assert torch.equal(q_rs.raw_interval_start_positions, q_base.raw_interval_start_positions), f"{label}: raw anchor"
        finally:
            stream.synchronize()
            graph.reset()
    except BaseException as exc:  # noqa: BLE001
        error_queue.put((rank, repr(exc)))
        raise
    finally:
        cmod.PreparedReduceScatter.fits = orig_rs_fits
        for sess in reversed(sessions):
            sess.__exit__(None, None, None)
        for rt in (collective, dma_rt, vocab_rt, qsa_gather_rt):
            if rt is not None:
                rt.close()
        dist.destroy_process_group()


def test_qwen38_row_shard_prefill_matches_pipelined_tp2():
    """Row-sharded DMA prefill matches full-half pipelined AllReduce prefill across all TP2 chunk boundaries."""
    import os
    import socket
    import tempfile
    import pytest
    import torch.multiprocessing as mp

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 and FLARE_RUN_TP_CUDA_TESTS=1")
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least two CUDA devices")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmpdir:
        ctx = mp.get_context("spawn")
        errors = ctx.Queue()
        mp.spawn(_tp2_row_shard_parity_worker, args=(2, port, 4096, tmpdir, errors), nprocs=2, join=True)
        assert errors.empty(), errors.get()
