# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact-checkpoint decoder weight ownership and canonical module parameters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.planning import SUPPORTED_ARCHITECTURES, SUPPORTED_CAPABILITIES
from hyperflare_recipes.recipes.qwen38.checkpoint import CheckpointManifest
from ignition.preparation.host_memory import device_memory_info
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy
from ignition.preparation.triton import warmup_triton
from .checkpoint_schema import TEXT_PREFIX
from ignition.preparation.scratch import ScratchArena

from .hyperconnection import (
    hyperconnection_extents,
    make_mxfp8_encoded_bases,
    packed_down_projection,
)
from hyperflare_recipes.components.steering import gather_token_steering_scale
from .model import create_model_tree
from .moe import QwenMoeWeights
from .steering import SteeringSidecar, steer_attention
from .vision import VisionWeights
from .weights import QwenWeightLoader
from ignition.preparation.rebuild_manifest import weight_container


@weight_container(('attention', 'moe'))
@dataclass(frozen=True)
class DecoderLayerWeights:
    attention: dict[str, object]
    moe: QwenMoeWeights


@dataclass(frozen=True)
class DecoderAuxiliary:
    residual: torch.Tensor
    draft_features: torch.Tensor | None


torch.utils._pytree.register_dataclass(DecoderAuxiliary)


class PreparedDecoderForward:
    def __init__(self, decoder):
        self.decoder = decoder

    def __call__(self):
        decoder = self.decoder
        errors = None if decoder.embedding_injection is None else decoder.embedding_injection.validate()
        runtime = decoder.state.begin_runtime()
        runtime.injection_errors = errors
        decoder(runtime)


@dataclass(frozen=True)
class ModelWeights:
    """Own the canonical tree and every packed GPU weight used by its recipes.

    Canonical quantized Linear and expert parameters remain on meta storage;
    their prepared replacements own the checkpoint's packed representations.
    PLE table ownership is separate because those tables reside in mapped host
    memory. Expert layers expand their CSF block scales once at load.
    """

    tree: torch.nn.Module
    layers: tuple[DecoderLayerWeights, ...]
    vision: VisionWeights
    allocated_bytes: int
    shard: TensorParallelShard = TensorParallelShard(0, 1)
    steering: SteeringSidecar | None = None

    @classmethod
    def load(cls, manifest: CheckpointManifest, device: torch.device,
             *, progress: Callable[[str], None] | None = None,
             shard: TensorParallelShard = TensorParallelShard(0, 1),
             shard_hyperconnections: bool = False, force_moe_decode_a16: bool = False,
             steering_sidecar: str | None = None) -> ModelWeights:
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("model weights require a CUDA device")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        if torch.cuda.get_device_capability(device) not in SUPPORTED_CAPABILITIES:
            raise ValueError(f"the Qwen recipe requires {SUPPORTED_ARCHITECTURES}")
        if force_moe_decode_a16 and torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
            raise ValueError("force_moe_decode_a16 requires SM120/121 packed NVFP4 experts")
        free_bytes, _ = device_memory_info(device)
        stored = sum(tensor.nbytes for tensor in manifest.tensors.values()
                     if tensor.component not in ("mtp", "ple_tables"))
        # Additional layouts, state, graph memory, and cache pages are planned separately.
        if free_bytes < stored // shard.world_size + (8 << 30):
            raise MemoryError(f"model weight loading requires at least {stored // shard.world_size + (8 << 30)} free CUDA bytes; found {free_bytes}")
        tree = create_model_tree(manifest)
        before = allocated_tensor_bytes(device)
        layers = []
        with QwenWeightLoader(manifest, device, progress=progress, shard=shard,
                              force_moe_decode_a16=force_moe_decode_a16) as loader:
            def parameters(paths, extents=None, *, temporary=False):
                for path, value in zip(paths, loader.load_tensors(paths, extents=extents, temporary=temporary), strict=True):
                    parent, _, attribute = path.rpartition(".")
                    setattr(tree.get_submodule(parent), attribute, torch.nn.Parameter(value, requires_grad=False))

            def hyperconnection(prefix: str):
                names = ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
                if tree.get_submodule(prefix).block_inject_weight is not None:
                    names += ("block_inject_weight",)
                extents = hyperconnection_extents(shard, shard_hyperconnections)
                packed = tree.get_submodule(prefix).block_inject_weight is not None
                for temporary in (False, True):
                    selected = tuple(name for name in names
                        if (packed and name in ("input_mix_weight_down", "block_inject_weight")) == temporary)
                    if selected:
                        parameters(tuple(f"{prefix}.{name}.weight" for name in selected),
                                   tuple(extents.get(f"{name}.weight") for name in selected), temporary=temporary)
                packed_down_projection(tree.get_submodule(prefix))

            pack_gdn_ba = (
                device.type == "cuda"
                and torch.cuda.get_device_capability(device)[0] == 12
                and (16480 // shard.world_size) % 16 == 0
            )
            parameters((f"{TEXT_PREFIX}.embed_tokens.weight", "lm_head.weight"),
                       (None, slice(*shard.partition(248320))))
            hyperconnection(f"{TEXT_PREFIX}.hyper_connection_mixer")
            for layer in range(48):
                prefix = f"{TEXT_PREFIX}.layers.{layer}"
                hyperconnection(f"{prefix}.attn_hyper_connection")
                hyperconnection(f"{prefix}.mlp_hyper_connection")
                if layer % 4 == 3:
                    attention_prefix = f"{prefix}.self_attn"
                    load_projections = loader.load_qsa_projections
                    names = ("q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight",
                             "indexer.k_layernorm.weight")
                else:
                    attention_prefix = f"{prefix}.linear_attn"
                    load_projections = loader.load_gdn_projections
                    names = ("A_log", "dt_bias", "conv1d.weight", "norm.weight")
                if layer % 4 == 3:
                    parameters(tuple(f"{attention_prefix}.{name}" for name in names))
                else:
                    heads = slice(*shard.partition(48))
                    parameters(tuple(f"{attention_prefix}.{name}" for name in ("A_log", "dt_bias", "norm.weight")),
                               (heads, heads, None))
                    channels = shard.fused_partitions((2048, 2048, 6144))
                    from ignition.preparation.persistent import persistent_cat

                    convolution = persistent_cat(loader.load_tensors((f"{attention_prefix}.conv1d.weight",) * 3,
                        extents=tuple(slice(*part) for part in channels), temporary=True))
                    module = tree.get_submodule(attention_prefix)
                    module.conv1d.weight = torch.nn.Parameter(convolution, requires_grad=False)
                    module.num_k_heads //= shard.world_size
                    module.num_v_heads //= shard.world_size
                    module.conv_dim //= shard.world_size
                if layer % 4 == 3:
                    attention = load_projections(attention_prefix)
                else:
                    attention = load_projections(attention_prefix, pack_ba=pack_gdn_ba)
                moe = QwenMoeWeights.load(loader, layer)
                module = tree.get_submodule(f"{prefix}.mlp")
                module.gate.weight = torch.nn.Parameter(moe.router, requires_grad=False)
                module.shared_expert_gate.weight = torch.nn.Parameter(moe.shared.gate, requires_grad=False)
                layers.append(DecoderLayerWeights(attention, moe))

            prefix = f"{TEXT_PREFIX}.layers.1.ple"
            parameters(tuple(f"{prefix}.{name}" for name in
                ("key_proj.weight", "value_proj.weight", "conv1d.weight", "norm_key.weight",
                 "norm_query.weight", "norm_conv.weight")))
            vision = VisionWeights.load(tree.model.visual, loader)
        torch.cuda.synchronize(device)
        hidden_size = int(tree.config.text_config.hidden_size)
        steering = None if steering_sidecar is None else SteeringSidecar.load(
            steering_sidecar, device, hidden_size=hidden_size
        )
        if steering is not None and len(layers) <= max(steering.layers):
            raise ValueError("steering sidecar names a layer outside the Qwen3.8 decoder")
        return cls(tree, tuple(layers), vision,
                   allocated_tensor_bytes(device) - before, shard, steering)


@dataclass(frozen=True)
class DecoderScratch:
    """Tensor examples used to declare and tune decoder operations."""

    embedding: torch.Tensor
    residual: torch.Tensor
    hidden: torch.Tensor
    sample_hidden: torch.Tensor
    logits: torch.Tensor
    hyperconnection: object
    gdn: object
    qsa: object
    ple: object
    moe: object
    local_logits: torch.Tensor | None = None

    @classmethod
    def allocate(cls, tokens: int, device, *, sample_rows: int = 4, world_size: int = 1,
                 hyperconnection_lowrank: int = 320):
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("decoder token capacity must be a positive integer")
        if type(sample_rows) is not int or sample_rows <= 0:
            raise ValueError("decoder sampling capacity must be positive")
        from .attention import QSAScratch
        from hyperflare_recipes.components.gated_delta import GDNScratch
        from .hyperconnection import HyperconnectionScratch
        from .moe import QwenMoeScratch
        from .ple import PLEScratch

        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)
        embedding, residual, hidden = zeros(tokens, 2560), zeros(tokens, 10240), zeros(tokens, 2560)
        sample_hidden, logits = zeros(sample_rows, 2560), zeros(sample_rows, 248320)
        local_logits = zeros(sample_rows, 248320 // world_size) if world_size > 1 else None
        block_input, block_output = zeros(tokens, 2560), zeros(tokens, 2560)
        projected = zeros(tokens, (hyperconnection_lowrank + 4 + 15) // 16 * 16)
        ple = PLEScratch.allocate(tokens, device)
        gdn = GDNScratch.allocate(tokens, device, world_size=world_size, output=block_output)
        qsa = QSAScratch.allocate(tokens, device, world_size=world_size, output=block_output)
        moe = QwenMoeScratch.allocate(tokens, device, intermediate=640 // world_size,
                                    output=block_output)
        hc = HyperconnectionScratch.allocate(tokens, device,
                                            projected=projected, block_input=block_input, lowrank=hyperconnection_lowrank)
        return cls(embedding, residual, hidden, sample_hidden, logits, hc, gdn, qsa, ple, moe, local_logits)

    def rows(self, tokens: int, sequences: int):
        if (type(tokens) is not int or type(sequences) is not int
                or not 0 < tokens <= self.embedding.shape[0]
                or not 1 <= sequences <= self.sample_hidden.shape[0]):
            raise ValueError("decoder view exceeds persistent scratch capacity")

        def rows(value):
            return type(value)(*(getattr(value, field)[:tokens] for field in value.__dataclass_fields__))

        return type(self)(self.embedding[:tokens], self.residual[:tokens], self.hidden[:tokens],
            self.sample_hidden[:sequences], self.logits[:sequences], self.hyperconnection.rows(tokens),
            self.gdn.rows(tokens), self.qsa.rows(tokens), rows(self.ple), self.moe.rows(tokens),
            None if self.local_logits is None else self.local_logits[:sequences])


# Minimum prefill chunk capacity for 2-microbatch DMA pipelining. Splitting 512
# routed experts into two halves doubles per-layer expert-weight reads, so
# overlapping copy-engine all-reduce latency requires chunks of at least 4096
# tokens.
_PIPELINED_PREFILL_MIN_TOKENS = 4096


@dataclass(frozen=True)
class _RowShardLayerOps:
    """Ordered asynchronous DMA collectives for one row-sharded prefill layer."""

    ag_att_0: object
    ag_att_1: object
    rs_att_0: object
    rs_att_1: object
    ag_ffn_0: object
    ag_ffn_1: object
    rs_mlp_0: object
    rs_mlp_1: object
    rs_att_1b: object = None
    att_pack_mode: str = "bf16"
    att_pack_cols: int = 2560
    ba_local_cols: int = 0
    ffn_pack_mode: str = "bf16_routes"

    def functional(self, *, session):
        for op in (
            self.ag_att_0,
            self.ag_att_1,
            self.rs_att_0,
            self.rs_att_1,
            self.rs_att_1b,
            self.ag_ffn_0,
            self.ag_ffn_1,
            self.rs_mlp_0,
            self.rs_mlp_1,
        ):
            if op is not None:
                op.functional(session=session)
        return self


def _is_dma_runtime(runtime) -> bool:
    if runtime is None:
        return False
    from b12x.comm import pcie

    return isinstance(runtime, pcie.DmaAllReduce)


def _non_none(*plans) -> tuple:
    return tuple(plan for plan in plans if plan is not None)


def _hc_plans(hc) -> tuple:
    return _non_none(*hc.plans.values(), hc.down.plan, getattr(hc.gate, "plan", None))


def _attention_plans(attention, *, is_qsa: bool) -> tuple:
    plans = []
    for proj in attention.projections.values():
        plans.append(proj.plan)
        plans.append(getattr(proj, "quantizer_plan", None))
    if is_qsa:
        plans.extend((attention.plan, attention.writer, getattr(attention.sharded, "select_plan", None)))
    else:
        plans.extend((
            getattr(attention, "conv_plan", None),
            getattr(attention, "recurrent_plan", None),
            getattr(getattr(attention, "chunked", None), "plan", None),
        ))
    return _non_none(*plans)


def _moe_compute_plans(moe) -> tuple:
    return _non_none(
        moe.experts.plan,
        getattr(moe.experts, "scale_plan", None),
        moe.shared.up_projection.plan,
        getattr(moe.shared.up_projection, "quantizer_plan", None),
        moe.shared.activation_plan,
        moe.shared.down_projection.plan,
        getattr(moe.shared.down_projection, "quantizer_plan", None),
    )


def _local_shared_plans(moe) -> tuple:
    local_shared = getattr(moe, "local_shared", None)
    if local_shared is None:
        return ()
    return _non_none(
        local_shared.up_projection.plan,
        getattr(local_shared.up_projection, "quantizer_plan", None),
        local_shared.activation_plan,
        local_shared.down_projection.plan,
        getattr(local_shared.down_projection, "quantizer_plan", None),
        local_shared.gate_projection.plan,
    )


def _moe_plans(moe) -> tuple:
    return _non_none(
        moe.router_projection.plan,
        moe.routing.plan,
        *_moe_compute_plans(moe),
        moe.shared.gate_projection.plan,
    )


def _split_prefill_metadata(gdn, qsa, half: int):
    """Derive half-chunk GDN and QSA metadata for [0, half) and [half, 2 * half) on device."""
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from .attention import QSAMetadata

    total = gdn.num_tokens
    has_seq = gdn.num_seqs > 0
    one_i32 = torch.ones_like(total)
    len_a = total.clamp(max=half)
    len_b = (total - half).clamp(min=0)
    active_a = (len_a > 0) & has_seq
    active_b = (len_b > 0) & has_seq
    # Build [0, len] with a pointwise select rather than cat so Inductor does not
    # alias len_a/len_b into cu_a/cu_b storage that dies after cu_a/cu_b is snapshotted.
    cu_mask = torch.arange(2, dtype=torch.int32, device=total.device) == 1
    cu_a = torch.where(cu_mask, len_a, 0)
    cu_b = torch.where(cu_mask, len_b, 0)
    conv_a = torch.where(active_a, gdn.convolution_slots, -1)
    conv_b = torch.where(active_b, gdn.convolution_slots, -1)
    fresh_b = torch.zeros_like(gdn.fresh)
    init_a = torch.where(active_a, gdn.initial_state_indices, 0)
    final_a = torch.where(active_a, gdn.final_state_indices, 0)
    init_b = torch.where(active_b, gdn.final_state_indices, 0)
    final_b = torch.where(active_b, gdn.final_state_indices, 0)
    gdn_a = DeltaMetadata(
        cu_a, conv_a, gdn.fresh, gdn.accepted_tokens, gdn.state_indices,
        init_a, final_a, gdn.checkpoint_state_indices, gdn.checkpoint_offsets,
        active_a.to(torch.int32), len_a,
    )
    gdn_b = DeltaMetadata(
        cu_b, conv_b, fresh_b, one_i32, gdn.state_indices,
        init_b, final_b, gdn.checkpoint_state_indices, gdn.checkpoint_offsets,
        active_b.to(torch.int32), len_b,
    )
    seq_len_a = torch.where(active_a, qsa.sequence_lengths - len_b, 0).to(torch.int32)
    seq_len_b = torch.where(active_b, qsa.sequence_lengths, 0).to(torch.int32)
    qsa_a = QSAMetadata(
        qsa.main_block_table, qsa.compressed_block_table,
        torch.where(active_a, qsa.raw_state_slot_ids, -1),
        qsa.request_ids[:half], qsa.query_positions[:half], qsa.rope_positions[:half],
        seq_len_a, cu_a, qsa.num_accepted_tokens, qsa.is_prefilling & active_a,
        qsa.slot_mapping[:half],
    )
    qsa_b = QSAMetadata(
        qsa.main_block_table, qsa.compressed_block_table,
        torch.where(active_b, qsa.raw_state_slot_ids, -1),
        qsa.request_ids[half:], qsa.query_positions[half:], qsa.rope_positions[half:],
        seq_len_b, cu_b, one_i32, qsa.is_prefilling & active_b,
        qsa.slot_mapping[half:],
    )
    return gdn_a, gdn_b, qsa_a, qsa_b


class PreparedDecoder:
    """Capture the canonical 48-layer residual composition with prepared operators.

    Weights, hybrid state, paged attention caches and all escaping tensors have
    explicit owners. Scratch and workspaces are shared across serialized layer
    calls and graph variants. Finalize scratch bindings before capture.
    Python executes this object
    only during preparation and capture.
    """

    def __init__(self, weights: ModelWeights, scratch: DecoderScratch, state,
                 qsa_states, rotary, ple_table, workspaces: ScratchArena,
                 completion, frame_index, submission_sequence,
                 *, session, name: str, progress=None,
                 layer_outputs: torch.Tensor | None = None, embedding_injection=None,
                 max_cache_pages: int | None = None,
                 residual_output: torch.Tensor | None = None, verification: bool = False,
                 gdn_records=None, gdn_in_place: bool = False, runtime=None, barrier_runtime=None, vocabulary_runtime=None,
                 result_runtime=None, qsa_gather_runtime=None, qsa_shard_mode: str | None = None,
                 coordinator=None, sampling_workspace=None, scoring=None, sample: bool = True,
                 lookahead_inputs=None, steering=None):
        from hyperflare_recipes.components import sm103
        from hyperflare_recipes.components.embedding import PreparedEmbedding
        from hyperflare_recipes.components.hyperconnection_overlap import (
            PreparedFusedGrAllReduceCombineNorm,
        )
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from hyperflare_recipes.components.recurrent import DeltaMetadata

        from .attention import PreparedAttention, QSAMetadata
        from hyperflare_recipes.components.gated_delta import PreparedGDN
        from .hyperconnection import PreparedHyperconnection
        from .moe import PreparedQwenMoe
        from .ple import PreparedPLE

        if not sample and (state.mode != "prefill" or verification or scoring is not None):
            raise ValueError("non-sampling decoders require unverified, unscored prefill state")
        self.sample = bool(sample)

        if verification and scratch.sample_hidden.shape == scratch.hidden.shape:
            scratch = replace(scratch, sample_hidden=scratch.hidden)
        self.weights, self.scratch, self.state = weights, scratch, state
        self.record_layout = None if gdn_records is None else (
            gdn_records.layers, gdn_records.delta.shape[1], gdn_records.keys.shape[2],
            gdn_records.delta.shape[2], gdn_records.delta.shape[3])
        self.verification = verification
        if residual_output is not None and (
                residual_output.shape != scratch.residual.shape
                or residual_output.dtype != torch.bfloat16
                or residual_output.device != scratch.residual.device):
            raise ValueError("target feedback requires persistent BF16 [tokens,10240] storage")
        self.residual_output = residual_output
        if layer_outputs is not None and (layer_outputs.shape != (48, state.tokens, 10240)
                or layer_outputs.dtype != torch.bfloat16 or layer_outputs.device != scratch.hidden.device):
            raise ValueError("layer trace requires BF16 [48,token_capacity,10240] on the model device")
        self.layer_outputs = layer_outputs
        self.context_capture, self.context_layers = None, ()
        self.embedding_injection = embedding_injection
        self.workspaces, self.ple_table, self.qsa_states = workspaces, ple_table, qsa_states
        language = weights.tree.model.language_model
        sharded_hc = language.layers[0].attn_hyper_connection.input_mix_weight_down.weight.shape[0] < 320
        half = state.tokens // 2
        shard = getattr(weights, "shard", None)
        row_sharded_qsa_fits = (
            qsa_shard_mode is None
            or (qsa_shard_mode == "row" and shard is not None and half % (32 * shard.world_size) == 0)
        )
        self.pipelined_prefill = (
            state.mode == "prefill"
            and state.rows == 1
            and getattr(state, "gdn_partitions", None) is None
            and gdn_records is None
            and not sharded_hc
            and isinstance(workspaces, ScratchArena)
            and workspaces.overlap
            and _is_dma_runtime(runtime)
            and state.tokens >= _PIPELINED_PREFILL_MIN_TOKENS
            and state.tokens % 2 == 0
            and row_sharded_qsa_fits
            and runtime.should_allreduce(scratch.hidden[:half])
        )
        self.half_tokens = half if self.pipelined_prefill else 0
        self.world_size = 1 if shard is None else shard.world_size
        self.row_shard_dma = False
        self._split_att_rs_1 = False
        self.shard_tokens = 0
        self.shard_rows_a = self.shard_rows_b = None
        self.row_shard_ops = []
        self._row_shard_ctx_gather_0 = self._row_shard_ctx_gather_1 = None
        self._row_shard_ctx_compact_reduce = None
        self._row_shard_final_res_gather_0 = self._row_shard_final_res_gather_1 = None
        self._row_shard_final_hidden_gather_0 = self._row_shard_final_hidden_gather_1 = None
        self._final_row_reduce = None
        self._final_row_runtime = barrier_runtime if barrier_runtime is not None else runtime
        self._row_shard_runtime = runtime
        self._final_row_coordinator = coordinator
        self._final_row_name = f"{name}.final_row_reduce"
        self._row_shard_name = name
        from .decoder_state import PreparedDecoderState

        self._single_row_final_mixer = (
            self.sample
            and scoring is None
            and isinstance(state, PreparedDecoderState)
            and state.mode == "prefill"
            and state.rows == 1
            and state.tokens > 1
        )
        self._single_row_residual = (
            scoring is None
            and isinstance(state, PreparedDecoderState)
            and state.mode == "prefill"
            and state.rows == 1
            and state.tokens > 1
            and not verification
            and residual_output is None
            and layer_outputs is None
        )
        ffn_pack_sh = ffn_pack_full = None
        if (
            self.pipelined_prefill
            and shard is not None
            and shard.world_size > 1
            and half % shard.world_size == 0
            and layer_outputs is None
            and len(language.layers) >= 2
            and getattr(workspaces, "auxiliary_stream", None) is not None
        ):
            from hyperflare_recipes.components.collectives import (
                PreparedChunkedGatherShards,
                PreparedGatherShards,
                PreparedReduceScatter,
            )
            from hyperflare_recipes.components.row_shard_pack import packed_bf16_route_columns

            candidate_shard = half // shard.world_size
            ffn_cols = packed_bf16_route_columns(2560, 10, include_shared_gate=True)
            dev = scratch.hidden.device
            cand_ffn_sh = torch.empty((candidate_shard, ffn_cols), dtype=torch.bfloat16, device=dev)
            cand_ffn_full = torch.empty((half, ffn_cols), dtype=torch.bfloat16, device=dev)
            if (
                PreparedReduceScatter.fits(runtime, scratch.hidden[:half], scratch.hidden[:candidate_shard])
                and PreparedGatherShards.fits(runtime, scratch.hidden[:candidate_shard], scratch.hidden[:half])
                and PreparedGatherShards.fits(runtime, cand_ffn_sh, cand_ffn_full)
                and PreparedChunkedGatherShards.fits(
                    runtime, scratch.residual[:candidate_shard], scratch.residual[:half]
                )
            ):
                self.row_shard_dma = True
                self.shard_tokens = candidate_shard
                self._split_att_rs_1 = (
                    candidate_shard >= 1024
                    and candidate_shard % 2 == 0
                    and PreparedReduceScatter.fits(
                        runtime,
                        scratch.hidden[:half // 2],
                        scratch.hidden[:candidate_shard // 2],
                    )
                )
                if scratch.hidden.is_cuda:
                    from hyperflare_recipes.components.row_shard_pack import warmup_bf16_routes_gate

                    warmup_bf16_routes_gate(
                        candidate_shard, half, hidden=2560, top_k=10, device=dev
                    )
                s0 = shard.rank * candidate_shard
                self.shard_rows_a = persistent_copy(
                    torch.arange(s0, s0 + candidate_shard, dtype=torch.int64, device=dev)
                )
                self.shard_rows_b = persistent_copy(
                    torch.arange(half + s0, half + s0 + candidate_shard, dtype=torch.int64, device=dev)
                )
                ba_local = 96 // self.world_size
                self.ba_col_offset_i32 = persistent_copy(
                    torch.tensor([shard.rank * (ba_local // 2)], dtype=torch.int32, device=dev)
                )
                ffn_pack_sh, ffn_pack_full = cand_ffn_sh, cand_ffn_full
                from hyperflare_recipes.components.row_shard_pack import (
                    packed_a4_route_columns,
                    packed_mxfp8_columns,
                )

                mxfp8_cols = packed_mxfp8_columns(2560)
                mxfp8_ba_cols = packed_mxfp8_columns(2560, extra_bf16_cols=96)
                a4_route_cols = packed_a4_route_columns(2560, 10)
                att_mxfp8_sh = torch.empty((candidate_shard, mxfp8_cols), dtype=torch.bfloat16, device=dev)
                att_mxfp8_full = torch.empty((half, mxfp8_cols), dtype=torch.bfloat16, device=dev)
                att_mxfp8_ba_sh = torch.empty((candidate_shard, mxfp8_ba_cols), dtype=torch.bfloat16, device=dev)
                att_mxfp8_ba_full = torch.empty((half, mxfp8_ba_cols), dtype=torch.bfloat16, device=dev)
                ffn_a4_sh = torch.empty((candidate_shard, a4_route_cols), dtype=torch.bfloat16, device=dev)
                ffn_a4_full = torch.empty((half, a4_route_cols), dtype=torch.bfloat16, device=dev)
                warmed_mxfp8_modes: set[str] = set()
                warmed_a4_pack = False
        if self.pipelined_prefill:
            layer_scratch = scratch.rows(half, state.rows)
            layer_gdn_meta = DeltaMetadata.allocate(state.rows, scratch.hidden.device)
            layer_qsa_meta = QSAMetadata.allocate(
                tokens=half, batch=state.rows,
                context=state.qsa.main_block_table.shape[1] * 64,
                device=scratch.hidden.device,
            )
        else:
            layer_scratch = scratch
            layer_gdn_meta = state.gdn
            layer_qsa_meta = state.qsa
        source = layer_scratch.hyperconnection.block_input
        self.steering = getattr(weights, "steering", None) if steering is None else steering
        self.embedding = PreparedEmbedding(language.embed_tokens.weight, state.ple.token_ids,
            scratch.embedding, num_rows=state.gdn.num_tokens, session=session, name=f"{name}.embedding")
        self.use_fused_gr_allreduce = (
            not self.pipelined_prefill
            and runtime is not None
            and PreparedFusedGrAllReduceCombineNorm.fits(
                runtime,
                state.tokens,
                2560,
                torch.float32,
                streams=4,
                device=scratch.residual.device,
            )
        )
        native_dense = bool(getattr(session, "native_dense_activations", False))
        input_encoded = None
        if (
            not sharded_hc
            and source.is_cuda
            and not sm103.is_sm103(source.device)
            and (native_dense or (self.row_shard_dma and source.shape[0] > 28))
        ):
            from b12x.quantization import mxfp8

            shapes = mxfp8.dense_rows_storage_shapes(source.shape[0], source.shape[1])
            bases = tuple(
                torch.zeros(shape, dtype=dtype, device=source.device)
                for shape, dtype in zip(shapes, (torch.float8_e4m3fn, torch.uint8, torch.uint8), strict=True)
            )
            bases[1].fill_(127)
            bases[2].fill_(127)
            input_encoded = mxfp8.dense_rows_from_bases(*bases)
        self.layers, self.reductions, self.pipelined_reductions, self.fused_reductions = [], [], [], []
        last_index = len(language.layers) - 1
        self.last_layer_cache_only = (
            not self.sample
            and not getattr(state, "maintain_draft_state", False)
            and residual_output is None
            and layer_outputs is None
            and last_index >= 0
            and last_index % 4 == 3
        )
        packed_gdn_scratch = None
        if (
            state.mode != "prefill"
            and hasattr(layer_scratch.gdn, "projected_qkvz")
            and layer_scratch.gdn.projected_qkvz.shape[0] < 256
            and getattr(state, "gdn_partitions", None) is None
            and any("in_proj_qkvzba" in lw.attention for lw in weights.layers)
        ):
            from hyperflare_recipes.components.gated_delta import GDNScratch

            packed_gdn_scratch = GDNScratch.allocate(
                layer_scratch.gdn.projected_qkvz.shape[0],
                scratch.hidden.device,
                world_size=self.world_size,
                output=layer_scratch.gdn.output,
                pack_ba=True,
            )
        for index, (module, layer_weights) in enumerate(zip(language.layers, weights.layers, strict=True)):
            prefix = f"{name}.layer{index}"
            layer_row_shard = self.row_shard_dma and index >= 1
            will_pack_att_mxfp8 = False
            if layer_row_shard and not sharded_hc and input_encoded is not None:
                from b12x.gemm.blockscaled import MXFP8LinearWeight

                att_w = layer_weights.attention
                if index % 4 == 3:
                    will_pack_att_mxfp8 = all(
                        isinstance(att_w.get(k), MXFP8LinearWeight)
                        for k in ("qkv_proj", "indexer.index_qk_proj")
                    )
                else:
                    qkvz_mxfp8 = (
                        isinstance(att_w.get("in_proj_qkvzba"), MXFP8LinearWeight)
                        or isinstance(att_w.get("in_proj_qkvz"), MXFP8LinearWeight)
                        or (
                            isinstance(att_w.get("in_proj_qkv"), MXFP8LinearWeight)
                            and isinstance(att_w.get("in_proj_z"), MXFP8LinearWeight)
                        )
                    )
                    ba_ok = (
                        isinstance(att_w.get("in_proj_qkvzba"), MXFP8LinearWeight)
                        or isinstance(att_w.get("in_proj_ba"), MXFP8LinearWeight)
                        or (
                            isinstance(att_w.get("in_proj_ba_replicated"), torch.Tensor)
                            and att_w["in_proj_ba_replicated"].dtype == torch.bfloat16
                            and att_w["in_proj_ba_replicated"].shape == (96, 2560)
                        )
                    )
                    will_pack_att_mxfp8 = qkvz_mxfp8 and ba_ok
            layer_input_encoded = (
                input_encoded
                if ((layer_row_shard and will_pack_att_mxfp8) or (not layer_row_shard and native_dense))
                else None
            )
            is_last_cache_only = self.last_layer_cache_only and index == last_index
            if index % 4 == 3:
                attention = PreparedAttention(module.self_attn, layer_weights.attention, source,
                    layer_scratch.qsa, qsa_states[index], layer_qsa_meta, rotary, session=session, name=f"{prefix}.qsa",
                    workspace=workspaces, projection_workspace=workspaces,
                    max_cache_pages=max_cache_pages, draft_tokens=state.pool.layout.speculative_tokens,
                    cache_only=is_last_cache_only,
                    shard=shard, qsa_gather_runtime=qsa_gather_runtime,
                    qsa_shard_mode=qsa_shard_mode, coordinator=coordinator,
                    input_encoded=layer_input_encoded)
            else:
                gdn_scratch = (
                    packed_gdn_scratch
                    if packed_gdn_scratch is not None and "in_proj_qkvzba" in layer_weights.attention
                    else layer_scratch.gdn
                )
                attention = PreparedGDN(module.linear_attn, layer_weights.attention, source,
                    gdn_scratch, state.pool.gdn[index], layer_gdn_meta, mode=state.mode,
                    session=session, name=f"{prefix}.gdn", checkpoint_export=False,
                    workspace=workspaces, projection_workspace=workspaces,
                    records=None if gdn_records is None else gdn_records[index], in_place=gdn_in_place,
                    partitions=getattr(state, "gdn_partitions", None),
                    input_encoded=layer_input_encoded,
                    ba_shard_tokens=self.shard_tokens if layer_row_shard else None)
            hc_scratch = (
                layer_scratch.hyperconnection.rows(self.shard_tokens)
                if layer_row_shard else layer_scratch.hyperconnection
            )
            hc_res = layer_scratch.residual[:self.shard_tokens] if layer_row_shard else layer_scratch.residual
            att_pack_mode = "bf16"
            att_pack_cols = 2560
            att_emit_bf16 = True
            if layer_row_shard and not sharded_hc:
                if getattr(attention, "all_inputs_encoded", False):
                    att_pack_mode = "mxfp8"
                    att_pack_cols = mxfp8_cols
                    att_emit_bf16 = False
                elif getattr(attention, "accepts_input_encoded", False) and getattr(attention, "has_ba_shard", False):
                    att_pack_mode = "mxfp8_ba"
                    att_pack_cols = mxfp8_ba_cols
                    att_emit_bf16 = True
            if layer_row_shard and att_pack_mode == "bf16" and getattr(attention, "accepts_input_encoded", False):
                raise RuntimeError(
                    f"{prefix}: row-sharded attention prepared with preencoded MXFP8 inputs without MXFP8 pack mode"
                )
            attn_hc = PreparedHyperconnection(module.attn_hyper_connection, hc_scratch,
                priming_state=hc_res, session=session, name=f"{prefix}.attn_hc",
                runtime=runtime, coordinator=coordinator,
                emit_mxfp8=(
                    (att_pack_mode != "bf16")
                    if layer_row_shard
                    else getattr(attention, "accepts_input_encoded", False)
                ),
                down_consumer_pdl=bool(self.use_fused_gr_allreduce and index >= 2),
                mxfp8_pack_bf16_cols=att_pack_cols if att_pack_mode != "bf16" else 0,
                emit_bf16_with_mxfp8=att_emit_bf16)
            if is_last_cache_only:
                mlp_hc = None
                moe = None
            else:
                moe = PreparedQwenMoe(source, layer_weights.moe, session=session, name=f"{prefix}.moe",
                    scratch=layer_scratch.moe, workspace=workspaces,
                    projection_workspace=workspaces, prefill=state.mode == "prefill",
                    input_encoded=input_encoded if (not layer_row_shard and native_dense) else None,
                    router_tokens=self.shard_tokens if layer_row_shard else None,
                    reserve_sms=4 if self.pipelined_prefill else 0)
                mlp_hc = PreparedHyperconnection(module.mlp_hyper_connection, hc_scratch,
                    priming_state=hc_res, session=session, name=f"{prefix}.mlp_hc",
                    runtime=runtime, coordinator=coordinator,
                    emit_mxfp8=(not layer_row_shard and getattr(moe, "accepts_input_encoded", False)),
                    down_consumer_pdl=bool(self.use_fused_gr_allreduce))
            self.layers.append((attn_hc, attention, mlp_hc, moe))
            if layer_row_shard:
                from hyperflare_recipes.components.collectives import (
                    ConcurrentGatherShards,
                    ConcurrentReduceScatter,
                    PreparedGatherShards,
                    PreparedReduceScatter,
                )

                if att_pack_mode != "bf16" and att_pack_mode not in warmed_mxfp8_modes and scratch.hidden.is_cuda:
                    from hyperflare_recipes.components.row_shard_pack import warmup_mxfp8_pack

                    warmup_mxfp8_pack(
                        self.shard_tokens,
                        half,
                        hidden=2560,
                        extra_bf16_cols=96 if att_pack_mode == "mxfp8_ba" else 0,
                        extra_slice_cols=getattr(attention, "ba_local_width", 0) if att_pack_mode == "mxfp8_ba" else 0,
                        device=scratch.hidden.device,
                    )
                    warmed_mxfp8_modes.add(att_pack_mode)

                attn_hc_plans = _hc_plans(attn_hc)
                ba_shard_plan = getattr(getattr(attention, "ba_shard_projection", None), "plan", None)
                if ba_shard_plan is not None:
                    attn_hc_plans = attn_hc_plans + (ba_shard_plan,)
                attn_plans = _attention_plans(attention, is_qsa=index % 4 == 3)
                ag_att_0_parallel = (
                    attn_hc_plans if index == 1 else _moe_compute_plans(self.layers[index - 1][3])
                )
                if att_pack_mode == "mxfp8":
                    ag_att_sh, ag_att_full = att_mxfp8_sh, att_mxfp8_full
                elif att_pack_mode == "mxfp8_ba":
                    ag_att_sh, ag_att_full = att_mxfp8_ba_sh, att_mxfp8_ba_full
                else:
                    ag_att_sh, ag_att_full = hc_scratch.block_input, layer_scratch.hidden
                ag_att_0 = PreparedGatherShards(ag_att_sh, ag_att_full,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_gather.0")
                ag_att_1 = PreparedGatherShards(ag_att_sh, ag_att_full,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_gather.1")
                ba_local_cols = getattr(attention, "ba_local_width", 0) if att_pack_mode == "mxfp8_ba" else 0
                if is_last_cache_only:
                    self.row_shard_ops.append(_RowShardLayerOps(
                        ag_att_0=ConcurrentGatherShards(ag_att_0, workspace=workspaces, session=session,
                            parallel_plans=ag_att_0_parallel),
                        ag_att_1=ConcurrentGatherShards(ag_att_1, workspace=workspaces, session=session,
                            parallel_plans=attn_plans),
                        rs_att_0=None,
                        rs_att_1=None,
                        ag_ffn_0=None,
                        ag_ffn_1=None,
                        rs_mlp_0=None,
                        rs_mlp_1=None,
                        rs_att_1b=None,
                        att_pack_mode=att_pack_mode,
                        att_pack_cols=att_pack_cols,
                        ba_local_cols=ba_local_cols,
                    ))
                else:
                    mlp_hc_plans = _hc_plans(mlp_hc)
                    moe_compute_plans = _moe_compute_plans(moe)
                    local_shared_plans = _local_shared_plans(moe)
                    ffn_pack_mode = (
                        "a4_routes" if getattr(moe, "supports_row_shard_a4", False) else "bf16_routes"
                    )
                    if ffn_pack_mode == "a4_routes" and not warmed_a4_pack and scratch.hidden.is_cuda:
                        from hyperflare_recipes.components.row_shard_pack import warmup_a4_route_pack

                        warmup_a4_route_pack(
                            self.shard_tokens, half, hidden=2560, top_k=10, device=scratch.hidden.device
                        )
                        warmed_a4_pack = True
                    shared_gate_plan = getattr(getattr(getattr(moe, "shared", None), "gate_projection", None), "plan", None)
                    shard_prep_plans = mlp_hc_plans + _non_none(moe.router_projection.plan, moe.routing.plan, shared_gate_plan)
                    sh_hidden = layer_scratch.hidden[:self.shard_tokens]
                    rs_att_0 = PreparedReduceScatter(attention.scratch.output, sh_hidden,
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_scatter.0")
                    if self._split_att_rs_1:
                        half_in = half // 2
                        half_st = self.shard_tokens // 2
                        rs_att_1 = PreparedReduceScatter(attention.scratch.output[:half_in], sh_hidden[:half_st],
                            runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_scatter.1a")
                        rs_att_1b = PreparedReduceScatter(attention.scratch.output[:half_in], sh_hidden[:half_st],
                            runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_scatter.1b")
                        cr_att_1 = ConcurrentReduceScatter(rs_att_1, workspace=workspaces, session=session,
                            parallel_plans=moe_compute_plans)
                        cr_att_1b = ConcurrentReduceScatter(rs_att_1b, workspace=workspaces, session=session,
                            parallel_plans=moe_compute_plans)
                    else:
                        rs_att_1 = PreparedReduceScatter(attention.scratch.output, sh_hidden,
                            runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_scatter.1")
                        cr_att_1 = ConcurrentReduceScatter(rs_att_1, workspace=workspaces, session=session,
                            parallel_plans=moe_compute_plans)
                        cr_att_1b = None
                    ag_ffn_sh, ag_ffn_full = (
                        (ffn_a4_sh, ffn_a4_full) if ffn_pack_mode == "a4_routes" else (ffn_pack_sh, ffn_pack_full)
                    )
                    ag_ffn_0 = PreparedGatherShards(ag_ffn_sh, ag_ffn_full,
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.moe_gather.0")
                    ag_ffn_1 = PreparedGatherShards(ag_ffn_sh, ag_ffn_full,
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.moe_gather.1")
                    rs_mlp_0 = PreparedReduceScatter(moe.output, sh_hidden,
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.moe_scatter.0")
                    rs_mlp_1 = PreparedReduceScatter(moe.output, sh_hidden,
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.moe_scatter.1")
                    self.row_shard_ops.append(_RowShardLayerOps(
                        ag_att_0=ConcurrentGatherShards(ag_att_0, workspace=workspaces, session=session,
                            parallel_plans=ag_att_0_parallel),
                        ag_att_1=ConcurrentGatherShards(ag_att_1, workspace=workspaces, session=session,
                            parallel_plans=attn_plans),
                        rs_att_0=ConcurrentReduceScatter(rs_att_0, workspace=workspaces, session=session,
                            parallel_plans=attn_plans),
                        rs_att_1=cr_att_1,
                        ag_ffn_0=ConcurrentGatherShards(ag_ffn_0, workspace=workspaces, session=session,
                            parallel_plans=attn_plans + local_shared_plans),
                        ag_ffn_1=ConcurrentGatherShards(ag_ffn_1, workspace=workspaces, session=session,
                            parallel_plans=mlp_hc_plans + local_shared_plans),
                        rs_mlp_0=ConcurrentReduceScatter(rs_mlp_0, workspace=workspaces, session=session,
                            parallel_plans=shard_prep_plans),
                        rs_mlp_1=ConcurrentReduceScatter(rs_mlp_1, workspace=workspaces, session=session,
                            parallel_plans=mlp_hc_plans),
                        rs_att_1b=cr_att_1b,
                        att_pack_mode=att_pack_mode,
                        att_pack_cols=att_pack_cols,
                        ba_local_cols=ba_local_cols,
                        ffn_pack_mode=ffn_pack_mode,
                    ))
            elif self.pipelined_prefill:
                if is_last_cache_only:
                    self.pipelined_reductions.append((None, None, None, None))
                else:
                    from hyperflare_recipes.components.collectives import ConcurrentAllReduce, PreparedAllReduce

                    att_reduce_0 = PreparedAllReduce(attention.scratch.output, layer_scratch.hidden,
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_reduce.0")
                    att_reduce_1 = PreparedAllReduce(attention.scratch.output, layer_scratch.hidden,
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_reduce.1")
                    mlp_reduce_0 = PreparedAllReduce(moe.output, layer_scratch.hidden,
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.moe_reduce.0")
                    mlp_reduce_1 = PreparedAllReduce(moe.output, layer_scratch.hidden,
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.moe_reduce.1")
                    attn_plans = _hc_plans(attn_hc) + _attention_plans(attention, is_qsa=index % 4 == 3)
                    moe_plans = _hc_plans(mlp_hc) + _moe_plans(moe)
                    self.pipelined_reductions.append((
                        ConcurrentAllReduce(att_reduce_0, workspace=workspaces, session=session,
                            parallel_plans=attn_plans),
                        ConcurrentAllReduce(att_reduce_1, workspace=workspaces, session=session,
                            parallel_plans=moe_plans),
                        ConcurrentAllReduce(mlp_reduce_0, workspace=workspaces, session=session,
                            parallel_plans=moe_plans),
                        ConcurrentAllReduce(mlp_reduce_1, workspace=workspaces, session=session,
                            parallel_plans=_hc_plans(mlp_hc)),
                    ))
                if self.row_shard_dma:
                    self.row_shard_ops.append(None)
            elif runtime is not None and not self.use_fused_gr_allreduce:
                if is_last_cache_only:
                    self.reductions.append((None, None))
                else:
                    from hyperflare_recipes.components.collectives import PreparedAllReduce

                    self.reductions.append((
                        PreparedAllReduce(attention.scratch.output, scratch.hidden,
                            runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_reduce"),
                        PreparedAllReduce(moe.output, scratch.hidden,
                            runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.moe_reduce",
                            has_addend=getattr(moe, "can_split_output", False)),
                    ))
            if progress is not None:
                progress(f"prepared {name} layer {index + 1}/48")
        input_encoded = None
        module = language.layers[1].ple
        self.ple = PreparedPLE(module,
            {key: getattr(module, key).weight for key in ("key_proj", "value_proj")},
            scratch.residual, scratch.ple, state.pool.ple_convolution, state.ple, ple_table,
            mode=state.mode, session=session, name=f"{name}.ple", workspace=workspaces,
            partitions=getattr(state, "ple_partitions", None),
            runtime=runtime if barrier_runtime is None else barrier_runtime, coordinator=coordinator,
            lookahead_inputs=lookahead_inputs if state.mode == "prefill" else None)
        if not self.row_shard_dma and not self.pipelined_prefill and len(self.layers) > 1:
            layer1_hc = self.layers[1][0]
            if hasattr(self.ple, "prepare_residual_norm") and hasattr(layer1_hc, "norm_gain"):
                self.ple.prepare_residual_norm(layer1_hc.norm_gain, eps=layer1_hc.eps)
        emit_final_mlp_norm = self.sample and not self._single_row_final_mixer
        if self.sample:
            if self._single_row_final_mixer:
                final_hc_scratch = replace(scratch.hyperconnection.rows(1), block_input=scratch.hidden[:1])
                final_priming_res = scratch.residual[:1]
                final_runtime = self._final_row_runtime
            elif self.row_shard_dma:
                final_hc_scratch = replace(
                    layer_scratch.hyperconnection.rows(self.shard_tokens),
                    block_input=layer_scratch.hidden[:self.shard_tokens],
                )
                final_priming_res = layer_scratch.residual[:self.shard_tokens]
                final_runtime = runtime
            else:
                final_hc_scratch = replace(scratch.hyperconnection, block_input=scratch.hidden)
                final_priming_res = scratch.residual
                final_runtime = runtime
            self.final_mixer = PreparedHyperconnection(
                language.hyper_connection_mixer, final_hc_scratch, priming_state=final_priming_res,
                session=session, name=f"{name}.final_mixer", runtime=final_runtime, coordinator=coordinator,
                down_consumer_pdl=bool(self.use_fused_gr_allreduce and emit_final_mlp_norm),
            )
        else:
            self.final_mixer = None
        if self.use_fused_gr_allreduce:
            allow_pdl = int(layer_scratch.residual.shape[0]) <= 32
            for index, (attn_hc, _, mlp_hc, moe) in enumerate(self.layers):
                if mlp_hc is None:
                    self.fused_reductions.append((None, None))
                    continue
                layer_steering = None if self.steering is None else self.steering.layers.get(index)
                has_layer_steering = layer_steering is not None and layer_steering.strength > 0.0
                attn_fused = PreparedFusedGrAllReduceCombineNorm(
                    layer_scratch.residual,
                    runtime=runtime,
                    session=session,
                    hidden=2560,
                    streams=4,
                    norm_weight=mlp_hc.norm_gain,
                    norm_eps=mlp_hc.eps,
                    zero_centered=False,
                    emit_norm=True,
                    has_addend=False,
                    steering_basis=layer_steering.basis if has_layer_steering else None,
                    steering_strength=layer_steering.strength if has_layer_steering else 0.0,
                    release_dependents=allow_pdl,
                )
                emit_mlp_norm = index != 0 and (emit_final_mlp_norm or index + 1 < len(self.layers))
                following = (
                    (self.layers[index + 1][0] if index + 1 < len(self.layers) else self.final_mixer)
                    if emit_mlp_norm else None
                )
                mlp_fused = PreparedFusedGrAllReduceCombineNorm(
                    layer_scratch.residual,
                    runtime=runtime,
                    session=session,
                    hidden=2560,
                    streams=4,
                    norm_weight=None if following is None else following.norm_gain,
                    norm_eps=1e-6 if following is None else following.eps,
                    zero_centered=False,
                    emit_norm=emit_mlp_norm,
                    has_addend=getattr(moe, "can_split_output", False),
                    release_dependents=(allow_pdl and emit_mlp_norm),
                )
                self.fused_reductions.append((attn_fused, mlp_fused))
        else:
            for index, (attn_hc, _, mlp_hc, _) in enumerate(self.layers):
                if mlp_hc is None:
                    continue
                priming_res = (
                    layer_scratch.residual[:self.shard_tokens]
                    if (self.row_shard_dma and index >= 1) else layer_scratch.residual
                )
                attn_hc.prepare_combine_norm(mlp_hc, priming_state=priming_res,
                    session=session, name=f"{name}.layer{index}.attn_combine_norm")
                if index != 0 and (emit_final_mlp_norm or index + 1 < len(self.layers)):
                    following = self.layers[index + 1][0] if index + 1 < len(self.layers) else self.final_mixer
                    mlp_hc.prepare_combine_norm(following, priming_state=priming_res,
                        session=session, name=f"{name}.layer{index}.mlp_combine_norm")
        if self.row_shard_dma:
            from hyperflare_recipes.components.collectives import (
                PreparedChunkedGatherShards,
                PreparedGatherShards,
            )

            # Register Layer 0 combine_norm overlap for full-half AllReduce.
            cr_att_0, cr_att_1, cr_mlp_0, _ = self.pipelined_reductions[0]
            attn_cn_0 = self.layers[0][0].plans["combine_norm"]
            workspaces.register_parallel(cr_att_1.reduce.plan, attn_cn_0)
            workspaces.register_parallel(cr_mlp_0.reduce.plan, attn_cn_0)

            sh_hidden = layer_scratch.hidden[:self.shard_tokens]
            self._row_shard_ctx_gather_0 = PreparedGatherShards(sh_hidden, layer_scratch.hidden,
                runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.ctx_gather.0")
            self._row_shard_ctx_gather_1 = PreparedGatherShards(sh_hidden, layer_scratch.hidden,
                runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.ctx_gather.1")
            if not self.last_layer_cache_only and not self._single_row_residual:
                self._row_shard_final_res_gather_0 = PreparedChunkedGatherShards(
                    layer_scratch.residual[:self.shard_tokens], layer_scratch.residual,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.final_res_gather.0")
                self._row_shard_final_res_gather_1 = PreparedChunkedGatherShards(
                    layer_scratch.residual[:self.shard_tokens], layer_scratch.residual,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.final_res_gather.1")
            if self.sample and not self._single_row_final_mixer:
                self._row_shard_final_hidden_gather_0 = PreparedGatherShards(
                    sh_hidden, layer_scratch.hidden,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.final_hidden_gather.0")
                self._row_shard_final_hidden_gather_1 = PreparedGatherShards(
                    sh_hidden, layer_scratch.hidden,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.final_hidden_gather.1")

            for index in range(1, len(self.layers)):
                attn_hc, _, mlp_hc, _ = self.layers[index]
                ops = self.row_shard_ops[index]
                if mlp_hc is not None:
                    attn_cn = attn_hc.plans["combine_norm"]
                    workspaces.register_parallel(ops.ag_ffn_0.gather.plan, attn_cn)
                    workspaces.register_parallel(ops.rs_mlp_0.reduce.plan, attn_cn)
                    if "combine_norm" in mlp_hc.plans:
                        mlp_cn = mlp_hc.plans["combine_norm"]
                        workspaces.register_parallel(ops.ag_ffn_1.gather.plan, mlp_cn)
                        workspaces.register_parallel(ops.rs_mlp_1.reduce.plan, mlp_cn)
                    if index + 1 < len(self.layers):
                        next_attn_hc, next_attn, _, _ = self.layers[index + 1]
                        for plan in _hc_plans(next_attn_hc):
                            workspaces.register_parallel(ops.ag_ffn_1.gather.plan, plan)
                        for plan in _attention_plans(next_attn, is_qsa=(index + 1) % 4 == 3):
                            workspaces.register_parallel(ops.rs_mlp_1.reduce.plan, plan)
                    elif self.final_mixer is not None and not self._single_row_final_mixer:
                        for plan in _hc_plans(self.final_mixer):
                            workspaces.register_parallel(ops.ag_ffn_1.gather.plan, plan)
                            workspaces.register_parallel(ops.rs_mlp_1.reduce.plan, plan)
        elif self.pipelined_prefill:
            for index, (attn_hc, attention, mlp_hc, _) in enumerate(self.layers):
                cr_att_0, cr_att_1, cr_mlp_0, cr_mlp_1 = self.pipelined_reductions[index]
                if mlp_hc is not None:
                    attn_cn = attn_hc.plans["combine_norm"]
                    workspaces.register_parallel(cr_att_1.reduce.plan, attn_cn)
                    workspaces.register_parallel(cr_mlp_0.reduce.plan, attn_cn)
                    if index > 0 and "combine_norm" in mlp_hc.plans:
                        workspaces.register_parallel(cr_mlp_1.reduce.plan, mlp_hc.plans["combine_norm"])
                if index >= 2:
                    prev_cr_mlp_1 = self.pipelined_reductions[index - 1][3]
                    prev_mlp_cn = self.layers[index - 1][2].plans["combine_norm"]
                    if cr_att_0 is not None:
                        workspaces.register_parallel(cr_att_0.reduce.plan, prev_mlp_cn)
                    for plan in _hc_plans(attn_hc) + _attention_plans(attention, is_qsa=index % 4 == 3):
                        workspaces.register_parallel(prev_cr_mlp_1.reduce.plan, plan)
        if self.sample:
            state.prepare_hidden(
                scratch.hidden[:1] if self._single_row_final_mixer else scratch.hidden,
                scratch.sample_hidden,
                **({"single_row": True} if self._single_row_final_mixer else {}),
            )
        else:
            state.prepare_rope_delta()
        state.prepare_residual(
            scratch.residual[:1] if self._single_row_residual else scratch.residual,
            **({"single_row": True} if self._single_row_residual else {}),
        )
        if not self.sample:
            self.lm_head = None
        elif vocabulary_runtime is None:
            self.lm_head = UnquantizedProjection(scratch.sample_hidden, weights.tree.lm_head.weight,
                scratch.logits, session=session, name=f"{name}.lm_head")
        else:
            from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

            self.lm_head = PreparedVocabularyProjection(scratch.sample_hidden, weights.tree.lm_head.weight,
                scratch.local_logits, scratch.logits, runtime=vocabulary_runtime, session=session,
                coordinator=coordinator, name=f"{name}.lm_head")
        self.scoring = None if scoring is None else scoring.prepare(scratch.hidden, weights.tree.lm_head.weight,
            vocabulary=248320, session=session, coordinator=coordinator, name=name + ".prompt")
        self.sampler = None
        self.completion_recorder = None
        if not verification:
            state, inputs = self.state, self.state.inputs
            if self.sample:
                from ignition.components.sampling import PreparedSampling

                self.sampler = PreparedSampling(self.scratch.logits, state.requests,
                    inputs.row_slot_ids[:state.rows], inputs.row_generations[:state.rows],
                    inputs.live_rows, completion, frame_index, submission_sequence,
                    sample_enabled=inputs.sample_enabled[:state.rows], workspace=sampling_workspace)
                self.sampler.prepare()
                from hyperflare_recipes.components.collectives import prepare_sampling_broadcast

                prepare_sampling_broadcast(self.sampler, runtime=vocabulary_runtime if result_runtime is None else result_runtime,
                    session=session,
                    coordinator=coordinator, name=name + ".sampling")
            else:
                from ignition.components.sampling import PreparedCompletion

                self.completion_recorder = PreparedCompletion(state.requests,
                    inputs.row_slot_ids[:state.rows], inputs.row_generations[:state.rows],
                    inputs.live_rows, completion, frame_index, submission_sequence)
                self.completion_recorder.prepare()

    def capture_context(self, metadata, draft_config, *, compact_prefill=False):
        from hyperflare_recipes.components.dflash2 import PreparedContextCapture

        if getattr(self, "last_layer_cache_only", False) and (len(self.layers) - 1) in draft_config.target_layers:
            raise ValueError("cache-only final layer cannot be a draft context tap")
        self.context_layers = draft_config.target_layers
        for layer_index in self.context_layers:
            if layer_index < len(self.fused_reductions):
                mlp_fused = self.fused_reductions[layer_index][1]
                if mlp_fused is not None:
                    mlp_fused.release_dependents = False
        self.context_capture = PreparedContextCapture(metadata,
            2560 * len(self.context_layers), draft_config.attention.window,
            compact_prefill=compact_prefill)
        self.auxiliary = torch.empty(self.context_capture.shape, dtype=torch.bfloat16,
                                     device=self.context_capture.device)

    def _capture_context_layer(self, capture, layer_index: int, residual: torch.Tensor) -> None:
        column = self.context_layers.index(layer_index) * 2560
        if hasattr(self.context_capture, "write_selected"):
            _, indices, _ = capture
            selected = residual if indices is None else residual[indices]
            features = selected.view(-1, 4, 2560).mean(dim=1)
            self.context_capture.write_selected(capture, features, column)
        else:
            features = residual.view(-1, 4, 2560).mean(dim=1)
            self.context_capture(capture, features, column)

    def functional(self, *, session):
        if getattr(self, "_functional_requested", False):
            return self
        self._functional_requested = True
        self.embedding.functional(session=session, dynamic_inputs=True)
        for index, (attn_hc, attention, mlp_hc, moe) in enumerate(self.layers):
            attn_hc.functional(session=session)
            if index % 4 != 3:
                attention.functional(session=session, dynamic_metadata=True)
            else:
                attention.functional(session=session)
            if mlp_hc is not None:
                mlp_hc.functional(session=session)
            if moe is not None:
                moe.functional(session=session)
        for pair in self.reductions:
            for reduction in pair:
                if reduction is not None:
                    reduction.functional(session=session)
        for group in self.pipelined_reductions:
            for reduction in group:
                if reduction is not None:
                    reduction.functional(session=session)
        for pair in self.fused_reductions:
            for reduction in pair:
                if reduction is not None:
                    reduction.functional(session=session)
        for ops in self.row_shard_ops:
            if ops is not None:
                ops.functional(session=session)
        for op in (
            self._row_shard_ctx_gather_0,
            self._row_shard_ctx_gather_1,
            self._row_shard_final_res_gather_0,
            self._row_shard_final_res_gather_1,
            self._row_shard_final_hidden_gather_0,
            self._row_shard_final_hidden_gather_1,
        ):
            if op is not None:
                op.functional(session=session)
        # Defer final residual collective decision until functional() so classic MTP
        # attaching residual_output after __init__ reverts cleanly to full residual
        # gather without leaving an orphaned collective plan.
        if (
            self.row_shard_dma
            and self.residual_output is not None
            and self._row_shard_final_res_gather_0 is None
            and not self.last_layer_cache_only
        ):
            from hyperflare_recipes.components.collectives import PreparedChunkedGatherShards

            self._single_row_residual = False
            self.state.prepare_residual(self.scratch.residual, single_row=False)
            half_res = self.scratch.residual[:self.half_tokens]
            sh_res = half_res[:self.shard_tokens]
            self._row_shard_final_res_gather_0 = PreparedChunkedGatherShards(
                sh_res, half_res,
                runtime=self._row_shard_runtime, session=session,
                coordinator=self._final_row_coordinator,
                name=f"{self._row_shard_name}.final_res_gather.0",
            ).functional(session=session)
            self._row_shard_final_res_gather_1 = PreparedChunkedGatherShards(
                sh_res, half_res,
                runtime=self._row_shard_runtime, session=session,
                coordinator=self._final_row_coordinator,
                name=f"{self._row_shard_name}.final_res_gather.1",
            ).functional(session=session)
        elif (
            self.row_shard_dma
            and self._row_shard_final_res_gather_0 is None
            and (self._single_row_final_mixer or self._single_row_residual)
            and self.residual_output is None
            and self._final_row_reduce is None
            and self._final_row_runtime is not None
        ):
            from hyperflare_recipes.components.collectives import PreparedAllReduce

            row_in = self.scratch.residual[:1]
            row_out = torch.empty_like(row_in)
            self._final_row_reduce = PreparedAllReduce(
                row_in, row_out, runtime=self._final_row_runtime,
                session=session, coordinator=self._final_row_coordinator,
                name=self._final_row_name,
            ).functional(session=session)
        if (
            self.row_shard_dma
            and self.context_capture is not None
            and self.context_capture.compact
            and self._row_shard_ctx_compact_reduce is None
            and self._row_shard_runtime is not None
        ):
            from hyperflare_recipes.components.collectives import PreparedAllReduce

            ctx_rows = int(self.context_capture.shape[0])
            ctx_in = torch.empty(
                (ctx_rows, 2560), dtype=torch.bfloat16, device=self.scratch.hidden.device
            )
            ctx_out = torch.empty_like(ctx_in)
            self._row_shard_ctx_compact_reduce = PreparedAllReduce(
                ctx_in, ctx_out, runtime=self._row_shard_runtime,
                session=session, coordinator=self._final_row_coordinator,
                name=f"{self._row_shard_name}.ctx_compact_reduce",
            ).functional(session=session)
        self.ple.functional(session=session)
        if self.final_mixer is not None:
            self.final_mixer.functional(session=session)
        if self.lm_head is not None:
            self.lm_head.functional(session=session)
        if self.sampler is not None:
            self.sampler.functional(session=session)
        if self.context_capture is not None:
            self.context_capture = self.context_capture.functional()
        if self.embedding_injection is not None:
            self.embedding_injection.functional()
        return self

    def release_outputs(self):
        self.state.functional()
        self.scratch = self.residual_output = None
        self.auxiliary = None

    def _run_pipelined(self, runtime, residual, capture, *, steering=None, token_scale=None):
        if steering is None:
            steering = getattr(self, "steering", None)
        if steering is None:
            steering = getattr(getattr(self, "weights", None), "steering", None)
        h = self.half_tokens
        gdn_a, gdn_b, qsa_a, qsa_b = _split_prefill_metadata(runtime.gdn, runtime.qsa, h)
        res_a, res_b = residual[:h], residual[h:]
        norm_a = norm_b = None
        normalized = None
        pending_prev = None
        last_layer = len(self.layers) - 1
        for index, (attn_hc, attention, mlp_hc, moe) in enumerate(self.layers):
            cr_att_0, cr_att_1, cr_mlp_0, cr_mlp_1 = self.pipelined_reductions[index]
            is_qsa = index % 4 == 3
            has_row_gather = is_qsa and attention.sharded is not None and attention.sharded.mode == "row"
            if index == 1:
                if hasattr(self.ple, "add_to_residual"):
                    residual, _ = self.ple.add_to_residual(residual, runtime.ple, getattr(runtime, "ple_partitions", None))
                else:
                    residual.add_(self.ple(residual, runtime.ple, getattr(runtime, "ple_partitions", None)))
                res_a, res_b = residual[:h], residual[h:]
                norm_a = norm_b = None
            prev_feat_a = None
            if pending_prev is not None:
                prev_cr_mlp_1, prev_mlp_hc, prev_p_mlp_b, prev_res_a, prev_mlp_a, prev_inj_a, prev_res_b, prev_inj_b = pending_prev
                res_a, norm_a = prev_mlp_hc.combine_norm_runtime(prev_res_a, prev_mlp_a, prev_inj_a)
                if self.layer_outputs is not None:
                    self.layer_outputs[index - 1][:h].copy_(res_a)
                if (index - 1) in self.context_layers:
                    prev_feat_a = res_a.view(-1, 4, 2560).mean(dim=1)
            mixed_a, attn_inj_a, attn_av_a, attn_as_a = attn_hc.mix_runtime_mxfp8(res_a, norm_a)
            attn_enc_a = None if attn_av_a is None else make_mxfp8_encoded_bases(attn_av_a, attn_as_a)
            if mlp_hc is None:
                attention(mixed_a, qsa_a, input_encoded_bases=attn_enc_a)
                if pending_prev is not None:
                    prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, attention.state.compressed_k_cache)
                    res_b, norm_b = prev_mlp_hc.combine_norm_runtime(prev_res_b, prev_mlp_b, prev_inj_b)
                    if (index - 1) in self.context_layers:
                        prev_feat_b = res_b.view(-1, 4, 2560).mean(dim=1)
                        self.context_capture(
                            capture,
                            torch.cat((prev_feat_a, prev_feat_b), dim=0),
                            self.context_layers.index(index - 1) * 2560,
                        )
                    pending_prev = None
                mixed_b, _, attn_av_b, attn_as_b = attn_hc.mix_runtime_mxfp8(res_b, norm_b)
                attn_enc_b = None if attn_av_b is None else make_mxfp8_encoded_bases(attn_av_b, attn_as_b)
                attention(mixed_b, qsa_b, input_encoded_bases=attn_enc_b)
                return residual, None
            if not is_qsa:
                out_a = attention(mixed_a, metadata=gdn_a, input_encoded_bases=attn_enc_a)
                if pending_prev is not None:
                    prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, out_a)
                    att0_deps = (prev_mlp_b,)
                else:
                    att0_deps = ()
            elif has_row_gather:
                stage_a = attention.pre_gather_runtime(mixed_a, qsa_a, input_encoded_bases=attn_enc_a)
                if pending_prev is not None:
                    prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, stage_a.send)
                    gather_deps_a = (prev_mlp_b,)
                else:
                    gather_deps_a = ()
                out_a = attention.post_gather_runtime(stage_a, gather_dependencies=gather_deps_a)
                att0_deps = (out_a,)
            else:
                out_a = attention(mixed_a, qsa_a, input_encoded_bases=attn_enc_a)
                if pending_prev is not None:
                    prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, out_a)
                    att0_deps = (prev_mlp_b,)
                else:
                    att0_deps = ()

            p_att_a = cr_att_0.start(out_a, dependencies=att0_deps)
            if pending_prev is not None:
                res_b, norm_b = prev_mlp_hc.combine_norm_runtime(prev_res_b, prev_mlp_b, prev_inj_b)
                if self.layer_outputs is not None:
                    self.layer_outputs[index - 1][h:].copy_(res_b)
                if (index - 1) in self.context_layers:
                    prev_feat_b = res_b.view(-1, 4, 2560).mean(dim=1)
                    self.context_capture(
                        capture,
                        torch.cat((prev_feat_a, prev_feat_b), dim=0),
                        self.context_layers.index(index - 1) * 2560,
                    )
                pending_prev = None
            mixed_b, attn_inj_b, attn_av_b, attn_as_b = attn_hc.mix_runtime_mxfp8(res_b, norm_b)
            attn_enc_b = None if attn_av_b is None else make_mxfp8_encoded_bases(attn_av_b, attn_as_b)
            if not is_qsa:
                out_b = attention(mixed_b, metadata=gdn_b, input_encoded_bases=attn_enc_b)
                att_a = cr_att_0.finish(p_att_a, out_b)
            elif has_row_gather:
                stage_b = attention.pre_gather_runtime(mixed_b, qsa_b, input_encoded_bases=attn_enc_b)
                att_a = cr_att_0.finish(p_att_a, stage_b.send)
                out_b = attention.post_gather_runtime(stage_b, gather_dependencies=(att_a,))
            else:
                out_b = attention(mixed_b, qsa_b, input_encoded_bases=attn_enc_b)
                att_a = cr_att_0.finish(p_att_a, out_b)

            p_att_b = cr_att_1.start(out_b, dependencies=(att_a,))
            layer_steering = None if steering is None else steering.layers.get(index)
            if layer_steering is not None:
                att_a = steer_attention(att_a, layer_steering, token_scale[:h], in_place=True)
            res_a, norm_a = attn_hc.combine_norm_runtime(res_a, att_a, attn_inj_a)
            mixed_a, mlp_inj_a, mlp_av_a, mlp_as_a = mlp_hc.mix_runtime_mxfp8(res_a, norm_a)
            mlp_enc_a = None if mlp_av_a is None else make_mxfp8_encoded_bases(mlp_av_a, mlp_as_a)
            moe_a = moe(mixed_a, input_encoded_bases=mlp_enc_a, prequant_a_values=mlp_av_a, prequant_a_scales=mlp_as_a)
            att_b = cr_att_1.finish(p_att_b, moe_a)

            p_mlp_a = cr_mlp_0.start(moe_a, dependencies=(att_b,))
            if layer_steering is not None:
                att_b = steer_attention(att_b, layer_steering, token_scale[h:], in_place=True)
            res_b, norm_b = attn_hc.combine_norm_runtime(res_b, att_b, attn_inj_b)
            mixed_b, mlp_inj_b, mlp_av_b, mlp_as_b = mlp_hc.mix_runtime_mxfp8(res_b, norm_b)
            mlp_enc_b = None if mlp_av_b is None else make_mxfp8_encoded_bases(mlp_av_b, mlp_as_b)
            moe_b = moe(mixed_b, input_encoded_bases=mlp_enc_b, prequant_a_values=mlp_av_b, prequant_a_scales=mlp_as_b)
            mlp_a = cr_mlp_0.finish(p_mlp_a, moe_b)

            p_mlp_b = cr_mlp_1.start(moe_b, dependencies=(mlp_a,))
            if index == 0:
                res_a = mlp_hc.combine_runtime(res_a, mlp_a, mlp_inj_a)
                mlp_b = cr_mlp_1.finish(p_mlp_b, res_a)
                res_b = mlp_hc.combine_runtime(res_b, mlp_b, mlp_inj_b)
                residual = torch.cat((res_a, res_b), dim=0)
                if self.layer_outputs is not None:
                    self.layer_outputs[0].copy_(residual)
                if 0 in self.context_layers:
                    self._capture_context_layer(capture, 0, residual)
            elif index < last_layer:
                pending_prev = (cr_mlp_1, mlp_hc, p_mlp_b, res_a, mlp_a, mlp_inj_a, res_b, mlp_inj_b)
            else:
                if self.sample and not getattr(self, "_single_row_final_mixer", False):
                    res_a, norm_a = mlp_hc.combine_norm_runtime(res_a, mlp_a, mlp_inj_a)
                    mlp_b = cr_mlp_1.finish(p_mlp_b, res_a)
                    res_b, norm_b = mlp_hc.combine_norm_runtime(res_b, mlp_b, mlp_inj_b)
                    residual = torch.cat((res_a, res_b), dim=0)
                    normalized = torch.cat((norm_a, norm_b), dim=0)
                else:
                    res_a = mlp_hc.combine_runtime(res_a, mlp_a, mlp_inj_a)
                    mlp_b = cr_mlp_1.finish(p_mlp_b, res_a)
                    res_b = mlp_hc.combine_runtime(res_b, mlp_b, mlp_inj_b)
                    residual = torch.cat((res_a, res_b), dim=0)
                    normalized = None
                if self.layer_outputs is not None:
                    self.layer_outputs[index].copy_(residual)
                if index in self.context_layers:
                    self._capture_context_layer(capture, index, residual)
        return residual, normalized

    def _run_row_shard_dma(self, runtime, residual, capture, *, steering=None, token_scale=None):
        from hyperflare_recipes.components.row_shard_pack import (
            pack_a4_routes,
            pack_bf16_routes,
            unpack_a4_routes,
            unpack_bf16_routes,
            unpack_mxfp8_to_encoded_bases,
            write_extra_into_packed_mxfp8,
        )

        if steering is None:
            steering = getattr(self, "steering", None)
        if steering is None:
            steering = getattr(getattr(self, "weights", None), "steering", None)
        h = self.half_tokens
        gdn_a, gdn_b, qsa_a, qsa_b = _split_prefill_metadata(runtime.gdn, runtime.qsa, h)

        # Layer 0 runs full-half pipelined AllReduce so PLE before Layer 1 reads
        # the exact contiguous [tokens, 10240] residual without an extra wide gather.
        attn_hc, attention, mlp_hc, moe = self.layers[0]
        cr_att_0, cr_att_1, cr_mlp_0, cr_mlp_1 = self.pipelined_reductions[0]
        res_a, res_b = residual[:h], residual[h:]
        mixed_a, attn_inj_a, attn_av_a, attn_as_a = attn_hc.mix_runtime_mxfp8(res_a, None)
        attn_enc_a = None if attn_av_a is None else make_mxfp8_encoded_bases(attn_av_a, attn_as_a)
        out_a = attention(mixed_a, metadata=gdn_a, input_encoded_bases=attn_enc_a)
        p_att_a = cr_att_0.start(out_a)
        mixed_b, attn_inj_b, attn_av_b, attn_as_b = attn_hc.mix_runtime_mxfp8(res_b, None)
        attn_enc_b = None if attn_av_b is None else make_mxfp8_encoded_bases(attn_av_b, attn_as_b)
        out_b = attention(mixed_b, metadata=gdn_b, input_encoded_bases=attn_enc_b)
        att_a = cr_att_0.finish(p_att_a, out_b)
        p_att_b = cr_att_1.start(out_b, dependencies=(att_a,))
        layer0_steering = None if steering is None else steering.layers.get(0)
        if layer0_steering is not None:
            att_a = steer_attention(att_a, layer0_steering, token_scale[:h], in_place=True)
        res_a, norm_a = attn_hc.combine_norm_runtime(res_a, att_a, attn_inj_a)
        mixed_a, mlp_inj_a, mlp_av_a, mlp_as_a = mlp_hc.mix_runtime_mxfp8(res_a, norm_a)
        mlp_enc_a = None if mlp_av_a is None else make_mxfp8_encoded_bases(mlp_av_a, mlp_as_a)
        moe_a = moe(mixed_a, input_encoded_bases=mlp_enc_a, prequant_a_values=mlp_av_a, prequant_a_scales=mlp_as_a)
        att_b = cr_att_1.finish(p_att_b, moe_a)
        p_mlp_a = cr_mlp_0.start(moe_a, dependencies=(att_b,))
        if layer0_steering is not None:
            att_b = steer_attention(att_b, layer0_steering, token_scale[h:], in_place=True)
        res_b, norm_b = attn_hc.combine_norm_runtime(res_b, att_b, attn_inj_b)
        mixed_b, mlp_inj_b, mlp_av_b, mlp_as_b = mlp_hc.mix_runtime_mxfp8(res_b, norm_b)
        mlp_enc_b = None if mlp_av_b is None else make_mxfp8_encoded_bases(mlp_av_b, mlp_as_b)
        moe_b = moe(mixed_b, input_encoded_bases=mlp_enc_b, prequant_a_values=mlp_av_b, prequant_a_scales=mlp_as_b)
        mlp_a = cr_mlp_0.finish(p_mlp_a, moe_b)
        p_mlp_b = cr_mlp_1.start(moe_b, dependencies=(mlp_a,))
        res_a = mlp_hc.combine_runtime(res_a, mlp_a, mlp_inj_a)
        mlp_b = cr_mlp_1.finish(p_mlp_b, res_a)
        res_b = mlp_hc.combine_runtime(res_b, mlp_b, mlp_inj_b)
        residual = torch.cat((res_a, res_b), dim=0)
        if 0 in self.context_layers:
            self._capture_context_layer(capture, 0, residual)
        if hasattr(self.ple, "add_to_residual"):
            residual, _ = self.ple.add_to_residual(residual, runtime.ple, getattr(runtime, "ple_partitions", None))
        else:
            residual.add_(self.ple(residual, runtime.ple, getattr(runtime, "ple_partitions", None)))

        # Rank-local shard selection uses persistent per-rank index tensors so AOT
        # compiles a single graph shared across all TP ranks.
        res_a = torch.index_select(residual, 0, self.shard_rows_a)
        res_b = torch.index_select(residual, 0, self.shard_rows_b)

        # Keep strictly one DMA collective in flight on the auxiliary stream at a time,
        # joining before starting the next collective so CUDA graph replay never creates
        # cross-rank flag-wait cycles against concurrent main-stream kernels.
        def _mix_att_shard(layer_attn_hc, layer_attn, layer_ops, res_sh, norm_sh):
            if layer_ops.att_pack_mode == "mxfp8":
                _, inj, packed = layer_attn_hc.mix_runtime_mxfp8_packed(
                    res_sh, norm_sh, pack_bf16_cols=layer_ops.att_pack_cols
                )
                return packed, inj
            if layer_ops.att_pack_mode == "mxfp8_ba":
                mixed_bf16, inj, packed = layer_attn_hc.mix_runtime_mxfp8_packed(
                    res_sh, norm_sh, pack_bf16_cols=layer_ops.att_pack_cols
                )
                ba_sh = layer_attn.project_ba_shard_runtime(mixed_bf16)
                packed = write_extra_into_packed_mxfp8(packed, ba_sh, hidden=2560)
                return packed, inj
            return layer_attn_hc.mix_runtime(res_sh, norm_sh)

        def _unpack_att_full(gathered, layer_ops):
            if layer_ops.att_pack_mode == "mxfp8":
                enc = unpack_mxfp8_to_encoded_bases(gathered, hidden=2560)
                return gathered, enc, None
            if layer_ops.att_pack_mode == "mxfp8_ba":
                enc, ba = unpack_mxfp8_to_encoded_bases(
                    gathered,
                    hidden=2560,
                    extra_bf16_cols=96,
                    extra_slice_cols=layer_ops.ba_local_cols,
                    extra_col_offset_i32=self.ba_col_offset_i32,
                )
                return gathered, enc, ba
            return gathered, None, None

        def _prep_ffn_shard(layer_mlp_hc, layer_moe, layer_ops, res_sh, norm_sh):
            mixed_sh, mlp_inj = layer_mlp_hc.mix_runtime(res_sh, norm_sh)
            routes_sh = layer_moe.route_shard_runtime(mixed_sh)
            if layer_ops.ffn_pack_mode == "a4_routes":
                xq_sh, xsf_sh = layer_moe.a4_quant_shard_runtime(mixed_sh)
                return pack_a4_routes(xq_sh, xsf_sh, routes_sh.ids, routes_sh.weights), mlp_inj, mixed_sh
            gate_sh = layer_moe.gate_shard_runtime(mixed_sh)
            return pack_bf16_routes(mixed_sh, routes_sh.ids, routes_sh.weights, gate_sh), mlp_inj, None

        def _run_ffn_full(layer_moe, layer_ops, ffn_full):
            if layer_ops.ffn_pack_mode == "a4_routes":
                xq_full, xsf_full, ids, wts = unpack_a4_routes(ffn_full, hidden=2560, top_k=10)
                return layer_moe.run_gathered_a4_runtime(xq_full, xsf_full, ids, wts)
            moe_src, ids, wts, gate = unpack_bf16_routes(
                ffn_full, hidden=2560, top_k=10, has_shared_gate=True
            )
            return layer_moe.run_gathered_runtime(moe_src, ids, wts, shared_gate=gate)

        first_attn_hc = self.layers[1][0]
        first_attn = self.layers[1][1]
        first_ops = self.row_shard_ops[1]
        mixed_a_sh, attn_inj_a = _mix_att_shard(first_attn_hc, first_attn, first_ops, res_a, None)
        p_ag_att_a = first_ops.ag_att_0.start(mixed_a_sh, clone=False)
        mixed_b_sh, attn_inj_b = _mix_att_shard(first_attn_hc, first_attn, first_ops, res_b, None)
        mixed_a_full = first_ops.ag_att_0.finish(p_ag_att_a, mixed_b_sh)
        p_ag_att_b = first_ops.ag_att_1.start(mixed_b_sh, dependencies=(mixed_a_full,), clone=False)

        def _capture_sharded_context(layer_index, shard_a, shard_b, dep):
            if getattr(self, "_row_shard_ctx_compact_reduce", None) is not None:
                _, indices, live = capture
                off_a = self.shard_rows_a[0]
                off_b = self.shard_rows_b[0]
                in_a = live & (indices >= off_a) & (indices < off_a + self.shard_tokens)
                in_b = live & (indices >= off_b) & (indices < off_b + self.shard_tokens)
                idx_a = (indices - off_a).clamp(0, self.shard_tokens - 1)
                idx_b = (indices - off_b).clamp(0, self.shard_tokens - 1)
                local_a = shard_a.index_select(0, idx_a).view(-1, 4, 2560).mean(dim=1)
                local_b = shard_b.index_select(0, idx_b).view(-1, 4, 2560).mean(dim=1)
                local_feat = torch.where(
                    in_a[:, None],
                    local_a,
                    torch.where(in_b[:, None], local_b, 0),
                )
                gathered_feat = self._row_shard_ctx_compact_reduce(local_feat, dependencies=dep)
                self.context_capture.write_selected(
                    capture,
                    gathered_feat,
                    self.context_layers.index(layer_index) * 2560,
                )
                return (gathered_feat,)
            feat_a_sh = shard_a.view(-1, 4, 2560).mean(dim=1)
            feat_b_sh = shard_b.view(-1, 4, 2560).mean(dim=1)
            feat_a = self._row_shard_ctx_gather_0(feat_a_sh, dependencies=dep)
            feat_b = self._row_shard_ctx_gather_1(feat_b_sh, dependencies=(feat_a,))
            self.context_capture(
                capture,
                torch.cat((feat_a, feat_b), dim=0),
                self.context_layers.index(layer_index) * 2560,
            )
            return (feat_b,)

        last_layer = len(self.layers) - 1
        final_hidden = None
        if steering is not None:
            token_scale_a = torch.index_select(token_scale, 0, self.shard_rows_a)
            token_scale_b = torch.index_select(token_scale, 0, self.shard_rows_b)
        else:
            token_scale_a = token_scale_b = None
        pending_prev = None
        for index in range(1, len(self.layers)):
            attn_hc, attention, mlp_hc, moe = self.layers[index]
            ops = self.row_shard_ops[index]
            is_qsa = index % 4 == 3
            has_row_gather = is_qsa and getattr(attention, "sharded", None) is not None and attention.sharded.mode == "row"
            has_split_gdn = not is_qsa and hasattr(attention, "project_input_runtime")
            layer_steering = None if steering is None else steering.layers.get(index)

            # Step 1-2: Attention A (split across prev_rs_mlp_1 and ops.ag_att_1 for index >= 2).
            src_a, enc_a, ba_a = _unpack_att_full(mixed_a_full, ops)
            if pending_prev is None:
                if mlp_hc is None:
                    attention(src_a, qsa_a, input_encoded_bases=enc_a)
                    mixed_b_full = ops.ag_att_1.finish(p_ag_att_b, attention.state.compressed_k_cache)
                    src_b, enc_b, _ = _unpack_att_full(mixed_b_full, ops)
                    attention(src_b, qsa_b, input_encoded_bases=enc_b)
                    return residual, None
                if not is_qsa:
                    out_a = attention(src_a, metadata=gdn_a, input_encoded_bases=enc_a, precomputed_ba=ba_a)
                    mixed_b_full = ops.ag_att_1.finish(p_ag_att_b, out_a)
                    p_rs_att_a = ops.rs_att_0.start(out_a, dependencies=(mixed_b_full,), clone=False)
                elif has_row_gather:
                    stage_a = attention.pre_gather_runtime(src_a, qsa_a, input_encoded_bases=enc_a)
                    mixed_b_full = ops.ag_att_1.finish(p_ag_att_b, stage_a.send)
                    out_a = attention.post_gather_runtime(stage_a, gather_dependencies=(mixed_b_full,))
                    p_rs_att_a = ops.rs_att_0.start(out_a, dependencies=(out_a,), clone=False)
                else:
                    out_a = attention(src_a, qsa_a, input_encoded_bases=enc_a)
                    mixed_b_full = ops.ag_att_1.finish(p_ag_att_b, out_a)
                    p_rs_att_a = ops.rs_att_0.start(out_a, dependencies=(mixed_b_full,), clone=False)
            else:
                prev_index, prev_mlp_hc, prev_rs_mlp_1, p_rs_mlp_b, prev_mlp_inj_b, prev_shared_b_sh = pending_prev
                pending_prev = None
                if mlp_hc is None:
                    attention(src_a, qsa_a, input_encoded_bases=enc_a)
                    mlp_b_sh = prev_rs_mlp_1.finish(p_rs_mlp_b, attention.state.compressed_k_cache)
                    if prev_shared_b_sh is not None:
                        mlp_b_sh = mlp_b_sh + prev_shared_b_sh
                    res_b, norm_b = prev_mlp_hc.combine_norm_runtime(res_b, mlp_b_sh, prev_mlp_inj_b)
                    mixed_b_sh, _ = _mix_att_shard(attn_hc, attention, ops, res_b, norm_b)
                    ag_b_dep = (mlp_b_sh,)
                    if prev_index in self.context_layers:
                        ag_b_dep = _capture_sharded_context(prev_index, res_a, res_b, ag_b_dep)
                    p_ag_att_b = ops.ag_att_1.start(mixed_b_sh, dependencies=ag_b_dep, clone=False)
                    mixed_b_full = ops.ag_att_1.finish(p_ag_att_b, mixed_b_sh)
                    src_b, enc_b, _ = _unpack_att_full(mixed_b_full, ops)
                    attention(src_b, qsa_b, input_encoded_bases=enc_b)
                    return residual, None
                if has_split_gdn:
                    proj_a = attention.project_input_runtime(src_a, input_encoded_bases=enc_a, precomputed_ba=ba_a)
                    mlp_b_sh = prev_rs_mlp_1.finish(p_rs_mlp_b, proj_a[0])
                    if prev_shared_b_sh is not None:
                        mlp_b_sh = mlp_b_sh + prev_shared_b_sh
                    res_b, norm_b = prev_mlp_hc.combine_norm_runtime(res_b, mlp_b_sh, prev_mlp_inj_b)
                    mixed_b_sh, attn_inj_b = _mix_att_shard(attn_hc, attention, ops, res_b, norm_b)
                    ag_b_dep = (mlp_b_sh,)
                    if prev_index in self.context_layers:
                        ag_b_dep = _capture_sharded_context(prev_index, res_a, res_b, ag_b_dep)
                    p_ag_att_b = ops.ag_att_1.start(mixed_b_sh, dependencies=ag_b_dep, clone=False)
                    out_a = attention.finish_sequence_runtime(
                        *proj_a[:4], qkvz=proj_a[4], ba=proj_a[5], metadata=gdn_a
                    )
                    mixed_b_full = ops.ag_att_1.finish(p_ag_att_b, out_a)
                    p_rs_att_a = ops.rs_att_0.start(out_a, dependencies=(mixed_b_full,), clone=False)
                elif has_row_gather:
                    stage_a = attention.pre_gather_runtime(src_a, qsa_a, input_encoded_bases=enc_a)
                    mlp_b_sh = prev_rs_mlp_1.finish(p_rs_mlp_b, stage_a.send)
                    # Zero DMA in flight during QSA row-split AllGather.
                    gathered_a = attention.gather_row_runtime(stage_a, gather_dependencies=(mlp_b_sh,))
                    if prev_shared_b_sh is not None:
                        mlp_b_sh = mlp_b_sh + prev_shared_b_sh
                    res_b, norm_b = prev_mlp_hc.combine_norm_runtime(res_b, mlp_b_sh, prev_mlp_inj_b)
                    mixed_b_sh, attn_inj_b = _mix_att_shard(attn_hc, attention, ops, res_b, norm_b)
                    ag_b_dep = (gathered_a,)
                    if prev_index in self.context_layers:
                        ag_b_dep = _capture_sharded_context(prev_index, res_a, res_b, ag_b_dep)
                    p_ag_att_b = ops.ag_att_1.start(mixed_b_sh, dependencies=ag_b_dep, clone=False)
                    out_a = attention.attend_project_runtime(stage_a, gathered_a)
                    mixed_b_full = ops.ag_att_1.finish(p_ag_att_b, out_a)
                    p_rs_att_a = ops.rs_att_0.start(out_a, dependencies=(mixed_b_full,), clone=False)
                else:
                    out_a = (
                        attention(src_a, qsa_a, input_encoded_bases=enc_a)
                        if is_qsa
                        else attention(src_a, metadata=gdn_a, input_encoded_bases=enc_a, precomputed_ba=ba_a)
                    )
                    mlp_b_sh = prev_rs_mlp_1.finish(p_rs_mlp_b, out_a)
                    if prev_shared_b_sh is not None:
                        mlp_b_sh = mlp_b_sh + prev_shared_b_sh
                    res_b, norm_b = prev_mlp_hc.combine_norm_runtime(res_b, mlp_b_sh, prev_mlp_inj_b)
                    mixed_b_sh, attn_inj_b = _mix_att_shard(attn_hc, attention, ops, res_b, norm_b)
                    ag_b_dep = (mlp_b_sh,)
                    if prev_index in self.context_layers:
                        ag_b_dep = _capture_sharded_context(prev_index, res_a, res_b, ag_b_dep)
                    p_ag_att_b = ops.ag_att_1.start(mixed_b_sh, dependencies=ag_b_dep, clone=False)
                    mixed_b_full = ops.ag_att_1.finish(p_ag_att_b, mixed_b_sh)
                    p_rs_att_a = ops.rs_att_0.start(out_a, dependencies=(mixed_b_full,), clone=False)

            # Step 3-4: Attention B Stage 1 overlaps rs_att_0; Half-A shard prep;
            # Attention B Stage 2 (+ row-local shared expert) overlaps ag_ffn_0.
            src_b, enc_b, ba_b = _unpack_att_full(mixed_b_full, ops)
            if has_split_gdn:
                proj_b = attention.project_input_runtime(src_b, input_encoded_bases=enc_b, precomputed_ba=ba_b)
                att_a_sh = ops.rs_att_0.finish(p_rs_att_a, proj_b[0])
                if layer_steering is not None:
                    att_a_sh = steer_attention(att_a_sh, layer_steering, token_scale_a, in_place=True)
                res_a, norm_a = attn_hc.combine_norm_runtime(res_a, att_a_sh, attn_inj_a)
                ffn_pack_a, mlp_inj_a, shared_src_a = _prep_ffn_shard(mlp_hc, moe, ops, res_a, norm_a)
                p_ag_ffn_a = ops.ag_ffn_0.start(ffn_pack_a, dependencies=(att_a_sh,), clone=False)
                shared_a_sh = None if shared_src_a is None else moe.local_shared_runtime(shared_src_a)
                out_b = attention.finish_sequence_runtime(
                    *proj_b[:4], qkvz=proj_b[4], ba=proj_b[5], metadata=gdn_b
                )
            elif has_row_gather:
                stage_b = attention.pre_gather_runtime(src_b, qsa_b, input_encoded_bases=enc_b)
                att_a_sh = ops.rs_att_0.finish(p_rs_att_a, stage_b.send)
                # Zero DMA in flight during QSA row-split AllGather.
                gathered_b = attention.gather_row_runtime(stage_b, gather_dependencies=(att_a_sh,))
                if layer_steering is not None:
                    att_a_sh = steer_attention(att_a_sh, layer_steering, token_scale_a, in_place=True)
                res_a, norm_a = attn_hc.combine_norm_runtime(res_a, att_a_sh, attn_inj_a)
                ffn_pack_a, mlp_inj_a, shared_src_a = _prep_ffn_shard(mlp_hc, moe, ops, res_a, norm_a)
                p_ag_ffn_a = ops.ag_ffn_0.start(ffn_pack_a, dependencies=(gathered_b,), clone=False)
                shared_a_sh = None if shared_src_a is None else moe.local_shared_runtime(shared_src_a)
                out_b = attention.attend_project_runtime(stage_b, gathered_b)
            else:
                out_b = (
                    attention(src_b, qsa_b, input_encoded_bases=enc_b)
                    if is_qsa
                    else attention(src_b, metadata=gdn_b, input_encoded_bases=enc_b, precomputed_ba=ba_b)
                )
                att_a_sh = ops.rs_att_0.finish(p_rs_att_a, out_b)
                if layer_steering is not None:
                    att_a_sh = steer_attention(att_a_sh, layer_steering, token_scale_a, in_place=True)
                res_a, norm_a = attn_hc.combine_norm_runtime(res_a, att_a_sh, attn_inj_a)
                ffn_pack_a, mlp_inj_a, shared_src_a = _prep_ffn_shard(mlp_hc, moe, ops, res_a, norm_a)
                p_ag_ffn_a = ops.ag_ffn_0.start(ffn_pack_a, dependencies=(att_a_sh,), clone=False)
                shared_a_sh = None if shared_src_a is None else moe.local_shared_runtime(shared_src_a)

            # Step 5: Overlap rs_att_1 (split into 2 half-sized ReduceScatters when
            # enabled to prevent SM120 CWD livelock against persistent MoE CTAs) with moe_a.
            if ops.rs_att_1b is not None:
                world_size = getattr(self, "world_size", 2)
                half_in = h // 2
                half_st = self.shard_tokens // 2
                out_b_chunks = out_b.view(world_size, 2, half_st, 2560).transpose(0, 1).contiguous()
                ffn_full_a = ops.ag_ffn_0.finish(p_ag_ffn_a, out_b_chunks)
                att_b_sh = torch.empty((self.shard_tokens, 2560), dtype=out_b.dtype, device=out_b.device)
                p_rs_att_b0 = ops.rs_att_1.start(
                    out_b_chunks[0].view(half_in, 2560),
                    output=att_b_sh[:half_st],
                    dependencies=(ffn_full_a,),
                    clone=False,
                )
                p_rs_att_b1 = ops.rs_att_1b.start(
                    out_b_chunks[1].view(half_in, 2560),
                    output=att_b_sh[half_st:],
                    dependencies=(ffn_full_a,),
                    clone=False,
                )
                moe_a = _run_ffn_full(moe, ops, ffn_full_a)
                att_b_0 = ops.rs_att_1.finish(p_rs_att_b0, moe_a)
                att_b_1 = ops.rs_att_1b.finish(p_rs_att_b1, att_b_0)
                p_rs_mlp_a = ops.rs_mlp_0.start(moe_a, dependencies=(att_b_0, att_b_1), clone=False)
            else:
                ffn_full_a = ops.ag_ffn_0.finish(p_ag_ffn_a, out_b)
                p_rs_att_b = ops.rs_att_1.start(out_b, dependencies=(ffn_full_a,), clone=False)
                moe_a = _run_ffn_full(moe, ops, ffn_full_a)
                att_b_sh = ops.rs_att_1.finish(p_rs_att_b, moe_a)
                p_rs_mlp_a = ops.rs_mlp_0.start(moe_a, dependencies=(att_b_sh,), clone=False)

            # Step 6: Half-B steering + FFN shard prep overlaps rs_mlp_0.
            if layer_steering is not None:
                att_b_sh = steer_attention(att_b_sh, layer_steering, token_scale_b, in_place=True)
            res_b, norm_b = attn_hc.combine_norm_runtime(res_b, att_b_sh, attn_inj_b)
            ffn_pack_b, mlp_inj_b, shared_src_b = _prep_ffn_shard(mlp_hc, moe, ops, res_b, norm_b)
            mlp_a_sh = ops.rs_mlp_0.finish(p_rs_mlp_a, ffn_pack_b)
            if shared_a_sh is not None:
                mlp_a_sh = mlp_a_sh + shared_a_sh

            # Step 7-8: Overlap ag_ffn_1 with Half-B row-local shared expert + Half-A MLP combine + next mix;
            # overlap next.ag_att_0 with moe_b; then launch rs_mlp_1 into next Attention A Stage 1.
            p_ag_ffn_b = ops.ag_ffn_1.start(ffn_pack_b, dependencies=(mlp_a_sh,), clone=False)
            shared_b_sh = None if shared_src_b is None else moe.local_shared_runtime(shared_src_b)
            if index < last_layer:
                next_attn_hc = self.layers[index + 1][0]
                next_attn = self.layers[index + 1][1]
                next_ops = self.row_shard_ops[index + 1]
                res_a, norm_a = mlp_hc.combine_norm_runtime(res_a, mlp_a_sh, mlp_inj_a)
                mixed_a_sh, attn_inj_a = _mix_att_shard(next_attn_hc, next_attn, next_ops, res_a, norm_a)
                ffn_full_b = ops.ag_ffn_1.finish(p_ag_ffn_b, mixed_a_sh)

                p_ag_att_a = next_ops.ag_att_0.start(mixed_a_sh, dependencies=(ffn_full_b,), clone=False)
                moe_b = _run_ffn_full(moe, ops, ffn_full_b)
                mixed_a_full = next_ops.ag_att_0.finish(p_ag_att_a, moe_b)
                p_rs_mlp_b = ops.rs_mlp_1.start(moe_b, dependencies=(mixed_a_full,), clone=False)
                pending_prev = (index, mlp_hc, ops.rs_mlp_1, p_rs_mlp_b, mlp_inj_b, shared_b_sh)
            else:
                if self.sample and not getattr(self, "_single_row_final_mixer", False):
                    res_a, norm_a = mlp_hc.combine_norm_runtime(res_a, mlp_a_sh, mlp_inj_a)
                    hidden_a_sh, _ = self.final_mixer.mix_runtime(res_a, norm_a)
                    ffn_full_b = ops.ag_ffn_1.finish(p_ag_ffn_b, hidden_a_sh)
                    moe_b = _run_ffn_full(moe, ops, ffn_full_b)
                    p_rs_mlp_b = ops.rs_mlp_1.start(moe_b, dependencies=(moe_b,), clone=False)
                    mlp_b_sh = ops.rs_mlp_1.finish(p_rs_mlp_b, moe_b)
                    if shared_b_sh is not None:
                        mlp_b_sh = mlp_b_sh + shared_b_sh
                    res_b, norm_b = mlp_hc.combine_norm_runtime(res_b, mlp_b_sh, mlp_inj_b)
                    hidden_b_sh, _ = self.final_mixer.mix_runtime(res_b, norm_b)
                    hidden_a = self._row_shard_final_hidden_gather_0(
                        hidden_a_sh, dependencies=(mlp_b_sh, hidden_b_sh),
                    )
                    hidden_b = self._row_shard_final_hidden_gather_1(hidden_b_sh, dependencies=(hidden_a,))
                    final_hidden = torch.cat((hidden_a, hidden_b), dim=0)
                    sync_dep = (final_hidden,)
                else:
                    res_a = mlp_hc.combine_runtime(res_a, mlp_a_sh, mlp_inj_a)
                    ffn_full_b = ops.ag_ffn_1.finish(p_ag_ffn_b, res_a)
                    moe_b = _run_ffn_full(moe, ops, ffn_full_b)
                    p_rs_mlp_b = ops.rs_mlp_1.start(moe_b, dependencies=(moe_b,), clone=False)
                    mlp_b_sh = ops.rs_mlp_1.finish(p_rs_mlp_b, moe_b)
                    if shared_b_sh is not None:
                        mlp_b_sh = mlp_b_sh + shared_b_sh
                    res_b = mlp_hc.combine_runtime(res_b, mlp_b_sh, mlp_inj_b)
                    sync_dep = (mlp_b_sh, res_b)
                if index in self.context_layers:
                    sync_dep = _capture_sharded_context(index, res_a, res_b, sync_dep)
                if getattr(self, "_final_row_reduce", None) is not None:
                    has_tokens = runtime.gdn.query_start_loc[1:2] > 0
                    last_idx = (runtime.gdn.query_start_loc[1:2] - 1).clamp(min=0).long()
                    off_a = self.shard_rows_a[0]
                    off_b = self.shard_rows_b[0]
                    in_a = has_tokens & (last_idx >= off_a) & (last_idx < off_a + self.shard_tokens)
                    in_b = has_tokens & (last_idx >= off_b) & (last_idx < off_b + self.shard_tokens)
                    idx_a = (last_idx - off_a).clamp(0, self.shard_tokens - 1)
                    idx_b = (last_idx - off_b).clamp(0, self.shard_tokens - 1)
                    local_row = torch.where(
                        in_a[:, None],
                        res_a.index_select(0, idx_a),
                        torch.where(in_b[:, None], res_b.index_select(0, idx_b), 0),
                    )
                    residual = self._final_row_reduce(local_row, dependencies=sync_dep)
                else:
                    res_a_full = self._row_shard_final_res_gather_0(res_a, dependencies=sync_dep)
                    res_b_full = self._row_shard_final_res_gather_1(res_b, dependencies=(res_a_full,))
                    residual = torch.cat((res_a_full, res_b_full), dim=0)
        return residual, final_hidden

    def __call__(self, runtime):
        from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords
        self.ple.publish_lookahead(runtime.ple)
        self.ple.embedding_lookup.publish(runtime.ple)
        embedding = self.embedding(token_ids=runtime.ple.token_ids, num_rows=runtime.gdn.num_tokens)
        if self.embedding_injection is not None:
            self.embedding_injection.inject(embedding, runtime.injection_errors)
        residual = torch.empty((embedding.shape[0], 10240), dtype=embedding.dtype, device=embedding.device)
        residual.view(-1, 4, 2560).copy_(embedding[:, None, :])
        records = None
        if self.record_layout is not None:
            layers, rows, key_heads, value_heads, width = self.record_layout
            records = GDNLayerRecords.empty(layers, rows, embedding.device,
                key_heads=key_heads, value_heads=value_heads, width=width)
        capture = None if self.context_capture is None else self.context_capture.begin(runtime.capture_metadata)
        steering = getattr(self, "steering", None)
        if steering is None:
            steering = getattr(getattr(self, "weights", None), "steering", None)
        token_scale = getattr(runtime, "token_steering_scale", None)
        if steering is not None and token_scale is None:
            if getattr(runtime, "inputs", None) is None or runtime.inputs.steering_scales is None:
                raise ValueError("steering-enabled Qwen decoder requires submission-row steering_scales")
            token_scale = gather_token_steering_scale(
                runtime.inputs.steering_scales,
                runtime.qsa.request_ids,
                runtime.qsa.query_positions >= 0,
            )
        hidden = None
        if getattr(self, "row_shard_dma", False):
            residual, hidden = self._run_row_shard_dma(
                runtime, residual, capture, steering=steering, token_scale=token_scale
            )
            normalized = None
        elif self.pipelined_prefill:
            residual, normalized = self._run_pipelined(
                runtime, residual, capture, steering=steering, token_scale=token_scale
            )
        else:
            normalized = None
            fused_reductions = getattr(self, "fused_reductions", None)
            for index, (attn_hc, attention, mlp_hc, moe) in enumerate(self.layers):
                if index == 1:
                    if hasattr(self.ple, "add_to_residual"):
                        residual, normalized = self.ple.add_to_residual(
                            residual, runtime.ple, getattr(runtime, "ple_partitions", None)
                        )
                    else:
                        residual.add_(self.ple(residual, runtime.ple, getattr(runtime, "ple_partitions", None)))
                        normalized = None
                mixed, injection, attn_av, attn_as = attn_hc.mix_runtime_mxfp8(residual, normalized)
                attn_enc = None if attn_av is None else make_mxfp8_encoded_bases(attn_av, attn_as)
                if index % 4 != 3:
                    layer_records = None if records is None or index not in records.layers else records[index]
                    block = attention(mixed, records=layer_records, metadata=runtime.gdn,
                                      partitions=getattr(runtime, "gdn_partitions", None),
                                      input_encoded_bases=attn_enc)
                else:
                    block = attention(mixed, runtime.qsa, input_encoded_bases=attn_enc)
                if mlp_hc is None:
                    break
                if fused_reductions:
                    attn_fused = fused_reductions[index][0]
                    residual, normalized = attn_fused(
                        block,
                        residual,
                        injection,
                        steering_token_scale=token_scale if attn_fused.has_steering else None,
                    )
                else:
                    if self.reductions:
                        block = self.reductions[index][0](block)
                    layer_steering = None if steering is None else steering.layers.get(index)
                    if layer_steering is not None:
                        block = steer_attention(block, layer_steering, token_scale, in_place=True)
                    residual, normalized = attn_hc.combine_norm_runtime(residual, block, injection)
                mixed, injection, mlp_av, mlp_as = mlp_hc.mix_runtime_mxfp8(residual, normalized)
                mlp_enc = None if mlp_av is None else make_mxfp8_encoded_bases(mlp_av, mlp_as)
                if fused_reductions:
                    mlp_fused = fused_reductions[index][1]
                    if mlp_fused.has_addend:
                        routed, shared = moe(
                            mixed,
                            split_output=True,
                            input_encoded_bases=mlp_enc,
                            prequant_a_values=mlp_av,
                            prequant_a_scales=mlp_as,
                        )
                        residual, normalized = mlp_fused(
                            routed, residual, injection, input_addend=shared
                        )
                    else:
                        block = moe(
                            mixed,
                            input_encoded_bases=mlp_enc,
                            prequant_a_values=mlp_av,
                            prequant_a_scales=mlp_as,
                        )
                        residual, normalized = mlp_fused(block, residual, injection)
                else:
                    mlp_reduce = self.reductions[index][1] if self.reductions else None
                    if mlp_reduce is not None and getattr(mlp_reduce, "fused_addend", False):
                        routed, shared = moe(
                            mixed,
                            split_output=True,
                            input_encoded_bases=mlp_enc,
                            prequant_a_values=mlp_av,
                            prequant_a_scales=mlp_as,
                        )
                        block = mlp_reduce(routed, addend=shared)
                    else:
                        block = moe(
                            mixed,
                            input_encoded_bases=mlp_enc,
                            prequant_a_values=mlp_av,
                            prequant_a_scales=mlp_as,
                        )
                        if mlp_reduce is not None:
                            block = mlp_reduce(block)
                    emit_final_norm = self.sample and not getattr(self, "_single_row_final_mixer", False)
                    if index == 0 or (not emit_final_norm and index + 1 == len(self.layers)):
                        residual = mlp_hc.combine_runtime(residual, block, injection)
                        normalized = None
                    else:
                        residual, normalized = mlp_hc.combine_norm_runtime(residual, block, injection)
                if self.layer_outputs is not None:
                    self.layer_outputs[index].copy_(residual)
                if index in self.context_layers:
                    self._capture_context_layer(capture, index, residual)
        if not self.sample:
            finish_residual = residual
            if getattr(self, "_single_row_residual", False) and residual.shape[0] != 1:
                last_idx = (runtime.gdn.query_start_loc[1:2] - 1).clamp(min=0).long()
                finish_residual = residual.index_select(0, last_idx)
            self.state.finish_runtime(runtime, None, finish_residual)
            if self.completion_recorder is not None:
                self.completion_recorder()
            return None, None, DecoderAuxiliary(finish_residual, None if capture is None else capture[0]), records
        if getattr(self, "_single_row_final_mixer", False):
            if residual.shape[0] == 1:
                single_res = residual
            else:
                last_idx = (runtime.gdn.query_start_loc[1:2] - 1).clamp(min=0).long()
                single_res = residual.index_select(0, last_idx)
            hidden, _ = self.final_mixer.mix_runtime(single_res, None)
            finish_residual = single_res if getattr(self, "_single_row_residual", False) else residual
        else:
            if hidden is None:
                hidden, _ = self.final_mixer.mix_runtime(residual, normalized)
            finish_residual = residual
        if self.scoring is not None:
            self.scoring(hidden)
        sample = self.state.finish_runtime(runtime, hidden, finish_residual)
        logits = self.lm_head(sample)
        if self.sampler is not None:
            self.sampler.run(logits)
        return sample, logits, DecoderAuxiliary(residual, None if capture is None else capture[0]), records
