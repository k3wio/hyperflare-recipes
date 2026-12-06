# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe-side 3-tier (VRAM / Host RAM / NVMe) predictive MoE weight offloading.

Streams 4 KiB-aligned per-expert NVFP4 payloads into external extent segments
during preparation, binds runtime-sized DEVICE_POOL and HOST_POOL channels
through Helios's domain-agnostic AsyncTransfer primitive, initializes and
pre-warms disjoint VRAM/RAM partitions inside a startup TuningGraph, and
executes unmodified b12x PreparedRoutedExperts over a shared reusable staging
buffer with exact decode/speculative numerical parity.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
import json
from pathlib import Path
import struct
from typing import Any, ClassVar

from safetensors.torch import load_file
import torch

from b12x.moe import fused_moe
from b12x.preparation import PreparationSession
from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel
from ignition.preparation.execution import AsyncTransferChannel, TunedBinding, TuningGraph
from ignition.preparation.persistent import _ACTIVE_STORAGE, persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.runtime_core import record_export_graph
from ignition.preparation.tensor_metadata import record_numeric_tensor

ALIGN_4K = 4096
DEFAULT_RING_CAPACITY = 1024
DEFAULT_COMPLETION_SLOTS = 8192
SEGMENT_TARGET_BYTES = 4 << 30  # ~4 GiB per 4 KiB-aligned external extent shard


def _round_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


@contextmanager
def temporary_expert_loading():
    """Temporarily detach active CoreStorage so streamed expert weights stay out of persistent arenas."""
    token = _ACTIVE_STORAGE.set(None)
    try:
        yield
    finally:
        _ACTIVE_STORAGE.reset(token)


def _kernel_mod(cache_dir: str):
    return init_tiered_kernel(Path(cache_dir))


# ==================== Dynamo / AOTInductor-safe Custom Ops ====================
# State list layout (22 tensors, all persistent on CUDA):
#   [0] control, [1] dev_comp, [2] dir_meta,
#   [3] vram_slot, [4] ram_slot,
#   [5] inflight_slot, [6] inflight_is_bypass, [7] inflight_comp, [8] inflight_cookie,
#   [9] ram_inflight_slot, [10] ram_inflight_comp, [11] ram_inflight_cookie,
#   [12] admit_score,
#   [13] vram_owner, [14] vram_last_use, [15] vram_pin_step, [16] vram_slot_comp, [17] vram_slot_cookie,
#   [18] ram_owner, [19] ram_last_use, [20] ram_slot_comp, [21] ram_slot_cookie
#
# Active scratch list layout (5 tensors):
#   [0] active_count, [1] active_expert_ids, [2] gather_src_slots, [3] wait_comp_slots, [4] wait_cookies
#
# Staging list layout (8 tensors):
#   [0] stg_w1, [1] stg_w2, [2] stg_w1s, [3] stg_w2s, [4] stg_a1g, [5] stg_w1a, [6] stg_a2g, [7] stg_w2a


@torch.library.custom_op(
    "flare::tiered_moe_demand_and_remap",
    mutates_args=("dir_meta", "active_count", "out_local_ids", "out_weights"),
)
def _op_demand_and_remap(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_local_ids: torch.Tensor,
    out_weights: torch.Tensor,
    layer: int,
    num_experts: int,
    s_active: int,
    tile_start: int,
    tile_end: int,
    cache_dir: str,
) -> None:
    _kernel_mod(cache_dir).tiered_moe_demand_and_remap(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, route_weights, num_valid_tokens,
        out_local_ids, out_weights,
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        layer, num_experts, s_active, tile_start, tile_end,
    )


@_op_demand_and_remap.register_fake
def _fake_demand_and_remap(
    dir_meta, state_reads, active_count, active_reads, route_ids, route_weights, num_valid_tokens,
    out_local_ids, out_weights, layer, num_experts, s_active, tile_start, tile_end, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_tile_prepare",
    mutates_args=("dir_meta", "active_count", "staging", "out_local_ids", "out_weights"),
)
def _op_tile_prepare(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    device_pool: torch.Tensor,
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    staging: list[torch.Tensor],
    layer_scales: list[torch.Tensor],
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    out_local_ids: torch.Tensor,
    out_weights: torch.Tensor,
    layer: int,
    num_experts: int,
    s_active: int,
    tile_start: int,
    tile_end: int,
    slab_bytes: int,
    b_w1: int,
    b_w2: int,
    b_w1s: int,
    b_w2s: int,
    cache_dir: str,
) -> None:
    mod = _kernel_mod(cache_dir)
    mod.tiered_moe_demand_and_remap(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        route_ids, route_weights, num_valid_tokens,
        out_local_ids, out_weights,
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        layer, num_experts, s_active, tile_start, tile_end,
    )
    mod.tiered_moe_wait_and_gather(
        state_reads[0], state_reads[1], dir_meta, device_pool,
        state_reads[2], state_reads[3], state_reads[4], state_reads[5],
        state_reads[8], state_reads[9],
        state_reads[12], state_reads[15], state_reads[17], state_reads[19],
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        staging[0], staging[1], staging[2], staging[3],
        staging[4], staging[5], staging[6], staging[7],
        layer_scales[0], layer_scales[1], layer_scales[2], layer_scales[3],
        layer, num_experts, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
    )


@_op_tile_prepare.register_fake
def _fake_tile_prepare(
    dir_meta, state_reads, device_pool, active_count, active_reads, staging, layer_scales,
    route_ids, route_weights, num_valid_tokens, out_local_ids, out_weights,
    layer, num_experts, s_active, tile_start, tile_end,
    slab_bytes, b_w1, b_w2, b_w1s, b_w2s, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_fork_direct_prefetch",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_fork_direct_prefetch(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    source: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    order_dep: torch.Tensor,
    w_router_dma: torch.Tensor,
    bias_dma: torch.Tensor | None,
    w_router_nvme: torch.Tensor | None,
    bias_nvme: torch.Tensor | None,
    tl_dma: int,
    m_dma: int,
    tl_nvme: int,
    m_nvme: int,
    spec_width: int,
    is_sigmoid: int,
    max_bg_inflight: int,
    auxiliary_stream: int,
    cache_dir: str,
) -> None:
    del pred_tok, order_dep
    main = torch.cuda.current_stream(source.device)
    pred_nv: torch.Tensor | None = None
    if num_valid_tokens is not None:
        # Copy transient num_valid_tokens into a persistent 4-byte slot on the main stream before
        # forking so main-stream transient arena reuse cannot clobber it while auxiliary kernels run.
        pred_nv = pred_reads[3]
        pred_nv.copy_(num_valid_tokens.reshape(1), non_blocking=True)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    with torch.cuda.stream(auxiliary):
        _kernel_mod(cache_dir).tiered_moe_direct_prefetch(
            state_reads[0], state_reads[1], dir_meta,
            state_reads[2], state_reads[3],
            state_reads[4], state_reads[5], state_reads[6], state_reads[7],
            state_reads[8], state_reads[9], state_reads[10],
            state_reads[11],
            state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
            state_reads[17], state_reads[18], state_reads[19], state_reads[20],
            source, pred_nv, pred_reads[0],
            w_router_dma, bias_dma,
            tl_dma, m_dma,
            w_router_nvme, bias_nvme,
            tl_nvme, m_nvme,
            spec_width, is_sigmoid, max_bg_inflight,
        )


@_op_fork_direct_prefetch.register_fake
def _fake_fork_direct_prefetch(
    dir_meta, state_reads, pred_tok, pred_reads, source, num_valid_tokens, order_dep,
    w_router_dma, bias_dma, w_router_nvme, bias_nvme,
    tl_dma, m_dma, tl_nvme, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
    auxiliary_stream, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_fork_predict_shadow_recur",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_fork_predict_shadow_recur(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    source: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    order_dep: torch.Tensor,
    shared_weights: list[torch.Tensor],
    layer_weights: list[torch.Tensor | None],
    w_router_dma: torch.Tensor,
    bias_dma: torch.Tensor | None,
    w_router_nvme: torch.Tensor | None,
    bias_nvme: torch.Tensor | None,
    layer: int,
    tl_dma: int,
    m_dma: int,
    tl_nvme: int,
    m_nvme: int,
    spec_width: int,
    is_sigmoid: int,
    max_bg_inflight: int,
    inv_h_scale: float,
    gamma_dma: float,
    gamma_nvme: float,
    cal_alpha_dma: float,
    cal_beta_dma: float,
    cal_alpha_nvme: float,
    cal_beta_nvme: float,
    use_calibrated: int,
    top_k_margin: int,
    auxiliary_stream: int,
    cache_dir: str,
) -> None:
    del order_dep
    main = torch.cuda.current_stream(source.device)
    pred_nv: torch.Tensor | None = None
    if num_valid_tokens is not None:
        # Copy transient num_valid_tokens into a persistent 4-byte slot on the main stream before
        # forking so main-stream transient arena reuse cannot clobber it while auxiliary kernels run.
        pred_nv = pred_reads[3]
        pred_nv.copy_(num_valid_tokens.reshape(1), non_blocking=True)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=source.device)
    auxiliary.wait_stream(main)
    with torch.cuda.stream(auxiliary):
        _kernel_mod(cache_dir).tiered_moe_predict_shadow_recur_and_issue(
            state_reads[0], state_reads[1], dir_meta,
            state_reads[2], state_reads[3],
            state_reads[4], state_reads[5], state_reads[6], state_reads[7],
            state_reads[8], state_reads[9], state_reads[10],
            state_reads[11],
            state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
            state_reads[17], state_reads[18], state_reads[19], state_reads[20],
            source, route_ids, route_weights, pred_nv,
            pred_tok, pred_reads[0], pred_reads[1], pred_reads[2],
            shared_weights,
            layer_weights[0], layer_weights[1], layer_weights[2], layer_weights[3],
            layer_weights[4], layer_weights[5],
            w_router_dma, bias_dma,
            layer_weights[6], layer_weights[7],
            layer, tl_dma, m_dma,
            layer_weights[8], layer_weights[9],
            w_router_nvme, bias_nvme,
            layer_weights[10], layer_weights[11],
            tl_nvme, m_nvme,
            spec_width, is_sigmoid, max_bg_inflight,
            inv_h_scale, gamma_dma, gamma_nvme,
            cal_alpha_dma, cal_beta_dma,
            cal_alpha_nvme, cal_beta_nvme,
            use_calibrated, top_k_margin,
        )


@_op_fork_predict_shadow_recur.register_fake
def _fake_fork_predict_shadow_recur(
    dir_meta, state_reads, pred_tok, pred_reads, source, route_ids, route_weights, num_valid_tokens,
    order_dep, shared_weights, layer_weights, w_router_dma, bias_dma, w_router_nvme, bias_nvme,
    layer, tl_dma, m_dma, tl_nvme, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
    inv_h_scale, gamma_dma, gamma_nvme, cal_alpha_dma, cal_beta_dma, cal_alpha_nvme, cal_beta_nvme,
    use_calibrated, top_k_margin, auxiliary_stream, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_join_predict",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_join_predict(
    dir_meta: torch.Tensor,
    pred_tok: torch.Tensor,
    source: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    routed_out: torch.Tensor,
    auxiliary_stream: int,
) -> None:
    del dir_meta, pred_tok, source, route_ids, route_weights, num_valid_tokens
    main = torch.cuda.current_stream(routed_out.device)
    auxiliary = torch.cuda.ExternalStream(auxiliary_stream, device=routed_out.device)
    main.wait_stream(auxiliary)


@_op_join_predict.register_fake
def _fake_join_predict(
    dir_meta, pred_tok, source, route_ids, route_weights, num_valid_tokens,
    routed_out, auxiliary_stream,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_wait_and_gather",
    mutates_args=("dir_meta", "staging", "local_ids_dep"),
)
def _op_wait_and_gather(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    device_pool: torch.Tensor,
    active_count: torch.Tensor,
    active_reads: list[torch.Tensor],
    staging: list[torch.Tensor],
    layer_scales: list[torch.Tensor],
    local_ids_dep: torch.Tensor,
    pred_order_dep: torch.Tensor,
    layer: int,
    num_experts: int,
    slab_bytes: int,
    b_w1: int,
    b_w2: int,
    b_w1s: int,
    b_w2s: int,
    cache_dir: str,
) -> None:
    del local_ids_dep, pred_order_dep
    _kernel_mod(cache_dir).tiered_moe_wait_and_gather(
        state_reads[0], state_reads[1], dir_meta, device_pool,
        state_reads[2], state_reads[3], state_reads[4], state_reads[5],
        state_reads[8], state_reads[9],
        state_reads[12], state_reads[15], state_reads[17], state_reads[19],
        active_count, active_reads[0], active_reads[1], active_reads[2], active_reads[3],
        staging[0], staging[1], staging[2], staging[3],
        staging[4], staging[5], staging[6], staging[7],
        layer_scales[0], layer_scales[1], layer_scales[2], layer_scales[3],
        layer, num_experts, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
    )


@_op_wait_and_gather.register_fake
def _fake_wait_and_gather(
    dir_meta, state_reads, device_pool, active_count, active_reads, staging, layer_scales, local_ids_dep, pred_order_dep,
    layer, num_experts, slab_bytes, b_w1, b_w2, b_w1s, b_w2s, cache_dir,
) -> None:
    pass


@torch.library.custom_op(
    "flare::tiered_moe_embed_prefetch",
    mutates_args=("dir_meta", "pred_tok"),
)
def _op_embed_prefetch(
    dir_meta: torch.Tensor,
    state_reads: list[torch.Tensor],
    pred_tok: torch.Tensor,
    pred_reads: list[torch.Tensor],
    embedding: torch.Tensor,
    num_valid_tokens: torch.Tensor | None,
    fc1_w: torch.Tensor,
    fc1_b: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_b: torch.Tensor,
    w_router_tgt: torch.Tensor,
    bias_tgt: torch.Tensor | None,
    target_layer: int,
    m_dma: int,
    m_nvme: int,
    spec_width: int,
    is_sigmoid: int,
    max_bg_inflight: int,
    gamma_e: float,
    cal_alpha: float,
    cal_beta: float,
    use_calibrated: int,
    top_k_margin: int,
    cache_dir: str,
) -> None:
    _kernel_mod(cache_dir).tiered_moe_embed_prefetch(
        state_reads[0], state_reads[1], dir_meta,
        state_reads[2], state_reads[3],
        state_reads[4], state_reads[5], state_reads[6], state_reads[7],
        state_reads[8], state_reads[9], state_reads[10],
        state_reads[11],
        state_reads[12], state_reads[13], state_reads[14], state_reads[15], state_reads[16],
        state_reads[17], state_reads[18], state_reads[19], state_reads[20],
        embedding, num_valid_tokens, pred_tok, pred_reads[0],
        fc1_w, fc1_b, fc2_w, fc2_b,
        w_router_tgt, bias_tgt,
        target_layer, m_dma, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
        gamma_e, cal_alpha, cal_beta, use_calibrated, top_k_margin,
    )


@_op_embed_prefetch.register_fake
def _fake_embed_prefetch(
    dir_meta, state_reads, pred_tok, pred_reads, embedding, num_valid_tokens,
    fc1_w, fc1_b, fc2_w, fc2_b, w_router_tgt, bias_tgt,
    target_layer, m_dma, m_nvme, spec_width, is_sigmoid, max_bg_inflight,
    gamma_e, cal_alpha, cal_beta, use_calibrated, top_k_margin, cache_dir,
) -> None:
    pass


# ==================== ShadowRecurDepthAttn Checkpoint Schema ====================

DEFAULT_PREDICTOR_REPOSITORY = "local-inference-lab/hyperflare-offload-predictors"
DEFAULT_PREDICTOR_REVISION = "1ce9d152dbce94db317fa7314e11530b0d27520d"
DEFAULT_PREDICTOR_MODELS: frozenset[str] = frozenset({"glm53", "qwen38", "deepseek41"})

MAX_SUPPORTED_EXPERTS = 1024
MAX_SHADOW_LAYERS = 128
SHADOW_ATTN_DIM = 256


def parse_hf_weights_uri(spec: str) -> tuple[str, str, str | None] | None:
    """Parse ``hf://<owner>/<repo>/<filename>[@<revision>]`` into ``(repo_id, filename, revision)``.

    Returns ``None`` for ordinary filesystem paths that do not start with ``hf://``.
    """
    if not spec.startswith("hf://"):
        return None
    rest = spec[len("hf://"):]
    revision: str | None = None
    if "@" in rest:
        rest, rev = rest.rsplit("@", 1)
        if not rev:
            raise ValueError(f"empty revision in Hugging Face predictor URI {spec!r}")
        revision = rev
    parts = [p for p in rest.split("/") if p]
    if len(parts) < 3:
        raise ValueError(
            f"Hugging Face predictor URI {spec!r} must have the form "
            "'hf://<owner>/<repo>/<filename>[@<revision>]'"
        )
    repo_id = f"{parts[0]}/{parts[1]}"
    filename = "/".join(parts[2:])
    return repo_id, filename, revision


def resolve_predictor_weights(
    predictor_mode: str,
    predictor_weights: str | Path | None,
    *,
    model_tag: str | None = None,
    hub_cache: Path | str | None = None,
) -> Path | None:
    """Resolve local or Hugging Face predictor weights into a local safetensors path.

    - Explicit local paths are returned as-is without network access.
    - Explicit ``hf://<owner>/<repo>/<filename>[@<revision>]`` URIs download the named
      file into ``hub_cache``.
    - When ``predictor_weights`` is omitted and ``predictor_mode == "learned"``, fetches
      ``{model_tag}/model.safetensors`` from :data:`DEFAULT_PREDICTOR_REPOSITORY` at
      :data:`DEFAULT_PREDICTOR_REVISION`.
    - When ``predictor_weights`` is omitted and ``predictor_mode`` is ``"direct"`` or
      ``"none"``, returns ``None`` without network access.
    """
    if predictor_weights is not None:
        spec_str = str(predictor_weights)
        parsed = parse_hf_weights_uri(spec_str)
        if parsed is None:
            return Path(spec_str)
        repo_id, filename, revision = parsed
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=None if hub_cache is None else str(hub_cache),
        )
        return Path(downloaded)
    if predictor_mode == "learned":
        if model_tag is None or model_tag not in DEFAULT_PREDICTOR_MODELS:
            raise ValueError(
                f"no published offload predictor for model {model_tag!r}; "
                "pass --offload-predictor-weights PATH"
            )
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=DEFAULT_PREDICTOR_REPOSITORY,
            filename=f"{model_tag}/model.safetensors",
            revision=DEFAULT_PREDICTOR_REVISION,
            cache_dir=None if hub_cache is None else str(hub_cache),
        )
        return Path(downloaded)
    return None

SHADOW_SHARED_KEYS: tuple[str, ...] = (
    "shared.p_in", "shared.e_up",
    "shared.gru_ns", "shared.gru_nu",
    "shared.gru_gz_w", "shared.gru_gz_b",
    "shared.gru_gr_w", "shared.gru_gr_b",
    "shared.gru_gc_w", "shared.gru_gc_b",
    "shared.da_nw", "shared.da_qw", "shared.da_kvw", "shared.da_ow",
    *(
        f"shared.b{bi}.{suf}"
        for bi in range(4)
        for suf in ("nw", "gw", "gb", "uw", "ub", "dw")
    ),
    *(f"shared.nv.{suf}" for suf in ("nw", "gw", "gb", "uw", "ub", "dw")),
)
SHADOW_LAYER_REQUIRED_KEYS: tuple[str, ...] = (
    "lora_a", "lora_b", "p_in_b", "e_emb", "film_g", "film_b", "q_dma_w", "q_dma_b",
)
SHADOW_LAYER_NVME_KEYS: tuple[str, ...] = (
    "nv_film_g", "nv_film_b", "q_nvme_w", "q_nvme_b",
)
SHADOW_LAYER_KEYS: tuple[str, ...] = (*SHADOW_LAYER_REQUIRED_KEYS, *SHADOW_LAYER_NVME_KEYS)
SHADOW_LAYER_QUANT_KEYS: frozenset[str] = frozenset({"lora_a", "lora_b", "e_emb", "q_dma_w", "q_nvme_w"})
EMBED_RESHAPER_KEYS: tuple[str, ...] = ("fc1_w", "fc1_b", "fc2_w", "fc2_b")


def quantize_rowwise_int8_packed(weight: torch.Tensor) -> torch.Tensor:
    """Quantize a 2D matrix ``[M, K]`` (``K % 16 == 0``) into ``[M, K + 16]`` int8 with FP32 row scales.

    Bytes ``[0..K)`` hold symmetric signed int8 weights and bytes ``[K..K+4)`` hold the
    little-endian float32 scale for each row, keeping every row 16-byte aligned for ``uint4`` loads.
    """
    if weight.ndim != 2 or weight.shape[1] < 16 or (weight.shape[1] % 16) != 0:
        raise ValueError(f"rowwise INT8 packing requires 2D tensor with K % 16 == 0, got {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    wf = weight.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0).contiguous()
    q = torch.round(wf / scale).clamp(-127.0, 127.0).to(torch.int8)
    packed = torch.zeros((rows, cols + 16), dtype=torch.int8, device=weight.device)
    packed[:, :cols] = q
    packed[:, cols : cols + 4] = scale.view(torch.int8)
    return packed


def validate_offload_checkpoint(
    raw: Mapping[str, torch.Tensor],
    *,
    num_layers: int,
    num_experts: int,
    hidden_size: int,
    require_shadow_recur: bool,
) -> dict[str, int]:
    """Validate knapsack and ShadowRecurDepthAttn checkpoint keys and tensor shapes."""
    def _expect_shape(key: str, expected: tuple[int, ...]) -> None:
        actual = tuple(raw[key].shape)
        if actual != expected:
            raise ValueError(f"predictor checkpoint tensor {key!r} has shape {actual}, expected {expected}")

    allowed_keys: set[str] = {
        "knapsack.layer_weights",
        "knapsack.priority_order",
        "predictor.k_dma",
        "predictor.k_nvme",
    }
    if "knapsack.layer_weights" in raw:
        _expect_shape("knapsack.layer_weights", (num_layers,))
    if "knapsack.priority_order" in raw:
        _expect_shape("knapsack.priority_order", (num_layers, num_experts))
    for horizon_key in ("predictor.k_dma", "predictor.k_nvme"):
        if horizon_key in raw and raw[horizon_key].numel() < 1:
            raise ValueError(f"predictor checkpoint tensor {horizon_key!r} must have at least 1 element")

    if not require_shadow_recur:
        return {"d_model": 0, "e_dim": 0, "d_attn": 0, "max_embed_r": 0}

    if num_layers <= 1 or num_layers > MAX_SHADOW_LAYERS:
        raise ValueError(f"ShadowRecurDepthAttn requires 2 <= num_layers <= {MAX_SHADOW_LAYERS}, got {num_layers}")
    if num_experts <= 0 or num_experts > MAX_SUPPORTED_EXPERTS:
        raise ValueError(
            f"ShadowRecurDepthAttn requires 1 <= num_experts <= {MAX_SUPPORTED_EXPERTS}, got {num_experts}"
        )
    if hidden_size <= 0 or (hidden_size % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn requires hidden_size to be a positive multiple of 8, got {hidden_size}")

    missing_shared = [k for k in SHADOW_SHARED_KEYS if k not in raw]
    if missing_shared:
        preview = ", ".join(missing_shared[:5])
        suffix = f" (+{len(missing_shared) - 5} more)" if len(missing_shared) > 5 else ""
        raise ValueError(
            f"predictor checkpoint is not a valid ShadowRecurDepthAttn file; missing shared tensors: {preview}{suffix}"
        )
    allowed_keys.update(SHADOW_SHARED_KEYS)

    p_in_shape = tuple(raw["shared.p_in"].shape)
    if len(p_in_shape) != 2 or p_in_shape[1] != hidden_size:
        raise ValueError(
            f"predictor checkpoint tensor 'shared.p_in' has shape {p_in_shape}, expected (D, {hidden_size})"
        )
    d_model = int(p_in_shape[0])
    if d_model <= 0 or d_model > 1024 or (d_model % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn d_model must be a multiple of 8 in (0, 1024], got {d_model}")

    e_up_shape = tuple(raw["shared.e_up"].shape)
    if len(e_up_shape) != 2 or e_up_shape[0] != d_model:
        raise ValueError(
            f"predictor checkpoint tensor 'shared.e_up' has shape {e_up_shape}, expected ({d_model}, E_dim)"
        )
    e_dim = int(e_up_shape[1])
    if e_dim <= 0 or e_dim > 512 or (e_dim % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn e_dim must be a multiple of 8 in (0, 512], got {e_dim}")

    for k in ("shared.gru_ns", "shared.gru_nu", "shared.gru_gz_b", "shared.gru_gr_b", "shared.gru_gc_b", "shared.da_nw"):
        _expect_shape(k, (d_model,))
    for k in ("shared.gru_gz_w", "shared.gru_gr_w", "shared.gru_gc_w"):
        _expect_shape(k, (d_model, 2 * d_model))
    _expect_shape("shared.da_qw", (SHADOW_ATTN_DIM, d_model))
    _expect_shape("shared.da_kvw", (2 * SHADOW_ATTN_DIM, d_model))
    _expect_shape("shared.da_ow", (d_model, SHADOW_ATTN_DIM))
    for prefix in ("shared.b0", "shared.b1", "shared.b2", "shared.b3", "shared.nv"):
        for suf in ("nw", "gb", "ub"):
            _expect_shape(f"{prefix}.{suf}", (d_model,))
        for suf in ("gw", "uw", "dw"):
            _expect_shape(f"{prefix}.{suf}", (d_model, d_model))

    for l in range(num_layers - 1):
        missing_req = [f"L{l}.{k}" for k in SHADOW_LAYER_REQUIRED_KEYS if f"L{l}.{k}" not in raw]
        if missing_req:
            raise ValueError(
                f"predictor checkpoint missing required ShadowRecurDepthAttn layer tensors for L{l}: "
                f"{', '.join(missing_req)}"
            )
        allowed_keys.update(f"L{l}.{k}" for k in SHADOW_LAYER_REQUIRED_KEYS)
        allowed_keys.add(f"L{l}.meta")

        lora_a_shape = tuple(raw[f"L{l}.lora_a"].shape)
        if len(lora_a_shape) != 2 or lora_a_shape[1] != hidden_size:
            raise ValueError(
                f"predictor checkpoint tensor 'L{l}.lora_a' has shape {lora_a_shape}, expected (R_in, {hidden_size})"
            )
        r_in = int(lora_a_shape[0])
        if r_in <= 0 or r_in > 512 or (r_in % 8) != 0:
            raise ValueError(f"ShadowRecurDepthAttn L{l}.lora_a rank must be a multiple of 8 in (0, 512], got {r_in}")
        _expect_shape(f"L{l}.lora_b", (d_model, r_in))
        _expect_shape(f"L{l}.p_in_b", (d_model,))
        _expect_shape(f"L{l}.e_emb", (num_experts, e_dim))
        _expect_shape(f"L{l}.film_g", (4, d_model))
        _expect_shape(f"L{l}.film_b", (4, d_model))
        _expect_shape(f"L{l}.q_dma_w", (num_experts, d_model))
        _expect_shape(f"L{l}.q_dma_b", (num_experts,))

        nvme_present = [k for k in SHADOW_LAYER_NVME_KEYS if f"L{l}.{k}" in raw]
        if nvme_present and len(nvme_present) != len(SHADOW_LAYER_NVME_KEYS):
            missing_nv = [f"L{l}.{k}" for k in SHADOW_LAYER_NVME_KEYS if f"L{l}.{k}" not in raw]
            raise ValueError(
                f"predictor checkpoint has partial NVMe horizon tensors for L{l}; missing: {', '.join(missing_nv)}"
            )
        if nvme_present:
            allowed_keys.update(f"L{l}.{k}" for k in SHADOW_LAYER_NVME_KEYS)
            _expect_shape(f"L{l}.nv_film_g", (d_model,))
            _expect_shape(f"L{l}.nv_film_b", (d_model,))
            _expect_shape(f"L{l}.q_nvme_w", (num_experts, d_model))
            _expect_shape(f"L{l}.q_nvme_b", (num_experts,))

        meta_k = f"L{l}.meta"
        if meta_k in raw and (raw[meta_k].ndim != 1 or raw[meta_k].numel() < 6):
            raise ValueError(
                f"predictor checkpoint tensor {meta_k!r} has shape {tuple(raw[meta_k].shape)}, expected 1D with >= 6 elements"
            )

    max_embed_r = 0
    for el in (0, 1, 2, 3):
        if el >= num_layers:
            continue
        prefix = f"embed_L{el}."
        if not any(k.startswith(prefix) for k in raw):
            continue
        missing_emb = [f"{prefix}{k}" for k in EMBED_RESHAPER_KEYS if f"{prefix}{k}" not in raw]
        if missing_emb:
            raise ValueError(f"predictor checkpoint missing Embed-Reshaper tensors: {', '.join(missing_emb)}")
        allowed_keys.update(f"{prefix}{k}" for k in EMBED_RESHAPER_KEYS)
        allowed_keys.add(f"{prefix}meta")

        fc1_shape = tuple(raw[f"{prefix}fc1_w"].shape)
        if len(fc1_shape) != 2 or fc1_shape[1] != hidden_size:
            raise ValueError(
                f"predictor checkpoint tensor '{prefix}fc1_w' has shape {fc1_shape}, expected (R_e, {hidden_size})"
            )
        r_e = int(fc1_shape[0])
        if r_e <= 0 or r_e > 1024 or (r_e % 8) != 0:
            raise ValueError(f"Embed-Reshaper '{prefix}fc1_w' rank must be a multiple of 8 in (0, 1024], got {r_e}")
        _expect_shape(f"{prefix}fc1_b", (r_e,))
        _expect_shape(f"{prefix}fc2_w", (num_experts, r_e))
        _expect_shape(f"{prefix}fc2_b", (num_experts,))
        if f"{prefix}meta" in raw and (raw[f"{prefix}meta"].ndim != 1 or raw[f"{prefix}meta"].numel() < 3):
            raise ValueError(
                f"predictor checkpoint tensor '{prefix}meta' has shape {tuple(raw[f'{prefix}meta'].shape)}, "
                f"expected 1D with >= 3 elements"
            )
        max_embed_r = max(max_embed_r, r_e)

    unexpected = sorted(set(raw.keys()) - allowed_keys)
    if unexpected:
        preview = ", ".join(unexpected[:5])
        suffix = f" (+{len(unexpected) - 5} more)" if len(unexpected) > 5 else ""
        raise ValueError(f"predictor checkpoint contains unsupported tensors: {preview}{suffix}")

    return {"d_model": d_model, "e_dim": e_dim, "d_attn": SHADOW_ATTN_DIM, "max_embed_r": max_embed_r}


# ==================== Configuration, Packer, Runtime, and Drop-in Module ====================


ROUTER_SCORE_MODES: dict[str, int] = {
    "softmax": 0,
    "sigmoid": 1,
    "sqrtsoftplus": 2,
}


@dataclass(frozen=True)
class TieredMoeConfig:
    """Model-agnostic geometry and predictor configuration for 3-tier MoE offload."""

    num_layers: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    extents_dir: Path
    predictor_mode: str = "none"  # "learned", "direct", or "none"
    predictor_weights_path: Path | None = None
    s_active_decode: int = 96
    s_active_prefill: int = 128
    max_decode_tokens: int = 8
    is_sigmoid_router: bool = False
    router_score_mode: str | None = None  # "softmax", "sigmoid", or "sqrtsoftplus"
    k_dma: int = 2
    k_nvme: int = 4
    rank: int = 0
    world_size: int = 1
    ring_capacity: int = DEFAULT_RING_CAPACITY
    completion_slots: int = DEFAULT_COMPLETION_SLOTS
    max_host_pool_bytes: int = 0
    channel_name: str = "tiered_moe"
    max_bg_inflight: int = 48

    def __post_init__(self) -> None:
        if self.predictor_mode not in ("learned", "direct", "none"):
            raise ValueError(f"unsupported predictor_mode {self.predictor_mode!r}")
        if self.predictor_mode == "learned" and self.predictor_weights_path is None:
            raise ValueError("predictor_mode='learned' requires predictor_weights_path")
        if self.router_score_mode is None:
            object.__setattr__(self, "router_score_mode", "sigmoid" if self.is_sigmoid_router else "softmax")
        elif self.router_score_mode not in ROUTER_SCORE_MODES:
            raise ValueError(f"unsupported router_score_mode {self.router_score_mode!r}")
        if self.world_size <= 0 or not (0 <= self.rank < self.world_size):
            raise ValueError(f"invalid tensor-parallel rank/world_size: rank={self.rank}, world_size={self.world_size}")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.num_experts <= 0 or self.num_experts > MAX_SUPPORTED_EXPERTS:
            raise ValueError(f"num_experts must be in [1, {MAX_SUPPORTED_EXPERTS}], got {self.num_experts}")
        if self.s_active_decode <= 0 or self.s_active_prefill <= 0:
            raise ValueError("staging capacities must be positive")
        if self.s_active_max > 256:
            raise ValueError("staging capacity must not exceed 256")
        if self.max_decode_tokens <= 0:
            raise ValueError("max_decode_tokens must be positive")

    @property
    def router_score_code(self) -> int:
        assert self.router_score_mode is not None
        return ROUTER_SCORE_MODES[self.router_score_mode]

    @property
    def s_active_max(self) -> int:
        return max(self.s_active_decode, self.s_active_prefill)


@dataclass(frozen=True)
class _RepresentationSpec:
    """Metadata needed to reconstruct a b12x repacked representation on the shared staging buffer."""

    rep_cls: type
    quant_mode: str
    layout: Any
    val_cls: type
    field_names: tuple[str, str, str, str]  # (w1, w2, w1s, w2s) attribute names on val_cls
    has_global_scales: bool
    workspace_spec: tuple[tuple[int, ...], torch.dtype] | None
    scalar_meta: dict[str, Any]


@dataclass(frozen=True)
class ExpertSlabLayout:
    """Byte geometry of one 4 KiB-aligned packed 4-tensor b12x FP4 expert slab."""

    b_w1: int
    b_w2: int
    b_w1s: int
    b_w2s: int
    slab_bytes: int
    w1_shape: tuple[int, ...]
    w2_shape: tuple[int, ...]
    w1s_shape: tuple[int, ...]
    w2s_shape: tuple[int, ...]
    w1_dtype: torch.dtype
    w2_dtype: torch.dtype
    w1s_dtype: torch.dtype
    w2s_dtype: torch.dtype
    template_outer_plan: Any
    template_impl_plan: Any
    template_impl_type: type
    template_rep_spec: _RepresentationSpec | None = None


@weight_container(("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas"))
@dataclass(frozen=True)
class OffloadedLayerScales:
    """Tiny resident per-expert FP32 scales kept in VRAM (~8 KiB per layer).

    Carries its MoE layer index and a private back-reference to the bound
    :class:`TieredMoeRuntime` so shared ``PreparedRoutedExperts`` dispatches
    automatically without threading offload handles through recipe layers.
    """

    _is_offloaded_layer_scales: ClassVar[bool] = True

    a1_gscale: torch.Tensor
    w1_alphas: torch.Tensor
    a2_gscale: torch.Tensor
    w2_alphas: torch.Tensor
    num_experts: int
    hidden_size: int
    intermediate_size: int
    layer: int = -1

    @property
    def runtime(self) -> TieredMoeRuntime | None:
        return getattr(self, "_runtime", None)

    def bind_runtime(self, runtime: TieredMoeRuntime) -> None:
        object.__setattr__(self, "_runtime", runtime)


class TieredExpertExtentPacker:
    """Streams one MoE layer at a time into 4 KiB-aligned external extent segments.

    Reuses previously serialized segments when ``extents_manifest.json`` matches
    the layer count, expert count, and slab byte geometry.
    """

    def __init__(self, config: TieredMoeConfig) -> None:
        self.config = config
        self.extents_dir = Path(config.extents_dir)
        self.extents_dir.mkdir(parents=True, exist_ok=True)
        self.layout: ExpertSlabLayout | None = None
        self.layer_scales: list[OffloadedLayerScales] = []
        self._reuse_existing = False
        self._manifest_path = self.extents_dir / "extents_manifest.json"
        self._dir_path = self.extents_dir / "directory.bin"
        self._scales_path = self.extents_dir / "layer_scales.pt"
        self._cached_scales_cpu: list[dict[str, torch.Tensor]] | None = None
        self._scales_to_save: list[dict[str, torch.Tensor]] = []
        self._seg_paths: list[Path] = []
        self._cur_seg_file: Any = None
        self._cur_seg_idx = -1
        self._cur_seg_offset = 0
        self._dir_entries: list[tuple[int, int, int]] = []
        self._finalized = False

    def _check_existing(self, layout: ExpertSlabLayout) -> bool:
        if not (self._manifest_path.exists() and self._dir_path.exists()):
            return False
        try:
            meta = json.loads(self._manifest_path.read_text())
        except Exception:
            return False
        if (
            meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("intermediate_size", self.config.intermediate_size) != self.config.intermediate_size
            or meta.get("rank", 0) != self.config.rank
            or meta.get("world_size", 1) != self.config.world_size
            or meta.get("slab_bytes") != layout.slab_bytes
            or meta.get("b_w1") != layout.b_w1
            or meta.get("b_w2") != layout.b_w2
            or meta.get("b_w1s") != layout.b_w1s
            or meta.get("b_w2s") != layout.b_w2s
        ):
            return False
        segs = [self.extents_dir / name for name in meta.get("segments", ())]
        if not segs or not all(p.exists() for p in segs):
            return False
        expected_dir_bytes = self.config.num_layers * self.config.num_experts * 24
        if self._dir_path.stat().st_size != expected_dir_bytes:
            return False
        if self._scales_path.exists():
            try:
                loaded = torch.load(self._scales_path, map_location="cpu", weights_only=True)
                if isinstance(loaded, list) and len(loaded) == self.config.num_layers:
                    self._cached_scales_cpu = loaded
            except Exception:
                self._cached_scales_cpu = None
        self._seg_paths = segs
        return True

    def can_reuse_cached_scales(self, layer_idx: int) -> bool:
        """Return True when segments and layer scales are already verified on disk (layer_idx >= 1)."""
        return (
            layer_idx > 0
            and self._reuse_existing
            and self._cached_scales_cpu is not None
            and self.layout is not None
        )

    def load_cached_layer(self, layer_idx: int, *, device: torch.device) -> OffloadedLayerScales:
        """Fast-path layer ingest when verified external extents and layer scales already exist."""
        if not self.can_reuse_cached_scales(layer_idx):
            raise RuntimeError(f"cached layer scales unavailable for layer {layer_idx}")
        if layer_idx != len(self.layer_scales):
            raise ValueError(f"layers must be ingested in order: expected {len(self.layer_scales)}, got {layer_idx}")
        assert self._cached_scales_cpu is not None and self.layout is not None
        entry = self._cached_scales_cpu[layer_idx]
        scales = OffloadedLayerScales(
            a1_gscale=persistent_copy(entry["a1_gscale"].to(device=device, dtype=torch.float32).contiguous()),
            w1_alphas=persistent_copy(entry["w1_alphas"].to(device=device, dtype=torch.float32).contiguous()),
            a2_gscale=persistent_copy(entry["a2_gscale"].to(device=device, dtype=torch.float32).contiguous()),
            w2_alphas=persistent_copy(entry["w2_alphas"].to(device=device, dtype=torch.float32).contiguous()),
            num_experts=self.config.num_experts,
            hidden_size=self.config.hidden_size,
            intermediate_size=self.config.intermediate_size,
            layer=layer_idx,
        )
        for t in (scales.a1_gscale, scales.w1_alphas, scales.a2_gscale, scales.w2_alphas):
            record_numeric_tensor(t)
        self.layer_scales.append(scales)
        return scales

    def load_or_ingest(
        self,
        layer_idx: int,
        load_fn: Callable[[], fused_moe.PreparedExperts],
        *,
        device: torch.device,
    ) -> OffloadedLayerScales:
        """Reuse verified cached scales or stream-load, pack, and release one MoE layer."""
        if self.can_reuse_cached_scales(layer_idx):
            return self.load_cached_layer(layer_idx, device=device)
        with temporary_expert_loading():
            full_experts = load_fn()
        try:
            return self.ingest_layer(layer_idx, full_experts, device=device)
        finally:
            del full_experts
            torch.cuda.empty_cache()

    def _open_next_segment(self) -> None:
        if self._cur_seg_file is not None:
            self._cur_seg_file.close()
        self._cur_seg_idx += 1
        seg_path = self.extents_dir / f"seg_{self._cur_seg_idx:03d}.bin"
        self._seg_paths.append(seg_path)
        self._cur_seg_file = seg_path.open("wb")
        self._cur_seg_offset = 0

    def ingest_layer(
        self, layer_idx: int, prepared: fused_moe.PreparedExperts, *, device: torch.device,
    ) -> OffloadedLayerScales:
        """Extract resident scales, write packed 4 KiB-aligned slabs for one layer, and let caller free GPU weights."""
        if layer_idx != len(self.layer_scales):
            raise ValueError(f"layers must be ingested in order: expected {len(self.layer_scales)}, got {layer_idx}")
        impl = prepared._impl
        if (
            impl.nvfp4_csf is not None
            or getattr(impl, "mxfp4_csf", None) is not None
            or getattr(impl, "mxfp4_csf_inline", None) is not None
        ):
            raise ValueError("tiered MoE packer requires unpacked 4-tensor b12x FP4 PreparedExperts (no CSF scales)")

        rep_spec: _RepresentationSpec | None = None
        if impl.representation is not None:
            rep = impl.representation
            rep_val = getattr(rep, "value", None)
            field_names: tuple[str, str, str, str] | None = None
            for candidate in (("w13_rp", "w2_rp", "w13_sfb", "w2_sfb"), ("w13", "w2", "w13_scale", "w2_scale")):
                if rep_val is not None and all(hasattr(rep_val, attr) for attr in candidate):
                    field_names = candidate
                    break
            if field_names is None:
                raise ValueError(
                    f"unsupported prepared expert representation {type(rep_val).__name__}; "
                    "expected 4-tensor repacked weights aliasing w1_fp4/w2_fp4/w1_blockscale/w2_blockscale"
                )
            if (
                getattr(rep_val, field_names[0]).data_ptr() != impl.w1_fp4.data_ptr()
                or getattr(rep_val, field_names[1]).data_ptr() != impl.w2_fp4.data_ptr()
                or getattr(rep_val, field_names[2]).data_ptr() != impl.w1_blockscale.data_ptr()
                or getattr(rep_val, field_names[3]).data_ptr() != impl.w2_blockscale.data_ptr()
            ):
                raise ValueError(
                    "repacked expert representation must alias w1_fp4, w2_fp4, w1_blockscale, and w2_blockscale"
                )
            has_global_scales = (
                hasattr(rep_val, "w13_global_scale")
                and hasattr(rep_val, "w2_global_scale")
                and isinstance(rep_val.w13_global_scale, torch.Tensor)
                and isinstance(rep_val.w2_global_scale, torch.Tensor)
            )
            ws = getattr(rep_val, "workspace", None)
            workspace_spec = (tuple(ws.shape), ws.dtype) if isinstance(ws, torch.Tensor) else None
            skip_fields = {*field_names, "num_experts", "w13_global_scale", "w2_global_scale", "workspace"}
            scalar_meta = {
                k: v for k, v in vars(rep_val).items()
                if k not in skip_fields and not isinstance(v, torch.Tensor)
            }
            rep_spec = _RepresentationSpec(
                rep_cls=type(rep),
                quant_mode=rep.quant_mode,
                layout=rep.layout,
                val_cls=type(rep_val),
                field_names=field_names,
                has_global_scales=has_global_scales,
                workspace_spec=workspace_spec,
                scalar_meta=scalar_meta,
            )

        w1 = impl.w1_fp4.contiguous()
        w2 = impl.w2_fp4.contiguous()
        w1s = impl.w1_blockscale.contiguous()
        w2s = impl.w2_blockscale.contiguous()
        E = int(w1.shape[0])
        if E != self.config.num_experts:
            raise ValueError(f"expert count mismatch at layer {layer_idx}: expected {self.config.num_experts}, got {E}")

        b_w1 = w1[0].numel() * w1.element_size()
        b_w2 = w2[0].numel() * w2.element_size()
        b_w1s = w1s[0].numel() * w1s.element_size()
        b_w2s = w2s[0].numel() * w2s.element_size()
        if any(b % 16 != 0 for b in (b_w1, b_w2, b_w1s, b_w2s)):
            raise ValueError(f"per-expert tensor sizes must be 16-byte aligned: {(b_w1, b_w2, b_w1s, b_w2s)}")
        raw_total = b_w1 + b_w2 + b_w1s + b_w2s
        slab_bytes = _round_up(raw_total, ALIGN_4K)

        if self.layout is None:
            self.layout = ExpertSlabLayout(
                b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, slab_bytes=slab_bytes,
                w1_shape=tuple(w1.shape[1:]), w2_shape=tuple(w2.shape[1:]),
                w1s_shape=tuple(w1s.shape[1:]), w2s_shape=tuple(w2s.shape[1:]),
                w1_dtype=w1.dtype, w2_dtype=w2.dtype, w1s_dtype=w1s.dtype, w2s_dtype=w2s.dtype,
                template_outer_plan=prepared.plan, template_impl_plan=impl.plan, template_impl_type=type(impl),
                template_rep_spec=rep_spec,
            )
            self._reuse_existing = self._check_existing(self.layout)

        # Persist tiny FP32 per-expert scales in VRAM (~8 KiB/layer)
        scales = OffloadedLayerScales(
            a1_gscale=persistent_copy(impl.a1_gscale.detach().to(device=device, dtype=torch.float32).contiguous()),
            w1_alphas=persistent_copy(impl.w1_alphas.detach().to(device=device, dtype=torch.float32).contiguous()),
            a2_gscale=persistent_copy(impl.a2_gscale.detach().to(device=device, dtype=torch.float32).contiguous()),
            w2_alphas=persistent_copy(impl.w2_alphas.detach().to(device=device, dtype=torch.float32).contiguous()),
            num_experts=prepared.num_experts,
            hidden_size=prepared.hidden_size,
            intermediate_size=prepared.intermediate_size,
            layer=layer_idx,
        )
        for t in (scales.a1_gscale, scales.w1_alphas, scales.a2_gscale, scales.w2_alphas):
            record_numeric_tensor(t)
        self.layer_scales.append(scales)
        if not self._reuse_existing or self._cached_scales_cpu is None:
            self._scales_to_save.append({
                "a1_gscale": scales.a1_gscale.detach().cpu(),
                "w1_alphas": scales.w1_alphas.detach().cpu(),
                "a2_gscale": scales.a2_gscale.detach().cpu(),
                "w2_alphas": scales.w2_alphas.detach().cpu(),
            })

        if not self._reuse_existing:
            if self._cur_seg_file is None or (self._cur_seg_offset + E * slab_bytes > SEGMENT_TARGET_BYTES and self._cur_seg_offset > 0):
                self._open_next_segment()

            w1_cpu = w1.reshape(-1).view(torch.uint8).reshape(E, b_w1).cpu()
            w2_cpu = w2.reshape(-1).view(torch.uint8).reshape(E, b_w2).cpu()
            w1s_cpu = w1s.reshape(-1).view(torch.uint8).reshape(E, b_w1s).cpu()
            w2s_cpu = w2s.reshape(-1).view(torch.uint8).reshape(E, b_w2s).cpu()
            packed = torch.zeros((E, slab_bytes), dtype=torch.uint8)
            packed[:, 0:b_w1].copy_(w1_cpu)
            packed[:, b_w1 : b_w1 + b_w2].copy_(w2_cpu)
            packed[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1s_cpu)
            packed[:, b_w1 + b_w2 + b_w1s : raw_total].copy_(w2s_cpu)

            self._cur_seg_file.write(memoryview(packed.numpy()))
            for e in range(E):
                self._dir_entries.append((self._cur_seg_idx, self._cur_seg_offset + e * slab_bytes, slab_bytes))
            self._cur_seg_offset += E * slab_bytes

        return scales

    def finalize(self) -> tuple[Path, tuple[Path, ...], ExpertSlabLayout]:
        """Flush segment files and write the packed 24-byte little-endian directory."""
        if self._finalized:
            assert self.layout is not None
            return self._dir_path, tuple(self._seg_paths), self.layout
        if self.layout is None or len(self.layer_scales) != self.config.num_layers:
            raise RuntimeError(f"expected {self.config.num_layers} ingested layers, found {len(self.layer_scales)}")
        if not self._reuse_existing:
            if self._cur_seg_file is not None:
                self._cur_seg_file.flush()
                self._cur_seg_file.close()
                self._cur_seg_file = None
            with self._dir_path.open("wb") as df:
                for seg_idx, rel_off, nbytes in self._dir_entries:
                    df.write(struct.pack("<IIQQ", seg_idx, 0, rel_off, nbytes))
            self._manifest_path.write_text(json.dumps({
                "num_layers": self.config.num_layers,
                "num_experts": self.config.num_experts,
                "intermediate_size": self.config.intermediate_size,
                "rank": self.config.rank,
                "world_size": self.config.world_size,
                "slab_bytes": self.layout.slab_bytes,
                "b_w1": self.layout.b_w1,
                "b_w2": self.layout.b_w2,
                "b_w1s": self.layout.b_w1s,
                "b_w2s": self.layout.b_w2s,
                "segments": [p.name for p in self._seg_paths],
            }, indent=2))
        if len(self._scales_to_save) == self.config.num_layers and not self._scales_path.exists():
            torch.save(self._scales_to_save, self._scales_path)
        self._finalized = True
        return self._dir_path, tuple(self._seg_paths), self.layout


def _create_dedicated_stream(device: torch.device) -> tuple[int, Any]:
    """Create a high-priority non-blocking CUDA stream outside PyTorch's round-robin pool."""
    from cuda.bindings import driver as cuda

    with torch.cuda.device(device):
        pstatus, _least, greatest = cuda.cuCtxGetStreamPriorityRange()
        if pstatus == cuda.CUresult.CUDA_SUCCESS and greatest < 0:
            status, handle = cuda.cuStreamCreateWithPriority(
                cuda.CUstream_flags.CU_STREAM_NON_BLOCKING, greatest,
            )
        else:
            status, handle = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cannot create tiered MoE prefetch stream: {status}")
    return int(handle), handle


class TieredMoeRuntime:
    """Owns Helios AsyncTransfer pools, 3-tier GPU directory, predictors, and shared staging buffer."""

    def __init__(
        self,
        config: TieredMoeConfig,
        packer: TieredExpertExtentPacker,
        *,
        router_weights: tuple[torch.Tensor, ...],
        router_biases: tuple[torch.Tensor | None, ...] | None = None,
        device: torch.device,
        kernel_cache: Path,
        core_storage: Any,
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        self.cache_dir = str(Path(kernel_cache).resolve())
        self.dir_path, self.seg_paths, self.layout = packer.finalize()
        self.layer_scales = tuple(packer.layer_scales)
        for scales in self.layer_scales:
            scales.bind_runtime(self)
        self.router_weights = tuple(w.contiguous() for w in router_weights)
        self.router_biases = (
            tuple(b.contiguous() if b is not None else None for b in router_biases)
            if router_biases is not None
            else (None,) * config.num_layers
        )
        self.mod = init_tiered_kernel(Path(self.cache_dir))

        L, E = config.num_layers, config.num_experts
        total_experts = L * E
        slab_bytes = self.layout.slab_bytes
        self.control_bytes = 256 + config.ring_capacity * 64 + config.completion_slots * 8

        # 1. Runtime-sized DEVICE_POOL (back only prep_slots during capture so oversized models export on 1 GPU!)
        prep_slots = min(total_experts, max(config.s_active_max, 64))
        if core_storage is not None:
            self.device_pool = core_storage.device_allocate(
                "tiered_moe_device_pool",
                shape=(prep_slots, slab_bytes),
                dtype=torch.uint8,
                group="DEVICE_POOL",
                maximum=total_experts,
                units=prep_slots,
            )
            self.control_region = core_storage.host_allocate(
                "tiered_moe_control",
                shape=(self.control_bytes,),
                dtype=torch.uint8,
            )
            self.control_region.host_view.zero_()
            self.control_tensor = self.control_region.device_view
            self._owns_control_region = False  # Owned by core_storage.host_regions
        else:
            from b12x.sequence import MappedHostAllocation

            self.device_pool = persistent_zeros((prep_slots, slab_bytes), dtype=torch.uint8, device=self.device)
            self.control_region = MappedHostAllocation((self.control_bytes,), torch.uint8, self.device)
            self.control_region.host_view.zero_()
            self.control_tensor = self.control_region.device_view
            self._owns_control_region = True

        # 2. Persistent completion slots, directory metadata, and startup status buffer
        self.device_completions = persistent_zeros((config.completion_slots,), dtype=torch.int64, device=self.device)
        self.dir_meta = persistent_zeros((16 + 4 * L,), dtype=torch.int64, device=self.device)
        self.init_status = persistent_zeros((1,), dtype=torch.int32, device=self.device)

        # 3. Persistent 3-tier directory state (~10 MiB total across L * E experts and max_slots)
        self.max_vram_slots = total_experts
        self.max_ram_slots = total_experts
        self.vram_slot = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.ram_slot = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.inflight_slot = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.inflight_is_bypass = persistent_zeros((total_experts,), dtype=torch.int32, device=self.device)
        self.inflight_comp = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.inflight_cookie = persistent_zeros((total_experts,), dtype=torch.int64, device=self.device)
        self.ram_inflight_slot = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.ram_inflight_comp = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.ram_inflight_cookie = persistent_zeros((total_experts,), dtype=torch.int64, device=self.device)
        self.admit_score = persistent_zeros((total_experts,), dtype=torch.int32, device=self.device)

        self.vram_owner = persistent_copy(torch.full((self.max_vram_slots,), -1, dtype=torch.int32, device=self.device))
        self.vram_last_use = persistent_zeros((self.max_vram_slots,), dtype=torch.int64, device=self.device)
        self.vram_pin_step = persistent_zeros((self.max_vram_slots,), dtype=torch.int64, device=self.device)
        self.vram_slot_comp = persistent_copy(torch.full((self.max_vram_slots,), -1, dtype=torch.int32, device=self.device))
        self.vram_slot_cookie = persistent_zeros((self.max_vram_slots,), dtype=torch.int64, device=self.device)

        self.ram_owner = persistent_copy(torch.full((self.max_ram_slots,), -1, dtype=torch.int32, device=self.device))
        self.ram_last_use = persistent_zeros((self.max_ram_slots,), dtype=torch.int64, device=self.device)
        self.ram_slot_comp = persistent_copy(torch.full((self.max_ram_slots,), -1, dtype=torch.int32, device=self.device))
        self.ram_slot_cookie = persistent_zeros((self.max_ram_slots,), dtype=torch.int64, device=self.device)

        self.state_tensors: list[torch.Tensor] = [
            self.control_tensor, self.device_completions, self.dir_meta,
            self.vram_slot, self.ram_slot,
            self.inflight_slot, self.inflight_is_bypass, self.inflight_comp, self.inflight_cookie,
            self.ram_inflight_slot, self.ram_inflight_comp, self.ram_inflight_cookie,
            self.admit_score,
            self.vram_owner, self.vram_last_use, self.vram_pin_step, self.vram_slot_comp, self.vram_slot_cookie,
            self.ram_owner, self.ram_last_use, self.ram_slot_comp, self.ram_slot_cookie,
        ]
        self._state_reads: list[torch.Tensor] = [
            t for i, t in enumerate(self.state_tensors) if i != 2
        ]
        for t in self.state_tensors[1:]:
            record_numeric_tensor(t)

        # Validate and load optional knapsack priorities and ShadowRecurDepthAttn / Embed-Reshaper weights
        # before allocating GPU buffers so missing or malformed checkpoints fail fast.
        self.k_dma = config.k_dma
        self.k_nvme = config.k_nvme
        raw_ckpt: dict[str, torch.Tensor] | None = None
        schema_info = {"d_model": 0, "e_dim": 0, "d_attn": 0, "max_embed_r": 0}
        if config.predictor_weights_path is not None:
            weights_path = Path(config.predictor_weights_path)
            if not weights_path.exists():
                raise FileNotFoundError(f"offload predictor weights not found: {weights_path}")
            raw_ckpt = load_file(str(weights_path))
            schema_info = validate_offload_checkpoint(
                raw_ckpt,
                num_layers=L,
                num_experts=E,
                hidden_size=config.hidden_size,
                require_shadow_recur=(config.predictor_mode == "learned"),
            )

        # 4. Small per-step scratch buffers for active list, wait cookies, and predictor intermediates
        S_max = config.s_active_max
        self.active_count = persistent_zeros((1,), dtype=torch.int32, device=self.device)
        self.active_expert_ids = persistent_zeros((S_max,), dtype=torch.int32, device=self.device)
        self.gather_src_slots = persistent_zeros((S_max,), dtype=torch.int32, device=self.device)
        self.wait_comp_slots = persistent_copy(torch.full((S_max,), -1, dtype=torch.int32, device=self.device))
        self.wait_cookies = persistent_zeros((S_max,), dtype=torch.int64, device=self.device)
        self.active_tensors: list[torch.Tensor] = [
            self.active_count, self.active_expert_ids, self.gather_src_slots,
            self.wait_comp_slots, self.wait_cookies,
        ]
        self._active_reads: list[torch.Tensor] = self.active_tensors[1:]
        if config.predictor_mode == "learned":
            d_model = schema_info["d_model"]
            d_feat = max(d_model, schema_info["max_embed_r"], 8)
            self.feat_scratch = persistent_zeros((2, 8, d_feat), dtype=torch.bfloat16, device=self.device)
            self.logits_scratch = persistent_zeros(
                (2 * 8 * E + 4 * 8 * d_model + 2 * 8 * 512,), dtype=torch.float32, device=self.device,
            )
            self.shadow_state = persistent_zeros((8, d_model), dtype=torch.float32, device=self.device)
            self.shadow_kv_cache = persistent_zeros((L, 2, 8, SHADOW_ATTN_DIM), dtype=torch.float32, device=self.device)
        elif config.predictor_mode == "direct":
            self.feat_scratch = persistent_zeros((1,), dtype=torch.bfloat16, device=self.device)
            self.logits_scratch = persistent_zeros((2 * 8 * E,), dtype=torch.float32, device=self.device)
            self.shadow_state = persistent_zeros((1,), dtype=torch.float32, device=self.device)
            self.shadow_kv_cache = persistent_zeros((1,), dtype=torch.float32, device=self.device)
        else:
            self.feat_scratch = persistent_zeros((1,), dtype=torch.bfloat16, device=self.device)
            self.logits_scratch = persistent_zeros((1,), dtype=torch.float32, device=self.device)
            self.shadow_state = persistent_zeros((1,), dtype=torch.float32, device=self.device)
            self.shadow_kv_cache = persistent_zeros((1,), dtype=torch.float32, device=self.device)
        self.pred_num_valid = persistent_zeros((1,), dtype=torch.int32, device=self.device)
        self.pred_scratch: list[torch.Tensor] = [
            self.feat_scratch, self.logits_scratch, self.shadow_state, self.shadow_kv_cache,
            self.pred_num_valid,
        ]
        self._pred_reads: list[torch.Tensor] = self.pred_scratch[1:]
        for t in (*self.active_tensors, *self.pred_scratch):
            record_numeric_tensor(t)

        # 5. ONE shared reusable contiguous S_max PreparedExperts staging buffer for unmodified b12x!
        e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)

        def _alloc_staging(shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
            # Inductor's pattern matcher skips auto_functionalized_v2 nodes whose mutated base
            # tensor uses float8_e8m0fnu. Back those buffers with uint8 for wait_and_gather while
            # exposing the typed view to b12x.
            if e8m0_dtype is not None and dtype == e8m0_dtype:
                raw = persistent_empty(shape, dtype=torch.uint8, device=self.device)
                return raw.view(dtype), raw
            tensor = persistent_empty(shape, dtype=dtype, device=self.device)
            return tensor, tensor

        self.stg_w1, stg_w1_mut = _alloc_staging((S_max, *self.layout.w1_shape), self.layout.w1_dtype)
        self.stg_w2, stg_w2_mut = _alloc_staging((S_max, *self.layout.w2_shape), self.layout.w2_dtype)
        self.stg_w1s, stg_w1s_mut = _alloc_staging((S_max, *self.layout.w1s_shape), self.layout.w1s_dtype)
        self.stg_w2s, stg_w2s_mut = _alloc_staging((S_max, *self.layout.w2s_shape), self.layout.w2s_dtype)
        self.stg_a1g = persistent_copy(torch.ones((S_max,), dtype=torch.float32, device=self.device))
        self.stg_w1a = persistent_copy(torch.ones((S_max,), dtype=torch.float32, device=self.device))
        self.stg_a2g = persistent_copy(torch.ones((S_max,), dtype=torch.float32, device=self.device))
        self.stg_w2a = persistent_copy(torch.ones((S_max,), dtype=torch.float32, device=self.device))
        self.staging_tensors: list[torch.Tensor] = [
            stg_w1_mut, stg_w2_mut, stg_w1s_mut, stg_w2s_mut,
            self.stg_a1g, self.stg_w1a, self.stg_a2g, self.stg_w2a,
        ]
        for t in self.staging_tensors:
            record_numeric_tensor(t)

        stg_impl_plan = replace(self.layout.template_impl_plan, num_experts=S_max)
        stg_outer_plan = replace(
            self.layout.template_outer_plan,
            geometry=replace(self.layout.template_outer_plan.geometry, num_experts=S_max),
            _impl=stg_impl_plan,
        )
        stg_rep = None
        self.stg_rep_workspace: torch.Tensor | None = None
        if self.layout.template_rep_spec is not None:
            spec = self.layout.template_rep_spec
            rep_kwargs: dict[str, Any] = {
                spec.field_names[0]: self.stg_w1,
                spec.field_names[1]: self.stg_w2,
                spec.field_names[2]: self.stg_w1s,
                spec.field_names[3]: self.stg_w2s,
                "num_experts": S_max,
                **spec.scalar_meta,
            }
            if spec.has_global_scales:
                rep_kwargs["w13_global_scale"] = self.stg_w1a
                rep_kwargs["w2_global_scale"] = self.stg_w2a
            if spec.workspace_spec is not None:
                ws_shape, ws_dtype = spec.workspace_spec
                self.stg_rep_workspace = persistent_zeros(ws_shape, dtype=ws_dtype, device=self.device)
                record_numeric_tensor(self.stg_rep_workspace)
                rep_kwargs["workspace"] = self.stg_rep_workspace
            stg_rep = spec.rep_cls(
                quant_mode=spec.quant_mode,
                layout=spec.layout,
                value=spec.val_cls(**rep_kwargs),
            )
        stg_impl = self.layout.template_impl_type(
            plan=stg_impl_plan,
            a1_gscale=self.stg_a1g, w1_fp4=self.stg_w1, w1_blockscale=self.stg_w1s, w1_alphas=self.stg_w1a,
            a2_gscale=self.stg_a2g, w2_fp4=self.stg_w2, w2_blockscale=self.stg_w2s, w2_alphas=self.stg_w2a,
            representation=stg_rep,
        )
        self.staged_experts_weights = fused_moe.PreparedExperts(plan=stg_outer_plan, _impl=stg_impl)

        # 6. Upload validated knapsack weights, priority order, and ShadowRecurDepthAttn / Embed-Reshaper tensors.
        self.shadow_shared_weights: list[torch.Tensor] = []
        self.layer_pred_weights: dict[int, list[torch.Tensor | None]] = {}
        self.layer_pred_meta: dict[int, tuple[float, float, float, float, float, float, int]] = {}
        self.layer_inv_h_scale: dict[int, float] = {}
        self.embed_pred_weights: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.embed_pred_meta: dict[int, tuple[float, float, float, int, int]] = {}
        layer_w_cpu = torch.full((L,), 1.0 / L, dtype=torch.float32)
        prio_cpu = torch.arange(E, dtype=torch.int32).unsqueeze(0).expand(L, E).contiguous()

        if raw_ckpt is not None:
            if "knapsack.layer_weights" in raw_ckpt:
                layer_w_cpu = raw_ckpt["knapsack.layer_weights"].float().contiguous()
            if "knapsack.priority_order" in raw_ckpt:
                prio_cpu = raw_ckpt["knapsack.priority_order"].to(torch.int32).contiguous()
            if "predictor.k_dma" in raw_ckpt:
                self.k_dma = max(1, int(raw_ckpt["predictor.k_dma"].reshape(-1)[0].item()))
            if "predictor.k_nvme" in raw_ckpt:
                self.k_nvme = max(1, int(raw_ckpt["predictor.k_nvme"].reshape(-1)[0].item()))

            if config.predictor_mode == "learned":
                d_model = schema_info["d_model"]
                e_dim = schema_info["e_dim"]
                r_ins_ok = all(
                    int(raw_ckpt[f"L{l}.lora_a"].shape[0]) >= 64
                    and (int(raw_ckpt[f"L{l}.lora_a"].shape[0]) % 16) == 0
                    for l in range(L - 1)
                )
                use_int8_pred = (
                    config.hidden_size >= 64
                    and (config.hidden_size % 16) == 0
                    and d_model >= 64
                    and (d_model % 16) == 0
                    and e_dim >= 64
                    and (e_dim % 16) == 0
                    and r_ins_ok
                )
                for sk in SHADOW_SHARED_KEYS:
                    raw_t = raw_ckpt[sk].to(device=self.device, dtype=torch.bfloat16).contiguous()
                    if use_int8_pred and raw_t.ndim == 2:
                        t = persistent_copy(quantize_rowwise_int8_packed(raw_t))
                    else:
                        t = persistent_copy(raw_t)
                    record_numeric_tensor(t)
                    self.shadow_shared_weights.append(t)
                for l in range(L - 1):
                    items: list[torch.Tensor | None] = []
                    for k in SHADOW_LAYER_KEYS:
                        full_k = f"L{l}.{k}"
                        if full_k in raw_ckpt:
                            raw_t = raw_ckpt[full_k].to(device=self.device, dtype=torch.bfloat16).contiguous()
                            if use_int8_pred and k in SHADOW_LAYER_QUANT_KEYS and raw_t.ndim == 2:
                                t = persistent_copy(quantize_rowwise_int8_packed(raw_t))
                            else:
                                t = persistent_copy(raw_t)
                            record_numeric_tensor(t)
                            items.append(t)
                        else:
                            items.append(None)
                    self.layer_pred_weights[l] = items
                    meta_k = f"L{l}.meta"
                    if meta_k in raw_ckpt:
                        m = raw_ckpt[meta_k].float().tolist()
                        use_cal = 1 if m[2] > 0.0 else 0
                        self.layer_pred_meta[l] = (
                            float(m[0]), float(m[1]), float(m[2]), float(m[3]), float(m[4]), float(m[5]), use_cal,
                        )
                        if len(m) >= 7:
                            self.layer_inv_h_scale[l] = float(m[6])
                    else:
                        self.layer_pred_meta[l] = (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0)
                for el in (0, 1, 2, 3):
                    if el < L and f"embed_L{el}.fc1_w" in raw_ckpt:
                        ed_list = []
                        for k in EMBED_RESHAPER_KEYS:
                            t = persistent_copy(
                                raw_ckpt[f"embed_L{el}.{k}"].to(device=self.device, dtype=torch.bfloat16).contiguous()
                            )
                            record_numeric_tensor(t)
                            ed_list.append(t)
                        self.embed_pred_weights[el] = tuple(ed_list)
                        em_k = f"embed_L{el}.meta"
                        if em_k in raw_ckpt:
                            em = raw_ckpt[em_k].float().tolist()
                            top_k_m = int(round(em[3])) if len(em) >= 4 else 0
                            self.embed_pred_meta[el] = (
                                float(em[0]), float(em[1]), float(em[2]), 1 if em[1] > 0.0 else 0, top_k_m,
                            )
                        else:
                            self.embed_pred_meta[el] = (1.0, 0.0, 0.0, 0, 0)

        self.layer_weights = persistent_copy(layer_w_cpu.to(device=self.device))
        self.priority_order = persistent_copy(prio_cpu.to(device=self.device))
        record_numeric_tensor(self.layer_weights)
        record_numeric_tensor(self.priority_order)

        # Dedicated high-priority CUDA stream outside PyTorch's pool for concurrent predictor overlap.
        # Named `stream_handle` so Ignition's AOT ForwardCache rebinds it across runs.
        if config.predictor_mode != "none":
            self.stream_handle, self._prefetch_stream_raw = _create_dedicated_stream(self.device)
        else:
            self.stream_handle, self._prefetch_stream_raw = 0, None
        self._init_graph: Any = None
        self._closed = False

    def register_buffers(self, buffers: dict[str, torch.Tensor]) -> None:
        """Register Helios AsyncTransfer and TuningGraph buffers in the execution buffer map."""
        buffers["tiered_moe_device_pool"] = self.device_pool
        buffers["tiered_moe_control"] = self.control_tensor
        buffers["tiered_moe_device_completions"] = self.device_completions
        buffers["tiered_moe_dir_meta"] = self.dir_meta
        buffers["tiered_moe_init_status"] = self.init_status

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        """Exclude runtime-initialized staging and scratch buffers from the exported core snapshot."""
        tensors = (
            self.stg_w1, self.stg_w2, self.stg_w1s, self.stg_w2s,
            *(() if self.stg_rep_workspace is None else (self.stg_rep_workspace,)),
            self.feat_scratch, self.logits_scratch, self.shadow_state, self.shadow_kv_cache,
            self.pred_num_valid,
            self.vram_owner, self.vram_last_use, self.vram_pin_step, self.vram_slot_comp, self.vram_slot_cookie,
            self.ram_owner, self.ram_last_use, self.ram_slot_comp, self.ram_slot_cookie,
        )
        return tuple((t.data_ptr(), t.numel() * t.element_size()) for t in tensors)

    def async_transfer_channel(self) -> AsyncTransferChannel:
        """Build the Helios Execution.async_transfers manifest entry."""
        max_ram = self.config.max_host_pool_bytes
        if max_ram == 0:
            max_ram = self.config.num_layers * self.config.num_experts * self.layout.slab_bytes
        return AsyncTransferChannel(
            name=self.config.channel_name,
            device_pool="tiered_moe_device_pool",
            control_buffer="tiered_moe_control",
            control_offset=0,
            control_bytes=self.control_bytes,
            device_completions_buffer="tiered_moe_device_completions",
            device_completions_offset=0,
            completion_slots=self.config.completion_slots,
            ring_capacity=self.config.ring_capacity,
            max_host_pool_bytes=max_ram,
            alignment=ALIGN_4K,
            extent_directory=str(self.dir_path),
            extent_segments=tuple(str(p) for p in self.seg_paths),
        )

    def build_startup_tuning_graph(
        self,
        *,
        stream: torch.cuda.Stream,
        graph_pool: Any,
        core_storage: Any,
        serving_graph_names: tuple[str, ...],
    ) -> tuple[dict[str, TuningGraph], dict[str, tuple[TunedBinding, ...]]]:
        """Capture tiered_moe_init into a startup TuningGraph executed after Helios maps pools."""
        L, E = self.config.num_layers, self.config.num_experts
        min_bypass = max(self.config.s_active_max, self.config.top_k * 8)

        def _launch():
            self.mod.tiered_moe_init(
                self.control_tensor, self.device_completions, self.dir_meta,
                self.layer_weights, self.priority_order,
                self.vram_slot, self.ram_slot,
                self.inflight_slot, self.inflight_is_bypass, self.inflight_comp, self.inflight_cookie,
                self.ram_inflight_slot, self.ram_inflight_comp, self.ram_inflight_cookie,
                self.admit_score,
                self.vram_owner, self.vram_last_use, self.vram_pin_step, self.vram_slot_comp, self.vram_slot_cookie,
                self.ram_owner, self.ram_last_use, self.ram_slot_comp, self.ram_slot_cookie,
                self.init_status,
                L, E, self.layout.slab_bytes, self.max_vram_slots, self.max_ram_slots,
                min_bypass, self.config.s_active_max,
            )

        with torch.cuda.stream(stream):
            _launch()
        stream.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, pool=graph_pool, stream=stream):
            _launch()
        stream.synchronize()
        if core_storage is not None:
            record_export_graph(graph, core_storage)
        self._init_graph = graph
        tuner = TuningGraph(
            graph=graph,
            outputs=("tiered_moe_dir_meta",),
            status_buffer="tiered_moe_init_status",
        )
        binding = TunedBinding(buffer="tiered_moe_dir_meta", tuning_graph="tiered_moe_init")
        bindings = {name: (binding,) for name in serving_graph_names}
        return {"tiered_moe_init": tuner}, bindings

    @classmethod
    def from_weights(cls, weights: Any) -> TieredMoeRuntime | None:
        """Recover the bound runtime from any ``OffloadedLayerScales`` held inside ``weights``."""
        for layer in getattr(weights, "layers", ()):
            if isinstance(layer, OffloadedLayerScales) and layer.runtime is not None:
                return layer.runtime
            children = (
                layer.values() if isinstance(layer, Mapping)
                else (vars(layer).values() if hasattr(layer, "__dict__") else ())
            )
            for child in children:
                if isinstance(child, OffloadedLayerScales) and child.runtime is not None:
                    return child.runtime
                experts = getattr(child, "experts", None)
                if isinstance(experts, OffloadedLayerScales) and experts.runtime is not None:
                    return experts.runtime
        return None

    def embed_prefetch(
        self,
        embedding: torch.Tensor,
        num_valid_tokens: torch.Tensor | None,
        *,
        spec_width: int | None = None,
    ) -> None:
        """Pre-warm Layers 0..3 from token embeddings right after the embedding lookup."""
        if self.config.predictor_mode != "learned" or not self.embed_pred_weights:
            return
        if embedding.shape[0] > 8:
            return  # Decode / low-concurrency speculative path only
        width = min(int(embedding.shape[0]), 8) if spec_width is None else spec_width
        dma_hi = 36 if self.config.num_experts >= 512 else 14
        nvme_hi = 32 if self.config.num_experts >= 512 else 16
        m_dma = max(8, min(dma_hi, int(round(self.config.top_k * (0.85 + 0.30 * max(width - 1, 0))))))
        m_nvme = max(10, min(nvme_hi, int(round(self.config.top_k * (1.00 + 0.30 * max(width - 1, 0))))))
        for el in sorted(self.embed_pred_weights):
            m_dma_el = m_dma if el < self.k_dma else 0
            m_nvme_el = m_nvme if el < self.k_nvme else 0
            if m_dma_el == 0 and m_nvme_el == 0:
                continue
            fc1_w, fc1_b, fc2_w, fc2_b = self.embed_pred_weights[el]
            gamma_e, cal_a, cal_b, use_cal, top_k_m = self.embed_pred_meta.get(el, (1.0, 0.0, 0.0, 0, 0))
            _op_embed_prefetch(
                self.dir_meta, self._state_reads, self.feat_scratch, self._pred_reads,
                embedding, num_valid_tokens,
                fc1_w, fc1_b, fc2_w, fc2_b,
                self.router_weights[el], self.router_biases[el],
                el, m_dma_el, m_nvme_el, width, self.config.router_score_code,
                self.config.max_bg_inflight, gamma_e, cal_a, cal_b, use_cal, top_k_m, self.cache_dir,
            )

    def horizons_for_layer(self, layer: int) -> tuple[int, int]:
        L = self.config.num_layers
        tl_dma = (layer + self.k_dma) if (layer + self.k_dma < L) else ((layer + 1) if (layer + 1 < L) else -1)
        tl_nvme = (layer + self.k_nvme) if (layer + self.k_nvme < L) else -1
        return tl_dma, tl_nvme

    def join_pending_predict(self, pending: tuple[Any, ...], dep: torch.Tensor) -> None:
        """Join an asynchronous predictor branch started by an earlier layer before dependent work."""
        pred_source, ids, weights, num_valid_tokens = pending
        _op_join_predict(
            self.dir_meta, self.feat_scratch,
            pred_source, ids, weights, num_valid_tokens,
            dep, self.stream_handle,
        )

    def __getstate__(self) -> dict[str, Any]:
        """Omit non-picklable CUDA/Cython handles when Ignition serializes forwards for AOT workers."""
        state = self.__dict__.copy()
        for key in (
            "mod",
            "_prefetch_stream_raw",
            "control_region",
            "_init_graph",
            "staged_experts_weights",
            "layout",
        ):
            state[key] = None
        return state

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._init_graph is not None:
            self._init_graph.reset()
            self._init_graph = None
        if self._prefetch_stream_raw is not None:
            from cuda.bindings import driver as cuda

            with torch.cuda.device(self.device):
                cuda.cuStreamDestroy(self._prefetch_stream_raw)
            self._prefetch_stream_raw = None
        if self._owns_control_region and self.control_region is not None:
            self.control_region.close()
            self.control_region = None


class TieredMoeAttachment:
    """Recipe-agnostic preparation lifecycle wrapper for tiered MoE offloading.

    Always returns an instance from :meth:`configure` (an inactive no-op when
    ``params.enabled`` is ``False``), keeping recipe ``bootstrap.py`` free of
    repeated configuration, buffer-registration, tuning-graph, and teardown glue.
    """

    def __init__(
        self,
        params: Any,
        config: TieredMoeConfig | None = None,
        packer: TieredExpertExtentPacker | None = None,
        *,
        kernel_cache: Path | None = None,
    ) -> None:
        self.params = params
        self.config = config
        self.packer = packer
        self.kernel_cache = kernel_cache
        self.runtime: TieredMoeRuntime | None = None

    @property
    def enabled(self) -> bool:
        return self.packer is not None

    @classmethod
    def resolve_parameters(
        cls,
        params: Any,
        *,
        model_tag: str,
        hub_cache: Path | str | None = None,
    ) -> Any:
        """Resolve predictor mode and download pinned Hugging Face weights once before rank launch."""
        if params is None or not params.enabled:
            return params
        mode = params.resolved_predictor_mode() if hasattr(params, "resolved_predictor_mode") else params.predictor_mode
        default_tag = getattr(params, "default_predictor_model", None) or model_tag
        weights_path = resolve_predictor_weights(
            mode,
            params.predictor_weights,
            model_tag=default_tag,
            hub_cache=hub_cache,
        )
        return replace(
            params,
            predictor_mode=mode,
            predictor_weights=None if weights_path is None else str(weights_path),
        )

    @classmethod
    def configure(
        cls,
        params: Any,
        *,
        model_tag: str,
        num_layers: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        kernel_cache: Path,
        hub_cache: Path | str | None = None,
        s_active_decode: int = 64,
        s_active_prefill: int = 64,
        max_decode_tokens: int = 8,
        is_sigmoid_router: bool = False,
        router_score_mode: str | None = None,
        k_dma: int = 2,
        k_nvme: int = 4,
        rank: int = 0,
        world_size: int = 1,
    ) -> TieredMoeAttachment:
        if params is None or not params.enabled:
            return cls(params)
        mode = params.resolved_predictor_mode() if hasattr(params, "resolved_predictor_mode") else params.predictor_mode
        default_tag = getattr(params, "default_predictor_model", None) or model_tag
        weights_path = resolve_predictor_weights(
            mode,
            params.predictor_weights,
            model_tag=default_tag,
            hub_cache=hub_cache,
        )
        base_extents_dir = (
            Path(params.extents_dir)
            if params.extents_dir is not None
            else Path(kernel_cache) / "tiered-moe-extents" / model_tag
        )
        extents_dir = base_extents_dir / f"tp{world_size}_rank{rank}" if world_size > 1 else base_extents_dir
        cfg = TieredMoeConfig(
            num_layers=num_layers,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            extents_dir=extents_dir,
            predictor_mode=mode,
            predictor_weights_path=weights_path,
            s_active_decode=s_active_decode,
            s_active_prefill=s_active_prefill,
            max_decode_tokens=max_decode_tokens,
            is_sigmoid_router=is_sigmoid_router,
            router_score_mode=router_score_mode,
            k_dma=k_dma,
            k_nvme=k_nvme,
            rank=rank,
            world_size=world_size,
        )
        return cls(params, cfg, TieredExpertExtentPacker(cfg), kernel_cache=kernel_cache)

    @staticmethod
    def identity_fields_for(params: Any) -> dict[str, str]:
        """Return deterministic forward-cache identity fields when offloading is enabled."""
        if params is None or not params.enabled:
            return {}
        mode = params.resolved_predictor_mode() if hasattr(params, "resolved_predictor_mode") else params.predictor_mode
        weights_id = str(params.predictor_weights) if params.predictor_weights is not None else ""
        if not weights_id and mode == "learned":
            default_tag = getattr(params, "default_predictor_model", None)
            if default_tag:
                weights_id = (
                    f"{DEFAULT_PREDICTOR_REPOSITORY}@{DEFAULT_PREDICTOR_REVISION}:"
                    f"{default_tag}/model.safetensors"
                )
        return {
            "tiered_moe_offload": mode,
            "tiered_moe_weights": weights_id,
        }

    def identity_fields(self) -> dict[str, str]:
        return self.identity_fields_for(self.params)

    def bind_weights(
        self,
        weights: Any,
        *,
        device: torch.device,
        core_storage: Any,
    ) -> TieredMoeRuntime | None:
        """Discover offloaded MoE layers in ``weights``, extract their routers, and bind the runtime.

        No-op when offloading is disabled (never inspects ``weights``).
        """
        if not self.enabled:
            return None
        discovered: list[tuple[int, torch.Tensor, torch.Tensor | None]] = []
        for layer in getattr(weights, "layers", ()):
            children = vars(layer).values() if hasattr(layer, "__dict__") else ()
            for child in children:
                experts = getattr(child, "experts", None)
                if isinstance(experts, OffloadedLayerScales):
                    router = getattr(child, "router", None)
                    if router is None:
                        raise ValueError(
                            f"offloaded MoE layer {experts.layer} container lacks a 'router' tensor"
                        )
                    bias = getattr(child, "correction", None)
                    discovered.append((experts.layer, router, bias))
        discovered.sort(key=lambda item: item[0])
        assert self.config is not None
        if len(discovered) != self.config.num_layers:
            raise ValueError(
                f"expected {self.config.num_layers} offloaded MoE layers in weights, found {len(discovered)}"
            )
        router_weights = tuple(router for _, router, _ in discovered)
        has_biases = any(bias is not None for _, _, bias in discovered)
        router_biases = tuple(bias for _, _, bias in discovered) if has_biases else None
        return self.bind_routers(
            router_weights,
            router_biases=router_biases,
            device=device,
            core_storage=core_storage,
        )

    def bind_routers(
        self,
        router_weights: Sequence[torch.Tensor],
        *,
        router_biases: Sequence[torch.Tensor | None] | None = None,
        device: torch.device,
        core_storage: Any,
    ) -> TieredMoeRuntime | None:
        """Finalize packed extents, allocate runtime pools, and bind scales to the runtime."""
        if not self.enabled:
            return None
        assert self.config is not None and self.packer is not None and self.kernel_cache is not None
        self.runtime = TieredMoeRuntime(
            self.config,
            self.packer,
            router_weights=tuple(router_weights),
            router_biases=None if router_biases is None else tuple(router_biases),
            device=device,
            kernel_cache=self.kernel_cache,
            core_storage=core_storage,
        )
        return self.runtime

    def register_buffers(self, buffers: dict[str, torch.Tensor]) -> None:
        if self.runtime is not None:
            self.runtime.register_buffers(buffers)

    def export_kwargs(
        self,
        *,
        stream: torch.cuda.Stream,
        graph_pool: Any,
        core_storage: Any,
        serving_graph_names: Sequence[str],
        tuning_graphs: Mapping[str, TuningGraph] | None = None,
        tuned_bindings: Mapping[str, tuple[TunedBinding, ...]] | None = None,
        async_transfers: tuple[AsyncTransferChannel, ...] = (),
    ) -> dict[str, Any]:
        """Build and merge startup tuning graphs, bindings, and async-transfer channels."""
        merged_graphs = {} if tuning_graphs is None else dict(tuning_graphs)
        merged_bindings = {} if tuned_bindings is None else dict(tuned_bindings)
        merged_channels = tuple(async_transfers)
        if self.runtime is not None:
            new_graphs, new_bindings = self.runtime.build_startup_tuning_graph(
                stream=stream,
                graph_pool=graph_pool,
                core_storage=core_storage,
                serving_graph_names=tuple(serving_graph_names),
            )
            merged_graphs.update(new_graphs)
            for name, bindings in new_bindings.items():
                merged_bindings[name] = (*merged_bindings.get(name, ()), *bindings)
            merged_channels = (*merged_channels, self.runtime.async_transfer_channel())
        return {
            "tuning_graphs": merged_graphs,
            "tuned_bindings": merged_bindings,
            "async_transfers": merged_channels,
        }

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        return () if self.runtime is None else self.runtime.zero_ranges()

    def resources(self) -> tuple[Any, ...]:
        return () if self.runtime is None else (self.runtime,)

    def close_resources(self) -> tuple[Any, ...]:
        return () if self.runtime is None else (self.runtime,)

    def close(self) -> None:
        if self.runtime is not None:
            self.runtime.close()


class PreparedTieredRoutedExperts:
    """Drop-in replacement for PreparedRoutedExperts backed by TieredMoeRuntime + shared S_active staging."""

    _is_tiered_routed_experts: ClassVar[bool] = True

    @classmethod
    def from_offloaded_scales(
        cls,
        source: torch.Tensor,
        experts: OffloadedLayerScales,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: Any = None,
        router_plan: Any = None,
        a4_prefill: bool = False,
        routing: Any = None,
        router: Any = None,
        route_output: Any = None,
        activation_mode: Any = None,
        a_scales: Any = None,
        reserve_sms: int = 0,
        spec_width: int | None = None,
        w4a16_small_m_occupancy: int | None = None,
    ) -> PreparedTieredRoutedExperts:
        """Construct from ``OffloadedLayerScales`` via ``PreparedRoutedExperts.__new__``."""
        if w4a16_small_m_occupancy is not None and (
            type(w4a16_small_m_occupancy) is not int or w4a16_small_m_occupancy not in (1, 2)
        ):
            raise ValueError("w4a16_small_m_occupancy must be 1 or 2")
        runtime = experts.runtime
        if runtime is None or experts.layer < 0:
            raise RuntimeError(
                "OffloadedLayerScales must be bound to a TieredMoeRuntime before preparing routed experts"
            )
        if router is not None or route_output is not None or a_scales is not None:
            raise ValueError(
                "tiered MoE offloading does not support integrated routing, route_output, or prequantized a_scales"
            )
        if routing is not None or activation_mode is not None:
            raise ValueError(
                "tiered MoE offloading does not support custom routing specs or activation_mode overrides"
            )
        effective_width = min(int(source.shape[0]), 8) if spec_width is None else spec_width
        return cls(
            source,
            runtime,
            experts.layer,
            ids,
            weights,
            output,
            session=session,
            name=name,
            workspace=workspace,
            router_plan=router_plan,
            a4_prefill=a4_prefill,
            reserve_sms=reserve_sms,
            spec_width=effective_width,
            w4a16_small_m_occupancy=w4a16_small_m_occupancy,
        )

    def __init__(
        self,
        source: torch.Tensor,
        runtime: TieredMoeRuntime,
        layer: int,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: Any = None,
        router_plan: Any = None,
        a4_prefill: bool = False,
        reserve_sms: int = 0,
        spec_width: int = 1,
        w4a16_small_m_occupancy: int | None = None,
    ) -> None:
        if w4a16_small_m_occupancy is not None and (
            type(w4a16_small_m_occupancy) is not int or w4a16_small_m_occupancy not in (1, 2)
        ):
            raise ValueError("w4a16_small_m_occupancy must be 1 or 2")
        self.runtime = runtime
        self.stream_handle = runtime.stream_handle
        self.layer = layer
        self._slab_bytes = runtime.layout.slab_bytes
        self._b_w1 = runtime.layout.b_w1
        self._b_w2 = runtime.layout.b_w2
        self._b_w1s = runtime.layout.b_w1s
        self._b_w2s = runtime.layout.b_w2s
        self.spec_width = spec_width
        self.tokens = int(source.shape[0])
        self.top_k = int(ids.shape[1])
        max_dec_toks = getattr(runtime.config, "max_decode_tokens", 8)
        self.is_tiled_prefill = (self.tokens * self.top_k > runtime.config.s_active_decode) or (self.tokens > max_dec_toks)
        self.s_active = runtime.config.s_active_prefill if self.is_tiled_prefill else runtime.config.s_active_decode
        self._example_local_ids = torch.zeros((self.tokens, self.top_k), dtype=torch.int32, device=source.device)
        self._example_local_weights = torch.full((self.tokens, self.top_k), 1.0 / self.top_k, dtype=torch.float32, device=source.device)
        self.reduces_into_shared = False

        # Snapshot immutable tensor lists for clean AOT compilation
        lay = runtime.layer_scales[layer]
        self._layer_scales_list: list[torch.Tensor] = [
            lay.a1_gscale, lay.w1_alphas, lay.a2_gscale, lay.w2_alphas,
        ]
        self._tl_dma, self._tl_nvme = runtime.horizons_for_layer(layer)
        self._w_router_dma = (
            runtime.router_weights[self._tl_dma]
            if 0 <= self._tl_dma < len(runtime.router_weights)
            else None
        )
        self._bias_dma = (
            runtime.router_biases[self._tl_dma]
            if 0 <= self._tl_dma < len(runtime.router_biases)
            else None
        )
        self._w_router_nvme = (
            runtime.router_weights[self._tl_nvme]
            if 0 <= self._tl_nvme < len(runtime.router_weights)
            else None
        )
        self._bias_nvme = (
            runtime.router_biases[self._tl_nvme]
            if 0 <= self._tl_nvme < len(runtime.router_biases)
            else None
        )
        if runtime.config.predictor_mode == "learned" and layer in runtime.layer_pred_weights:
            self._pred_weights_list: list[torch.Tensor | None] = runtime.layer_pred_weights[layer]
            self._pred_meta = runtime.layer_pred_meta.get(layer, (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0))
            self._shadow_shared_weights: list[torch.Tensor] = runtime.shadow_shared_weights
            self._inv_h_scale = runtime.layer_inv_h_scale.get(layer, 1.0)
        else:
            self._pred_weights_list = []
            self._pred_meta = (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0)
            self._shadow_shared_weights = []
            self._inv_h_scale = 1.0
        w_eff = min(max(self.spec_width, self.tokens), 8)
        self._w_eff = w_eff
        dma_hi = 40 if runtime.config.num_experts >= 512 else 16
        nvme_hi = 36 if runtime.config.num_experts >= 512 else 18
        self._m_dma = max(8, min(dma_hi, int(round(self.top_k * (0.90 + 0.35 * (w_eff - 1))))))
        self._m_nvme = max(10, min(nvme_hi, int(round(self.top_k * (1.05 + 0.35 * (w_eff - 1))))))

        # Wrap ONE unmodified b12x PreparedRoutedExperts bound to the shared S_active staging buffer!
        self.staged = PreparedRoutedExperts(
            source,
            runtime.staged_experts_weights,
            self._example_local_ids,
            self._example_local_weights,
            output,
            session=session,
            name=name,
            workspace=workspace,
            router_plan=None,  # ids/weights are rewritten by tiered_moe_demand_and_remap before b12x runs
            a4_prefill=a4_prefill,
            reserve_sms=reserve_sms,
            w4a16_small_m_occupancy=w4a16_small_m_occupancy,
        )
        self.plan = self.staged.plan

    @property
    def binding(self):
        return getattr(self.staged, "binding", None)

    @property
    def accepts_prequant_mxfp8(self) -> bool:
        return bool(getattr(self.staged, "accepts_prequant_mxfp8", False))

    def functional(self, *, session: PreparationSession):
        self.staged.functional(session=session)
        self._example_local_ids = None
        self._example_local_weights = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        router_logits: torch.Tensor | None = None,
        selected_logits: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        prequant_a_values: torch.Tensor | None = None,
        prequant_a_scales: torch.Tensor | None = None,
        a_scales: torch.Tensor | None = None,
        predictor_hidden: torch.Tensor | None = None,
        defer_join: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[Any, ...] | None]:
        del router_logits, selected_logits, image_mask
        if a_scales is not None:
            raise ValueError("tiered MoE offloading does not support prequantized a_scales inputs")
        rt = self.runtime
        E = rt.config.num_experts
        pred_source = source if predictor_hidden is None else predictor_hidden

        if not self.is_tiled_prefill:
            local_ids = torch.empty_like(ids)
            local_weights = torch.empty_like(weights)

            do_pred = (
                rt.config.predictor_mode != "none"
                and self._tl_dma >= 0
                and self._w_router_dma is not None
            )
            if not do_pred:
                _op_tile_prepare(
                    rt.dir_meta, rt._state_reads, rt.device_pool,
                    rt.active_count, rt._active_reads,
                    rt.staging_tensors, self._layer_scales_list,
                    ids, weights, num_valid_tokens,
                    local_ids, local_weights,
                    self.layer, E, self.s_active, -1, -1,
                    self._slab_bytes, self._b_w1, self._b_w2, self._b_w1s, self._b_w2s, rt.cache_dir,
                )
                out = self.staged(
                    source,
                    local_ids,
                    local_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                )
                return (out, None) if defer_join else out

            # 1. Push DEMAND transfers for any Layer l misses immediately.
            _op_demand_and_remap(
                rt.dir_meta, rt._state_reads, rt.active_count, rt._active_reads,
                ids, weights, num_valid_tokens,
                local_ids, local_weights,
                self.layer, E, self.s_active, -1, -1, rt.cache_dir,
            )

            # 2. Fork concurrent CUDA-Graph branch so the lookahead predictor (l -> l+k_dma, l+k_nvme)
            #    overlaps with Layer l's wait_and_gather + b12x Routed Experts compute (and optional
            #    post-MoE projections/collectives when defer_join is enabled).
            if rt.config.predictor_mode == "learned":
                gd, gn, cad, cbd, can, cbn, use_cal = self._pred_meta
                _op_fork_predict_shadow_recur(
                    rt.dir_meta, rt._state_reads, rt.feat_scratch, rt._pred_reads,
                    pred_source, ids, weights, num_valid_tokens,
                    local_ids, self._shadow_shared_weights, self._pred_weights_list,
                    self._w_router_dma, self._bias_dma,
                    self._w_router_nvme, self._bias_nvme,
                    self.layer, self._tl_dma, self._m_dma, self._tl_nvme, self._m_nvme,
                    self._w_eff, rt.config.router_score_code,
                    rt.config.max_bg_inflight,
                    self._inv_h_scale, gd, gn, cad, cbd, can, cbn, use_cal, self.top_k,
                    self.stream_handle, rt.cache_dir,
                )
            else:
                _op_fork_direct_prefetch(
                    rt.dir_meta, rt._state_reads, rt.feat_scratch, rt._pred_reads,
                    pred_source, num_valid_tokens, local_ids,
                    self._w_router_dma, self._bias_dma,
                    self._w_router_nvme, self._bias_nvme,
                    self._tl_dma, self._m_dma, self._tl_nvme, self._m_nvme,
                    self._w_eff, rt.config.router_score_code,
                    rt.config.max_bg_inflight, self.stream_handle, rt.cache_dir,
                )

            # 3. Wait for any Layer l misses and gather active experts into shared S_active staging.
            _op_wait_and_gather(
                rt.dir_meta, rt._state_reads, rt.device_pool, rt.active_count, rt._active_reads,
                rt.staging_tensors, self._layer_scales_list,
                local_ids, rt.feat_scratch,
                self.layer, E, self._slab_bytes, self._b_w1, self._b_w2, self._b_w1s, self._b_w2s, rt.cache_dir,
            )

            # 4. Run unmodified b12x Routed Experts over the contiguous S_active staging buffer.
            out = self.staged(
                source,
                local_ids,
                local_weights,
                prequant_a_values=prequant_a_values,
                prequant_a_scales=prequant_a_scales,
            )

            pending = (pred_source, ids, weights, None)
            if defer_join:
                return out, pending

            # 5. Join concurrent predictor stream before Layer l+1 begins.
            #    Pass pred_source, ids, and weights so Inductor keeps their transient buffers
            #    alive across the asynchronous auxiliary-stream window (pred_num_valid is persistent).
            rt.join_pending_predict(pending, out)
            return out

        # Prefill chunk-tiled path (tiles all E experts through the shared S_active staging buffer)
        local_ids = torch.empty_like(ids)
        local_weights = torch.empty_like(weights)
        acc: torch.Tensor | None = None
        for tile_start in range(0, E, self.s_active):
            tile_end = min(E, tile_start + self.s_active)
            _op_tile_prepare(
                rt.dir_meta, rt._state_reads, rt.device_pool,
                rt.active_count, rt._active_reads,
                rt.staging_tensors, self._layer_scales_list,
                ids, weights, num_valid_tokens,
                local_ids, local_weights,
                self.layer, E, self.s_active, tile_start, tile_end,
                self._slab_bytes, self._b_w1, self._b_w2, self._b_w1s, self._b_w2s, rt.cache_dir,
            )
            part = self.staged(
                source,
                local_ids,
                local_weights,
                prequant_a_values=prequant_a_values,
                prequant_a_scales=prequant_a_scales,
            )
            if acc is None:
                acc = part.float()
            else:
                acc.add_(part.float())
        assert acc is not None
        out = acc.to(source.dtype)
        return (out, None) if defer_join else out
