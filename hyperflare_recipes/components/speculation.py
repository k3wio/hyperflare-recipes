# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured chain acceptance and request-state commit.

Model verification produces one row for the pending input and each draft.
Commit emits a clipped prefix and consumes the equally long prefix of those
inputs. Model checkpoints and MTP history are selected by the caller using the
returned counts; these operations never reconstruct model state.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl

from ignition.components.flashinfer_sampling import filter_probabilities_out, probability_filter_workspace_size, verify_chain

from ignition.components.capacity import BATCH_CAPACITIES
from ignition.components.completion import VECTOR_TOKENS_FIELD, validate_completion_buffers
from ignition.components.logprobs import PreparedLogprobs
from ignition.components.sampling import (
    DUPLICATE_SLOT,
    ERROR,
    FINISHED,
    INVALID_DISTRIBUTION,
    RUNNING,
)

from ignition.components.sampling import DeviceRequestState
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.scratch import bind_scratch

INVALID_SPECULATION = 6
TARGET_RNG_DOMAIN = 0x4D54505F56455249
DRAFT_RNG_DOMAIN = 0x4D54505F44524146
# Vocabulary-wide checks reduce each row in slices first, so compiled forwards spread
# them over many programs instead of one serial program per row.
VOCABULARY_SLICES = 128
_SCORE_BLOCK = 4096


@triton.jit
def _target_scores_kernel(
    Logits, Histogram, Candidates, Slots, Params, GrammarMask, GrammarEnabled,
    Scores, BlockMax,
    hist_stride, mask_row_stride, mask_col_stride, candidate_stride,
    CAPACITY: tl.constexpr, WIDTH: tl.constexpr, V: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr, MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    block = tl.program_id(1)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    prefix = col + PREFIX_OFFSET
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    score = tl.load(Logits + pid0.to(tl.int64) * V + token, mask=inside, other=0.).to(tl.float32)
    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    neutral = (
        (repetition == 1.)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    if not neutral:
        count = tl.load(Histogram + safe * hist_stride + token, mask=inside, other=0)
        for idx in tl.static_range(MAX_PREFIX):
            if idx < prefix:
                cand = tl.load(Candidates + row * candidate_stride + idx)
                count += ((token == cand) & (cand >= 0) & (cand < V)).to(tl.int32)
        adjusted = tl.where(score > 0, tl.math.div_rn(score, repetition), score * repetition)
        score = tl.where(count > 0, adjusted, score)
        score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    score = tl.math.div_rn(score, tl.where(temperature > 0, temperature, 1.))
    if tl.load(GrammarEnabled + safe) != 0:
        if HAS_3D_GRAMMAR:
            word = tl.load(
                GrammarMask + safe * mask_row_stride + prefix.to(tl.int64) * mask_col_stride + token // 32,
                mask=inside, other=0,
            )
        else:
            word = tl.load(GrammarMask + safe * mask_row_stride + token // 32, mask=inside, other=0)
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    tl.store(Scores + pid0.to(tl.int64) * V + token, score, mask=inside)
    has_nan = tl.max((inside & (score != score)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(tl.where(inside, score, -float("inf")), 0))
    tl.store(BlockMax + pid0 * BLOCKS + block, maximum)


@triton.jit
def _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = (row < live_rows) & (live_rows >= 0) & (live_rows <= BATCH) & (slot >= 0) & (slot < CAPACITY)
    return selected & (tl.load(Generation + safe) == tl.load(Generations + row)), slot, safe


@triton.jit
def _target_scores_finish(
    BlockMax, Candidates, Slots, Generations, LiveRows, Generation, Status, TopK,
    Params, GrammarEnabled, GrammarMaskCount, TokenLimits, Maximum, Valid, PackedTopK, PackedTopP,
    candidate_stride, CAPACITY: tl.constexpr, BATCH: tl.constexpr, WIDTH: tl.constexpr,
    V: tl.constexpr, PREFIX_OFFSET: tl.constexpr, MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr, GRAMMAR_ROWS: tl.constexpr, HAS_TOKEN_LIMITS: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK_COUNT: tl.constexpr, RUNNING_STATE: tl.constexpr,
):
    pid0 = tl.program_id(0)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    prefix = col + PREFIX_OFFSET
    block = tl.arange(0, BLOCK_COUNT)
    maxima = tl.load(BlockMax + pid0 * BLOCKS + block, mask=block < BLOCKS, other=-float("inf"))
    has_nan = tl.max(((block < BLOCKS) & (maxima != maxima)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(maxima, 0))
    live_rows = tl.load(LiveRows)
    selected, slot, safe = _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY, BATCH)
    sharing = 0
    for other in tl.static_range(BATCH):
        other_selected, other_slot, _ = _selected_row(Slots, Generations, Generation, live_rows, other, CAPACITY, BATCH)
        sharing += (other_selected & (other_slot == slot)).to(tl.int32)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    prefix_valid = True
    for idx in tl.static_range(MAX_PREFIX):
        if idx < prefix:
            cand = tl.load(Candidates + row * candidate_stride + idx)
            prefix_valid &= (cand >= 0) & (cand < V)
    finite = (maximum == maximum) & (tl.abs(maximum) < float("inf"))
    valid = live & prefix_valid & finite
    if HAS_TOKEN_LIMITS:
        valid &= col < tl.load(TokenLimits + row)
    gram_en = tl.load(GrammarEnabled + safe) != 0
    if HAS_3D_GRAMMAR:
        cnt = tl.load(GrammarMaskCount + safe)
        valid &= (~gram_en) | ((prefix < cnt) & (cnt <= GRAMMAR_ROWS))
    elif WIDTH > 1:
        valid &= (~gram_en) | (prefix == 0)
    tl.store(Maximum + pid0, maximum)
    tl.store(Valid + pid0, valid)
    top_k = tl.load(TopK + safe)
    tl.store(PackedTopK + pid0, tl.where(top_k > 0, top_k, V))
    tl.store(PackedTopP + pid0, tl.load(Params + safe * 6 + 1))


@triton.jit
def _mask_invalid_scores(Scores, Valid, V: tl.constexpr, BLOCK: tl.constexpr):
    pid0 = tl.program_id(0)
    if tl.load(Valid + pid0) != 0:
        return
    block = tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    val = tl.where(token == 0, 0., -float("inf"))
    tl.store(Scores + pid0.to(tl.int64) * V + token, val, mask=inside)


@triton.jit
def _validate_probabilities_blocks(
    Probs, Limits, BlockValid, BlockMass,
    COLUMNS: tl.constexpr, V: tl.constexpr,
    LIMITED: tl.constexpr, LIMIT_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    block = tl.program_id(1)
    row = pid0 // COLUMNS
    col = pid0 % COLUMNS
    if LIMITED:
        limit = tl.load(Limits + row)
        if col >= limit - LIMIT_OFFSET:
            tl.store(BlockValid + pid0 * BLOCKS + block, 1)
            tl.store(BlockMass + pid0 * BLOCKS + block,
                     tl.full((), 1.0, tl.float32) if block == 0 else tl.full((), 0.0, tl.float32))
            return
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    val = tl.load(Probs + pid0.to(tl.int64) * V + token, mask=inside, other=0.0)
    finite_nonneg = (val == val) & (val < float("inf")) & (val >= 0.0)
    ok = tl.min(tl.where(inside, finite_nonneg.to(tl.int32), 1), 0)
    mass = tl.sum(tl.where(inside, val, 0.0), 0)
    tl.store(BlockValid + pid0 * BLOCKS + block, ok)
    tl.store(BlockMass + pid0 * BLOCKS + block, mass)


@triton.jit
def _validate_probabilities_finish(
    BlockValid, BlockMass, Valid,
    COLUMNS: tl.constexpr, BLOCKS: tl.constexpr, BLOCK_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.arange(0, BLOCK_COUNT)
    inside = part < BLOCKS
    row_ok = tl.load(Valid + row) != 0
    for col in tl.static_range(COLUMNS):
        base = (row * COLUMNS + col) * BLOCKS + part
        bvalid = tl.load(BlockValid + base, mask=inside, other=1)
        bmass = tl.load(BlockMass + base, mask=inside, other=0.0)
        entries_ok = tl.min(bvalid, 0) != 0
        mass = tl.sum(bmass, 0)
        mass_ok = (mass == mass) & (tl.abs(mass) < float("inf")) & (tl.abs(mass - 1.0) <= 1e-4)
        row_ok = row_ok & entries_ok & mass_ok
    tl.store(Valid + row, row_ok)


def _sliced(values: torch.Tensor) -> torch.Tensor:
    slices = VOCABULARY_SLICES if values.shape[-1] % VOCABULARY_SLICES == 0 else 1
    return values.unflatten(-1, (slices, values.shape[-1] // slices))


def _tensor(value, shape, dtype, device, name):
    if value.shape != torch.Size(shape) or value.dtype != dtype or value.device != device or not value.is_contiguous():
        raise ValueError(f"{name} requires contiguous {dtype} {tuple(shape)} on {device}")


def _geometry(batch, width):
    if type(batch) is not int or batch not in BATCH_CAPACITIES or type(width) is not int or not 1 <= width < 1 << 31:
        raise ValueError("speculation requires power-of-two batch capacity through 64 and positive Int32 verification width")


def _metadata(state, slots, generations, live_rows, batch, device):
    if state.generation.device != device:
        raise ValueError("request state and speculative operands must share a device")
    _tensor(slots, (batch,), torch.int32, device, "slots")
    _tensor(generations, (batch,), torch.int64, device, "generations")
    _tensor(live_rows, (1,), torch.int32, device, "live_rows")


def _live(state, slots, generations, live_rows, rows):
    safe = slots.long().clamp(0, state.capacity - 1)
    selected = (rows < live_rows[0]) & (live_rows[0] >= 0) & (live_rows[0] <= slots.numel())
    selected &= (slots >= 0) & (slots < state.capacity) & (state.generation[safe] == generations)
    duplicates = ((slots[:, None] == slots[None, :]) & selected[None, :]).sum(-1) > 1
    return safe, selected & ~duplicates & (state.status[safe] == RUNNING)


def _idle_completion_record(fields, *, device, draft_context_lag):
    record = torch.zeros(fields, dtype=torch.int64, device=device)
    record[4:5].fill_(-1)
    record[12:13].fill_(-1)
    record[VECTOR_TOKENS_FIELD:].fill_(-1)
    if draft_context_lag is None:
        record[13:14].fill_(-1)
    return record


@dataclass
class SpeculativeAcceptance:
    token_ids: torch.Tensor
    proposed_count: torch.Tensor
    accepted_drafts: torch.Tensor
    offered_drafts: torch.Tensor
    valid: torch.Tensor
    rng_increment: torch.Tensor
    survival: torch.Tensor

    @classmethod
    def storage_layout(cls, batch, width):
        _geometry(batch, width)
        return dict(token_ids=((batch, width), torch.int64),
                    proposed_count=((batch,), torch.int32), accepted_drafts=((batch,), torch.int32),
                    offered_drafts=((batch,), torch.int32), valid=((batch,), torch.bool),
                    rng_increment=((batch,), torch.int64), survival=((batch, width - 1), torch.float32))

    @classmethod
    def broadcast_layout(cls, batch, width):
        return cls.storage_layout(batch, width)

    @classmethod
    def allocate(cls, batch, width, device):
        return cls(**{name: torch.full(shape, -1 if name in ("token_ids", "survival") else 0, dtype=dtype, device=device)
                      for name, (shape, dtype) in cls.storage_layout(batch, width).items()})

    def validate(self, batch, width, device):
        for name, (shape, dtype) in self.storage_layout(batch, width).items():
            _tensor(getattr(self, name), shape, dtype, device, name)


@dataclass
class SpeculativeRngState:
    """Physical-slot target-verification stream, independent of proposal draws."""

    generation: torch.Tensor
    target_offset: torch.Tensor

    @classmethod
    def allocate(cls, device, *, capacity=4):
        return cls(torch.zeros(capacity, dtype=torch.int64, device=device),
                   torch.zeros(capacity, dtype=torch.int64, device=device))


class PreparedSpeculativeDistributions:
    """Conditional request filtering using the ordinary FlashInfer policy.

    Row j includes candidate IDs before j+prefix_offset in its penalty counts.
    The committed histogram already contains the incoming pending token.
    Optional physical-slot grammar masks describe each conditional prefix.
    """

    @staticmethod
    def scratch_layout(batch, width, vocab):
        return dict(scores=((batch, width, vocab), torch.float32),
            probabilities=((batch, width, vocab), torch.float32),
            maximum=((batch, width), torch.float32), valid=((batch, width), torch.bool),
            packed_top_k=((batch * width,), torch.int32), packed_top_p=((batch * width,), torch.float32),
            top_p_workspace=((probability_filter_workspace_size(batch * width, vocab),), torch.uint8))

    def __init__(self, logits, requests, slots, generations, live_rows, candidate_prefix_ids,
                 *, prefix_offset=0, grammar_masks=None, grammar_mask_count=None, token_limits=None, workspace=None):
        batch, width, vocab = logits.shape
        _geometry(batch, width)
        device = logits.device
        if logits.dtype not in (torch.float32, torch.bfloat16) or not logits.is_contiguous() or vocab != requests.vocab_size:
            raise ValueError("conditional logits require contiguous FP32/BF16 [B,W,vocabulary]")
        _metadata(requests, slots, generations, live_rows, batch, device)
        if candidate_prefix_ids.ndim != 2 or candidate_prefix_ids.shape[0] != batch:
            raise ValueError("candidate_prefix_ids requires [B,K]")
        _tensor(candidate_prefix_ids, candidate_prefix_ids.shape, torch.int64, device, "candidate_prefix_ids")
        if type(prefix_offset) is not int or prefix_offset < 0 or width - 1 + prefix_offset > candidate_prefix_ids.shape[1]:
            raise ValueError("prefix_offset must keep every conditional prefix within candidate IDs")
        self.logits, self.state, self.slots, self.generations, self.live_rows = logits, requests, slots, generations, live_rows
        self.candidates, self.prefix_offset = candidate_prefix_ids, prefix_offset
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        self._has_token_limits = token_limits is not None
        if (grammar_masks is None) != (grammar_mask_count is None):
            raise ValueError("conditional grammar masks and counts must be provided together")
        if grammar_masks is not None:
            if grammar_masks.ndim != 3 or not 1 <= grammar_masks.shape[1] < 1 << 31:
                raise ValueError("conditional grammar requires a positive Int32 mask-row capacity")
            _tensor(grammar_masks, (requests.capacity, grammar_masks.shape[1], (vocab + 31) // 32), torch.int32, device, "grammar_masks")
            _tensor(grammar_mask_count, (requests.capacity,), torch.int32, device, "grammar_mask_count")
            if width + prefix_offset > grammar_masks.shape[1]:
                raise ValueError("conditional grammar prefix exceeds prepared mask rows")
        self.grammar_masks, self.grammar_mask_count = grammar_masks, grammar_mask_count
        self.rows = torch.arange(batch, device=device)
        self.columns = torch.arange(width, device=device)
        self.vocab_ids = requests.vocab_ids
        for tensor in (self.rows, self.columns, self.vocab_ids):
            record_numeric_tensor(tensor)
        self.layout = self.scratch_layout(batch, width, vocab)
        for name, tensor in bind_scratch(self.layout,
                                        device=device, workspace=workspace).items():
            setattr(self, name, tensor)
        from hyperflare_recipes.components.probability_normalization import PreparedProbabilityNormalization
        self.normalization = PreparedProbabilityNormalization(self.probabilities, self.valid)
        self._prepared = False

    def prepare_scores(self):
        return self._prepare_scores({name: getattr(self, name) for name in self.layout}, self.logits)

    def _prepare_scores(self, scratch, logits, *, candidates=None, slots=None, generations=None, live_rows=None, token_limits=None):
        state = self.state
        candidates = self.candidates if candidates is None else candidates
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live_rows if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        if (token_limits is not None) != self._has_token_limits:
            raise ValueError("distribution token limits must match the prepared contract")
        if logits.device.type == "cuda":
            batch, width, vocab = logits.shape
            blocks = triton.cdiv(vocab, _SCORE_BLOCK)
            block_count = max(16, triton.next_power_of_2(blocks))
            max_prefix = width - 1 + self.prefix_offset
            has_3d = self.grammar_masks is not None
            gmask = self.grammar_masks if has_3d else state.grammar_mask
            gcount = self.grammar_mask_count if has_3d else slots
            g_row_stride = gmask.stride(0)
            g_col_stride = gmask.stride(1) if has_3d else 0
            g_rows = gmask.shape[1] if has_3d else 0
            block_max = torch.empty((batch * width, blocks), dtype=torch.float32, device=logits.device)
            torch.library.wrap_triton(_target_scores_kernel)[(batch * width, blocks)](
                logits, state.histogram, candidates, slots, state.parameters,
                gmask, state.grammar_enabled, scratch["scores"], block_max,
                state.histogram.stride(0), g_row_stride, g_col_stride, candidates.stride(0),
                CAPACITY=state.capacity, WIDTH=width, V=vocab,
                PREFIX_OFFSET=self.prefix_offset, MAX_PREFIX=max_prefix,
                HAS_3D_GRAMMAR=has_3d, BLOCK=_SCORE_BLOCK, BLOCKS=blocks,
                enable_fp_fusion=False,
            )
            torch.library.wrap_triton(_target_scores_finish)[(batch * width,)](
                block_max, candidates, slots, generations, live_rows,
                state.generation, state.status, state.top_k, state.parameters,
                state.grammar_enabled, gcount,
                slots if token_limits is None else token_limits,
                scratch["maximum"], scratch["valid"],
                scratch["packed_top_k"], scratch["packed_top_p"],
                candidates.stride(0), CAPACITY=state.capacity, BATCH=batch,
                WIDTH=width, V=vocab, PREFIX_OFFSET=self.prefix_offset,
                MAX_PREFIX=max_prefix, HAS_3D_GRAMMAR=has_3d, GRAMMAR_ROWS=g_rows,
                HAS_TOKEN_LIMITS=token_limits is not None,
                BLOCKS=blocks, BLOCK_COUNT=block_count, RUNNING_STATE=RUNNING,
            )
            safe = slots.long().clamp(0, state.capacity - 1)
            return safe, state.parameters[safe]
        rows = self.rows if self.rows is not None else torch.arange(logits.shape[0], device=logits.device)
        columns = self.columns if self.columns is not None else torch.arange(logits.shape[1], device=logits.device)
        safe, live = _live(state, slots, generations, live_rows, rows)
        counts = state.histogram[safe, None, :]
        prefix = columns + self.prefix_offset
        prefix_valid = torch.ones_like(scratch["valid"])
        for index in range(columns.numel() - 1 + self.prefix_offset):
            ids = candidates[:, index]
            used = index < prefix
            valid = (ids >= 0) & (ids < state.vocab_size)
            prefix_valid &= valid[:, None] | ~used[None, :]
            matches = self.vocab_ids[None, None, :] == ids[:, None, None]
            additions = matches & valid[:, None, None] & used[None, :, None]
            counts = counts + additions.to(torch.int32)
        params = state.parameters[safe]
        scores = logits.float()
        penalty = params[:, None, 3:4]
        adjusted = torch.where(scores > 0, scores / penalty, scores * penalty)
        scores = torch.where(counts > 0, adjusted, scores)
        scores = scores - (counts > 0) * params[:, None, 4:5] - counts * params[:, None, 5:6]
        temperature = params[:, None, :1]
        scores = scores / torch.where(temperature > 0, temperature, 1)
        if self.grammar_masks is None:
            words = state.grammar_mask[safe][:, None, self.vocab_ids // 32]
        else:
            words = self.grammar_masks[safe][:, prefix][:, :, self.vocab_ids // 32]
        allowed = ((words >> (self.vocab_ids % 32)) & 1).bool() | ~state.grammar_enabled[safe, None, None].bool()
        scratch["scores"].copy_(torch.where(allowed, scores, -torch.inf))
        scratch["maximum"].copy_(_sliced(scratch["scores"]).amax(-1).amax(-1))
        scratch["valid"].copy_(live[:, None] & prefix_valid & torch.isfinite(scratch["maximum"]))
        if token_limits is not None:
            scratch["valid"].logical_and_(columns[None, :] < token_limits[:, None])
        if self.grammar_masks is not None:
            count = self.grammar_mask_count[safe, None]
            scratch["valid"].logical_and_(~state.grammar_enabled[safe, None].bool()
                                    | ((prefix[None, :] < count) & (count <= self.grammar_masks.shape[1])))
        elif columns.numel() > 1:
            scratch["valid"].logical_and_(~state.grammar_enabled[safe, None].bool() | (prefix[None, :] == 0))
        scratch["packed_top_k"].copy_(torch.where(state.top_k[safe] > 0, state.top_k[safe], state.vocab_size)[:, None].expand_as(scratch["valid"]).reshape(-1))
        scratch["packed_top_p"].copy_(params[:, 1:2].expand_as(scratch["valid"]).reshape(-1))
        return safe, params

    def prepare(self):
        if self.logits.device.type != "cuda":
            raise ValueError("FlashInfer probability filtering requires CUDA")
        from flashinfer import sampling
        self._flashinfer = sampling
        self.library_scratch = (
            torch.zeros(1024 * 1024, dtype=torch.uint8, device=self.logits.device),
            torch.empty(1024 * 1024, dtype=torch.uint8, device=self.logits.device),
        )
        self._prepared = True
        self()

    def __call__(self):
        scratch = {name: getattr(self, name) for name in self.layout}
        return self.run(scratch, self.logits)

    def release_scratch(self):
        for name in self.layout:
            setattr(self, name, None)
        self.normalization.output = None
        self.normalization.valid = None
        self.library_scratch = None
        self.logits = None

    def functional(self, *, session=None, dynamic_inputs=False):
        self.release_scratch()
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = self.token_limits = None
        self.normalization.functional()
        self.candidates = self.rows = self.columns = None
        return self

    def run(self, scratch, logits, *, candidates=None, slots=None, generations=None, live_rows=None, token_limits=None):
        if not self._prepared:
            raise RuntimeError("probability filtering requires prepare() before capture")
        _, params = self._prepare_scores(scratch, logits, candidates=candidates, slots=slots, generations=generations, live_rows=live_rows, token_limits=token_limits)
        scores, valid = scratch["scores"], scratch["valid"]
        probabilities = scratch["probabilities"]
        if logits.device.type == "cuda":
            batch, width, vocab = logits.shape
            torch.library.wrap_triton(_mask_invalid_scores)[(batch * width, triton.cdiv(vocab, _SCORE_BLOCK))](
                scores, valid, V=vocab, BLOCK=_SCORE_BLOCK,
            )
        else:
            dummy = torch.where(self.vocab_ids == 0, 0., -torch.inf)
            scores.copy_(torch.where(valid[:, :, None], scores, dummy))
        flat = scores.view(-1, self.state.vocab_size)
        library_scratch = self.library_scratch
        if library_scratch is None:
            library_scratch = (torch.zeros(1024 * 1024, dtype=torch.uint8, device=logits.device),
                               torch.empty(1024 * 1024, dtype=torch.uint8, device=logits.device))
        filter_probabilities_out(flat, scratch["packed_top_k"], scratch["packed_top_p"],
            *library_scratch, probabilities.view_as(flat), scratch["top_p_workspace"])
        return self.normalization.run(probabilities, params, probabilities, valid)


class PreparedStochasticVerification:
    """Fixed-width one-row FlashInfer calls with device-owned RNG offsets.

    K+2 bounds scalar Philox draws, including the independent-acceptance metric.
    Reservations are rounded to four draws. The bound interface retains its
    acceptance buffers; functional execution returns invocation-local results.
    """

    @staticmethod
    def scratch_layout(batch, width, vocab, *, consume_inputs=False):
        layout = dict(safe_ids=((batch, width - 1), torch.int32), seed_bits=((batch,), torch.int64),
            offset=((batch,), torch.int64), independent_accepted=((batch,), torch.int32),
            emitted_drafts=((batch,), torch.int32))
        if not consume_inputs:
            layout = dict(safe_draft_probs=((batch, width - 1, vocab), torch.float32),
                safe_target_probs=((batch, width, vocab), torch.float32), **layout)
        return layout

    def __init__(self, draft_probs, draft_token_ids, target_probs, requests, slots, generations,
                 live_rows, *, rng, draft_valid=None, target_valid=None, output=None, token_limits=None,
                 workspace=None, dummy=None):
        batch, width, vocab = target_probs.shape
        _geometry(batch, width)
        device = target_probs.device
        for value, shape, dtype, name in ((draft_probs, (batch, width - 1, vocab), torch.float32, "draft_probs"),
                (draft_token_ids, (batch, width - 1), torch.int64, "draft_token_ids"),
                (target_probs, (batch, width, vocab), torch.float32, "target_probs")):
            _tensor(value, shape, dtype, device, name)
        _metadata(requests, slots, generations, live_rows, batch, device)
        if vocab != requests.vocab_size:
            raise ValueError("verification vocabulary must match request state")
        for name in ("generation", "target_offset"):
            _tensor(getattr(rng, name), (requests.capacity,), torch.int64, device, f"rng.{name}")
        self.draft_probs, self.drafts, self.target_probs = draft_probs, draft_token_ids, target_probs
        self.state, self.slots, self.generations, self.live_rows, self.rng = requests, slots, generations, live_rows, rng
        self.draft_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device) if draft_valid is None else draft_valid
        self.target_valid = torch.ones((batch, width), dtype=torch.bool, device=device) if target_valid is None else target_valid
        _tensor(self.draft_valid, (batch, width - 1), torch.bool, device, "draft_valid")
        _tensor(self.target_valid, (batch, width), torch.bool, device, "target_valid")
        self.output = SpeculativeAcceptance.allocate(batch, width, device) if output is None else output
        self.output.validate(batch, width, device)
        self.rows, self.columns = torch.arange(batch, device=device), torch.arange(width, device=device)
        self.dummy = (torch.arange(vocab, device=device) == 0).float() if dummy is None else dummy
        _tensor(self.dummy, (vocab,), torch.float32, device, "dummy probability distribution")
        self.layout = self.scratch_layout(batch, width, vocab)
        for name, tensor in bind_scratch(self.layout,
                                        device=device, workspace=workspace).items():
            setattr(self, name, tensor)
        self.draw_reservation = 4 * ((width + 1 + 3) // 4)
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        self._has_token_limits = token_limits is not None
        self._prepared = False
        self.broadcast = None
        from .probability_mask import PreparedProbabilityMask

        outputs = (self.safe_draft_probs, self.safe_target_probs)
        self.probability_masks = (
            PreparedProbabilityMask(self.draft_probs, self.safe_draft_probs, self.output.valid,
                token_limits, self.dummy, limit_offset=1, outputs=outputs),
            PreparedProbabilityMask(self.target_probs, self.safe_target_probs, self.output.valid,
                token_limits, self.dummy, limit_offset=0, outputs=outputs),
        )

    def prepare_broadcast(self, **kwargs):
        from hyperflare_recipes.components.collectives import PreparedBroadcast

        self.broadcast = PreparedBroadcast(tuple(vars(self.output).values()), **kwargs)

    def prepare(self):
        if self.target_probs.device.type != "cuda":
            raise ValueError("FlashInfer chain verification requires CUDA")
        from flashinfer import sampling
        self._flashinfer = sampling
        for mask in self.probability_masks:
            mask.prepare()
        self._prepared = True
        self()

    def __call__(self):
        scratch = {name: getattr(self, name) for name in self.layout}
        return self.run(scratch, self.draft_probs, self.target_probs, self.target_valid)

    def release_scratch(self):
        for name in self.layout:
            setattr(self, name, None)
        self.draft_probs = None
        self.target_probs = None
        self.target_valid = None
        for mask in self.probability_masks:
            mask.source = None
            mask.destination = None
            mask.snapshot = None
            if mask.kernel is not None:
                mask.kernel.args = ()

    def functional(self, *, session=None, dynamic_inputs=False):
        self.release_scratch()
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = self.token_limits = None
        self.output = self.drafts = self.draft_valid = None
        self.rows = self.columns = self.dummy = None
        for mask in self.probability_masks:
            mask.valid = mask.dummy = None
            if dynamic_inputs:
                mask.limits = None
        self._functional = True
        if self.broadcast is not None:
            self.broadcast.functional(session=session)
        return self

    def run(self, scratch, draft_probs, target_probs, target_valid, *, drafts=None, draft_valid=None, disjoint=False, consume_inputs=False, slots=None, generations=None, live_rows=None, token_limits=None):
        if not self._prepared:
            raise RuntimeError("chain verification requires prepare() before capture")
        functional = getattr(self, "_functional", False)
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live_rows if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        if (token_limits is not None) != self._has_token_limits:
            raise ValueError("verification token limits must match the prepared mask contract")
        out = (SpeculativeAcceptance.allocate(target_probs.shape[0], target_probs.shape[1], target_probs.device)
               if functional else self.output)
        drafts = self.drafts if drafts is None else drafts
        draft_valid = self.draft_valid if draft_valid is None else draft_valid
        rows = torch.arange(target_probs.shape[0], device=target_probs.device) if functional else self.rows
        columns = torch.arange(target_probs.shape[1], device=target_probs.device) if functional else self.columns
        dummy = (torch.arange(target_probs.shape[-1], device=target_probs.device) == 0).float() if functional else self.dummy
        draft_source, target_source = draft_probs, target_probs
        safe, live = _live(self.state, slots, generations, live_rows, rows)
        if token_limits is None:
            valid = live & draft_valid.all(-1) & target_valid.all(-1)
            valid &= ((drafts >= 0) & (drafts < self.state.vocab_size)).all(-1)
            ids = drafts
        else:
            target_used = columns[None, :] < token_limits[:, None]
            draft_used = columns[None, :-1] < token_limits[:, None] - 1
            valid = live & (draft_valid | ~draft_used).all(-1) & (target_valid | ~target_used).all(-1)
            valid &= (((drafts >= 0) & (drafts < self.state.vocab_size)) | ~draft_used).all(-1)
            valid &= (token_limits >= 1) & (token_limits <= target_probs.shape[1])
            ids = torch.where(draft_used, drafts, 0)
        if draft_source.device.type == "cuda":
            batch, width, vocab = target_source.shape
            blocks = triton.cdiv(vocab, _SCORE_BLOCK)
            block_count = max(16, triton.next_power_of_2(blocks))
            valid = valid.clone()
            limits_arg = valid if token_limits is None else token_limits
            limited = token_limits is not None
            for probabilities, cols, limit_offset in (
                (draft_source, width - 1, 1),
                (target_source, width, 0),
            ):
                if cols > 0:
                    block_valid = torch.empty((batch * cols, blocks), dtype=torch.int32, device=probabilities.device)
                    block_mass = torch.empty((batch * cols, blocks), dtype=torch.float32, device=probabilities.device)
                    torch.library.wrap_triton(_validate_probabilities_blocks)[(batch * cols, blocks)](
                        probabilities, limits_arg, block_valid, block_mass,
                        COLUMNS=cols, V=vocab, LIMITED=limited, LIMIT_OFFSET=limit_offset,
                        BLOCK=_SCORE_BLOCK, BLOCKS=blocks, enable_fp_fusion=False,
                    )
                    torch.library.wrap_triton(_validate_probabilities_finish)[(batch,)](
                        block_valid, block_mass, valid,
                        COLUMNS=cols, BLOCKS=blocks, BLOCK_COUNT=block_count,
                        enable_fp_fusion=False,
                    )
        else:
            if token_limits is not None:
                draft_probs = torch.where(draft_used[:, :, None], draft_probs, dummy)
                target_probs = torch.where(target_used[:, :, None], target_probs, dummy)
            for probabilities in (draft_probs, target_probs):
                slices = _sliced(probabilities)
                entries = (torch.isfinite(slices) & (slices >= 0)).all(-1).all(-1)
                mass = slices.sum(-1).sum(-1)
                valid &= (entries & torch.isfinite(mass) & ((mass - 1).abs() <= 1e-4)).all(-1)
        out.valid.copy_(valid)
        in_place = consume_inputs and draft_source.device.type == "cuda" and (disjoint or functional)
        if in_place:
            from .probability_mask import _MASK_BLOCK, _mask_invalid_probabilities
            batch, width, vocab = target_source.shape
            mask_blocks = triton.cdiv(vocab, _MASK_BLOCK)
            limits_arg = out.valid if token_limits is None else token_limits
            limited = token_limits is not None
            if width > 1:
                torch.library.wrap_triton(_mask_invalid_probabilities)[(batch * (width - 1), mask_blocks)](
                    draft_source, out.valid, limits_arg, dummy,
                    COLUMNS=width - 1, VOCAB=vocab, LIMITED=limited, LIMIT_OFFSET=1, BLOCK=_MASK_BLOCK,
                )
            torch.library.wrap_triton(_mask_invalid_probabilities)[(batch * width, mask_blocks)](
                target_source, out.valid, limits_arg, dummy,
                COLUMNS=width, VOCAB=vocab, LIMITED=limited, LIMIT_OFFSET=0, BLOCK=_MASK_BLOCK,
            )
            safe_draft_probs, safe_target_probs = draft_source, target_source
        elif disjoint or functional:
            self.probability_masks[0].run_disjoint(draft_source, scratch["safe_draft_probs"],
                out.valid, token_limits, dummy)
            self.probability_masks[1].run_disjoint(target_source, scratch["safe_target_probs"],
                out.valid, token_limits, dummy)
            safe_draft_probs, safe_target_probs = scratch["safe_draft_probs"], scratch["safe_target_probs"]
        else:
            if token_limits is not None:
                for mask in self.probability_masks:
                    mask.stage()
            for mask in self.probability_masks:
                if token_limits is None:
                    mask.stage()
                mask()
            safe_draft_probs, safe_target_probs = scratch["safe_draft_probs"], scratch["safe_target_probs"]
        scratch["safe_ids"].copy_(torch.where(valid[:, None], ids, 0))
        scratch["seed_bits"].copy_(self.state.seed.view(torch.int64)[safe] ^ TARGET_RNG_DOMAIN)
        scratch["offset"].copy_(torch.where(self.rng.generation[safe] == generations, self.rng.target_offset[safe], 0))
        scratch["independent_accepted"].zero_()
        scratch["emitted_drafts"].zero_()
        tokens, _, _ = verify_chain(safe_draft_probs, scratch["safe_ids"], safe_target_probs,
            scratch["independent_accepted"], scratch["emitted_drafts"], seed=scratch["seed_bits"], offset=scratch["offset"])
        accepted = scratch["emitted_drafts"]
        if token_limits is None:
            out.offered_drafts.fill_(drafts.shape[1])
        else:
            # The fixed-width library may accept dummy columns beyond a short
            # tail. Only the real prefix belongs to the commit contract.
            out.offered_drafts.copy_((token_limits - 1).clamp(0, drafts.shape[1]))
            accepted = torch.minimum(accepted, out.offered_drafts)
        out.token_ids.copy_(tokens)
        out.accepted_drafts.copy_(torch.where(valid, accepted, 0))
        out.proposed_count.copy_(torch.where(valid, accepted + 1, 0))
        out.rng_increment.copy_(torch.where(valid, self.draw_reservation, 0))
        out.token_ids.masked_fill_(~valid[:, None], -1)
        if drafts.shape[1]:
            indices = scratch["safe_ids"].long().unsqueeze(-1)
            draft = safe_draft_probs.gather(-1, indices).squeeze(-1)
            target = safe_target_probs[:, :-1].gather(-1, indices).squeeze(-1)
            ratio = torch.where(draft > 0, (target / draft).clamp(max=1.), (target > 0).float())
            # Serial products preserve monotonicity despite FP32 rounding at unit ratios.
            prefixes = [ratio[:, 0]]
            for depth in range(1, drafts.shape[1]):
                prefixes.append(prefixes[-1] * ratio[:, depth])
            out.survival.fill_(-1.)
            out.survival[:, :drafts.shape[1]].copy_(torch.where(valid[:, None], torch.stack(prefixes, -1), -1.))
        if self.broadcast is not None:
            if functional:
                self.broadcast(tuple(vars(out).values()))
            else:
                self.broadcast()
        return out


@dataclass
class SpeculativeCommitOutput:
    emitted_ids: torch.Tensor
    committed_input_ids: torch.Tensor
    emitted_count: torch.Tensor
    accepted_count: torch.Tensor
    accepted_drafts: torch.Tensor
    commit_column: torch.Tensor
    consumed_before: torch.Tensor
    generated_before: torch.Tensor
    history_before: torch.Tensor


class PreparedSpeculativeStateCommit:
    """Commit a verified chain prefix, optionally publishing native completion vectors.

    A round emitting t tokens commits verification input t-1, leaving emitted
    token t-1 pending. Exact snapshot maintenance selects the committed state
    column after the request's model submissions have drained.
    """

    def __init__(self, requests: DeviceRequestState, acceptance: SpeculativeAcceptance,
                 input_ids, slots, generations, live_rows, completion, frame_index,
                 submission_sequence, *, logits=None, logprobs=None, rng=None, draft_context_lag=1, token_limits=None, buffers=None,
                 verification_width=None):
        records = None if completion is None else completion.records
        batch, width = input_ids.shape
        tokens = width if completion is None else completion.token_capacity
        if width > tokens:
            raise ValueError("native speculative width exceeds completion token capacity")
        reported_width = width if verification_width is None else verification_width
        if type(reported_width) is not int or not width <= reported_width <= tokens:
            raise ValueError("verification_width must be an integer between native speculative width and completion token capacity")
        self.token_capacity = tokens
        self.verification_width = reported_width
        record_fields = VECTOR_TOKENS_FIELD + tokens
        _geometry(batch, width)
        device = input_ids.device
        if draft_context_lag is not None and (type(draft_context_lag) is not int or draft_context_lag < 0):
            raise ValueError("draft_context_lag must be a nonnegative token count or None")
        self.draft_context_lag = draft_context_lag
        self.history = getattr(requests, "ple_history", None)
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        if completion is None:
            if logits is not None or logprobs is not None:
                raise ValueError("private state commit does not publish logprobs")
        elif logprobs is None:
            if logits is None or logits.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError("target_logits requires BF16 or FP32 storage")
            _tensor(logits, (batch, width, requests.vocab_size), logits.dtype, device, "target_logits")
        elif logits is not None:
            raise ValueError("raw target logits and a prepared logprob reduction are mutually exclusive")
        elif not callable(logprobs) or not callable(getattr(logprobs, "prepare", None)):
            raise TypeError("the logprob reduction requires prepare() and captured execution")
        _tensor(input_ids, (batch, width), torch.int64, device, "input_ids")
        _metadata(requests, slots, generations, live_rows, batch, device)
        acceptance.validate(batch, width, device)
        if completion is not None:
            validate_completion_buffers(completion.buffers(), requests.capacity, tokens)
            _tensor(records, (2, requests.capacity, record_fields), torch.int64, device, "completion_records")
            _tensor(frame_index, (1,), torch.int32, device, "frame_index")
            _tensor(submission_sequence, (1,), torch.int64, device, "submission_sequence")
        if rng is not None:
            for name in ("generation", "target_offset"):
                _tensor(getattr(rng, name), (requests.capacity,), torch.int64, device, f"rng.{name}")
        self.requested = None if completion is None else completion.requested
        self.logprobs = None if completion is None else (PreparedLogprobs(logits, completion, slots, generations, live_rows, frame_index)
                        if logprobs is None else logprobs)
        self.state, self.acceptance, self.inputs, self.slots = requests, acceptance, input_ids, slots
        self.generations, self.live, self.records, self.frame, self.sequence = generations, live_rows, records, frame_index, submission_sequence
        self.rng = rng
        self.rows, self.columns = torch.arange(batch, device=device), torch.arange(width, device=device)
        self.eos_columns = torch.arange(requests.eos_token_ids.shape[1], device=device)
        self.history_columns = torch.arange(2, device=device)
        def zeros(shape, dtype=torch.int64):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)
        self.emitted_ids = zeros(input_ids.shape).fill_(-1)
        self.committed_input_ids = zeros(input_ids.shape).fill_(-1)
        self.emitted_count = zeros((batch,), torch.int32)
        self.accepted_count = zeros((batch,), torch.int32)
        self.accepted_drafts = zeros((batch,), torch.int32)
        self.commit_column = zeros((batch,), torch.int32).fill_(-1)
        self.consumed_before = zeros((batch,))
        self.generated_before = zeros((batch,))
        self.history_before = zeros((batch, 2))
        # Pool-backed request state is staged here, so compiled commits write the pool without copying it.
        self.consumed_after = zeros((requests.capacity,))
        self.history_after = zeros((requests.capacity, 2))
        # One extra entry receives the rows that own no slot.
        self.owners = zeros((requests.capacity + 1,))
        self._records = zeros((requests.capacity, record_fields))
        self.survival = None if completion is None else completion.speculative_survival
        self._survival = zeros((requests.capacity, tokens - 1), torch.float32) if self.survival is not None else None
        self.survival_columns = torch.arange(tokens - 1, device=device)
        self.idle_record = _idle_completion_record(
            record_fields, device=device, draft_context_lag=draft_context_lag)

    def prepare(self):
        if self.logprobs is not None:
            self.logprobs.prepare()

    _output_names = ("emitted_ids", "committed_input_ids", "emitted_count", "accepted_count",
                     "accepted_drafts", "commit_column", "consumed_before", "generated_before", "history_before")
    _temporary_names = ("owners", "consumed_after", "history_after", "_records", "_survival")

    def functional(self, *, session=None, dynamic_inputs=False):
        if getattr(self, "_functional", False):
            return self
        def layout(names):
            return {name: (tuple(tensor.shape), tensor.stride(), tensor.dtype)
                    for name in names if (tensor := getattr(self, name)) is not None}
        self._output_layout = layout(self._output_names)
        self._temporary_layout = layout(self._temporary_names)
        self._record_fields = self.idle_record.numel()
        for name in (*self._output_names, *self._temporary_names, "acceptance", "inputs",
                     "rows", "columns", "eos_columns", "history_columns", "survival_columns", "idle_record"):
            setattr(self, name, None)
        if dynamic_inputs:
            self.slots = self.generations = self.live = self.token_limits = None
        if self.logprobs is not None:
            self.logprobs.functional(session=session, dynamic_inputs=dynamic_inputs)
        self._functional = True
        return self

    def _logprobs_requested(self, slots, live_rows) -> bool:
        if self.requested is None:
            return False
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            return True
        try:
            if torch.cuda.is_current_stream_capturing():
                return True
        except RuntimeError:
            pass
        n_live = min(int(live_rows[0].item()), int(slots.numel()))
        if n_live <= 0:
            return False
        active_slots = slots[:n_live]
        valid = (active_slots >= 0) & (active_slots < self.requested.numel())
        if not bool(valid.any().item()):
            return False
        return bool((self.requested[active_slots[valid].long()] != 0).any().item())

    def __call__(self, logits=None, *, acceptance=None, inputs=None,
                 slots=None, generations=None, live_rows=None, token_limits=None, sample_indices=None):
        functional = getattr(self, "_functional", False)
        state = self.state
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        acceptance = self.acceptance if acceptance is None else acceptance
        inputs = self.inputs if inputs is None else inputs
        if functional:
            output = {name: torch.empty_strided(shape, stride, dtype=dtype, device=inputs.device)
                      for name, (shape, stride, dtype) in self._output_layout.items()}
            out = SpeculativeCommitOutput(**output)
            if self.history is None:
                out.history_before.zero_()
            scratch = {name: torch.empty_strided(shape, stride, dtype=dtype, device=inputs.device)
                       for name, (shape, stride, dtype) in self._temporary_layout.items()}
            rows = torch.arange(inputs.shape[0], device=inputs.device)
            columns = torch.arange(inputs.shape[1], device=inputs.device)
            eos_columns = torch.arange(state.eos_token_ids.shape[1], device=inputs.device)
            history_columns = torch.arange(2, device=inputs.device)
            survival_columns = torch.arange(self.token_capacity - 1, device=inputs.device)
            idle_record = _idle_completion_record(
                self._record_fields, device=inputs.device, draft_context_lag=self.draft_context_lag)
        else:
            out = self
            scratch = {name: getattr(self, name) for name in self._temporary_names}
            rows, columns = self.rows, self.columns
            eos_columns, history_columns = self.eos_columns, self.history_columns
            survival_columns, idle_record = self.survival_columns, self.idle_record
        owners = scratch["owners"]
        consumed_after, history_after = scratch["consumed_after"], scratch["history_after"]
        record_output, survival_output = scratch.get("_records"), scratch.get("_survival")
        counter = state.rng_counter.view(torch.int64)
        if (
            self.history is None
            and inputs.is_cuda
            and inputs.shape[0] <= 64
            and inputs.shape[1] <= 16
            and state.capacity <= 64
            and counter.numel() == state.capacity
        ):
            from hyperflare_recipes.components.sm103_inkling2_seams_kernel import loaded_if_ready

            seams = loaded_if_ready(inputs.device)
            if seams is not None:
                seams.launch_fused_speculative_commit_pdl(
                    state.generation,
                    state.status,
                    state.error_code,
                    state.consumed_tokens,
                    state.generated_tokens,
                    state.pending_token,
                    state.max_new_tokens,
                    state.eos_token_ids,
                    state.eos_count,
                    counter,
                    state.histogram,
                    None if self.rng is None else self.rng.generation,
                    None if self.rng is None else self.rng.target_offset,
                    slots.contiguous(),
                    generations.contiguous(),
                    live_rows.contiguous(),
                    inputs.contiguous(),
                    acceptance.token_ids.contiguous(),
                    acceptance.proposed_count.contiguous(),
                    acceptance.accepted_drafts.contiguous(),
                    acceptance.offered_drafts.contiguous(),
                    acceptance.valid.contiguous(),
                    acceptance.rng_increment.contiguous(),
                    None if self.survival is None else acceptance.survival.contiguous(),
                    None if token_limits is None else token_limits.contiguous(),
                    None,
                    self.records,
                    self.survival,
                    self.frame,
                    self.sequence,
                    out.emitted_ids,
                    out.committed_input_ids,
                    out.emitted_count,
                    out.accepted_count,
                    out.accepted_drafts,
                    out.commit_column,
                    out.consumed_before,
                    out.generated_before,
                    out.history_before,
                    int(state.vocab_size),
                    int(self.token_capacity),
                    -1 if self.draft_context_lag is None else int(self.draft_context_lag),
                )
                if self.records is not None and self._logprobs_requested(slots, live_rows):
                    if logits is None:
                        self.logprobs()
                    elif sample_indices is not None:
                        self.logprobs.run(logits, slots=slots, generations=generations, live_rows=live_rows,
                                          sample_indices=sample_indices)
                    else:
                        self.logprobs.run(logits, slots=slots, generations=generations, live_rows=live_rows)
                return out
        width = columns.numel()
        safe = slots.long().clamp(0, state.capacity - 1)
        selected = ((rows < live_rows[0]) & (live_rows[0] >= 0) & (live_rows[0] <= rows.numel())
            & (slots >= 0) & (slots < state.capacity) & (state.generation[safe] == generations))
        out.consumed_before.copy_(state.consumed_tokens[safe])
        out.generated_before.copy_(state.generated_tokens[safe])
        if self.history is not None:
            out.history_before.copy_(self.history[safe])

        # Every row commits from its slot's last selected row, which alone writes the slot's state.
        # Rows are evaluated together from the state before the round; each slot then takes its
        # owner's values in one update, so no slot is written twice whatever the core capacity.
        matches = selected[:, None] & selected[None, :] & (slots[:, None] == slots[None, :])
        count = matches.sum(1)
        # Clamp amax into [0, B - 1] so masked Triton lanes on non-power-of-two
        # batch capacities (e.g. B=6, 12, 24) never index with INT64_MIN.
        row = torch.where(matches, rows[None, :], 0).amax(1).clamp(0, rows.numel() - 1)
        leader = selected & (row == rows)
        ids = acceptance.token_ids[row]
        inputs = inputs[row]
        proposed = acceptance.proposed_count[row].long()
        accepted = acceptance.accepted_drafts[row].long()
        offered = acceptance.offered_drafts[row].long()
        distribution_valid = acceptance.valid[row]
        increment = acceptance.rng_increment[row]
        status_before, error_before = state.status[safe], state.error_code[safe]
        generated_before, pending_before = state.generated_tokens[safe], state.pending_token[safe]
        max_new_tokens = state.max_new_tokens[safe]
        remaining = (max_new_tokens - generated_before).clamp_min(0)
        enabled = (count == 1) & (status_before == RUNNING) & (remaining > 0)
        proposal = columns[None, :] < proposed[:, None]
        framing_valid = ((offered >= 0) & (offered <= width - 1)
            & (pending_before >= 0) & (pending_before < state.vocab_size)
            & (inputs[:, 0] == pending_before))
        framing_valid &= (((ids >= 0) & (ids < state.vocab_size)) | ~proposal).all(-1)
        framing_valid &= (((inputs >= 0) & (inputs < state.vocab_size)) | ~proposal).all(-1)
        framing_valid &= ((ids[:, :-1] == inputs[:, 1:]) | ~(columns[None, :-1] < accepted[:, None])).all(-1)
        if self.rng is None:
            framing_valid &= increment == 0
        else:
            framing_valid &= increment >= 0
        if token_limits is not None:
            limits = token_limits[row]
            framing_valid &= (limits >= 1) & (limits <= width)
        shape_valid = (framing_valid & (proposed >= 1) & (proposed <= width)
            & (accepted == proposed - 1) & (offered >= accepted))
        valid = distribution_valid & shape_valid
        eos = ((ids[:, :, None] == state.eos_token_ids[safe][:, None, :])
            & (eos_columns[None, None, :] < state.eos_count[safe][:, None, None])).any(-1)
        eos_position = torch.where(eos & proposal, columns[None, :] + 1, width).amin(-1)
        emitted = torch.minimum(torch.minimum(proposed, remaining), eos_position)
        if token_limits is not None:
            emitted = torch.minimum(emitted, token_limits[row])
        emitted = torch.where(enabled & valid, emitted, 0)
        emitted_drafts = torch.minimum(accepted.clamp_min(0), emitted)
        take = columns[None, :] < emitted[:, None]
        pending = ids.gather(1, (emitted - 1).clamp(0, width - 1)[:, None])[:, 0]
        consumed = state.consumed_tokens[safe] + emitted
        generated = generated_before + emitted
        terminal = (generated >= max_new_tokens) | (eos & take).any(-1)
        failed = enabled & ~valid
        duplicate = count > 1
        status = torch.where(duplicate | failed, ERROR,
            torch.where((count == 1) & (status_before == RUNNING) & (terminal | (remaining == 0)), FINISHED, status_before))
        speculation_valid = torch.where(
            distribution_valid, shape_valid, framing_valid & (shape_valid | ((proposed == 0) & (accepted == 0)))
        )
        error = torch.where(duplicate, DUPLICATE_SLOT,
            torch.where(failed, torch.where(speculation_valid, INVALID_DISTRIBUTION, INVALID_SPECULATION), error_before))
        generation = state.generation[safe]
        counter = state.rng_counter.view(torch.int64)
        counters = counter[safe] + emitted.view(-1, *([1] * (counter.dim() - 1)))
        if self.history is not None:
            history = self.history[safe]
            tail = torch.cat((history, inputs), 1).gather(1, emitted[:, None] + history_columns[None, :])
            history = torch.where((emitted > 0)[:, None], tail, history)
        if self.rng is not None:
            offset = self.rng.target_offset[safe]
            base = torch.where(self.rng.generation[safe] == generation, offset, 0)
            advance = (emitted > 0) & (increment > 0)
            rng_offset = torch.where(advance, base + increment, offset)
            rng_generation = torch.where(advance, generation, self.rng.generation[safe])
        live = enabled & valid
        if self.records is not None:
            record = torch.cat((torch.stack((generation, self.sequence.expand_as(generation), consumed, generated,
                torch.where(emitted > 0, pending, -1), status.long(), error.long(), torch.zeros_like(emitted), emitted,
                torch.where(live, offered, 0), emitted_drafts, torch.zeros_like(emitted),
                torch.full_like(emitted, -1),
                ((consumed - self.draft_context_lag).clamp_min(0) if self.draft_context_lag is not None
                 else torch.full_like(emitted, -1)),
                torch.zeros_like(emitted), torch.full_like(emitted, self.verification_width)), 1),
                torch.where(take, ids, -1), torch.full((emitted.numel(), self.token_capacity - width), -1, dtype=torch.int64, device=ids.device)), 1)

        # Records and per-row outputs precede request-state mutation: compiled graphs must not
        # re-derive enabled/valid fields from the status and token counts this round rewrites.
        out.emitted_ids.copy_(torch.where(selected[:, None] & take, ids, -1))
        out.committed_input_ids.copy_(torch.where(selected[:, None] & take, inputs, -1))
        out.emitted_count.copy_(torch.where(selected, emitted, 0))
        out.accepted_count.copy_(torch.where(selected, emitted, 0))
        out.accepted_drafts.copy_(torch.where(selected, emitted_drafts, 0))
        out.commit_column.copy_(torch.where(selected, emitted - 1, -1))
        owners.fill_(-1)
        owners.scatter_(0, torch.where(leader, safe, state.capacity), rows)
        owner = owners[:state.capacity]
        owned, source = owner >= 0, owner.clamp_min(0)
        if survival_output is not None:
            logical = torch.minimum(offered, (remaining - 1).clamp_min(0))
            if token_limits is not None:
                logical = torch.minimum(logical, (token_limits[row] - 1).clamp_min(0))
            extent = torch.minimum(logical, torch.where(emitted > emitted_drafts, logical, emitted_drafts))
            observed = owned[:, None] & live[source, None] & (survival_columns < extent[source, None])
            values = torch.cat((acceptance.survival[row][source],
                torch.full((state.capacity, self.token_capacity - width), -1., device=ids.device)), 1)
            survival_output.copy_(torch.where(observed, values, -1.))
            self.survival.index_copy_(0, self.frame.long(), survival_output.unsqueeze(0))

        def updated(tensor, values):
            mask = owned.view(-1, *([1] * (tensor.dim() - 1)))
            return torch.where(mask, values[source].to(tensor.dtype), tensor)

        def commit(tensor, values):
            tensor.copy_(updated(tensor, values))

        # Consumed tokens and history may be views of the state pool: both are read before
        # either is written, so compiled commits never materialize an updated pool.
        consumed_after.copy_(updated(state.consumed_tokens, consumed))
        if self.history is not None:
            history_after.copy_(updated(self.history, history))
        if self.records is not None:
            record_output.copy_(torch.where(owned[:, None], record[source], idle_record))
        state.histogram.view(-1).scatter_add_(0, (safe[:, None] * state.vocab_size
            + ids.clamp(0, state.vocab_size - 1)).view(-1), (take & leader[:, None]).to(torch.int32).view(-1))
        commit(state.generated_tokens, generated)
        commit(state.pending_token, torch.where(emitted > 0, pending, pending_before))
        commit(counter, counters)
        commit(state.status, status)
        commit(state.error_code, error)
        if self.rng is not None:
            commit(self.rng.target_offset, rng_offset)
            commit(self.rng.generation, rng_generation)
        state.consumed_tokens.copy_(consumed_after)
        if self.history is not None:
            self.history.copy_(history_after)
        if self.records is not None:
            self.records.index_copy_(0, self.frame.long(), record_output.unsqueeze(0))
            if self._logprobs_requested(slots, live_rows):
                if logits is None:
                    self.logprobs()
                elif sample_indices is not None:
                    self.logprobs.run(logits, slots=slots, generations=generations, live_rows=live_rows,
                                      sample_indices=sample_indices)
                else:
                    self.logprobs.run(logits, slots=slots, generations=generations, live_rows=live_rows)
        return out


class PreparedSpeculativeCommit(PreparedSpeculativeStateCommit):
    """Commit a verified prefix and publish the prepared completion token vector."""

    def __init__(self, requests, acceptance, input_ids, slots, generations, live_rows,
                 completion, frame_index, submission_sequence, **kwargs):
        if completion is None:
            raise ValueError("native speculative commit requires completion storage")
        super().__init__(requests, acceptance, input_ids, slots, generations, live_rows,
                         completion, frame_index, submission_sequence, **kwargs)
