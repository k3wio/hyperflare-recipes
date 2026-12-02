# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Error classification between invalid probability distributions and invalid speculative framing."""

import pytest
import torch

from ignition.components.completion import CompletionOutputs
from ignition.components.sampling import DeviceRequestState, ERROR, INVALID_DISTRIBUTION, RequestAdmission
from hyperflare_recipes.components.speculation import (
    INVALID_SPECULATION,
    PreparedSpeculativeCommit,
    SpeculativeAcceptance,
    SpeculativeRngState,
)


class _NoLogprobs:
    def prepare(self):
        pass

    def functional(self, *, session=None, dynamic_inputs=False):
        return self

    def __call__(self):
        pass

    def run(self, logits, *, slots=None, generations=None, live_rows=None):
        pass


def _commit_fixture(*, width=4, slot=1, token_limit=None, functional=False):
    state = DeviceRequestState.allocate("cpu", vocab_size=32, capacity=4)
    state.admit(
        slot,
        RequestAdmission(generation=5, seed=101, max_new_tokens=16, temperature=1.0, top_k=0, top_p=1.0),
        [1, 2],
        consumed_tokens=2,
    )
    state.generated_tokens[slot] = 1
    state.pending_token[slot] = 3
    state.histogram[slot, 3] = 1
    state.rng_counter[slot] = 1

    slots = torch.tensor([slot], dtype=torch.int32)
    generations = torch.tensor([5], dtype=torch.int64)
    live_rows = torch.tensor([1], dtype=torch.int32)
    inputs = torch.arange(3, 3 + width, dtype=torch.int64).unsqueeze(0)
    acceptance = SpeculativeAcceptance.allocate(1, width, "cpu")
    completion = CompletionOutputs.allocate((2, 4, 16 + max(width, 8)), device="cpu")
    frame = torch.tensor([0], dtype=torch.int32)
    sequence = torch.tensor([11], dtype=torch.int64)
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    rng.generation[slot] = 5
    rng.target_offset[slot] = 24
    limits = None if token_limit is None else torch.tensor([token_limit], dtype=torch.int32)

    commit = PreparedSpeculativeCommit(
        state,
        acceptance,
        inputs,
        slots,
        generations,
        live_rows,
        completion,
        frame,
        sequence,
        logprobs=_NoLogprobs(),
        rng=rng,
        token_limits=limits,
    )
    commit.prepare()
    if functional:
        commit.functional()
    return state, acceptance, inputs, completion, rng, commit, limits


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("token_limit", [None, 3])
def test_invalid_distribution_with_zeroed_proposal_reports_invalid_distribution(functional, token_limit):
    state, acceptance, inputs, completion, rng, commit, limits = _commit_fixture(
        width=4, token_limit=token_limit, functional=functional
    )
    acceptance.token_ids.fill_(-1)
    acceptance.proposed_count.zero_()
    acceptance.accepted_drafts.zero_()
    acceptance.offered_drafts.fill_(3 if token_limit is None else token_limit - 1)
    acceptance.valid.fill_(False)
    acceptance.rng_increment.zero_()
    histogram_before = state.histogram.clone()

    result = (
        commit(torch.zeros((1, 4, 32)), acceptance=acceptance, inputs=inputs, token_limits=limits)
        if functional
        else commit()
    )

    assert result.emitted_count.tolist() == [0]
    assert state.status[1].item() == ERROR
    assert state.error_code[1].item() == INVALID_DISTRIBUTION
    assert completion.records[0, 1, 5:7].tolist() == [ERROR, INVALID_DISTRIBUTION]
    assert state.consumed_tokens[1].item() == 2
    assert state.generated_tokens[1].item() == 1
    assert state.pending_token[1].item() == 3
    assert rng.target_offset[1].item() == 24
    assert torch.equal(state.histogram, histogram_before)


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize(
    "mutation",
    [
        "zero_proposed",
        "excess_proposed",
        "accepted_mismatch",
        "offered_below_accepted",
        "offered_above_width",
        "pending_mismatch",
        "zero_token_limit",
    ],
)
def test_valid_distribution_with_invalid_shape_reports_invalid_speculation(functional, mutation):
    token_limit = 0 if mutation == "zero_token_limit" else None
    state, acceptance, inputs, completion, rng, commit, limits = _commit_fixture(
        width=4, token_limit=token_limit, functional=functional
    )
    acceptance.token_ids.copy_(inputs + 1)
    acceptance.proposed_count.fill_(3)
    acceptance.accepted_drafts.fill_(2)
    acceptance.offered_drafts.fill_(3)
    acceptance.valid.fill_(True)
    acceptance.rng_increment.fill_(8)

    if mutation == "zero_proposed":
        acceptance.proposed_count.zero_()
        acceptance.accepted_drafts.zero_()
    elif mutation == "excess_proposed":
        acceptance.proposed_count.fill_(5)
        acceptance.accepted_drafts.fill_(4)
    elif mutation == "accepted_mismatch":
        acceptance.accepted_drafts.fill_(1)
    elif mutation == "offered_below_accepted":
        acceptance.offered_drafts.fill_(1)
    elif mutation == "offered_above_width":
        acceptance.offered_drafts.fill_(4)
    elif mutation == "pending_mismatch":
        inputs[0, 0] = 9

    result = (
        commit(torch.zeros((1, 4, 32)), acceptance=acceptance, inputs=inputs, token_limits=limits)
        if functional
        else commit()
    )

    assert result.emitted_count.tolist() == [0]
    assert state.status[1].item() == ERROR
    assert state.error_code[1].item() == INVALID_SPECULATION
    assert completion.records[0, 1, 5:7].tolist() == [ERROR, INVALID_SPECULATION]
    assert rng.target_offset[1].item() == 24


@pytest.mark.parametrize(
    "violation",
    ["pending_mismatch", "pending_out_of_vocab", "offered_out_of_range", "zero_token_limit", "nonzero_accepted"],
)
def test_invalid_distribution_with_independent_framing_violation_reports_invalid_speculation(violation):
    token_limit = 0 if violation == "zero_token_limit" else 3
    state, acceptance, inputs, completion, _, commit, _ = _commit_fixture(width=4, token_limit=token_limit)
    acceptance.token_ids.fill_(-1)
    acceptance.proposed_count.zero_()
    acceptance.accepted_drafts.zero_()
    acceptance.offered_drafts.fill_(max(token_limit - 1, 0))
    acceptance.valid.fill_(False)
    acceptance.rng_increment.zero_()

    if violation == "pending_mismatch":
        inputs[0, 0] = 9
    elif violation == "pending_out_of_vocab":
        state.pending_token[1] = state.vocab_size
        inputs[0, 0] = state.vocab_size
    elif violation == "offered_out_of_range":
        acceptance.offered_drafts.fill_(4)
    elif violation == "nonzero_accepted":
        acceptance.accepted_drafts.fill_(2)

    commit()

    assert commit.emitted_count.tolist() == [0]
    assert state.status[1].item() == ERROR
    assert state.error_code[1].item() == INVALID_SPECULATION
    assert completion.records[0, 1, 5:7].tolist() == [ERROR, INVALID_SPECULATION]


def test_logprobs_requested_fullgraph_compile_and_proxy_trace():
    """Ensure _logprobs_requested never triggers Dynamo graph breaks via stream-capture checks."""
    from torch.fx.experimental.proxy_tensor import make_fx

    _, _, _, completion, _, commit, _ = _commit_fixture(width=4, functional=True)
    slots = torch.tensor([1], dtype=torch.int32)
    live_rows = torch.tensor([1], dtype=torch.int32)

    completion.requested.zero_()
    assert commit._logprobs_requested(slots, live_rows) is False
    completion.requested[1] = 1
    assert commit._logprobs_requested(slots, live_rows) is True
    completion.requested.zero_()

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_probe(x, s, live):
        return x + 1 if commit._logprobs_requested(s, live) else x

    assert torch.equal(compiled_probe(torch.zeros(2), slots, live_rows), torch.ones(2))

    gm = make_fx(lambda x, s, live: x + 1 if commit._logprobs_requested(s, live) else x)(
        torch.zeros(2), slots, live_rows
    )
    assert torch.equal(gm(torch.zeros(2), slots, live_rows), torch.ones(2))
