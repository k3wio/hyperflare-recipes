# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared submission-row scalar steering bindings and subspace projection helpers."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
import torch

STEERING_PARAMETER = "steering_scale"
STEERING_BUFFER = "steering_scales"

TEXT_FORWARD_GRAPH_KINDS: frozenset[str] = frozenset((
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
))


def bind_steering_contract(
    inputs: dict[str, dict[str, dict]],
    *,
    enabled: bool,
) -> tuple[dict, ...]:
    """Attach submission-row core-parameter bindings to text-forward graph input maps."""
    if not enabled:
        return ()
    steering_binding = c.binding(
        STEERING_BUFFER,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=STEERING_PARAMETER,
    )
    for kind, kind_inputs in inputs.items():
        if kind in TEXT_FORWARD_GRAPH_KINDS:
            kind_inputs[STEERING_BUFFER] = steering_binding
    return (c.core_parameter(STEERING_PARAMETER, 0.0, minimum=0.0, maximum=1.0),)


def gather_token_steering_scale(
    steering_scales: torch.Tensor,
    request_rows: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather one submission-row FP32 steering scale per packed token row (0.0 on inactive rows)."""
    if steering_scales.ndim != 1 or steering_scales.dtype != torch.float32:
        raise ValueError("steering_scales must be a 1D FP32 submission-row tensor")
    if request_rows.ndim != 1:
        raise ValueError("request_rows must be a 1D token-row tensor")
    in_bounds = (request_rows >= 0) & (request_rows < steering_scales.numel())
    active = in_bounds if valid_mask is None else (in_bounds & valid_mask)
    safe_rows = request_rows.long().clamp(0, max(0, steering_scales.numel() - 1))
    token_scales = torch.where(active, steering_scales[safe_rows], 0.0)
    return token_scales.unsqueeze(1)


def project_subspace_steering(
    output: torch.Tensor,
    basis: torch.Tensor,
    strength: float,
    token_scale: torch.Tensor,
    *,
    gain_delta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply scaled orthonormal-subspace removal and optional row-gain rescaling.

    Intermediate FP32 projections allocate graph-owned temporary tensors during capture.
    Rows whose ``token_scale`` equals ``0.0`` (including ``-0.0``) retain exact input bits.
    """
    if strength == 0.0 and gain_delta is None:
        return output
    basis_2d = basis.unsqueeze(0) if basis.ndim == 1 else basis
    projected = output.float()
    if strength != 0.0:
        coords = projected @ basis_2d.t()
        delta = coords @ basis_2d
        projected = projected - (token_scale * strength) * delta
    if gain_delta is not None:
        projected = projected * (1.0 + token_scale * gain_delta.unsqueeze(0))
    steered = projected.to(output.dtype)
    return torch.where(token_scale == 0.0, output, steered)
