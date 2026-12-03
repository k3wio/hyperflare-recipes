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


def _project_subspace_steering_ref(
    output: torch.Tensor,
    basis_2d: torch.Tensor,
    strength: float,
    token_scale: torch.Tensor,
    gain_delta: torch.Tensor | None,
) -> torch.Tensor:
    projected = output.float()
    if strength != 0.0:
        coords = projected @ basis_2d.t()
        delta = coords @ basis_2d
        projected = projected - (token_scale * strength) * delta
    if gain_delta is not None:
        projected = projected * (1.0 + token_scale * gain_delta.unsqueeze(0))
    steered = projected.to(output.dtype)
    return torch.where(token_scale == 0.0, output, steered)


_TRITON_STEERING_KERNEL = None


def _get_triton_steering_kernel():
    global _TRITON_STEERING_KERNEL
    if _TRITON_STEERING_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _project_subspace_steering_kernel(
            X_PTR,
            OUT_PTR,
            BASIS_PTR,
            SCALE_PTR,
            GAIN_PTR,
            strength,
            x_row_stride,
            out_row_stride,
            scale_row_stride,
            H: tl.constexpr,
            RANK: tl.constexpr,
            HAS_STRENGTH: tl.constexpr,
            HAS_GAIN: tl.constexpr,
            IN_PLACE: tl.constexpr,
            BLOCK_H: tl.constexpr,
        ):
            row = tl.program_id(0).to(tl.int64)
            s = tl.load(SCALE_PTR + row * tl.cast(scale_row_stride, tl.int64)).to(tl.float32)
            if IN_PLACE:
                if s == 0.0:
                    return
            offs = tl.arange(0, BLOCK_H)
            mask = offs < H
            x_row = X_PTR + row * tl.cast(x_row_stride, tl.int64)
            out_row = OUT_PTR + row * tl.cast(out_row_stride, tl.int64)
            x_raw = tl.load(x_row + offs, mask=mask, other=0.0)
            if not IN_PLACE:
                if s == 0.0:
                    tl.store(out_row + offs, x_raw, mask=mask)
                    return
            x = x_raw.to(tl.float32)
            if HAS_STRENGTH:
                b0 = tl.load(BASIS_PTR + offs, mask=mask, other=0.0).to(tl.float32)
                dot0 = tl.sum(x * b0, axis=0)
                if RANK == 2:
                    b1 = tl.load(BASIS_PTR + H + offs, mask=mask, other=0.0).to(tl.float32)
                    dot1 = tl.sum(x * b1, axis=0)
                    delta = dot0 * b0 + dot1 * b1
                else:
                    delta = dot0 * b0
                x = x - (s * strength) * delta
            if HAS_GAIN:
                g = tl.load(GAIN_PTR + offs, mask=mask, other=0.0).to(tl.float32)
                x = x * (1.0 + s * g)
            tl.store(out_row + offs, x.to(x_raw.dtype), mask=mask)

        _TRITON_STEERING_KERNEL = _project_subspace_steering_kernel
    return _TRITON_STEERING_KERNEL


def _launch_triton_steering(
    output: torch.Tensor,
    out: torch.Tensor,
    basis_2d: torch.Tensor,
    strength: float,
    token_scale: torch.Tensor,
    gain_delta: torch.Tensor | None,
    *,
    in_place: bool,
) -> None:
    import triton

    rows, hidden = int(output.shape[0]), int(output.shape[1])
    if rows == 0:
        return
    rank = int(basis_2d.shape[0])
    block_h = triton.next_power_of_2(hidden)
    num_warps = 8 if block_h >= 2048 else 4
    kernel = _get_triton_steering_kernel()
    gain_ptr = basis_2d if gain_delta is None else gain_delta
    kernel[(rows,)](
        output,
        out,
        basis_2d,
        token_scale,
        gain_ptr,
        float(strength),
        output.stride(0),
        out.stride(0),
        token_scale.stride(0),
        H=hidden,
        RANK=rank,
        HAS_STRENGTH=strength != 0.0,
        HAS_GAIN=gain_delta is not None,
        IN_PLACE=in_place,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )


@torch.library.custom_op("hyperflare_recipes::project_subspace_steering", mutates_args=())
def _project_subspace_steering_op(
    output: torch.Tensor,
    basis_2d: torch.Tensor,
    strength: float,
    token_scale: torch.Tensor,
    gain_delta: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.empty_like(output)
    _launch_triton_steering(output, out, basis_2d, strength, token_scale, gain_delta, in_place=False)
    return out


@_project_subspace_steering_op.register_fake
def _project_subspace_steering_op_fake(
    output: torch.Tensor,
    basis_2d: torch.Tensor,
    strength: float,
    token_scale: torch.Tensor,
    gain_delta: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty_like(output)


@torch.library.custom_op("hyperflare_recipes::project_subspace_steering_inplace", mutates_args=("output",))
def _project_subspace_steering_inplace_op(
    output: torch.Tensor,
    basis_2d: torch.Tensor,
    strength: float,
    token_scale: torch.Tensor,
    gain_delta: torch.Tensor | None = None,
) -> None:
    _launch_triton_steering(output, output, basis_2d, strength, token_scale, gain_delta, in_place=True)


@_project_subspace_steering_inplace_op.register_fake
def _project_subspace_steering_inplace_op_fake(
    output: torch.Tensor,
    basis_2d: torch.Tensor,
    strength: float,
    token_scale: torch.Tensor,
    gain_delta: torch.Tensor | None = None,
) -> None:
    return None


def _can_use_triton_steering(
    output: torch.Tensor,
    basis_2d: torch.Tensor,
    token_scale: torch.Tensor,
    gain_delta: torch.Tensor | None,
) -> bool:
    if (
        not output.is_cuda
        or output.ndim != 2
        or output.stride(1) != 1
        or (output.shape[0] > 1 and output.stride(0) < output.shape[1])
        or output.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not basis_2d.is_cuda
        or basis_2d.device != output.device
        or basis_2d.ndim != 2
        or not basis_2d.is_contiguous()
        or basis_2d.shape[0] not in (1, 2)
        or basis_2d.shape[1] != output.shape[1]
        or output.shape[1] > 8192
        or not token_scale.is_cuda
        or token_scale.device != output.device
        or token_scale.dtype != torch.float32
        or token_scale.shape[0] != output.shape[0]
        or (token_scale.ndim == 2 and token_scale.shape[1] != 1)
        or token_scale.ndim not in (1, 2)
    ):
        return False
    if gain_delta is not None and (
        not gain_delta.is_cuda
        or gain_delta.device != output.device
        or gain_delta.ndim != 1
        or not gain_delta.is_contiguous()
        or gain_delta.shape[0] != output.shape[1]
    ):
        return False
    return True


def project_subspace_steering(
    output: torch.Tensor,
    basis: torch.Tensor,
    strength: float,
    token_scale: torch.Tensor,
    *,
    gain_delta: torch.Tensor | None = None,
    in_place: bool = False,
) -> torch.Tensor:
    """Apply scaled orthonormal-subspace removal and optional row-gain rescaling.

    Rows whose ``token_scale`` equals ``0.0`` (including ``-0.0``) retain exact input bits.
    When ``in_place=True`` on CUDA, unsteered rows exit immediately with zero HBM traffic.
    """
    if strength == 0.0 and gain_delta is None:
        return output
    basis_2d = basis.unsqueeze(0) if basis.ndim == 1 else basis
    if _can_use_triton_steering(output, basis_2d, token_scale, gain_delta):
        if in_place:
            torch.ops.hyperflare_recipes.project_subspace_steering_inplace(
                output, basis_2d, float(strength), token_scale, gain_delta
            )
            return output
        return torch.ops.hyperflare_recipes.project_subspace_steering(
            output, basis_2d, float(strength), token_scale, gain_delta
        )
    steered = _project_subspace_steering_ref(output, basis_2d, strength, token_scale, gain_delta)
    if in_place:
        output.copy_(steered)
        return output
    return steered
