# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared gate projection and stream mean with caller-owned outputs."""

from functools import partial

import torch
import triton
import triton.language as tl
from b12x.gemm import hyperconnection_gate
from b12x.norm.hyperconnection import api as hc
from b12x.preparation import FrozenMapping, PreparedCall

from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.fixtures import hyperconnection as hc_fixtures
from hyperflare_recipes.fixtures.hyperconnection_gate import HyperconnectionGateInputs
from ignition.preparation.triton import warmup_triton
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

# Bind the fixed SM120 launch configurations via single-Config autotune decorators
# so warmup_triton and wrapped whole-forward launches share identical specialization options.
_M1_GEMV_CONFIG = triton.Config({}, num_warps=4, num_stages=2)
_BPTR_4ACC_CONFIG = triton.Config({}, num_warps=4, num_stages=3)


@triton.autotune(configs=[_M1_GEMV_CONFIG], key=[])
@triton.jit
def _hc_gate_m1_gemv(
    PROJ,
    WEIGHT,
    NORM,
    OUT,
    H: tl.constexpr,
    R: tl.constexpr,
    BH: tl.constexpr,
):
    """Fused M=1 scaled-SiLU + 4-stream HC gate GEMV + stream mean for rank 256 or 320."""
    h_idx = tl.program_id(0) * BH + tl.arange(0, BH)
    k256 = tl.arange(0, 256)

    r0 = tl.load(PROJ + k256).to(tl.float32)
    s0 = (r0 * 0.25).to(tl.bfloat16).to(tl.float32)
    x0 = (s0 * tl.sigmoid(s0)).to(tl.bfloat16).to(tl.float32)

    total = tl.zeros((BH,), dtype=tl.float32)
    if R == 320:
        k64 = tl.arange(0, 64)
        r1 = tl.load(PROJ + 256 + k64).to(tl.float32)
        s1 = (r1 * 0.25).to(tl.bfloat16).to(tl.float32)
        x1 = (s1 * tl.sigmoid(s1)).to(tl.bfloat16).to(tl.float32)
        for stream in tl.static_range(4):
            row_w = (stream * H + h_idx).to(tl.int64)
            w0 = tl.load(
                WEIGHT + row_w[:, None] * 320 + k256[None, :], cache_modifier=".cs"
            ).to(tl.float32)
            w1 = tl.load(
                WEIGHT + row_w[:, None] * 320 + 256 + k64[None, :], cache_modifier=".cs"
            ).to(tl.float32)
            dot = tl.sum(w0 * x0[None, :], axis=1) + tl.sum(w1 * x1[None, :], axis=1)
            logit = dot.to(tl.bfloat16).to(tl.float32)
            gate = tl.sigmoid(logit).to(tl.bfloat16)
            norm_val = tl.load(NORM + row_w)
            prod = (gate.to(tl.float32) * norm_val.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            total += prod
    else:
        for stream in tl.static_range(4):
            row_w = (stream * H + h_idx).to(tl.int64)
            w0 = tl.load(
                WEIGHT + row_w[:, None] * R + k256[None, :], cache_modifier=".cs"
            ).to(tl.float32)
            dot = tl.sum(w0 * x0[None, :], axis=1)
            logit = dot.to(tl.bfloat16).to(tl.float32)
            gate = tl.sigmoid(logit).to(tl.bfloat16)
            norm_val = tl.load(NORM + row_w)
            prod = (gate.to(tl.float32) * norm_val.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            total += prod

    tl.store(OUT + h_idx, (total * 0.25).to(tl.bfloat16))


@triton.autotune(configs=[_BPTR_4ACC_CONFIG], key=[])
@triton.jit(do_not_specialize=["ROWS"])
def _hc_gate_bptr_4acc(
    X,
    WEIGHT,
    NORM,
    OUT,
    ROWS,
    H: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    CHECK_M: tl.constexpr,
    EVICT_NORM: tl.constexpr,
):
    """Pipelined 4-accumulator affine block-pointer projection gate for 4 streams."""
    pid = tl.program_id(0)
    num_n = tl.cdiv(H, BH)
    pid_m = pid // num_n
    pid_n = pid % num_n

    m0 = pid_m * BM
    h0 = pid_n * BH
    x_ptr = tl.make_block_ptr(X, (ROWS, R), (R, 1), (m0, 0), (BM, BK), (1, 0))
    w0_ptr = tl.make_block_ptr(WEIGHT + 0 * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
    w1_ptr = tl.make_block_ptr(WEIGHT + 1 * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
    w2_ptr = tl.make_block_ptr(WEIGHT + 2 * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
    w3_ptr = tl.make_block_ptr(WEIGHT + 3 * H * R, (R, H), (1, R), (0, h0), (BK, BH), (0, 1))
    acc0 = tl.zeros((BM, BH), dtype=tl.float32)
    acc1 = tl.zeros((BM, BH), dtype=tl.float32)
    acc2 = tl.zeros((BM, BH), dtype=tl.float32)
    acc3 = tl.zeros((BM, BH), dtype=tl.float32)
    for _ in range(R // BK):
        if CHECK_M:
            x = tl.load(x_ptr, boundary_check=(0,), padding_option="zero")
        else:
            x = tl.load(x_ptr)
        acc0 = tl.dot(x, tl.load(w0_ptr), acc0)
        acc1 = tl.dot(x, tl.load(w1_ptr), acc1)
        acc2 = tl.dot(x, tl.load(w2_ptr), acc2)
        acc3 = tl.dot(x, tl.load(w3_ptr), acc3)
        x_ptr = tl.advance(x_ptr, (0, BK))
        w0_ptr = tl.advance(w0_ptr, (BK, 0))
        w1_ptr = tl.advance(w1_ptr, (BK, 0))
        w2_ptr = tl.advance(w2_ptr, (BK, 0))
        w3_ptr = tl.advance(w3_ptr, (BK, 0))

    m = (m0 + tl.arange(0, BM)).to(tl.int64)
    h = h0 + tl.arange(0, BH)
    mask = (m[:, None] < ROWS) & (h[None, :] < H)
    m_base = m[:, None] * (S * H)
    if EVICT_NORM:
        g0 = tl.sigmoid(acc0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total = (g0 * tl.load(NORM + m_base + (0 * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g1 = tl.sigmoid(acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g1 * tl.load(NORM + m_base + (1 * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g2 = tl.sigmoid(acc2.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g2 * tl.load(NORM + m_base + (2 * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g3 = tl.sigmoid(acc3.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g3 * tl.load(NORM + m_base + (3 * H + h)[None, :], mask, other=0.0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    else:
        g0 = tl.sigmoid(acc0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total = (g0 * tl.load(NORM + m_base + (0 * H + h)[None, :], mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g1 = tl.sigmoid(acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g1 * tl.load(NORM + m_base + (1 * H + h)[None, :], mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g2 = tl.sigmoid(acc2.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g2 * tl.load(NORM + m_base + (2 * H + h)[None, :], mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        g3 = tl.sigmoid(acc3.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        total += (g3 * tl.load(NORM + m_base + (3 * H + h)[None, :], mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + m[:, None] * H + h[None, :], (total * (1.0 / S)).to(tl.bfloat16), mask)


def _is_sm120(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 0)


def _is_16b_aligned(tensor: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return True
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if get_proxy_mode() is not None:
        return True
    return tensor.data_ptr() % 16 == 0


def supports_m1_triton_gate(
    rows: int,
    rank: int,
    hidden: int,
    streams: int,
    device: torch.device,
    *,
    emit_mxfp8: bool = False,
    projected_down: torch.Tensor | None = None,
) -> bool:
    """Return True when the SM120 single-row fused scaled-SiLU Triton gate GEMV applies."""
    return bool(
        not emit_mxfp8
        and _is_sm120(device)
        and rows == 1
        and streams == 4
        and rank in (256, 320)
        and hidden % 4 == 0
        and projected_down is not None
        and len(projected_down.shape) == 2
        and tuple(projected_down.shape) == (1, rank)
        and projected_down.dtype == torch.bfloat16
        and projected_down.device == device
        and projected_down.stride(1) == 1
        and projected_down.data_ptr() % 16 == 0
    )


class PreparedHyperconnectionGate:
    def __init__(self, source, weight, normalized, output, workspace, *, session, name,
                 allow_triton_gate: bool = False, emit_mxfp8: bool = False,
                 a_values: torch.Tensor | None = None, a_scales: torch.Tensor | None = None,
                 projected_down: torch.Tensor | None = None):
        rows, rank = source.shape
        hidden = output.shape[1]
        streams, remainder = divmod(normalized.shape[1], hidden)
        if remainder:
            raise ValueError("normalized width must contain complete residual streams")
        self.emit_mxfp8 = bool(emit_mxfp8)
        if self.emit_mxfp8 and hidden % 32 != 0:
            raise ValueError("MXFP8 hyperconnection gate emission requires hidden % 32 == 0")
        if not self.emit_mxfp8 and (a_values is not None or a_scales is not None):
            raise ValueError("hyperconnection gate a_values/a_scales require emit_mxfp8=True")
        self.weight, self.output, self.workspace = weight, output, workspace
        self.rows, self.rank, self.hidden, self.streams = rows, rank, hidden, streams
        self.plan = None
        self.implementation = None
        self.fuses_scaled_silu = False
        self._grid = None
        self._options = None
        self.a_values = None
        self.a_scales = None

        m1_triton_eligible = (
            supports_m1_triton_gate(
                rows,
                rank,
                hidden,
                streams,
                source.device,
                emit_mxfp8=self.emit_mxfp8,
                projected_down=projected_down,
            )
            and tuple(weight.shape) == (streams * hidden, rank)
            and weight.device == source.device
            and normalized.device == source.device
            and output.device == source.device
            and source.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and normalized.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and weight.is_contiguous()
            and normalized.is_contiguous()
            and output.is_contiguous()
            and weight.data_ptr() % 16 == 0
            and normalized.data_ptr() % 16 == 0
            and output.data_ptr() % 16 == 0
        )
        if m1_triton_eligible:
            self.implementation = "triton_m1_gemv"
            self.fuses_scaled_silu = True
            bh = 4
            self._grid = (hidden // bh, 1, 1)
            self._options = {"H": hidden, "R": rank, "BH": bh}
            warmup_triton(
                _hc_gate_m1_gemv.fn,
                (projected_down, weight, normalized, output),
                self._grid,
                num_warps=_M1_GEMV_CONFIG.num_warps,
                num_stages=_M1_GEMV_CONFIG.num_stages,
                **self._options,
            )
            return

        triton_eligible = (
            allow_triton_gate
            and not self.emit_mxfp8
            and _is_sm120(source.device)
            and streams == 4
            and rank == 320
            and rows >= 64
            and hidden % 32 == 0
            and tuple(weight.shape) == (streams * hidden, rank)
            and source.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and normalized.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and source.is_contiguous()
            and weight.is_contiguous()
            and normalized.is_contiguous()
            and output.is_contiguous()
        )
        if triton_eligible:
            self.implementation = "triton_bptr_4acc"
            bm = 128 if rows >= 512 else 64
            bh, bk = 32, 32
            self._grid = (triton.cdiv(rows, bm) * triton.cdiv(hidden, bh), 1, 1)
            self._options = {
                "H": hidden,
                "S": streams,
                "R": rank,
                "BM": bm,
                "BH": bh,
                "BK": bk,
                "CHECK_M": rows % bm != 0,
                "EVICT_NORM": rows >= 4096,
            }
            warmup_triton(
                _hc_gate_bptr_4acc.fn,
                (source, weight, normalized, output, rows),
                self._grid,
                num_warps=_BPTR_4ACC_CONFIG.num_warps,
                num_stages=_BPTR_4ACC_CONFIG.num_stages,
                **self._options,
            )
            return

        invocation = FrozenMapping({"emit_mxfp8": True}) if self.emit_mxfp8 else FrozenMapping()
        self.plan = hyperconnection_gate.plan(
            hyperconnection_gate.Query(
                max_rows=rows, rank=rank, hidden_size=hidden, streams=streams
            ),
            invocation=invocation,
        )
        if self.emit_mxfp8:
            if a_values is None:
                self.a_values = torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn, device=source.device)
            else:
                if (
                    tuple(a_values.shape) != (rows, hidden)
                    or a_values.dtype != torch.float8_e4m3fn
                    or a_values.device != source.device
                    or not a_values.is_contiguous()
                ):
                    raise ValueError(
                        f"hyperconnection gate a_values requires contiguous float8_e4m3fn [{rows}, {hidden}] on {source.device}"
                    )
                self.a_values = a_values
            if a_scales is None:
                self.a_scales = torch.full((rows, hidden // 32), 127, dtype=torch.uint8, device=source.device)
            else:
                if (
                    tuple(a_scales.shape) != (rows, hidden // 32)
                    or a_scales.dtype != torch.uint8
                    or a_scales.device != source.device
                    or not a_scales.is_contiguous()
                ):
                    raise ValueError(
                        f"hyperconnection gate a_scales requires contiguous uint8 [{rows}, {hidden // 32}] on {source.device}"
                    )
                self.a_scales = a_scales

        def benchmark(state):
            inputs = benchmark_resource(session,
                ("hyperconnection_gate", str(source.device), rows, rank, hidden, streams, self.emit_mxfp8),
                lambda: HyperconnectionGateInputs(source, normalized, output, workspace, emit_mxfp8=self.emit_mxfp8))
            return inputs.call(state, weight)

        if self.emit_mxfp8:
            a_values, a_scales = self.a_values, self.a_scales
            prepare_call = lambda state: PreparedCall(
                run=lambda: state.run_mxfp8(
                    source, weight, normalized, output, a_values, a_scales, workspace
                )
            )
        else:
            prepare_call = lambda state: PreparedCall(
                run=lambda: state.run(source, weight, normalized, output, workspace)
            )

        declare(session, (self.plan.request(
            name=name,
            prepare_call=prepare_call,
            benchmark_call=benchmark,
        ),))

    def functional(self, *, session):
        del session
        self.output_shape, self.workspace_shape = tuple(self.output.shape), tuple(self.workspace.shape)
        if self.emit_mxfp8:
            self.a_values_shape = tuple(self.a_values.shape)
            self.a_scales_shape = tuple(self.a_scales.shape)
            self.a_values = self.a_scales = None
        self.output = self.workspace = None
        return self

    def __call__(self, source, normalized):
        output = torch.empty(self.output_shape, dtype=normalized.dtype, device=normalized.device)
        if self.implementation == "triton_m1_gemv":
            if (
                source.ndim != 2
                or tuple(source.shape) != (1, self.rank)
                or source.dtype != torch.bfloat16
                or source.device != self.weight.device
                or source.stride(1) != 1
                or (not torch.compiler.is_compiling() and not _is_16b_aligned(source))
            ):
                raise ValueError(
                    f"hyperconnection gate requires 16-byte aligned unit-stride BF16 [1, {self.rank}] source "
                    f"on {self.weight.device}, got {tuple(source.shape)} {source.dtype} on {source.device}"
                )
            expected_norm = (1, self.streams * self.hidden)
            if (
                normalized.ndim != 2
                or tuple(normalized.shape) != expected_norm
                or normalized.dtype != torch.bfloat16
                or normalized.device != self.weight.device
                or not normalized.is_contiguous()
                or (not torch.compiler.is_compiling() and not _is_16b_aligned(normalized))
            ):
                raise ValueError(
                    f"hyperconnection gate requires 16-byte aligned contiguous BF16 {list(expected_norm)} "
                    f"normalized input on {self.weight.device}, got {tuple(normalized.shape)} "
                    f"{normalized.dtype} on {normalized.device}"
                )
            torch.library.wrap_triton(_hc_gate_m1_gemv)[self._grid](
                source, self.weight, normalized, output, **self._options,
            )
            return output
        if self.implementation == "triton_bptr_4acc":
            if (
                source.ndim != 2
                or tuple(source.shape) != (self.rows, self.rank)
                or source.dtype != torch.bfloat16
                or not source.is_contiguous()
            ):
                raise ValueError(
                    f"hyperconnection gate requires contiguous BF16 [{self.rows}, {self.rank}] source, "
                    f"got {tuple(source.shape)} {source.dtype}"
                )
            expected_norm = (self.rows, self.streams * self.hidden)
            if (
                normalized.ndim != 2
                or tuple(normalized.shape) != expected_norm
                or normalized.dtype != torch.bfloat16
                or not normalized.is_contiguous()
            ):
                raise ValueError(
                    f"hyperconnection gate requires contiguous BF16 {list(expected_norm)} normalized input, "
                    f"got {tuple(normalized.shape)} {normalized.dtype}"
                )
            torch.library.wrap_triton(_hc_gate_bptr_4acc)[self._grid](
                source, self.weight, normalized, output, source.shape[0], **self._options,
            )
            return output
        workspace = torch.empty(self.workspace_shape, dtype=normalized.dtype, device=normalized.device)
        return hyperconnection_gate.run(source, self.weight, normalized, out=output,
                                       workspace=workspace, plan=self.plan)

    def call_mxfp8(self, source, normalized):
        if not self.emit_mxfp8:
            raise ValueError("PreparedHyperconnectionGate was not prepared with emit_mxfp8=True")
        output = torch.empty(self.output_shape, dtype=normalized.dtype, device=normalized.device)
        a_values = torch.empty(self.a_values_shape, dtype=torch.float8_e4m3fn, device=normalized.device)
        a_scales = torch.empty(self.a_scales_shape, dtype=torch.uint8, device=normalized.device)
        workspace = torch.empty(self.workspace_shape, dtype=normalized.dtype, device=normalized.device)
        return hyperconnection_gate.run_mxfp8(
            source,
            self.weight,
            normalized,
            out=output,
            a_values=a_values,
            a_scales=a_scales,
            workspace=workspace,
            plan=self.plan,
        )


class PreparedShardedHyperconnectionGate:
    """Reduce BF16 partial gate logits before sigmoid and the residual stream mean.

    Each rank owns matching columns of the gate weight and bottleneck activation.
    Normalized residual streams are replicated; partial and reduced logits require
    separate caller-owned BF16 storage. Collectives execute in the same order on
    every rank, including inactive rows.
    """

    def __init__(self, source, weight, normalized, output, partial_logits, logits, *,
                 runtime, coordinator, session, name):
        rows, lowrank = source.shape
        hidden = output.shape[1]
        streams, remainder = divmod(normalized.shape[1], hidden)
        if remainder or runtime is None:
            raise ValueError("sharded gates require complete residual streams and a TP collective")
        self.up = UnquantizedProjection(source, weight, partial_logits,
            session=session, name=f"{name}.up")
        self.reduce = PreparedChunkedAllReduce(partial_logits, logits, runtime=runtime,
            session=session, coordinator=coordinator, name=f"{name}.reduce")
        self.logits, self.output = logits, output
        caps = hc.Caps(device=source.device, max_tokens=rows, hidden_size=hidden,
                       streams=streams, lowrank=lowrank)
        self.plan = hc.plan(caps, invocation=FrozenMapping({"operation": "gate_mean"}))
        arguments = (normalized, logits, output)
        declare(session, (self.plan.request(name=f"{name}.mean",
            prepare_call=lambda state: PreparedCall(run=lambda: state.launch(*arguments)),
            benchmark_call=partial(hc_fixtures.benchmark_call, operation="gate_mean",
                                   arguments=arguments, kwargs={})),))

        def finalize():
            self.binding = hc.bind(self.plan, tokens=rows, normalized=normalized,
                                   bottleneck=source, block_input=output)

        register_finalizer(session, finalize)

    def functional(self, *, session):
        self.output_shape = tuple(self.output.shape)
        self.up.functional(session=session)
        self.reduce.functional(session=session)
        self.logits = self.output = None
        register_finalizer(session, lambda: setattr(self, "binding", None))
        return self

    def __call__(self, source, normalized):
        logits = self.reduce(self.up(source))
        output = torch.empty(self.output_shape, dtype=normalized.dtype, device=normalized.device)
        torch.ops.b12x.hyperconnection_gate_mean(normalized, logits, output, self.plan.handle)
        return output
