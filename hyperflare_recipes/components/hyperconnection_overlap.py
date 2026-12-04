# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 fused Lamport-sentinel PCIe AllReduce and 4-stream HyperConnection CombineNorm."""

from __future__ import annotations

import itertools
import weakref

import torch

from hyperflare_recipes.components.mhc_overlap import (
    _channel_sentinel_capacity_bytes,
    _resolve_oneshot_channel,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer


_FUSED_GR_AR_OWNERS: weakref.WeakValueDictionary[int, "PreparedFusedGrAllReduceCombineNorm"] = (
    weakref.WeakValueDictionary()
)
_FUSED_GR_AR_HANDLES = itertools.count()

# Cap fused per-row Lamport-sentinel PCIe AllReduce + CombineNorm at 32 tokens.
# Each token launches an independent 1-CTA row barrier; at 64 tokens (320 KB),
# 64 concurrent PCIe P2P Lamport barriers contend and run slower than b12x's
# autotuned multi-row OneshotLaunch followed by PackedCombineNorm.
_FUSED_GR_ALLREDUCE_MAX_TOKENS = 32


def _resolve_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def supports_fused_gr_allreduce(
    runtime,
    tokens: int,
    hidden: int,
    norm_dtype: torch.dtype,
    *,
    streams: int = 4,
    device: torch.device | None = None,
) -> bool:
    """Return True when b12x fused Lamport-sentinel AllReduce + 4-stream GR CombineNorm fits."""
    from b12x.norm import hyperconnection as _hc

    channel = _resolve_oneshot_channel(runtime)
    if channel is None:
        return False

    tokens_i = int(tokens)
    hidden_i = int(hidden)
    max_tokens = min(int(_hc.GR_ALLREDUCE_MAX_TOKENS), _FUSED_GR_ALLREDUCE_MAX_TOKENS)
    if not (1 <= tokens_i <= max_tokens) or hidden_i <= 0 or hidden_i % 8 != 0:
        return False

    world_size = getattr(runtime, "world_size", getattr(channel, "world_size", 0))
    if not isinstance(world_size, int) or world_size < 2:
        return False

    payload_bytes = tokens_i * hidden_i * 2
    runtime_max = getattr(runtime, "max_size", None)
    if runtime_max is not None and payload_bytes > int(runtime_max):
        return False

    sentinel_cap = _channel_sentinel_capacity_bytes(channel)
    if sentinel_cap is None or payload_bytes > sentinel_cap:
        return False

    target_device = (
        device
        if device is not None
        else getattr(channel, "device", getattr(runtime, "device", None))
    )
    if target_device is None:
        return False
    target_device = _resolve_device(target_device)

    return bool(
        _hc.supports_fused_allreduce_combine_norm(
            target_device,
            tokens_i,
            hidden_i,
            norm_dtype,
            world_size,
            streams=int(streams),
        )
    )


def _check_operand(
    name: str,
    tensor: torch.Tensor,
    *,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
    align: int,
    contiguous: bool = True,
) -> None:
    if tensor.device != device:
        raise ValueError(
            f"PreparedFusedGrAllReduceCombineNorm {name} must be on {device}, got {tensor.device}"
        )
    if tensor.dtype not in dtypes:
        raise ValueError(
            f"PreparedFusedGrAllReduceCombineNorm {name} requires dtype in {dtypes}, got {tensor.dtype}"
        )
    if tuple(tensor.shape) != shape:
        raise ValueError(
            f"PreparedFusedGrAllReduceCombineNorm {name} requires shape {shape}, got {tuple(tensor.shape)}"
        )
    if contiguous:
        if not tensor.is_contiguous():
            raise ValueError(
                f"PreparedFusedGrAllReduceCombineNorm {name} must be row-major contiguous"
            )
    elif tensor.stride(-1) != 1:
        raise ValueError(
            f"PreparedFusedGrAllReduceCombineNorm {name} requires unit trailing stride"
        )
    if tensor.numel() > 0 and tensor.data_ptr() % align != 0:
        raise ValueError(
            f"PreparedFusedGrAllReduceCombineNorm {name} must be {align}-byte aligned"
        )


@torch.library.custom_op(
    "flare::gr_allreduce_combine_norm",
    mutates_args=("combined", "normalized"),
)
def _gr_allreduce_combine_norm(
    x: torch.Tensor,
    input_addend: torch.Tensor | None,
    residual: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor | None,
    combined: torch.Tensor,
    normalized: torch.Tensor | None,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    owner = _FUSED_GR_AR_OWNERS[handle]
    owner._launch(
        x,
        input_addend,
        residual,
        injection_logits,
        norm_weight,
        combined,
        normalized,
    )


@_gr_allreduce_combine_norm.register_fake
def _fake_gr_allreduce_combine_norm(
    x,
    input_addend,
    residual,
    injection_logits,
    norm_weight,
    combined,
    normalized,
    dependencies,
    handle,
):
    pass


class PreparedFusedGrAllReduceCombineNorm:
    """Fused Lamport-sentinel PCIe AllReduce and 4-stream HyperConnection CombineNorm.

    Replaces a standalone single-channel PCIe oneshot AllReduce (with optional BF16
    input addend) followed by 4-stream residual injection and optional per-stream
    RMSNorm in one kernel launch without materializing the intermediate
    ``[tokens, hidden]`` BF16 activation in HBM.

    Pre-compiles and loads all Lamport double-buffer phase variants
    ``(device_slot_selection=False, slot_bias=0)`` and
    ``(device_slot_selection=True, slot_bias in {0, 1})`` during preparation
    finalization so CUDA graph capture performs zero compilation and tracks the
    shared single-channel epoch identically to ``PreparedAllReduce``.
    """

    @staticmethod
    def fits(
        runtime,
        tokens: int,
        hidden: int,
        norm_dtype: torch.dtype,
        *,
        streams: int = 4,
        device: torch.device | None = None,
    ) -> bool:
        return supports_fused_gr_allreduce(
            runtime,
            tokens,
            hidden,
            norm_dtype,
            streams=streams,
            device=device,
        )

    def __init__(
        self,
        residual: torch.Tensor,
        *,
        runtime,
        session,
        hidden: int | None = None,
        streams: int = 4,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
        zero_centered: bool = False,
        emit_norm: bool = True,
        has_addend: bool = False,
        release_dependents: bool = True,
    ):
        if streams != 4:
            raise ValueError(
                f"PreparedFusedGrAllReduceCombineNorm requires 4 streams, got {streams}"
            )
        if residual.ndim != 2 or residual.dtype != torch.bfloat16:
            raise ValueError(
                "PreparedFusedGrAllReduceCombineNorm residual requires 2D BF16 [tokens, streams * hidden]"
            )
        if hidden is None:
            if residual.shape[1] <= 0 or residual.shape[1] % streams != 0:
                raise ValueError(
                    f"PreparedFusedGrAllReduceCombineNorm residual width must be a positive multiple of {streams}"
                )
            hidden = int(residual.shape[1]) // streams
        else:
            hidden = int(hidden)
        if residual.shape[1] != streams * hidden:
            raise ValueError(
                f"PreparedFusedGrAllReduceCombineNorm residual requires BF16 [tokens, {streams * hidden}]"
            )
        device = _resolve_device(residual.device)
        tokens = int(residual.shape[0])
        if emit_norm:
            if (
                norm_weight is None
                or tuple(norm_weight.shape) != (streams * hidden,)
                or norm_weight.dtype not in (torch.bfloat16, torch.float32)
                or _resolve_device(norm_weight.device) != device
                or not norm_weight.is_contiguous()
            ):
                raise ValueError(
                    f"PreparedFusedGrAllReduceCombineNorm emit_norm=True requires contiguous BF16/FP32 [{streams * hidden}] norm_weight on {device}"
                )
            norm_dtype = norm_weight.dtype
        else:
            if norm_weight is not None:
                raise ValueError(
                    "PreparedFusedGrAllReduceCombineNorm emit_norm=False does not accept norm_weight"
                )
            norm_dtype = torch.float32
        if not self.fits(
            runtime,
            tokens,
            hidden,
            norm_dtype,
            streams=streams,
            device=device,
        ):
            raise ValueError(
                "PreparedFusedGrAllReduceCombineNorm runtime, geometry, or b12x build is not supported"
            )
        if norm_weight is not None:
            record_numeric_tensor(norm_weight)

        self.runtime = runtime
        self.device = device
        self.tokens = tokens
        self.hidden = hidden
        self.streams = int(streams)
        self.world_size = int(runtime.world_size)
        self.rank = int(runtime.rank)
        self.norm_weight = norm_weight
        self.norm_dtype = norm_dtype
        self.norm_eps = float(norm_eps)
        self.zero_centered = bool(zero_centered)
        self.emit_norm = bool(emit_norm)
        self.has_addend = bool(has_addend)
        self._release_dependents = bool(release_dependents)
        self._runners: dict[tuple[bool, int], object] = {}
        self.handle = next(_FUSED_GR_AR_HANDLES)
        _FUSED_GR_AR_OWNERS[self.handle] = self
        register_finalizer(session, self._finalize)

    @property
    def release_dependents(self) -> bool:
        return self._release_dependents

    @release_dependents.setter
    def release_dependents(self, value: bool) -> None:
        updated = bool(value)
        if updated == self._release_dependents:
            return
        self._release_dependents = updated
        if self._runners:
            self._runners.clear()
            self._finalize()

    def _channel(self):
        channel = _resolve_oneshot_channel(self.runtime)
        if channel is None:
            raise RuntimeError(
                "PreparedFusedGrAllReduceCombineNorm requires a live single-channel PCIe oneshot channel"
            )
        return channel

    def functional(self, *, session=None):
        del session
        return self

    def _compile_variant(self, device_slot_selection: bool, slot_bias: int):
        from b12x.norm import hyperconnection as _hc

        ordinal = int(self.device.index) if self.device.type == "cuda" else 0
        bias = int(slot_bias) & 1 if device_slot_selection else 0
        return _hc.compile_fused_allreduce_combine_norm(
            ordinal,
            self.hidden,
            self.world_size,
            self.rank,
            self.norm_eps,
            self.norm_dtype,
            streams=self.streams,
            zero_centered=self.zero_centered,
            emit_norm=self.emit_norm,
            has_addend=self.has_addend,
            device_slot_selection=device_slot_selection,
            slot_bias=bias,
            release_dependents=self.release_dependents,
            transport="auto",
        )

    def _finalize(self):
        from b12x.preparation import load_programs

        for dev_sel, bias in ((False, 0), (True, 0), (True, 1)):
            runner = self._compile_variant(dev_sel, bias)
            load_programs(runner)
            self._runners[(dev_sel, bias)] = runner

    def _validate_runtime_launch(
        self,
        channel,
        x: torch.Tensor,
        input_addend: torch.Tensor | None,
        residual: torch.Tensor,
        injection_logits: torch.Tensor,
        norm_weight: torch.Tensor | None,
        combined: torch.Tensor,
        normalized: torch.Tensor | None,
    ) -> None:
        from b12x.norm import hyperconnection as _hc

        width = self.streams * self.hidden
        if residual.ndim != 2 or residual.shape[1] != width:
            raise ValueError(
                f"PreparedFusedGrAllReduceCombineNorm residual requires shape [tokens, {width}], got {tuple(residual.shape)}"
            )
        tokens = int(residual.shape[0])
        max_tokens = min(int(_hc.GR_ALLREDUCE_MAX_TOKENS), _FUSED_GR_ALLREDUCE_MAX_TOKENS)
        if tokens <= 0 or tokens > self.tokens or tokens > max_tokens:
            raise ValueError(
                f"PreparedFusedGrAllReduceCombineNorm requires 1 <= tokens <= {min(self.tokens, max_tokens)}, got {tokens}"
            )
        hidden = self.hidden
        device = self.device
        _check_operand(
            "x", x, shape=(tokens, hidden), dtypes=(torch.bfloat16,), device=device, align=16
        )
        if self.has_addend:
            if input_addend is None:
                raise ValueError(
                    "PreparedFusedGrAllReduceCombineNorm with has_addend=True requires input_addend"
                )
            _check_operand(
                "input_addend",
                input_addend,
                shape=(tokens, hidden),
                dtypes=(torch.bfloat16,),
                device=device,
                align=16,
            )
        elif input_addend is not None:
            raise ValueError(
                "PreparedFusedGrAllReduceCombineNorm with has_addend=False does not accept input_addend"
            )
        _check_operand(
            "residual",
            residual,
            shape=(tokens, width),
            dtypes=(torch.bfloat16,),
            device=device,
            align=16,
        )
        _check_operand(
            "injection_logits",
            injection_logits,
            shape=(tokens, self.streams),
            dtypes=(torch.bfloat16,),
            device=device,
            align=2,
            contiguous=False,
        )
        if injection_logits.stride(0) < self.streams:
            raise ValueError(
                f"PreparedFusedGrAllReduceCombineNorm injection_logits requires row stride >= {self.streams}, "
                f"got {injection_logits.stride(0)}"
            )
        _check_operand(
            "combined",
            combined,
            shape=(tokens, width),
            dtypes=(torch.bfloat16,),
            device=device,
            align=16,
        )
        if self.emit_norm:
            if norm_weight is None or normalized is None:
                raise ValueError(
                    "PreparedFusedGrAllReduceCombineNorm with emit_norm=True requires norm_weight and normalized"
                )
            _check_operand(
                "norm_weight",
                norm_weight,
                shape=(width,),
                dtypes=(self.norm_dtype,),
                device=device,
                align=2 if self.norm_dtype == torch.bfloat16 else 4,
            )
            _check_operand(
                "normalized",
                normalized,
                shape=(tokens, width),
                dtypes=(torch.bfloat16,),
                device=device,
                align=16,
            )

        payload_bytes = tokens * hidden * 2
        runtime_max = getattr(self.runtime, "max_size", None)
        if runtime_max is not None and payload_bytes > int(runtime_max):
            raise ValueError(
                f"PreparedFusedGrAllReduceCombineNorm payload ({payload_bytes} bytes) exceeds runtime max_size ({int(runtime_max)} bytes)"
            )
        sentinel_cap = _channel_sentinel_capacity_bytes(channel)
        if sentinel_cap is None:
            raise ValueError(
                "PreparedFusedGrAllReduceCombineNorm requires live Lamport sentinel storage"
            )
        if payload_bytes > sentinel_cap:
            raise ValueError(
                f"PreparedFusedGrAllReduceCombineNorm payload ({payload_bytes} bytes) exceeds live sentinel shard capacity ({sentinel_cap} bytes)"
            )

    def _launch(
        self,
        x: torch.Tensor,
        input_addend: torch.Tensor | None,
        residual: torch.Tensor,
        injection_logits: torch.Tensor,
        norm_weight: torch.Tensor | None,
        combined: torch.Tensor,
        normalized: torch.Tensor | None,
    ) -> None:
        from b12x.norm import hyperconnection as _hc

        channel = self._channel()
        self._validate_runtime_launch(
            channel,
            x,
            input_addend,
            residual,
            injection_logits,
            norm_weight,
            combined,
            normalized,
        )
        (
            peer_table_address,
            signal_table_address,
            shard_packs,
            payload_ready_region_packs,
            device_slot_selection,
            slot_bias,
        ) = _hc.oneshot_channel_sentinel_params(channel)
        key = (
            bool(device_slot_selection),
            int(slot_bias) & 1 if device_slot_selection else 0,
        )
        runner = self._runners.get(key)
        if runner is None:
            raise RuntimeError(
                "PreparedFusedGrAllReduceCombineNorm requires finalization before launch"
            )
        stream = (
            torch.cuda.current_stream(residual.device)
            if residual.device.type == "cuda"
            else None
        )
        runner(
            peer_table_address,
            signal_table_address,
            x,
            residual,
            injection_logits,
            combined,
            norm_weight=norm_weight,
            normalized=normalized,
            shard_packs=shard_packs,
            payload_ready_region_packs=payload_ready_region_packs,
            input_addend=input_addend,
            stream=stream,
        )

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        injection_logits: torch.Tensor,
        *,
        input_addend: torch.Tensor | None = None,
        dependencies=(),
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.has_addend and input_addend is None:
            raise ValueError(
                "PreparedFusedGrAllReduceCombineNorm with has_addend=True requires input_addend"
            )
        if not self.has_addend and input_addend is not None:
            raise ValueError(
                "PreparedFusedGrAllReduceCombineNorm with has_addend=False does not accept input_addend"
            )
        combined = torch.empty_like(residual)
        normalized = torch.empty_like(residual) if self.emit_norm else None
        _gr_allreduce_combine_norm(
            x,
            input_addend,
            residual,
            injection_logits,
            self.norm_weight,
            combined,
            normalized,
            list(dependencies),
            self.handle,
        )
        return combined, normalized


__all__ = [
    "PreparedFusedGrAllReduceCombineNorm",
    "supports_fused_gr_allreduce",
]
