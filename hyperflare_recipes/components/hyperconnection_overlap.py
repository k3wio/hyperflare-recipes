# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 fused Lamport-sentinel PCIe AllReduce and 4-stream HyperConnection CombineNorm."""

from __future__ import annotations

import inspect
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
_FUSED_GR_RUNNERS: dict[tuple, object] = {}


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
    try:
        from b12x.norm import hyperconnection as _hc
    except ImportError:
        return False

    supports_fn = getattr(_hc, "supports_fused_allreduce_combine_norm", None)
    compile_fn = getattr(_hc, "compile_fused_allreduce_combine_norm", None)
    params_fn = getattr(_hc, "oneshot_channel_sentinel_params", None)
    if supports_fn is None or compile_fn is None or params_fn is None:
        return False

    channel = _resolve_oneshot_channel(runtime)
    if channel is None:
        return False

    tokens_i = int(tokens)
    hidden_i = int(hidden)
    max_tokens = int(getattr(_hc, "GR_ALLREDUCE_MAX_TOKENS", 128))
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

    return bool(
        supports_fn(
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
    steering_basis: torch.Tensor | None,
    steering_token_scale: torch.Tensor | None,
    steering_strength: float,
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
        steering_basis,
        steering_token_scale,
        steering_strength,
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
    steering_basis,
    steering_token_scale,
    steering_strength,
    dependencies,
    handle,
):
    pass


class PreparedFusedGrAllReduceCombineNorm:
    """Fused Lamport-sentinel PCIe AllReduce and 4-stream HyperConnection CombineNorm.

    Replaces a standalone single-channel PCIe oneshot AllReduce (with optional BF16
    input addend and optional rank-2 orthonormal subspace steering) followed by
    4-stream residual injection and optional per-stream RMSNorm in one kernel launch
    without materializing the intermediate ``[tokens, hidden]`` BF16 activation in HBM.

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
        hidden: int = 2560,
        streams: int = 4,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
        zero_centered: bool = False,
        emit_norm: bool = True,
        has_addend: bool = False,
        steering_basis: torch.Tensor | None = None,
        steering_strength: float = 0.0,
        release_dependents: bool = True,
    ):
        if streams != 4:
            raise ValueError(
                f"PreparedFusedGrAllReduceCombineNorm requires 4 streams, got {streams}"
            )
        if (
            residual.ndim != 2
            or residual.shape[1] != streams * hidden
            or residual.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"PreparedFusedGrAllReduceCombineNorm residual requires BF16 [tokens, {streams * hidden}]"
            )
        tokens = int(residual.shape[0])
        if emit_norm:
            if (
                norm_weight is None
                or tuple(norm_weight.shape) != (streams * hidden,)
                or norm_weight.dtype not in (torch.bfloat16, torch.float32)
            ):
                raise ValueError(
                    f"PreparedFusedGrAllReduceCombineNorm emit_norm=True requires BF16/FP32 [{streams * hidden}] norm_weight"
                )
            norm_dtype = norm_weight.dtype
        else:
            norm_dtype = torch.float32
        if steering_basis is not None:
            if (
                tuple(steering_basis.shape) != (2, hidden)
                or steering_basis.dtype != torch.float32
                or steering_basis.device != residual.device
                or not steering_basis.is_contiguous()
            ):
                raise ValueError(
                    f"PreparedFusedGrAllReduceCombineNorm steering_basis requires contiguous FP32 [2, {hidden}] on {residual.device}"
                )
        if not self.fits(
            runtime,
            tokens,
            hidden,
            norm_dtype,
            streams=streams,
            device=residual.device,
        ):
            raise ValueError(
                "PreparedFusedGrAllReduceCombineNorm runtime, geometry, or b12x build is not supported"
            )
        if norm_weight is not None:
            record_numeric_tensor(norm_weight)
        if steering_basis is not None:
            record_numeric_tensor(steering_basis)

        self.runtime = runtime
        self.device = residual.device
        self.tokens = tokens
        self.hidden = int(hidden)
        self.streams = int(streams)
        self.world_size = int(runtime.world_size)
        self.rank = int(runtime.rank)
        self.norm_weight = norm_weight
        self.norm_dtype = norm_dtype
        self.norm_eps = float(norm_eps)
        self.zero_centered = bool(zero_centered)
        self.emit_norm = bool(emit_norm)
        self.has_addend = bool(has_addend)
        self.steering_basis = steering_basis
        self.steering_strength = float(steering_strength)
        self.has_steering = steering_basis is not None
        self.release_dependents = bool(release_dependents)
        self._runners: dict[tuple[bool, int], object] = {}
        self.handle = next(_FUSED_GR_AR_HANDLES)
        _FUSED_GR_AR_OWNERS[self.handle] = self
        register_finalizer(session, self._finalize)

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
        from b12x.norm.hyperconnection import compile_fused_allreduce_combine_norm

        ordinal = int(self.device.index or 0)
        bias = int(slot_bias) & 1 if device_slot_selection else 0
        extra_kwargs: dict[str, object] = {}
        try:
            params = inspect.signature(compile_fused_allreduce_combine_norm).parameters
        except (TypeError, ValueError):
            params = ()
        if "transport" in params:
            extra_kwargs["transport"] = "auto"
        return compile_fused_allreduce_combine_norm(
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
            has_steering=self.has_steering,
            device_slot_selection=device_slot_selection,
            slot_bias=bias,
            release_dependents=self.release_dependents,
            **extra_kwargs,
        )

    def _finalize(self):
        from b12x.preparation import load_programs

        ordinal = int(self.device.index or 0)
        for dev_sel, bias in ((False, 0), (True, 0), (True, 1)):
            runner = self._compile_variant(dev_sel, bias)
            load_programs(runner)
            self._runners[(dev_sel, bias)] = runner
            _FUSED_GR_RUNNERS[
                (
                    ordinal,
                    self.hidden,
                    self.streams,
                    self.world_size,
                    self.rank,
                    self.norm_eps,
                    self.norm_dtype,
                    self.zero_centered,
                    self.emit_norm,
                    self.has_addend,
                    self.has_steering,
                    dev_sel,
                    bias,
                    self.release_dependents,
                )
            ] = runner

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
        steering_basis: torch.Tensor | None,
        steering_token_scale: torch.Tensor | None,
    ) -> None:
        from b12x.norm import hyperconnection as _hc

        width = self.streams * self.hidden
        if residual.ndim != 2 or residual.shape[1] != width:
            raise ValueError(
                f"PreparedFusedGrAllReduceCombineNorm residual requires shape [tokens, {width}], got {tuple(residual.shape)}"
            )
        tokens = int(residual.shape[0])
        max_tokens = int(getattr(_hc, "GR_ALLREDUCE_MAX_TOKENS", 128))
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
        if self.has_steering:
            if steering_basis is None or steering_token_scale is None:
                raise ValueError(
                    "PreparedFusedGrAllReduceCombineNorm with has_steering=True requires steering_basis and steering_token_scale"
                )
            _check_operand(
                "steering_basis",
                steering_basis,
                shape=(2, hidden),
                dtypes=(torch.float32,),
                device=device,
                align=16,
            )
            if (
                tuple(steering_token_scale.shape) not in ((tokens,), (tokens, 1))
                or steering_token_scale.dtype != torch.float32
                or steering_token_scale.device != device
                or not steering_token_scale.is_contiguous()
            ):
                raise ValueError(
                    f"PreparedFusedGrAllReduceCombineNorm steering_token_scale requires contiguous FP32 [{tokens}] or [{tokens}, 1] on {device}"
                )
        elif steering_basis is not None or steering_token_scale is not None:
            raise ValueError(
                "PreparedFusedGrAllReduceCombineNorm with has_steering=False does not accept steering tensors"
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
        steering_basis: torch.Tensor | None,
        steering_token_scale: torch.Tensor | None,
        steering_strength: float,
    ) -> None:
        from b12x.norm.hyperconnection import oneshot_channel_sentinel_params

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
            steering_basis,
            steering_token_scale,
        )
        (
            peer_table_address,
            signal_table_address,
            shard_packs,
            payload_ready_region_packs,
            device_slot_selection,
            slot_bias,
        ) = oneshot_channel_sentinel_params(channel)
        key = (
            bool(device_slot_selection),
            int(slot_bias) & 1 if device_slot_selection else 0,
        )
        runner = self._runners.get(key)
        if runner is None:
            runner = self._compile_variant(key[0], key[1])
            self._runners[key] = runner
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
            steering_basis=steering_basis,
            steering_token_scale=steering_token_scale,
            steering_strength=steering_strength,
            stream=stream,
        )

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        injection_logits: torch.Tensor,
        *,
        input_addend: torch.Tensor | None = None,
        steering_token_scale: torch.Tensor | None = None,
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
        if self.has_steering and steering_token_scale is None:
            raise ValueError(
                "PreparedFusedGrAllReduceCombineNorm with has_steering=True requires steering_token_scale"
            )
        if not self.has_steering and steering_token_scale is not None:
            raise ValueError(
                "PreparedFusedGrAllReduceCombineNorm with has_steering=False does not accept steering_token_scale"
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
            self.steering_basis,
            steering_token_scale,
            self.steering_strength if self.has_steering else 0.0,
            list(dependencies),
            self.handle,
        )
        return combined, normalized


def apply_rank2_steering(
    block: torch.Tensor,
    basis: torch.Tensor,
    strength: float,
    token_scale: torch.Tensor,
) -> torch.Tensor:
    """Project out a rank-2 orthonormal subspace per row with bit-exact zero-scale bypass."""
    if strength == 0.0:
        return block
    eff_scale = token_scale.reshape(-1, 1).float() * float(strength)
    basis_f = basis.float()
    y_f = block.float()
    dot0 = (y_f * basis_f[0]).sum(dim=-1, keepdim=True)
    dot1 = (y_f * basis_f[1]).sum(dim=-1, keepdim=True)
    steered = (
        y_f
        - (eff_scale * dot0) * basis_f[0]
        - (eff_scale * dot1) * basis_f[1]
    ).to(block.dtype)
    return torch.where(eff_scale != 0.0, steered, block)


__all__ = [
    "PreparedFusedGrAllReduceCombineNorm",
    "apply_rank2_steering",
    "supports_fused_gr_allreduce",
]
