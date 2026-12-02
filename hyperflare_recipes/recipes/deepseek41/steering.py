# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared rank-1 directional steering constants for DeepSeek V4.1 decoder layers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
from types import MappingProxyType

from safetensors.torch import load
import torch

from hyperflare_recipes.components.steering import project_subspace_steering
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

DEFAULT_HIDDEN_SIZE = 5120
_KEY_RE = re.compile(r"^layers\.([0-9]+)\.(alpha|attn_row_gain|direction)$")


@dataclass(frozen=True)
class LayerSteering:
    alpha: float
    direction: torch.Tensor
    attention_gain_delta: torch.Tensor


@dataclass(frozen=True)
class SteeringSidecar:
    layers: Mapping[int, LayerSteering]
    sha256: bytes

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device,
        *,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
    ) -> SteeringSidecar:
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"steering sidecar is not a file: {path}")
        raw_bytes = path.read_bytes()
        digest = hashlib.sha256(raw_bytes).digest()
        tensors = load(raw_bytes)
        layer_indices: set[int] = set()
        for key in tensors:
            m = _KEY_RE.match(key)
            if m is None:
                raise ValueError(f"unexpected DeepSeek V4.1 steering sidecar tensor key: {key!r}")
            layer_indices.add(int(m.group(1)))
        if not layer_indices:
            raise ValueError("DeepSeek V4.1 steering sidecar contains no layer entries")
        expected = {
            f"layers.{layer}.{name}"
            for layer in layer_indices
            for name in ("alpha", "attn_row_gain", "direction")
        }
        if set(tensors) != expected:
            missing = sorted(expected - set(tensors))
            raise ValueError(f"DeepSeek V4.1 steering sidecar is missing required tensors: {missing}")

        layers: dict[int, LayerSteering] = {}
        for layer in sorted(layer_indices):
            prefix = f"layers.{layer}"
            alpha_tensor = tensors[f"{prefix}.alpha"]
            direction = tensors[f"{prefix}.direction"]
            gain = tensors[f"{prefix}.attn_row_gain"]
            if alpha_tensor.dtype != torch.float32 or alpha_tensor.shape != torch.Size([]):
                raise ValueError(f"{prefix}.alpha must be a scalar FP32 tensor")
            if direction.dtype != torch.bfloat16 or direction.shape != (hidden_size,):
                raise ValueError(f"{prefix}.direction must be BF16[{hidden_size}]")
            if gain.dtype != torch.bfloat16 or gain.shape != (hidden_size,):
                raise ValueError(f"{prefix}.attn_row_gain must be BF16[{hidden_size}]")
            alpha = float(alpha_tensor.item())
            direction_fp32 = direction.float()
            gain_fp32 = gain.float()
            norm = float(direction_fp32.norm().item())
            if (
                not math.isfinite(alpha)
                or alpha <= 0.0
                or not bool(torch.isfinite(direction_fp32).all())
                or not bool(torch.isfinite(gain_fp32).all())
                or abs(norm - 1.0) >= 1e-3
            ):
                raise ValueError(
                    f"{prefix} contains non-finite, non-positive-alpha, or non-unit-norm steering values"
                )
            dir_dev = persistent_copy(direction_fp32.to(device=device, non_blocking=False).contiguous())
            gain_dev = persistent_copy((gain_fp32 - 1.0).to(device=device, non_blocking=False).contiguous())
            record_numeric_tensor(dir_dev)
            record_numeric_tensor(gain_dev)
            layers[layer] = LayerSteering(
                alpha=alpha,
                direction=dir_dev,
                attention_gain_delta=gain_dev,
            )
        return cls(MappingProxyType(layers), digest)


def steer_attention(
    output: torch.Tensor, steering: LayerSteering, token_scale: torch.Tensor
) -> torch.Tensor:
    """Apply scaled directional removal and row-gain rescaling to replicated attention output."""
    return project_subspace_steering(
        output,
        steering.direction,
        steering.alpha,
        token_scale,
        gain_delta=steering.attention_gain_delta,
    )


def steer_shared_expert(
    output: torch.Tensor, steering: LayerSteering, token_scale: torch.Tensor
) -> torch.Tensor:
    """Apply scaled directional removal to one rank's shared-expert partial before all-reduce."""
    return project_subspace_steering(
        output,
        steering.direction,
        steering.alpha,
        token_scale,
    )
