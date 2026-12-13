# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for Qwen3.8 / Qwen4-35B configurable active routed experts and token_alpha calibration."""

from __future__ import annotations

import dataclasses
from dataclasses import replace
import os
import subprocess
import sys
from types import SimpleNamespace

from google.protobuf import json_format
import pytest
import torch

from ignition import planning
from ignition.cli import main as _cli_main, parse_args, preparation
from ignition.errors import CapacityError, UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
)
from ignition.preparation import rebuild_manifest, runtime_core_pb2 as proto
from ignition.preparation.checkpoint import CheckpointError

from hyperflare_recipes.components.moe import RouteRecord, RouterScratch
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import ResolvedModel, recipes
from hyperflare_recipes.recipes.qwen38 import (
    checkpoint as qwen_checkpoint,
    decoder as qwen_decoder,
    dflash as qwen_dflash,
    mixed_model as qwen_mixed,
    moe as qwen_moe,
    mtp as qwen_mtp,
    speculative_model as qwen_spec,
    staged as qwen_staged,
)
from hyperflare_recipes.recipes.qwen38.bootstrap import (
    PreparationConfig,
    _base_memory_report,
    _identity,
    _moe_override_fields,
)
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.moe import (
    PreparedQwenMoe,
    QwenMoeScratch,
    QwenMoeWeights,
    SharedExpertWeights,
    calibrate_route_weights,
)
from hyperflare_recipes.recipes.qwen38.recipe import (
    B12X_SM120_MAX_ACTIVE_EXPERTS,
    QWEN4_35B_RECIPE,
    Qwen38Parameters,
    RECIPE,
)

GIB = 1 << 30


def _main(argv):
    return _cli_main(argv, recipes=recipes())


def _parse(argv):
    return parse_args(argv, recipes=recipes())


def _gpu(index: int, free_gib: int, *, total_gib: int | None = None, capability=(12, 0)):
    total = free_gib if total_gib is None else total_gib
    name = "NVIDIA GB10" if capability == (12, 1) else "NVIDIA RTX PRO 5000 Blackwell"
    return planning.Gpu(index, name, f"GPU-{index:04d}", total * GIB, free_gib * GIB, capability)


def _reference_token_alpha_fp64(
    router_logits: torch.Tensor,
    *,
    trained_top_k: int,
    active_experts: int,
    valid_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 token_alpha reference matching b12x descending top-k tie-break."""
    rows, experts = router_logits.shape
    num_valid = rows if valid_rows is None else valid_rows
    logits64 = router_logits.double()
    # Mirror b12x: NaNs are excluded and ties favor lower expert index on flipped sort.
    safe = torch.where(torch.isnan(logits64), torch.full_like(logits64, float("-inf")), logits64)
    order = experts - 1 - torch.argsort(safe.flip(1), dim=-1, descending=True, stable=True)
    top_r_ids = order[:, :active_experts]
    top_r_vals = safe.gather(1, top_r_ids)
    top_k_vals = safe.gather(1, order[:, :trained_top_k])

    def _masked_exp_sum(vals: torch.Tensor, ref_max: torch.Tensor) -> torch.Tensor:
        valid = torch.isfinite(vals) & torch.isfinite(ref_max)
        shifted = torch.where(valid, vals - ref_max, torch.zeros_like(vals))
        return torch.where(valid, torch.exp(shifted), torch.zeros_like(vals))

    max_all = torch.maximum(top_r_vals.max(dim=-1, keepdim=True).values, top_k_vals.max(dim=-1, keepdim=True).values)
    r_exp = _masked_exp_sum(top_r_vals, max_all)
    k_exp = _masked_exp_sum(top_k_vals, max_all)
    r_sum = r_exp.sum(dim=-1, keepdim=True)
    k_sum = k_exp.sum(dim=-1, keepdim=True)
    raw_weights = torch.where(r_sum > 0, r_exp / r_sum.clamp_min(1e-30), torch.zeros_like(r_exp))
    alpha = torch.where(k_sum > 0, r_sum / k_sum.clamp_min(1e-30), torch.zeros_like(r_sum))
    calibrated = raw_weights * alpha
    if num_valid < rows:
        raw_weights[num_valid:] = 0.0
        calibrated[num_valid:] = 0.0
    return raw_weights.float(), calibrated.float()


MODEL_CASES = [
    pytest.param("qwen3.8-flash", RECIPE, QWEN38_GEOMETRY, id="qwen38"),
    pytest.param("qwen4-35b-a3b", QWEN4_35B_RECIPE, QWEN4_35B_GEOMETRY, id="qwen4_35b"),
]


# ---------------------------------------------------------------------------
# CLI discovery, no-torch isolation, parsing, and cross-model rejection
# ---------------------------------------------------------------------------


def test_cli_help_exposes_flags_only_for_qwen38_family_without_importing_torch():
    script = """
import io, sys
from contextlib import redirect_stdout
from ignition.cli import main
from hyperflare_recipes.recipes import recipes

def capture_help(argv):
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            main(argv, recipes=recipes())
    except SystemExit as exc:
        assert exc.code == 0
    return buf.getvalue()

bare = capture_help(["export", "--help"])
assert "--moe-active-experts" not in bare
assert "--moe-topk-norm" not in bare

for cmd in ("export", "debug-serve"):
    for alias, trained, total in (("qwen3.8-flash", "10", "512"), ("qwen4-35b-a3b", "8", "256")):
        out = capture_help([cmd, alias, "--help"])
        assert "--moe-active-experts" in out
        assert "--moe-topk-norm" in out
        assert f"1..{total}" in out
        assert f"trained top-k: {trained}" in out
        assert "max 32 on SM120/121" in out

glm = capture_help(["export", "glm-5.3-flash", "--help"])
assert "--moe-active-experts" not in glm
assert "--moe-topk-norm" not in glm
assert "torch" not in sys.modules, "CLI help imported torch"
"""
    env = dict(os.environ)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("alias,recipe,geometry", MODEL_CASES)
@pytest.mark.parametrize("command", ["export", "debug-serve"])
def test_cli_parsing_and_resolve_parameters(alias, recipe, geometry, command):
    default_args = _parse([command, alias])
    assert default_args.moe_active_experts is None
    assert default_args.moe_topk_norm is None

    resolved = ResolvedModel(recipe, recipe.checkpoints[0], None)
    default_params = preparation.resolve_parameters(resolved, default_args)
    assert default_params.moe_active_experts is None
    assert default_params.moe_topk_norm is None

    r = geometry.num_experts_per_tok + 4
    overridden = preparation.resolve_parameters(
        resolved, _parse([command, alias, "--moe-active-experts", str(r)])
    )
    assert overridden.moe_active_experts == r
    assert overridden.moe_topk_norm is None
    assert overridden.effective_moe_active_experts(geometry) == r
    assert overridden.effective_moe_topk_norm(geometry) == "token_alpha"

    uncalibrated = preparation.resolve_parameters(
        resolved, _parse([command, alias, "--moe-active-experts", str(r), "--moe-topk-norm", "none"])
    )
    assert uncalibrated.moe_active_experts == r
    assert uncalibrated.moe_topk_norm == "none"
    assert uncalibrated.effective_moe_topk_norm(geometry) == "none"


def test_cli_rejects_unsupported_model_and_bad_flag_syntax(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(planning, "discover_gpus", lambda: tuple(_gpu(i, 95) for i in range(4)))

    for flags in (["--moe-active-experts", "4"], ["--moe-topk-norm", "none"]):
        assert _main(["export", "glm-5.3-flash", *flags]) == 2
        err = capsys.readouterr().err
        assert f"{flags[0]} is not supported by glm-5.3-flash" in err

    for bad in (["--moe-active-experts", "x"], ["--moe-topk-norm", "l2"]):
        with pytest.raises(SystemExit) as exc:
            _main(["export", "qwen3.8-flash", *bad])
        assert exc.value.code == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# Metadata, admission validation, and filter_world_sizes auto-planning
# ---------------------------------------------------------------------------


def test_parameter_specs_declare_deployment_scope_and_manifest_keys():
    fields_map = {f.name: f for f in dataclasses.fields(Qwen38Parameters)}
    active_spec = next(iter(fields_map["moe_active_experts"].metadata.values()))
    norm_spec = next(iter(fields_map["moe_topk_norm"].metadata.values()))
    assert active_spec.scope is ParameterScope.DEPLOYMENT
    assert active_spec.manifest_key == "moe_active_experts"
    assert norm_spec.scope is ParameterScope.DEPLOYMENT
    assert norm_spec.manifest_key == "moe_topk_norm"


@pytest.mark.parametrize("alias,recipe,geometry", MODEL_CASES)
def test_admission_validation_bounds_norm_offload_and_sm120_row_shard(alias, recipe, geometry):
    k_train = geometry.num_experts_per_tok
    num_experts = geometry.num_experts
    ctx_tp1 = ParameterContext(
        recipe=recipe, checkpoint=recipe.checkpoints[0], world_size=1, gpus=(_gpu(0, 95),)
    )

    # Valid range endpoints and representative overrides on SM120 TP1 (capped at 32).
    for r in (1, 3, 4, k_train - 1, k_train, k_train + 2, 32):
        replace(recipe.parameters, moe_active_experts=r).validate(ctx_tp1)
        replace(recipe.parameters, moe_active_experts=r, moe_topk_norm="token_alpha").validate(ctx_tp1)
        replace(recipe.parameters, moe_active_experts=r, moe_topk_norm="none").validate(ctx_tp1)

    # SM120 and SM121 fail closed above the b12x 32-route-per-token ceiling.
    ctx_sm121 = ParameterContext(
        recipe=recipe, checkpoint=recipe.checkpoints[0], world_size=1, gpus=(_gpu(0, 120, capability=(12, 1)),)
    )
    for sm_ctx in (ctx_tp1, ctx_sm121):
        for over in (33, 64, num_experts):
            with pytest.raises(UsageError, match=r"values above 32 are not supported on SM120/121.*b12x"):
                replace(recipe.parameters, moe_active_experts=over).validate(sm_ctx)
        # Boundary r == 32 remains accepted on both SM120 and SM121.
        replace(recipe.parameters, moe_active_experts=32).validate(sm_ctx)

    # SM103 and empty-GPU contexts preserve the architecture-level upper bound (1..num_experts).
    ctx_sm103 = ParameterContext(
        recipe=recipe, checkpoint=recipe.checkpoints[0], world_size=1, gpus=(_gpu(0, 180, capability=(10, 3)),)
    )
    ctx_no_gpu = ParameterContext(
        recipe=recipe, checkpoint=recipe.checkpoints[0], world_size=1, gpus=()
    )
    for arch_ctx in (ctx_sm103, ctx_no_gpu):
        for r in (33, 64, num_experts):
            replace(recipe.parameters, moe_active_experts=r).validate(arch_ctx)

    # Invalid active expert values.
    for bad in (0, -1, num_experts + 1, True, False, 4.0, "8"):
        with pytest.raises(UsageError, match="--moe-active-experts"):
            replace(recipe.parameters, moe_active_experts=bad).validate(ctx_tp1)

    # --moe-topk-norm requires --moe-active-experts.
    for mode in ("token_alpha", "none"):
        with pytest.raises(UsageError, match="--moe-topk-norm requires --moe-active-experts"):
            replace(recipe.parameters, moe_topk_norm=mode).validate(ctx_tp1)

    # Invalid norm mode.
    with pytest.raises(UsageError, match="--moe-topk-norm"):
        replace(recipe.parameters, moe_active_experts=4, moe_topk_norm="l2").validate(ctx_tp1)

    # Tiered MoE offload rejects r != k_train (both --enable-offload and --offload-extents-dir),
    # while explicit r == k_train remains accepted.
    offload_enabled = replace(recipe.parameters.tiered_moe_offload, enabled=True)
    offload_extents = replace(recipe.parameters.tiered_moe_offload, extents_dir="/tmp/fake-extents")
    for offload in (offload_enabled, offload_extents):
        with pytest.raises(UsageError, match="cannot accompany tiered MoE offload"):
            replace(recipe.parameters, moe_active_experts=4, tiered_moe_offload=offload).validate(ctx_tp1)
        replace(recipe.parameters, moe_active_experts=k_train, tiered_moe_offload=offload).validate(ctx_tp1)

    # SM120 row-sharded prefill rejects odd r on TP2/TP4 when row-shard prefill is eligible.
    odd_r = k_train - 1
    assert odd_r % 2 == 1
    sm120_tp2 = ParameterContext(
        recipe=recipe, checkpoint=recipe.checkpoints[0], world_size=2, gpus=(_gpu(0, 95), _gpu(1, 95))
    )
    sm120_tp4 = ParameterContext(
        recipe=recipe,
        checkpoint=recipe.checkpoints[0],
        world_size=4,
        gpus=tuple(_gpu(i, 95) for i in range(4)),
    )
    for ctx in (sm120_tp2, sm120_tp4):
        with pytest.raises(UsageError, match=r"odd active expert counts.*RouteRecord.*--shard-hyperconnections"):
            replace(recipe.parameters, moe_active_experts=odd_r).validate(ctx)
        # Even overrides and explicit k_train pass on SM120 TP2/TP4.
        replace(recipe.parameters, moe_active_experts=4).validate(ctx)
        replace(recipe.parameters, moe_active_experts=k_train).validate(ctx)
        replace(recipe.parameters, moe_active_experts=k_train + 2).validate(ctx)

    # Odd r is accepted when SM120 row-shard prefill does NOT activate:
    # (1) SM121 TP2, (2) --no-stream-overlap, (3) --shard-hyperconnections, (4) prefill_chunk < 4096.
    sm121_tp2 = ParameterContext(
        recipe=recipe,
        checkpoint=recipe.checkpoints[0],
        world_size=2,
        gpus=(_gpu(0, 120, capability=(12, 1)), _gpu(1, 120, capability=(12, 1))),
    )
    replace(recipe.parameters, moe_active_experts=odd_r).validate(sm121_tp2)
    replace(
        recipe.parameters,
        moe_active_experts=odd_r,
        stream_overlap=replace(recipe.parameters.stream_overlap, enabled=False),
    ).validate(sm120_tp2)
    replace(
        recipe.parameters,
        moe_active_experts=odd_r,
        shard_hyperconnections=True,
    ).validate(sm120_tp2)
    replace(
        recipe.parameters,
        moe_active_experts=odd_r,
        prefill_chunk=2048,
    ).validate(sm120_tp2)


def test_filter_world_sizes_auto_selects_tp1_for_odd_active_experts_on_sm120(monkeypatch):
    monkeypatch.setattr(planning, "HEADROOM_BYTES", 4 * GIB)
    gpus = (_gpu(0, 70, total_gib=72), _gpu(1, 70, total_gib=72))

    # Qwen4-35B with odd r=5 on 2x72 GiB SM120 cleanly auto-selects TP1 without probing invalid TP2.
    params = replace(QWEN4_35B_RECIPE.parameters, max_concurrency=4, moe_active_experts=5)
    auto_plan = planning.plan(
        QWEN4_35B_RECIPE, QWEN4_35B_RECIPE.checkpoints[0], gpus, parameters=params, reserve_bytes=0
    )
    assert auto_plan.world_size == 1
    assert auto_plan.parameters.moe_active_experts == 5

    # Explicit --gpus 0,1 on the same GPUs surfaces the clear UsageError.
    with pytest.raises(UsageError, match=r"odd active expert counts.*RouteRecord.*--shard-hyperconnections"):
        planning.plan(
            QWEN4_35B_RECIPE,
            QWEN4_35B_RECIPE.checkpoints[0],
            gpus,
            selected=(0, 1),
            parameters=params,
            reserve_bytes=0,
        )

    # Disabling stream overlap re-enables TP2 for odd r=5.
    serial_params = replace(
        params, stream_overlap=replace(params.stream_overlap, enabled=False)
    )
    tp2_plan = planning.plan(
        QWEN4_35B_RECIPE,
        QWEN4_35B_RECIPE.checkpoints[0],
        gpus,
        selected=(0, 1),
        parameters=serial_params,
        reserve_bytes=0,
    )
    assert tp2_plan.world_size == 2

    # Qwen3.8-Flash cannot fit on 72 GiB TP1: filtering TP2 yields a clean CapacityError,
    # whereas even r=4 or --no-stream-overlap cleanly auto-selects TP2.
    q38_odd = replace(RECIPE.parameters, max_concurrency=4, moe_active_experts=5)
    with pytest.raises(CapacityError):
        planning.plan(RECIPE, RECIPE.checkpoints[0], gpus, parameters=q38_odd, reserve_bytes=0)
    q38_even = replace(RECIPE.parameters, max_concurrency=4, moe_active_experts=4)
    assert planning.plan(RECIPE, RECIPE.checkpoints[0], gpus, parameters=q38_even, reserve_bytes=0).world_size == 2


# ---------------------------------------------------------------------------
# Manifest roundtrip, canonicalization at r == k_train, repro args, status
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alias,recipe,geometry", MODEL_CASES)
def test_manifest_canonicalization_status_and_reproduction_args(alias, recipe, geometry, monkeypatch):
    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "test-source")
    monkeypatch.setattr(planning, "HEADROOM_BYTES", 4 * GIB)
    k_train = geometry.num_experts_per_tok
    gpu0 = (_gpu(0, 95, total_gib=96),)

    # Unset and explicit r == k_train (with or without --moe-topk-norm) canonicalize identically.
    default_plan = planning.plan(
        recipe, recipe.checkpoints[0], gpu0, selected=(0,),
        parameters=replace(recipe.parameters, max_concurrency=4), reserve_bytes=0,
    )
    default_manifest = rebuild_manifest.from_plan(SimpleNamespace(directory=None), default_plan, compiled_forwards=True)
    default_keys = [entry[0] for entry in default_plan.parameters.manifest_parameters(default_plan.parameter_context)]
    assert "moe_active_experts" not in default_keys
    assert "moe_topk_norm" not in default_keys
    assert len(default_keys) == len(set(default_keys))

    for explicit in (
        replace(recipe.parameters, max_concurrency=4, moe_active_experts=k_train),
        replace(recipe.parameters, max_concurrency=4, moe_active_experts=k_train, moe_topk_norm="token_alpha"),
        replace(recipe.parameters, max_concurrency=4, moe_active_experts=k_train, moe_topk_norm="none"),
    ):
        plan = planning.plan(
            recipe, recipe.checkpoints[0], gpu0, selected=(0,), parameters=explicit, reserve_bytes=0
        )
        ctx = plan.parameter_context
        assert plan.parameters.effective_moe_active_experts(geometry) == k_train
        assert plan.parameters.effective_moe_topk_norm(geometry) is None
        entries = plan.parameters.manifest_parameters(ctx)
        keys = [entry[0] for entry in entries]
        assert len(keys) == len(set(keys))
        assert "moe_active_experts" not in keys and "moe_topk_norm" not in keys
        assert plan.parameters.reproduction_args(ctx) == default_plan.parameters.reproduction_args(
            default_plan.parameter_context
        )
        assert plan.parameters.status_parts(ctx) == default_plan.parameters.status_parts(
            default_plan.parameter_context
        )
        assert plan.to_dict()["moe_active_experts"] is None
        assert plan.to_dict()["moe_topk_norm"] is None
        manifest = rebuild_manifest.from_plan(SimpleNamespace(directory=None), plan, compiled_forwards=True)
        assert manifest == default_manifest

    # Overridden r != k_train emits DEPLOYMENT manifest keys, status before trailing compile/autotune, and repro args.
    for r, norm_arg, expected_norm, expect_norm_flag in (
        (4, None, "token_alpha", False),
        (4, "token_alpha", "token_alpha", False),
        (k_train + 6, "none", "none", True),
    ):
        params = replace(
            recipe.parameters,
            max_concurrency=4,
            moe_active_experts=r,
            moe_topk_norm=norm_arg,
        )
        plan = planning.plan(
            recipe, recipe.checkpoints[0], gpu0, selected=(0,), parameters=params, reserve_bytes=0
        )
        ctx = plan.parameter_context
        entries = plan.parameters.manifest_parameters(ctx)
        keys = [entry[0] for entry in entries]
        assert len(keys) == len(set(keys))
        by_key = {k: (scope, val) for k, scope, val in entries}
        assert by_key["moe_active_experts"] == (ParameterScope.DEPLOYMENT, r)
        assert by_key["moe_topk_norm"] == (ParameterScope.DEPLOYMENT, expected_norm)

        manifest = rebuild_manifest.from_plan(SimpleNamespace(directory=None), plan, compiled_forwards=True)
        encoded = proto.PreparationManifest()
        json_format.ParseDict(manifest, encoded)
        uint_vals = {e.key: e.value.uint_value for e in encoded.parameters if e.value.HasField("uint_value")}
        str_vals = {e.key: e.value.string_value for e in encoded.parameters if e.value.HasField("string_value")}
        assert uint_vals["moe_active_experts"] == r
        assert str_vals["moe_topk_norm"] == expected_norm

        repro = plan.parameters.reproduction_args(ctx)
        assert "--moe-active-experts" in repro
        assert repro[repro.index("--moe-active-experts") + 1] == str(r)
        if expect_norm_flag:
            assert "--moe-topk-norm" in repro
            assert repro[repro.index("--moe-topk-norm") + 1] == "none"
        else:
            assert "--moe-topk-norm" not in repro

        parts = plan.parameters.status_parts(ctx)
        label = f"MoE active experts {r} ({expected_norm})"
        assert label in parts
        assert parts.index(label) < len(parts) - 2
        assert parts[-2].startswith("compile workers ")
        assert parts[-1].startswith("autotune effort ")

        plan_dict = plan.to_dict()
        assert plan_dict["moe_active_experts"] == r
        assert plan_dict["moe_topk_norm"] == expected_norm


@pytest.mark.parametrize(("alias", "recipe", "geometry"), MODEL_CASES)
def test_language_model_only_combines_cleanly_with_moe_active_experts(alias, recipe, geometry):
    model = ResolvedModel(recipe, recipe.checkpoints[0], None)
    gpu0 = (_gpu(0, 192, capability=(12, 0)),)
    k_train = geometry.num_experts_per_tok
    r_alt = k_train + 8
    manifest = SimpleNamespace(
        geometry=geometry,
        headers_sha256={"model": "header"},
        metadata_sha256={"config.json": "config"},
    )

    def _resolve_plan_and_id(flags: list[str]):
        args = _parse(["export", alias, *flags])
        params = preparation.resolve_parameters(model, args)
        plan = planning.plan(
            recipe, recipe.checkpoints[0], gpu0, selected=(0,), parameters=params, reserve_bytes=0
        )
        cfg = PreparationConfig(geometry=geometry, parameters=params)
        return params, plan, _identity(manifest, config=cfg)

    _, plan_vis, id_vis = _resolve_plan_and_id([])
    _, plan_lmo, id_lmo = _resolve_plan_and_id(["--language-model-only"])
    _, plan_lmo_ktrain, id_lmo_ktrain = _resolve_plan_and_id(
        ["--language-model-only", "--moe-active-experts", str(k_train)]
    )
    _, plan_lmo_alpha, id_lmo_alpha = _resolve_plan_and_id(
        ["--language-model-only", "--moe-active-experts", str(r_alt)]
    )
    _, plan_lmo_none, id_lmo_none = _resolve_plan_and_id(
        ["--language-model-only", "--moe-active-experts", str(r_alt), "--moe-topk-norm", "none"]
    )

    assert id_lmo != id_vis
    assert id_lmo_ktrain == id_lmo
    assert len({id_vis, id_lmo, id_lmo_alpha, id_lmo_none}) == 4

    for plan in (plan_lmo, plan_lmo_ktrain, plan_lmo_alpha, plan_lmo_none):
        assert (plan.language_model_only, plan.image_concurrency, plan.max_images) == (True, 0, 0)
        assert plan.weights_bytes == plan_lmo.weights_bytes < plan_vis.weights_bytes
        assert plan.fixed_bytes == plan_lmo.fixed_bytes < plan_vis.fixed_bytes

    for plan, expected_norm, expect_norm_flag in (
        (plan_lmo_alpha, "token_alpha", False),
        (plan_lmo_none, "none", True),
    ):
        ctx = plan.parameter_context
        by_key = {k: (scope, val) for k, scope, val in plan.parameters.manifest_parameters(ctx)}
        assert by_key["language_model_only"] == (ParameterScope.COMBINE, True)
        assert by_key["image_concurrency"] == (ParameterScope.DEPLOYMENT, 0)
        assert by_key["moe_active_experts"] == (ParameterScope.DEPLOYMENT, r_alt)
        assert by_key["moe_topk_norm"] == (ParameterScope.DEPLOYMENT, expected_norm)

        d = plan.to_dict()
        assert d["language_model_only"] is True
        assert d["image_concurrency"] == 0
        assert d["moe_active_experts"] == r_alt
        assert d["moe_topk_norm"] == expected_norm

        repro = plan.parameters.reproduction_args(ctx)
        assert "--language-model-only" in repro
        assert "--moe-active-experts" in repro
        assert repro[repro.index("--moe-active-experts") + 1] == str(r_alt)
        if expect_norm_flag:
            assert "--moe-topk-norm" in repro
            assert repro[repro.index("--moe-topk-norm") + 1] == "none"
        else:
            assert "--moe-topk-norm" not in repro

        parts = plan.parameters.status_parts(ctx)
        assert "language model only" in parts
        label = f"MoE active experts {r_alt} ({expected_norm})"
        assert label in parts
        assert parts.index(label) < len(parts) - 2

    ctx_k = plan_lmo_ktrain.parameter_context
    by_key_k = {k: (scope, val) for k, scope, val in plan_lmo_ktrain.parameters.manifest_parameters(ctx_k)}
    assert by_key_k["language_model_only"] == (ParameterScope.COMBINE, True)
    assert "moe_active_experts" not in by_key_k
    assert "moe_topk_norm" not in by_key_k
    assert "--language-model-only" in plan_lmo_ktrain.parameters.reproduction_args(ctx_k)
    assert "--moe-active-experts" not in plan_lmo_ktrain.parameters.reproduction_args(ctx_k)


# ---------------------------------------------------------------------------
# Checkpoint validation stays strictly bound to geometry.num_experts_per_tok
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("geometry", [QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY], ids=["qwen38", "qwen4_35b"])
def test_checkpoint_config_validation_still_requires_trained_num_experts_per_tok(geometry):
    text = dict(geometry.text_geometry)
    text["layer_types"] = [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(geometry.num_hidden_layers)
    ]
    text["num_experts_per_tok"] = geometry.num_experts_per_tok + 2
    config = {
        "architectures": [geometry.architecture],
        "model_type": geometry.model_type,
        "text_config": text,
        "vision_config": dict(geometry.vision_geometry),
    }
    with pytest.raises(CheckpointError, match=r"text_config\.num_experts_per_tok"):
        qwen_checkpoint._validate_config(config)


# ---------------------------------------------------------------------------
# PreparationConfig, _identity, and staged._moe_structural_tag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("geometry", [QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY], ids=["qwen38", "qwen4_35b"])
def test_preparation_config_and_identity_invariance_and_separation(geometry):
    k_train = geometry.num_experts_per_tok
    manifest = SimpleNamespace(
        geometry=geometry,
        headers_sha256={"model": "header"},
        metadata_sha256={"config.json": "config"},
    )
    manifest_no_geometry = SimpleNamespace(
        headers_sha256={"model": "header"},
        metadata_sha256={"config.json": "config"},
    )
    base_params = Qwen38Parameters(max_concurrency=4, prefill_chunk=4096)
    default_cfg = PreparationConfig(geometry=geometry, parameters=base_params)
    assert default_cfg.moe_active_experts is None
    assert not hasattr(default_cfg, "effective_moe_active_experts")
    assert not hasattr(default_cfg, "moe_topk_norm")
    assert default_cfg.parameters.effective_moe_active_experts(geometry) == k_train
    assert default_cfg.parameters.effective_moe_topk_norm(geometry) is None
    assert _moe_override_fields(default_cfg) == {}
    assert _moe_override_fields(default_cfg, geometry) == {}

    default_id = _identity(manifest, config=default_cfg)
    default_id_no_geo = _identity(manifest_no_geometry, config=default_cfg)
    for explicit in (
        replace(base_params, moe_active_experts=k_train),
        replace(base_params, moe_active_experts=k_train, moe_topk_norm="token_alpha"),
        replace(base_params, moe_active_experts=k_train, moe_topk_norm="none"),
    ):
        cfg = PreparationConfig(geometry=geometry, parameters=explicit)
        assert cfg.parameters.effective_moe_active_experts(geometry) == k_train
        assert cfg.parameters.effective_moe_topk_norm(geometry) is None
        assert _moe_override_fields(cfg) == {}
        assert _moe_override_fields(cfg, geometry) == {}
        assert _identity(manifest, config=cfg) == default_id
        assert _identity(manifest_no_geometry, config=cfg) == default_id_no_geo

    for r, norm_arg, expected_norm in (
        (4, None, "token_alpha"),
        (4, "none", "none"),
        (k_train + 4, None, "token_alpha"),
        (k_train + 4, "none", "none"),
    ):
        cfg = PreparationConfig(
            geometry=geometry,
            parameters=replace(base_params, moe_active_experts=r, moe_topk_norm=norm_arg),
        )
        expected_fields = {"moe_active_experts": r, "moe_topk_norm": expected_norm}
        assert _moe_override_fields(cfg) == expected_fields
        assert _moe_override_fields(cfg, geometry) == expected_fields

    ids = [
        default_id,
        _identity(manifest, config=PreparationConfig(geometry=geometry, parameters=replace(base_params, moe_active_experts=4))),
        _identity(manifest, config=PreparationConfig(geometry=geometry, parameters=replace(base_params, moe_active_experts=4, moe_topk_norm="none"))),
        _identity(manifest, config=PreparationConfig(geometry=geometry, parameters=replace(base_params, moe_active_experts=k_train + 4))),
        _identity(manifest, config=PreparationConfig(geometry=geometry, parameters=replace(base_params, moe_active_experts=k_train + 4, moe_topk_norm="none"))),
    ]
    assert len(set(ids)) == len(ids)

    with pytest.raises(ValueError, match="--moe-topk-norm requires --moe-active-experts"):
        PreparationConfig(geometry=geometry, parameters=replace(base_params, moe_topk_norm="none"))
    with pytest.raises(ValueError, match="moe_active_experts"):
        PreparationConfig(geometry=geometry, parameters=replace(base_params, moe_active_experts=0))
    with pytest.raises(ValueError, match="moe_active_experts"):
        PreparationConfig(geometry=geometry, parameters=replace(base_params, moe_active_experts=geometry.num_experts + 1))
    with pytest.raises(ValueError, match="tiered MoE offload"):
        PreparationConfig(
            geometry=geometry,
            parameters=replace(
                base_params,
                moe_active_experts=4,
                tiered_moe_offload=replace(base_params.tiered_moe_offload, enabled=True),
            ),
        )


def test_base_memory_report_omits_moe_override_keys_by_default():
    base_kwargs = dict(
        weights_bytes=1024,
        ngram_request_bytes=64,
        hybrid_state_bytes=2048,
        state_rows=4,
        preparation_state_bytes=512,
        preparation_state_rows=4,
        pages=16,
        page_bytes=4096,
        free_device_bytes=8192,
        total_device_bytes=16384,
        allocated_bytes=4096,
        reserved_bytes=8192,
        completion_output_bytes=256,
        operator_scratch_bytes=128,
        graphs=10,
        tuning={"entries": 0},
        compiled_decoder=True,
        rank=0,
        world_size=1,
    )
    base_params = Qwen38Parameters(max_concurrency=4, prefill_chunk=4096)

    for geometry in (QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY):
        k_train = geometry.num_experts_per_tok
        # Default (None) and explicit k_train omit moe_active_experts and moe_topk_norm.
        for params in (
            base_params,
            replace(base_params, moe_active_experts=k_train),
            replace(base_params, moe_active_experts=k_train, moe_topk_norm="none"),
        ):
            cfg = PreparationConfig(geometry=geometry, parameters=params)
            report = _base_memory_report(cfg, geometry, **base_kwargs)
            assert "moe_active_experts" not in report
            assert "moe_topk_norm" not in report
            assert report["kv_bytes"] == 16 * 4096
            assert report["cached_token_capacity"] == 16 * 64

        # Overridden r != k_train records both moe_active_experts and resolved moe_topk_norm.
        for r, norm_arg, expected_norm in (
            (4, None, "token_alpha"),
            (k_train + 4, "none", "none"),
        ):
            cfg = PreparationConfig(
                geometry=geometry,
                parameters=replace(base_params, moe_active_experts=r, moe_topk_norm=norm_arg),
            )
            report = _base_memory_report(cfg, geometry, **base_kwargs)
            assert report["moe_active_experts"] == r
            assert report["moe_topk_norm"] == expected_norm

    # Cross-geometry: defaulted PreparationConfig() (QWEN38_GEOMETRY) reported against QWEN4_35B_GEOMETRY.
    default_qwen38_cfg = PreparationConfig(parameters=base_params)
    assert default_qwen38_cfg.geometry is QWEN38_GEOMETRY
    cross_default = _base_memory_report(default_qwen38_cfg, QWEN4_35B_GEOMETRY, **base_kwargs)
    assert "moe_active_experts" not in cross_default
    assert "moe_topk_norm" not in cross_default

    cross_r10 = _base_memory_report(
        PreparationConfig(parameters=replace(base_params, moe_active_experts=10)),
        QWEN4_35B_GEOMETRY,
        **base_kwargs,
    )
    assert cross_r10["moe_active_experts"] == 10
    assert cross_r10["moe_topk_norm"] == "token_alpha"


def test_cross_geometry_default_preparation_config_honors_manifest_geometry(monkeypatch):
    from contextlib import nullcontext
    from hyperflare_recipes.components import tiered_moe_offload as comp_offload
    from hyperflare_recipes.recipes.qwen38 import bootstrap as qwen_bootstrap
    from ignition.preparation import core_snapshot

    base_params = Qwen38Parameters(max_concurrency=4, prefill_chunk=4096)
    qwen4_manifest = SimpleNamespace(
        geometry=QWEN4_35B_GEOMETRY,
        headers_sha256={"model": "header"},
        metadata_sha256={"config.json": "config"},
        quantized_layers=(),
    )

    # 1. Defaulted PreparationConfig() (QWEN38_GEOMETRY) against QWEN4_35B_GEOMETRY manifest:
    #    default (None) matches explicit r=8, while r=10 hashes as an override (never colliding with r=8).
    default_cfg = PreparationConfig(parameters=base_params)
    assert default_cfg.geometry is QWEN38_GEOMETRY
    assert _moe_override_fields(default_cfg, QWEN4_35B_GEOMETRY) == {}
    assert default_cfg.parameters.effective_moe_active_experts(QWEN4_35B_GEOMETRY) == 8

    id_default = _identity(qwen4_manifest, config=default_cfg)
    id_r8 = _identity(
        qwen4_manifest,
        config=PreparationConfig(parameters=replace(base_params, moe_active_experts=8)),
    )
    id_r8_none = _identity(
        qwen4_manifest,
        config=PreparationConfig(parameters=replace(base_params, moe_active_experts=8, moe_topk_norm="none")),
    )
    id_r10 = _identity(
        qwen4_manifest,
        config=PreparationConfig(parameters=replace(base_params, moe_active_experts=10)),
    )
    assert id_r8 == id_default
    assert id_r8_none == id_default
    assert id_r10 != id_default

    # 2. _prepare_model re-validates range (>256) and tiered offload (r=10 != 8) against manifest.geometry
    #    even when config.geometry defaulted to QWEN38_GEOMETRY.
    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    monkeypatch.setattr(qwen_bootstrap, "inspect_qwen38_checkpoint", lambda _snap: qwen4_manifest)

    cfg_over_256 = PreparationConfig(parameters=replace(base_params, moe_active_experts=300))
    with pytest.raises(ValueError, match=r"moe_active_experts must be an integer in \[1, 256\]"):
        qwen_bootstrap._prepare_model(None, config=cfg_over_256)

    cfg_r10_offload = PreparationConfig(
        parameters=replace(
            base_params,
            moe_active_experts=10,
            tiered_moe_offload=replace(base_params.tiered_moe_offload, enabled=True),
        )
    )
    with pytest.raises(ValueError, match="tiered MoE offload"):
        qwen_bootstrap._prepare_model(None, config=cfg_r10_offload)

    # 3. On default r=None with defaulted PreparationConfig(), _prepare_model passes moe_active_experts=8
    #    (QWEN4_35B_GEOMETRY.num_experts_per_tok, not 10) into DecoderScratch.allocate.
    class _StopAtScratch(RuntimeError):
        pass

    scratch_calls = []

    def fake_allocate(*args, **kwargs):
        scratch_calls.append(
            (kwargs.get("geometry"), kwargs.get("moe_active_experts"), kwargs.get("moe_topk_norm"))
        )
        raise _StopAtScratch()

    fake_tiered = SimpleNamespace(
        identity_fields=lambda: {},
        packer=None,
        enabled=False,
        bind_weights=lambda *a, **k: None,
        close=lambda: None,
    )
    fake_session = SimpleNamespace(__enter__=lambda: None, __exit__=lambda *a: False, close=lambda: None)
    fake_weights = SimpleNamespace(
        layers=(SimpleNamespace(attention={}, moe=SimpleNamespace(router_and_gate=None)),),
        allocated_bytes=0,
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (64 * GIB, 72 * GIB))
    monkeypatch.setattr(core_snapshot, "current_lcm_shards", lambda: None)
    monkeypatch.setattr(comp_offload.TieredMoeAttachment, "configure", lambda *a, **k: fake_tiered)
    monkeypatch.setattr(qwen_bootstrap, "transient_storage_context", lambda _s: nullcontext())
    monkeypatch.setattr(qwen_bootstrap.ModelWeights, "load", lambda *a, **k: fake_weights)
    monkeypatch.setattr(qwen_bootstrap.PLETable, "load", lambda *a, **k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(qwen_bootstrap, "preparation_session", lambda *a, **k: fake_session)
    monkeypatch.setattr(
        qwen_bootstrap.HybridStatePool,
        "allocate",
        lambda *a, **k: SimpleNamespace(
            gdn={0: SimpleNamespace(recurrent=None)},
            backing=None,
            reset_for_preparation=lambda: None,
        ),
    )
    monkeypatch.setattr(qwen_bootstrap, "register_benchmark_state", lambda *a, **k: None)
    monkeypatch.setattr(qwen_bootstrap.DeviceRequestState, "allocate", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(qwen_bootstrap.DecoderInputs, "allocate", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(qwen_bootstrap.DecoderScratch, "allocate", fake_allocate)

    with pytest.raises(_StopAtScratch):
        qwen_bootstrap._prepare_model(None, config=default_cfg)
    cfg_r6 = PreparationConfig(parameters=replace(base_params, moe_active_experts=6))
    with pytest.raises(_StopAtScratch):
        qwen_bootstrap._prepare_model(None, config=cfg_r6)
    assert scratch_calls == [
        (QWEN4_35B_GEOMETRY, 8, None),
        (QWEN4_35B_GEOMETRY, 6, "token_alpha"),
    ]


def test_staged_moe_structural_tag_invariance_for_default_and_stubs():
    def _stub_moe(*, top_k=None, topk_norm=None):
        routing_ns = SimpleNamespace(plan=SimpleNamespace(query=SimpleNamespace(top_k=10 if top_k is None else top_k)))
        obj = SimpleNamespace(
            experts=SimpleNamespace(
                precision={"activation_mode": "a4"},
                plan=SimpleNamespace(contract=SimpleNamespace(component_id="moe.fused")),
            ),
            concurrent_shared=None,
            router_projection=SimpleNamespace(weight=torch.empty((512, 16))),
            shared=SimpleNamespace(
                up_projection=SimpleNamespace(weight=torch.empty((32, 16))),
                down_projection=SimpleNamespace(weight=torch.empty((16, 16))),
            ),
            routing=routing_ns,
        )
        if top_k is not None:
            obj.top_k = top_k
            obj.trained_top_k = 10
        if topk_norm is not None:
            obj.topk_norm = topk_norm
        return obj

    stub_without_attrs = _stub_moe()
    default_tag = qwen_staged._moe_structural_tag(_stub_moe(top_k=10, topk_norm=None), None)
    assert qwen_staged._moe_structural_tag(stub_without_attrs, None) == default_tag

    tag_r4_alpha = qwen_staged._moe_structural_tag(_stub_moe(top_k=4, topk_norm="token_alpha"), None)
    tag_r4_none = qwen_staged._moe_structural_tag(_stub_moe(top_k=4, topk_norm="none"), None)
    tag_r16_alpha = qwen_staged._moe_structural_tag(_stub_moe(top_k=16, topk_norm="token_alpha"), None)
    assert len({default_tag, tag_r4_alpha, tag_r4_none, tag_r16_alpha}) == 4


# ---------------------------------------------------------------------------
# Per-token norm calibration (token_alpha) math and numerical edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_experts,trained_top_k,active_list",
    [
        (512, 10, (1, 4, 5, 10, 16, 20, 64)),
        (256, 8, (1, 3, 4, 8, 12, 16, 32)),
    ],
    ids=["qwen38", "qwen4_35b"],
)
def test_calibrate_route_weights_matches_fp64_token_alpha_reference(num_experts, trained_top_k, active_list):
    gen = torch.Generator().manual_seed(2026 + num_experts)
    # Include packed router+gate stride (non-contiguous slice [:, :E]) to match _packed_router_gate=True.
    packed = (torch.randn((24, num_experts + 16), generator=gen) * 3.0).bfloat16()
    logits = packed[:, :num_experts]
    # Add ties across both r and k_train boundaries and large magnitude differences.
    logits[1, :32] = 5.0
    logits[2, :] = 0.0
    logits[3, :12] = torch.tensor([12.0, 11.5, 11.5, 10.0, 9.0, 9.0, 9.0, 8.0, 7.0, 7.0, 7.0, 6.0], dtype=torch.bfloat16)
    logits[4] = logits[4] * 10.0

    for active in active_list:
        route_top_k = max(active, trained_top_k)
        routed_weights, _ = _reference_token_alpha_fp64(
            logits, trained_top_k=trained_top_k, active_experts=route_top_k
        )
        _, expected = _reference_token_alpha_fp64(
            logits, trained_top_k=trained_top_k, active_experts=active
        )
        got = calibrate_route_weights(
            routed_weights, trained_top_k=trained_top_k, active_experts=active
        )
        if active == trained_top_k:
            assert got is routed_weights
        else:
            assert got.dtype == torch.float32
            assert got.shape == (24, active)
            assert got.is_contiguous()
            torch.testing.assert_close(got, expected, rtol=2e-5, atol=2e-6)
            # Invariant: sum(w_cal) == alpha, with alpha <= 1 for r < k_train and alpha >= 1 for r > k_train.
            sums = got.sum(dim=-1)
            if active < trained_top_k:
                assert torch.all(sums <= 1.0 + 1e-5) and torch.all(sums > 0.0)
            else:
                assert torch.all(sums >= 1.0 - 1e-5)


@pytest.mark.parametrize("active", [1, 4, 5, 16, 20])
def test_calibrate_route_weights_preserves_padded_zeros_and_handles_nan_inf(active):
    trained_top_k = 10
    num_experts = 512
    gen = torch.Generator().manual_seed(99)
    logits = torch.randn((10, num_experts), generator=gen, dtype=torch.bfloat16)
    # Rows 0..2: valid normal rows.
    # Row 3: partial NaNs (only 3 finite values < k_train).
    logits[3, 3:] = float("nan")
    # Row 4: all NaNs.
    logits[4, :] = float("nan")
    # Row 5: all -inf.
    logits[5, :] = float("-inf")
    # Rows 6..9: padded invalid rows (router emits exact 0.0 weights) with poisoned logits!
    logits[6, :] = 7.5
    logits[7, :] = float("nan")
    logits[8, :] = float("inf")
    logits[9, :] = float("-inf")

    route_top_k = max(active, trained_top_k)
    routed_weights, _ = _reference_token_alpha_fp64(
        logits, trained_top_k=trained_top_k, active_experts=route_top_k, valid_rows=6
    )
    _, expected = _reference_token_alpha_fp64(
        logits, trained_top_k=trained_top_k, active_experts=active, valid_rows=6
    )
    got = calibrate_route_weights(
        routed_weights, trained_top_k=trained_top_k, active_experts=active
    )
    assert torch.isfinite(got).all()
    assert got.is_contiguous()
    # Padded rows must stay bit-exact zero regardless of poisoned router_logits.
    assert torch.equal(got[6:], torch.zeros_like(got[6:]))
    # All-NaN and all -inf rows also stay exact zero.
    assert torch.equal(got[4:6], torch.zeros_like(got[4:6]))
    # Normal + partial-NaN rows match FP64 reference.
    torch.testing.assert_close(got[:4], expected[:4], rtol=2e-5, atol=2e-6)


def test_calibrate_route_weights_validates_inputs():
    weights = torch.ones((2, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="trained_top_k"):
        calibrate_route_weights(weights, trained_top_k=0, active_experts=4)
    with pytest.raises(ValueError, match="active_experts"):
        calibrate_route_weights(weights, trained_top_k=10, active_experts=0)
    # r < k_train expects width k_train (max(trained_top_k, active_experts)).
    with pytest.raises(ValueError, match=r"weights must have shape \[tokens, 10\]"):
        calibrate_route_weights(weights, trained_top_k=10, active_experts=4)
    # r > k_train expects width r.
    with pytest.raises(ValueError, match=r"weights must have shape \[tokens, 16\]"):
        calibrate_route_weights(torch.ones((2, 10), dtype=torch.float32), trained_top_k=10, active_experts=16)


# ---------------------------------------------------------------------------
# Scratch, PreparedQwenMoe, PreparedDecoder, MTP/DFlash2/Mixed wiring tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("geometry,active", [(QWEN38_GEOMETRY, 4), (QWEN38_GEOMETRY, 16), (QWEN4_35B_GEOMETRY, 12)])
def test_decoder_and_moe_scratch_propagate_active_experts(geometry, active):
    scratch = qwen_decoder.DecoderScratch.allocate(
        16, "cpu", geometry=geometry, moe_active_experts=active
    )
    assert scratch.moe.router.ids.shape == (16, active)
    assert scratch.moe.router.selected_logits.shape == (16, active)
    assert scratch.moe.router.weights.shape == (16, active)
    view = scratch.rows(4, 1)
    assert view.moe.router.ids.shape == (4, active)
    assert view.moe.router.weights.shape == (4, active)

    # MTP scratch stays strictly at trained top-k (geometry.num_experts_per_tok).
    mtp_scratch = qwen_mtp.MTPScratch.allocate(8, 2, "cpu", geometry=geometry)
    assert mtp_scratch.moe.router.ids.shape == (8, geometry.num_experts_per_tok)
    assert mtp_scratch.moe.router.weights.shape == (8, geometry.num_experts_per_tok)


def test_prepared_qwen_moe_init_validates_scratch_top_k_and_topk_norm():
    experts = SimpleNamespace(num_experts=512, hidden_size=2560, intermediate_size=640)
    shared = SharedExpertWeights(
        gate_up=torch.empty((1280, 2560), device="meta", dtype=torch.bfloat16),
        down=torch.empty((2560, 640), device="meta", dtype=torch.bfloat16),
        gate=torch.empty((1, 2560), device="meta", dtype=torch.bfloat16),
    )
    weights = QwenMoeWeights(torch.empty((512, 2560), device="meta", dtype=torch.bfloat16), experts, shared)
    source = torch.empty((2, 2560), device="meta", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="topk_norm"):
        PreparedQwenMoe(source, weights, session=None, name="bad-norm", active_experts=4, topk_norm="l2")

    wrong_scratch = QwenMoeScratch.allocate(2, "meta", top_k=10)
    with pytest.raises(ValueError, match=r"MoE router scratch top_k \(10\) must match active_experts \(4\)"):
        PreparedQwenMoe(source, weights, session=None, name="bad-scratch", scratch=wrong_scratch, active_experts=4)

    assert not hasattr(PreparedQwenMoe, "topk_norm")


@pytest.mark.parametrize(
    "active,topk_norm,expected_route_top_k,expected_slice",
    [
        (None, None, 10, False),
        (10, None, 10, False),
        (4, "token_alpha", 10, True),
        (4, "none", 4, False),
        (16, "token_alpha", 16, False),
        (16, "none", 16, False),
    ],
)
def test_prepared_qwen_moe_init_routes_at_trained_top_k_when_slicing_smaller_r(
    monkeypatch, active, topk_norm, expected_route_top_k, expected_slice
):
    router_shapes = []
    expert_shapes = []

    class FakeProjection:
        plan = SimpleNamespace()

        def __init__(self, *a, **k):
            pass

    class FakeRouter:
        plan = SimpleNamespace(query=SimpleNamespace(routed_scaling_factor=1.0))

        def __init__(self, logits, scratch, **k):
            router_shapes.append(tuple(scratch.ids.shape))

    class FakeShared:
        gate_projection = None

        def __init__(self, *a, **k):
            pass

    class FakeExperts:
        plan = SimpleNamespace()

        def __init__(self, source, experts, ids, weights, output, **k):
            expert_shapes.append((tuple(ids.shape), tuple(weights.shape)))

    monkeypatch.setattr(qwen_moe, "UnquantizedProjection", FakeProjection)
    monkeypatch.setattr(qwen_moe, "PreparedRouter", FakeRouter)
    monkeypatch.setattr(qwen_moe, "PreparedSharedExpert", FakeShared)
    monkeypatch.setattr(qwen_moe, "PreparedRoutedExperts", FakeExperts)

    experts = SimpleNamespace(num_experts=512, hidden_size=2560, intermediate_size=640)
    shared = SharedExpertWeights(
        gate_up=torch.empty((1280, 2560), dtype=torch.bfloat16),
        down=torch.empty((2560, 640), dtype=torch.bfloat16),
        gate=torch.empty((1, 2560), dtype=torch.bfloat16),
    )
    weights = QwenMoeWeights(torch.empty((512, 2560), dtype=torch.bfloat16), experts, shared)
    source = torch.empty((4, 2560), dtype=torch.bfloat16)

    moe = PreparedQwenMoe(
        source,
        weights,
        session=SimpleNamespace(),
        name="moe",
        active_experts=active,
        topk_norm=topk_norm,
    )
    expected_active = 10 if active is None else active
    assert moe.top_k == expected_active
    assert moe._slice_trained_routes is expected_slice
    assert router_shapes == [(4, expected_route_top_k)]
    assert expert_shapes == [((4, expected_active), (4, expected_active))]


def test_decoder_scratch_shares_single_routing_router_across_layers_and_graphs(monkeypatch):
    # 1. QwenMoeScratch.allocate rejects invalid routing_top_k < top_k.
    with pytest.raises(ValueError, match="routing_top_k"):
        QwenMoeScratch.allocate(8, "cpu", num_experts=512, top_k=10, routing_top_k=6)

    # 2. DecoderScratch.allocate creates moe.routing_router ONLY for r < k_train with token_alpha.
    for geometry in (QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY):
        k_train = geometry.num_experts_per_tok
        for active, norm in (
            (None, None),
            (k_train, None),
            (k_train, "token_alpha"),
            (k_train + 4, None),
            (k_train + 4, "token_alpha"),
            (k_train - 2, "none"),
        ):
            sc = qwen_decoder.DecoderScratch.allocate(
                16, "cpu", geometry=geometry, moe_active_experts=active, moe_topk_norm=norm
            )
            assert sc.moe.routing_router is None

        for norm in (None, "token_alpha"):
            sc = qwen_decoder.DecoderScratch.allocate(
                16, "cpu", geometry=geometry, moe_active_experts=k_train - 2, moe_topk_norm=norm
            )
            assert sc.moe.routing_router is not None
            assert sc.moe.routing_router.ids.shape == (16, k_train)
            assert sc.moe.router.ids.shape == (16, k_train - 2)

    # 3. Multiple layers and graph capacities (prefill, sharded prefill, decode, 1-row tail) share one
    #    routing_router storage (identical data_ptr() on selected_logits, ids, and weights).
    seen_routers: list[RouterScratch] = []

    class FakeProjection:
        plan = SimpleNamespace()

        def __init__(self, *a, **k):
            pass

    class FakeRouter:
        plan = SimpleNamespace(query=SimpleNamespace(routed_scaling_factor=1.0))

        def __init__(self, logits, scratch, **k):
            seen_routers.append(scratch)

    class FakeShared:
        gate_projection = None

        def __init__(self, *a, **k):
            pass

    class FakeExperts:
        plan = SimpleNamespace()

        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(qwen_moe, "UnquantizedProjection", FakeProjection)
    monkeypatch.setattr(qwen_moe, "PreparedRouter", FakeRouter)
    monkeypatch.setattr(qwen_moe, "PreparedSharedExpert", FakeShared)
    monkeypatch.setattr(qwen_moe, "PreparedRoutedExperts", FakeExperts)

    decoder_scratch = qwen_decoder.DecoderScratch.allocate(
        16, "cpu", geometry=QWEN38_GEOMETRY, moe_active_experts=6, moe_topk_norm="token_alpha"
    )
    base_rr = decoder_scratch.moe.routing_router
    assert base_rr is not None
    expected_ptrs = (
        base_rr.selected_logits.data_ptr(),
        base_rr.ids.data_ptr(),
        base_rr.weights.data_ptr(),
    )

    experts = SimpleNamespace(num_experts=512, hidden_size=2560, intermediate_size=640)
    shared = SharedExpertWeights(
        gate_up=torch.empty((1280, 2560), dtype=torch.bfloat16),
        down=torch.empty((2560, 640), dtype=torch.bfloat16),
        gate=torch.empty((1, 2560), dtype=torch.bfloat16),
    )
    weights = QwenMoeWeights(torch.empty((512, 2560), dtype=torch.bfloat16), experts, shared)

    # Layer 0 & Layer 1 across prefill (16), sharded prefill (16 with 8-token shard), decode (4), and tail (1).
    calls = [
        (16, None),
        (16, None),
        (16, 8),
        (4, None),
        (1, None),
    ]
    for idx, (tokens, shard_tokens) in enumerate(calls):
        view = decoder_scratch.rows(tokens, 1)
        src = torch.empty((tokens, 2560), dtype=torch.bfloat16)
        shard_src = None if shard_tokens is None else torch.empty((shard_tokens, 2560), dtype=torch.bfloat16)
        PreparedQwenMoe(
            src,
            weights,
            session=SimpleNamespace(),
            name=f"layer{idx}.moe",
            scratch=view.moe,
            shard_source=shard_src,
            active_experts=6,
            topk_norm="token_alpha",
        )

    assert len(seen_routers) == len(calls)
    expected_rows = [16, 16, 8, 4, 1]
    for got_rr, exp_rows in zip(seen_routers, expected_rows, strict=True):
        assert got_rr.ids.shape == (exp_rows, 10)
        assert (
            got_rr.selected_logits.data_ptr(),
            got_rr.ids.data_ptr(),
            got_rr.weights.data_ptr(),
        ) == expected_ptrs

    # 4. Mismatched routing_router width fails closed with ValueError.
    bad_scratch = QwenMoeScratch.allocate(4, "cpu", num_experts=512, top_k=6, routing_top_k=8)
    with pytest.raises(ValueError, match=r"routing_router scratch top_k \(8\) must match route_top_k \(10\)"):
        PreparedQwenMoe(
            torch.empty((4, 2560), dtype=torch.bfloat16),
            weights,
            session=SimpleNamespace(),
            name="bad-rr",
            scratch=bad_scratch,
            active_experts=6,
            topk_norm="token_alpha",
        )

    # 5. Standalone caller passing QwenMoeScratch without routing_router still works via fallback.
    seen_routers.clear()
    standalone_scratch = QwenMoeScratch.allocate(4, "cpu", num_experts=512, top_k=6)
    assert standalone_scratch.routing_router is None
    PreparedQwenMoe(
        torch.empty((4, 2560), dtype=torch.bfloat16),
        weights,
        session=SimpleNamespace(),
        name="standalone-rr",
        scratch=standalone_scratch,
        active_experts=6,
        topk_norm="token_alpha",
    )
    assert len(seen_routers) == 1
    assert seen_routers[0].ids.shape == (4, 10)


def test_sm120_121_runtime_guards_reject_active_experts_above_32(monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import bootstrap as qwen_bootstrap

    # 1. PreparedQwenMoe.__init__ fails closed for r > 32 on SM120/121, allows r == 32 and SM103.
    experts = SimpleNamespace(num_experts=512, hidden_size=2560, intermediate_size=640)
    shared = SharedExpertWeights(
        gate_up=torch.empty((1280, 2560), device="meta", dtype=torch.bfloat16),
        down=torch.empty((2560, 640), device="meta", dtype=torch.bfloat16),
        gate=torch.empty((1, 2560), device="meta", dtype=torch.bfloat16),
    )
    weights = QwenMoeWeights(torch.empty((512, 2560), device="meta", dtype=torch.bfloat16), experts, shared)
    fake_cuda_source = SimpleNamespace(device=torch.device("cuda", 0), ndim=2, shape=(2, 2560), dtype=torch.bfloat16)

    for cap in ((12, 0), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        with pytest.raises(ValueError, match=r"active_experts 33 exceeds the SM120/121 b12x ceiling of 32"):
            PreparedQwenMoe(fake_cuda_source, weights, session=None, name="over-32", active_experts=33)
        # r == 32 passes the SM120/121 cap (trips later on topk_norm check).
        with pytest.raises(ValueError, match="unsupported Qwen MoE topk_norm"):
            PreparedQwenMoe(fake_cuda_source, weights, session=None, name="ok-32", active_experts=32, topk_norm="bad")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    with pytest.raises(ValueError, match="unsupported Qwen MoE topk_norm"):
        PreparedQwenMoe(fake_cuda_source, weights, session=None, name="sm103-33", active_experts=33, topk_norm="bad")

    # 2. PreparedDecoder.__init__ fails closed for r > 32 on SM120/121 before touching model weights.
    fake_decoder_weights = SimpleNamespace(geometry=QWEN38_GEOMETRY)
    fake_decoder_scratch = SimpleNamespace(
        hidden=SimpleNamespace(device=torch.device("cuda", 0), shape=(4, 2560)),
        sample_hidden=SimpleNamespace(shape=(1, 2560)),
        moe=None,
    )
    fake_state = SimpleNamespace(mode="prefill", tokens=4, rows=1)
    for cap in ((12, 0), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        with pytest.raises(ValueError, match=r"moe_active_experts 33 exceeds the SM120/121 b12x ceiling of 32"):
            qwen_decoder.PreparedDecoder(
                fake_decoder_weights, fake_decoder_scratch, fake_state,
                None, None, None, None, None, None, None,
                session=None, name="over-32-decoder", moe_active_experts=33,
            )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    with pytest.raises(ValueError, match="unsupported moe_topk_norm"):
        qwen_decoder.PreparedDecoder(
            fake_decoder_weights, fake_decoder_scratch, fake_state,
            None, None, None, None, None, None, None,
            session=None, name="sm103-decoder", moe_active_experts=33, moe_topk_norm="bad",
        )

    # 3. bootstrap._prepare_model fails closed for r > 32 on SM120/121 before checkpoint inspection.
    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    inspected = []
    monkeypatch.setattr(qwen_bootstrap, "inspect_qwen38_checkpoint", lambda snap: inspected.append(snap))
    cfg_over = PreparationConfig(
        geometry=QWEN38_GEOMETRY,
        parameters=replace(RECIPE.parameters, max_concurrency=4, moe_active_experts=33),
    )
    for cap in ((12, 0), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        with pytest.raises(ValueError, match=r"moe_active_experts 33 exceeds the SM120/121 b12x ceiling of 32"):
            qwen_bootstrap._prepare_model(None, config=cfg_over)
    assert not inspected

    # 4. planning.plan rejects r > 32 on SM120/121 GPUs cleanly.
    monkeypatch.setattr(planning, "HEADROOM_BYTES", 4 * GIB)
    sm120_gpus = (_gpu(0, 70, total_gib=72), _gpu(1, 70, total_gib=72))
    with pytest.raises(UsageError, match=r"values above 32 are not supported on SM120/121.*b12x"):
        planning.plan(
            RECIPE, RECIPE.checkpoints[0], sm120_gpus,
            parameters=replace(RECIPE.parameters, max_concurrency=4, moe_active_experts=34),
            reserve_bytes=0,
        )


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("active,topk_norm,expect_calibrated", [
    (10, None, False),
    (4, "token_alpha", True),
    (16, "token_alpha", True),
    (4, "none", False),
    (16, "none", False),
])
def test_prepared_qwen_moe_runtime_calibration_and_shared_invariance(
    monkeypatch, packed, active, topk_norm, expect_calibrated
):
    gen = torch.Generator().manual_seed(42)
    num_experts = 32
    trained_top_k = 10
    rows = 4
    source = torch.randn((rows, 8), generator=gen, dtype=torch.bfloat16)
    combined = torch.randn((rows, num_experts + 16), generator=gen, dtype=torch.bfloat16)
    router_logits = combined[:, :num_experts]
    slice_trained = bool(expect_calibrated and active < trained_top_k)
    route_top_k = max(active, trained_top_k) if expect_calibrated else active
    routed_weights, _ = _reference_token_alpha_fp64(
        router_logits, trained_top_k=trained_top_k, active_experts=route_top_k
    )
    _, expected_cal = _reference_token_alpha_fp64(
        router_logits, trained_top_k=trained_top_k, active_experts=active
    )
    routed_ids = torch.arange(route_top_k, dtype=torch.int32).unsqueeze(0).expand(rows, route_top_k).contiguous()
    expected_ids = routed_ids[:, :active].contiguous()

    cal_calls = []
    orig_cal = qwen_moe.calibrate_route_weights

    def spy_cal(w, *, trained_top_k, active_experts):
        cal_calls.append((trained_top_k, active_experts))
        return orig_cal(w, trained_top_k=trained_top_k, active_experts=active_experts)

    monkeypatch.setattr(qwen_moe, "calibrate_route_weights", spy_cal)

    moe = PreparedQwenMoe.__new__(PreparedQwenMoe)
    moe._packed_router_gate = packed
    moe.num_experts = num_experts
    moe.trained_top_k = trained_top_k
    moe.top_k = active
    moe.topk_norm = None if active == trained_top_k else topk_norm
    moe._calibrate_token_alpha = (active != trained_top_k and topk_norm == "token_alpha")
    moe._slice_trained_routes = slice_trained
    moe.concurrent_shared = None
    moe.router_projection = (lambda x: combined) if packed else (lambda x: router_logits)
    moe.routing = lambda l, **kwargs: RouterScratch(torch.zeros_like(routed_weights), routed_ids, routed_weights)
    shared_gate_val = combined[:, num_experts:num_experts + 1] if packed else torch.full((rows, 1), 0.5, dtype=torch.bfloat16)
    shared_proj_val = torch.full((rows, 8), 1.5, dtype=torch.bfloat16)
    seen = {}
    moe.shared = SimpleNamespace(
        project_mlp_runtime=lambda x: shared_proj_val,
        project_runtime=lambda x: (shared_proj_val, shared_gate_val),
        gate_projection=lambda x: shared_gate_val,
        finish_runtime=lambda proj, gate, routed=None: proj * torch.sigmoid(gate) + (0 if routed is None else routed),
    )

    def fake_experts(x, got_ids, got_weights, **kwargs):
        seen["ids"] = got_ids
        seen["weights"] = got_weights
        return torch.ones_like(x)

    moe.experts = fake_experts

    # Check parts_runtime (normal decode/prefill path).
    routed, projected, gate = moe.parts_runtime(source)
    assert torch.equal(projected, shared_proj_val)
    assert torch.equal(gate, shared_gate_val)
    assert seen["ids"].is_contiguous()
    assert seen["weights"].is_contiguous()
    assert torch.equal(seen["ids"], expected_ids)
    if expect_calibrated:
        assert len(cal_calls) == 1
        torch.testing.assert_close(seen["weights"], expected_cal, rtol=2e-5, atol=2e-6)
    else:
        assert len(cal_calls) == 0
        assert seen["ids"] is routed_ids
        assert seen["weights"] is routed_weights

    # Check route_shard_runtime (row-sharded prefill path).
    cal_calls.clear()
    shard_ids, shard_weights, shard_gate = moe.route_shard_runtime(source)
    assert shard_ids.is_contiguous()
    assert shard_weights.is_contiguous()
    assert torch.equal(shard_ids, expected_ids)
    assert torch.equal(shard_gate, shared_gate_val)
    if expect_calibrated:
        assert len(cal_calls) == 1
        torch.testing.assert_close(shard_weights, expected_cal, rtol=2e-5, atol=2e-6)
    else:
        assert len(cal_calls) == 0
        assert shard_ids is routed_ids
        assert shard_weights is routed_weights


def test_prepared_decoder_validates_scratch_rejects_sm120_odd_row_shard_and_forwards_all_layers(monkeypatch):
    from hyperflare_recipes.components import collectives as comp_collectives
    from hyperflare_recipes.components import embedding as comp_embedding
    from hyperflare_recipes.components import gated_delta as comp_gdn
    from hyperflare_recipes.components import hyperconnection_gate as comp_hc_gate
    from hyperflare_recipes.components import linear as comp_linear
    from hyperflare_recipes.recipes.qwen38 import (
        attention as qwen_attn,
        decoder as mod,
        decoder_state as qwen_state,
        hyperconnection as qwen_hc,
        ple as qwen_ple,
    )
    from ignition.preparation.scratch import ScratchArena

    g = QWEN38_GEOMETRY
    # 1. Scratch mismatch fails closed before layer construction.
    mismatched_scratch = mod.DecoderScratch.allocate(4, "cpu", geometry=g, moe_active_experts=10)
    with pytest.raises(ValueError, match=r"decoder MoE scratch top_k \(10\) must match moe_active_experts \(4\)"):
        mod.PreparedDecoder(
            SimpleNamespace(geometry=g), mismatched_scratch,
            SimpleNamespace(tokens=4, rows=1, mode="decode"),
            None, None, None, None, None, None, None,
            session=None, name="mismatch", moe_active_experts=4,
        )

    # 2. Odd moe_active_experts with SM120 row-shard DMA fails closed in PreparedDecoder.__init__.
    fake_layer = SimpleNamespace(
        attn_hyper_connection=SimpleNamespace(
            input_mix_weight_down=SimpleNamespace(weight=torch.empty((g.hc_lowrank, g.hidden_size), device="meta"))
        )
    )
    fake_weights = SimpleNamespace(
        geometry=g,
        shard=TensorParallelShard(0, 2),
        tree=SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=(fake_layer, fake_layer)))),
        layers=(
            SimpleNamespace(moe=SimpleNamespace(shared_replicated=object(), experts_a4_prefill=True)),
            SimpleNamespace(moe=SimpleNamespace(shared_replicated=object(), experts_a4_prefill=True)),
        ),
    )

    class _FakeCudaTensor:
        def __init__(self, shape):
            self.shape = shape
            self.device = SimpleNamespace(type="cuda")
            self.dtype = torch.bfloat16

        def __getitem__(self, _idx):
            return self

    fake_odd_scratch = SimpleNamespace(
        residual=_FakeCudaTensor((4096, g.residual_width)),
        hidden=_FakeCudaTensor((4096, g.hidden_size)),
        sample_hidden=_FakeCudaTensor((1, g.hidden_size)),
        moe=SimpleNamespace(router=SimpleNamespace(ids=torch.zeros((4096, 5), dtype=torch.int32))),
    )
    fake_runtime = SimpleNamespace(should_allreduce=lambda _t: True)
    fake_arena = ScratchArena("meta", overlap=True)
    monkeypatch.setattr(mod, "_is_dma_runtime", lambda _r: True)
    monkeypatch.setattr(comp_hc_gate, "_is_sm121", lambda _d: False)
    monkeypatch.setattr(comp_collectives, "row_shard_surfaces", lambda _r: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    with pytest.raises(ValueError, match=r"SM120 row-sharded prefill requires even moe_active_experts.*got 5"):
        mod.PreparedDecoder(
            fake_weights, fake_odd_scratch,
            SimpleNamespace(tokens=4096, rows=1, mode="prefill"),
            None, None, None, fake_arena, None, None, None,
            session=None, name="odd-row-shard", runtime=fake_runtime,
            moe_active_experts=5, moe_topk_norm="token_alpha",
        )

    # 3. Single-row-tail + ordinary PreparedQwenMoe forwarding (4-layer synthetic geometry so last_index == 3 % 4 == 3).
    small_g = replace(g, num_hidden_layers=4)
    scratch = mod.DecoderScratch.allocate(4, "cpu", sample_rows=1, geometry=small_g, moe_active_experts=16)

    seen_moe_kwargs = []

    class _StopAfterLayers(Exception):
        pass

    class FakeObj:
        def __init__(self, *args, **kwargs):
            self.plan = None
            self.weight = None
            self.gate = SimpleNamespace(outputs_mxfp8=False)
            self.norm_gain = None
            self.eps = 1e-6

        def prepare(self, *args, **kwargs):
            return self

        def prepare_combine_norm(self, *args, **kwargs):
            pass

        def prepare_embed_init(self):
            return False

    class StopOnPLE:
        def __init__(self, *args, **kwargs):
            raise _StopAfterLayers

    class FakeMoe:
        def __init__(self, *args, **kwargs):
            seen_moe_kwargs.append(
                (kwargs["name"], args[0].shape[0], kwargs.get("active_experts"), kwargs.get("topk_norm"))
            )
            self.concurrent_shared = None
            self.experts = SimpleNamespace(reduces_into_shared=False)
            self.output = scratch.hidden

    monkeypatch.setattr(comp_embedding, "PreparedEmbedding", FakeObj)
    monkeypatch.setattr(comp_linear, "UnquantizedProjection", FakeObj)
    monkeypatch.setattr(comp_gdn, "PreparedGDN", FakeObj)
    monkeypatch.setattr(qwen_attn, "PreparedAttention", FakeObj)
    monkeypatch.setattr(qwen_hc, "PreparedHyperconnection", FakeObj)
    monkeypatch.setattr(qwen_ple, "PreparedPLE", StopOnPLE)
    monkeypatch.setattr(qwen_moe, "PreparedQwenMoe", FakeMoe)

    def _tree_layer(idx):
        return SimpleNamespace(
            attn_hyper_connection=SimpleNamespace(
                input_mix_weight_down=SimpleNamespace(weight=torch.empty((small_g.hc_lowrank, small_g.hidden_size)))
            ),
            mlp_hyper_connection=SimpleNamespace(),
            linear_attn=SimpleNamespace(),
            self_attn=SimpleNamespace(),
            ple=SimpleNamespace(
                key_proj=SimpleNamespace(weight=None),
                value_proj=SimpleNamespace(weight=None),
            ),
            mlp=SimpleNamespace(),
        )

    def _weight_layer():
        return SimpleNamespace(
            attention=SimpleNamespace(),
            moe=SimpleNamespace(
                shared_replicated=None,
                experts_a4_prefill=False,
                experts=SimpleNamespace(),
                shared=SimpleNamespace(gate_up=None),
            ),
        )

    weights = SimpleNamespace(
        geometry=small_g,
        shard=TensorParallelShard(0, 1),
        tree=SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(
                    embed_tokens=SimpleNamespace(weight=torch.empty((small_g.vocab_size, small_g.hidden_size))),
                    layers=tuple(_tree_layer(i) for i in range(4)),
                    hyper_connection_mixer=SimpleNamespace(),
                    norm=SimpleNamespace(),
                )
            ),
            lm_head=SimpleNamespace(weight=torch.empty((small_g.vocab_size, small_g.hidden_size))),
        ),
        layers=tuple(_weight_layer() for _ in range(4)),
        steering=None,
        packed_head=None,
    )

    state = qwen_state.PreparedDecoderState.__new__(qwen_state.PreparedDecoderState)
    state.tokens = 4
    state.rows = 1
    state.mode = "prefill"
    state.maintain_draft_state = False
    state.inputs = SimpleNamespace(
        token_ids=torch.zeros(4, dtype=torch.int64),
        row_slot_ids=torch.zeros(1, dtype=torch.int32),
        row_generations=torch.zeros(1, dtype=torch.int64),
        live_rows=torch.ones(1, dtype=torch.int32),
        sample_enabled=torch.ones(1, dtype=torch.int32),
    )
    state.requests = SimpleNamespace(capacity=1)
    state.pool = SimpleNamespace(
        gdn={i: SimpleNamespace() for i in (0, 1, 2)},
        ple_convolution=None,
        layout=SimpleNamespace(speculative_tokens=7),
    )
    state.gdn = SimpleNamespace(num_tokens=torch.tensor([4], dtype=torch.int32))
    state.qsa = SimpleNamespace()
    state.ple = SimpleNamespace(token_ids=torch.zeros(4, dtype=torch.int64))
    state.gdn_partitions = None

    with pytest.raises(_StopAfterLayers):
        mod.PreparedDecoder(
            weights, scratch, state, {3: SimpleNamespace()}, SimpleNamespace(), SimpleNamespace(),
            ScratchArena("cpu", overlap=False), SimpleNamespace(), SimpleNamespace(), SimpleNamespace(),
            session=SimpleNamespace(prepare=lambda _b: None), name="dec",
            moe_active_experts=16, moe_topk_norm="token_alpha",
        )
    # Layers 0..2 run on full 4 tokens; layer 3 uses the single-row-tail branch (1 token); ALL get active_experts=16.
    assert seen_moe_kwargs == [
        ("dec.layer0.moe", 4, 16, "token_alpha"),
        ("dec.layer1.moe", 4, 16, "token_alpha"),
        ("dec.layer2.moe", 4, 16, "token_alpha"),
        ("dec.layer3.moe", 1, 16, "token_alpha"),
    ]


def test_speculative_dflash_and_mixed_rounds_forward_target_override_only(monkeypatch):
    # 1. PreparedSpeculativeRound forwards moe_override to decoder_factory, while owner.mtp() stays untouched.
    decoder_calls = []
    mtp_calls = []

    class FakeDecoder:
        def __init__(self, *args, **kwargs):
            decoder_calls.append((kwargs.get("moe_active_experts"), kwargs.get("moe_topk_norm")))
            self.final_norm = SimpleNamespace(plan=None)
            self.lm_head = SimpleNamespace(plan=None)

    class FakeMTP:
        def __init__(self, *args, **kwargs):
            mtp_calls.append(kwargs)

    monkeypatch.setattr(qwen_spec, "PreparedVerificationState", lambda *a, **k: SimpleNamespace(
        tokens=2, rows=1, request_ids=torch.zeros(2, dtype=torch.int32),
        gdn_metadata={}, qsa_metadata={},
    ))

    spec_owner = SimpleNamespace(
        verification_width=6,
        residual_width=QWEN38_GEOMETRY.residual_width,
        raw_backup={},
        pool=SimpleNamespace(backing=torch.zeros(1), gdn={}),
        inputs=SimpleNamespace(
            query_lengths=torch.ones(2, dtype=torch.int32),
            row_slot_ids=torch.zeros(2, dtype=torch.int32),
            row_generations=torch.zeros(2, dtype=torch.int64),
            live_rows=torch.ones(1, dtype=torch.int32),
            sample_enabled=torch.ones(2, dtype=torch.int32),
        ),
        requests=SimpleNamespace(capacity=2, vocab_size=16),
        candidates=torch.zeros((2, 8), dtype=torch.int64),
        previous_accepted=torch.ones(2, dtype=torch.int32),
        scratch=SimpleNamespace(rows=lambda t, s: SimpleNamespace(
            logits=torch.zeros((s, 16)), sample_hidden=torch.zeros((s, 4))
        )),
        verification_residual=torch.zeros((16, QWEN38_GEOMETRY.residual_width), dtype=torch.bfloat16),
        weights=SimpleNamespace(shard=TensorParallelShard(0, 1)),
        context=4096,
        qsa_gather_runtime=None,
        moe_active_experts=16,
        moe_topk_norm="none",
        cache={12: SimpleNamespace()},
        rotary=SimpleNamespace(),
        table=SimpleNamespace(),
        workspaces=None,
        completion=SimpleNamespace(),
        frame=SimpleNamespace(),
        sequence=SimpleNamespace(),
        session=SimpleNamespace(),
        max_cache_pages=64,
        gdn_records=None,
        collectives={"vocabulary_runtime": None, "coordinator": None},
        decoders=[],
        sampling_workspace=None,
        draft_metadata=lambda b, r: SimpleNamespace(tokens=b, rows=r, token_ids=None, hidden=None, qsa=None, output_indices=None),
        mtp=lambda meta, name, **kw: FakeMTP(**kw),
    )
    qwen_spec.PreparedSpeculativeRound(spec_owner, batch=1, width=2, name="round", decoder_factory=FakeDecoder)
    assert decoder_calls == [(16, "none")]
    # Both draft and absorb MTP instances are created without moe_active_experts/moe_topk_norm overrides.
    assert len(mtp_calls) == 2
    assert all("moe_active_experts" not in call and "moe_topk_norm" not in call for call in mtp_calls)

    # 2. DFlash2 PreparedTarget forwards moe_override to PreparedDecoder.
    dflash_calls = []

    class FakeDFlashDecoder:
        def __init__(self, *args, **kwargs):
            dflash_calls.append((kwargs.get("moe_active_experts"), kwargs.get("moe_topk_norm")))
            self.auxiliary = SimpleNamespace()
            self.local_logits = None
            self.scratch = SimpleNamespace(logits=torch.zeros((2, 4)), sample_hidden=torch.zeros((2, 4)))

        def capture_context(self, *args, **kwargs):
            pass

    monkeypatch.setattr(qwen_dflash, "PreparedDecoder", FakeDFlashDecoder)
    monkeypatch.setattr(qwen_dflash, "PreparedTargetState", lambda *a, **k: SimpleNamespace(tokens=2, rows=1, gdn=None))
    dflash_owner = SimpleNamespace(
        target_weights=SimpleNamespace(shard=TensorParallelShard(0, 1), geometry=QWEN38_GEOMETRY),
        weights=SimpleNamespace(config=SimpleNamespace(draft=SimpleNamespace())),
        cache={},
        rotary=SimpleNamespace(),
        table=SimpleNamespace(),
        completion=SimpleNamespace(),
        frame=SimpleNamespace(),
        sequence=SimpleNamespace(),
        max_cache_pages=64,
        records=None,
        examples=None,
        context=4096,
        qsa_gather_runtime=None,
        decoders=[],
        moe_active_experts=4,
        moe_topk_norm="token_alpha",
    )
    qwen_dflash.PreparedTarget(
        dflash_owner,
        SimpleNamespace(rows=lambda *a: SimpleNamespace()),
        SimpleNamespace(max_query_tokens=1, lengths=torch.ones(1, dtype=torch.int32)),
        session=SimpleNamespace(),
        name="dflash.target",
        workspace=None,
        mode="verify",
    )
    assert dflash_calls == [(4, "token_alpha")]

    # 3. Mixed round (enabled=False / --no-mtp branch) forwards moe_override to PreparedDecoder.
    mixed_calls = []

    class FakeMixedDecoder:
        def __init__(self, *args, **kwargs):
            mixed_calls.append(
                (kwargs.get("moe_active_experts"), kwargs.get("moe_topk_norm"), kwargs.get("embedding_injection"))
            )
            self.scratch = SimpleNamespace(logits=torch.zeros((4, 8)))

    monkeypatch.setattr(qwen_mixed, "role_inputs", lambda *a, **k: SimpleNamespace(
        row_slot_ids=torch.zeros(4, dtype=torch.int32),
        row_generations=torch.zeros(4, dtype=torch.int64),
        live_rows=torch.ones(1, dtype=torch.int32),
        sample_enabled=torch.ones(4, dtype=torch.int32),
    ))
    monkeypatch.setattr(qwen_mixed, "MixedPacking", lambda *a, **k: SimpleNamespace(tokens=10))
    monkeypatch.setattr(qwen_mixed, "PreparedDecoderState", lambda *a, **k: SimpleNamespace(tokens=2, rows=2))
    monkeypatch.setattr(qwen_mixed, "PreparedMixedState", lambda *a, **k: SimpleNamespace(tokens=10, rows=2))
    monkeypatch.setattr(qwen_mixed, "MixedEmbeddingInjection", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(qwen_mixed, "PreparedDecoder", FakeMixedDecoder)
    monkeypatch.setattr(qwen_mixed, "PreparedSampling", lambda *a, **k: SimpleNamespace(prepare=lambda: None))
    monkeypatch.setattr(
        "hyperflare_recipes.components.collectives.prepare_sampling_broadcast",
        lambda *a, **k: None,
    )
    mixed_owner = SimpleNamespace(
        inputs=SimpleNamespace(),
        requests=SimpleNamespace(capacity=2),
        pool=SimpleNamespace(),
        completion=SimpleNamespace(private=lambda: SimpleNamespace()),
        weights=SimpleNamespace(),
        scratch=SimpleNamespace(rows=lambda t, s: SimpleNamespace(
            embedding=torch.zeros((t, 8)), logits=torch.zeros((s, 8))
        )),
        cache={},
        rotary=SimpleNamespace(),
        table=SimpleNamespace(),
        workspaces=None,
        frame=SimpleNamespace(),
        sequence=SimpleNamespace(),
        session=SimpleNamespace(),
        max_cache_pages=64,
        sampling_workspace=None,
        collectives={"vocabulary_runtime": None, "coordinator": None},
        moe_active_experts=16,
        moe_topk_norm="token_alpha",
    )
    mixed_scratch = SimpleNamespace(
        prompt_residual=torch.zeros((16, 8)),
        decode_residual=torch.zeros((16, 8)),
        prompt_gdn=SimpleNamespace(output=torch.zeros((16, 8))),
    )
    qwen_mixed.PreparedMixedRound(
        mixed_owner,
        batch=2,
        width=1,
        prefill=8,
        name="mixed",
        scratch=mixed_scratch,
        features=None,
        enabled=False,
    )
    assert mixed_calls == [(16, "token_alpha", None)]


def test_route_record_geometry_rejects_odd_top_k():
    for even_k in (2, 4, 8, 10, 16, 20):
        RouteRecord._validate_geometry(8, even_k)
    for odd_k in (1, 3, 5, 7, 9, 11):
        with pytest.raises(ValueError, match="16-byte"):
            RouteRecord._validate_geometry(8, odd_k)


_ROW_SHARD_PROBE_STATES: dict[int, dict[str, object]] = {}


@torch.library.custom_op("test_qwen38_row_shard::start", mutates_args=("out",))
def _test_row_shard_start(src: torch.Tensor, out: torch.Tensor, deps: list[torch.Tensor], handle: int) -> None:
    state = _ROW_SHARD_PROBE_STATES[handle]
    state["start_contiguous"] = src.is_contiguous()
    state["start_stride"] = tuple(src.stride())
    state["start_ptr"] = src.data_ptr()
    state["start_nbytes"] = src.numel() * src.element_size()
    state["start_snap"] = src.view(torch.uint16).clone()
    state["start_ref"] = src


@_test_row_shard_start.register_fake
def _fake_test_row_shard_start(src, out, deps, handle):
    pass


@torch.library.custom_op("test_qwen38_row_shard::mid_poison", mutates_args=("mid",))
def _test_row_shard_mid_poison(inp: torch.Tensor, mid: torch.Tensor, handle: int) -> None:
    state = _ROW_SHARD_PROBE_STATES[handle]
    # Poison overlapped main-stream scratch with BF16 NaN bit patterns (0x7FC0).
    mid.view(torch.uint16).fill_(0x7FC0)
    state["mid_ptr"] = mid.data_ptr()
    state["mid_nbytes"] = mid.numel() * mid.element_size()


@_test_row_shard_mid_poison.register_fake
def _fake_test_row_shard_mid_poison(inp, mid, handle):
    pass


@torch.library.custom_op("test_qwen38_row_shard::mid_consume", mutates_args=("out",))
def _test_row_shard_mid_consume(mid: torch.Tensor, out: torch.Tensor) -> None:
    out.zero_()


@_test_row_shard_mid_consume.register_fake
def _fake_test_row_shard_mid_consume(mid, out):
    pass


@torch.library.custom_op("test_qwen38_row_shard::join", mutates_args=("out",))
def _test_row_shard_join(
    src: torch.Tensor,
    out: torch.Tensor,
    deps: list[torch.Tensor],
    dep: torch.Tensor,
    handle: int,
) -> None:
    state = _ROW_SHARD_PROBE_STATES[handle]
    start_ref = state["start_ref"]
    state["join_ptr"] = src.data_ptr()
    state["corrupted_before_join"] = not torch.equal(start_ref.view(torch.uint16), state["start_snap"])
    st = start_ref.shape[0]
    out[:st].copy_(start_ref)
    out[st:].copy_(start_ref)


@_test_row_shard_join.register_fake
def _fake_test_row_shard_join(src, out, deps, dep, handle):
    pass


def test_ffn_pack_cols_128b_alignment_and_roundtrip():
    # Default trained top-k widths stay bit-identical to pre-existing row-sharded shapes.
    assert qwen_decoder._ffn_pack_cols(QWEN38_GEOMETRY.hidden_size, QWEN38_GEOMETRY.num_experts_per_tok) == 2624
    assert qwen_decoder._ffn_pack_cols(QWEN4_35B_GEOMETRY.hidden_size, QWEN4_35B_GEOMETRY.num_experts_per_tok) == 2112
    assert qwen_decoder._ffn_pack_cols(QWEN38_GEOMETRY.hidden_size, 20) == 2688
    assert qwen_decoder._ffn_pack_cols(QWEN38_GEOMETRY.hidden_size, 32) == 2752
    assert qwen_decoder._ffn_pack_cols(QWEN4_35B_GEOMETRY.hidden_size, 20) == 2176
    assert qwen_decoder._ffn_pack_cols(QWEN4_35B_GEOMETRY.hidden_size, 32) == 2240

    for geometry in (QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY):
        hidden = geometry.hidden_size
        for top_k in range(2, B12X_SM120_MAX_ACTIVE_EXPERTS + 1, 2):
            cols = qwen_decoder._ffn_pack_cols(hidden, top_k)
            assert cols % 64 == 0, f"cols={cols} for H={hidden}, r={top_k} is not 128B (64-BF16) aligned"
            assert cols >= hidden + 4 * top_k + 1

            st = 8
            gen = torch.Generator().manual_seed(1000 + hidden + top_k)
            mixed = torch.randn((st, hidden), generator=gen, dtype=torch.bfloat16)
            ids = torch.randint(0, geometry.num_experts, (st, top_k), generator=gen, dtype=torch.int32)
            weights = torch.rand((st, top_k), generator=gen, dtype=torch.float32)
            gate = torch.randn((st, 1), generator=gen, dtype=torch.bfloat16)

            unpacked = {}
            stub_moe = SimpleNamespace(
                hidden_size=hidden,
                top_k=top_k,
                route_shard_runtime=lambda _x, i=ids, w=weights, g=gate: (i, w, g),
                run_gathered_runtime=lambda m, i, w, g: unpacked.update(m=m, i=i, w=w, g=g) or m,
            )
            packed = qwen_decoder.PreparedDecoder._prepare_ffn_shard(stub_moe, mixed)
            assert packed.shape == (st, cols)
            assert packed.is_contiguous()
            qwen_decoder.PreparedDecoder._run_ffn_gathered(stub_moe, packed)
            assert torch.equal(unpacked["m"], mixed)
            assert torch.equal(unpacked["i"], ids)
            assert torch.equal(unpacked["w"], weights)
            assert torch.equal(unpacked["g"], gate)


@pytest.mark.parametrize(
    "geometry,top_k,calibrate",
    [
        (QWEN38_GEOMETRY, 6, True),
        (QWEN38_GEOMETRY, 10, False),
        (QWEN38_GEOMETRY, 20, False),
        (QWEN38_GEOMETRY, 20, True),
        (QWEN38_GEOMETRY, 32, True),
        (QWEN4_35B_GEOMETRY, 8, False),
        (QWEN4_35B_GEOMETRY, 20, True),
    ],
    ids=["qwen38-r6-alpha", "qwen38-r10", "qwen38-r20-none", "qwen38-r20-alpha", "qwen38-r32-alpha", "qwen4-r8", "qwen4-r20-alpha"],
)
def test_prepare_ffn_shard_inductor_padding_keeps_single_send_allocation(geometry, top_k, calibrate):
    """Inductor comprehensive padding + combined memory planning must not split or reuse the gather send buffer."""
    from ignition.preparation.compilation import ForwardTracer, _INVOCATIONS, _lower_storage

    st, half = 1024, 2048
    hidden = geometry.hidden_size
    pack_cols = qwen_decoder._ffn_pack_cols(hidden, top_k)
    route_top_k = max(top_k, geometry.num_experts_per_tok) if calibrate else top_k
    gen = torch.Generator().manual_seed(7000 + hidden + top_k + int(calibrate))
    mixed_in = torch.randn((st, hidden), generator=gen, dtype=torch.bfloat16)
    logits_in = torch.randn((st, geometry.num_experts), generator=gen, dtype=torch.bfloat16)
    topv, topi = torch.topk(logits_in.float(), k=route_top_k, dim=-1, sorted=True)
    raw_ids = topi.to(torch.int32).contiguous()
    raw_weights = torch.softmax(topv, dim=-1).to(torch.float32).contiguous()
    gate_in = torch.randn((st, 1), generator=gen, dtype=torch.bfloat16)
    proj_in = torch.randn((st, hidden), generator=gen, dtype=torch.bfloat16)

    out_mixed = torch.empty((half, hidden), dtype=torch.bfloat16)
    out_ids = torch.empty((half, top_k), dtype=torch.int32)
    out_wts = torch.empty((half, top_k), dtype=torch.float32)
    out_gate = torch.empty((half, 1), dtype=torch.bfloat16)

    def _route_shard(_src):
        ids = raw_ids[:, :top_k].contiguous() if route_top_k != top_k else raw_ids
        weights = (
            calibrate_route_weights(
                raw_weights,
                trained_top_k=geometry.num_experts_per_tok,
                active_experts=top_k,
            )
            if calibrate
            else raw_weights
        )
        return ids, weights, gate_in

    def _run_gathered(m, i, w, g):
        out_mixed.copy_(m)
        out_ids.copy_(i)
        out_wts.copy_(w)
        out_gate.copy_(g)
        return m

    stub_moe = SimpleNamespace(
        hidden_size=hidden,
        top_k=top_k,
        route_shard_runtime=_route_shard,
        run_gathered_runtime=_run_gathered,
    )

    handle = hash((hidden, top_k, calibrate)) & 0x7FFFFFFF
    _ROW_SHARD_PROBE_STATES[handle] = {}

    def fn():
        ffn_send = qwen_decoder.PreparedDecoder._prepare_ffn_shard(stub_moe, mixed_in)
        send = ffn_send.clone()
        gathered = torch.empty_strided((half, pack_cols), (pack_cols, 1), dtype=torch.bfloat16)
        _test_row_shard_start(send, gathered, [proj_in, ffn_send], handle)
        # Overlapped main-stream temporary dies before join (mirrors Step 4 half-B GDN/QSA).
        mid = torch.empty((st, hidden), dtype=torch.bfloat16)
        _test_row_shard_mid_poison(proj_in, mid, handle)
        tmp_out = torch.empty((half, hidden), dtype=torch.bfloat16)
        _test_row_shard_mid_consume(mid, tmp_out)
        _test_row_shard_join(send, gathered, [proj_in, ffn_send], tmp_out, handle)
        return qwen_decoder.PreparedDecoder._run_ffn_gathered(stub_moe, gathered)

    try:
        tracer = ForwardTracer()
        module = tracer(fn)
        calls = _lower_storage(module)
        with torch._inductor.config.patch({
            "comprehensive_padding": True,
            "disable_padding_cpu": False,
            "memory_planning": True,
            "memory_pool": "combined",
        }):
            compiled = torch.compile(module, backend="inductor")
            token = _INVOCATIONS.set(calls)
            try:
                compiled()
            finally:
                _INVOCATIONS.reset(token)

        state = _ROW_SHARD_PROBE_STATES[handle]
        assert state["start_contiguous"] is True
        assert state["start_stride"] == (pack_cols, 1)
        assert state["start_ptr"] == state["join_ptr"]
        assert state["corrupted_before_join"] is False
        overlaps = (
            state["start_ptr"] < state["mid_ptr"] + state["mid_nbytes"]
            and state["mid_ptr"] < state["start_ptr"] + state["start_nbytes"]
        )
        assert not overlaps
        expected_weights = (
            calibrate_route_weights(
                raw_weights,
                trained_top_k=geometry.num_experts_per_tok,
                active_experts=top_k,
            )
            if calibrate
            else raw_weights
        )
        assert torch.equal(out_mixed[:st], mixed_in)
        assert torch.equal(out_ids[:st], raw_ids[:, :top_k])
        torch.testing.assert_close(out_wts[:st], expected_weights, atol=1e-6, rtol=1e-6)
        assert torch.equal(out_gate[:st], gate_in)
    finally:
        _ROW_SHARD_PROBE_STATES.pop(handle, None)
