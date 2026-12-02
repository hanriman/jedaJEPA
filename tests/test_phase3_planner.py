"""Phase 3 elastic hierarchical planner, exact-integer handoff, and async trigger tests."""

from __future__ import annotations

import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from hierarchical_solver import (
    HierarchicalSolver,
    LevelCostModel,
    build_elastic_schedule_pool,
)
from hjepa_utils import create_world_model
from stable_worldmodel.policy import HierarchicalPlanConfig, PlanConfig
from stable_worldmodel.solver.gd import GradientSolver
from surprise_calibration import (
    calibrate_surprise_stats,
    load_surprise_stats,
    save_surprise_stats,
)
from test_phase2_jedajepa import _make_tiny_jedajepa_cfg


def _build_populated_elastic_model(num_levels: int = 2, d2_min: int = 2, d2_max: int = 4):
    torch.manual_seed(42)
    cfg = _make_tiny_jedajepa_cfg(
        num_levels=num_levels, d2_min=d2_min, d2_max=d2_max, eta_target=0.0
    )
    model, _ = create_world_model(cfg)
    model.train()
    # Run several forward passes so every per-(level, delta_t) ring buffer is populated.
    T1 = 13 if num_levels == 2 else 25
    for step in range(4):
        batch = {
            "pixels_level1": torch.randn(4, T1, 3, 28, 28),
            "action_level1": torch.randn(4, T1, 10),
            "valid_len": torch.full((4,), T1, dtype=torch.long),
        }
        model.encode_hierarchical(batch, global_step=step)
    model.eval()
    return model


def _build_test_solver(
    model,
    *,
    beta1: float = 0.2,
    kappa: float = 2.0,
    horizon_one_space: str = "lower",
    n_steps: int = 4,
    num_samples_l1: int = 8,
    num_samples_upper: int = 16,
):
    level_models = [model.get_level(l) for l in range(1, model.num_levels + 1)]
    level_solvers = {}
    for lvl, lm in enumerate(level_models, start=1):
        adapted = LevelCostModel(model=lm, upper_models=level_models[lvl:])
        level_solvers[lvl] = GradientSolver(
            model=adapted,
            n_steps=n_steps,
            min_its=2,
            batch_size=1,
            var_scale=1.0,
            num_samples=num_samples_l1 if lvl == 1 else num_samples_upper,
            action_noise=0.0 if lvl == 1 else 0.01,
            device="cpu",
            seed=42,
            optimizer_cls=torch.optim.AdamW,
            optimizer_kwargs={"lr": 0.05},
        )

    plan_levels = [
        PlanConfig(
            horizon=4,
            receding_horizon=1,
            action_block=5,
            cost_last_n=2,
            action_cost_weight=beta1,
        )
    ]
    for lvl in range(2, model.num_levels + 1):
        plan_levels.append(
            PlanConfig(
                horizon=4,
                receding_horizon=1,
                action_block=1,
                action_dim=4,
                cost_last_n=1,
                action_cost_weight=beta1 if lvl < model.num_levels else 0.0,
                horizon_one_goal_cost_space=horizon_one_space,
            )
        )
    hp_cfg = HierarchicalPlanConfig(receding_horizon=1, levels=tuple(plan_levels))

    solver = HierarchicalSolver(
        level_solvers=level_solvers,
        level_models=level_models,
        elastic_plan_cfg={
            "enabled": True,
            "kappa": kappa,
            "mu_u2": 1.0,
            "sigma_u2": 0.5,
            "surprise_mode": "slow",
        },
    )
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1, 2), dtype=np.float32)
    solver.configure(action_space=action_space, n_envs=1, config=hp_cfg)
    return solver


def _make_plan_info(img_size: int = 28):
    return {
        "pixels": torch.randn(1, 1, 3, img_size, img_size),
        "goal": torch.randn(1, 1, 3, img_size, img_size),
    }


@pytest.mark.parametrize("beta1", [0.0, 0.2])
@pytest.mark.parametrize("num_levels", [2, 3])
def test_exact_integer_handoff_and_suffix_replanning(beta1: float, num_levels: int):
    model = _build_populated_elastic_model(num_levels=num_levels)
    # Use kappa = +inf so mid-chunk steps strictly hold the upper subgoal and exercise
    # suffix replanning at every e = 1 .. delta0 - 1 with prefix-locked actions!
    solver = _build_test_solver(model, beta1=beta1, kappa=float("inf"))

    info = _make_plan_info()
    res0 = solver.solve(info, steps_taken=0, eval_budget=90)
    assert res0["upper_replanned"] is True
    delta0 = res0["selected_deltas"][2]
    assert 2 <= delta0 <= 4
    assert res0["l1_horizon"] == delta0
    assert res0["actions"].shape == (1, delta0, 10)  # action_block=5 * dim=2 = 10

    # Verify telemetry was recorded with hit_max_iters and estimated_tflops.
    assert len(solver.level_solvers[1].solve_records) == 1
    assert "hit_max_iters" in solver.level_solvers[1].solve_records[-1]
    assert "estimated_tflops" in solver.level_solvers[1].solve_records[-1]
    assert len(solver.level_solvers[2].solve_records) == 1

    # Mid-chunk suffix replans at e = 1 .. delta0 - 1: upper levels MUST NOT run,
    # and Level 1 MUST solve exact suffix horizon delta0 - e!
    upper_calls_before = len(solver.level_solvers[2].solve_records)
    for e in range(1, delta0):
        res_e = solver.solve(_make_plan_info(), steps_taken=e * 5, eval_budget=90)
        assert res_e["upper_replanned"] is False
        assert res_e["replan_reason"] == "hold"
        assert res_e["l1_horizon"] == delta0 - e
        assert res_e["actions"].shape == (1, delta0 - e, 10)
        assert len(solver.level_solvers[2].solve_records) == upper_calls_before

    # At e == delta0, scheduled chunk completion MUST trigger a full top-down replan!
    res_next = solver.solve(_make_plan_info(), steps_taken=delta0 * 5, eval_budget=90)
    assert res_next["upper_replanned"] is True
    assert res_next["replan_reason"] == "scheduled"
    assert len(solver.level_solvers[2].solve_records) == upper_calls_before + 1


def test_budget_decay_and_level_skipping():
    # Pool unit checks across every remaining budget 1..16.
    assert build_elastic_schedule_pool(
        num_samples=16, base_horizon=4, delta_min=2, delta_max=4, remaining_budget=1
    ) is None

    for rem in range(2, 17):
        pool = build_elastic_schedule_pool(
            num_samples=16, base_horizon=4, delta_min=2, delta_max=4, remaining_budget=rem
        )
        assert pool is not None
        delta_sched, sched_len = pool
        assert delta_sched.shape[0] == 16
        assert sched_len.shape == (16,)
        for s in range(16):
            h_m = int(sched_len[s].item())
            assert h_m >= 1
            cum = int(delta_sched[s, :h_m].sum().item())
            assert cum <= rem, f"Schedule {delta_sched[s, :h_m]} exceeds remaining budget {rem}"

    # End-of-episode level skip inside HierarchicalSolver (both 'lower' and 'upper' rules).
    model = _build_populated_elastic_model(num_levels=2)
    for space_rule in ("lower", "upper"):
        solver = _build_test_solver(model, beta1=0.2, kappa=2.0, horizon_one_space=space_rule)
        # Only 5 env steps left -> rem_l1_blocks = 1 < delta_min=2 -> Level 2 MUST skip!
        res = solver.solve(_make_plan_info(), steps_taken=85, eval_budget=90)
        assert 2 in res["skipped_levels"]
        assert res["l1_horizon"] == 1
        assert res["actions"].shape == (1, 1, 10)
        assert len(solver.level_solvers[2].solve_records) == 0


def test_async_replan_triggers_neg_inf_pos_inf_and_finite_spike():
    model = _build_populated_elastic_model(num_levels=2)

    # 1) kappa = -inf forces every-step top-down replanning even with 0 surprise.
    solver_always = _build_test_solver(model, beta1=0.0, kappa=float("-inf"))
    for step in range(4):
        info = _make_plan_info()
        info["injected_surprise"] = 0.0
        res = solver_always.solve(info, steps_taken=step * 5, eval_budget=90)
        assert res["upper_replanned"] is True
    assert len(solver_always.level_solvers[2].solve_records) == 4

    # 2) kappa = +inf ignores huge surprise spikes and replans strictly at e == delta0.
    solver_sched = _build_test_solver(model, beta1=0.0, kappa=float("inf"))
    res0 = solver_sched.solve(_make_plan_info(), steps_taken=0, eval_budget=90)
    delta0 = res0["selected_deltas"][2]
    info_huge = _make_plan_info()
    info_huge["injected_surprise"] = 1e6
    res1 = solver_sched.solve(info_huge, steps_taken=5, eval_budget=90)
    assert res1["upper_replanned"] is False
    assert res1["replan_reason"] == "hold"

    # 3) Finite kappa = 2.0 (mu=1.0, sigma=0.5 -> threshold=2.0):
    #    holds when surprise <= 2.0, immediately triggers when surprise > 2.0!
    solver_fin = _build_test_solver(model, beta1=0.2, kappa=2.0)
    # Force delta0 >= 3 or test step 1 (since delta0 >= 2, step 1 is always e=1 < delta0).
    res0 = solver_fin.solve(_make_plan_info(), steps_taken=0, eval_budget=90)
    assert res0["selected_deltas"][2] >= 2

    info_calm = _make_plan_info()
    info_calm["injected_surprise"] = 1.5  # <= 2.0 -> hold
    res_calm = solver_fin.solve(info_calm, steps_taken=5, eval_budget=90)
    assert res_calm["upper_replanned"] is False
    assert res_calm["replan_reason"] == "hold"

    # Re-test fresh episode with an immediate spike at step 1 (e=1 < delta0).
    solver_fin.reset()
    res0b = solver_fin.solve(_make_plan_info(), steps_taken=0, eval_budget=90)
    assert res0b["selected_deltas"][2] >= 2
    info_spike = _make_plan_info()
    info_spike["injected_surprise"] = 2.5  # > 2.0 -> immediate surprise trigger!
    res_spike = solver_fin.solve(info_spike, steps_taken=5, eval_budget=90)
    assert res_spike["upper_replanned"] is True
    assert res_spike["replan_reason"] == "surprise"


def test_offline_surprise_calibration_and_roundtrip(tmp_path: Path):
    model = _build_populated_elastic_model(num_levels=2)
    val_batches = [
        {
            "pixels_level1": torch.randint(0, 255, (4, 13, 3, 28, 28), dtype=torch.uint8),
            "action_level1": torch.randn(4, 13, 10),
            "valid_len": torch.tensor([6, 9, 13, 13], dtype=torch.long),
        }
        for _ in range(2)
    ]
    stats = calibrate_surprise_stats(model, val_batches, device="cpu")
    assert stats["count"] == 2 * ((6 - 1) + (9 - 1) + (13 - 1) + (13 - 1))
    assert math.isfinite(stats["mu_u2"]) and stats["mu_u2"] >= 0.0
    assert math.isfinite(stats["sigma_u2"]) and stats["sigma_u2"] > 0.0

    saved_path = save_surprise_stats(stats, tmp_path)
    loaded = load_surprise_stats(saved_path)
    assert abs(loaded["mu_u2"] - stats["mu_u2"]) < 1e-8
    assert abs(loaded["sigma_u2"] - stats["sigma_u2"]) < 1e-8
