
"""Hierarchical planner: one gradient solver per level of a hierarchical world model, planned top-down."""

import math
from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import hydra
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from stable_worldmodel.solver.solver import (
    num_planning_calls,
    planning_call_index,
    decreasing_horizon_schedule,
)


def build_elastic_schedule_pool(
    *,
    num_samples: int,
    base_horizon: int,
    delta_min: int,
    delta_max: int,
    remaining_budget: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Build the M=8 canonical elastic duration-schedule pool partitioned evenly
    across `num_samples` candidates, with budget-aware prefix truncation.

    Returns (delta_schedule (S, H_max), schedule_len (S,)) or None if
    `remaining_budget < delta_min` (signaling level skip).
    """
    delta_min = int(delta_min)
    delta_max = int(delta_max)
    remaining_budget = int(remaining_budget)
    base_horizon = max(1, int(base_horizon))
    num_samples = max(1, int(num_samples))

    if remaining_budget < delta_min:
        return None

    if delta_min == 1:
        templates = [
            [1, 1, 1, 1],
            [2, 2, 2, 2],
            [4, 4, 4, 4],
            [1, 1, 4, 4],
            [1, 2, 4, 4],
            [4, 4, 1, 1],
            [4, 2, 1, 1],
            [2, 1, 3, 4],
        ]
    else:
        templates = [
            [2, 2, 2, 2],
            [3, 3, 3, 3],
            [4, 4, 4, 4],
            [2, 2, 4, 4],
            [2, 3, 4, 4],
            [4, 4, 2, 2],
            [4, 3, 2, 2],
            [3, 2, 3, 4],
        ]

    # Clamp to [delta_min, delta_max] and adapt length to base_horizon.
    adapted_schedules: list[list[int]] = []
    truncated_lens: list[int] = []
    for tmpl in templates:
        clamped = [max(delta_min, min(delta_max, d)) for d in tmpl]
        if base_horizon <= len(clamped):
            sched = clamped[:base_horizon]
        else:
            # Stretch smoothly while preserving coarse/fine phase structure.
            sched = [
                clamped[min(len(clamped) - 1, (k * len(clamped)) // base_horizon)]
                for k in range(base_horizon)
            ]

        # Budget-aware prefix truncation: longest prefix with sum <= remaining_budget,
        # retaining at least H_m = 1 whenever remaining_budget >= delta_min.
        cum = 0
        h_m = 0
        for d in sched:
            if cum + d <= remaining_budget:
                cum += d
                h_m += 1
            else:
                break
        if h_m == 0:
            sched[0] = max(delta_min, min(delta_max, remaining_budget))
            h_m = 1

        adapted_schedules.append(sched[:h_m])
        truncated_lens.append(h_m)

    h_max = max(truncated_lens)
    pool_deltas = torch.full((len(templates), h_max), delta_min, dtype=torch.long)
    pool_lens = torch.tensor(truncated_lens, dtype=torch.long)
    for m, sched in enumerate(adapted_schedules):
        pool_deltas[m, : len(sched)] = torch.tensor(sched, dtype=torch.long)

    # Partition num_samples evenly across the M=8 schedules (zero extra FLOPs).
    assign = torch.arange(num_samples, dtype=torch.long) % len(templates)
    delta_schedule = pool_deltas[assign]  # (S, h_max)
    schedule_len = pool_lens[assign]      # (S,)
    return delta_schedule, schedule_len


def build_hierarchical_solver(cfg: Any, model: Any) -> "HierarchicalSolver":
    """Build one GradientSolver per level from cfg.solver.solvers.levelN."""
    from omegaconf import OmegaConf

    level_models = [model.get_level(level) for level in range(1, model.num_levels + 1)]
    level_solvers = {}
    for level, level_model in enumerate(level_models, start=1):
        adapted_model = LevelCostModel(
            model=level_model,
            upper_models=level_models[level:],
        )
        level_solvers[level] = hydra.utils.instantiate(
            cfg.solver.solvers[f'level{level}'], model=adapted_model
        )

    elastic_plan_raw = cfg.get("elastic_plan", None) if hasattr(cfg, "get") else None
    if elastic_plan_raw is not None:
        elastic_plan_cfg = (
            OmegaConf.to_container(elastic_plan_raw, resolve=True)
            if OmegaConf.is_config(elastic_plan_raw)
            else dict(elastic_plan_raw)
        )
    else:
        elastic_plan_cfg = {}

    if "enabled" not in elastic_plan_cfg:
        elastic_plan_cfg["enabled"] = bool(getattr(model, "elastic_enabled", False))

    return HierarchicalSolver(
        level_solvers=level_solvers,
        level_models=level_models,
        elastic_plan_cfg=elastic_plan_cfg,
    )


class HierarchicalSolver:
    """Hierarchical wrapper that orchestrates one child solver per model level.

    Args:
        level_solvers: Mapping from 1-based level index to initialized solver.
        level_models: Per-level JEPA models of the hierarchical model, level 1 first.
    """

    def __init__(
        self,
        level_solvers: Mapping[int, Any],
        level_models: list[Any],
        elastic_plan_cfg: dict | None = None,
    ) -> None:
        self.level_solvers = dict(level_solvers)
        self.level_models = level_models
        self.elastic_plan_cfg = dict(elastic_plan_cfg) if elastic_plan_cfg is not None else {}
        self.elastic_enabled = bool(self.elastic_plan_cfg.get("enabled", False))

        self._n_envs: int | None = None
        self._action_dim: int | None = None
        self._config: Any = None

        # Offline-calibrated surprise statistics for async replanning (zero test leakage).
        self.mu_u2: float = float(self.elastic_plan_cfg.get("mu_u2", 0.0))
        self.sigma_u2: float = max(float(self.elastic_plan_cfg.get("sigma_u2", 1.0)), 1e-6)
        self.kappa: float = float(self.elastic_plan_cfg.get("kappa", 2.0))
        self.surprise_mode: str = str(self.elastic_plan_cfg.get("surprise_mode", "slow")).lower()

        # Per-episode async replanning state & telemetry.
        self.replan_records: list[dict[str, Any]] = []
        self._reset_async_state()

    def set_surprise_stats(
        self,
        mu_u2: float,
        sigma_u2: float,
        surprise_mode: str | None = None,
    ) -> None:
        self.mu_u2 = float(mu_u2)
        self.sigma_u2 = max(float(sigma_u2), 1e-6)
        if surprise_mode is not None:
            self.surprise_mode = str(surprise_mode).lower()

    def _reset_async_state(self) -> None:
        self._active_delta0: int | None = None
        self._elapsed_e: int = 0
        self._cached_subgoal_z2: torch.Tensor | None = None
        self._cached_subgoal_a2: torch.Tensor | None = None
        self._cached_upper_anchored: bool = False
        self._prefix_l1_actions: list[torch.Tensor] = []
        self._l1_emb_history: list[torch.Tensor] = []
        self._l1_act_history: list[torch.Tensor] = []

    def reset(self) -> None:
        """Reset closed-loop async replanning state between episodes."""
        self._reset_async_state()

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:
        """Configure all child solvers with shared environment settings."""
        self._n_envs = n_envs
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))
        self._reset_async_state()

        for level in sorted(self.level_solvers):
            self.level_solvers[level].configure(
                action_space=action_space,
                n_envs=n_envs,
                config=self._level_plan_config(level),
                level=level,
            )

    @property
    def n_envs(self) -> int:
        """Number of parallel environments."""
        return self._n_envs

    @property
    def action_dim(self) -> int:
        """Flattened action dimension including action_block grouping."""
        return self._action_dim * self._level_plan_config(1).action_block

    @property
    def horizon(self) -> int:
        """Planning horizon in timesteps."""
        return self._level_plan_config(1).horizon

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        """Make solver callable, forwarding to solve()."""
        return self.solve(*args, **kwargs)

    @torch.no_grad()
    def _compute_online_surprise(self, current_z1: torch.Tensor) -> float:
        """Compute online slow-space surprise u_t^(2) = ||E^(2)(z_t^(1)) - E^(2)(z_hat_t^(1))||_2
        from the rolling Level-1 history against the newly observed z_t^(1)."""
        if not self._l1_emb_history or not self._l1_act_history or len(self.level_models) < 2:
            return 0.0

        jepa1 = self.level_models[0]
        jepa2 = self.level_models[1]
        c1 = int(getattr(jepa1, "predictor_history_size", 3))
        z_hist = torch.cat(self._l1_emb_history[-c1:], dim=1)  # (B, <=c1, D1)
        a_hist = torch.cat(self._l1_act_history[-c1:], dim=1)  # (B, <=c1, A1)
        a_emb = jepa1.action_embed(a_hist.to(z_hist.device))
        z_hat = jepa1.predict(z_hist, a_emb)[:, -1:]  # (B, 1, D1)

        if self.surprise_mode == "raw":
            u = (current_z1.float() - z_hat.float()).norm(p=2, dim=-1)
            return float(u.max().item())

        e_true = jepa2.encoder.encode_info({"embed_1": current_z1}, key="embed_1")["embed"]
        e_hat = jepa2.encoder.encode_info({"embed_1": z_hat}, key="embed_1")["embed"]
        u = (e_true.float() - e_hat.float()).norm(p=2, dim=-1)
        return float(u.max().item())

    def _surprise_triggers_replan(self, u_t: float) -> bool:
        if math.isinf(self.kappa):
            return self.kappa < 0.0
        threshold = self.mu_u2 + self.kappa * self.sigma_u2
        return float(u_t) > threshold

    def _solve_elastic(
        self,
        info_dict: dict,
        steps_taken: int,
        eval_budget: int,
    ) -> dict:
        """Elastic hierarchical planning with M=8 parallel schedules, exact-integer
        handoff, budget-aware prefix truncation, and surprise-triggered async replanning."""
        obs_embeddings = self._encode_all_levels(info_dict=info_dict, key='pixels')
        goal_embeddings = self._encode_all_levels(info_dict=info_dict, key='goal')

        if obs_embeddings['embed_1'].size(0) != 1:
            raise ValueError(
                "Elastic async replanning tracks per-episode elapsed chunk steps and "
                "variable integer horizons; it requires num_envs == 1 "
                f"(got {obs_embeddings['embed_1'].size(0)}). Run evaluation with eval.chunk_size=1."
            )
        if self._config is not None and int(getattr(self._config, "receding_horizon", 1)) != 1:
            raise ValueError(
                "Elastic surprise-triggered async replanning executes one Level-1 block per call "
                f"and requires receding_horizon == 1 (got {self._config.receding_horizon})."
            )

        action_block = max(1, int(self._level_plan_config(1).action_block))
        rem_env_steps = max(1, int(eval_budget) - int(steps_taken))
        rem_l1_blocks = max(1, math.ceil(rem_env_steps / action_block))

        if int(steps_taken) == 0:
            self._reset_async_state()

        # Online surprise check when holding an active upper subgoal.
        if "injected_surprise" in info_dict and info_dict["injected_surprise"] is not None:
            online_u = float(info_dict["injected_surprise"])
        elif self._l1_emb_history:
            online_u = self._compute_online_surprise(obs_embeddings['embed_1'])
        else:
            online_u = 0.0

        do_upper_replan = True
        replan_reason = "initial"
        if self._active_delta0 is not None and self._cached_subgoal_z2 is not None:
            self._elapsed_e += 1
            if self._elapsed_e >= self._active_delta0:
                do_upper_replan = True
                replan_reason = "scheduled"
            elif self._surprise_triggers_replan(online_u):
                do_upper_replan = True
                replan_reason = "surprise"
            else:
                do_upper_replan = False
                replan_reason = "hold"

        selected_deltas: dict[int, int] = {}
        skipped_levels: list[int] = []

        if do_upper_replan:
            self._elapsed_e = 0
            self._prefix_l1_actions = []
            subgoal_latents = None
            subgoal_actions = None
            skipped_goal_level = None
            upper_anchored = True
            handed_delta: int | None = None

            highest_level = len(self.level_models)
            for level in range(highest_level, 1, -1):
                level_cfg = self._level_plan_config(level)
                jepa_l = self.level_models[level - 1]
                d_min = int(getattr(jepa_l, "delta_min", None) or getattr(jepa_l, "temporal_stride", 2))
                d_max = int(getattr(jepa_l, "delta_max", None) or max(d_min, 4 if level == 2 else 3))

                # Remaining budget expressed in child (level - 1) units, and horizon cap
                # handed down from level + 1 (measured in *this* level's steps).
                scale = 1
                for lower_lvl in range(2, level):
                    lj = self.level_models[lower_lvl - 1]
                    scale *= int(getattr(lj, "delta_min", None) or getattr(lj, "temporal_stride", 2))
                rem_child_budget = rem_l1_blocks // max(1, scale)
                this_base_horizon = (
                    int(handed_delta) if handed_delta is not None else int(level_cfg.horizon)
                )

                pool = build_elastic_schedule_pool(
                    num_samples=int(self.level_solvers[level].num_samples),
                    base_horizon=this_base_horizon,
                    delta_min=d_min,
                    delta_max=d_max,
                    remaining_budget=rem_child_budget,
                )

                if pool is None:
                    # Remaining budget < delta_min: skip level using H-JEPA's target-space rule.
                    skipped_levels.append(level)
                    skipped_goal_level = (
                        (skipped_goal_level or level)
                        if level_cfg.horizon_one_goal_cost_space == 'upper'
                        else None
                    )
                    subgoal_latents = None
                    subgoal_actions = None
                    handed_delta = None
                    continue

                delta_schedule, schedule_len = pool
                level_info = dict(info_dict)
                level_info['embed_0'] = obs_embeddings[f'embed_{level}']
                level_info['action_cost_weight'] = level_cfg.action_cost_weight
                level_info['delta_schedule'] = delta_schedule
                level_info['schedule_len'] = schedule_len

                if subgoal_latents is None:
                    goal_level = skipped_goal_level or level
                    level_info['goal_embed_0'] = goal_embeddings[f'embed_{goal_level}']
                    level_info['goal_embed_0_level'] = goal_level
                    level_info['goal_embed_0_in_upper_space'] = goal_level > level
                    level_info['dense_upper_goal_projection'] = goal_level > level
                    this_level_anchored = True
                else:
                    level_info['goal_embed_0'] = subgoal_latents
                    level_info['goal_action'] = subgoal_actions
                    level_info['goal_embed_0_in_upper_space'] = True
                    level_info['dense_upper_goal_projection'] = True
                    level_info['target_delta_t'] = int(handed_delta)
                    this_level_anchored = upper_anchored

                result = self.level_solvers[level].solve(
                    info_dict=level_info,
                    planning_horizon=int(delta_schedule.shape[-1]),
                    steps_taken=steps_taken,
                    eval_budget=eval_budget,
                )

                win_sched = result['winning_delta_schedule']  # (B, H_max)
                win_len = result['winning_schedule_len']      # (B,)
                delta0 = int(win_sched[0, 0].item())
                delta0 = max(1, min(delta0, rem_child_budget))
                selected_deltas[level] = delta0

                pred_seq = result['predictions']['predicted_embed_0']  # (B, H_max+1, D)
                next_goal = pred_seq[:, 1:2].clone()
                if int(win_len[0].item()) <= 1 and this_level_anchored:
                    next_goal[:, -1] = goal_embeddings[f'embed_{level}'].squeeze(1)
                    upper_anchored = True
                else:
                    upper_anchored = False

                subgoal_latents = next_goal
                subgoal_actions = result['actions'][:, 0:1].clone()
                handed_delta = delta0
                skipped_goal_level = None

            # Update cached Level-2 subgoal for subsequent async hold checks.
            if subgoal_latents is not None and handed_delta is not None:
                self._active_delta0 = int(handed_delta)
                self._cached_subgoal_z2 = subgoal_latents
                self._cached_subgoal_a2 = subgoal_actions
                self._cached_upper_anchored = upper_anchored
            else:
                self._active_delta0 = None
                self._cached_subgoal_z2 = None
                self._cached_subgoal_a2 = None
                self._cached_upper_anchored = False

            # Solve Level 1
            l1_cfg = self._level_plan_config(1)
            level1_info = dict(info_dict)
            level1_info['embed_0'] = obs_embeddings['embed_1']
            level1_info['action_cost_weight'] = l1_cfg.action_cost_weight

            if self._cached_subgoal_z2 is None:
                goal_level = skipped_goal_level or 1
                level1_info['goal_embed_0'] = goal_embeddings[f'embed_{goal_level}']
                level1_info['goal_embed_0_level'] = goal_level
                level1_info['goal_embed_0_in_upper_space'] = goal_level > 1
                level1_info['dense_upper_goal_projection'] = goal_level > 1
                l1_horizon = max(1, min(int(l1_cfg.horizon), rem_l1_blocks))
            else:
                level1_info['goal_embed_0'] = self._cached_subgoal_z2
                level1_info['goal_action'] = self._cached_subgoal_a2
                level1_info['goal_embed_0_in_upper_space'] = True
                level1_info['dense_upper_goal_projection'] = True
                level1_info['target_delta_t'] = int(self._active_delta0)
                if not self._cached_upper_anchored:
                    # Intermediate moving Level-2 subgoal predicts exact arrival at t + delta0;
                    # score strictly the terminal state so earlier frames aren't penalized or beta_1 halved.
                    level1_info['cost_last_n'] = 1
                l1_horizon = max(1, min(int(self._active_delta0), rem_l1_blocks))
        else:
            # Hold upper subgoal: skip levels L..2 and replan ONLY Level 1 over remaining suffix.
            l1_cfg = self._level_plan_config(1)
            level1_info = dict(info_dict)
            level1_info['embed_0'] = obs_embeddings['embed_1']
            level1_info['action_cost_weight'] = l1_cfg.action_cost_weight
            level1_info['goal_embed_0'] = self._cached_subgoal_z2
            level1_info['goal_action'] = self._cached_subgoal_a2
            level1_info['goal_embed_0_in_upper_space'] = True
            level1_info['dense_upper_goal_projection'] = True
            level1_info['target_delta_t'] = int(self._active_delta0)
            if not self._cached_upper_anchored:
                level1_info['cost_last_n'] = 1
            if self._prefix_l1_actions:
                level1_info['prefix_actions'] = torch.cat(self._prefix_l1_actions, dim=1)
            l1_horizon = max(1, min(int(self._active_delta0) - self._elapsed_e, rem_l1_blocks))

        l1_result = self.level_solvers[1].solve(
            info_dict=level1_info,
            planning_horizon=l1_horizon,
            steps_taken=steps_taken,
            eval_budget=eval_budget,
        )

        # Update rolling Level-1 observation/action history for online surprise at next step.
        executed_a1 = l1_result['actions'][:, 0:1].detach().clone()
        self._prefix_l1_actions.append(executed_a1)
        self._l1_emb_history.append(obs_embeddings['embed_1'].detach().clone())
        self._l1_act_history.append(executed_a1)
        c1 = int(getattr(self.level_models[0], "predictor_history_size", 3))
        if len(self._l1_emb_history) > c1:
            self._l1_emb_history = self._l1_emb_history[-c1:]
            self._l1_act_history = self._l1_act_history[-c1:]

        self.replan_records.append({
            "steps_taken": int(steps_taken),
            "eval_budget": int(eval_budget),
            "rem_l1_blocks": int(rem_l1_blocks),
            "upper_replanned": bool(do_upper_replan),
            "replan_reason": replan_reason,
            "online_surprise": float(online_u),
            "active_delta0": self._active_delta0,
            "elapsed_e": int(self._elapsed_e),
            "l1_horizon": int(l1_horizon),
            "selected_deltas": {str(k): int(v) for k, v in selected_deltas.items()},
            "skipped_levels": list(skipped_levels),
        })

        return {
            'actions': l1_result['actions'],
            'upper_replanned': bool(do_upper_replan),
            'replan_reason': replan_reason,
            'l1_horizon': int(l1_horizon),
            'selected_deltas': selected_deltas,
            'skipped_levels': skipped_levels,
        }

    def solve(
        self,
        info_dict: dict,
        steps_taken: int,
        eval_budget: int,
    ) -> dict:
        """Plan top-down: each level's predicted latents become the goals of the level below.

        A level with planning horizon 1 (other than level 1) is skipped. Each planned level then
        takes its goal from one of two sources:
          - no plan from the level above (top level, or every level above was skipped): the real
            goal, measured at this level or, through skipped levels with
            ``horizon_one_goal_cost_space='upper'``, at the highest of them;
          - the level above planned: its first predicted latent (and macro-action), measured in
            the upper level's space.
        """
        if self.elastic_enabled:
            return self._solve_elastic(
                info_dict=info_dict,
                steps_taken=steps_taken,
                eval_budget=eval_budget,
            )
        subgoal_latents = None
        subgoal_actions = None
        skipped_goal_level = None
        # Tracks whether the level above was anchored to the true goal at its last step.
        # True for the top level (trivially), and propagates down only when the substitution
        # is performed — so lower levels only anchor when the entire chain above is consistent.
        upper_anchored = True
        horizon_schedules = self._horizon_schedules(eval_budget=eval_budget)
        call_idx = planning_call_index(
            replanning_interval=self._replanning_interval(),
            steps_taken=steps_taken,
        )
        obs_embeddings = self._encode_all_levels(info_dict=info_dict, key='pixels')
        goal_embeddings = self._encode_all_levels(info_dict=info_dict, key='goal')

        for level in range(len(self.level_models), 0, -1):
            level_cfg = self._level_plan_config(level)
            planning_horizon = horizon_schedules[level][call_idx]

            if level > 1 and planning_horizon == 1:
                # A one-step upper plan produces no useful subgoal for the lower
                # level, so skip that solve and pass through an actual goal.
                # 'upper' keeps the goal of the highest skipped level so a chain of
                # skipped levels projects the lower plan all the way up to it.
                skipped_goal_level = (
                    (skipped_goal_level or level)
                    if level_cfg.horizon_one_goal_cost_space == 'upper' else None
                )
                subgoal_latents = None
                subgoal_actions = None
                continue

            level_info = dict(info_dict)
            level_info['embed_0'] = obs_embeddings[f'embed_{level}']
            level_info['action_cost_weight'] = level_cfg.action_cost_weight

            if subgoal_latents is None:
                # No plan from the level above: this is the top level, or every level above
                # was skipped (horizon 1). Aim at the real goal. It is measured at this level,
                # unless skipped levels with horizon_one_goal_cost_space='upper' passed down a
                # higher level; then every predicted step is encoded up to that level
                # (stride 1) and compared with the real goal there. This is also how the
                # _project configs measure level-1 cost in a level-k latent.
                goal_level = skipped_goal_level or level
                level_info['goal_embed_0'] = goal_embeddings[f'embed_{goal_level}']
                level_info['goal_embed_0_level'] = goal_level
                level_info['goal_embed_0_in_upper_space'] = goal_level > level
                level_info['dense_upper_goal_projection'] = goal_level > level
                this_level_anchored = True
            else:
                # The level above planned: follow its plan. The goal is its first predicted
                # latent (the next waypoint), compared in the upper level's latent space after
                # encoding this level's predictions at the upper level's stride. The upper
                # plan's first macro-action is also a target (used when action_cost_weight > 0).
                num_subgoals = self._level_plan_config(level + 1).num_subgoals
                first_pred_idx = 1 if subgoal_latents.shape[1] > 1 else 0
                first_action_idx = max(0, first_pred_idx - 1)
                includes_last = (first_pred_idx + num_subgoals >= subgoal_latents.shape[1])
                next_goal = subgoal_latents[:, first_pred_idx:first_pred_idx + num_subgoals].clone()
                next_action = subgoal_actions[
                    :,
                    first_action_idx:first_action_idx + num_subgoals,
                ].clone()
                if next_action.shape[1] != next_goal.shape[1]:
                    raise ValueError(
                        f"Level {level}: got {next_action.shape[1]} action "
                        f"subgoals for {next_goal.shape[1]} state subgoals."
                    )
                this_level_anchored = False
                if includes_last and upper_anchored:
                    # The upper planner's last prediction should converge to its goal,
                    # so replace it with the ground truth goal embedding directly.
                    # Only valid if the entire chain above is anchored — otherwise the
                    # upper level was not optimizing toward goal_embeddings[level+1].
                    next_goal[:, -1] = goal_embeddings[f'embed_{level + 1}'].squeeze(1)
                    this_level_anchored = True
                level_info['goal_embed_0'] = next_goal
                level_info['goal_action'] = next_action
                level_info['goal_embed_0_in_upper_space'] = True

            # num_subgoals, upper JEPA stride, and planning_horizon are coupled:
            # after stride-subsampling the level-N rollout (T+1 frames → ceil((T+1)/stride))
            # and dropping the context frame, exactly ceil((T+1)/stride)-1 frames remain to
            # compare against the subgoals. If num_subgoals doesn't match, criterion's
            # expand_as either crashes or — if cost_last_n accidentally equals num_subgoals —
            # silently compares the wrong temporal positions.
            goal_emb = level_info.get('goal_embed_0')
            if (
                level_info.get('goal_embed_0_in_upper_space', False)
                and torch.is_tensor(goal_emb)
                and goal_emb.shape[-2] > 1
            ):
                _stride = self.level_solvers[level].model.upper_models[0].temporal_stride
                _expected = (planning_horizon + _stride) // _stride - 1
                assert goal_emb.shape[-2] == _expected, (
                    f'Level {level}: {goal_emb.shape[-2]} subgoals but upper temporal_stride={_stride} '
                    f'with planning_horizon={planning_horizon} expects {_expected}'
                )

            result = self.level_solvers[level].solve(
                info_dict=level_info,
                planning_horizon=planning_horizon,
                steps_taken=steps_taken,
                eval_budget=eval_budget,
            )
            upper_anchored = this_level_anchored
            skipped_goal_level = None
            subgoal_latents = result['predictions']['predicted_embed_0']
            subgoal_actions = result['actions']

        return {'actions': result['actions']}

    def _level_plan_config(self, level: int) -> Any:
        """Return planning config for a specific hierarchy level."""
        return getattr(self._config, f'level{level}')

    def _replanning_interval(self) -> int:
        """Return the environment-step interval between solver calls."""
        return int(self._config.receding_horizon) * int(
            self._level_plan_config(1).action_block
        )

    def _pre_decay_horizon(self, level: int, *, fallback: int) -> int:
        level_cfg = self._level_plan_config(level)
        configured = getattr(level_cfg, 'pre_decay_horizon', None)
        if configured is None:
            configured = getattr(self.level_models[level], 'temporal_stride', fallback)

        horizon = int(configured)
        if horizon <= 0:
            raise ValueError(
                f'pre_decay_horizon must be positive for level {level}, got {horizon}.'
            )
        return horizon

    def _horizon_schedules(
        self,
        *,
        eval_budget: int,
    ) -> dict[int, list[int]]:
        """Build recursive per-level horizon schedules for one evaluation."""
        calls = num_planning_calls(
            eval_budget=int(eval_budget),
            replanning_interval=self._replanning_interval(),
        )
        schedules: dict[int, list[int]] = {}
        highest_level = len(self.level_models)

        for level in range(highest_level, 0, -1):
            level_cfg = self._level_plan_config(level)
            horizon = level_cfg.horizon
            if level == highest_level:
                schedules[level] = decreasing_horizon_schedule(
                    num_calls=calls,
                    configured_horizon=horizon,
                )
                continue

            upper_schedule = schedules[level + 1]
            pre_decay_horizon = self._pre_decay_horizon(level, fallback=horizon)
            try:
                tail_start = upper_schedule.index(1)
            except ValueError:
                schedules[level] = [pre_decay_horizon] * calls
                continue

            tail = decreasing_horizon_schedule(
                num_calls=calls - tail_start,
                configured_horizon=horizon,
            )
            schedules[level] = [pre_decay_horizon] * tail_start + tail

        return schedules

    def _encode_all_levels(
        self,
        info_dict: dict,
        key: str = 'pixels',
    ) -> dict[str, torch.Tensor]:
        """Encode one pixel-like stream through all hierarchy levels.

        Returns a dict with HJEPA-style keys: embed_1..embed_N.
        Actions are intentionally ignored.
        """
        encoded = self._level1_encode_info(info_dict, key)
        if encoded.get('pixels') is None:
            raise KeyError(f"Missing '{key}' key in info_dict for hierarchical planning.")

        goal_pixels = encoded['pixels']
        if not torch.is_tensor(goal_pixels):
            goal_pixels = torch.as_tensor(goal_pixels)

        model_device = next(self.level_models[0].parameters()).device
        goal_pixels = goal_pixels.to(model_device)

        # Match JEPA get_cost behavior if a sample axis is present.
        if goal_pixels.ndim >= 6:
            goal_pixels = goal_pixels[:, 0]

        encoded['pixels'] = goal_pixels
        for info_key, value in list(encoded.items()):
            if info_key == 'pixels':
                continue
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            value = value.to(model_device)
            if value.ndim >= 4:
                value = value[:, 0]
            encoded[info_key] = value

        outputs: dict[str, torch.Tensor] = {}

        # These observation/goal embeddings are fixed conditioning inputs for planning.
        # Detach them so repeated GD steps do not try to backprop through the same
        # encoder graph multiple times.
        with torch.no_grad():
            for level in range(1, len(self.level_models) + 1):
                jepa = self.level_models[level - 1]
                input_key = self._level_input_key(level)
                if input_key not in encoded:
                    raise KeyError(
                        f"Missing '{input_key}' for level {level} encoding."
                    )

                if level > 1:
                    encoded[input_key] = self._latest_context_window(
                        encoded[input_key],
                        jepa.temporal_window_size,
                    )

                level_out = jepa.encode(
                    encoded,
                    key=input_key,
                    chunk_temporal_inputs=level > 1,
                )

                encoded[f'embed_{level}'] = level_out['embed_0']
                outputs[f'embed_{level}'] = level_out['embed_0'][:, -1:].detach()

        return outputs

    def _level1_encode_info(self, info_dict: dict, key: str) -> dict[str, Any]:
        if key == 'goal':
            encoded = {'pixels': info_dict.get('goal')}
            if 'goal_proprio' in info_dict:
                encoded['proprio'] = info_dict['goal_proprio']
        else:
            encoded = {'pixels': info_dict.get(key)}
            if 'proprio' in info_dict:
                encoded['proprio'] = info_dict['proprio']

        return encoded

    @staticmethod
    def _level_input_key(level: int) -> str:
        return 'pixels' if level == 1 else f'embed_{level - 1}'

    @staticmethod
    def _latest_context_window(x: torch.Tensor, window_size: int) -> torch.Tensor:
        if x.shape[1] >= window_size:
            return x[:, -window_size:]

        prefix = x[:, :1].expand(-1, window_size - x.shape[1], *x.shape[2:])
        return torch.cat([prefix, x], dim=1)


class LevelCostModel(nn.Module):
    """Cost model for one level: rolls out in the level's own latent space and scores the
    predictions against the goal in the goal's latent space.

    ``get_cost`` runs three stages:
      1. roll out this level's predictor from ``embed_0`` with the candidate actions;
      2. if the goal lives at a higher level, encode the predicted latents (and, for the
         action cost, the candidate actions) up to that level with the upper JEPA encoders.
         The goal is usually the next waypoint of the level above, compared at that level's
         stride. When every level in between was skipped at horizon 1 with
         ``horizon_one_goal_cost_space='upper'``, the goal is the real goal at the highest
         skipped level, and the predictions are encoded up the chain at stride 1 ("dense"), so
         every predicted step is scored;
      3. compare with ``goal_embed_0`` (``JEPA.criterion``), plus the weighted action cost.
    """

    def __init__(
        self,
        model: Any,
        upper_models: list[Any],
    ) -> None:
        super().__init__()
        self.model = model
        self.upper_models = upper_models
        self.level = self.model.level

    def rollout(self, info_dict: dict, action_candidates: torch.Tensor) -> dict:
        return self.model.rollout(info_dict, action_candidates)

    def get_latent_action_queue(self, delta_t: int | None = None) -> torch.Tensor | None:
        """Forward latent-action queue access to the wrapped level model."""
        if delta_t is not None:
            try:
                return self.model.get_latent_action_queue(delta_t=delta_t)
            except TypeError:
                return self.model.get_latent_action_queue()
        return self.model.get_latent_action_queue()

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        info_dict = self.rollout(info_dict, action_candidates)

        pred_emb = info_dict["predicted_embed_0"]
        use_upper_space = bool(info_dict.get('goal_embed_0_in_upper_space', True))
        goal_level = int(info_dict.get('goal_embed_0_level', self.level + 1))
        action_weight = float(info_dict.get("action_cost_weight", 0.0))
        pred_for_cost, action_for_cost = self._project_to_goal_space(
            pred_emb,
            action_candidates if action_weight != 0.0 else None,
            use_upper_space=use_upper_space,
            dense=bool(info_dict.get("dense_upper_goal_projection", False)),
            goal_level=goal_level,
            target_delta_t=info_dict.get("target_delta_t", None),
            prefix_actions=info_dict.get("prefix_actions", None),
            schedule_len=info_dict.get("schedule_len", None),
        )

        cost_info = dict(info_dict)
        cost_info["predicted_embed_0"] = pred_for_cost
        cost = self.model.criterion(cost_info)
        if action_weight != 0.0:
            action_cost = self._action_cost(action_for_cost, cost_info)
            if action_cost is not None:
                cost = cost + action_weight * action_cost
        return cost

    def _project_to_goal_space(
        self,
        pred_emb: torch.Tensor,
        action_candidates: torch.Tensor | None,
        *,
        use_upper_space: bool,
        dense: bool,
        goal_level: int,
        target_delta_t: int | None = None,
        prefix_actions: torch.Tensor | None = None,
        schedule_len: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode predicted latents (and candidate actions) up to the goal's level."""
        if not self.upper_models or not use_upper_space:
            return pred_emb, None

        # Front-pad the predicted stream so that every window of the upper encoder is full.
        # Real-stride projection uses causal windows: pad window_size - 1. Dense (stride-1)
        # projection slides full windows over the stream: pad only when the stream is
        # shorter than one window. Actions get the same front pad, with zeros. With
        # window_size 1 (all paper models) the pad is 0.
        window_size = self.upper_models[0].temporal_window_size
        pad = max(0, window_size - pred_emb.shape[-2]) if dense else window_size - 1
        states = self._prefix_repeat_first(pred_emb, pad)

        pred_for_cost = self._encode_states_up(states, dense=dense, goal_level=goal_level)
        action_for_cost = None
        if action_candidates is not None:
            action_for_cost = self._encode_actions_up(
                states,
                action_candidates,
                pad=pad,
                dense=dense,
                target_delta_t=target_delta_t,
                prefix_actions=prefix_actions,
                schedule_len=schedule_len,
            )
        return pred_for_cost, action_for_cost

    def _encode_states_up(
        self,
        states: torch.Tensor,
        *,
        dense: bool,
        goal_level: int,
    ) -> torch.Tensor:
        """Encode the padded predicted stream with the level above, then chain up to goal_level."""
        # None: each upper encoder uses its own temporal_stride.
        temporal_stride = 1 if dense else None
        b, s = states.shape[:2]
        input_key = f'embed_{self.level}'
        upper_out = self.upper_models[0].encode(
            {input_key: states.flatten(0, 1)},
            key=input_key,
            chunk_temporal_inputs=True,
            temporal_stride=temporal_stride,
        )
        for upper_level in range(self.level + 2, goal_level + 1):
            input_key = f'embed_{upper_level - 1}'
            upper_out = self.upper_models[upper_level - self.level - 1].encode(
                {input_key: upper_out['embed_0']},
                key=input_key,
                chunk_temporal_inputs=True,
                temporal_stride=temporal_stride,
            )
        return upper_out["embed_0"].unflatten(0, (b, s))

    def _encode_actions_up(
        self,
        states: torch.Tensor,
        action_candidates: torch.Tensor,
        *,
        pad: int,
        dense: bool,
        target_delta_t: int | None = None,
        prefix_actions: torch.Tensor | None = None,
        schedule_len: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool the candidate actions into the upper level's macro-actions.

        In elastic mode (`target_delta_t` set or elastic upper action_encoder), prepends
        any fixed `prefix_actions` (already executed in slots 0..e-1 during mid-chunk
        suffix replanning), pads to `delta_max`, masks `j >= effective_delta_t`
        (respecting per-candidate `schedule_len` when present), and conditions
        `A^(l+1)` on the corresponding duration.
        """
        upper_model = self.upper_models[0]
        b, s = states.shape[:2]

        if target_delta_t is not None or getattr(upper_model, "elastic_enabled", False):
            cand_emb = self.model.action_embed(action_candidates)  # (B, S, H_cand, D_a)
            pref_len = 0
            if prefix_actions is not None:
                pref = prefix_actions.to(device=action_candidates.device, dtype=action_candidates.dtype).detach()
                if pref.ndim == 3:
                    pref = pref.unsqueeze(1).expand(b, s, -1, -1)
                pref_emb = self.model.action_embed(pref)
                pref_len = int(pref_emb.size(-2))
                full_emb = torch.cat([pref_emb, cand_emb], dim=-2)
            else:
                full_emb = cand_emb

            dt_val = int(target_delta_t) if target_delta_t is not None else int(full_emb.size(-2))
            delta_max = int(getattr(upper_model, "delta_max", None) or max(dt_val, upper_model.temporal_stride))
            cur_len = int(full_emb.size(-2))
            if cur_len > delta_max:
                full_emb = full_emb[..., :delta_max, :]
                cur_len = delta_max
            elif cur_len < delta_max:
                pad_tail = full_emb.new_zeros(b, s, delta_max - cur_len, full_emb.size(-1))
                full_emb = torch.cat([full_emb, pad_tail], dim=-2)

            j_idx = torch.arange(delta_max, device=full_emb.device)
            if schedule_len is not None and torch.is_tensor(schedule_len):
                slen = schedule_len.to(device=full_emb.device, dtype=torch.long)
                if slen.ndim == 1:
                    slen = slen.unsqueeze(0).expand(b, s)
                elif slen.ndim == 2 and slen.size(0) == 1 and b > 1:
                    slen = slen.expand(b, s)
                eff_dt = (slen + pref_len).clamp(1, delta_max).reshape(b * s, 1)
                mask = (j_idx.view(1, 1, delta_max) >= eff_dt.unsqueeze(-1))
                dt_tensor = eff_dt
            else:
                eff_val = max(1, min(dt_val, delta_max))
                mask = (j_idx >= eff_val).view(1, 1, delta_max).expand(b * s, 1, delta_max)
                dt_tensor = torch.full((b * s, 1), dt_val, device=full_emb.device, dtype=torch.long)

            chunks = full_emb.reshape(b * s, 1, delta_max, full_emb.size(-1))
            chunks = chunks * (~mask).to(dtype=chunks.dtype).unsqueeze(-1)
            pooled = upper_model.action_encoder(chunks, padding_mask=mask, delta_t=dt_tensor)
            return pooled.unflatten(0, (b, s))  # (B, S, 1, A_macro)

        # Embed, front-pad like the states, and pad the end to the state length so the
        # upper model chunks states and actions with the same windows.
        action_emb = self.model.action_embed(action_candidates)
        action_emb = self._prefix_zeros(action_emb, pad)
        action_emb = self._pad_zeros_to_length(action_emb, states.shape[-2])
        input_key = f'embed_{self.level}'
        chunked = upper_model._chunk_temporal_info(
            {input_key: states.flatten(0, 1), "action": action_emb.flatten(0, 1)},
            key=input_key,
            stride=1 if dense else upper_model.temporal_stride,
            window_size=upper_model.temporal_window_size,
        )
        pooled = upper_model.action_encoder(chunked["action"], chunked["action_mask"])

        # The final pooled action points beyond the final encoded upper state.
        return pooled.unflatten(0, (b, s))[..., :-1, :]

    def _action_cost(
        self,
        pred_action: torch.Tensor | None,
        info_dict: dict,
    ) -> torch.Tensor | None:
        target_action = info_dict.get("goal_action")
        if pred_action is None or target_action is None:
            return None

        cost_last_n = max(1, int(info_dict.get("cost_last_n", 1)))
        cost_window = min(cost_last_n, pred_action.shape[-2], target_action.shape[-2])
        pred_action = pred_action[..., -cost_window:, :]
        target_action = target_action[..., -cost_window:, :].expand_as(pred_action)

        cost = F.mse_loss(
            pred_action,
            target_action.detach(),
            reduction="none",
        )
        return cost.sum(dim=tuple(range(2, cost.ndim)))

    @staticmethod
    def _prefix_repeat_first(x: torch.Tensor, count: int) -> torch.Tensor:
        if count <= 0:
            return x

        prefix_shape = (*x.shape[:-2], count, x.shape[-1])
        prefix = x[..., :1, :].expand(prefix_shape)
        return torch.cat([prefix, x], dim=-2)

    @staticmethod
    def _prefix_zeros(x: torch.Tensor, count: int) -> torch.Tensor:
        if count <= 0:
            return x

        prefix = x.new_zeros(*x.shape[:-2], count, x.shape[-1])
        return torch.cat([prefix, x], dim=-2)

    @staticmethod
    def _pad_zeros_to_length(x: torch.Tensor, target_len: int) -> torch.Tensor:
        pad_len = target_len - x.shape[-2]
        if pad_len == 0:
            return x

        suffix = x.new_zeros(*x.shape[:-2], pad_len, x.shape[-1])
        return torch.cat([x, suffix], dim=-2)
