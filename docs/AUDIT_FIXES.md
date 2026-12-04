# JedaJEPA Codebase Audit & Remediation Log

This document records the deep technical audit of **JedaJEPA** conducted prior to full benchmark runs, detailing every implementation bug, experimental confound, metric bias, and runtime guard discovered — **why each issue could invalidate experimental conclusions** — and the exact fixes applied.

---

## 1. Critical Bugs That Could Invalidate Results

### 1.1 Level-1 Subgoal Cost Double-Counted Moving Waypoints & Distorted $\beta_1$ by $2\times$
- **Affected files:** [`h_jepa/hierarchical_solver.py`](../h_jepa/hierarchical_solver.py), [`stable_worldmodel/solver/gd.py`](../stable_worldmodel/solver/gd.py), [`h_jepa/models/jepa.py`](../h_jepa/models/jepa.py)
- **Root cause & reason it invalidated results:**
  - In baseline H-JEPA (`HierarchicalSolver.solve`), when Level 1 tracks a Level-2 waypoint, `dense_upper_goal_projection` defaults to `False`. Stride-2 subsampling collapses the 3-frame rollout `[z_0, z_hat_1, z_hat_2]` into 1 predicted upper state `[E^(2)(z_hat_2)]`, so `JEPA.criterion` clamps `cost_window = min(cost_last_n=2, 1) = 1`. Baseline H-JEPA therefore scores `cost_last_n=2` *only* when targeting the true stationary goal (flat planning or skipped upper levels).
  - In JedaJEPA `_solve_elastic`, `dense_upper_goal_projection=True` retains all $H_1 \in \{2, 3, 4\}$ predicted states. With `level1.cost_last_n=2` inherited blindly into `GradientSolver.solve`, `JEPA.criterion` summed MSE over **both** $\hat{z}_{H_1-1}$ and $\hat{z}_{H_1}$ against the single future subgoal $\hat{z}_1^{(2)}$ (which was predicted for exact arrival at $t + \Delta t_0^*$, not as a stationary dwell target).
  - This caused two distortions: (1) it forced Level 1 to reach a moving $\Delta t_0^*$-step waypoint 1 block early and brake/stall on the final block; (2) it **doubled** state MSE relative to action-consistency weight $\beta_1 = 0.2$ whenever $H_1 \ge 2$, then cut it in half on the final suffix step ($H_1 = 1$).
- **Fix:**
  - `GradientSolver.solve` now honors per-call `info_dict.get('cost_last_n', self._config.cost_last_n)` overrides.
  - `HierarchicalSolver._solve_elastic` sets `level1_info['cost_last_n'] = 1` whenever Level 1 tracks an unanchored intermediate Level-2 subgoal (`not self._cached_upper_anchored`), while preserving `l1_cfg.cost_last_n` (`2`) when aiming at the true stationary goal (`self._cached_subgoal_z2 is None` or `self._cached_upper_anchored`).

### 1.2 Level-2 Surprise $u_t^{(2)}$ Was Unnormalized in Segment Sampling
- **Affected files:** [`h_jepa/models/hjepa.py`](../h_jepa/models/hjepa.py), [`h_jepa/surprise_calibration.py`](../h_jepa/surprise_calibration.py), [`scripts/probe_latents.py`](../scripts/probe_latents.py)
- **Root cause & reason it invalidated results:**
  - Running EMA normalization was originally implemented only for `level >= 3`, leaving Level-2 surprise $u_t^{(2)}$ unnormalized inside `_sample_elastic_segments`.
  - Under `SIGReg` ($z \sim \mathcal{N}(0, I_D)$), latent vector norms scale as $\sqrt{D}$ ($\approx 13.9$ for Push-T $D=192$; $\approx 19.6$ for AntMaze $D=384$), giving typical raw $u_t^{(2)} \approx 3\text{–}10+$. Dividing unnormalized values by $\tau_{\text{surp}} = 0.5$ produced logit spreads of $6\text{–}20+$, collapsing Level-2 `softmax` into a near-hard `argmax` (`p_surp ≈ one-hot`) rather than the intended smooth temperature-0.5 distribution.
  - Worse, it confounded **Arm 3 (slow space)** vs. **Arm 5 (raw $z^{(1)}$ space)** because $\|z^{(1)} - \hat{z}^{(1)}\|_2$ and $\|E^{(2)}(z^{(1)}) - E^{(2)}(\hat{z}^{(1)})\|_2$ have different natural scales, shifting their implicit softmax temperatures and making cross-arm and cross-environment comparisons non-equivalent.
- **Fix:**
  - Registered fixed-shape scalar EMA buffers `surprise_ema_l2` and `surprise_ema_init_l2` on `HJEPA` when `elastic_enabled=True` (safe under DDP `broadcast_buffers=True` and strict checkpoint reloads).
  - Added `normalize_ema: bool = True` to `HJEPA.compute_slow_surprise`: segment sampling (`_encode_elastic_upper_level`) uses `normalize_ema=True` (keeping $u_t^{(2)} / \mu_u^{(2)} \approx \mathcal{O}(1)$ scale-invariant across $D$, training progress, and Arm 3 vs. Arm 5), while `calibrate_surprise_stats` and `probe_latents.py` pass `normalize_ema=False` so offline $(\mu_u^{(2)}, \sigma_u^{(2)})$ calibration remains exact and directly comparable to raw online `_compute_online_surprise`.

### 1.3 In-Memory `PlanningEvalCallback` Ignored `surprise_stats.json` & Mis-Evaluated Arm 5
- **Affected files:** [`h_jepa/planning_eval.py`](../h_jepa/planning_eval.py), [`h_jepa/surprise_calibration.py`](../h_jepa/surprise_calibration.py), [`h_jepa/utils.py`](../h_jepa/utils.py)
- **Root cause & reason it invalidated results:**
  - When `main_hjepa.py` runs end-of-training evaluation via `PlanningEvalCallback`, `cfg.policy` is `null` and the live `model` is passed in-memory. `_attach_surprise_calibration` previously looked up `surprise_stats*.json` only via `cfg.policy`, ignoring the file `SurpriseCalibrationCallback` had just saved to `run_dir`. If the lazy fallback could not locate `val_dataset_name` in `cache_dir`, it silently fell back to default **`mu_u2 = 0.0, sigma_u2 = 1.0`**.
  - Additionally, training Arm 5 via `main_hjepa.py ... elastic.surprise_mode=raw` still loaded `pusht_jedajepa_l{2,3}.yaml`, whose `elastic_plan.surprise_mode: slow` caused `PlanningEvalCallback` to evaluate Arm 5 in slow mode instead of raw mode.
- **Fix:**
  - `SurpriseCalibrationCallback.on_train_end` now attaches `model.surprise_stats = stats` in memory in addition to writing `surprise_stats.json`.
  - `_attach_surprise_calibration` now accepts `results_dir` and checks (1) explicit `surprise_stats_path`, (2) `cfg.policy` parent directory, (3) in-memory `model.surprise_stats` (mode-matched), and (4) `results_dir` and its immediate parents (`results_dir`, `.parent`, `.parent.parent`) before attempting lazy validation calibration, and logs an explicit warning whenever finite $\kappa$ remains uncalibrated.
  - `PlanningEvalCallback._run_eval` automatically propagates `model.elastic_cfg["surprise_mode"]` into `cfg.elastic_plan.surprise_mode` unless explicitly overridden.

### 1.4 `_solve_elastic` Silently Desynchronized If `receding_horizon > 1`
- **Affected files:** [`h_jepa/hierarchical_solver.py`](../h_jepa/hierarchical_solver.py), [`scripts/run_kaggle_pusht5k.py`](../scripts/run_kaggle_pusht5k.py)
- **Root cause & reason it invalidated results:**
  - `_solve_elastic` tracks block-by-block surprise, increments `self._elapsed_e += 1`, and appends only `l1_result['actions'][:, 0:1]` per solver call. Passing `receding_horizon > 1` on an elastic arm would execute multiple Level-1 blocks in `WorldModelPolicy` while `_solve_elastic` assumed 1 block—corrupting elapsed counters, prefix-locked actions, and online surprise inputs (`(z_{t-2}, a_{t-2})` fed to a 1-step predictor against `z_t`).
- **Fix:** Added explicit `ValueError` guards enforcing `receding_horizon == 1` in both `HierarchicalSolver._solve_elastic` and `scripts/run_kaggle_pusht5k.py:build_arm_spec` for elastic arms (`2`–`6`), while keeping `--receding-horizon` overrides working for matched-frequency controls on Arms `1a`/`1b`.

---

## 2. Experimental Confounds, Metric Biases & Crash Guards Fixed

### 2.1 Validation Loss `eta` Drift (`h_jepa/hjepa_utils.py`)
- **Issue:** `hjepa_forward` passed the live `global_step` during `stage == "val"`, causing validation surprise bias $\eta$ to drift from `0.0` (epoch 1) to `0.7` (epochs 2+). Validation MSE therefore evaluated progressively *harder* transitions mid-training and could not be compared fairly across epochs or against Arm 2 (`eta = 0.0`).
- **Fix:** Added `eta_override` to `HJEPA.encode_hierarchical` and passed `eta_override=0.0` whenever `stage != "fit"`, keeping validation loss stationary across all epochs and arms.

### 2.2 Planner `upper_flops` Accounting Bias (`stable_worldmodel/solver/gd.py`)
- **Issue:** `GradientSolver._estimate_step_auxiliary_params` previously multiplied both `upper_models[idx].encoder` and `upper_models[0].action_encoder` by `(planning_horizon + 1)`.
  - `action_encoder` (`SequenceEncoder`) runs **once** per macro-action chunk (`delta_max` tokens in elastic mode, or `H // stride` chunks in fixed-stride mode), not `H + 1` times—over-penalizing JedaJEPA's larger $H_1 \in \{2, 3, 4\}$ vs. baseline $H_1 = 2$.
  - For baseline H-JEPA (`dense_upper_goal_projection=False`), `upper_models[idx].encoder` runs on stride-subsampled frames (`(H // stride) + 1`), not `H + 1`—overcounting baseline upper-encoder FLOPs by $\sim 2\times$.
- **Fix:** Split `upper_state_params` (scaled by `H + 1` when dense else `(H // stride) + 1`) and `upper_act_params` (scaled by `delta_max` in elastic mode or `(H // stride) * stride` in fixed-stride mode).

### 2.3 FP16 (`16-mixed`) `torch.multinomial` Crash Risk (`h_jepa/models/hjepa.py`)
- **Issue:** Phase 0 allows up to 5 transient FP16 non-finite loss steps for `GradScaler` backoff on Turing/Pascal GPUs (`T4`). However, once $\eta > 0$, any transient `NaN`/`inf` in `u_tilde` caused `torch.multinomial(probs)` to crash with `RuntimeError` before `hjepa_forward` reached the `GradScaler` guard.
- **Fix:** Added `& torch.isfinite(u_steps)` filtering to all surprise EMA updates (`level == 2` and `level >= 3`), sanitized `cand_u = torch.nan_to_num(...)`, and added a per-row finiteness fallback to `p_unif` before `torch.multinomial`.

### 2.4 Runner, Diagnostics & Loader Fixes
- **Arm 6 duration-weighting scope ([`scripts/run_kaggle_pusht5k.py`](../scripts/run_kaggle_pusht5k.py)):** Changed Arm 6's override from `elastic.duration_weighted_mse=true` to `elastic.duration_weighted_mse=auto`, so duration weighting applies strictly to Level 2 ($\Delta_{\min} = 1$) without altering Level 3 ($\Delta_3 \in \{2, 3\}$).
- **Sweep X-Ray isolation ([`scripts/run_kaggle_pusht5k.py`](../scripts/run_kaggle_pusht5k.py)):** When `--kappa`, `--receding-horizon`, or `--eval-tag` is passed, `latent_xray.json` is written inside `eval_out_dir` so `KAPPA_SWEEP` runs never overwrite the primary `run_dir/latent_xray.json`.
- **Contact-surprise alignment diagnostic ([`scripts/probe_latents.py`](../scripts/probe_latents.py)):** `_eval_contact_surprise_alignment` now includes block rotation (`block_ori`) alongside translation (`block_xy`), separates **contact onset** enrichment (`onset_mean_u2`, `onset_enrichment_ratio`) from sustained pushing, loads calibrated `surprise_stats*.json` when available, records `surprise_mode`, passes `normalize_ema=False`, and computes a one-sided Mann-Whitney U p-value (`mannwhitneyu_p`).
- **Deterministic validation loader ([`h_jepa/main_hjepa.py`](../h_jepa/main_hjepa.py)):** Seeded the `val` `DataLoader` with `torch.Generator().manual_seed(int(cfg.seed))` so `SurpriseCalibrationCallback`'s 64-batch sample is reproducible across runs.
- **Notebook cleanup ([`notebooks/kaggle_pusht5k_jedajepa.ipynb`](../notebooks/kaggle_pusht5k_jedajepa.ipynb)):** Removed the tautological `if RUN_PYTEST_GATE or RUN_SMOKE_TEST or not RUN_PYTEST_GATE:` branch in Cell 5.

---

## 3. Experimental Controls & Scientific Watch-Items (Not Code Bugs)

Keep these methodological points in mind when interpreting results:
1. **Arm 1a vs. Arm 1b/3 optimizer-step budget:** Because `variable_length=True` indexes clip starts up to `L - 16` instead of `L - 65` (and recovers short episodes), Arm 1b and Arm 3 take roughly $2\text{–}3\times$ more optimizer steps per epoch than Arm 1a at equal `max_epochs`. **Arm 1b vs. Arm 3 is strictly step-matched** and serves as the primary clean control; when comparing against Arm 1a, report `total_optimizer_steps`.
2. **Direct CLI runs of `pusht_hjepa_l{2,3}.yaml`:** `base/pusht.yaml` omits `warmup_ratio: 0.01`, `loader.global_batch_size: 128`, and `trainer.precision: auto` (all injected by `scripts/run_kaggle_pusht5k.py`). Use `run_kaggle_pusht5k.py` or pass those overrides explicitly when running `main_hjepa.py` directly.
3. **Test-time `history_size=1` vs. train-time `history_size=3`:** Inherited from upstream `H-JEPA`, `JEPA.rollout` always plans with `history_size=1`. Watch `rollouts.level2_per_delta` NMSE (`delta_2` vs. `delta_3` vs. `delta_4`) in `latent_xray.json` to ensure longer jumps on single-frame Push-T remain accurate.
4. **Per-level TFLOPs breakdown under `receding_horizon=1`:** Asynchronous replanning executes Level 1 every 5 env steps (vs. every 10 env steps at `receding_horizon=2`), so inspect both per-level and total TFLOPs against `rh=2` and `rh=1` controls.
5. **Level-3 $\Delta_3=3$ coverage at $T_1^{\max}=25$:** Inspect `latent_action_queue_lens` per $\Delta t$ at Level 3 after training to verify all duration buffers have healthy sample counts.

---

## 4. Regression Tests Added (`35/35` Passing)

- [`tests/test_phase2_jedajepa.py`](../tests/test_phase2_jedajepa.py):
  - `test_ddp_jedajepa_and_checkpoint_roundtrip`: also verifies `surprise_ema_l2` and `surprise_ema_init_l2` round-trip bit-for-bit across 2-rank DDP and strict reload.
  - `test_level2_ema_normalization_fp16_nan_resilience_and_val_eta_stationarity`: verifies Level-2 EMA initialization & $\mathcal{O}(1)$ normalization (`normalize_ema=True` vs. `False`), `torch.multinomial` resilience under injected `NaN`/`inf`, and `eta=0.0` stationarity during `stage="val"`.
- [`tests/test_phase3_planner.py`](../tests/test_phase3_planner.py):
  - `test_elastic_l1_subgoal_cost_last_n_and_receding_horizon_guard`: verifies `cost_last_n=1` on unanchored intermediate Level-2 subgoals, `cost_last_n=2` fallback when Level 2 skips, and `ValueError` on `receding_horizon != 1`.
  - `test_in_memory_planning_eval_calibration_and_upper_flops_accounting`: verifies in-memory `model.surprise_stats` and `results_dir` parent lookup when `cfg.policy=None`, `PlanningEvalCallback` `surprise_mode="raw"` propagation, and `GradientSolver` `upper_flops` separation of state frames vs. action-encoder chunks.
- [`tests/test_probe_and_kaggle.py`](../tests/test_probe_and_kaggle.py):
  - Verifies `surprise_mode`, `onset_enrichment_ratio`, and `mannwhitneyu_p` in `scripts/probe_latents.py`, `ValueError` on `build_arm_spec(..., receding_horizon=2)` for elastic arms, and `elastic.duration_weighted_mse=auto` on Arm 6.
