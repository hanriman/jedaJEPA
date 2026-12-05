# JedaJEPA Ablation Suite, Diagnostics & Experiment Tracking

All arms share H-JEPA's exact optimizer (`AdamW`, `wd=1e-3`, 1% linear warmup + cosine decay, grad clip `1.0`), latent widths, `GLOBAL_BATCH_SIZE = 128`, and 2-term loss ($\mathcal{L}_{\text{pred}} + \lambda_{\text{sig}}\,\text{SIGReg}$) for unconfounded scientific attribution.

---

## Core Ablation Matrix (Push-T $L \in \{2, 3\}$)

| Arm | Stride / Jump Set | Loader | Surprise $\eta$ | Replanning Mode | Isolated Claim |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`1a`** | Fixed $s_\ell = 2$ | Fixed clip | N/A | Every step | Published H-JEPA baseline |
| **`1b`** | Fixed $s_\ell = 2$ | Variable + mask | N/A | Every step | **Mandatory control:** short-episode recovery alone |
| **`2`** | $\mathcal{D}_2=\{2,3,4\},\; \mathcal{D}_3=\{2,3\}$ | Variable + mask | `0.0` | Every step ($\kappa = -\infty$) | Elastic $\Delta t$ predictor + $M=8$ schedule search alone |
| **`3`** | $\mathcal{D}_2=\{2,3,4\},\; \mathcal{D}_3=\{2,3\}$ | Variable + mask | `0.7` (slow-space) | Surprise-triggered ($\kappa = 2.0$) | **Full JedaJEPA:** surprise-biased training + async FLOP savings |
| **`4`** | $\mathcal{D}_2=\{2,3,4\},\; \mathcal{D}_3=\{2,3\}$ | Variable + mask | `1.0` (hard peak) | Surprise-triggered ($\kappa = 2.0$) | Hard peak sampling vs smooth $\eta = 0.7$ mixture |
| **`5`** | $\mathcal{D}_2=\{2,3,4\},\; \mathcal{D}_3=\{2,3\}$ | Variable + mask | `0.7` (raw $z^{(1)}$) | Raw surprise ($\kappa = 2.0$) | Necessity of slow-space $E^{(\ell)}$ projection |
| **`6`** | $\mathcal{D}_2=\{1,2,3,4\},\; \mathcal{D}_3=\{2,3\}$ | Variable + mask | `0.7` ($\Delta t$-weighted) | Surprise-triggered ($\kappa = 2.0$) | Fine contact precision at $\Delta_{\min}=1$ |

> **Receding-Horizon Control Note:** Upstream baseline configs (`pusht_l2.yaml`, `pusht_l3.yaml`) use `receding_horizon: 2` (10 env steps per solve), whereas JedaJEPA configs (`pusht_jedajepa_l2.yaml`, `pusht_jedajepa_l3.yaml`) execute 1 Level-1 block at a time (`receding_horizon: 1`) for block-by-block surprise checking. For unconfounded Pareto comparisons, evaluate Arms `1a`/`1b` at both their published default (`receding_horizon=2`) and the frequency-matched control (`--receding-horizon 1` in `scripts/run_kaggle_pusht5k.py` or `hierarchical_plan_config.receding_horizon=1`).

### Direct Hydra CLI Examples (from `h_jepa/`)

```bash
# Arm 1b (Fixed Stride + VarLoader Control, L=3)
python main_hjepa.py --config-name pusht_hjepa_l3 \
  +data.dataset.variable_length=true +data.dataset.min_valid_frames=4 \
  trainer.precision=auto +loader.global_batch_size=128 +optimizer.warmup_ratio=0.01 seed=42

# Arm 3 (JedaJEPA Full, L=3)
python main_hjepa.py --config-name pusht_jedajepa_l3 \
  elastic.eta_target=0.7 elastic.surprise_mode=slow seed=42

# Standalone Sharded Eval (Shard 0 of 2) with Hydra dir-race guard
python eval.py --config-name pusht_jedajepa_l3 \
  hydra.output_subdir=null hydra.run.dir=. \
  policy=/path/to/model_object.ckpt output.dir=/path/to/eval_out \
  elastic_plan.kappa=2.0 +eval.num_shards=2 +eval.shard_idx=0 seed=42
```

---

## Offline 3-in-1 Latent X-Ray (`scripts/probe_latents.py`)

Run zero-weight-update diagnostics on any frozen checkpoint over a held-out validation HDF5 file:

```bash
uv run python scripts/probe_latents.py \
  --ckpt /path/to/pusht5k_arm3_l3_ep5_object.ckpt \
  --h5 $HJEPA_HOME/pusht_expert_val.h5 \
  --planning-compute /path/to/eval_pusht_jedajepa_l3/planning_compute.json \
  --output /path/to/latent_xray.json
```

Reported sections in `latent_xray.json`:
1. **`erank_uncentered`**: Uncentered RankMe effective rank per level (`center=False`; constant collapse $\approx 1.0$).
2. **`ridge_probes`**: Episode-disjoint closed-form `RidgeCV` $R^2$ and variance-normalized `NMSE` on both `pre_proj` and `post_proj` representations (`agent_xy`, `block_xy`, `block_ori`, `agent_vel` on Push-T).
3. **`rollouts`**: Multi-step Level-1 open-loop rollout MSE/NMSE ($h = 1 \dots 20$) + Level-2 per-$\Delta t$ jump accuracy (`delta_2`, `delta_3`, `delta_4`).
4. **`monotonicity`**: Pearson $r$ and Spearman $\rho$ between latent distance and spatial state distance across $\Delta t \in \{5, 15, 30, 50, 75\}$ env steps.
5. **`gd_landscape`**: True-action `cost_gt` vs AdamW `gd_final` (matched to `JEPA.rollout` `history_size=1`), initial $\|\partial\mathcal{C}/\partial a\|$, first-step direction cosine similarity, and `hit_max_iters_frac` + `total_estimated_tflops` from `--planning-compute` (or sibling `planning_compute.json`).
6. **`contact_surprise_alignment`**: Slow-space $u_t^{(2)}$ enrichment ratio (`contact_mean_u2 / free_space_mean_u2`), spike precision, and IoU on ground-truth Push-T block-motion onset.

---

## Recommended Execution Roadmap (Next Steps)

1. **Smoke & Throughput Gate:** Set `RUN_SMOKE_TEST = True` in Cell 2 and run Cell 5 in `notebooks/kaggle/kaggle_pusht5k_jedajepa.ipynb` (2-GPU DDP check on `pusht5k`) or `notebooks/colab/colab_pusht5k_jedajepa.ipynb` (`L4`/`A100` `bf16-mixed` on `pusht_full`) for Arm `3` and Arm `1b` at $L=3$; confirm finite losses, `erank_uncentered > 1` across levels, `surprise_stats.json` creation, and measure 100-step throughput to size `MAX_EPOCHS` / `MAX_STEPS`.
2. **Official Full Push-T Comparison (Gate 2, Seed 42):** Evaluate official pretrained Arm `1a` checkpoints directly via `--dataset pusht_full --use-official-arm1a` (zero retraining compute) on Kaggle `T4 x2`, then run step-matched Arm `1b` (evaluated at both `receding_horizon=2` and `--receding-horizon 1`) vs. Arm `3` + `KAPPA_SWEEP = [float('-inf'), 1.0, 1.5, 2.0, 3.0, float('inf')]` on Colab `L4`/`A100` to chart the Success Rate vs. Planner TFLOPs Pareto frontier and confirm `contact_surprise_alignment.enrichment_ratio > 1.0`.
3. **Multi-Benchmark Expansion & Gate 1 (FourRoom Distractors):** Add `fourroom_jedajepa_l2/l3.yaml`, `cube_jedajepa_l2/l3.yaml`, and `ant_jedajepa_l2/l3.yaml` train/eval configs plus the FourRoom distractor false-trigger diagnostic in `scripts/probe_latents.py`, then verify Gate 1 (Arm `3` slow-space vs. Arm `5` raw-space).
4. **Full-Dataset 3-Seed Confirmation (Gates 3 & 4, Seeds 42/43/44):** Scale Arms `1a`, `1b`, `2`, `3` to full Push-T, FourRoom, Cube, and Visual AntMaze on A100/cluster GPUs; keep Phase 5 (Level-1 dynamic downshifting) deferred until Gate 3 clears.

---

## Push-T 5k Experiment Log Template

Record completed Kaggle `pusht-5k` runs here before promoting to full-dataset 3-seed confirmation on Colab `A100` / clusters:

| Date | Dataset | Arm | $L$ | Seed | Epochs | Success Rate (%) | Upper Replan Freq | Planner TFLOPs | L2/L3 `erank` | Contact Enrichment | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *TBD* | `pusht-5k` | `1b` | 3 | 42 | 5 | — | 1.00 | — | — | — | VarLoader control |
| *TBD* | `pusht-5k` | `3` | 3 | 42 | 5 | — | — | — | — | — | JedaJEPA Full ($\kappa=2.0$) |
