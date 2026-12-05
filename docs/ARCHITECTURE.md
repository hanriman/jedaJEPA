# JedaJEPA Architecture & Codebase Reference

This document maps the implemented **JedaJEPA** design onto exact files and symbols in this repository.

## Core Architectural Invariants

1. **Pointwise upper state encoders ($w_\ell = 1$):** Upper encoders $E^{(\ell)}$ remain single-frame 2-layer MLPs (`ResidualLatentMLP`), so standalone goal frames encode identically bottom-up as $g^{(\ell)} = E^{(\ell)}(\dots E^{(1)}(o_{\text{goal}}))$.
2. **Pure 2-term simulated training objective:** Retains H-JEPA's exact $\mathcal{L}_{\text{pred}} + \lambda_\ell\,\text{SIGReg}$ objective on simulated benchmarks — no EMA target network, no stop-gradient on prediction targets, no unablated IDM.
3. **Rectangular masked tensor batching:** All training and planning tensors are fixed-shape rectangular tensors paired with boolean masks (`valid_state_{l}`, `valid_trans_{l}`, `padding_mask`).
4. **Strict backward compatibility:** With `elastic.enabled=false` and `variable_length=false`, baseline H-JEPA runs unmodified. With `delta_min=delta_max=2`, `eta_target=0.0`, and full clips, JedaJEPA matches fixed-stride H-JEPA boundary alignments `[0, 2, 4, 6]`.

---

## System Dataflow

```mermaid
flowchart TD
    D["HDF5Dataset (variable_length=true, per-frame reads)"] --> L1["Level 1: ViT-Tiny E^(1) + A^(1) + F^(1)"]
    L1 --> S2["Slow-Space Causal Surprise u_t^(2)<br/>no_grad sliding window (c=3)"]
    S2 --> P2["Rectangular Surprise-Biased Sampler<br/>slots n_2, Delta_2 in {2,3,4}, eta warmup"]
    P2 --> U2["Level 2: Pointwise E^(2), Masked A^(2)(Delta_2), AdaLN F^(2)(Delta_2)<br/>Per-(l, Delta_t) Ring Buffers"]
    U2 --> S3["EMA-Normalized Surprise u_tilde_t^(3)"]
    S3 --> P3["Level 3 Sampler (n_3=4, Delta_3 in {2,3})"]
    P3 --> U3["Level 3: Pointwise E^(3), Masked A^(3)(Delta_3), AdaLN F^(3)(Delta_3)"]
    L1 --> LOSS["Valid-Bounded 4-Slot Crop + Masked MSE + Valid-Weighted DDP SIGReg"]
    U2 --> LOSS
    U3 --> LOSS
```

---

## Module & Symbol Map

### 1. Data Loading (`stable_worldmodel/data/dataset.py`, `h_jepa/data.py`)
- `HDF5Dataset`:
  - **Fork safety:** Closes `self.h5_file` after `merge_col()` in `__init__`, clears handles in `__getstate__`, and tracks `_h5_pid = os.getpid()` inside `_open()`.
  - **Per-frame reads:** Replaces slow `libhdf5` strided hyperslabs with `np.stack([dset[k] for k in range(g_start, g_end, frameskip)], axis=0)`.
  - **Variable-length loading (`variable_length=True`):** Keeps every episode with $\ge T_{\min}=4$ Level-1 frames (16 env steps at `frameskip=5`), normalizes valid steps first, then zero-pads trailing frames/actions up to `max_level1_frames` (`13` at $L=2$, `25` at $L=3$, `49` at $L=4$) and returns integer `valid_len`.

### 2. Loss, Regularization & Health Metrics (`h_jepa/loss.py`, `h_jepa/hjepa_utils.py`)
- `SIGReg`:
  - Runs strictly in `float32` (`autocast(enabled=False)`), broadcasts random projection matrix `A` from rank 0, and syncs `[cos_sum, sin_sum]` + `n_global` via a single coalesced `no_grad` `all_reduce`.
  - Uses a `world_size / n_global` straight-through estimator so DDP's `1 / world_size` gradient average yields exact global-batch gradient parity even when ranks have unequal valid sample counts.
  - Enforces per-timestep $N_{\min} \ge 16$ across the global batch, falling back to flattened valid embeddings `proj[valid_mask]` on sparse top-level slots.
- `masked_mse_loss`: Normalizes strictly over `valid_mask == True` with optional duration weights ($w(\Delta t) = \Delta t / \bar{\Delta t}$ for Arm 6); returns `pred.sum() * 0.0` (preserving autograd graph without `NaN`) when a minibatch has zero valid transitions.
- `rankme_effective_rank(z, center=False)`: Uncentered RankMe effective rank (reports `erank ≈ 1.0` on constant-vector collapse), throttled during `fit` to log steps.

### 3. Elastic World Model (`h_jepa/models/`)
- `h_jepa/models/encoders/hf_vit.py`: `create_hf_vit(..., use_mask_token=False, grad_checkpointing="auto")`; `should_enable_vit_grad_checkpointing` enables `use_reentrant=False` gradient checkpointing on `<20 GB` GPUs (15 GB T4 / 16 GB P100), keeping it off on 24 GB `L4` and `A100` thanks to sparse-grad ViT bounding grad-tracked frames to `<= 12` per clip.
- `h_jepa/models/encoders/seq_encoder.py`: `SequenceEncoder` accepts `delta_min`, `delta_max`, boolean `padding_mask` (`j >= delta_t`), and adds learned $\operatorname{Emb}_{\text{act}}^{(\ell)}(\Delta t_k)$ to the pooled `[CLS]` token prior to `head`.
- `h_jepa/models/predictors/predictors.py`: `ARPredictor` adds learned $\operatorname{Emb}_{\Delta t}^{(\ell)}(\Delta t_k)$ to AdaLN conditioning $c_k^{(\ell)}$ while preserving its fixed-length `pos_embedding` (`num_frames = 3`).
- `h_jepa/models/jepa.py`:
  - `ProjectedPredictor.forward(..., valid_mask=...)`: Runs the `nn.BatchNorm1d` output projector strictly on `valid_mask == True` transitions (handling 0/1-valid edge cases without corrupting BN running stats or breaking DDP autograd graphs).
  - `JEPA.predict_one_step_sliding`: Strictly causal, `no_grad` batched sliding-window one-step forecasts of width $c_{\ell-1} = 3$ for clips with $T > 4$.
  - Pre-allocated fixed-shape ring buffers for both elastic (`latent_action_queues`, `lens`, `ptrs` per $(\ell, \Delta t)$) and non-elastic (`latent_action_queue`, `len`, `ptr` for Arm 1a/1b) models, updated in-place on `valid_trans == True` (safe under DDP `broadcast_buffers=True`, strict checkpoint reload, and legacy upstream HF checkpoints via `_load_from_state_dict`).
  - `JEPA.rollout(..., delta_schedule=...)` and `JEPA.criterion` supporting per-candidate terminal index `schedule_len[s]`.
- `h_jepa/models/hjepa.py`:
  - `HJEPA._encode_level1(..., valid_mask=..., encode_actions=..., eval_mode=...)`: Packs strictly `valid_mask == True` frames before running ViT + `BatchNorm1d` projector and scatters back into `(B, T, D)`.
  - Two-pass sparse-grad ViT (`encode_hierarchical` when `sparse_level1_encode=True`): Runs dense `no_grad` (`eval_mode=True`) ViT + causal surprise + segment sampling (skipped completely when `eta == 0` and outside the 100-step EMA warmup lead window), pre-draws valid-bounded crop starts, traces `needed_slots[L..1]` top-down via `scatter_add_`, and runs differentiable ViT & upper encoders strictly on the $\le 12$ unique kept frames per clip (matched with sparse kept-frame ViT on Arm `1b` for identical `BatchNorm1d` treatment).
  - `HJEPA.compute_slow_surprise`: Parameter-free slow-space surprise $u_t^{(\ell)} = \|\operatorname{sg}[E^{(\ell)}(z_t^{(\ell-1)}) - E^{(\ell)}(\hat{z}_t^{(\ell-1)})]\|_2$ (plus `surprise_mode="raw"` for Arm 5) and registered per-duration EMA buffers `surprise_ema_l{level}` for $\ell \ge 3$.
  - `HJEPA._sample_elastic_segments`: Rectangular surprise-biased segment sampler with linear warmup $\eta: 0.0 \to 0.7$ over steps `1000 -> 2500` ($\tau_{\text{surp}} = 0.5$).
  - `HJEPA._valid_bounded_crop_level_outputs`: Per-sample valid-bounded random 4-slot crop for lower levels ($\ell < L$) so `ARPredictor` stays at `history_size = 3` and T4 VRAM stays bounded.

### 4. Elastic Planner & Surprise-Triggered Replanning (`h_jepa/hierarchical_solver.py`, `stable_worldmodel/solver/gd.py`, `h_jepa/surprise_calibration.py`)
- `build_elastic_schedule_pool`: Partitions $N_\ell$ candidates evenly across $M = 8$ canonical elastic schedules with remaining-budget prefix truncation and returns `None` (triggering H-JEPA's exact level-skip rule) when $R_{\text{rem}}^{(\ell-1)} < \Delta_{\min}$.
- `GradientSolver`: Per-$(\ell, \Delta t_k)$ Gaussian init (with the first candidate of every distinct schedule template initialized at its exact prior mean) and 2nd–98th percentile clipping from ring buffers; records `hit_max_iters`, `predictor_fwd_calls`, `predictor_bwd_calls`, `predictor_tflops`, and `estimated_tflops` (excluding embedding lookup tables and including `action_embed` + active upper projections) in `planning_compute.json`.
- `HierarchicalSolver._solve_elastic`: Enforces `num_envs == 1` (`eval.chunk_size=1`), performs exact-integer handoff ($H_{\ell-1} = \Delta t_0^*$) with `upper_anchored` propagation, closed-loop block-by-block surprise check against offline-calibrated $\mu_u^{(2)} + \kappa \sigma_u^{(2)}$, prefix-locked & `schedule_len`-aware suffix action cost in `LevelCostModel._encode_actions_up` when $\beta_1 > 0$, and per-step telemetry in `replan_telemetry.json`.
- `SurpriseCalibrationCallback` & `planning_eval._attach_surprise_calibration`: Auto-calibrates $(\mu_u^{(2)}, \sigma_u^{(2)})$ on the validation split at the end of training (capped at `max_batches=64` by default to prevent DDP teardown timeouts), isolates mode-specific stats (`surprise_stats.json` for `slow`, `surprise_stats_raw.json` for `raw`), and lazily computes & caches them using deterministically shuffled validation batches (including merged `proprio` on AntMaze) during standalone `eval.py` if absent.

### 5. Training & Evaluation Entrypoints
- `h_jepa/main_hjepa.py`: Auto-precision (`bf16-mixed` / `16-mixed` / `32-true`), `global_batch_size` splitting, non-persistent `val` loader, step-interval warmup, atomic rank-0 artifact saves, SLURM-gated requeue checkpointing, `+ddp_timeout_sec`.
- `h_jepa/planning_eval.py`: Sharded chunk evaluation (`+eval.num_shards`, `+eval.shard_idx`) with atomic chunk writes and automatic aggregation once all shards complete.
- `scripts/probe_latents.py`: Offline 3-in-1 Latent X-Ray + GD landscape audit + Push-T contact-surprise enrichment.
