# JedaJEPA: Elastic-Interval Hierarchical JEPA — Technical & Implementation Specification

> **Project Name:** **`JedaJEPA`** (*jeda* — Indonesian for *interval / pause / gap*), reflecting variable-duration ($\Delta t$-conditioned) hierarchical jump intervals and surprise-triggered asynchronous replanning.
>
> **Instructions for Coding Agent:**
> * **Reference Codebase:** Clone and extend `git@github.com:kevinghst/H-JEPA.git`. Do not rewrite the repository from scratch; use the verified codebase symbol map and Phase 0 hardening checklist in Sections 2.1–2.2 and gate all additions cleanly behind Hydra configuration flags.
> * **Execution Discipline:** Execute Phases 0 through 5 strictly in order. Do not advance to the next phase until every automated exit criterion and unit test in the current phase passes.
> * **Multi-Runtime Portability:** All code must remain runtime-agnostic across **Google Colab (`L4` / `A100` full runs)**, **Kaggle (`T4 x2` fast test runs)**, and **standard Linux / SLURM clusters**—auto-adapting precision, device count, and activation checkpointing while keeping `GLOBAL_BATCH_SIZE = 128` invariant.

---

## 1. Executive Overview & Core Invariants

**JedaJEPA** extends **H-JEPA** (`git@github.com:kevinghst/H-JEPA.git`) by replacing fixed upper-level temporal strides ($s_\ell = 2$ on simulated benchmarks; $s_2 = 3$ on DROID) with **variable-duration ($\Delta t$-conditioned) hierarchical jump predictors**, **parameter-free slow-space surprise-biased segment sampling**, **exact-integer elastic planning**, and **surprise-triggered asynchronous replanning**.

Standard H-JEPA advances upper hierarchy levels on rigid clock ticks, which creates two structural bottlenecks: upper transitions cut arbitrarily across physical regime shifts (contact onset, slipping, corner turns, and subgoal arrivals), and fixed multi-level clip requirements discard short episodes at deeper hierarchies—dropping 42% of Push-T training transitions at $L = 3$. **JedaJEPA** resolves both issues by turning the temporal jump size $\Delta t$ (*jeda*) into an explicit conditioning input for upper-level action pooling and latent prediction while keeping all training tensors fixed-shape and rectangular.

### Non-Negotiable Architectural Invariants

Every modification to `git@github.com:kevinghst/H-JEPA.git` must preserve these four invariants:

* **Pointwise upper state encoders ($w_\ell = 1$):** Upper observation encoders $E^{(\ell)}$ remain action-free, single-frame 2-layer MLPs so standalone test-time goal images $o_{\text{goal}}$ encode cleanly bottom-up as $g^{(\ell)} = E^{(\ell)}(\dots E^{(1)}(o_{\text{goal}}))$ and imagined lower rollouts lift cleanly into upper latent spaces.
* **Pure 2-term simulated training objective:** On simulated benchmarks (FourRoom Distractors, Visual AntMaze, Push-T, OGBench Cube), training retains H-JEPA's exact two-term loss ($\mathcal{L}_{\text{pred}} + \lambda_\ell\,\text{SIGReg}$) with no EMA target network, no stop-gradient on state prediction targets, and no unablated Inverse Dynamics Modeling (IDM) loss added to simulated environments.
* **Rectangular masked tensor batching:** All training and planning tensors remain standard fixed-shape rectangular batches with boolean masks, requiring zero new external library dependencies and zero custom variable-length kernels.
* **Strict backward compatibility:** Setting $\Delta_{\min} = \Delta_{\max} = 2$, $\eta = 0$, fixed clip loading, and every-step replanning must mathematically recover baseline H-JEPA.

---

## 2. Grounded Reference Baseline (`git@github.com:kevinghst/H-JEPA.git`)

All model dimensions, optimization hyperparameters, and planning routines inherit from the published H-JEPA codebase:

* **Level-1 base world model (LeWM):** ViT-Tiny observation encoder $E^{(1)}$ using a single strided patch projection to produce a $16 \times 16$ patch grid, extracting only the global `[CLS]` token through a 1-hidden-layer BatchNorm MLP projector; on Visual AntMaze, the 256-d visual embedding is concatenated with a 128-d embedding of the 27-d proprioceptive state from a 2-layer MLP to form a 384-d state. Level 1 operates at a default frame skip of 5 environment steps per latent frame, with primitive action encoder $A^{(1)}$ embedding 5-step action blocks and causal AdaLN Transformer predictor $F^{(1)}$ (4 layers, 8 heads, width 192, FFN width 1024, context length $c_1 = 3$) followed by an output MLP projector.
* **Upper levels ($\ell \ge 2$):** Pointwise 2-layer MLP state encoder $E^{(\ell)}$ (hidden width 384 on simulated tasks; 768 on DROID), 1-layer Transformer macro-action pooler $A^{(\ell)}$ compressing intervening lower actions into a 4-d macro-action on simulated tasks (or an 8-d MLP projection on DROID), and causal AdaLN Transformer predictor $F^{(\ell)}$ with environment-specific depth and width shared across upper levels.
* **Training & regularization:** End-to-end joint training across all levels with global batch size 128 clips, AdamW, weight decay $10^{-3}$, 1% linear warmup + cosine decay, gradient clipping at $1.0$, native `bf16-mixed` on Ampere+ GPUs (or `16-mixed` on Turing/Pascal test GPUs), peak LR $5 \times 10^{-5}$ for Level 1 and $10^{-5}$ for upper levels, evaluated across 3 training seeds (42, 43, 44). Anti-collapse uses SIGReg ($M = 1024$ random unit projections, Epps–Pulley normality test, uniform $\lambda_{\text{sig}}$ across levels within each environment).
* **Shared gradient-based planner:** Top-down receding-horizon optimization using AdamW for up to 90 iterations with early stopping; Level 1 initializes from a standard Gaussian in normalized action space and scores the final 2 predicted states; upper levels track a ring buffer of the last 4,000 training macro-actions, initialize from a fitted per-dimension Gaussian (with one candidate at the mean), clip candidates to the per-dimension 2nd–98th percentiles after each step, and score the final predicted state. Push-T and Cube include an action-consistency penalty ($\beta_1 = 0.2$) and upper-level Gaussian action noise ($\sigma = 0.01$); both are disabled on FourRoom and AntMaze.

Per-environment reference parameters inherited from H-JEPA:

| Parameter | FourRoom Distractors | Visual AntMaze | Push-T | OGBench Cube |
| :--- | :---: | :---: | :---: | :---: |
| Frame size / patch size | $224 / 14$ | $64 / 4$ | $224 / 14$ | $224 / 14$ |
| Command / proprioception dim | $2 / \text{n/a}$ | $8 / 27$ | $2 / \text{n/a}$ | $5 / \text{n/a}$ |
| Latent dimension $d$ | $192$ | $384$ | $192$ | $192$ |
| Upper predictor layers / heads | $4 / 8$ | $5 / 12$ | $6 / 16$ | $6 / 16$ |
| Upper predictor width / FFN width | $192 / 1024$ | $224 / 1536$ | $192 / 2048$ | $192 / 2048$ |
| SIGReg $\lambda$ (H-JEPA) | $0.18$ | $0.09$ | $0.09$ | $0.09$ |
| Training epochs | $7$ | $5$ | $9$ | $8$ |
| Action-consistency $\beta_1$ / upper noise | $0.0 / 0.0$ | $0.0 / 0.0$ | $0.2 / 0.01$ | $0.2 / 0.01$ |

### 2.1 Verified `kevinghst/H-JEPA` Codebase Symbol Map & Positional-Encoding Audit

A prior deep audit of `kevinghst/H-JEPA` established the exact module layout and positional-encoding semantics so Phase 0 can verify rather than rediscover them:

| Component | Upstream File & Exact Symbols | Direct Implication for `JedaJEPA` |
| :--- | :--- | :--- |
| **Hierarchical container** | `h_jepa/models/hjepa.py`: `HJEPA` (`encode_hierarchical`, `_draw_crops_and_level1_frames`, `_encode_level1`, `_random_crop_level_outputs`, `_draw_crop_start`) | Entry point for slow-space surprise scoring and rectangular variable-$\Delta t$ gathering across levels. |
| **Per-level JEPA & ring buffer** | `h_jepa/models/jepa.py`: `JEPA` (`encode`, `predict`, `rollout`, `criterion`, `get_cost`, `_chunk_temporal_info`, `_state_windows`, `_action_windows`, `configure_action_queue`, `_update_latent_action_queue`, `_load_from_state_dict`); `ProjectedEncoder`; `FusionEncoder`; `ProjectedPredictor` | `latent_action_queue` is a registered buffer initialized as `torch.empty(0, 0)` and dynamically resized—for per-$(\ell, \Delta t)$ buffers, **pre-allocate fixed-shape `(queue_size, A_emb)` tensors + an integer `queue_len` buffer** so PyTorch DDP `broadcast_buffers=True` and strict checkpoint reloads never mismatch shapes. |
| **Predictor & positional encoding** | `h_jepa/models/predictors/predictors.py`: `ARPredictor`; `h_jepa/models/module.py`: `Transformer`, `ConditionalBlock`, `Attention` | **Confirmed:** `ARPredictor.pos_embedding` is a **fixed-length learned `nn.Parameter(torch.randn(1, num_frames, input_dim))`** with `num_frames = history_size = 3` (not RoPE). Therefore, one-step surprise forecasts $\hat{z}_t^{(\ell-1)}$ on clips with $T_1 > 4$ **must** use batched causal sliding windows of width $c_{\ell-1} = 3$ under `no_grad`. `ConditionalBlock(x, c)` takes AdaLN conditioning `c` directly, making $\operatorname{Emb}_{\Delta t}^{(\ell)}(\Delta t_k)$ injection clean. |
| **Upper action pooler** | `h_jepa/models/encoders/seq_encoder.py`: `SequenceEncoder` (`step_mlp`, `pos`, `nn.TransformerEncoder`, `head`, `final_ln`) | Already accepts boolean `padding_mask` (`True = pad`) via `src_key_padding_mask`! Extending it for variable spans $\Delta t_k \in \{\Delta_{\min}, \dots, \Delta_{\max}\}$ only requires `max_chunk = delta_max`, adding $\operatorname{Emb}_{\text{act}}^{(\ell)}(\Delta t_k)$ before `head`, and masking indices $j \ge \Delta t_k$. |
| **ViT encoder factory** | `h_jepa/models/encoders/hf_vit.py`: `create_hf_vit` | Defaults to `use_mask_token=True` on simulated configs, creating 1 unused parameter (`mask_token`)—set `use_mask_token: false` (matching upstream `base/droid.yaml`). |
| **Loss, forward & training loop** | `h_jepa/loss.py` (`SIGReg`); `h_jepa/hjepa_utils.py` (`hjepa_forward`, `create_world_model`, `build_hjepa_param_groups`); `h_jepa/main_hjepa.py` (`GradClipModule`, `ResumableManager`, `run`) | Central wiring for masked $\mathcal{L}_{\text{pred}}$, valid-count-weighted masked DDP `SIGReg`, and rank-safe logging. |
| **HDF5 dataset** | `stable_worldmodel/data/dataset.py`: `HDF5Dataset` (`_setup_levels`, `_open`, `_load_slice_with_levels`, `_load_slice`, `merge_col`) | Fixed-span clip filtering lives in `self.clip_indices`; extend cleanly behind a `variable_length: true` flag. |
| **Planner & evaluation** | `h_jepa/planning_eval.py` (`run_planning_eval`, `_run_chunked_eval`); `h_jepa/hierarchical_solver.py` (`HierarchicalSolver`, `LevelCostModel`); `stable_worldmodel/solver/gd.py` (`GradientSolver`) | Runs under `with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):` (required for planning gradients through SDPA) and logs per-solve iteration counts in `planning_compute.json`. |

### 2.2 Mandatory Upstream `H-JEPA` Bug Fixes (Phase 0 Hardening Checklist)

Empirical multi-GPU runs on `kevinghst/H-JEPA` uncovered several genuine upstream bugs that silently corrupt DDP training, exhaust `/dev/shm`, or destroy I/O throughput on long clips. Patch **all** of these in Phase 0 before starting Phase 1:

1. **Broken DDP `SIGReg` projections, autograd violation & masked rank weighting (`h_jepa/loss.py`):**
   - Upstream drew `A = torch.randn(...)` independently per rank (averaging ECFs along different directions!), ran under AMP without `float32` protection, and called in-place `torch.distributed.all_reduce(ecf)` directly on `requires_grad=True` tensors (triggering PyTorch 2.7's `c10d::allreduce_` autograd fallback warning).
   - **Fix:** Wrap `SIGReg.forward` in `torch.amp.autocast(device_type=..., enabled=False)`, call `dist.broadcast(A, src=0)`, and synchronize `cos`/`sin` via a **single coalesced `with torch.no_grad():` `all_reduce`** + straight-through estimator (`cos = cos + (cos_global - cos.detach())`).
   - **Critical for `JedaJEPA` masked batches under DDP:** When variable-length clips yield different valid sample counts $n_r$ on each rank $r$, do **not** take an unweighted mean across ranks—reduce `[n_r * cos_r, n_r * sin_r]` and total count $N = \sum_r n_r$ so the global ECF equals the exact sample-weighted global average $(\sum_r n_r \hat{\phi}_r) / N$.
2. **Fork-unsafe `h5py` & 100× strided-hyperslab trap (`stable_worldmodel/data/dataset.py`):**
   - Close `self.h5_file` after `merge_col()` in `__init__`, reset handles in `__getstate__`, and track `_h5_pid` in `_open()` so forked DataLoader workers never share an HDF5 file descriptor.
   - **Do NOT use `dset[g_start:g_end:frameskip]`** on chunked HDF5 files—it triggers a 65–110× slower `libhdf5` scatter-gather path! Instead use per-frame indexed reads `np.stack([dset[k] for k in range(int(g_start), int(g_end), int(frameskip))], axis=0)` (~4× faster than contiguous+slice and ~400× faster than strided hyperslabs—essential when loading $T_1 = 13, 25, 49$ frames per clip).
3. **Eliminate unused `mask_token` for clean DDP (`base/{pusht,fourroom,ant,cube}.yaml`):**
   - Set `use_mask_token: false` in all simulated base configs so multi-GPU runs use standard `strategy=ddp` (`find_unused_parameters=False`) with zero unused-parameter warnings or graph-traversal overhead.
4. **Stop idle `val` DataLoader workers from exhausting `/dev/shm` (`h_jepa/main_hjepa.py`):**
   - Upstream copied `persistent_workers=True` and `prefetch_factor=8` to `val_cfg`, keeping idle `val` workers alive for the entire training run after sanity validation. At $T_1 = 13$–$25$, this pins **2–5 GB** of `/dev/shm` and RAM for nothing. Always set `val_cfg["persistent_workers"] = False` and cap `val_cfg["prefetch_factor"] = min(2, ...)` when `num_workers > 0`.
5. **LR warmup interval, CUDA syncs, AMP safety & disk hygiene (`main_hjepa.py`, `hjepa_utils.py`, `hjepa.py`):**
   - Step the LR scheduler on `"step"` (not `"epoch"`) whenever `warmup_ratio` is set.
   - Use `sync_dist=(stage != "fit")` in `self.log_dict` (cuts ~90% of per-step NCCL traffic with zero impact on gradients or `SIGReg`).
   - Draw random crop offsets in `HJEPA._draw_crop_start` on CPU (avoids a CUDA kernel + `.item()` sync every step).
   - Guard `level_loss.isnan()` under `16-mixed` fit so transient step-0 FP16 overflows are handled cleanly by `GradScaler` (only aborting after 5 consecutive non-finite steps, while keeping strict immediate checks under `bf16-mixed`, `32-true`, and validation).
   - Compute **uncentered RankMe** effective rank (`center=False` so constant-vector collapse reports `erank ≈ 1.0`) and throttle GPU SVD calls during `fit` to log steps (`step == 0`, `(step + 1) % log_every_n_steps == 0`, `is_last_batch`).
   - Guard `config.yaml` and `normalizer.pt` saves with `is_rank_zero` + atomic temp-file `os.replace`, and gate `spt.set(requeue_checkpoint=bool(os.environ.get("SLURM_JOB_ID")) and not resume_every)` so non-SLURM runs with `resume_every_n_steps=0` do not write a redundant `~266 MiB` `last.ckpt` every epoch.

---

## 3. Core Technical Specification (Phases 0–4: Elastic Levels $\ell \ge 2$)

In Phases 0–4, Level 1 remains fixed at 5 environment steps per latent frame so the base world model stays strictly comparable to baseline H-JEPA. Optional dynamic Level-1 step sizing is isolated in Phase 5.

### 3.1 Parameter-Free Slow-Space Causal Surprise

At every level transition $\ell - 1 \to \ell$ ($\ell \ge 2$), the lower-level predictor $F^{(\ell-1)}$ first computes strictly causal one-step latent forecasts $\hat{z}_t^{(\ell-1)}$ for all valid steps $t \ge 1$ in a single non-circular feedforward pass.

Measuring raw Level-1 prediction error ($\|z_t^{(1)} - \hat{z}_t^{(1)}\|_2$) breaks in environments with uncontrollable visual noise such as FourRoom Distractors, where a randomly teleporting blue dot spikes raw error on every teleport. To isolate controllable physical regime shifts (contact onset, slipping, corner turns) while ignoring exogenous distractors, project the lower-level prediction residual through the upper pointwise state encoder $E^{(\ell)}$ with gradients stopped:

$$u_t^{(\ell)} = \left\| \operatorname{sg}\!\left[ E^{(\ell)}\!\left(z_t^{(\ell-1)}\right) - E^{(\ell)}\!\left(\hat{z}_t^{(\ell-1)}\right) \right] \right\|_2$$

Because $E^{(\ell)}$ trains across multi-step horizons, it progressively discards uncontrollable fast distractors while retaining controllable ego and object state. At deeper transitions ($\ell \ge 3$), where step $t$ of level $\ell - 1$ spans a variable duration $\Delta t_{t-1}^{(\ell-1)}$, longer jumps naturally accumulate higher prediction error. Normalize $u_t^{(\ell)}$ by a running per-duration exponential moving average $\mu_{\Delta t}^{(\ell)} = \operatorname{EMA}(u^{(\ell)} \mid \Delta t)$ updated strictly over valid transitions:

$$\tilde{u}_t^{(\ell)} = \frac{u_t^{(\ell)}}{\mu_{\Delta t_{t-1}}^{(\ell)} + \epsilon}$$

* **Positional-encoding safety constraint (verified in Section 2.1):** Because `ARPredictor` in `kevinghst/H-JEPA` uses fixed-length learned positional embeddings tied to $c_{\ell-1} = 3$, one-step forecasts $\hat{z}_t^{(\ell-1)}$ across long training clips ($T_1 > 4$) **must** be computed using batched causal sliding windows of width $c_{\ell-1} = 3$ (under `no_grad` for surprise scoring) so $F^{(\ell-1)}$ never encounters out-of-distribution positions.

### 3.2 Surprise-Biased Rectangular Segment Sampling

To preserve fixed-shape rectangular tensors while concentrating upper-level transitions on high-surprise physical transitions, each batch item selects a fixed number of $n_\ell$ timestamp slots $0 = t_0 < t_1 < \dots < t_{n_\ell - 1}$ with step durations $\Delta t_k = t_{k+1} - t_k \in \mathcal{D}_\ell = \{\Delta_{\min}, \dots, \Delta_{\max}\}$:

1. Initialize $t_0 = 0$ and `valid_state[b, 0] = True`.
2. For each slot $k = 0, \dots, n_\ell - 2$, form the valid duration set $\mathcal{D}_{\text{valid}} = \{d \in \mathcal{D}_\ell \mid t_k + d < L_{\text{valid}}^{(b)}\}$ bounded by the clip's true non-padded episode length $L_{\text{valid}}^{(b)}$.
3. If $\mathcal{D}_{\text{valid}} = \emptyset$, clamp $t_{k+1} = t_k$, set placeholder $\Delta t_k = \Delta_{\min}$, and mark `valid_trans[b, k] = False` and `valid_state[b, k+1] = False`.
4. Otherwise, sample $\Delta t_k \in \mathcal{D}_{\text{valid}}$ from a convex mixture of uniform jump exploration and softmax-weighted slow-space surprise:

$$P(\Delta t_k = d) = (1 - \eta)\,\frac{1}{|\mathcal{D}_{\text{valid}}|} + \eta\,\frac{\exp(\tilde{u}_{t_k + d}^{(\ell)} / \tau_{\text{surp}})}{\sum_{d' \in \mathcal{D}_{\text{valid}}} \exp(\tilde{u}_{t_k + d'}^{(\ell)} / \tau_{\text{surp}})}$$

Set $t_{k+1} = t_k + \Delta t_k$, `valid_trans[b, k] = True`, and `valid_state[b, k+1] = True`.

Additional sampling rules:

* **Selective-abstraction guard ($\Delta_{\min} = 2$):** Using $\mathcal{D}_\ell = \{2, 3, 4\}$ by default guarantees every upper transition is strictly slower than the level below, preventing fast distractors or leg-pose oscillations from leaking into $E^{(\ell)}$. A dedicated ablation arm tests $\mathcal{D}_2 = \{1, 2, 3, 4\}$ with duration-weighted prediction MSE $w(\Delta t) = \Delta t / \bar{\Delta t}$ for fine contact precision on Push-T and Cube.
* **Warmup curriculum:** Hold $\eta = 0.0$ (pure uniform $\Delta t$ sampling) for the first $1{,}000$ optimizer steps while $E^{(\ell)}$ and $F^{(\ell-1)}$ establish basic dynamics and distractor suppression, then ramp $\eta$ linearly from $0.0 \to 0.7$ over steps $1{,}000 \to 2{,}500$ with $\tau_{\text{surp}} = 0.5$.

Default rectangular sequence budgets matching H-JEPA's 3 top-level transitions ($c_L = 3$):

| Hierarchy Depth | Max Level-1 Frames $T_1^{\max}$ (Env Steps) | Rectangular Slot Counts $(n_1, \dots, n_L)$ | Default Jump Sets $\mathcal{D}_\ell$ | Max Receptive Span (Env Steps) |
| :--- | :---: | :---: | :---: | :---: |
| $L = 2$ | $13$ ($61$ steps) | $(13, 4)$ | $\mathcal{D}_2 = \{2, 3, 4\}$ | $61$ (vs. $31$ in fixed H-JEPA) |
| $L = 3$ | $25$ ($121$ steps) | $(25, 10, 4)$ | $\mathcal{D}_2 = \{2, 3, 4\},\; \mathcal{D}_3 = \{2, 3\}$ | $121$ (vs. $61$ in fixed H-JEPA) |
| $L = 4$ *(stretch)* | $49$ ($241$ steps) | $(49, 18, 8, 4)$ | $\mathcal{D}_{2,3} = \{2, 3, 4\},\; \mathcal{D}_4 = \{2, 3\}$ | $241$ (vs. $121$ in fixed H-JEPA) |

### 3.3 Module Extensions Over H-JEPA

* **State Encoder $E^{(\ell)}$:** Completely unchanged pointwise 2-layer MLP applied to the gathered boundary states $z_{t_k}^{(\ell-1)}$.
* **Masked Variable-Span Action Pooler $A^{(\ell)}$:** Extends H-JEPA's 1-layer action-pooling Transformer (`SequenceEncoder`) to process variable-length action slices $\{a_{t_k}^{(\ell-1)}, \dots, a_{t_{k+1}-1}^{(\ell-1)}\}$ padded to fixed width $\Delta_{\max}$: add learned intra-span positional embeddings of length $\Delta_{\max}$, apply a boolean `key_padding_mask` for indices $j \ge \Delta t_k$, and add a learned discrete duration embedding $\operatorname{Emb}_{\text{act}}^{(\ell)}(\Delta t_k)$ to the pooled output prior to projecting to the 4-d macro-action $a_k^{(\ell)}$.
* **$\Delta t$-Conditioned Latent Predictor $F^{(\ell)}$:** Retains H-JEPA's exact AdaLN causal Transformer and output projector, modifying only the AdaLN conditioning input at step $k$ to sum the macro-action embedding with a learned discrete duration embedding:

$$c_k^{(\ell)} = \operatorname{MLP}_a^{(\ell)}\!\left(a_k^{(\ell)}\right) + \operatorname{Emb}_{\Delta t}^{(\ell)}\!\left(\Delta t_k\right)$$

Because $\Delta t_k$ is an explicit conditioning input rather than an inferred latent, no auxiliary duration-prediction head is required.
* **Per-Duration Macro-Action Statistics Buffer:** Replace the single 4,000-sample upper ring buffer with one **fixed-shape pre-allocated** 4,000-sample ring buffer `(4000, A_emb)` + integer `queue_len` buffer per pair $(\ell, \Delta t)$, updated strictly on `valid_trans == True` transitions and serialized cleanly into checkpoints (safe under DDP `broadcast_buffers=True`) so planner Gaussian initialization and 2nd–98th percentile clipping bounds match each jump duration.

### 3.4 Variable-Length Episode Loader & Masked 2-Term Joint Objective

* **Variable-Length Episode Loader:** Remove H-JEPA's fixed minimum-clip rejection filter that discards short episodes. Sample starting indices uniformly from any episode containing at least $T_{\min} = 4$ Level-1 frames (16 environment steps), extracting up to $T_1^{\max}$ frames via per-frame indexed HDF5 reads (Section 2.2), zero-padding trailing frames and actions beyond episode termination, and returning integer `valid_len` per sample.
* **Masked Prediction Loss ($\mathcal{L}_{\text{pred}}^{(\ell)}$):** Compute teacher-forced one-step MSE strictly over `valid_trans == True` transitions, normalized by the sum of valid weights ($w(\Delta t) = 1$ when $\Delta_{\min} = 2$; $w(\Delta t) = \Delta t / \bar{\Delta t}$ when $\Delta_{\min} = 1$). If a minibatch yields zero valid transitions at level $\ell$, return a zero scalar preserving the autograd graph without `NaN` division.
* **Masked SIGReg ($\text{SIGReg}(Z_{\text{valid}}^{(\ell)})$):** Evaluate per-timestep Epps–Pulley normality tests in `float32` only on timesteps whose valid sample count across the global batch satisfies $N_{\min} \ge 16$, averaging over valid timesteps (with valid-count-weighted rank aggregation under DDP); if sparse top-level slots in a small batch fall below $N_{\min}$, fall back to a single Epps–Pulley test over flattened valid embeddings `z[valid_state]`.
* **Effective Rank Health Monitoring:** Log uncentered RankMe effective rank ($\operatorname{erank}_{\min}$, `center=False`) across all hierarchy levels on validation epochs and fit log steps to detect any representation rank degradation early.

### 3.5 Test-Time Elastic Planning & Surprise-Triggered Replanning

1. **Pointwise Encoding:** Encode current observation $o_{\text{now}}$ and goal image $o_{\text{goal}}$ once bottom-up through $E^{(1)} \to \dots \to E^{(L)}$ to obtain $\{z_0^{(\ell)}\}$ and $\{g^{(\ell)}\}$.
2. **Parallel Duration-Schedule Pool (Zero Extra Planning FLOPs):** Partition H-JEPA's standard candidate budget $N_\ell$ at upper level $\ell$ evenly across $M = 8$ canonical elastic duration schedules $\mathcal{S}_\ell$ (adjusted in length to match each environment's base upper horizon $H_\ell$, replacing `2` with `1` in fine slots when evaluating the $\Delta_{\min} = 1$ ablation):
   * Uniform tempos: `[2, 2, 2, 2]`, `[3, 3, 3, 3]`, `[4, 4, 4, 4]`.
   * Fine-then-coarse (tight contact or corner exit, then cruise): `[2, 2, 4, 4]`, `[2, 3, 4, 4]`.
   * Coarse-then-fine (corridor traversal, then precise goal settling): `[4, 4, 2, 2]`, `[4, 3, 2, 2]`.
   * Mixed adaptive rhythm: `[3, 2, 3, 4]`.
3. **Budget-Aware Horizon Decay:** Let $R_{\text{rem}}^{(\ell-1)}$ be the remaining episode step budget expressed in Level $\ell - 1$ units. Truncate each candidate schedule $s^{(m)}$ to the longest prefix whose cumulative duration satisfies $\sum_{k=0}^{H_m - 1} \Delta t_k \le R_{\text{rem}}^{(\ell-1)}$ (retaining at least $H_m = 1$ whenever $R_{\text{rem}}^{(\ell-1)} \ge \Delta_{\min}$). When $R_{\text{rem}}^{(\ell-1)} < \Delta_{\min}$, skip level $\ell$ following H-JEPA's exact target-space rule (targeting the skipped upper goal space on AntMaze/FourRoom and the active level's space on Cube/Push-T).
4. **Top-Down Solve & Exact-Integer Handoff:** Optimize all $N_\ell$ candidate macro-action sequences in parallel via H-JEPA's AdamW solver (initializing and clipping each step $k$ using the ring buffer for $(\ell, \Delta t_k)$) to minimize terminal latent distance $\|\hat{z}_{H_m}^{(\ell)} - g^{(\ell)}\|_2^2$. The globally lowest-cost candidate $i^*$ hands down an **exact integer horizon** $H_{\ell-1} = \Delta t_0^*$, its first macro-action $a_0^{(\ell),*}$, and its first predicted subgoal $\hat{z}_1^{(\ell),*} = F^{(\ell)}(z_0^{(\ell)}, a_0^{(\ell),*}, \Delta t_0^*)$. Level $\ell - 1$ then solves H-JEPA's native objective over exact horizon $H_{\ell-1}$ (scoring the final $\min(2, H_1)$ states at Level 1 and final state at upper levels, with action-consistency weight $\beta_1 = 0.2$ on Push-T/Cube and $0$ on FourRoom/AntMaze).
5. **Closed-Loop Surprise-Triggered Asynchronous Replanning:** Execute Level 1 one action block (5 env steps) at a time while tracking elapsed chunk steps $e$:
   * After executing $a_{\text{exec}}^{(1)}$ and observing $o_t$, compute online slow-space surprise $u_t^{(2)} = \|E^{(2)}(z_t^{(1)}) - E^{(2)}(\hat{z}_t^{(1)})\|_2$.
   * Calibrate baseline surprise statistics $(\mu_u^{(2)}, \sigma_u^{(2)})$ offline on the validation split (zero test-time leakage).
   * **Hold upper subgoal** if $e < \Delta t_0^*$ **and** $u_t^{(2)} \le \mu_u^{(2)} + \kappa\,\sigma_u^{(2)}$ (default $\kappa = 2.0$): skip upper-level optimization and replan **only Level 1** over the remaining suffix horizon $H_1 = \Delta t_0^* - e$. When $\beta_1 > 0$, keep the $e$ already-executed Level-1 actions fixed in prefix slots $0 \dots e-1$ of $A^{(2)}(\cdot, \Delta t_0^*)$ while optimizing only the remaining $\Delta t_0^* - e$ suffix actions.
   * **Trigger full top-down replan** immediately if $u_t^{(2)} > \mu_u^{(2)} + \kappa\,\sigma_u^{(2)}$ (unexpected contact, block slip, or blind corner) **or** $e = \Delta t_0^*$ (scheduled event completion).

---

## 4. Phased Implementation Plan

Execute these phases strictly in sequence. Do not advance to the next phase until every exit criterion of the current phase passes automated verification.

### Phase 0: Repository Hardening & Baseline Verification

* **Objective:** Verify the symbol map in Section 2.1 against `git@github.com:kevinghst/H-JEPA.git`, apply all mandatory upstream bug fixes in Section 2.2, and confirm a clean baseline before adding `JedaJEPA` model logic.
* **Key Tasks:**
  * Apply all Section 2.2 patches (`SIGReg` DDP broadcast + coalesced straight-through `all_reduce` + `float32`, fork-safe per-frame `HDF5Dataset`, `use_mask_token: false`, non-persistent `val` loader, step-interval `warmup_ratio`, `sync_dist=(stage != "fit")`, CPU `_draw_crop_start`, `16-mixed` NaN guard, throttled uncentered RankMe `erank`, rank-0 atomic writes, SLURM-gated `requeue_checkpoint`, and sharded eval `+eval.num_shards` / `+eval.shard_idx`).
  * Verify `ARPredictor` fixed-length `pos_embedding` (`num_frames = 3`) and confirm loading of official HuggingFace checkpoints (`jepa-world-models/h-jepa`).
  * Run a 1-epoch smoke training and 2-task planning evaluation on FourRoom Distractors ($L = 2$) using unmodified baseline flags.
* **Exit Criteria:**
  * 2-rank `gloo` DDP unit test (`tmp_path`, 30s timeout) confirming zero `c10d::allreduce_` warnings, exact global-batch `SIGReg` gradient parity (`1e-5`), and clean `DDP(find_unused_parameters=False)` execution.
  * Unmodified baseline smoke run completes training and planning evaluation with zero errors or unused-parameter warnings.

### Phase 1: Variable-Length Episode Loader & Masked Training Foundation

* **Objective:** Resolve short-episode data starvation and build the mandatory **Arm 1b (Fixed-Stride H-JEPA + Variable-Clip Loader)** control.
* **Key Tasks:**
  * Implement the variable-length episode dataset and collation pipeline returning padded frames, padded primitive actions, and integer `valid_len` without dropping short episodes ($T_{\min} = 4$ Level-1 frames), using per-frame indexed HDF5 reads.
  * Implement masked teacher-forced MSE and valid-count-weighted masked DDP `SIGReg` (enforcing $N_{\min} \ge 16$ per timestep with flattened-valid fallback on sparse top-level slots).
  * Expose a config toggle switching between fixed-clip and variable-clip loading while keeping fixed stride $s_\ell = 2$ intact.
  * Wire per-level uncentered RankMe `erank_min` validation logging.
* **Exit Criteria:**
  * Unit test confirming 0% Push-T episode rejection at $L = 2$ and $L = 3$ (recovering the 42% lost transitions).
  * Unit test confirming zero `NaN` losses or gradients when 80% of a synthetic batch is shorter than the Level-3 minimum span.
  * Equivalence check: on full unpadded clips, masked MSE and masked DDP `SIGReg` match baseline H-JEPA losses and gradients within $10^{-5}$ (including uneven valid-row counts across 2 DDP ranks).
  * Smoke runs of Arm 1b on FourRoom $L = 2$ and Push-T $L = 3$ converge cleanly with stable `erank_min`.

### Phase 2: `JedaJEPA` $\Delta t$-Conditioned World Model & Slow-Space Surprise Sampler

* **Objective:** Implement the `JedaJEPA` model and surprise-biased rectangular segment sampling with strict causality and zero circular dependencies.
* **Key Tasks:**
  * Extend `SequenceEncoder` ($A^{(\ell)}$) with intra-span positional embeddings (`max_chunk = delta_max`), boolean `key_padding_mask`, and duration embedding $\operatorname{Emb}_{\text{act}}^{(\ell)}(\Delta t_k)$.
  * Extend $F^{(\ell)}$ AdaLN conditioning with $\operatorname{Emb}_{\Delta t}^{(\ell)}(\Delta t_k)$ and implement batched causal sliding-window one-step forecasting (width $c_{\ell-1} = 3$, `no_grad`) for $T_1 > 4$ surprise scoring.
  * Upgrade upper-level macro-action tracking to pre-allocated fixed-shape per-$(\ell, \Delta t)$ 4,000-sample ring buffers + `queue_len` counters serialized cleanly into checkpoints.
  * Implement parameter-free slow-space surprise $u_t^{(\ell)}$, per-duration running EMA normalization $\tilde{u}_t^{(\ell)}$ (for $\ell \ge 3$), and the rectangular surprise-biased segment sampler with linear warmup $\eta: 0.0 \to 0.7$.
  * Expose explicit config toggles for raw-space surprise (Arm 5) and duration-weighted MSE with $\Delta_{\min} = 1$ (Arm 6), plus optional ViT block gradient checkpointing (`use_reentrant=False`) for low-VRAM GPUs.
* **Exit Criteria:**
  * **Causality test:** Perturbing frame $t+1$ or action $t+1$ produces identically zero delta on $\hat{z}_{\le t}^{(\ell-1)}$ and $u_{\le t}^{(\ell)}$.
  * **Stop-gradient test:** Computing $u_t^{(\ell)}$ contributes zero gradient into $F^{(\ell-1)}$ and $E^{(\ell)}$.
  * **Pointwise goal-encoding test:** Encoding a standalone frame through $E^{(1)} \to \dots \to E^{(L)}$ matches encoding that frame inside a multi-frame batch.
  * **Backward-compatibility test:** Running with $\mathcal{D}_\ell = \{2\}$, $\eta = 0$, and full clips reproduces fixed-stride H-JEPA tensor shapes and transition alignments exactly.
  * **2-rank DDP & checkpoint round-trip test:** Verify 2-rank `gloo` DDP (`find_unused_parameters=False`) with per-$(\ell, \Delta t)$ ring buffers + saving/reloading checkpoints preserves all ring buffers and per-duration surprise EMAs cleanly.

### Phase 3: Elastic Hierarchical Planner & Surprise-Triggered Execution

* **Objective:** Implement parallel duration-schedule search, exact-integer subgoal handoff, and closed-loop surprise-triggered asynchronous replanning.
* **Key Tasks:**
  * Implement the $M = 8$ canonical elastic duration-schedule pool partitioned across H-JEPA's existing candidate count $N_\ell$ (matching baseline FLOP budget per solve).
  * Implement remaining-budget prefix truncation and H-JEPA's target-space skip rule when $R_{\text{rem}}^{(\ell-1)} < \Delta_{\min}$.
  * Wire per-$(\ell, \Delta t_k)$ Gaussian initialization and 2nd–98th percentile clipping inside the AdamW planner loop, along with $\min(2, H_1)$ terminal scoring at Level 1.
  * Implement offline validation calibration of $(\mu_u^{(2)}, \sigma_u^{(2)})$ and closed-loop surprise-triggered asynchronous replanning with threshold $\kappa$, including prefix-locked suffix optimization when $\beta_1 > 0$.
  * Instrument the planner to log per-episode upper-level replan frequency, per-solve GD iteration counts (`hit_max_iters`), total predictor forward/backward calls, and estimated planner TFLOPs.
* **Exit Criteria:**
  * **Exact-handoff test:** Every winning upper candidate with $\Delta t_0^* \in \mathcal{D}_\ell$ spawns a Level $\ell - 1$ solve of exact horizon $H_{\ell-1} = \Delta t_0^*$ with valid shapes for $\beta_1 = 0$ and $\beta_1 = 0.2$ (including mid-chunk suffix replanning at $e = 1, \dots, \Delta t_0^* - 1$).
  * **Budget-decay test:** Cumulative planned steps never exceed remaining episode steps and cleanly trigger level skipping near episode termination.
  * **Trigger test:** $\kappa = -\infty$ forces every-step top-down replanning; $\kappa = +\infty$ replans upper levels strictly at scheduled chunk completion ($e = \Delta t_0^*$); finite $\kappa$ triggers immediately on injected synthetic surprise spikes.

### Phase 4: Diagnostics, Offline Latent X-Ray & Unconfounded Core Validation

* **Objective:** Validate distractor immunity, selective abstraction, contact alignment, Push-T $L = 3$ rescue, planning-landscape optimizability, and compute-efficiency Pareto curves across the core ablation suite.
* **Key Tasks:**
  * **Fast Offline 3-in-1 Latent X-Ray + GD Landscape Audit (`scripts/probe_latents.py`):** Run zero-GPU-cost evaluation on frozen checkpoints over held-out validation HDF5 episodes:
    1. *Episode-disjoint closed-form `RidgeCV` state probing* (`R²` and variance-normalized `NMSE` on `pre_proj` and `post_proj` for ego vs. distractor on FourRoom, agent/block/orientation on Push-T, effector/block on Cube, and position/body state on AntMaze; preloading non-pixel columns once and preferring `cuda` else `cpu` in auto mode).
    2. *Multi-step open-loop rollout MSE & NMSE* across horizons $h = 1 \dots 20$ (plus per-$\Delta t$ upper jump accuracy).
    3. *Latent-to-spatial goal-distance monotonicity* (Pearson $r$ and Spearman $\rho$ across $\Delta t \in \{5, 15, 30, 50, 75\}$).
    4. *GD planning-landscape audit:* Compare true-action latent cost `cost_gt` vs. converged AdamW `GD_final`, initial action-gradient norm $\|\partial \mathcal{C}/\partial a\|$, planned vs. GT first-step direction cosine similarity, and `planning_compute.json` `hit_max_iters` fraction—essential because a sharper world model can reduce `cost_gt` dramatically yet stall flat GD in steeper local minima around maze doorways unless diagnosed explicitly.
  * Implement post-hoc 2-layer MLP representation probes reproducing H-JEPA variance-normalized MSE (NMSE) across levels.
  * Implement event-alignment diagnostics: **Distractor False-Trigger Rate** on FourRoom (trigger ratio on teleport vs. non-teleport frames) and **Contact-Surprise Precision / IoU** on Push-T and Cube (alignment between online $u_t^{(2)}$ spikes and ground-truth finger-to-object contact onset, slip, and release).
  * Execute staged training and evaluation across Arms 1a–6 following Gates 1–4 in Section 5.
* **Exit Criteria:**
  * All four Go/No-Go gates in Section 5.2 evaluated and logged with reproducible configs, offline Latent X-Ray + GD landscape reports, 3-seed metrics (seeds 42, 43, 44), and Success Rate vs. Planner TFLOPs Pareto tables.

### Phase 5 (Optional Extension): Surprise-Triggered Level-1 Dynamic Downshifting

* **Objective:** Extend temporal elasticity down to Level 1 ($\Delta t^{(1)} \in \{2, 5, 8\}$ real environment steps instead of fixed 5) strictly *after* Phases 0–4 clear all gates, targeting finer contact resolution on Push-T and OGBench Cube without multiplying ViT training compute or breaking upper-level physics.
* **Design Rules:**
  * **Zero extra ViT compute (uniform Level-1 sampling, $\eta_1 = 0$):** Sample $\Delta t_k^{(1)} \in \{2, 5, 8\}$ *before* image encoding so ViT-Tiny runs strictly once per selected frame (preserving $1\times$ training compute rather than encoding all intermediate raw frames).
  * **Masked sequence action encoder $A^{(1)}$ + $\Delta t$-weighted loss:** Upgrade $A^{(1)}$ from fixed 5-step concatenation to a lightweight masked 1-layer Transformer padded to $\Delta_{\max}^{(1)} = 8$ with duration embedding $\operatorname{Emb}_{\text{act}}^{(1)}(\Delta t^{(1)})$, and inject $\operatorname{Emb}_{\Delta t}^{(1)}(\Delta t^{(1)})$ into $F^{(1)}$'s AdaLN conditioning. Weight Level-1 prediction MSE by $\Delta t^{(1)} / 5$ to prevent lazy static-copy shortcuts on short $\Delta t^{(1)} = 2$ steps.
  * **Real-elapsed-step conditioning for upper levels ($\ell \ge 2$):** Because variable Level-1 skips make child-slot counts ambiguous in physical time (e.g., 2 Level-1 steps can span 4 to 16 real steps), replace discrete child-slot embeddings in $F^{(2)}, F^{(3)}$ with a sinusoidal embedding of **cumulative real environment steps** $\Delta \tau_k^{(\ell)}$ spanned by each macro-transition.
  * **Simple execution via Surprise-Triggered Downshifting:** Avoid searching over variable-size raw action tensors during every Level-1 solve. Run Level 1 at its default gear ($\Delta t^{(1)} = 5$) during smooth motion, and automatically downshift Level 1 to its fine gear ($\Delta t^{(1)} = 2$) for a short cooldown window ($K_{\text{fine}} = 3$ control blocks) whenever online slow-space surprise $u_t^{(2)}$ crosses $\mu_u^{(2)} + \kappa\,\sigma_u^{(2)}$ (contact onset or slip).
* **Exit Criteria:**
  * Unit test confirming $1\times$ ViT forward count per clip (identical frame count to Phase 2) and exact cumulative real-step accounting $\Delta \tau_k^{(\ell)}$ across levels.
  * Paired-action sensitivity check on Push-T/Cube confirming $\Delta t^{(1)} = 2$ predictions diverge appropriately across different actions rather than collapsing to a static copy ($\hat{z}_{t+1} \approx z_t$).
  * Controlled comparison (Arm 7 vs. Arm 3) on Push-T and OGBench Cube ($L = 2, 3$) quantifying net contact-control gains from surprise-triggered Level-1 downshifting.

---

## 5. Unconfounded Ablation Matrix & Staged Go/No-Go Gates

### 5.1 Core Ablation Matrix

All arms retain H-JEPA's exact optimizer, epoch budget, latent widths, and 2-term loss ($\mathcal{L}_{\text{pred}} + \lambda_{\text{sig}}\,\text{SIGReg}$) for clean scientific attribution:

| Arm | Stride / Jump Set | Data Loader | Surprise Sampling $\eta$ | Replanning Mode | Scientific Claim Isolated |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1a. Baseline H-JEPA** | Fixed $s_\ell = 2$ (L1=5) | Fixed clip (drops short) | N/A | Every step | Published H-JEPA baseline (matched seeds / HF checkpoints) |
| **1b. Fixed + VarLoader** | Fixed $s_\ell = 2$ (L1=5) | Variable clip + mask | N/A | Every step | **Mandatory control:** isolates Push-T $L = 3$ starvation recovery from elastic horizons |
| **2. Uniform JedaJEPA** | $\mathcal{D}_\ell = \{2, 3, 4\}$ (L1=5) | Variable clip + mask | $\eta = 0.0$ | Every step | Isolates $\Delta t$-conditioned jump prediction + elastic schedule planning alone |
| **3. JedaJEPA (Full)** | $\mathcal{D}_\ell = \{2, 3, 4\}$ (L1=5) | Variable clip + mask | $\eta = 0.7$ (slow-space) | Surprise-triggered ($\kappa = 2.0$) | Full core method: surprise-biased training + exact-integer elastic planning + FLOP savings |
| **4. Pure-Peak JedaJEPA** | $\mathcal{D}_\ell = \{2, 3, 4\}$ (L1=5) | Variable clip + mask | $\eta = 1.0$ (hard peak bias) | Surprise-triggered ($\kappa = 2.0$) | Compares pure peak sampling vs. smooth $\eta = 0.7$ exploration mixture |
| **5. Raw-Surprise Control** | $\mathcal{D}_\ell = \{2, 3, 4\}$ (L1=5) | Variable clip + mask | $\eta = 0.7$ (raw $z^{(1)}$ error) | Raw surprise ($\kappa = 2.0$) | Proves slow-space projection $E^{(\ell)}$ is required to ignore FourRoom distractors |
| **6. Fine-Contact Variant** | $\mathcal{D}_2 = \{1, 2, 3, 4\}$ (L1=5) | Variable clip + mask | $\eta = 0.7$ ($\Delta t$-weighted) | Surprise-triggered ($\kappa = 2.0$) | Tests whether $\Delta_{\min} = 1$ aids Push-T/Cube contact without leaking distractors |
| **7. Phase 5 L1 Downshift** *(optional)* | $\Delta t^{(1)} \in \{2, 5, 8\}$, $\mathcal{D}_{\ge 2} = \{2, 3, 4\}$ | Variable clip + mask | $\eta_1 = 0,\; \eta_{\ge 2} = 0.7$ | Surprise-triggered + L1 downshift | Tests whether fine $\Delta t^{(1)} = 2$ control during contact spikes improves Push-T/Cube |

### 5.2 Staged Benchmark Rollout & Go/No-Go Gates

1. **Gate 1 — FourRoom Distractors ($L = 2, 3$, 1 seed first):**
   * *Distractor Immunity:* Arm 3's slow-space surprise trigger rate on distractor-teleport frames must stay within $1.15\times$ of background non-teleport frames, while Arm 5 (raw surprise) spikes sharply higher.
   * *Selective Abstraction:* Ego-position probe NMSE stays near $0$ across levels while distractor-position probe NMSE rises monotonically from Level 1 to Level 3. If Arm 6 ($\Delta_{\min} = 1$) leaks distractor state at Level 2, lock $\Delta_{\min} = 2$ for navigation benchmarks.
2. **Gate 2 — Push-T & OGBench Cube ($L = 2, 3$, 1 seed first):**
   * *Push-T $L = 3$ Rescue:* Arms 1b and 3 eliminate H-JEPA's $L = 3$ degradation, with Arm 3 matching or outperforming Arm 1b at lower planner TFLOPs.
   * *Physical Alignment:* Online $u_t^{(2)}$ spikes show statistically significant enrichment at contact onset and object slip relative to free-space arm motion.
3. **Gate 3 — 3-Seed Confirmation & Compute Pareto Sweep (Seeds 42, 43, 44):**
   * Complete 3-seed runs for Arms 1a, 1b, 2, and 3 on FourRoom, Push-T, and Cube ($L = 2, 3$).
   * Sweep $\kappa \in \{-\infty, 1.0, 1.5, 2.0, 3.0, +\infty\}$ on Arm 3 checkpoints to chart the **Success Rate vs. Planner TFLOPs Pareto frontier**.
4. **Gate 4 — Long-Horizon Scaling (Visual AntMaze $L = 2, 3$; $L = 4$ Stretch):**
   * Evaluate Arms 1a, 1b, and 3 on Visual AntMaze ($d = 384$, 5 epochs) to verify corridor-skipping schedules (`[4, 4, 4, 4]` down hallways vs. `[2, 2]` around turns) and planner FLOP reductions. Promote $L = 4$ only after $L = 3$ clears all stability and Pareto targets.
5. **Gate 5 — Optional Phase 5 Evaluation (Push-T & Cube $L = 2, 3$):**
   * Train and evaluate Arm 7 strictly after Gate 3 passes, confirming non-collapsing $\Delta t^{(1)} = 2$ action sensitivity and measuring net contact-control gains over Arm 3.

---

## 6. Explicit Scope Guardrails

Do **not** introduce any of the following during implementation:

* **No learned discrete boundary routers or jagged sequence packing:** Keep segment selection parameter-free and keep all training and planning batches strictly rectangular with boolean masks.
* **No top-down feedback injection into $F^{(\ell-1)}$:** Lower-level predictors stay strictly bottom-up and independent of upper-level states during both training and planning to prevent circular training dependencies and train–test conditioning mismatch.
* **No auxiliary duration-prediction heads or soft-arrival planning costs:** Jump durations $\Delta t_k$ (and real elapsed steps $\Delta \tau_k$ in Phase 5) are strictly conditioning inputs to $A^{(\ell)}$ and $F^{(\ell)}$, never predicted outputs.
* **No unablated IDM on simulated benchmarks:** Do not enable H-JEPA's DROID IDM loss on FourRoom, Push-T, Cube, or AntMaze in the main comparison arms.
* **No test-time weight updates:** World-model weights remain strictly frozen during planning evaluation.

---

## 7. Multi-Runtime Execution Playbook (Colab Full Runs, Kaggle Test Runs & Cluster CLI)

The codebase must remain **100% runtime-agnostic**—every feature is controlled by standard Hydra CLI flags (`main_hjepa.py`, `eval.py`, `scripts/probe_latents.py`) so the exact same code runs across Google Colab, Kaggle, and Linux/SLURM without platform-specific forks.

### 7.1 Runtime Tier Strategy

| Runtime Tier | Typical Hardware | Primary Role | Storage & Persistence Layout |
| :--- | :--- | :--- | :--- |
| **Kaggle** *(test runs)* | `T4 x2` (15 GB × 2, 12h cap) | Fast smoke tests, unit-test gates, 1-seed prototype ablations (`pusht-5k`, `antmaze-10k`, short epochs) | Datasets in `/tmp/hjepa_data` (`HJEPA_HOME`); symlink `ckpts -> /kaggle/working/ckpts`; `SKIP_TRAINING=True` resume from `/kaggle/input/**` |
| **Google Colab** *(full runs)* | `L4 24 GB` or `A100 40/80 GB` (1 GPU) | Full-dataset $L = 2, 3$ training ($T_1 = 13, 25$), native `bf16-mixed`, 3-seed sweeps (`42, 43, 44`) | Datasets on fast local SSD `/content/hjepa_data` (`HJEPA_HOME`); mount Google Drive and symlink `ckpts -> /content/drive/MyDrive/JedaJEPA/ckpts` so checkpoints & eval chunks survive disconnects |
| **Linux / SLURM** *(scale)* | Multi-GPU `A100`/`H100` (NVLink) | Full 3-seed matrices, $L = 4$ AntMaze stretch, DROID | Native `$HJEPA_HOME`; `SLURM_JOB_ID` automatically enables `spt` requeue checkpointing |

### 7.2 Adaptive Precision, `GLOBAL_BATCH_SIZE = 128` & Long-Clip VRAM Scaling

* **Exact `SIGReg` batch invariance:** Always fix `GLOBAL_BATCH_SIZE = 128` (`per_gpu_bs = 128 // actual_devices`) across 1-GPU Colab (`128/GPU`), 2-GPU Kaggle (`64/GPU`), and $N$-GPU clusters so `SIGReg`'s global batch scaling ($n = 128$) is strictly identical across platforms.
* **Auto-detected precision:** Detect native `bf16` via `torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported(including_emulation=False)` → select `bf16-mixed` on Colab `L4`/`A100`/clusters and `16-mixed` on Kaggle `T4`/`P100` or Colab Free `T4`.
* **Long-clip ViT VRAM budget (`224×224`, `global_bs = 128`):**
  * At $L = 2$ ($T_1 = 13$): `128 × 13 = 1,664` frames on 1 GPU (`~18–20 GB` uncheckpointed) or `64 × 13 = 832` frames/GPU on 2 GPUs (`~10–11 GB`).
  * At $L = 3$ ($T_1 = 25$): `128 × 25 = 3,200` frames on 1 GPU (`~36 GB` uncheckpointed) or `64 × 25 = 1,600` frames/GPU on 2 GPUs (`~20 GB`, OOM on 15 GB T4!).
  * **Rule:** Expose `level1.encoder.grad_checkpointing: auto | true | false`. On `A100 40/80 GB`, keep ViT checkpointing **off** for maximum throughput; automatically enable HF ViT block gradient checkpointing (`use_reentrant=False`, cutting ViT activation VRAM ~5× to `~6–8 GB/GPU`) whenever `gpu_vram_gb < 24` (T4/P100) or `gpu_vram_gb < 40 and T_1 >= 25` (L4 at $L = 3$), preserving exact `global_bs = 128`.

### 7.3 Hardened Multi-GPU DDP, Notebook & Evaluation Hygiene

* **Container-scoped NCCL guards (only when `actual_devices > 1` on PCIe containers such as Kaggle `T4 x2`):**
  * Set `NCCL_P2P_DISABLE=1`, `NCCL_SHM_DISABLE=1`, `NCCL_IB_DISABLE=1`, `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `PYTHONFAULTHANDLER=1`, `loader.prefetch_factor=2`, `+trainer.strategy=ddp`, and `+ddp_timeout_sec=600`.
  * **Never** set `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"` under DDP (documented PyTorch 2.x + NCCL deadlock trigger).
  * **Never** disable P2P/SHM globally on NVLink multi-GPU clusters or add DDP overhead on single-GPU Colab (`devices=1`).
* **Pipe-safe notebook execution & resumable evaluation:**
  * Redirect training and eval subprocess stdout/stderr to log files (`train.log`, `eval_shard*.log`) with `+trainer.enable_progress_bar=false`, polling `spt/runs/**/summary.json` (30s) and `chunks/tasks_*.json` (10s) so verbose logs never fill Jupyter's 64 KB stdout pipe.
  * Pass `hydra.output_subdir=null hydra.run.dir=.` to `eval.py` so multi-GPU eval shards (`+eval.num_shards=2 +eval.shard_idx={0,1}`) never race on Hydra's output directory.
  * Guard `uv venv` with `if not os.path.exists(VENV_PY):` for clean interactive reruns; exclude `*_epoch_*_object.ckpt`, `*/checkpoints/last.ckpt`, and `*/lightning_resume/*` from packaged `.zip` archives.
* **Pre-run gates & dataset transparency:**
  * Always run the `pytest` suite (including 2-rank `gloo` DDP tests using `tmp_path` + 30s timeout) before dataset download, and run a **3-minute smoke-test gate** (`MAX_EPOCHS=1`, `LIMIT_TRAIN_BATCHES=100`, `LIMIT_VAL_BATCHES=10`, `NUM_EVAL=2`) on any new config before launching multi-hour runs.
  * When prototyping on subset datasets (`pusht-5k`, `antmaze-10k`) on Kaggle, label them explicitly as subsets and run final publication claims on the official full datasets (`jepa-world-models/h-jepa`, `quentinll/lewm-cube`) on Colab `A100` or clusters.
