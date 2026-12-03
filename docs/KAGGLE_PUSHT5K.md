# Running JedaJEPA on Kaggle (`T4 x2`) with `Hanifanrn/pusht-5k`

This guide covers running fast, reproducible Push-T **5k subset** (`Hanifanrn/pusht-5k`) experiments on **Kaggle `T4 x2`**, as well as moving seamlessly to **Google Colab (`L4`/`A100`)** or **Linux/SLURM** clusters with the exact same codebase.

> **Dataset Transparency:** `Hanifanrn/pusht-5k` is an episode-sampled 5,000-episode subset of Push-T (`pusht_expert_train.h5` = 9.1 GiB, `pusht_expert_val.h5` = 15.5 MiB, with `block_ori` included). All Kaggle runs are automatically labeled `pusht5k_*` so subset prototypes are never confused with full-dataset runs.

---

## Quick Start (Kaggle Notebook)

1. Create a new Kaggle Notebook and select **`GPU T4 x2`** under Accelerator, with **Internet ON**.
2. Open **Add-ons → Secrets** and add your HuggingFace token as `HF_TOKEN` (and optionally `WANDB_API_KEY` if you later enable `USE_WANDB = True`).
3. Upload or open [`notebooks/kaggle_pusht5k_jedajepa.ipynb`](../notebooks/kaggle_pusht5k_jedajepa.ipynb).
4. **Step 1 — Test & Smoke Gate (Cell 4):** Keep the default Cell 1 settings (`RUN_PYTEST_GATE = True`, `RUN_SMOKE_TEST = True`, `RUN_FULL_TRAINING = False`, `ARM = "3"`, `LEVELS = 3`) and run all cells. Cell 4 runs:
   - Full `pytest` suite (including 2-rank `gloo` DDP tests) **before** downloading the 9.1 GiB training file.
   - SHA-256 verified download of `Hanifanrn/pusht-5k` to `/tmp/hjepa_data` (`HJEPA_HOME`) + Push-T 50-task eval trajectories.
   - 100-step 2-GPU DDP smoke training (`64/GPU` = `128` global batch, `16-mixed`, auto ViT gradient checkpointing), 2-task sharded planning eval, and offline Latent X-Ray (`scripts/probe_latents.py`).
5. **Step 2 — Actual Full Training Runs (Cell 5):** Switch `RUN_SMOKE_TEST = False` and `RUN_FULL_TRAINING = True` in Cell 1, and run:
   - **Arm `"3"` (`JedaJEPA Full`, $L=3$, `MAX_EPOCHS=5`)**
   - **Arm `"1b"` (`Fixed Stride + VarLoader Control`, $L=3$, `MAX_EPOCHS=5`)**
   - Optionally compare **Arm `"1a"` (Baseline H-JEPA)** and **Arm `"2"` (Uniform JedaJEPA)**, or bump `MAX_EPOCHS = 9` for full upstream Push-T epochs.
6. **Step 3 — Results, Clean Zip & Timing Summary (Cells 6–7):** Every cell logs start/end wall-clock timestamps and elapsed duration; Cell 6 inspects `eval_*/metrics.yaml` + `latent_xray.json` (and optional `KAPPA_SWEEP`), and Cell 7 packages all clean outputs into `/kaggle/working/*_final.zip` followed by the full per-cell and total notebook timing breakdown.

---

## CLI Usage (`scripts/run_kaggle_pusht5k.py`)

The notebook delegates all orchestration to [`scripts/run_kaggle_pusht5k.py`](../scripts/run_kaggle_pusht5k.py), which you can also invoke directly from any shell:

```bash
# Smoke test (~10-15 min on T4 x2 at L=3, Arm 3)
.venv/bin/python scripts/run_kaggle_pusht5k.py \
  --arm 3 --levels 3 --seed 42 --smoke-test \
  --hjepa-home /tmp/hjepa_data --ckpts-dir /kaggle/working/ckpts \
  --pcie-container

# 5-epoch prototype run on T4 x2 (L=3, Arm 3)
.venv/bin/python scripts/run_kaggle_pusht5k.py \
  --arm 3 --levels 3 --seed 42 --max-epochs 5 --num-eval 50 \
  --hjepa-home /tmp/hjepa_data --ckpts-dir /kaggle/working/ckpts \
  --pcie-container

# Eval-only / kappa sweep on an existing checkpoint (writes to distinct eval_*_k_1.5/ dir)
.venv/bin/python scripts/run_kaggle_pusht5k.py \
  --arm 3 --levels 3 --seed 42 --skip-training --skip-tests \
  --resume-ckpt /kaggle/input/my-run/pusht5k_arm3_l3_ep5_object.ckpt \
  --kappa 1.5 --num-eval 50 \
  --hjepa-home /tmp/hjepa_data --ckpts-dir /kaggle/working/ckpts

# Matched closed-loop frequency control: evaluate Arm 1b at receding_horizon=1 (writes eval_pusht_l3_rh1/)
.venv/bin/python scripts/run_kaggle_pusht5k.py \
  --arm 1b --levels 3 --seed 42 --skip-training --skip-tests \
  --resume-ckpt /kaggle/input/my-run/pusht5k_arm1b_l3_ep5_object.ckpt \
  --receding-horizon 1 --num-eval 50 \
  --hjepa-home /tmp/hjepa_data --ckpts-dir /kaggle/working/ckpts
```

> **Sweep Directory Isolation:** Passing `--kappa`, `--receding-horizon`, or `--eval-tag` automatically suffixes the evaluation output directory (e.g., `eval_pusht_jedajepa_l3_k_neginf`, `eval_pusht_jedajepa_l3_k_1.5`, `eval_pusht_l3_rh1`), so resumable chunked evaluation never skips tasks using cached chunks from a different setting.

### Optional Checkpoint Backup & Logging

- **Local by default:** Checkpoints and logs save to `/kaggle/working/ckpts/pusht5k/<model>/seed<seed>/` (symlinked from `$HJEPA_HOME/ckpts`), plus a clean `.zip` archive excluding `*_epoch_*_object.ckpt`, `*/checkpoints/last.ckpt`, and `*/lightning_resume/*`. Cell 7 also exports `/kaggle/working/<model>_seed<seed>_final.zip` (including any `KAPPA_SWEEP` evaluation directories).
- **HuggingFace Hub backup:** Set `PUSH_CKPT_TO_HF = True` (or `--push-hf-repo Hanifanrn/jedajepa-pusht5k-ckpts`) to upload final checkpoints, normalizers, `surprise_stats.json`, eval metrics, and `latent_xray.json`.
- **Weights & Biases:** Disabled (`WANDB_MODE=disabled`) by default; set `USE_WANDB = True` (or `--use-wandb`) with `WANDB_API_KEY` in Kaggle Secrets to enable.

### Monitoring & Runtime Budgeting (`T4 x2`)

- **Offline log polling:** When `USE_WANDB = False`, Lightning writes per-step metrics (`fit/loss`, `erank_min_level*`) to `lightning_logs/version_0/metrics.csv`, while `spt/runs/**/summary.json` retains only its 7 startup metadata keys. Seeing `summary keys=7` in `[poll]` is normal—tail `train.log` or inspect `metrics.csv` to view live step losses (`+ddp_timeout_sec=600` automatically aborts if DDP ever stalls).
- **Sizing `MAX_EPOCHS` from the smoke gate:** On `pusht-5k` with `variable_length=true`, 1 epoch is ~3,700 optimizer steps. Multiply Cell 4's measured 100-step elapsed time by `~37` per epoch to choose a `MAX_EPOCHS` that fits comfortably inside Kaggle's 12-hour limit (or move 5–9 epoch runs to Colab `L4`/`A100`).
- **Pre-flight Arm `1b` check:** Run one quick smoke pass with `ARM = "1b"`, `LEVELS = 3` alongside Arm `3` to verify fixed-shape non-elastic ring-buffer sync on real 2×T4 NCCL before launching multi-hour training.

---

## Multi-Runtime Portability & Safety Guards

| Setting | Kaggle `T4 x2` (`--pcie-container`) | Colab `L4` / `A100` (1 GPU) | Linux / SLURM Cluster |
| :--- | :--- | :--- | :--- |
| Global Batch Size | `128` (`64 / GPU`) | `128` (`128 / GPU`) | `128` (`128 / N GPUs`) |
| Precision (`trainer.precision=auto`) | `16-mixed` (auto) | `bf16-mixed` (auto) | `bf16-mixed` (auto) |
| ViT Grad Checkpointing (`auto`) | Enabled (`T4 < 24 GB`) | `L4`: on at $L=3$; `A100`: off | Off on `40/80 GB` GPUs |
| NCCL PCIe Guards (`P2P/SHM/IB=0`) | Enabled (`--pcie-container`) | Not applied (`devices=1`) | Not applied (NVLink intact) |
| `expandable_segments:True` | Stripped automatically under DDP | N/A | Stripped automatically under DDP |
| Eval Sharding | 2 parallel shards (`CUDA_VISIBLE_DEVICES=0,1`) | Single GPU | Configurable `+eval.num_shards` |
| Pipe-Safe Logging | Redirected to `train.log` / `eval_shard*.log` | Supported | Native stdout or log file |
