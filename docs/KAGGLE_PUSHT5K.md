# Running JedaJEPA on Google Colab (`L4` / `A100`) & Kaggle (`T4 x2`)

This guide covers running reproducible Push-T experiments on **Google Colab (`L4`/`A100`)** and **Kaggle (`T4 x2`)** using either the **official full Push-T benchmark (`quentinll/lewm-pusht`)** or the **5k subset (`Hanifanrn/pusht-5k`)**, with zero `HF_TOKEN` required.

> **Official H-JEPA Arm `1a` Reuse:** When evaluating on the full Push-T benchmark (`DATASET = "pusht_full"`), you **do not need to retrain Arm `1a` (Baseline H-JEPA)**. Set `ARM = "1a"`, `DATASET = "pusht_full"`, and `USE_OFFICIAL_ARM1A = True` (or `--use-official-arm1a`) to download the official pretrained checkpoint + `normalizer.pt` directly from `jepa-world-models/h-jepa` and run 50-task planning eval + Latent X-Ray for free on Kaggle `T4 x2`.
>
> **Step-Matched Full Push-T Runs:** Because `variable_length=true` recovers short episodes and samples clips closer to episode boundaries, ~4 epochs of Arm `1b`/`3` on full Push-T matches the optimizer-step budget of 9-epoch official Arm `1a` (or use `--max-steps` for exact step matching).

---

## Quick Start (Colab `L4`/`A100` & Kaggle `T4 x2`)

### Google Colab (`L4` / `A100`) — Recommended for Full Push-T Training (`Arm 1b`, `Arm 3`, …)
1. Open [`notebooks/colab/colab_pusht5k_jedajepa.ipynb`](../notebooks/colab/colab_pusht5k_jedajepa.ipynb) in Colab and select an **`L4`** or **`A100`** GPU runtime (`Cell 2` holds all editable settings: `DATASET = "pusht_full"`, `MAX_EPOCHS = 4`, etc.).
2. **Drive layout (no `HF_TOKEN` needed):**
   - `MyDrive/Document/research/data`: optional dataset cache; if `.h5` / `.zst` / `goal_offset_75_val.pt` are present, they are staged onto fast local SSD `/content/hjepa_data/{DATASET}/` via `--data-cache-dir` (never streamed directly over Drive FUSE). Otherwise, public HuggingFace datasets download anonymously directly to `/content/hjepa_data/{DATASET}/`.
   - `MyDrive/Document/research/jedaJEPA`: stores persistent `ckpts/` (symlinked from `/content/hjepa_data/{DATASET}/ckpts`) and clean `.zip` exports (`exports/`).
3. Run Cells 1–5 (`RUN_SMOKE_TEST = True` in Cell 2) to validate `pytest` + 100-step `bf16-mixed` throughput, then flip `RUN_SMOKE_TEST = False` and `RUN_FULL_TRAINING = True` in Cell 2.

### Kaggle (`T4 x2`) — Recommended for 2-GPU DDP Smoke Checks, Official Arm `1a` Eval & Kappa Sweeps
1. Create a new Kaggle Notebook and select **`GPU T4 x2`** under Accelerator, with **Internet ON** (no `HF_TOKEN` secret needed for public datasets or official checkpoints; optionally add `WANDB_API_KEY` only if `USE_WANDB = True`).
2. Upload or open [`notebooks/kaggle/kaggle_pusht5k_jedajepa.ipynb`](../notebooks/kaggle/kaggle_pusht5k_jedajepa.ipynb) (`NUM_WORKERS = 2` per rank = 4 total on Kaggle's 4-vCPU container; all editable config lives in Cell 2).
3. **Evaluate Official Arm `1a` (Zero Retraining):** In Cell 2, set `DATASET = "pusht_full"`, `ARM = "1a"`, `USE_OFFICIAL_ARM1A = True`, `RUN_SMOKE_TEST = False`, `RUN_FULL_TRAINING = True` to download and evaluate the official H-JEPA checkpoint (~17 min for 50 tasks on `T4 x2`).
4. **Or Run 2-GPU Smoke / Kappa Sweep:** Keep `DATASET = "pusht5k"` with `RUN_SMOKE_TEST = True` in Cell 2 for 2-GPU DDP checks, or attach a trained Colab/Kaggle checkpoint under `/kaggle/input/**` with `SKIP_TRAINING = True` + `KAPPA_SWEEP`.
5. **Results, Clean Zip & Timing Summary (Cells 7–8):** Cell 7 inspects `eval_*/metrics.yaml` + `latent_xray.json` (and optional `KAPPA_SWEEP`), and Cell 8 packages all clean outputs into `/kaggle/working/*_final.zip` followed by the full per-cell and total notebook timing breakdown.

---

## CLI Usage (`scripts/run_kaggle_pusht5k.py`)

The notebook delegates all orchestration to [`scripts/run_kaggle_pusht5k.py`](../scripts/run_kaggle_pusht5k.py), which you can also invoke directly from any shell:

```bash
# Smoke test (~5-10 min on T4 x2 at L=3, Arm 3 on pusht5k)
.venv/bin/python scripts/run_kaggle_pusht5k.py \
  --dataset pusht5k --arm 3 --levels 3 --seed 42 --smoke-test \
  --hjepa-home /tmp/hjepa_data/pusht5k --ckpts-dir /kaggle/working/ckpts \
  --pcie-container

# Evaluate official pretrained H-JEPA Arm 1a checkpoint (zero retraining, val_only download)
.venv/bin/python scripts/run_kaggle_pusht5k.py \
  --dataset pusht_full --arm 1a --levels 3 --seed 42 --use-official-arm1a \
  --hjepa-home /tmp/hjepa_data/pusht_full --ckpts-dir /kaggle/working/ckpts

# Train Arm 3 on official full Push-T (Colab 1x L4/A100, step-matched ~4 epochs)
.venv/bin/python scripts/run_kaggle_pusht5k.py \
  --dataset pusht_full --arm 3 --levels 3 --seed 42 --max-epochs 4 --devices 1 \
  --hjepa-home /content/hjepa_data/pusht_full \
  --ckpts-dir /content/drive/MyDrive/Document/research/jedaJEPA/ckpts

# Eval-only / kappa sweep on an existing checkpoint (writes to distinct eval_*_k_1.5/ dir)
.venv/bin/python scripts/run_kaggle_pusht5k.py \
  --dataset pusht_full --arm 3 --levels 3 --seed 42 --skip-training --skip-tests \
  --resume-ckpt /kaggle/input/my-run/pusht_full_arm3_l3_ep4_object.ckpt \
  --kappa 1.5 --num-eval 50 \
  --hjepa-home /tmp/hjepa_data/pusht_full --ckpts-dir /kaggle/working/ckpts

# Matched closed-loop frequency control: evaluate Arm 1b at receding_horizon=1 (writes eval_pusht_l3_rh1/)
.venv/bin/python scripts/run_kaggle_pusht5k.py \
  --dataset pusht_full --arm 1b --levels 3 --seed 42 --skip-training --skip-tests \
  --resume-ckpt /kaggle/input/my-run/pusht_full_arm1b_l3_ep4_object.ckpt \
  --receding-horizon 1 --num-eval 50 \
  --hjepa-home /tmp/hjepa_data/pusht_full --ckpts-dir /kaggle/working/ckpts
```

> **Sweep Directory Isolation:** Passing `--kappa`, `--receding-horizon`, or `--eval-tag` automatically suffixes the evaluation output directory (e.g., `eval_pusht_jedajepa_l3_k_neginf`, `eval_pusht_jedajepa_l3_k_1.5`, `eval_pusht_l3_rh1`), so resumable chunked evaluation never skips tasks using cached chunks from a different setting.

### Optional Checkpoint Backup & Logging

- **Local / Drive persistence:** Kaggle checkpoints and logs save to `/kaggle/working/ckpts/pusht5k/<model>/seed<seed>/` (symlinked from `$HJEPA_HOME/ckpts`), plus a clean `.zip` archive excluding `*_epoch_*_object.ckpt`, `*/checkpoints/last.ckpt`, and `*/lightning_resume/*`. Colab saves persistently to Google Drive (`Document/research/jedaJEPA/ckpts/` and `exports/`).
- **Optional dataset staging (`--data-cache-dir`):** Stage pre-downloaded `.h5` files from Google Drive or `/kaggle/input/...` onto fast local SSD before falling back to anonymous public HF downloads.
- **Weights & Biases:** Disabled (`WANDB_MODE=disabled`) by default; set `USE_WANDB = True` (or `--use-wandb`) with `WANDB_API_KEY` in Secrets to enable.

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
| ViT Grad Checkpointing (`auto`) | Enabled (`T4 < 20 GB`) | Off on `L4 24 GB` & `A100` (sparse-grad ViT) | Off on `24+ GB` GPUs |
| NCCL PCIe Guards (`P2P/SHM/IB=0`) | Enabled (`--pcie-container`) | Not applied (`devices=1`) | Not applied (NVLink intact) |
| `expandable_segments:True` | Stripped automatically under DDP | N/A | Stripped automatically under DDP |
| Eval Sharding | 2 parallel shards (`CUDA_VISIBLE_DEVICES=0,1`) | Single GPU | Configurable `+eval.num_shards` |
| Pipe-Safe Logging | Redirected to `train.log` / `eval_shard*.log` | Supported | Native stdout or log file |
