# JedaJEPA Documentation

**JedaJEPA** (*jeda* — Indonesian for *interval / pause / gap*) extends [`kevinghst/H-JEPA`](https://github.com/kevinghst/H-JEPA) with variable-duration ($\Delta t$-conditioned) hierarchical jump predictors, parameter-free slow-space surprise-biased segment sampling, exact-integer elastic planning, and surprise-triggered asynchronous replanning.

## Documentation Index

| Document | Purpose |
| :--- | :--- |
| [jedaJEPA.md](jedaJEPA.md) | Complete technical & phased implementation specification (Phases 0–5, invariants, Go/No-Go gates, multi-runtime rules). |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Grounded implementation reference: exact module/symbol map, tensor shapes, masked DDP `SIGReg`, slow-space surprise, and elastic planner flow. |
| [KAGGLE_PUSHT5K.md](KAGGLE_PUSHT5K.md) | End-to-end guide to running `Hanifanrn/pusht-5k` experiments on Kaggle `T4 x2` (and Colab `L4`/`A100` / Linux clusters). |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Unconfounded ablation matrix (Arms `1a–6`), exact Hydra CLI commands, offline Latent X-Ray (`scripts/probe_latents.py`), and result tracking tables. |
| [AUDIT_FIXES.md](AUDIT_FIXES.md) | Technical audit findings and remediation log (planner subgoal cost, Level-2 surprise EMA, calibration lookup, validation `eta`, TFLOPs, FP16 guards). |
| [DEVELOPMENT.md](DEVELOPMENT.md) | Local `uv` workflow, automated test suite (35 tests including 2-rank `gloo` DDP), linting, and upstream git hygiene. |
| [RESULTS.md](RESULTS.md) | Upstream published H-JEPA baseline numbers for reference. |
| [SLURM.md](SLURM.md) | Upstream SLURM cluster launch notes. |

## Implementation Status

- **Phase 0 (Hardening & Baseline):** Complete & verified (`tests/test_phase0_hardening.py`).
- **Phase 1 (Variable-Length Episode Loader & Masked Training / Arm 1b):** Complete & verified (`tests/test_phase1_varloader.py`).
- **Phase 2 ($\Delta t$-Conditioned World Model & Slow-Space Surprise Sampler):** Complete & verified (`tests/test_phase2_jedajepa.py`).
- **Phase 3 (Elastic $M=8$ Planner & Surprise-Triggered Async Replanning):** Complete & verified (`tests/test_phase3_planner.py`).
- **Phase 4 (Diagnostics, Experimental-Validity Audit & Kaggle/Colab `pusht-5k` / Full Push-T Tooling):** `scripts/probe_latents.py`, `scripts/run_kaggle_pusht5k.py` (supporting `pusht5k`, `pusht_full`, `--max-steps`, and zero-retraining `--use-official-arm1a`), [`notebooks/kaggle/kaggle_pusht5k_jedajepa.ipynb`](../notebooks/kaggle/kaggle_pusht5k_jedajepa.ipynb), and [`notebooks/colab/colab_pusht5k_jedajepa.ipynb`](../notebooks/colab/colab_pusht5k_jedajepa.ipynb) (separate test/training cells, per-cell/total timing, zero-`HF_TOKEN` public/Drive staging, final `.zip` export), plus two-pass sparse-grad ViT speedups (`40/40` tests).
  - *Next milestones:* Run Push-T `pusht-5k` GPU validation (`Arm 3` vs. `Arm 1b` + `KAPPA_SWEEP`), then add FourRoom/Cube/AntMaze configs and the FourRoom distractor false-trigger diagnostic for Gates 1–4.
- **Phase 5 (Optional Level-1 Dynamic Downshifting):** Deferred until Gate 3 clears on GPU, per specification.
