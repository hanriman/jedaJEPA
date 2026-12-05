# Development, Testing & Git Workflow

## Local Environment Setup (`uv`)

This repository targets **Python 3.11** (`>=3.11,<3.12`) and uses `uv` with a locked `uv.lock`.

```bash
# Fast Push-T + training + dev install (skips ~1.5 GB of jax/flax/mujoco)
uv sync --python 3.11 --extra train --extra pusht --group dev

# Full benchmark environment (adds mujoco, dm_control, ogbench, jax, flax)
uv sync --python 3.11 --extra train --extra env --group dev
```

## Automated Test Suite (`pytest`)

Run the full test suite (all 40 tests run on CPU, including 2-rank `gloo` DDP tests):

```bash
uv run pytest -v tests/
```

| Test File | Phase Gate Covered |
| :--- | :--- |
| `tests/test_phase0_hardening.py` | 2-rank `gloo` DDP `SIGReg` gradient parity (`<1e-5`), zero `c10d::allreduce_` warnings, `DDP(find_unused_parameters=False)`, fork-safe per-frame `HDF5Dataset`, uncentered RankMe collapse detection, runtime precision & `val` loader helpers. |
| `tests/test_phase1_varloader.py` | 0% short-episode drop at $L=2, 3$, zero-`NaN` gradients on 80%/100%-short batches, uneven-count 2-rank DDP masked `SIGReg` parity (`<1e-5`), `BatchNorm1d` invariance to zero-padded frames & masked transitions, Arm 1b 2-rank DDP ring-buffer safety + legacy HF checkpoint loading, Arm 1b sparse kept-frame ViT parity (`<1e-5`), Arm 1b smoke optimization. |
| `tests/test_phase2_jedajepa.py` | Sliding-window forecast & slow-space surprise causality, stop-gradient verification, pointwise $w_\ell = 1$ goal-encoding invariance, backward compatibility ($\mathcal{D}_\ell=\{2\}, \eta=0$), Arm 5/6 toggles, Level-2 surprise EMA normalization + FP16 `NaN` resilience + stationary validation `eta=0`, two-pass sparse-grad ViT gradient parity (`<1e-5`) & `eta==0` surprise skipping, 2-rank DDP & strict checkpoint round-trip of ring buffers + surprise EMAs (`l2` and `l3`). |
| `tests/test_phase3_planner.py` | Exact-integer handoff ($L=2, 3$, $\beta_1 \in \{0.0, 0.2\}$) including prefix-locked mid-chunk suffix replanning, Level-1 subgoal `cost_last_n=1` vs. terminal-goal `cost_last_n=2` and `receding_horizon == 1` guard, L3 `level2.action_cost_weight == 0.0` & per-candidate `schedule_len` action masking, `num_envs == 1` multi-env guard, per-template mean init, budget decay & level skipping, $\kappa \in \{-\infty, 2.0, +\infty\}$ async trigger checks, offline validation surprise calibration & mode-mismatch protection, in-memory `PlanningEvalCallback` calibration/mode propagation, and `GradientSolver` `upper_flops` accounting. |
| `tests/test_probe_and_kaggle.py` | End-to-end `scripts/probe_latents.py` report generation (including `surprise_mode`, `onset_enrichment_ratio`, `mannwhitneyu_p`), Hydra config checks and `receding_horizon`/Arm 6 guards for Arms `1a–6`, distinct Kappa/receding-horizon eval directory isolation, hermetic Kaggle NCCL/zip hygiene, `--data-cache-dir` local staging, and nbformat/Python compilation of `notebooks/kaggle/kaggle_pusht5k_jedajepa.ipynb` and `notebooks/colab/colab_pusht5k_jedajepa.ipynb` (zero `HF_TOKEN`, per-cell/total timing, final zip export). |

## Linting

```bash
uv run ruff check --select E9,F63,F7,F82 h_jepa/ stable_worldmodel/ scripts/ tests/
```

## Git Remotes & Branch Hygiene

- `origin`: `https://github.com/hanriman/jedaJEPA.git` (primary JedaJEPA development remote).
- `upstream`: `https://github.com/kevinghst/H-JEPA.git` (reference H-JEPA baseline at commit `97054ec`).
- Keep commits atomic per feature/phase and pass the full `pytest` suite before pushing to `origin/main`.
