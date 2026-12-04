"""Phase 4 Latent X-Ray + Kaggle pusht-5k runner & notebook tests."""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from scripts.probe_latents import run_latent_xray
from scripts.run_kaggle_pusht5k import (
    H_JEPA_DIR,
    build_arm_spec,
    build_subprocess_env,
    build_train_command,
    export_clean_results_zip,
    resolve_eval_out_dir,
)
from test_phase0_hardening import _make_synthetic_h5
from test_phase3_planner import _build_populated_elastic_model


def test_probe_latents_end_to_end(tmp_path: Path):
    model = _build_populated_elastic_model(num_levels=2, d2_min=2, d2_max=4)
    ckpt_path = tmp_path / "pusht_jedajepa_l2_object.ckpt"
    torch.save(model, ckpt_path)

    # Create synthetic Push-T-like HDF5 with realistic block motion transitions.
    h5_path = tmp_path / "pusht_val_synth.h5"
    _make_synthetic_h5(h5_path, ep_lengths=[60, 70, 80, 90], img_size=28)

    out_json = tmp_path / "latent_xray.json"
    report = run_latent_xray(
        ckpt_path=ckpt_path,
        h5_path=h5_path,
        output_path=out_json,
        device="cpu",
        frameskip=5,
        max_episodes=4,
        max_frames_per_ep=12,
        gd_steps=5,
        gd_trials=2,
    )
    assert out_json.exists()
    loaded = json.loads(out_json.read_text())
    assert loaded["num_levels"] == 2
    assert loaded["elastic_enabled"] is True
    assert "level1" in loaded["erank_uncentered"]
    assert "level2" in loaded["erank_uncentered"]
    assert "agent_xy" in loaded["ridge_probes"]["level1"]["post_proj"]
    assert "block_xy" in loaded["ridge_probes"]["level2"]["pre_proj"]
    assert "1" in loaded["rollouts"]["level1_open_loop"]
    assert "delta_2" in loaded["rollouts"]["level2_per_delta"]
    assert "delta_4" in loaded["rollouts"]["level2_per_delta"]
    assert "level1" in loaded["monotonicity"]
    assert loaded["gd_landscape"]["n_trials"] == 2
    assert loaded["contact_surprise_alignment"]["available"] is True
    assert loaded["contact_surprise_alignment"]["surprise_mode"] == "slow"
    assert "onset_enrichment_ratio" in loaded["contact_surprise_alignment"]
    assert "mannwhitneyu_p" in loaded["contact_surprise_alignment"]


def test_kaggle_arm_specs_and_hydra_configs_exist():
    for levels in (2, 3):
        for arm in ("1a", "1b", "2", "3", "4", "5", "6"):
            spec = build_arm_spec(arm, levels)
            train_yaml = H_JEPA_DIR / "config" / "train" / f"{spec['train_config']}.yaml"
            eval_yaml = H_JEPA_DIR / "config" / "eval" / f"{spec['eval_config']}.yaml"
            assert train_yaml.exists(), f"Missing train config: {train_yaml}"
            assert eval_yaml.exists(), f"Missing eval config: {eval_yaml}"
            cmd = build_train_command(
                python_exe="python",
                arm_spec=spec,
                subdir=f"pusht5k/arm{arm}_l{levels}/seed42",
                model_name=f"pusht5k_arm{arm}_l{levels}",
                seed=42,
                max_epochs=5,
                actual_devices=2,
                pcie_container=True,
                smoke_test=True,
                use_wandb=False,
                num_workers=4,
            )
            assert "+trainer.strategy=ddp" in cmd
            assert "+ddp_timeout_sec=600" in cmd
            assert "loader.prefetch_factor=2" in cmd
            assert "+trainer.limit_train_batches=100" in cmd


def test_kaggle_nccl_hygiene_and_clean_zip_export(tmp_path: Path, monkeypatch):
    # Make test hermetic even when launched inside a Kaggle/PCIe runner env that already sets NCCL_*.
    for var in (
        "NCCL_P2P_DISABLE",
        "NCCL_SHM_DISABLE",
        "NCCL_IB_DISABLE",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING",
    ):
        monkeypatch.delenv(var, raising=False)

    # Ensure expandable_segments:True is stripped under multi-GPU DDP!
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env_2gpu = build_subprocess_env(
        hjepa_home=tmp_path,
        actual_devices=2,
        pcie_container=True,
        use_wandb=False,
    )
    assert "PYTORCH_CUDA_ALLOC_CONF" not in env_2gpu
    assert env_2gpu["NCCL_P2P_DISABLE"] == "1"
    assert env_2gpu["NCCL_SHM_DISABLE"] == "1"
    assert env_2gpu["NCCL_IB_DISABLE"] == "1"
    assert env_2gpu["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "1"
    assert env_2gpu["WANDB_MODE"] == "disabled"

    # Single-GPU Colab must NOT disable NCCL P2P/SHM.
    env_1gpu = build_subprocess_env(
        hjepa_home=tmp_path,
        actual_devices=1,
        pcie_container=True,
        use_wandb=False,
    )
    assert "NCCL_P2P_DISABLE" not in env_1gpu

    # Clean results zip must exclude intermediate epoch ckpts, last.ckpt, lightning_resume/.
    run_dir = tmp_path / "run"
    (run_dir / "lightning_resume").mkdir(parents=True)
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "model_object.ckpt").write_bytes(b"final")
    (run_dir / "model_epoch_1_object.ckpt").write_bytes(b"epoch1")
    (run_dir / "checkpoints" / "last.ckpt").write_bytes(b"last")
    (run_dir / "lightning_resume" / "last.ckpt").write_bytes(b"resume")
    (run_dir / "normalizer.pt").write_bytes(b"norm")
    (run_dir / "surprise_stats.json").write_text("{}")
    (run_dir / "latent_xray.json").write_text("{}")

    zip_path = tmp_path / "out.zip"
    export_clean_results_zip(run_dir, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
    assert "model_object.ckpt" in names
    assert "normalizer.pt" in names
    assert "surprise_stats.json" in names
    assert "latent_xray.json" in names
    assert "model_epoch_1_object.ckpt" not in names
    assert "checkpoints/last.ckpt" not in names
    assert "lightning_resume/last.ckpt" not in names


def test_kaggle_notebook_valid_json_and_python_syntax():
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_pusht5k_jedajepa.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 7
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        compile(src, f"kaggle_notebook_cell_{idx}", "exec")
        assert "cell_timer(" in src, f"Code cell {idx + 1} missing cell_timer("

    # Cell 1 initializes notebook start timer and cell_timer helper.
    cell1_src = "".join(code_cells[0]["source"])
    assert "NOTEBOOK_START_DT" in cell1_src
    assert "[NOTEBOOK START]" in cell1_src

    # Cell 4 is the separate test/smoke cell; Cell 5 is the separate full training cell.
    cell4_src = "".join(code_cells[3]["source"])
    cell5_src = "".join(code_cells[4]["source"])
    assert "--smoke-test" in cell4_src
    assert "RUN_FULL_TRAINING" in cell5_src
    assert "--smoke-test" not in cell5_src

    # Cell 6 handles KAPPA_SWEEP and forwards --smoke-test and --max-epochs.
    cell6_src = "".join(code_cells[5]["source"])
    assert "--smoke-test" in cell6_src
    assert "--max-epochs" in cell6_src

    # Cell 7 exports the final clean .zip and prints notebook end/total elapsed timing.
    cell7_src = "".join(code_cells[6]["source"])
    assert "export_clean_results_zip" in cell7_src
    assert ".zip" in cell7_src
    assert "[NOTEBOOK END]" in cell7_src
    assert "[NOTEBOOK TOTAL ELAPSED]" in cell7_src


def test_kappa_sweep_and_receding_horizon_distinct_eval_dirs(tmp_path: Path):
    spec3 = build_arm_spec("3", 3)
    dirs = {
        resolve_eval_out_dir(tmp_path, spec3, kappa=k)
        for k in (None, float("-inf"), 1.0, 1.5, 2.0, 3.0, float("inf"))
    }
    assert len(dirs) == 7, f"Expected 7 distinct eval directories, got {dirs}"

    spec1b_rh1 = build_arm_spec("1b", 3, receding_horizon=1)
    assert "hierarchical_plan_config.receding_horizon=1" in spec1b_rh1["eval_overrides"]
    d_default = resolve_eval_out_dir(tmp_path, spec1b_rh1)
    d_rh1 = resolve_eval_out_dir(tmp_path, spec1b_rh1, receding_horizon=1)
    assert d_default != d_rh1 and d_rh1.name.endswith("_rh1")

    with pytest.raises(ValueError, match="receding_horizon=1"):
        build_arm_spec("3", 3, receding_horizon=2)

    spec6 = build_arm_spec("6", 3)
    assert "elastic.duration_weighted_mse=auto" in spec6["train_overrides"]
    assert "elastic.duration_weighted_mse=true" not in spec6["train_overrides"]
