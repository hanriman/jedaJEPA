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
    download_official_hjepa_ckpt,
    export_clean_results_zip,
    prepare_pusht5k_data,
    prepare_pusht_full_data,
    resolve_eval_out_dir,
    resolve_run_identity,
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
    repo_root = Path(__file__).resolve().parents[1]
    legacy_nb_path = repo_root / "notebooks" / "kaggle_pusht5k_jedajepa.ipynb"
    assert not legacy_nb_path.exists()

    nb_path = repo_root / "notebooks" / "kaggle" / "kaggle_pusht5k_jedajepa.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 8
    full_src = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        full_src.append(src)
        compile(src, f"kaggle_notebook_cell_{idx}", "exec")
        if idx == 0:
            assert "def cell_timer(" in src
        else:
            assert "cell_timer(" in src, f"Code cell {idx + 1} missing cell_timer("

    joined = "\n".join(full_src)
    assert "HF_TOKEN" not in joined
    assert "PUSH_CKPT_TO_HF" not in joined
    assert "--push-hf-repo" not in joined

    # Cell 1 initializes notebook start timer and cell_timer helper; Cell 2 holds all editable config.
    cell1_src = "".join(code_cells[0]["source"])
    cell2_src = "".join(code_cells[1]["source"])
    assert "NOTEBOOK_START_DT" in cell1_src
    assert "[NOTEBOOK START]" in cell1_src
    assert "def run_streaming(" in cell1_src
    assert "NUM_WORKERS = 2" in cell2_src
    assert "DATASET =" in cell2_src
    assert "USE_OFFICIAL_ARM1A =" in cell2_src
    assert "KAPPA_SWEEP =" in cell2_src

    # Cell 5 is the separate test/smoke cell; Cell 6 is the separate full training/eval cell.
    cell5_src = "".join(code_cells[4]["source"])
    cell6_src = "".join(code_cells[5]["source"])
    assert "run_streaming(" in cell5_src
    assert "--smoke-test" in cell5_src
    assert "--dataset" in cell5_src
    assert "run_streaming(" in cell6_src
    assert "RUN_FULL_TRAINING" in cell6_src
    assert "--smoke-test" not in cell6_src
    assert "--use-official-arm1a" in cell6_src

    # Cell 7 handles KAPPA_SWEEP and forwards --smoke-test and --max-epochs.
    cell7_src = "".join(code_cells[6]["source"])
    assert "--smoke-test" in cell7_src
    assert "--max-epochs" in cell7_src
    assert "resolve_run_identity" in cell7_src

    # Cell 8 exports the final clean .zip and prints notebook end/total elapsed timing.
    cell8_src = "".join(code_cells[7]["source"])
    assert "export_clean_results_zip" in cell8_src
    assert "resolve_run_identity" in cell8_src
    assert ".zip" in cell8_src
    assert "[NOTEBOOK END]" in cell8_src
    assert "[NOTEBOOK TOTAL ELAPSED]" in cell8_src


def test_colab_notebook_valid_json_and_python_syntax():
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab" / "colab_pusht5k_jedajepa.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 8
    full_src = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        full_src.append(src)
        compile(src, f"colab_notebook_cell_{idx}", "exec")
        if idx == 0:
            assert "def cell_timer(" in src
        else:
            assert "cell_timer(" in src, f"Colab code cell {idx + 1} missing cell_timer("

    joined = "\n".join(full_src)
    assert "HF_TOKEN" not in joined
    assert "PUSH_CKPT_TO_HF" not in joined
    assert "--push-hf-repo" not in joined
    assert "--pcie-container" not in joined

    cell1_src = "".join(code_cells[0]["source"])
    assert "NOTEBOOK_START_TIME = time.time()" in cell1_src
    assert "FRACTION_TRAIN_TIMES = {}" in cell1_src
    assert "from google.colab import drive" in cell1_src
    assert "[NOTEBOOK START]" in cell1_src
    assert "def run_streaming(" in cell1_src

    cell2_src = "".join(code_cells[1]["source"])
    assert "Document/research/data" in cell2_src
    assert "Document/research/jedaJEPA" in cell2_src
    assert 'DATASET = "pusht_full"' in cell2_src
    assert "USE_OFFICIAL_ARM1A =" in cell2_src
    assert "NUM_WORKERS = 4" in cell2_src
    assert "KAPPA_SWEEP =" in cell2_src

    cell5_src = "".join(code_cells[4]["source"])
    cell6_src = "".join(code_cells[5]["source"])
    assert "run_streaming(" in cell5_src
    assert "--smoke-test" in cell5_src
    assert "--dataset" in cell5_src
    assert "--devices" in cell5_src and "1" in cell5_src
    assert "run_streaming(" in cell6_src
    assert "RUN_FULL_TRAINING" in cell6_src
    assert "--smoke-test" not in cell6_src
    assert "--data-cache-dir" in cell6_src
    assert "--use-official-arm1a" in cell6_src

    cell7_src = "".join(code_cells[6]["source"])
    assert "resolve_run_identity" in cell7_src

    cell8_src = "".join(code_cells[7]["source"])
    assert "export_clean_results_zip" in cell8_src
    assert "resolve_run_identity" in cell8_src
    assert "EXPORT_DIR" in cell8_src
    assert "[NOTEBOOK END]" in cell8_src
    assert "[NOTEBOOK TOTAL ELAPSED]" in cell8_src


def test_full_pusht_and_official_arm1a_identity_and_data_prep(tmp_path: Path, monkeypatch):
    import sys
    import types

    assert resolve_run_identity(
        dataset="pusht5k", arm="3", levels=3, seed=42, max_epochs=5, smoke_test=False
    ) == ("pusht5k_arm3_l3_ep5", "pusht5k/pusht5k_arm3_l3_ep5/seed42")
    assert resolve_run_identity(
        dataset="pusht_full", arm="3", levels=3, seed=42, max_epochs=4, smoke_test=False, max_steps=12000
    ) == ("pusht_full_arm3_l3_steps12000", "pusht_full/pusht_full_arm3_l3_steps12000/seed42")
    assert resolve_run_identity(
        dataset="pusht_full", arm="1a", levels=3, seed=42, max_epochs=9, smoke_test=False, use_official_arm1a=True
    ) == ("pusht_hjepa_l3", "pusht/pusht_hjepa_l3/seed42")

    with pytest.raises(ValueError, match="only valid with --arm 1a"):
        resolve_run_identity(
            dataset="pusht_full", arm="3", levels=3, seed=42, max_epochs=4, smoke_test=False, use_official_arm1a=True
        )
    with pytest.raises(ValueError, match="requires --dataset pusht_full"):
        resolve_run_identity(
            dataset="pusht5k", arm="1a", levels=3, seed=42, max_epochs=5, smoke_test=False, use_official_arm1a=True
        )

    spec = build_arm_spec("3", 3)
    cmd_steps = build_train_command(
        python_exe="python", arm_spec=spec, subdir="s", model_name="m", seed=42,
        max_epochs=4, actual_devices=1, pcie_container=False, smoke_test=False,
        use_wandb=False, num_workers=4, max_steps=12000,
    )
    assert "+trainer.max_steps=12000" in cmd_steps
    cmd_smoke = build_train_command(
        python_exe="python", arm_spec=spec, subdir="s", model_name="m", seed=42,
        max_epochs=4, actual_devices=1, pcie_container=False, smoke_test=True,
        use_wandb=False, num_workers=4, max_steps=12000,
    )
    assert "+trainer.max_steps=12000" not in cmd_smoke

    # Stage val_only pusht_full from local cache and verify train file is NOT required.
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _make_synthetic_h5(cache_dir / "pusht_expert_val.h5", ep_lengths=[20], img_size=28)
    (cache_dir / "goal_offset_75_val.pt").write_bytes(b"eval_tasks")

    eval_traj = H_JEPA_DIR / "assets" / "eval_trajs" / "pusht" / "goal_offset_75_val.pt"
    restore_eval = not eval_traj.exists()

    downloaded: list[tuple[str, str, str]] = []

    def _fake_download(*, repo_id, repo_type, filename, local_dir, token=None):
        downloaded.append((repo_id, repo_type, filename))
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"mock_artifact")
        return str(target)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=_fake_download))

    try:
        full_home = tmp_path / "full_home"
        prepare_pusht_full_data(
            hjepa_home=full_home,
            python_exe=sys.executable,
            val_only=True,
            data_cache_dir=cache_dir,
        )
        assert (full_home / "pusht_expert_val.h5").exists()
        assert not (full_home / "pusht_expert_train.h5").exists()
        assert downloaded == []

        ckpt = download_official_hjepa_ckpt(hjepa_home=full_home, levels=3, seed=42)
        assert ckpt == full_home / "ckpts" / "pusht" / "pusht_hjepa_l3" / "seed42" / "pusht_hjepa_l3_object.ckpt"
        assert ckpt.exists()
        assert (ckpt.parent / "normalizer.pt").exists()
        assert ("jepa-world-models/h-jepa", "model", "pusht/pusht_hjepa_l3/seed42/pusht_hjepa_l3_object.ckpt") in downloaded
        assert ("jepa-world-models/h-jepa", "model", "pusht/pusht_hjepa_l3/seed42/normalizer.pt") in downloaded

        # Guard against mixing pusht5k and pusht_full in the same hjepa_home directory.
        mixed_home = tmp_path / "mixed_home"
        mixed_home.mkdir()
        (mixed_home / ".dataset_source").write_text("pusht5k\n")
        (mixed_home / "pusht_expert_train.h5").write_bytes(b"5k")
        with pytest.raises(RuntimeError, match="refusing to mix"):
            prepare_pusht_full_data(
                hjepa_home=mixed_home,
                python_exe=sys.executable,
                val_only=False,
                data_cache_dir=cache_dir,
            )
    finally:
        if restore_eval and eval_traj.exists():
            eval_traj.unlink()


def test_prepare_pusht5k_data_stages_from_local_cache_dir(tmp_path: Path, monkeypatch):
    import hashlib
    import sys
    import types

    cache_dir = tmp_path / "drive_data"
    cache_dir.mkdir()
    hjepa_home = tmp_path / "local_hjepa"

    val_h5 = cache_dir / "pusht_expert_val.h5"
    _make_synthetic_h5(val_h5, ep_lengths=[20], img_size=28)
    val_sha = hashlib.sha256(val_h5.read_bytes()).hexdigest()
    (cache_dir / "SHA256SUMS").write_text(f"{val_sha}  pusht_expert_val.h5\n")
    (cache_dir / "goal_offset_75_val.pt").write_bytes(b"eval_tasks")

    eval_traj = H_JEPA_DIR / "assets" / "eval_trajs" / "pusht" / "goal_offset_75_val.pt"
    restore_eval = not eval_traj.exists()

    def _forbidden_download(*args, **kwargs):
        raise AssertionError("hf_hub_download must not be called when data_cache_dir has the files")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=_forbidden_download))

    try:
        prepare_pusht5k_data(
            hjepa_home=hjepa_home,
            python_exe=sys.executable,
            val_only=True,
            verify_checksums=True,
            data_cache_dir=cache_dir,
        )
        assert (hjepa_home / "pusht_expert_val.h5").exists()
        assert (hjepa_home / "SHA256SUMS").exists()
        assert eval_traj.exists()
    finally:
        if restore_eval and eval_traj.exists():
            eval_traj.unlink()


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
