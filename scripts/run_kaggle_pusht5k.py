#!/usr/bin/env python3
"""Multi-runtime experiment runner for JedaJEPA on Hanifanrn/pusht-5k (Kaggle T4x2 / Colab / Linux).

Implements Section 7 of docs/jedaJEPA.md:
  - Explicit `pusht-5k` subset labeling (`Hanifanrn/pusht-5k`, 5,000 episodes).
  - Exact GLOBAL_BATCH_SIZE = 128 (`per_gpu_bs = 128 // actual_devices`).
  - Auto-detected precision (`bf16-mixed` on Ampere+, `16-mixed` on T4/P100, `32-true` on CPU).
  - Container-scoped NCCL guards ONLY on multi-GPU PCIe containers (e.g. Kaggle T4x2),
    never setting PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True".
  - Pipe-safe subprocess redirection (`train.log`, `eval_shard*.log`) with periodic polling.
  - 2-GPU sharded eval (`+eval.num_shards=2 +eval.shard_idx={0,1}` + Hydra dir-race guard).
  - Post-eval offline Latent X-Ray (`scripts/probe_latents.py`), clean archive export,
    and optional HuggingFace Hub checkpoint backup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import h5py

REPO_ROOT = Path(__file__).resolve().parents[1]
H_JEPA_DIR = REPO_ROOT / "h_jepa"
HF_PUSHT5K_REPO = "Hanifanrn/pusht-5k"
HF_UPSTREAM_DATASET_REPO = "jepa-world-models/h-jepa"
GLOBAL_BATCH_SIZE = 128


def format_kappa_tag(kappa: float) -> str:
    """Format a kappa threshold into a filesystem-safe directory suffix."""
    val = float(kappa)
    if math.isinf(val):
        return "k_neginf" if val < 0 else "k_posinf"
    return f"k_{val:g}"


def resolve_eval_out_dir(
    run_dir: Path,
    arm_spec: dict[str, Any],
    *,
    kappa: float | None = None,
    receding_horizon: int | None = None,
    eval_tag: str | None = None,
) -> Path:
    """Resolve a unique evaluation output directory so kappa/receding-horizon sweeps
    never silently reuse cached chunk JSONs from prior eval settings."""
    parts = [f"eval_{arm_spec['eval_config']}"]
    if kappa is not None:
        parts.append(format_kappa_tag(kappa))
    if receding_horizon is not None:
        parts.append(f"rh{int(receding_horizon)}")
    if eval_tag:
        parts.append(str(eval_tag).strip())
    return run_dir / "_".join(parts)


def build_arm_spec(
    arm: str,
    levels: int,
    *,
    kappa: float | None = None,
    receding_horizon: int | None = None,
) -> dict[str, Any]:
    """Return Hydra training & evaluation configs and CLI overrides for Arms 1a–6."""
    arm = str(arm).strip().lower()
    levels = int(levels)
    if levels not in (2, 3):
        raise ValueError(f"Supported Push-T hierarchy levels are 2 or 3, got {levels}")

    base_train = f"pusht_hjepa_l{levels}"
    elastic_train = f"pusht_jedajepa_l{levels}"
    base_eval = f"pusht_l{levels}"
    elastic_eval = f"pusht_jedajepa_l{levels}"

    if arm == "1a":
        spec = {
            "arm": "1a",
            "label": "Baseline H-JEPA (fixed stride, fixed clip)",
            "train_config": base_train,
            "eval_config": base_eval,
            "train_overrides": [
                "+data.dataset.variable_length=false",
                "trainer.precision=auto",
                f"+loader.global_batch_size={GLOBAL_BATCH_SIZE}",
                "+optimizer.warmup_ratio=0.01",
            ],
            "eval_overrides": [],
        }
    elif arm == "1b":
        spec = {
            "arm": "1b",
            "label": "Arm 1b Control (fixed stride + VarLoader)",
            "train_config": base_train,
            "eval_config": base_eval,
            "train_overrides": [
                "+data.dataset.variable_length=true",
                "+data.dataset.min_valid_frames=4",
                "trainer.precision=auto",
                f"+loader.global_batch_size={GLOBAL_BATCH_SIZE}",
                "+optimizer.warmup_ratio=0.01",
            ],
            "eval_overrides": [],
        }
    elif arm == "2":
        spec = {
            "arm": "2",
            "label": "Uniform JedaJEPA (eta=0.0, every-step replan)",
            "train_config": elastic_train,
            "eval_config": elastic_eval,
            "train_overrides": [
                "elastic.eta_target=0.0",
            ],
            "eval_overrides": [
                f"elastic_plan.kappa={float('-inf') if kappa is None else kappa}",
            ],
        }
    elif arm == "3":
        spec = {
            "arm": "3",
            "label": "JedaJEPA Full (slow-space eta=0.7, async replan)",
            "train_config": elastic_train,
            "eval_config": elastic_eval,
            "train_overrides": [
                "elastic.eta_target=0.7",
                "elastic.surprise_mode=slow",
            ],
            "eval_overrides": [
                f"elastic_plan.kappa={2.0 if kappa is None else kappa}",
                "elastic_plan.surprise_mode=slow",
            ],
        }
    elif arm == "4":
        spec = {
            "arm": "4",
            "label": "Pure-Peak JedaJEPA (eta=1.0)",
            "train_config": elastic_train,
            "eval_config": elastic_eval,
            "train_overrides": [
                "elastic.eta_target=1.0",
                "elastic.surprise_mode=slow",
            ],
            "eval_overrides": [
                f"elastic_plan.kappa={2.0 if kappa is None else kappa}",
                "elastic_plan.surprise_mode=slow",
            ],
        }
    elif arm == "5":
        spec = {
            "arm": "5",
            "label": "Raw-Surprise Control (eta=0.7, raw z1 error)",
            "train_config": elastic_train,
            "eval_config": elastic_eval,
            "train_overrides": [
                "elastic.eta_target=0.7",
                "elastic.surprise_mode=raw",
            ],
            "eval_overrides": [
                f"elastic_plan.kappa={2.0 if kappa is None else kappa}",
                "elastic_plan.surprise_mode=raw",
            ],
        }
    elif arm == "6":
        spec = {
            "arm": "6",
            "label": "Fine-Contact Variant (Delta_2 in {1,2,3,4}, duration-weighted MSE)",
            "train_config": elastic_train,
            "eval_config": elastic_eval,
            "train_overrides": [
                "elastic.eta_target=0.7",
                "elastic.levels.level2.delta_min=1",
                "elastic.duration_weighted_mse=auto",
            ],
            "eval_overrides": [
                f"elastic_plan.kappa={2.0 if kappa is None else kappa}",
            ],
        }
    else:
        raise ValueError(f"Unknown arm {arm!r}. Choose from: 1a, 1b, 2, 3, 4, 5, 6")

    if receding_horizon is not None:
        if arm in ("2", "3", "4", "5", "6") and int(receding_horizon) != 1:
            raise ValueError(
                f"Elastic arm {arm!r} executes one Level-1 block per call for surprise checking "
                f"and requires receding_horizon=1 (got {receding_horizon})."
            )
        spec["eval_overrides"].append(
            f"hierarchical_plan_config.receding_horizon={int(receding_horizon)}"
        )
    spec["levels"] = levels
    return spec


def build_subprocess_env(
    *,
    hjepa_home: Path,
    actual_devices: int,
    pcie_container: bool,
    use_wandb: bool = False,
    hf_token: str | None = None,
) -> dict[str, str]:
    """Build runtime-safe environment variables obeying Section 7.3 DDP hygiene."""
    env = os.environ.copy()
    env["HJEPA_HOME"] = str(hjepa_home)
    env["PYTHONFAULTHANDLER"] = "1"
    env["SDL_VIDEODRIVER"] = "dummy"
    env["SDL_AUDIODRIVER"] = "dummy"

    if hf_token:
        env["HF_TOKEN"] = hf_token

    if not use_wandb:
        env["WANDB_MODE"] = "disabled"

    # Never keep expandable_segments:True under multi-GPU DDP (PyTorch 2.x + NCCL deadlock).
    if actual_devices > 1:
        alloc_conf = env.get("PYTORCH_CUDA_ALLOC_CONF", "")
        if "expandable_segments:True" in alloc_conf or "expandable_segments:true" in alloc_conf:
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    if actual_devices > 1 and pcie_container:
        env["NCCL_P2P_DISABLE"] = "1"
        env["NCCL_SHM_DISABLE"] = "1"
        env["NCCL_IB_DISABLE"] = "1"
        env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"

    return env


def _verify_sha256(file_path: Path, expected_hex: str) -> None:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual.lower() != expected_hex.lower():
        raise ValueError(
            f"SHA256 mismatch for {file_path.name}: expected {expected_hex}, got {actual}"
        )


def ensure_pusht_block_ori(h5_path: Path, python_exe: str) -> None:
    """Idempotently add `block_ori` column to Push-T HDF5 if absent."""
    with h5py.File(h5_path, "r") as f:
        if "block_ori" in f.keys():
            return
    script = REPO_ROOT / "scripts" / "data" / "add_pusht_block_ori.py"
    print(f"[data] Adding missing 'block_ori' column to {h5_path.name}...")
    subprocess.run([python_exe, str(script), str(h5_path)], check=True)


def prepare_pusht5k_data(
    *,
    hjepa_home: Path,
    python_exe: str,
    hf_token: str | None = None,
    val_only: bool = False,
    verify_checksums: bool = True,
) -> None:
    """Download Hanifanrn/pusht-5k HDF5 files + official Push-T eval tasks."""
    from huggingface_hub import hf_hub_download

    hjepa_home.mkdir(parents=True, exist_ok=True)
    files = ["SHA256SUMS", "pusht_expert_val.h5"]
    if not val_only:
        files.append("pusht_expert_train.h5")

    for fname in files:
        dest = hjepa_home / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[data] Found existing {dest}")
            continue
        print(f"[data] Downloading {HF_PUSHT5K_REPO}/{fname} -> {hjepa_home}")
        hf_hub_download(
            repo_id=HF_PUSHT5K_REPO,
            repo_type="dataset",
            filename=fname,
            local_dir=str(hjepa_home),
            token=hf_token,
        )

    sums_path = hjepa_home / "SHA256SUMS"
    if verify_checksums and sums_path.exists():
        expected: dict[str, str] = {}
        for line in sums_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                expected[parts[1].lstrip("*")] = parts[0]
        for fname in files:
            if fname == "SHA256SUMS" or fname not in expected:
                continue
            print(f"[data] Verifying SHA256 for {fname}...")
            _verify_sha256(hjepa_home / fname, expected[fname])

    for fname in ("pusht_expert_val.h5", "pusht_expert_train.h5"):
        p = hjepa_home / fname
        if p.exists():
            ensure_pusht_block_ori(p, python_exe)

    # Download official 50-task Push-T evaluation trajectories.
    eval_traj = H_JEPA_DIR / "assets" / "eval_trajs" / "pusht" / "goal_offset_75_val.pt"
    if not eval_traj.exists():
        print(f"[data] Downloading Push-T eval tasks from {HF_UPSTREAM_DATASET_REPO}...")
        hf_hub_download(
            repo_id=HF_UPSTREAM_DATASET_REPO,
            repo_type="dataset",
            filename="eval_trajs/pusht/goal_offset_75_val.pt",
            local_dir=str(H_JEPA_DIR / "assets"),
            token=hf_token,
        )


def _run_pipe_safe(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    poll_sec: float = 30.0,
    heartbeat_fn=None,
) -> None:
    """Redirect subprocess stdout/stderr to a log file so Jupyter's 64 KB pipe never stalls."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[exec] Launching: {' '.join(cmd)}")
    print(f"[exec] Logging to: {log_path}")
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
        )
        t0 = time.time()
        while True:
            ret = proc.poll()
            if ret is not None:
                break
            time.sleep(poll_sec)
            elapsed_min = (time.time() - t0) / 60.0
            status = heartbeat_fn() if heartbeat_fn is not None else ""
            print(f"[poll] elapsed={elapsed_min:.1f}m {status}", flush=True)

    if ret != 0:
        tail = log_path.read_text(errors="replace").splitlines()[-40:]
        print("\n".join(tail))
        raise RuntimeError(f"Command exited with code {ret}; see full log at {log_path}")


def _latest_summary_status(run_dir: Path) -> str:
    summaries = sorted(
        run_dir.glob("spt/runs/**/summary.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not summaries:
        return "(waiting for summary.json)"
    try:
        data = json.loads(summaries[0].read_text())
        keys = [k for k in ("fit/loss", "fit/loss_level1", "fit/loss_level2", "fit/loss_level3") if k in data]
        snippet = ", ".join(f"{k}={data[k]:.4f}" for k in keys if isinstance(data[k], (int, float)))
        return snippet or f"summary keys={len(data)}"
    except Exception:
        return "(summary.json updating)"


def export_clean_results_zip(run_dir: Path, zip_path: Path) -> Path:
    """Package run artifacts into a clean zip excluding bulky intermediate checkpoints."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(run_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(run_dir).as_posix()
            if "_epoch_" in path.name and path.name.endswith("_object.ckpt"):
                continue
            if rel.endswith("/checkpoints/last.ckpt") or rel == "checkpoints/last.ckpt":
                continue
            if "lightning_resume/" in rel or rel.startswith("lightning_resume"):
                continue
            zf.write(path, arcname=rel)
    print(f"[export] Wrote clean results archive -> {zip_path}")
    return zip_path


def push_run_to_hf(run_dir: Path, repo_id: str, path_in_repo: str, hf_token: str | None) -> None:
    """Optionally upload clean run artifacts to HuggingFace Hub."""
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(run_dir),
        repo_id=repo_id,
        path_in_repo=path_in_repo,
        repo_type="model",
        ignore_patterns=[
            "*_epoch_*_object.ckpt",
            "**/checkpoints/last.ckpt",
            "lightning_resume/**",
            "spt/**",
        ],
    )
    print(f"[hf] Uploaded {run_dir} -> https://huggingface.co/{repo_id}/tree/main/{path_in_repo}")


def build_train_command(
    *,
    python_exe: str,
    arm_spec: dict[str, Any],
    subdir: str,
    model_name: str,
    seed: int,
    max_epochs: int,
    actual_devices: int,
    pcie_container: bool,
    smoke_test: bool,
    use_wandb: bool,
    num_workers: int,
) -> list[str]:
    cmd = [
        python_exe,
        "main_hjepa.py",
        "--config-name",
        arm_spec["train_config"],
        f"output_model_name={model_name}",
        f"subdir={subdir}",
        f"seed={seed}",
        f"trainer.max_epochs={1 if smoke_test else max_epochs}",
        f"num_workers={num_workers}",
        f"wandb.enabled={str(use_wandb).lower()}",
        "planning_eval.enabled=false",  # run sharded 2-GPU eval cleanly in dedicated stage
        "final_probing_decoding_eval.enabled=false",
        "+trainer.enable_progress_bar=false",
        "resume_every_n_steps=0" if smoke_test else "resume_every_n_steps=2000",
        *arm_spec["train_overrides"],
    ]
    if actual_devices > 1:
        cmd.extend([
            f"trainer.devices={actual_devices}",
            "+trainer.strategy=ddp",
            "+ddp_timeout_sec=600",
        ])
        if pcie_container:
            cmd.append("loader.prefetch_factor=2")
    else:
        cmd.append(f"trainer.devices={actual_devices}")
        if actual_devices == 1 and os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            cmd.append("trainer.accelerator=cpu")

    if smoke_test:
        cmd.extend([
            "+trainer.limit_train_batches=100",
            "+trainer.limit_val_batches=10",
            "trainer.num_sanity_val_steps=0",
        ])
    return cmd


def run_sharded_eval(
    *,
    python_exe: str,
    arm_spec: dict[str, Any],
    ckpt_path: Path,
    eval_out_dir: Path,
    seed: int,
    num_eval: int,
    actual_devices: int,
    env: dict[str, str],
) -> None:
    """Launch 1 or 2 parallel eval shards with Hydra dir-race guard and poll chunk progress."""
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    num_shards = min(2, max(1, actual_devices))
    procs = []
    log_paths = []
    for shard_idx in range(num_shards):
        shard_env = env.copy()
        if actual_devices > 1:
            shard_env["CUDA_VISIBLE_DEVICES"] = str(shard_idx)
        log_path = eval_out_dir / f"eval_shard{shard_idx}.log"
        log_paths.append(log_path)
        cmd = [
            python_exe,
            "eval.py",
            "--config-name",
            arm_spec["eval_config"],
            "hydra.output_subdir=null",
            "hydra.run.dir=.",
            f"seed={seed}",
            f"policy={ckpt_path}",
            f"output.dir={eval_out_dir}",
            f"eval.num_eval={num_eval}",
            f"+eval.num_shards={num_shards}",
            f"+eval.shard_idx={shard_idx}",
            *arm_spec["eval_overrides"],
        ]
        print(f"[eval] Shard {shard_idx}/{num_shards}: {' '.join(cmd)}")
        logf = open(log_path, "w")
        proc = subprocess.Popen(
            cmd,
            cwd=str(H_JEPA_DIR),
            env=shard_env,
            stdout=logf,
            stderr=subprocess.STDOUT,
        )
        procs.append((shard_idx, proc, logf, log_path))

    t0 = time.time()
    while True:
        alive = [p for _, p, _, _ in procs if p.poll() is None]
        if not alive:
            break
        time.sleep(10.0)
        done_chunks = len(list((eval_out_dir / "chunks").glob("tasks_*.json")))
        print(
            f"[eval-poll] elapsed={(time.time()-t0)/60.0:.1f}m chunks_done={done_chunks}/{num_eval}",
            flush=True,
        )

    for shard_idx, proc, logf, log_path in procs:
        logf.close()
        if proc.returncode != 0:
            tail = log_path.read_text(errors="replace").splitlines()[-30:]
            print("\n".join(tail))
            raise RuntimeError(f"Eval shard {shard_idx} failed with code {proc.returncode}")

    # Final aggregation pass in case shards finished simultaneously before seeing each other's last chunk.
    if not (eval_out_dir / "metrics.yaml").exists():
        agg_cmd = [
            python_exe,
            "eval.py",
            "--config-name",
            arm_spec["eval_config"],
            "hydra.output_subdir=null",
            "hydra.run.dir=.",
            f"seed={seed}",
            f"policy={ckpt_path}",
            f"output.dir={eval_out_dir}",
            f"eval.num_eval={num_eval}",
            "+eval.num_shards=1",
            "+eval.shard_idx=0",
            *arm_spec["eval_overrides"],
        ]
        subprocess.run(agg_cmd, cwd=str(H_JEPA_DIR), env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="JedaJEPA Push-T 5k Experiment Launcher")
    parser.add_argument("--arm", default="3", choices=["1a", "1b", "2", "3", "4", "5", "6"])
    parser.add_argument("--levels", type=int, default=3, choices=[2, 3])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--num-eval", type=int, default=50)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--resume-ckpt", default=None, help="Existing *_object.ckpt when --skip-training")
    parser.add_argument("--hjepa-home", default=os.environ.get("HJEPA_HOME", "/tmp/hjepa_data"))
    parser.add_argument("--ckpts-dir", default=None, help="Optional persistent ckpts dir (e.g. /kaggle/working/ckpts)")
    parser.add_argument("--devices", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--pcie-container", action="store_true", help="Enable Kaggle T4x2 NCCL PCIe guards")
    parser.add_argument("--kappa", type=float, default=None)
    parser.add_argument(
        "--receding-horizon",
        type=int,
        default=None,
        help="Optional override for hierarchical_plan_config.receding_horizon (e.g. 1 for matched control)",
    )
    parser.add_argument("--eval-tag", default=None, help="Optional extra suffix for eval output directory")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--push-hf-repo", default=None)
    parser.add_argument("--python-exe", default=sys.executable)
    args = parser.parse_args()

    hjepa_home = Path(args.hjepa_home).expanduser()
    hjepa_home.mkdir(parents=True, exist_ok=True)
    if args.ckpts_dir:
        ckpts_target = Path(args.ckpts_dir).expanduser()
        ckpts_target.mkdir(parents=True, exist_ok=True)
        ckpts_link = hjepa_home / "ckpts"
        if not ckpts_link.exists() and not ckpts_link.is_symlink():
            ckpts_link.symlink_to(ckpts_target)

    if args.devices is None:
        import torch

        actual_devices = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    else:
        actual_devices = max(1, int(args.devices))

    hf_token = os.environ.get("HF_TOKEN")
    env = build_subprocess_env(
        hjepa_home=hjepa_home,
        actual_devices=actual_devices,
        pcie_container=args.pcie_container,
        use_wandb=args.use_wandb,
        hf_token=hf_token,
    )

    arm_spec = build_arm_spec(
        args.arm,
        args.levels,
        kappa=args.kappa,
        receding_horizon=args.receding_horizon,
    )
    tag = "smoke" if args.smoke_test else f"ep{args.max_epochs}"
    model_name = f"pusht5k_arm{args.arm}_l{args.levels}_{tag}"
    subdir = f"pusht5k/{model_name}/seed{args.seed}"
    run_dir = hjepa_home / "ckpts" / subdir
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== JedaJEPA Push-T 5k Subset Experiment ({HF_PUSHT5K_REPO}) ===")
    print(f"Arm {args.arm}: {arm_spec['label']} | L={args.levels} | devices={actual_devices} | smoke={args.smoke_test}")

    # 1) Pre-run pytest gate BEFORE downloading 9.1 GiB dataset
    if not args.skip_tests:
        print("[gate] Running pytest suite (including 2-rank gloo DDP tests)...")
        subprocess.run(
            [args.python_exe, "-m", "pytest", "-q", "tests/"],
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
        )

    # 2) Dataset download & verification
    if not args.skip_download:
        prepare_pusht5k_data(
            hjepa_home=hjepa_home,
            python_exe=args.python_exe,
            hf_token=hf_token,
            val_only=args.skip_training,
        )

    # 3) Training
    if args.skip_training:
        if args.resume_ckpt:
            ckpt_path = Path(args.resume_ckpt).expanduser()
        else:
            ckpt_path = run_dir / f"{model_name}_object.ckpt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"--skip-training requested but checkpoint not found: {ckpt_path}")
    else:
        train_cmd = build_train_command(
            python_exe=args.python_exe,
            arm_spec=arm_spec,
            subdir=subdir,
            model_name=model_name,
            seed=args.seed,
            max_epochs=args.max_epochs,
            actual_devices=actual_devices,
            pcie_container=args.pcie_container,
            smoke_test=args.smoke_test,
            use_wandb=args.use_wandb,
            num_workers=args.num_workers,
        )
        _run_pipe_safe(
            train_cmd,
            cwd=H_JEPA_DIR,
            env=env,
            log_path=run_dir / "train.log",
            poll_sec=30.0,
            heartbeat_fn=lambda: _latest_summary_status(run_dir),
        )
        ckpt_path = run_dir / f"{model_name}_object.ckpt"

    # 4) Sharded Planning Evaluation
    num_eval = 2 if args.smoke_test else int(args.num_eval)
    eval_out_dir = resolve_eval_out_dir(
        run_dir,
        arm_spec,
        kappa=args.kappa,
        receding_horizon=args.receding_horizon,
        eval_tag=args.eval_tag,
    )
    run_sharded_eval(
        python_exe=args.python_exe,
        arm_spec=arm_spec,
        ckpt_path=ckpt_path,
        eval_out_dir=eval_out_dir,
        seed=args.seed,
        num_eval=num_eval,
        actual_devices=actual_devices,
        env=env,
    )

    # 5) Offline Latent X-Ray + GD Landscape Audit + Contact-Surprise Diagnostics
    is_sweep_eval = (
        args.kappa is not None or args.receding_horizon is not None or args.eval_tag is not None
    )
    xray_out = (eval_out_dir / "latent_xray.json") if is_sweep_eval else (run_dir / "latent_xray.json")
    subprocess.run(
        [
            args.python_exe,
            str(REPO_ROOT / "scripts" / "probe_latents.py"),
            "--ckpt",
            str(ckpt_path),
            "--h5",
            str(hjepa_home / "pusht_expert_val.h5"),
            "--output",
            str(xray_out),
            "--planning-compute",
            str(eval_out_dir / "planning_compute.json"),
            "--max-episodes",
            "8" if args.smoke_test else "25",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
    )

    # 6) Clean archive export + optional HF backup
    export_clean_results_zip(run_dir, run_dir.parent / f"{model_name}_seed{args.seed}_results.zip")
    if args.push_hf_repo:
        push_run_to_hf(run_dir, args.push_hf_repo, subdir, hf_token)


if __name__ == "__main__":
    main()
