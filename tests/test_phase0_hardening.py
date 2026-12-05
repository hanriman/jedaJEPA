"""Phase 0 hardening & baseline verification tests."""

from __future__ import annotations

import os
import pickle
import warnings
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from hjepa_utils import _is_fp16_mixed_fit, create_world_model, hjepa_forward
from loss import SIGReg, rankme_effective_rank
from main_hjepa import _sanitize_loader_kwargs, detect_runtime_precision
from models.predictors.predictors import ARPredictor
from stable_worldmodel.data.dataset import HDF5Dataset


def _make_synthetic_h5(path: Path, ep_lengths: list[int], img_size: int = 32) -> None:
    total = sum(ep_lengths)
    offsets = np.cumsum([0, *ep_lengths[:-1]], dtype=np.int64)
    rng = np.random.default_rng(123)
    with h5py.File(path, "w") as f:
        f.create_dataset("ep_len", data=np.asarray(ep_lengths, dtype=np.int64))
        f.create_dataset("ep_offset", data=offsets)
        f.create_dataset(
            "pixels",
            data=rng.integers(0, 255, size=(total, img_size, img_size, 3), dtype=np.uint8),
            chunks=(1, img_size, img_size, 3),
        )
        f.create_dataset("action", data=rng.standard_normal((total, 2)).astype(np.float32))
        f.create_dataset("state", data=rng.standard_normal((total, 7)).astype(np.float32))
        f.create_dataset("proprio", data=rng.standard_normal((total, 4)).astype(np.float32))
        f.create_dataset("block_ori", data=rng.standard_normal((total, 2)).astype(np.float32))


def _make_tiny_hjepa_cfg(num_levels: int = 2, img_size: int = 28, patch_size: int = 14):
    cfg = {
        "num_levels": num_levels,
        "img_size": img_size,
        "patch_size": patch_size,
        "seed": 42,
        "trainer": {"precision": "32-true"},
        "data": {
            "dataset": {
                "level1": {"frameskip": 5, "num_steps": 4},
            }
        },
        "level1": {
            "lr": 5e-5,
            "wm": {
                "history_size": 3,
                "rollout_n": 1,
                "rollout_loss_weight": 1.0,
                "embed_dim": 32,
                "use_proprio": False,
                "action_dim": 2,
            },
            "encoder": {
                "type": "vit",
                "scale": "tiny",
                "use_mask_token": False,
                "grad_checkpointing": False,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "hidden_size": 32,
                "intermediate_size": 64,
                "projector": {"type": "mlp"},
            },
            "predictor": {
                "depth": 1,
                "heads": 2,
                "mlp_dim": 64,
                "dim_head": 16,
                "dropout": 0.0,
                "emb_dropout": 0.0,
                "hidden_dim": 32,
                "projector": {"type": "mlp"},
            },
            "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.09, "num_proj": 64}}},
        },
    }
    for lvl in range(2, num_levels + 1):
        cfg["data"]["dataset"][f"level{lvl}"] = {
            "frameskip": 2,
            "window_size": 1,
            "num_steps": 4,
        }
        cfg[f"level{lvl}"] = {
            "lr": 1e-5,
            "stride": 2,
            "window_size": 1,
            "wm": {
                "history_size": 3,
                "rollout_n": 1,
                "rollout_loss_weight": 1.0,
                "embed_dim": 32,
                "use_proprio": False,
            },
            "encoder": {
                "type": "latent_mlp",
                "input_dim": 32,
                "hidden_dim": 64,
                "final_ln": False,
                "output_dim": 32,
                "projector": {"type": "identity"},
            },
            "action_encoder": {
                "output_dim": 4,
                "input_dim": 32,
                "d_model": 32,
                "nhead": 2,
                "num_layers": 1,
                "max_chunk": 3,
                "queue_size": 64,
            },
            "action_embed": {"patch_embed": False, "input_dim": 4},
            "predictor": {
                "depth": 1,
                "heads": 2,
                "mlp_dim": 64,
                "dim_head": 16,
                "dropout": 0.0,
                "emb_dropout": 0.0,
                "hidden_dim": 32,
                "projector": {"type": "mlp"},
            },
            "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.09, "num_proj": 64}}},
        }
    return OmegaConf.create(cfg)


def _ddp_sigreg_worker(rank: int, world_size: int, init_file: str, ref_file: str, out_file: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ref_data = torch.load(ref_file, weights_only=False)
        x_full = ref_data["x_full"]
        w_init = ref_data["w_init"]
        loss_ref = ref_data["loss_ref"]
        ref_grad = ref_data["ref_grad"]
        D = x_full.size(-1)
        B_global = x_full.size(1)

        # DDP 2-rank computation with warning capture.
        lin = torch.nn.Linear(D, D, bias=False)
        with torch.no_grad():
            lin.weight.copy_(w_init)
        ddp_lin = DDP(lin, find_unused_parameters=False)
        sigreg = SIGReg(knots=17, num_proj=64)

        b_local = B_global // world_size
        x_local = x_full[:, rank * b_local : (rank + 1) * b_local]

        # Rank 0 uses the exact same RNG seed as reference so broadcast(A, src=0) matches.
        torch.manual_seed(777 if rank == 0 else 12345 + rank)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loss = sigreg(ddp_lin(x_local))
            loss.backward()

        c10d_warnings = [
            str(w.message) for w in caught if "allreduce" in str(w.message).lower()
        ]

        # Also test DDP(find_unused_parameters=False) on tiny HJEPA (use_mask_token=False).
        torch.manual_seed(42)
        cfg = _make_tiny_hjepa_cfg(num_levels=2)
        world_model, losses = create_world_model(cfg)
        ddp_wm = DDP(world_model, find_unused_parameters=False)

        B = 2
        T1 = 7  # L=2 fixed stride 2: (4-1)*2 + 1 = 7 frames
        batch = {
            "pixels_level1": torch.randn(B, T1, 3, 28, 28),
            "action_level1": torch.randn(B, T1, 10),
        }
        out = ddp_wm.module.encode_hierarchical(batch)
        total = None
        for lvl in range(1, 3):
            jepa = ddp_wm.module.get_level(lvl)
            pred = jepa.predict(out[f"embed_{lvl}"][:, :3], out[f"action_{lvl}"][:, :3])
            l = (pred - out[f"embed_{lvl}"][:, 1:4]).square().mean()
            total = l if total is None else total + l
        total.backward()
        unused = [
            name
            for name, p in ddp_wm.module.named_parameters()
            if p.requires_grad and p.grad is None
        ]

        if rank == 0:
            torch.save(
                {
                    "loss_diff": float((loss.detach() - loss_ref).abs().item()),
                    "grad_max_diff": float((lin.weight.grad - ref_grad).abs().max().item()),
                    "c10d_warnings": c10d_warnings,
                    "unused_params": unused,
                },
                out_file,
            )
    finally:
        dist.destroy_process_group()


def test_ddp_sigreg_parity_and_no_unused_params(tmp_path: Path):
    # Compute single-process global-batch reference before spawning DDP workers.
    torch.manual_seed(999)
    T, B_global, D = 4, 16, 12
    x_full = torch.randn(T, B_global, D)
    w_init = torch.randn(D, D)

    lin_ref = torch.nn.Linear(D, D, bias=False)
    with torch.no_grad():
        lin_ref.weight.copy_(w_init)
    sigreg_ref = SIGReg(knots=17, num_proj=64)
    torch.manual_seed(777)
    loss_ref = sigreg_ref(lin_ref(x_full))
    loss_ref.backward()

    ref_file = str(tmp_path / "ddp_ref.pt")
    torch.save(
        {
            "x_full": x_full,
            "w_init": w_init,
            "loss_ref": loss_ref.detach(),
            "ref_grad": lin_ref.weight.grad.detach().clone(),
        },
        ref_file,
    )

    init_file = str(tmp_path / "ddp_init")
    out_file = str(tmp_path / "ddp_out.pt")
    mp.spawn(
        _ddp_sigreg_worker,
        args=(2, init_file, ref_file, out_file),
        nprocs=2,
        join=True,
    )
    res = torch.load(out_file, weights_only=False)
    assert res["c10d_warnings"] == [], f"Unexpected c10d warnings: {res['c10d_warnings']}"
    assert res["loss_diff"] < 1e-5, f"DDP SIGReg loss mismatch: {res['loss_diff']}"
    assert res["grad_max_diff"] < 1e-5, f"DDP SIGReg grad mismatch: {res['grad_max_diff']}"
    assert res["unused_params"] == [], f"Unused HJEPA params: {res['unused_params']}"


def test_hdf5_fork_safety_and_per_frame_reads(tmp_path: Path):
    h5_path = tmp_path / "synth_pusht.h5"
    _make_synthetic_h5(h5_path, ep_lengths=[50, 60], img_size=28)

    ds = HDF5Dataset(
        name="synth_pusht",
        keys_to_load=["pixels", "action", "state", "block_ori"],
        keys_to_cache=["action", "state"],
        keys_to_merge={"agent_xy": {"key": "state", "start": 0, "end": 2}},
        cache_dir=tmp_path,
        level1={"frameskip": 5, "num_steps": 4},
        level2={"frameskip": 2, "window_size": 1, "num_steps": 4},
    )
    # Handle must be closed after __init__ / merge_col for fork safety.
    assert ds.h5_file is None
    assert ds._h5_pid is None
    assert isinstance(ds.clip_indices, np.ndarray)
    assert ds.clip_indices.dtype == np.int32
    assert ds.clip_indices.ndim == 2 and ds.clip_indices.shape[1] == 2

    sample = ds[0]
    assert ds.h5_file is not None
    assert ds._h5_pid == os.getpid()
    assert sample["pixels_level1"].shape == (7, 3, 28, 28)

    # Verify per-frame read matches raw HDF5 slice bit-for-bit.
    with h5py.File(h5_path, "r") as f:
        expected = torch.from_numpy(f["pixels"][0:35:5]).permute(0, 3, 1, 2)
    assert torch.equal(sample["pixels_level1"], expected)

    # Verify pickle / __getstate__ clears open handle.
    restored = pickle.loads(pickle.dumps(ds))
    assert restored.h5_file is None
    assert restored._h5_pid is None
    sample2 = restored[0]
    assert torch.equal(sample2["pixels_level1"], expected)

    # Simulate forked child PID mismatch.
    restored._h5_pid = -1
    sample3 = restored[0]
    assert restored._h5_pid == os.getpid()
    assert torch.equal(sample3["pixels_level1"], expected)


def test_uncentered_rankme_detects_constant_collapse():
    collapsed = torch.ones(32, 16) * 3.14
    erank_collapsed = rankme_effective_rank(collapsed, center=False)
    assert abs(float(erank_collapsed.item()) - 1.0) < 1e-4

    torch.manual_seed(0)
    healthy = torch.randn(64, 16)
    erank_healthy = rankme_effective_rank(healthy, center=False)
    assert float(erank_healthy.item()) > 10.0


def test_ar_predictor_pos_embedding_and_runtime_helpers():
    pred = ARPredictor(
        num_frames=3,
        depth=1,
        heads=2,
        mlp_dim=64,
        input_dim=32,
        hidden_dim=32,
        dim_head=16,
    )
    assert tuple(pred.pos_embedding.shape) == (1, 3, 32)

    # Precision adaptation on CPU
    assert detect_runtime_precision("bf16-mixed", accelerator="cpu") == "32-true"
    assert detect_runtime_precision("auto", accelerator="cpu") == "32-true"

    # Val loader sanitization
    val_cfg = _sanitize_loader_kwargs(
        {"batch_size": 64, "num_workers": 8, "persistent_workers": True, "prefetch_factor": 8},
        is_val=True,
    )
    assert val_cfg["persistent_workers"] is False
    assert val_cfg["prefetch_factor"] == 2

    zero_worker_cfg = _sanitize_loader_kwargs(
        {"batch_size": 64, "num_workers": 0, "persistent_workers": True, "prefetch_factor": 4},
        is_val=False,
    )
    assert zero_worker_cfg["persistent_workers"] is False
    assert "prefetch_factor" not in zero_worker_cfg

    base_train = {
        "batch_size": 128,
        "num_workers": 4,
        "persistent_workers": True,
        "prefetch_factor": 8,
        "pin_memory": True,
    }
    low_ram = _sanitize_loader_kwargs(base_train, is_val=False, host_ram_gb=12.7)
    assert low_ram["num_workers"] == 2
    assert low_ram["prefetch_factor"] == 2
    assert low_ram["pin_memory"] is False
    assert low_ram["persistent_workers"] is False

    mid_ram = _sanitize_loader_kwargs(base_train, is_val=False, host_ram_gb=30.0)
    assert mid_ram["num_workers"] == 4
    assert mid_ram["prefetch_factor"] == 2
    assert mid_ram["pin_memory"] is True

    high_ram = _sanitize_loader_kwargs(base_train, is_val=False, host_ram_gb=128.0)
    assert high_ram["num_workers"] == 4
    assert high_ram["prefetch_factor"] == 8
    assert high_ram["pin_memory"] is True


def test_baseline_smoke_forward_and_fp16_nan_guard():
    cfg = _make_tiny_hjepa_cfg(num_levels=2)
    world_model, losses = create_world_model(cfg)
    logged = {}
    mod = SimpleNamespace(
        model=world_model,
        log_dict=lambda d, **kw: logged.update(d),
        **losses,
    )
    batch = {
        "pixels_level1": torch.randint(0, 255, (4, 7, 3, 28, 28), dtype=torch.uint8),
        "action_level1": torch.randn(4, 7, 10),
    }

    def norm(b):
        b["pixels_level1"] = b["pixels_level1"].float() / 255.0

    out = hjepa_forward(mod, batch, "fit", cfg, normalize_batch=norm)
    assert torch.isfinite(out["loss"])
    assert "fit/erank_min_level1" in logged
    assert "fit/erank_min_level2" in logged
    out["loss"].backward()

    # Check _is_fp16_mixed_fit helper
    fp16_cfg = OmegaConf.create({"trainer": {"precision": "16-mixed"}})
    bf16_cfg = OmegaConf.create({"trainer": {"precision": "bf16-mixed"}})
    assert _is_fp16_mixed_fit(mod, "fit", fp16_cfg) is True
    assert _is_fp16_mixed_fit(mod, "val", fp16_cfg) is False
    assert _is_fp16_mixed_fit(mod, "fit", bf16_cfg) is False
