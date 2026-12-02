"""Phase 1 variable-length episode loader & masked training (Arm 1b) tests."""

from __future__ import annotations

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

from data import Compose, get_column_normalizer
from hjepa_utils import create_world_model, hjepa_forward
from loss import SIGReg, masked_mse_loss
from stable_worldmodel.data.dataset import HDF5Dataset
from test_phase0_hardening import _make_synthetic_h5, _make_tiny_hjepa_cfg


def test_zero_episode_rejection_at_l2_and_l3(tmp_path: Path):
    # Mix of short episodes (16..55 env steps) and long episodes (80..100 env steps).
    # Fixed L=3 requires (4-1)*2*2 + 1 = 13 frames -> 65 env steps, so all <=64-step episodes drop!
    ep_lengths = [16, 20, 32, 45, 55, 64, 80, 100]
    _make_synthetic_h5(tmp_path / "pusht_mix.h5", ep_lengths=ep_lengths, img_size=28)

    for num_levels in (2, 3):
        lvl_kwargs = {
            "level1": {"frameskip": 5, "num_steps": 4},
            "level2": {"frameskip": 2, "window_size": 1, "num_steps": 4},
        }
        if num_levels == 3:
            lvl_kwargs["level3"] = {"frameskip": 2, "window_size": 1, "num_steps": 4}

        ds_fixed = HDF5Dataset(
            name="pusht_mix",
            keys_to_load=["pixels", "action", "state"],
            keys_to_cache=["action", "state"],
            cache_dir=tmp_path,
            variable_length=False,
            **lvl_kwargs,
        )
        ds_var = HDF5Dataset(
            name="pusht_mix",
            keys_to_load=["pixels", "action", "state"],
            keys_to_cache=["action", "state"],
            cache_dir=tmp_path,
            variable_length=True,
            min_valid_frames=4,
            **lvl_kwargs,
        )

        # Attach normalizer to verify padded slots stay strictly zero post-normalization.
        norm = Compose(
            get_column_normalizer(ds_var, "action", "action"),
            get_column_normalizer(ds_var, "state", "state"),
        )
        ds_var.transform = norm

        fixed_eps = {ep for ep, _ in ds_fixed.clip_indices}
        var_eps = {ep for ep, _ in ds_var.clip_indices}
        assert len(var_eps) == len(ep_lengths), f"Expected 0% rejection at L={num_levels}"
        if num_levels == 3:
            assert len(fixed_eps) == 2  # only 80 and 100 survive fixed span=65

        # Inspect shortest episode (length=16 -> 4 valid frames, rest zero-padded).
        s0 = ds_var[0]
        max_f = ds_var.max_level1_frames
        assert int(s0["valid_len"].item()) == 4
        assert s0["pixels_level1"].shape == (max_f, 3, 28, 28)
        assert s0["action_level1"].shape == (max_f, 10)
        assert torch.all(s0["pixels_level1"][4:] == 0)
        assert torch.all(s0["action_level1"][4:] == 0)
        assert torch.all(s0["state_level1"][4:] == 0)


def test_eighty_percent_short_batch_zero_nan_at_l3():
    torch.manual_seed(42)
    cfg = _make_tiny_hjepa_cfg(num_levels=3)
    world_model, losses = create_world_model(cfg)
    mod = SimpleNamespace(
        model=world_model,
        log_dict=lambda *a, **kw: None,
        **losses,
    )

    # B=10: 8 clips have only 4 valid frames (< L3 span of 13 frames!), 2 clips have 13 frames.
    B, T1 = 10, 13
    valid_len = torch.tensor([4, 4, 4, 4, 4, 4, 4, 4, 13, 13], dtype=torch.long)
    batch = {
        "pixels_level1": torch.randn(B, T1, 3, 28, 28),
        "action_level1": torch.randn(B, T1, 10),
        "valid_len": valid_len,
    }
    out = hjepa_forward(mod, batch, "fit", cfg, normalize_batch=lambda b: None)
    assert torch.isfinite(out["loss"])
    for lvl in (1, 2, 3):
        assert torch.isfinite(out[f"loss_level{lvl}"])
    out["loss"].backward()
    for name, p in world_model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"

    # Extreme edge case: 100% of batch has valid_len=4 (0 valid transitions at Level 3).
    world_model.zero_grad()
    batch_all_short = {
        "pixels_level1": torch.randn(4, T1, 3, 28, 28),
        "action_level1": torch.randn(4, T1, 10),
        "valid_len": torch.tensor([4, 4, 4, 4], dtype=torch.long),
    }
    out_short = hjepa_forward(mod, batch_all_short, "fit", cfg, normalize_batch=lambda b: None)
    assert torch.isfinite(out_short["loss"])
    out_short["loss"].backward()
    for name, p in world_model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in all-short {name}"


def _ddp_uneven_masked_sigreg_worker(
    rank: int, world_size: int, init_file: str, ref_file: str, out_file: str
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ref = torch.load(ref_file, weights_only=False)
        x_full = ref["x_full"]
        mask_full = ref["mask_full"]
        w_init = ref["w_init"]
        T, B_global, D = x_full.shape

        lin = torch.nn.Linear(D, D, bias=False)
        with torch.no_grad():
            lin.weight.copy_(w_init)
        ddp_lin = DDP(lin, find_unused_parameters=False)
        sigreg = SIGReg(knots=17, num_proj=64, min_valid=4)

        b_local = B_global // world_size
        x_local = x_full[:, rank * b_local : (rank + 1) * b_local]
        m_local = mask_full[:, rank * b_local : (rank + 1) * b_local]

        torch.manual_seed(555 if rank == 0 else 9999 + rank)
        loss = sigreg(ddp_lin(x_local), valid_mask=m_local)
        loss.backward()

        if rank == 0:
            torch.save(
                {
                    "loss_diff": float((loss.detach() - ref["loss_ref"]).abs().item()),
                    "grad_max_diff": float(
                        (lin.weight.grad - ref["grad_ref"]).abs().max().item()
                    ),
                },
                out_file,
            )
    finally:
        dist.destroy_process_group()


def test_masked_mse_and_uneven_ddp_sigreg_equivalence(tmp_path: Path):
    # 1) Masked MSE equivalence on full unpadded clips.
    torch.manual_seed(11)
    pred = torch.randn(8, 3, 16, requires_grad=True)
    tgt = torch.randn(8, 3, 16)
    loss_plain = torch.nn.functional.mse_loss(pred, tgt)
    loss_masked = masked_mse_loss(pred, tgt, valid_mask=torch.ones(8, 3, dtype=torch.bool))
    assert abs(float((loss_plain - loss_masked).item())) < 1e-6

    # 2) Uneven valid-row counts across 2 DDP ranks match single-process global masked SIGReg.
    torch.manual_seed(101)
    T, B_global, D = 4, 16, 12
    x_full = torch.randn(T, B_global, D)
    w_init = torch.randn(D, D)
    # Rank 0 (cols 0..7) has almost all valid; Rank 1 (cols 8..15) has many masked rows,
    # including a timestep where Rank 1 has ONLY 1 valid row while Rank 0 has 7!
    mask_full = torch.ones(T, B_global, dtype=torch.bool)
    mask_full[1, 10:] = False
    mask_full[2, 9:] = False
    mask_full[3, 8:] = False  # Rank 1 has 0 valid rows at t=3, Rank 0 has 8 (>= min_valid=4)!

    lin_ref = torch.nn.Linear(D, D, bias=False)
    with torch.no_grad():
        lin_ref.weight.copy_(w_init)
    sigreg_ref = SIGReg(knots=17, num_proj=64, min_valid=4)
    torch.manual_seed(555)
    loss_ref = sigreg_ref(lin_ref(x_full), valid_mask=mask_full)
    loss_ref.backward()

    ref_file = str(tmp_path / "uneven_ref.pt")
    torch.save(
        {
            "x_full": x_full,
            "mask_full": mask_full,
            "w_init": w_init,
            "loss_ref": loss_ref.detach(),
            "grad_ref": lin_ref.weight.grad.detach().clone(),
        },
        ref_file,
    )
    init_file = str(tmp_path / "uneven_init")
    out_file = str(tmp_path / "uneven_out.pt")
    mp.spawn(
        _ddp_uneven_masked_sigreg_worker,
        args=(2, init_file, ref_file, out_file),
        nprocs=2,
        join=True,
    )
    res = torch.load(out_file, weights_only=False)
    assert res["loss_diff"] < 1e-5, f"Uneven DDP SIGReg loss diff: {res['loss_diff']}"
    assert res["grad_max_diff"] < 1e-5, f"Uneven DDP SIGReg grad diff: {res['grad_max_diff']}"


def test_arm1b_smoke_optimization_steps():
    torch.manual_seed(7)
    cfg = _make_tiny_hjepa_cfg(num_levels=3)
    world_model, losses = create_world_model(cfg)
    opt = torch.optim.AdamW(world_model.parameters(), lr=1e-3)
    logged = {}
    mod = SimpleNamespace(
        model=world_model,
        log_dict=lambda d, **kw: logged.update(d),
        **losses,
    )
    B, T1 = 8, 13
    batch = {
        "pixels_level1": torch.randn(B, T1, 3, 28, 28),
        "action_level1": torch.randn(B, T1, 10),
        "valid_len": torch.tensor([4, 6, 8, 10, 13, 13, 13, 13], dtype=torch.long),
    }
    first_loss = None
    last_loss = None
    for _ in range(3):
        opt.zero_grad()
        out = hjepa_forward(mod, batch, "fit", cfg, normalize_batch=lambda b: None)
        loss = out["loss"]
        assert torch.isfinite(loss)
        if first_loss is None:
            first_loss = float(loss.item())
        last_loss = float(loss.item())
        loss.backward()
        opt.step()

    assert last_loss < first_loss
    for lvl in (1, 2, 3):
        assert float(logged[f"fit/erank_min_level{lvl}"].item()) > 1.0
