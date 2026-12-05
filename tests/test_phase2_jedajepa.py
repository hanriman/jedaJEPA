"""Phase 2 JedaJEPA elastic model, slow-space surprise, and DDP/checkpoint tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from hjepa_utils import create_world_model, hjepa_forward
from test_phase0_hardening import _make_tiny_hjepa_cfg


def _make_tiny_jedajepa_cfg(
    num_levels: int = 3,
    *,
    d2_min: int = 2,
    d2_max: int = 4,
    d3_min: int = 2,
    d3_max: int = 3,
    eta_target: float = 0.7,
    eta_warmup_start: int = 0,
    eta_warmup_end: int = 0,
    surprise_mode: str = "slow",
):
    cfg = OmegaConf.to_container(_make_tiny_hjepa_cfg(num_levels=num_levels), resolve=True)
    cfg["data"]["dataset"]["variable_length"] = True
    cfg["data"]["dataset"]["min_valid_frames"] = 4
    cfg["data"]["dataset"]["max_level1_frames"] = 13 if num_levels == 2 else 25
    levels_cfg = {
        "level2": {
            "delta_min": d2_min,
            "delta_max": d2_max,
            "num_slots": 4 if num_levels == 2 else 10,
        }
    }
    if num_levels >= 3:
        levels_cfg["level3"] = {
            "delta_min": d3_min,
            "delta_max": d3_max,
            "num_slots": 4,
        }
    cfg["elastic"] = {
        "enabled": True,
        "eta_target": eta_target,
        "eta_warmup_start": eta_warmup_start,
        "eta_warmup_end": eta_warmup_end,
        "tau_surp": 0.5,
        "surprise_mode": surprise_mode,
        "ema_decay": 0.99,
        "duration_weighted_mse": "auto",
        "levels": levels_cfg,
    }
    return OmegaConf.create(cfg)


def test_causality_sliding_forecast_and_slow_surprise():
    torch.manual_seed(42)
    cfg = _make_tiny_jedajepa_cfg(num_levels=2)
    model, _ = create_world_model(cfg)
    model.eval()

    B, T1, D = 2, 13, 32
    emb = torch.randn(B, T1, D)
    act = torch.randn(B, T1, D)

    jepa1 = model.get_level(1)
    z_hat_orig = jepa1.predict_one_step_sliding(emb, act)  # (B, 12, D), idx k forecasts t=k+1
    u_orig = model.compute_slow_surprise(level=2, prev_emb=emb, prev_act=act)  # (B, 13)

    # Perturb frame t_pert and action t_pert with non-constant noise (constant shifts are
    # LayerNorm-invariant in ResidualLatentMLP) for t_pert = 6 (past pos_embedding width 3).
    t_pert = 6
    emb_pert = emb.clone()
    act_pert = act.clone()
    emb_pert[:, t_pert] += torch.randn_like(emb_pert[:, t_pert]) * 10.0
    act_pert[:, t_pert] += torch.randn_like(act_pert[:, t_pert]) * 10.0

    z_hat_pert = jepa1.predict_one_step_sliding(emb_pert, act_pert)
    u_pert = model.compute_slow_surprise(level=2, prev_emb=emb_pert, prev_act=act_pert)

    # Forecasts for steps <= t_pert (i.e., z_hat[:, :t_pert] predicting frames 1..t_pert)
    # depend ONLY on frames/actions 0..t_pert-1 -> identically zero delta!
    assert torch.equal(z_hat_orig[:, :t_pert], z_hat_pert[:, :t_pert])
    # Surprise u_t at steps <= t_pert - 1 depends ONLY on frames/actions <= t_pert - 1.
    assert torch.equal(u_orig[:, :t_pert], u_pert[:, :t_pert])
    # Meanwhile u[:, t_pert] SHOULD react to the large perturbation of frame t_pert.
    assert (u_orig[:, t_pert] - u_pert[:, t_pert]).abs().max().item() > 1e-3


def test_stop_gradient_on_surprise():
    torch.manual_seed(13)
    cfg = _make_tiny_jedajepa_cfg(num_levels=2)
    model, _ = create_world_model(cfg)
    model.train()

    emb = torch.randn(3, 13, 32, requires_grad=True)
    act = torch.randn(3, 13, 32, requires_grad=True)
    u = model.compute_slow_surprise(level=2, prev_emb=emb, prev_act=act)
    assert not u.requires_grad
    assert u.grad_fn is None
    for p in model.parameters():
        assert p.grad is None


def test_pointwise_goal_encoding_invariance():
    torch.manual_seed(7)
    cfg = _make_tiny_jedajepa_cfg(num_levels=3)
    model, _ = create_world_model(cfg)
    model.eval()

    B, T1 = 2, 9
    pixels = torch.randn(B, T1, 3, 28, 28)
    target_t = 5

    # Encode full multi-frame batch pointwise bottom-up through E^(1) -> E^(2) -> E^(3).
    with torch.no_grad():
        batch_z1 = model.get_level(1).encoder.encode_info({"pixels": pixels}, key="pixels")["embed"].reshape(B, T1, -1)
        batch_z2 = model.get_level(2).encoder.encode_info({"embed_1": batch_z1}, key="embed_1")["embed"].reshape(B, T1, -1)
        batch_z3 = model.get_level(3).encoder.encode_info({"embed_2": batch_z2}, key="embed_2")["embed"].reshape(B, T1, -1)

        # Standalone single goal frame (B, 1, 3, 28, 28)
        goal_px = pixels[:, target_t : target_t + 1]
        single_z1 = model.get_level(1).encoder.encode_info({"pixels": goal_px}, key="pixels")["embed"].reshape(B, 1, -1)
        single_z2 = model.get_level(2).encoder.encode_info({"embed_1": single_z1}, key="embed_1")["embed"].reshape(B, 1, -1)
        single_z3 = model.get_level(3).encoder.encode_info({"embed_2": single_z2}, key="embed_2")["embed"].reshape(B, 1, -1)

    assert torch.allclose(single_z1[:, 0], batch_z1[:, target_t], atol=1e-5)
    assert torch.allclose(single_z2[:, 0], batch_z2[:, target_t], atol=1e-5)
    assert torch.allclose(single_z3[:, 0], batch_z3[:, target_t], atol=1e-5)


def test_backward_compatibility_fixed_delta2_and_eta_warmup():
    torch.manual_seed(21)
    cfg = _make_tiny_jedajepa_cfg(
        num_levels=2,
        d2_min=2,
        d2_max=2,
        eta_target=0.0,
        eta_warmup_start=1000,
        eta_warmup_end=2500,
    )
    model, losses = create_world_model(cfg)
    B, T1 = 4, 7  # Fixed L=2 span: 7 frames -> boundary slots [0, 2, 4, 6]
    batch = {
        "pixels_level1": torch.randn(B, T1, 3, 28, 28),
        "action_level1": torch.randn(B, T1, 10),
        "valid_len": torch.full((B,), T1, dtype=torch.long),
    }
    out = model.encode_hierarchical(batch, global_step=0)
    assert out["embed_1"].shape == (B, 4, 32)
    assert out["embed_2"].shape == (B, 4, 32)
    assert out["action_2"].shape == (B, 4, 32)
    expected_slots = torch.tensor([0, 2, 4, 6], dtype=torch.long).unsqueeze(0).expand(B, -1)
    assert torch.equal(out["t_slots_2"], expected_slots)
    assert torch.all(out["delta_trans_2"] == 2)
    assert torch.all(out["valid_state_2"])
    assert torch.all(out["valid_trans_2"])

    # Verify linear eta warmup schedule on a full elastic config.
    cfg_warm = _make_tiny_jedajepa_cfg(
        num_levels=2, eta_target=0.7, eta_warmup_start=1000, eta_warmup_end=2500
    )
    m_warm, _ = create_world_model(cfg_warm)
    assert m_warm.current_eta(0) == 0.0
    assert m_warm.current_eta(999) == 0.0
    assert abs(m_warm.current_eta(1750) - 0.35) < 1e-6
    assert abs(m_warm.current_eta(2500) - 0.7) < 1e-6
    assert abs(m_warm.current_eta(5000) - 0.7) < 1e-6


def test_arm5_raw_surprise_and_arm6_fine_contact_weighting():
    torch.manual_seed(9)
    # Arm 5: raw-space surprise control
    cfg5 = _make_tiny_jedajepa_cfg(num_levels=2, surprise_mode="raw")
    m5, losses5 = create_world_model(cfg5)
    mod5 = SimpleNamespace(model=m5, log_dict=lambda *a, **kw: None, **losses5)
    batch = {
        "pixels_level1": torch.randn(4, 13, 3, 28, 28),
        "action_level1": torch.randn(4, 13, 10),
        "valid_len": torch.tensor([6, 9, 13, 13], dtype=torch.long),
    }
    out5 = hjepa_forward(mod5, batch, "fit", cfg5, normalize_batch=lambda b: None)
    assert torch.isfinite(out5["loss"])
    out5["loss"].backward()

    # Arm 6: delta_min=1 with automatic duration-weighted MSE
    cfg6 = _make_tiny_jedajepa_cfg(num_levels=2, d2_min=1, d2_max=4)
    m6, losses6 = create_world_model(cfg6)
    mod6 = SimpleNamespace(model=m6, log_dict=lambda *a, **kw: None, **losses6)
    out6 = hjepa_forward(mod6, batch, "fit", cfg6, normalize_batch=lambda b: None)
    assert "trans_weight_2" in out6
    assert torch.allclose(out6["trans_weight_2"], out6["delta_trans_2"].float() / 2.5)
    assert torch.isfinite(out6["loss"])
    out6["loss"].backward()


class _JedaDDPWrapper(torch.nn.Module):
    def __init__(self, model, losses, cfg):
        super().__init__()
        self.model = model
        self.cfg = cfg
        for k, v in losses.items():
            setattr(self, k, v)

    def log_dict(self, *args, **kwargs):
        pass

    def forward(self, batch):
        out = hjepa_forward(self, batch, "fit", self.cfg, normalize_batch=lambda b: None)
        return out["loss"]


def _ddp_jedajepa_worker(rank: int, world_size: int, init_file: str, ckpt_file: str, out_file: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(42)
        cfg = _make_tiny_jedajepa_cfg(num_levels=3, eta_target=0.7)
        model, losses = create_world_model(cfg)
        wrapper = _JedaDDPWrapper(model, losses, cfg)
        ddp_mod = DDP(wrapper, find_unused_parameters=False, broadcast_buffers=True)
        opt = torch.optim.AdamW(ddp_mod.parameters(), lr=1e-3)

        torch.manual_seed(100 + rank)
        B, T1 = 4, 25
        batch = {
            "pixels_level1": torch.randn(B, T1, 3, 28, 28),
            "action_level1": torch.randn(B, T1, 10),
            "valid_len": torch.tensor([8, 16, 25, 25], dtype=torch.long),
        }
        # Run 2 training steps to populate ring buffers and surprise EMAs across broadcast_buffers=True.
        for _ in range(2):
            opt.zero_grad()
            loss = ddp_mod(batch)
            loss.backward()
            opt.step()

        if rank == 0:
            sd = ddp_mod.module.model.state_dict()
            torch.save(sd, ckpt_file)

            # Strict reload into a fresh model instance and verify buffers match bit-for-bit.
            fresh_model, _ = create_world_model(cfg)
            fresh_model.load_state_dict(torch.load(ckpt_file, weights_only=True), strict=True)

            j2 = ddp_mod.module.model.get_level(2)
            j2_fresh = fresh_model.get_level(2)
            j3 = ddp_mod.module.model.get_level(3)
            j3_fresh = fresh_model.get_level(3)

            torch.save(
                {
                    "loss_finite": bool(torch.isfinite(loss).item()),
                    "q2_equal": bool(torch.equal(j2.latent_action_queues, j2_fresh.latent_action_queues)),
                    "q2_lens": j2_fresh.latent_action_queue_lens.tolist(),
                    "q3_equal": bool(torch.equal(j3.latent_action_queues, j3_fresh.latent_action_queues)),
                    "q3_lens": j3_fresh.latent_action_queue_lens.tolist(),
                    "ema2_equal": bool(torch.equal(ddp_mod.module.model.surprise_ema_l2, fresh_model.surprise_ema_l2)),
                    "ema2_init": fresh_model.surprise_ema_init_l2.tolist(),
                    "ema3_equal": bool(torch.equal(ddp_mod.module.model.surprise_ema_l3, fresh_model.surprise_ema_l3)),
                    "ema3_init": fresh_model.surprise_ema_init_l3.tolist(),
                },
                out_file,
            )
    finally:
        dist.destroy_process_group()


def test_ddp_jedajepa_and_checkpoint_roundtrip(tmp_path: Path):
    init_file = str(tmp_path / "jeda_ddp_init")
    ckpt_file = str(tmp_path / "jeda_ckpt.pt")
    out_file = str(tmp_path / "jeda_out.pt")
    mp.spawn(
        _ddp_jedajepa_worker,
        args=(2, init_file, ckpt_file, out_file),
        nprocs=2,
        join=True,
    )
    res = torch.load(out_file, weights_only=False)
    assert res["loss_finite"] is True
    assert res["q2_equal"] is True
    assert sum(res["q2_lens"]) > 0
    assert res["q3_equal"] is True
    assert sum(res["q3_lens"]) > 0
    assert res["ema2_equal"] is True
    assert any(res["ema2_init"])
    assert res["ema3_equal"] is True
    assert any(res["ema3_init"])


def test_level2_ema_normalization_fp16_nan_resilience_and_val_eta_stationarity():
    torch.manual_seed(77)
    cfg = _make_tiny_jedajepa_cfg(
        num_levels=2, eta_target=0.7, eta_warmup_start=0, eta_warmup_end=0
    )
    model, losses = create_world_model(cfg)
    model.train()

    B, T1, D = 4, 13, 32
    emb = torch.randn(B, T1, D) * 5.0
    act = torch.randn(B, T1, D)
    valid_trans = torch.ones(B, T1 - 1, dtype=torch.bool)

    # First call initializes surprise_ema_l2 and normalizes u_steps around ~1.0.
    u_raw = model.compute_slow_surprise(
        level=2, prev_emb=emb, prev_act=act, prev_valid_trans=valid_trans, update_ema=False, normalize_ema=False
    )
    u_norm = model.compute_slow_surprise(
        level=2, prev_emb=emb, prev_act=act, prev_valid_trans=valid_trans, update_ema=True, normalize_ema=True
    )
    assert bool(model.surprise_ema_init_l2[0].item()) is True
    assert abs(float(model.surprise_ema_l2[0].item()) - float(u_raw[:, 1:].mean().item())) < 1e-4
    assert abs(float(u_norm[:, 1:].mean().item()) - 1.0) < 1e-4

    # FP16 NaN/inf resilience: _sample_elastic_segments must not crash torch.multinomial.
    u_corrupt = u_norm.clone()
    u_corrupt[0, 1:] = float("nan")
    u_corrupt[1, 1:] = float("inf")
    t_slots, delta_trans, valid_state, vt = model._sample_elastic_segments(
        u_tilde=u_corrupt,
        prev_valid_len=torch.full((B,), T1, dtype=torch.long),
        num_slots=4,
        delta_min=2,
        delta_max=4,
        eta=0.7,
        tau_surp=0.5,
    )
    assert valid_state[:, 0].all()
    assert torch.isfinite(delta_trans.float()).all()

    # Validation stage must force eta=0.0 (stationary uniform distribution) even at high global_step.
    calls = []
    orig_sampler = model._sample_elastic_segments

    def _spy_sampler(*args, **kwargs):
        calls.append(kwargs["eta"])
        return orig_sampler(*args, **kwargs)

    model._sample_elastic_segments = _spy_sampler
    mod = SimpleNamespace(model=model, global_step=5000, log_dict=lambda *a, **kw: None, **losses)
    batch = {
        "pixels_level1": torch.randn(B, T1, 3, 28, 28),
        "action_level1": torch.randn(B, T1, 10),
        "valid_len": torch.full((B,), T1, dtype=torch.long),
    }
    hjepa_forward(mod, batch, "val", cfg, normalize_batch=lambda b: None)
    hjepa_forward(mod, batch, "fit", cfg, normalize_batch=lambda b: None)
    assert calls == [0.0, 0.7]


def test_two_pass_sparse_grad_vit_parity_and_eta_zero_surprise_skip():
    torch.manual_seed(55)
    # 1) Active eta > 0 at L=3: Pass 1 runs no_grad + eval BN, Pass 2 runs grad on <= 12 frames/clip,
    #    and gradients match sparse_level1_encode=False under eval() BN.
    cfg = _make_tiny_jedajepa_cfg(
        num_levels=3, eta_target=0.7, eta_warmup_start=0, eta_warmup_end=0
    )
    m_sparse, losses_sparse = create_world_model(cfg)
    m_dense, losses_dense = create_world_model(cfg)
    m_dense.load_state_dict(m_sparse.state_dict())

    B, T1 = 3, 25
    batch = {
        "pixels_level1": torch.randn(B, T1, 3, 28, 28),
        "action_level1": torch.randn(B, T1, 10),
        "valid_len": torch.tensor([12, 20, 25], dtype=torch.long),
    }

    # Verify Pass 1 in train() mode leaves encoder BN running stats untouched during Pass 1
    # while Pass 2 updates BN strictly on kept frames.
    m_sparse.train()
    bn1 = m_sparse.get_level(1).encoder.projector.net[1]
    mean_init = bn1.running_mean.clone()

    vit_calls: list[tuple[bool, int]] = []
    orig_enc = m_sparse.get_level(1).encoder.encode_info

    def _spy_enc(info, *args, **kwargs):
        vit_calls.append((torch.is_grad_enabled(), int(info["pixels"].size(0) * info["pixels"].size(1))))
        return orig_enc(info, *args, **kwargs)

    m_sparse.get_level(1).encoder.encode_info = _spy_enc
    out_train = m_sparse.encode_hierarchical(batch, sparse_level1_encode=True, global_step=100)
    assert len(vit_calls) == 2
    assert vit_calls[0] == (False, int(batch["valid_len"].sum().item()))
    assert vit_calls[1][0] is True
    assert vit_calls[1][1] <= B * 12
    assert vit_calls[1][1] < int(batch["valid_len"].sum().item())
    assert not torch.equal(bn1.running_mean, mean_init)

    # Exact mathematical & gradient parity under eval() BN with matched RNG state.
    m_sparse.get_level(1).encoder.encode_info = orig_enc
    m_dense.load_state_dict(m_sparse.state_dict())
    m_sparse.eval()
    m_dense.eval()
    mod_sparse = SimpleNamespace(model=m_sparse, global_step=100, log_dict=lambda *a, **kw: None, **losses_sparse)
    mod_dense = SimpleNamespace(model=m_dense, global_step=100, log_dict=lambda *a, **kw: None, **losses_dense)

    torch.manual_seed(777)
    l_sparse = hjepa_forward(
        mod_sparse, batch, "fit", cfg, normalize_batch=lambda b: None, sparse_level1_encode=True
    )["loss"]
    torch.manual_seed(777)
    l_dense = hjepa_forward(
        mod_dense, batch, "fit", cfg, normalize_batch=lambda b: None, sparse_level1_encode=False
    )["loss"]
    assert abs(float((l_sparse - l_dense).item())) < 1e-5

    l_sparse.backward()
    l_dense.backward()
    for (n1, p1), (n2, p2) in zip(m_sparse.named_parameters(), m_dense.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"Grad presence mismatch at {n1}"
        max_diff = float((p1.grad - p2.grad).abs().max().item())
        assert max_diff < 1e-5, f"Grad mismatch at {n1}: {max_diff}"

    # 2) Arm 2 (eta_target=0.0) & early Arm 3 warmup (step < eta_warmup_start - 100):
    #    must skip compute_slow_surprise and run ViT ONLY ONCE on kept frames.
    cfg_arm2 = _make_tiny_jedajepa_cfg(
        num_levels=3, eta_target=0.0, eta_warmup_start=1000, eta_warmup_end=2500
    )
    m_arm2, _ = create_world_model(cfg_arm2)
    m_arm2.train()
    surprise_calls_arm2 = []
    vit_calls_arm2 = []
    m_arm2.compute_slow_surprise = lambda *a, **kw: surprise_calls_arm2.append(1)
    orig_enc2 = m_arm2.get_level(1).encoder.encode_info
    m_arm2.get_level(1).encoder.encode_info = lambda info, *a, **kw: (
        vit_calls_arm2.append((torch.is_grad_enabled(), int(info["pixels"].size(0) * info["pixels"].size(1))))
        or orig_enc2(info, *a, **kw)
    )
    m_arm2.encode_hierarchical(batch, sparse_level1_encode=True, global_step=5000)
    assert surprise_calls_arm2 == []
    assert len(vit_calls_arm2) == 1
    assert vit_calls_arm2[0][0] is True
    assert vit_calls_arm2[0][1] <= B * 12

    cfg_arm3 = _make_tiny_jedajepa_cfg(
        num_levels=3, eta_target=0.7, eta_warmup_start=1000, eta_warmup_end=2500
    )
    m_arm3, _ = create_world_model(cfg_arm3)
    m_arm3.train()
    surprise_calls_arm3 = []
    orig_surp3 = m_arm3.compute_slow_surprise
    m_arm3.compute_slow_surprise = lambda *a, **kw: (
        surprise_calls_arm3.append(kw.get("level")) or orig_surp3(*a, **kw)
    )
    # Step 0 (< 900): skips surprise; Step 900 (>= eta_warmup_start - 100): warms up surprise EMAs.
    m_arm3.encode_hierarchical(batch, sparse_level1_encode=True, global_step=0)
    assert surprise_calls_arm3 == []
    assert not bool(m_arm3.surprise_ema_init_l2[0].item())

    m_arm3.encode_hierarchical(batch, sparse_level1_encode=True, global_step=900)
    assert surprise_calls_arm3 == [2, 3]
    assert bool(m_arm3.surprise_ema_init_l2[0].item())
    assert bool(m_arm3.surprise_ema_init_l3.any().item())
