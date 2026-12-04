#!/usr/bin/env python3
"""Offline 3-in-1 Latent X-Ray + GD Planning-Landscape Audit + Contact-Surprise Diagnostics.

Runs fast on frozen *_object.ckpt checkpoints over held-out validation HDF5 episodes
(auto-selecting CUDA if available else CPU) with zero test-time weight updates:
  1. Episode-disjoint closed-form RidgeCV state probing (R^2 & NMSE on pre_proj & post_proj)
     + uncentered RankMe effective rank per level.
  2. Multi-step open-loop rollout MSE & NMSE (h = 1..20) + per-delta_t upper jump accuracy.
  3. Latent-to-spatial goal-distance monotonicity (Pearson r & Spearman rho across offsets).
  4. GD planning-landscape audit (cost_gt vs GD_final, init grad norm, first-step cosine,
     and hit_max_iters from sibling planning_compute.json if present).
  5. Push-T contact-surprise alignment diagnostic (u_t^(2) enrichment on block-motion onset).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from torch.nn.attention import SDPBackend, sdpa_kernel

# Ensure both repo root and h_jepa/ are importable when invoked from anywhere.
REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "h_jepa")):
    if p not in sys.path:
        sys.path.insert(0, p)

from data import IMAGENET_STATS, NORMALIZER_ARTIFACT_FILENAME, load_normalizer_artifact  # noqa: E402
from loss import rankme_effective_rank  # noqa: E402
from surprise_calibration import load_surprise_stats, surprise_stats_filename  # noqa: E402


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _normalize_pixels_uint8(pixels_nhwc: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(pixels_nhwc).to(device=device)
    if t.ndim == 4 and t.shape[-1] in (1, 3):
        t = t.permute(0, 3, 1, 2)
    t = t.float().div(255.0)
    mean = t.new_tensor(IMAGENET_STATS["mean"]).view(1, 3, 1, 1)
    std = t.new_tensor(IMAGENET_STATS["std"]).view(1, 3, 1, 1)
    return (t - mean) / std


def _normalize_col(arr: np.ndarray, artifact: dict | None, col: str) -> np.ndarray:
    if artifact is None or col not in artifact.get("stats", {}):
        return arr.astype(np.float32)
    st = artifact["stats"][col]
    mean = np.asarray(st["mean"], dtype=np.float32).reshape(1, -1)
    std = np.asarray(st["std"], dtype=np.float32).reshape(1, -1)
    out = (arr.astype(np.float32) - mean) / np.where(std == 0, 1.0, std)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_targets(h5_cols: dict[str, np.ndarray], row_indices: np.ndarray) -> dict[str, np.ndarray]:
    """Derive Push-T / FourRoom / AntMaze / Cube state probe targets from preloaded non-pixel cols."""
    targets: dict[str, np.ndarray] = {}
    if "state" in h5_cols:
        st = h5_cols["state"][row_indices]
        if st.shape[-1] >= 7:
            targets["agent_xy"] = st[:, 0:2]
            targets["block_xy"] = st[:, 2:4]
            targets["agent_vel"] = st[:, 5:7]
        else:
            targets["state"] = st
    if "block_ori" in h5_cols:
        targets["block_ori"] = h5_cols["block_ori"][row_indices]
    if "xy" in h5_cols:
        targets["xy"] = h5_cols["xy"][row_indices]
    if "distractor0_xy" in h5_cols:
        targets["distractor0_xy"] = h5_cols["distractor0_xy"][row_indices]
    if "observation" in h5_cols:
        obs = h5_cols["observation"][row_indices]
        if obs.shape[-1] >= 28:
            targets["effector_pos"] = obs[:, 12:15]
            targets["block_pos"] = obs[:, 19:22]
            targets["block_ori_cube"] = obs[:, 22:28]
    return targets


@torch.no_grad()
def _encode_level_frames(
    model,
    pixels_bchw: torch.Tensor,
    proprio: torch.Tensor | None = None,
    batch_size: int = 64,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Encode N frames bottom-up through all levels, returning (post_proj, pre_proj) per level."""
    N = pixels_bchw.size(0)
    num_levels = model.num_levels
    post: dict[int, list[torch.Tensor]] = {l: [] for l in range(1, num_levels + 1)}
    pre: dict[int, list[torch.Tensor]] = {l: [] for l in range(1, num_levels + 1)}

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        px = pixels_bchw[start:end].unsqueeze(0)  # (1, b, C, H, W)
        j1 = model.get_level(1)
        info1 = {"pixels": px}
        if proprio is not None:
            info1["proprio"] = proprio[start:end].unsqueeze(0)

        # Level 1 pre-projector & post-projector
        if hasattr(j1.encoder, "encoder") and hasattr(j1.encoder, "projector"):
            flat_px = px.flatten(0, 1).float()
            raw_out = j1.encoder.encoder(flat_px, interpolate_pos_encoding=True)
            h1 = raw_out.last_hidden_state[:, 0] if hasattr(raw_out, "last_hidden_state") else raw_out
            z1 = j1.encoder.projector(h1)
            pre[1].append(h1.detach().cpu())
            post[1].append(z1.detach().cpu())
            cur_z = z1.unsqueeze(0)
        else:
            enc1 = j1.encoder.encode_info(info1, key="pixels")
            z1 = enc1["embed"]
            pre[1].append(z1.detach().cpu())
            post[1].append(z1.detach().cpu())
            cur_z = z1.unsqueeze(0)

        # Upper levels (pointwise w_l = 1)
        for lvl in range(2, num_levels + 1):
            jl = model.get_level(lvl)
            flat_in = cur_z.flatten(0, 1).float()
            if hasattr(jl.encoder, "encoder") and hasattr(jl.encoder, "projector"):
                hl = jl.encoder.encoder(flat_in)
                zl = jl.encoder.projector(hl)
                pre[lvl].append(hl.detach().cpu())
                post[lvl].append(zl.detach().cpu())
                cur_z = zl.unsqueeze(0)
            else:
                zl = jl.encoder.encode_info({f"embed_{lvl-1}": cur_z}, key=f"embed_{lvl-1}")["embed"]
                pre[lvl].append(zl.detach().cpu())
                post[lvl].append(zl.detach().cpu())
                cur_z = zl.unsqueeze(0)

    return (
        {l: torch.cat(post[l], dim=0) for l in range(1, num_levels + 1)},
        {l: torch.cat(pre[l], dim=0) for l in range(1, num_levels + 1)},
    )


def _ridge_probe(
    X: np.ndarray,
    Y: np.ndarray,
    ep_ids: np.ndarray,
    *,
    train_frac: float = 0.7,
) -> dict[str, float]:
    """Episode-disjoint closed-form RidgeCV returning R^2 and variance-normalized NMSE."""
    uniq_eps = np.unique(ep_ids)
    if len(uniq_eps) < 2:
        # Fallback to temporal split if only 1 episode exists.
        split = max(1, int(len(X) * train_frac))
        tr = np.arange(0, split)
        te = np.arange(split, len(X))
    else:
        n_tr = max(1, int(round(len(uniq_eps) * train_frac)))
        n_tr = min(n_tr, len(uniq_eps) - 1)
        tr_eps = set(uniq_eps[:n_tr].tolist())
        tr = np.array([i for i, e in enumerate(ep_ids) if e in tr_eps], dtype=np.int64)
        te = np.array([i for i, e in enumerate(ep_ids) if e not in tr_eps], dtype=np.int64)

    X_tr, Y_tr = X[tr], Y[tr]
    X_te, Y_te = X[te], Y[te]
    if Y_tr.ndim == 1:
        Y_tr = Y_tr[:, None]
        Y_te = Y_te[:, None]

    # Filter NaN rows
    tr_ok = np.isfinite(Y_tr).all(axis=1) & np.isfinite(X_tr).all(axis=1)
    te_ok = np.isfinite(Y_te).all(axis=1) & np.isfinite(X_te).all(axis=1)
    if tr_ok.sum() < 4 or te_ok.sum() < 2:
        return {"r2": float("nan"), "nmse": float("nan")}

    X_tr, Y_tr = X_tr[tr_ok], Y_tr[tr_ok]
    X_te, Y_te = X_te[te_ok], Y_te[te_ok]

    # Standardize features using train stats only.
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.where(X_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr.std(axis=0, keepdims=True))
    X_tr_n = (X_tr - mu) / sd
    X_te_n = (X_te - mu) / sd

    alphas = np.logspace(-3, 3, 13)
    reg = RidgeCV(alphas=alphas)
    reg.fit(X_tr_n, Y_tr)
    pred = reg.predict(X_te_n)
    mse = float(np.mean((pred - Y_te) ** 2))
    var = float(np.mean(np.var(Y_te, axis=0)))
    nmse = mse / max(var, 1e-8)
    r2 = 1.0 - nmse
    return {"r2": float(r2), "nmse": float(nmse), "alpha": float(reg.alpha_)}


@torch.no_grad()
def _eval_open_loop_rollouts(
    model,
    ep_z1_list: list[torch.Tensor],
    ep_act_blocks_list: list[torch.Tensor],
    *,
    device: torch.device,
    max_horizon: int = 20,
) -> dict[str, Any]:
    """Evaluate Level-1 multi-step open-loop rollout MSE/NMSE for h = 1..max_horizon
    and per-delta_t upper jump MSE/NMSE for elastic upper levels."""
    j1 = model.get_level(1)
    c1 = int(getattr(j1, "predictor_history_size", 3))
    horizon_sq_err: dict[int, list[float]] = {h: [] for h in range(1, max_horizon + 1)}
    all_z1 = torch.cat(ep_z1_list, dim=0)
    z1_var = float(all_z1.var(dim=0, unbiased=False).mean().item())

    for z1, act_blk in zip(ep_z1_list, ep_act_blocks_list):
        T = z1.size(0)
        if T <= 2:
            continue
        z_dev = z1.to(device).unsqueeze(0)  # (1, T, D)
        a_emb = j1.action_embed(act_blk.to(device).unsqueeze(0))  # (1, T, D)
        rollout = z_dev[:, :1]
        H = min(max_horizon, T - 1)
        for h in range(1, H + 1):
            z_ctx = rollout[:, -c1:]
            a_ctx = a_emb[:, max(0, h - c1) : h]
            z_pred = j1.predict(z_ctx, a_ctx)[:, -1:]
            rollout = torch.cat([rollout, z_pred], dim=1)
            mse_h = float(F.mse_loss(z_pred[0, 0], z_dev[0, h]).item())
            horizon_sq_err[h].append(mse_h)

    l1_rollout = {}
    for h in range(1, max_horizon + 1):
        if horizon_sq_err[h]:
            m = float(np.mean(horizon_sq_err[h]))
            l1_rollout[str(h)] = {"mse": m, "nmse": m / max(z1_var, 1e-8), "n": len(horizon_sq_err[h])}

    # Per-delta_t upper jump accuracy at Level 2 (if num_levels >= 2)
    upper_jumps: dict[str, dict[str, Any]] = {}
    if model.num_levels >= 2:
        j2 = model.get_level(2)
        d_min = int(getattr(j2, "delta_min", None) or j2.temporal_stride)
        d_max = int(getattr(j2, "delta_max", None) or j2.temporal_stride)
        z2_all = []
        per_d_errs: dict[int, list[float]] = {d: [] for d in range(d_min, d_max + 1)}
        for z1, act_blk in zip(ep_z1_list, ep_act_blocks_list):
            T = z1.size(0)
            if T <= d_min:
                continue
            z1_dev = z1.to(device).unsqueeze(0)
            a1_emb = j1.action_embed(act_blk.to(device).unsqueeze(0))
            z2 = j2.encoder.encode_info({"embed_1": z1_dev}, key="embed_1")["embed"].unsqueeze(0)
            z2_all.append(z2[0].cpu())
            for d in range(d_min, d_max + 1):
                if T <= d:
                    continue
                for start in range(0, T - d, max(1, d)):
                    a_slice = a1_emb[:, start : start + d]  # (1, d, D)
                    if d < d_max:
                        pad = a_slice.new_zeros(1, d_max - d, a_slice.size(-1))
                        a_in = torch.cat([a_slice, pad], dim=1)
                    else:
                        a_in = a_slice
                    mask = (torch.arange(d_max, device=device) >= d).view(1, 1, d_max)
                    dt_t = torch.tensor([[d]], device=device, dtype=torch.long)
                    if getattr(j2, "elastic_enabled", False):
                        a2_lat = j2.action_encoder(a_in.unsqueeze(1), padding_mask=mask, delta_t=dt_t)
                        a2_emb = j2.action_embed(a2_lat)
                        z2_hat = j2.predict(z2[:, start : start + 1], a2_emb, delta_t=dt_t)
                    else:
                        a2_lat = j2.action_encoder(a_in.unsqueeze(1), mask)
                        a2_emb = j2.action_embed(a2_lat)
                        z2_hat = j2.predict(z2[:, start : start + 1], a2_emb)
                    per_d_errs[d].append(float(F.mse_loss(z2_hat[0, 0], z2[0, start + d]).item()))
        z2_var = (
            float(torch.cat(z2_all, dim=0).var(dim=0, unbiased=False).mean().item())
            if z2_all
            else 1.0
        )
        for d, errs in per_d_errs.items():
            if errs:
                m = float(np.mean(errs))
                upper_jumps[f"delta_{d}"] = {
                    "mse": m,
                    "nmse": m / max(z2_var, 1e-8),
                    "n": len(errs),
                }

    return {"level1_open_loop": l1_rollout, "level2_per_delta": upper_jumps}


def _eval_monotonicity(
    ep_post_by_level: dict[int, list[torch.Tensor]],
    ep_spatial_list: list[np.ndarray],
    *,
    frameskip: int = 5,
    offsets_env: tuple[int, ...] = (5, 15, 30, 50, 75),
) -> dict[str, dict[str, float]]:
    """Pearson r and Spearman rho between latent L2 distance and spatial state distance."""
    results: dict[str, dict[str, float]] = {}
    for lvl, ep_z_list in ep_post_by_level.items():
        lat_dists = []
        spa_dists = []
        for z_ep, sp_ep in zip(ep_z_list, ep_spatial_list):
            T = z_ep.size(0)
            for off_env in offsets_env:
                step_off = max(1, off_env // frameskip)
                if T <= step_off:
                    continue
                z_d = (z_ep[step_off:] - z_ep[:-step_off]).norm(p=2, dim=-1).numpy()
                s_d = np.linalg.norm(sp_ep[step_off:] - sp_ep[:-step_off], axis=-1)
                lat_dists.append(z_d)
                spa_dists.append(s_d)
        if not lat_dists:
            results[f"level{lvl}"] = {"pearson_r": float("nan"), "spearman_rho": float("nan"), "n_pairs": 0}
            continue
        ld = np.concatenate(lat_dists)
        sd = np.concatenate(spa_dists)
        if np.std(ld) < 1e-8 or np.std(sd) < 1e-8:
            results[f"level{lvl}"] = {"pearson_r": float("nan"), "spearman_rho": float("nan"), "n_pairs": int(ld.size)}
        else:
            results[f"level{lvl}"] = {
                "pearson_r": float(pearsonr(ld, sd).statistic),
                "spearman_rho": float(spearmanr(ld, sd).statistic),
                "n_pairs": int(ld.size),
            }
    return results


def _eval_gd_landscape(
    model,
    ep_z1_list: list[torch.Tensor],
    ep_act_blocks_list: list[torch.Tensor],
    *,
    device: torch.device,
    horizon: int = 4,
    gd_steps: int = 40,
    num_trials: int = 8,
    history_size: int = 1,
    planning_compute_path: Path | None = None,
) -> dict[str, Any]:
    """Audit GD planning landscape: cost_gt vs GD_final, init grad norm, direction cosine.

    Uses `history_size=1` by default to match `JEPA.rollout`'s test-time planner dynamics.
    """
    j1 = model.get_level(1)
    hs = max(1, int(history_size))
    cost_gt_list, gd_init_list, gd_final_list, grad_norm_list, cos_list = [], [], [], [], []

    trials_done = 0
    for z1, act_blk in zip(ep_z1_list, ep_act_blocks_list):
        if trials_done >= num_trials:
            break
        T = z1.size(0)
        if T <= horizon:
            continue
        z0 = z1[0:1].to(device).unsqueeze(0)        # (1, 1, D)
        z_goal = z1[horizon : horizon + 1].to(device).unsqueeze(0)  # (1, 1, D)
        a_gt = act_blk[:horizon].to(device).unsqueeze(0)  # (1, H, A_blk)

        def _rollout_cost(a_seq: torch.Tensor) -> torch.Tensor:
            a_emb = j1.action_embed(a_seq)
            roll = z0
            for h in range(horizon):
                z_ctx = roll[:, -hs:]
                a_ctx = a_emb[:, max(0, h + 1 - hs) : h + 1]
                z_p = j1.predict(z_ctx, a_ctx)[:, -1:]
                roll = torch.cat([roll, z_p], dim=1)
            return F.mse_loss(roll[:, -1:], z_goal, reduction="sum")

        with torch.no_grad():
            cost_gt_list.append(float(_rollout_cost(a_gt).item()))

        torch.manual_seed(42 + trials_done)
        a_opt = torch.randn_like(a_gt, requires_grad=True)
        opt = torch.optim.AdamW([a_opt], lr=0.1)
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            for step in range(gd_steps):
                opt.zero_grad(set_to_none=True)
                loss = _rollout_cost(a_opt)
                loss.backward()
                if step == 0:
                    gd_init_list.append(float(loss.item()))
                    grad_norm_list.append(float(a_opt.grad.norm().item()))
                opt.step()
            with torch.no_grad():
                gd_final_list.append(float(_rollout_cost(a_opt).item()))
                v_plan = a_opt[0, 0].detach().flatten()
                v_gt = a_gt[0, 0].detach().flatten()
                cos = float(F.cosine_similarity(v_plan.unsqueeze(0), v_gt.unsqueeze(0)).item())
                cos_list.append(cos)
        trials_done += 1

    out: dict[str, Any] = {
        "n_trials": trials_done,
        "cost_gt_mean": float(np.mean(cost_gt_list)) if cost_gt_list else float("nan"),
        "gd_init_mean": float(np.mean(gd_init_list)) if gd_init_list else float("nan"),
        "gd_final_mean": float(np.mean(gd_final_list)) if gd_final_list else float("nan"),
        "init_grad_norm_mean": float(np.mean(grad_norm_list)) if grad_norm_list else float("nan"),
        "first_step_dir_cosine_mean": float(np.mean(cos_list)) if cos_list else float("nan"),
    }

    if planning_compute_path is not None and planning_compute_path.exists():
        records = json.loads(planning_compute_path.read_text())
        if records:
            hit_flags = [h for r in records for h in r.get("hit_max_iters", [])]
            if hit_flags:
                out["hit_max_iters_frac"] = float(np.mean(hit_flags))
            out["total_estimated_tflops"] = float(
                sum(float(r.get("estimated_tflops", 0.0)) for r in records)
            )
    return out


@torch.no_grad()
def _eval_contact_surprise_alignment(
    model,
    ep_z1_list: list[torch.Tensor],
    ep_act_blocks_list: list[torch.Tensor],
    ep_block_xy_list: list[np.ndarray],
    *,
    device: torch.device,
    kappa: float = 2.0,
    ep_block_ori_list: list[np.ndarray] | None = None,
    calibrated_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure alignment between slow-space surprise u_t^(2) and ground-truth Push-T
    object-contact / block-motion (translation + rotation) & onset vs free-space arm motion."""
    if model.num_levels < 2 or not ep_block_xy_list:
        return {"available": False}

    j1 = model.get_level(1)
    surprise_mode = str(
        getattr(model, "elastic_cfg", {}).get("surprise_mode", "slow")
    ).strip().lower()
    all_u = []
    all_contact = []
    all_onset = []
    ori_iter = (
        ep_block_ori_list
        if ep_block_ori_list and len(ep_block_ori_list) == len(ep_block_xy_list)
        else [None] * len(ep_block_xy_list)
    )
    for z1, act_blk, bxy, bori in zip(ep_z1_list, ep_act_blocks_list, ep_block_xy_list, ori_iter):
        T = z1.size(0)
        if T <= 2:
            continue
        z1_dev = z1.to(device).unsqueeze(0)
        a1_emb = j1.action_embed(act_blk.to(device).unsqueeze(0))
        u_full = model.compute_slow_surprise(
            level=2,
            prev_emb=z1_dev,
            prev_act=a1_emb,
            surprise_mode=surprise_mode,
            update_ema=False,
            normalize_ema=False,
        )[0, 1:].cpu().numpy()  # length T - 1

        # Block translation or rotation between consecutive Level-1 frames indicates contact.
        disp = np.linalg.norm(bxy[1:] - bxy[:-1], axis=-1)
        contact = disp > 1e-3
        if bori is not None and len(bori) == len(bxy):
            ori_arr = bori.reshape(len(bori), -1)
            ori_disp = np.linalg.norm(ori_arr[1:] - ori_arr[:-1], axis=-1)
            contact = contact | (ori_disp > 1e-3)
        # Contact onset / state transition frames (free <-> pushing).
        prev_contact = np.concatenate([[False], contact[:-1]])
        onset = contact & (~prev_contact)
        all_u.append(u_full)
        all_contact.append(contact)
        all_onset.append(onset)

    if not all_u:
        return {"available": False}

    u = np.concatenate(all_u)
    c = np.concatenate(all_contact)
    o = np.concatenate(all_onset)
    used_calibrated = False
    if (
        calibrated_stats is not None
        and "mu_u2" in calibrated_stats
        and "sigma_u2" in calibrated_stats
    ):
        mu = float(calibrated_stats["mu_u2"])
        sigma = max(float(calibrated_stats["sigma_u2"]), 1e-6)
        used_calibrated = True
    else:
        mu = float(np.mean(u))
        sigma = max(float(np.std(u)), 1e-6)
    spikes = u > (mu + kappa * sigma)

    contact_u = float(np.mean(u[c])) if c.any() else float("nan")
    free_u = float(np.mean(u[~c])) if (~c).any() else float("nan")
    onset_u = float(np.mean(u[o])) if o.any() else float("nan")
    enrichment = contact_u / max(free_u, 1e-8) if np.isfinite(contact_u) and np.isfinite(free_u) else float("nan")
    onset_enrichment = onset_u / max(free_u, 1e-8) if np.isfinite(onset_u) and np.isfinite(free_u) else float("nan")
    if c.any() and (~c).any():
        try:
            mwu_p = float(mannwhitneyu(u[c], u[~c], alternative="greater").pvalue)
        except Exception:
            mwu_p = float("nan")
    else:
        mwu_p = float("nan")

    tp = int((spikes & c).sum())
    fp = int((spikes & ~c).sum())
    fn = int((~spikes & c).sum())
    precision = tp / max(tp + fp, 1)
    iou = tp / max(tp + fp + fn, 1)
    return {
        "available": True,
        "surprise_mode": surprise_mode,
        "used_calibrated_stats": used_calibrated,
        "n_steps": int(u.size),
        "contact_frac": float(c.mean()),
        "mu_u2": mu,
        "sigma_u2": sigma,
        "contact_mean_u2": contact_u,
        "free_space_mean_u2": free_u,
        "enrichment_ratio": float(enrichment),
        "onset_mean_u2": onset_u,
        "onset_enrichment_ratio": float(onset_enrichment),
        "mannwhitneyu_p": mwu_p,
        "spike_precision": float(precision),
        "spike_iou": float(iou),
        "kappa": float(kappa),
    }


def run_latent_xray(
    *,
    ckpt_path: str | Path,
    h5_path: str | Path,
    output_path: str | Path | None = None,
    planning_compute_path: str | Path | None = None,
    device: str = "auto",
    frameskip: int = 5,
    max_episodes: int = 25,
    max_frames_per_ep: int = 40,
    gd_steps: int = 40,
    gd_trials: int = 8,
) -> dict[str, Any]:
    ckpt_path = Path(ckpt_path).expanduser()
    h5_path = Path(h5_path).expanduser()
    dev = _resolve_device(device)

    model = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = model.to(dev).eval()

    artifact = getattr(model, "normalizer_artifact", None)
    norm_path = ckpt_path.parent / NORMALIZER_ARTIFACT_FILENAME
    if artifact is None and norm_path.exists():
        artifact = load_normalizer_artifact(norm_path)

    # Preload non-pixel columns once for fast zero-overhead probing.
    with h5py.File(h5_path, "r") as f:
        ep_len = f["ep_len"][:]
        ep_offset = f["ep_offset"][:]
        non_pixel_cols = {
            k: f[k][:]
            for k in f.keys()
            if k not in ("pixels", "ep_len", "ep_offset") and f[k].ndim <= 3
        }
        n_eps = min(int(max_episodes), len(ep_len))
        pixels_dset = f["pixels"]

        all_row_indices = []
        all_ep_ids = []
        ep_post_by_level: dict[int, list[torch.Tensor]] = {
            l: [] for l in range(1, model.num_levels + 1)
        }
        ep_pre_by_level: dict[int, list[torch.Tensor]] = {
            l: [] for l in range(1, model.num_levels + 1)
        }
        ep_act_blocks: list[torch.Tensor] = []
        ep_spatial: list[np.ndarray] = []
        ep_block_xy: list[np.ndarray] = []
        ep_block_ori: list[np.ndarray] = []

        for ep in range(n_eps):
            L = int(ep_len[ep])
            off = int(ep_offset[ep])
            n_frames = min(int(max_frames_per_ep), L // frameskip)
            if n_frames < 2:
                continue
            frame_rows = np.array([off + k * frameskip for k in range(n_frames)], dtype=np.int64)
            px_np = np.stack([pixels_dset[int(r)] for r in frame_rows], axis=0)
            px_t = _normalize_pixels_uint8(px_np, dev)

            proprio_t = None
            if "proprio" in non_pixel_cols:
                pr_np = _normalize_col(non_pixel_cols["proprio"][frame_rows], artifact, "proprio")
                proprio_t = torch.from_numpy(pr_np).to(dev)
            elif "qpos" in non_pixel_cols and "qvel" in non_pixel_cols:
                # Visual AntMaze merges qpos[:, 2:] + qvel into 27-d proprio.
                pr_raw = np.concatenate(
                    [non_pixel_cols["qpos"][frame_rows, 2:], non_pixel_cols["qvel"][frame_rows]],
                    axis=-1,
                )
                pr_np = _normalize_col(pr_raw, artifact, "proprio")
                proprio_t = torch.from_numpy(pr_np).to(dev)

            post_ep, pre_ep = _encode_level_frames(model, px_t, proprio=proprio_t)
            for lvl in range(1, model.num_levels + 1):
                ep_post_by_level[lvl].append(post_ep[lvl])
                ep_pre_by_level[lvl].append(pre_ep[lvl])

            # Normalized 5-step action blocks for open-loop rollout & surprise.
            act_raw = non_pixel_cols["action"][off : off + n_frames * frameskip]
            act_norm = _normalize_col(act_raw, artifact, "action")
            act_blk = torch.from_numpy(act_norm.reshape(n_frames, -1))
            ep_act_blocks.append(act_blk)

            all_row_indices.append(frame_rows)
            all_ep_ids.append(np.full(n_frames, ep, dtype=np.int64))

            if "state" in non_pixel_cols and non_pixel_cols["state"].shape[-1] >= 4:
                ep_spatial.append(non_pixel_cols["state"][frame_rows, :4].astype(np.float32))
                ep_block_xy.append(non_pixel_cols["state"][frame_rows, 2:4].astype(np.float32))
                if "block_ori" in non_pixel_cols:
                    ep_block_ori.append(non_pixel_cols["block_ori"][frame_rows].astype(np.float32))
                elif non_pixel_cols["state"].shape[-1] >= 5:
                    ep_block_ori.append(non_pixel_cols["state"][frame_rows, 4:5].astype(np.float32))
            elif "xy" in non_pixel_cols:
                ep_spatial.append(non_pixel_cols["xy"][frame_rows].astype(np.float32))

    row_idx = np.concatenate(all_row_indices)
    ep_ids = np.concatenate(all_ep_ids)
    targets = _extract_targets(non_pixel_cols, row_idx)

    # 1) RidgeCV probing + uncentered RankMe per level
    probes: dict[str, Any] = {}
    eranks: dict[str, float] = {}
    for lvl in range(1, model.num_levels + 1):
        Z_post = torch.cat(ep_post_by_level[lvl], dim=0)
        Z_pre = torch.cat(ep_pre_by_level[lvl], dim=0)
        eranks[f"level{lvl}"] = float(rankme_effective_rank(Z_post, center=False).item())
        lvl_probes: dict[str, Any] = {"post_proj": {}, "pre_proj": {}}
        for tname, tvals in targets.items():
            lvl_probes["post_proj"][tname] = _ridge_probe(Z_post.numpy(), tvals, ep_ids)
            lvl_probes["pre_proj"][tname] = _ridge_probe(Z_pre.numpy(), tvals, ep_ids)
        probes[f"level{lvl}"] = lvl_probes

    # 2) Open-loop rollouts + per-delta_t upper jump accuracy
    rollouts = _eval_open_loop_rollouts(
        model, ep_post_by_level[1], ep_act_blocks, device=dev, max_horizon=20
    )

    # 3) Latent-to-spatial goal-distance monotonicity
    monotonicity = (
        _eval_monotonicity(ep_post_by_level, ep_spatial, frameskip=frameskip)
        if ep_spatial
        else {}
    )

    # 4) GD planning-landscape audit
    if planning_compute_path is not None:
        resolved_compute_path: Path | None = Path(planning_compute_path).expanduser()
    else:
        compute_candidates = sorted(ckpt_path.parent.glob("**/planning_compute.json"))
        resolved_compute_path = compute_candidates[0] if compute_candidates else None
    gd_landscape = _eval_gd_landscape(
        model,
        ep_post_by_level[1],
        ep_act_blocks,
        device=dev,
        gd_steps=gd_steps,
        num_trials=gd_trials,
        planning_compute_path=resolved_compute_path,
    )

    # 5) Contact-surprise alignment
    surprise_mode = str(
        getattr(model, "elastic_cfg", {}).get("surprise_mode", "slow")
    ).strip().lower()
    stats_path = ckpt_path.parent / surprise_stats_filename(surprise_mode)
    calibrated_stats = load_surprise_stats(stats_path) if stats_path.exists() else None
    contact_alignment = _eval_contact_surprise_alignment(
        model,
        ep_post_by_level[1],
        ep_act_blocks,
        ep_block_xy,
        device=dev,
        ep_block_ori_list=ep_block_ori,
        calibrated_stats=calibrated_stats,
    )

    report = {
        "checkpoint": str(ckpt_path),
        "dataset": str(h5_path),
        "device": str(dev),
        "num_levels": int(model.num_levels),
        "elastic_enabled": bool(getattr(model, "elastic_enabled", False)),
        "n_episodes_evaluated": len(ep_act_blocks),
        "n_frames_evaluated": int(row_idx.size),
        "erank_uncentered": eranks,
        "ridge_probes": probes,
        "rollouts": rollouts,
        "monotonicity": monotonicity,
        "gd_landscape": gd_landscape,
        "contact_surprise_alignment": contact_alignment,
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_name(f".{out_p.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(report, indent=2))
        os.replace(tmp, out_p)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Latent X-Ray + GD Landscape Audit")
    parser.add_argument("--ckpt", required=True, help="Path to *_object.ckpt")
    parser.add_argument("--h5", required=True, help="Path to held-out validation HDF5")
    parser.add_argument("--output", default=None, help="Output JSON report path")
    parser.add_argument("--planning-compute", default=None, help="Optional explicit planning_compute.json path")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--frameskip", type=int, default=5)
    parser.add_argument("--max-episodes", type=int, default=25)
    parser.add_argument("--max-frames-per-ep", type=int, default=40)
    parser.add_argument("--gd-steps", type=int, default=40)
    parser.add_argument("--gd-trials", type=int, default=8)
    args = parser.parse_args()

    report = run_latent_xray(
        ckpt_path=args.ckpt,
        h5_path=args.h5,
        output_path=args.output,
        planning_compute_path=args.planning_compute,
        device=args.device,
        frameskip=args.frameskip,
        max_episodes=args.max_episodes,
        max_frames_per_ep=args.max_frames_per_ep,
        gd_steps=args.gd_steps,
        gd_trials=args.gd_trials,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
