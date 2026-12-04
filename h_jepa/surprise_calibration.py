"""Offline validation-split calibration of online slow-space surprise statistics."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lightning.pytorch.callbacks import Callback
from loguru import logger as logging


SURPRISE_STATS_FILENAME = "surprise_stats.json"


def _normalize_uint8_pixels_inplace(batch: dict) -> None:
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    for key, value in list(batch.items()):
        if not key.startswith("pixels"):
            continue
        if not torch.is_tensor(value) or value.dtype != torch.uint8:
            continue
        view_shape = [1] * value.ndim
        view_shape[-3] = 3
        m = value.new_tensor(mean, dtype=torch.float32).view(*view_shape)
        s = value.new_tensor(std, dtype=torch.float32).view(*view_shape)
        batch[key] = value.float().div(255.0).sub(m).div(s)


@torch.no_grad()
def calibrate_surprise_stats(
    model: torch.nn.Module,
    val_loader,
    *,
    device: str | torch.device | None = None,
    max_batches: int | None = None,
    surprise_mode: str | None = None,
) -> dict[str, Any]:
    """Compute (mu_u2, sigma_u2) strictly on the validation split (zero test leakage)."""
    if getattr(model, "num_levels", 1) < 2:
        return {
            "mu_u2": 0.0,
            "sigma_u2": 1.0,
            "count": 0,
            "surprise_mode": str(surprise_mode or "slow"),
        }

    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    was_training = model.training
    model.eval()
    values = []
    mode = str(
        surprise_mode
        or getattr(model, "elastic_cfg", {}).get("surprise_mode", "slow")
    ).lower()

    try:
        for batch_idx, raw_batch in enumerate(val_loader):
            if max_batches is not None and batch_idx >= int(max_batches):
                break
            batch = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in raw_batch.items()
            }
            _normalize_uint8_pixels_inplace(batch)

            level_info = model._collect_level_info(batch, 1)
            seq_len = level_info["pixels"].size(1)
            B = level_info["pixels"].size(0)
            valid_len = batch.get("valid_len", None)
            valid_state_1 = None
            if valid_len is not None:
                vlen = torch.as_tensor(valid_len, device=device, dtype=torch.long).view(B)
                valid_state_1 = torch.arange(seq_len, device=device)[None, :] < vlen[:, None]
            model._encode_level1(level_info, "pixels", range(seq_len), valid_mask=valid_state_1)

            prev_emb = level_info["embed_1"]
            prev_act = level_info["action_1"]
            u_full = model.compute_slow_surprise(
                level=2,
                prev_emb=prev_emb,
                prev_act=prev_act,
                prev_pixel_emb=level_info.get("pixel_embed_1"),
                prev_proprio_emb=level_info.get("proprio_embed_1"),
                surprise_mode=mode,
                update_ema=False,
                normalize_ema=False,
            )  # (B, seq_len), u[:, 0] == 0

            u_steps = u_full[:, 1:]
            if valid_state_1 is not None:
                valid_mask = valid_state_1[:, 1:]
                u_valid = u_steps[valid_mask]
            else:
                u_valid = u_steps.reshape(-1)

            if u_valid.numel() > 0:
                values.append(u_valid.detach().cpu().numpy().astype(np.float64))
    finally:
        model.train(was_training)

    if not values:
        return {
            "mu_u2": 0.0,
            "sigma_u2": 1.0,
            "count": 0,
            "surprise_mode": mode,
        }

    all_u = np.concatenate(values, axis=0)
    mu = float(np.mean(all_u))
    sigma = max(float(np.std(all_u)), 1e-6)
    return {
        "mu_u2": mu,
        "sigma_u2": sigma,
        "count": int(all_u.size),
        "p50": float(np.percentile(all_u, 50)),
        "p90": float(np.percentile(all_u, 90)),
        "p95": float(np.percentile(all_u, 95)),
        "p99": float(np.percentile(all_u, 99)),
        "surprise_mode": mode,
    }


def surprise_stats_filename(surprise_mode: str = "slow") -> str:
    mode = str(surprise_mode or "slow").strip().lower()
    if mode == "slow":
        return SURPRISE_STATS_FILENAME
    return f"surprise_stats_{mode}.json"


def save_surprise_stats(
    stats: dict[str, Any],
    run_dir: str | Path,
    *,
    filename: str | None = None,
) -> Path:
    fname = filename or surprise_stats_filename(stats.get("surprise_mode", "slow"))
    path = Path(run_dir) / fname
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(stats, indent=2))
    os.replace(tmp, path)
    return path


def load_surprise_stats(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


class SurpriseCalibrationCallback(Callback):
    """Calibrate and save validation slow-space surprise stats at end of training.

    Caps default calibration at `max_batches=64` so Rank 0 finishes in ~10-15s
    and never risks triggering a DDP teardown/barrier timeout on large val sets.
    """

    def __init__(self, run_dir: str | Path, val_loader, max_batches: int | None = 64):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.val_loader = val_loader
        self.max_batches = max_batches

    def on_train_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        model = pl_module.model
        if not getattr(model, "elastic_enabled", False) or getattr(model, "num_levels", 1) < 2:
            return
        try:
            stats = calibrate_surprise_stats(
                model,
                self.val_loader,
                max_batches=self.max_batches,
            )
            model.surprise_stats = stats
            out_path = save_surprise_stats(stats, self.run_dir)
            logging.info(
                f"Saved offline val surprise calibration to {out_path}: "
                f"mu_u2={stats['mu_u2']:.4f}, sigma_u2={stats['sigma_u2']:.4f}, n={stats['count']}"
            )
        except Exception as exc:
            logging.warning(f"Offline surprise calibration skipped due to error: {exc}")
