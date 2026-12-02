import torch
import torch.nn as nn
import torch.nn.functional as F


def init_module_weights(m, std=0.02):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=std)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def rankme_effective_rank(
    z: torch.Tensor,
    *,
    center: bool = False,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute RankMe effective rank exp(H(sigma / sum(sigma))).

    Uses uncentered singular values (center=False) by default so constant-vector
    collapse reports erank ~= 1.0 instead of numerical noise.
    """
    x = z.detach().float()
    if x.ndim > 2:
        x = x.reshape(-1, x.size(-1))
    if x.size(0) == 0:
        return x.new_tensor(0.0)
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    s_sum = s.sum()
    if s_sum <= eps:
        return x.new_tensor(0.0)
    p = (s / s_sum).clamp_min(eps)
    return torch.exp(-(p * p.log()).sum())


def masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Masked MSE over leading (B, T) positions, safe when all entries are masked."""
    if valid_mask is None and weights is None:
        return F.mse_loss(pred, target)

    diff_sq = (pred - target).square()
    # Reduce over feature dimensions after (B, T)
    if diff_sq.ndim > 2:
        per_step = diff_sq.mean(dim=tuple(range(2, diff_sq.ndim)))
    else:
        per_step = diff_sq

    if valid_mask is None:
        w = torch.ones_like(per_step)
    else:
        w = valid_mask.to(dtype=per_step.dtype, device=per_step.device)

    if weights is not None:
        w = w * weights.to(dtype=per_step.dtype, device=per_step.device)

    denom = w.sum()
    if denom.item() <= 0.0:
        # Preserve autograd graph with zero gradient and no NaN division.
        return pred.sum() * 0.0
    return (per_step * w).sum() / denom


class SIGReg(torch.nn.Module):
    """Sketch Isotropic Gaussian Regularizer.

    DDP-safe and AMP-safe: runs in float32, broadcasts projection matrix A from
    rank 0, and synchronizes valid-count-weighted ECFs with a single coalesced
    no_grad all_reduce + straight-through estimator.
    """

    def __init__(self, knots=17, num_proj=1024, min_valid: int = 16):
        super().__init__()
        self.num_proj = int(num_proj)
        self.min_valid = int(min_valid)
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def _draw_projections(self, dim: int, device: torch.device) -> torch.Tensor:
        A = torch.randn(dim, self.num_proj, device=device, dtype=torch.float32)
        A = A / A.norm(p=2, dim=0).clamp_min(1e-12)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.broadcast(A, src=0)
        return A

    def _epps_pulley_from_sums(
        self,
        cos_sum: torch.Tensor,
        sin_sum: torch.Tensor,
        n_local: torch.Tensor,
        proj_ref: torch.Tensor,
        *,
        min_valid: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-slice Epps-Pulley statistics with DDP straight-through sync.

        cos_sum, sin_sum: (S, P, K) summed over local valid samples in each slice.
        n_local: (S,) float32 count of local valid samples per slice.
        Returns (stat_per_slice (S,), n_global (S,)).
        """
        is_ddp = (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
        )
        if is_ddp:
            world_size = torch.distributed.get_world_size()
            with torch.no_grad():
                packed = torch.stack([cos_sum.detach(), sin_sum.detach()], dim=0)
                torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
                n_global = n_local.detach().clone()
                torch.distributed.all_reduce(n_global, op=torch.distributed.ReduceOp.SUM)
            denom = n_global.clamp_min(1.0).view(-1, 1, 1)
            cos_global = packed[0] / denom
            sin_global = packed[1] / denom
            # Scale local sum by (world_size / n_global) so DDP's 1/world_size grad
            # average produces the exact global-batch gradient even when ranks have
            # unequal valid counts n_r.
            cos_surr = cos_sum * (float(world_size) / denom)
            sin_surr = sin_sum * (float(world_size) / denom)
            cos = cos_surr + (cos_global - cos_surr.detach())
            sin = sin_surr + (sin_global - sin_surr.detach())
        else:
            n_global = n_local.detach()
            denom = n_global.clamp_min(1.0).view(-1, 1, 1)
            cos = cos_sum / denom
            sin = sin_sum / denom

        err = (cos - self.phi).square() + sin.square()
        # (S, P, K) @ (K,) -> (S, P) -> mean over P -> (S,)
        stat = (err @ self.weights).mean(dim=-1) * n_global
        return stat, n_global

    def forward(
        self,
        proj: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        min_valid: int | None = None,
    ) -> torch.Tensor:
        """
        proj: (T, B, D)
        valid_mask: optional bool tensor of shape (T, B), True = valid.
        """
        device_type = proj.device.type
        min_v = self.min_valid if min_valid is None else int(min_valid)

        with torch.amp.autocast(device_type=device_type, enabled=False):
            proj_f = proj.float()
            T, B, D = proj_f.shape
            A = self._draw_projections(D, proj_f.device)
            # (T, B, P, K)
            x_t = (proj_f @ A).unsqueeze(-1) * self.t

            if valid_mask is None:
                cos_sum = x_t.cos().sum(dim=1)  # (T, P, K)
                sin_sum = x_t.sin().sum(dim=1)  # (T, P, K)
                n_local = torch.full((T,), float(B), device=proj_f.device, dtype=torch.float32)
                stat, _ = self._epps_pulley_from_sums(
                    cos_sum, sin_sum, n_local, proj_f, min_valid=1
                )
                return stat.mean()

            mask_bool = valid_mask.to(device=proj_f.device, dtype=torch.bool)
            if mask_bool.shape != (T, B):
                raise ValueError(
                    f"valid_mask must have shape {(T, B)}, got {tuple(mask_bool.shape)}"
                )
            mask_f = mask_bool.to(dtype=torch.float32).unsqueeze(-1).unsqueeze(-1)
            cos_sum = (x_t.cos() * mask_f).sum(dim=1)  # (T, P, K)
            sin_sum = (x_t.sin() * mask_f).sum(dim=1)  # (T, P, K)
            n_local = mask_bool.sum(dim=1).to(dtype=torch.float32)  # (T,)

            stat, n_global = self._epps_pulley_from_sums(
                cos_sum, sin_sum, n_local, proj_f, min_valid=min_v
            )
            valid_t = n_global >= float(min_v)
            if valid_t.any():
                return stat[valid_t].mean()

            # Fallback for sparse top-level slots: pool all valid embeddings into one test.
            cos_flat = cos_sum.sum(dim=0, keepdim=True)  # (1, P, K)
            sin_flat = sin_sum.sum(dim=0, keepdim=True)  # (1, P, K)
            n_flat = n_local.sum().view(1)
            stat_flat, n_flat_global = self._epps_pulley_from_sums(
                cos_flat, sin_flat, n_flat, proj_f, min_valid=1
            )
            if n_flat_global.item() <= 0.0:
                return proj_f.sum() * 0.0
            return stat_flat.mean()


class InverseDynamicsModel(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.apply(init_module_weights)

    def forward(self, state_t, state_t_plus_1):
        return self.model(torch.cat([state_t, state_t_plus_1], dim=1))


class InverseDynamicsLoss(nn.Module):
    """MSE between the IDM action predicted from (z_t, z_t+1) and the raw action a_t."""

    def __init__(self, idm):
        super().__init__()
        self.idm = idm

    def forward(self, emb, action):
        """
        emb: (B, T, D), action: (B, T, A) or (B, T-1, A)
        """
        pred = self.idm(emb[:, :-1].flatten(0, 1), emb[:, 1:].flatten(0, 1))  # [B*(T-1), A]
        target = action[:, : emb.size(1) - 1].flatten(0, 1)  # [B*(T-1), A]
        return F.mse_loss(pred, target.detach())
