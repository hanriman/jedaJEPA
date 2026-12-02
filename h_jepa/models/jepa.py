"""JEPA Model Implementation"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v


def _run_encoder(encoder, x):
    if x.ndim >= 4:
        return encoder(x, interpolate_pos_encoding=True)
    return encoder(x)


def _split_encoder_output(
    encoder_output,
    allow_cls_token: bool = True,
) -> torch.Tensor:
    hidden = (
        encoder_output.last_hidden_state
        if hasattr(encoder_output, "last_hidden_state")
        else encoder_output
    )

    if hidden.ndim == 2:
        return hidden
    if hidden.ndim == 3 and allow_cls_token:
        return hidden[:, 0]

    if hidden.ndim == 3:
        raise ValueError(
            "Chunked temporal encoder inputs must be collapsed by the encoder "
            "to rank-2 shape (B*T, D); got rank-3 output "
            f"with shape {tuple(hidden.shape)}"
        )

    raise ValueError(
        "Encoder output must be rank-2 or rank-3, "
        f"got shape {tuple(hidden.shape)}"
    )


class ProjectedEncoder(nn.Module):
    """Encoder followed by its projection head."""

    def __init__(self, encoder, projector=None):
        super().__init__()
        self.encoder = encoder
        self.projector = projector or nn.Identity()

    def forward(self, x, *, allow_cls_token: bool = True):
        output = _run_encoder(self.encoder, x)
        hidden = _split_encoder_output(output, allow_cls_token=allow_cls_token)
        return self.projector(hidden)

    def encode_info(self, info, *, key: str, allow_cls_token: bool = True):
        x = rearrange(info[key].float(), "b t ... -> (b t) ...")
        return {"embed": self(x, allow_cls_token=allow_cls_token)}


class FusionEncoder(nn.Module):
    """Encode pixel/proprio streams and fuse them into the model embedding."""

    def __init__(
        self,
        pixel_encoder,
        proprio_encoder,
        projector=None,
        proprio_key: str = "proprio",
    ):
        super().__init__()
        self.pixel_encoder = pixel_encoder
        self.proprio_encoder = proprio_encoder
        self.projector = projector or nn.Identity()
        self.proprio_key = proprio_key

    def encode_info(self, info, *, key: str, allow_cls_token: bool = True):
        if self.proprio_key not in info:
            raise KeyError(
                "FusionEncoder requires a proprio stream, but "
                f"'{self.proprio_key}' is missing from input"
            )

        pixel_embed = self.pixel_encoder.encode_info(
            info,
            key=key,
            allow_cls_token=allow_cls_token,
        )["embed"]
        proprio_embed = self.proprio_encoder.encode_info(
            info,
            key=self.proprio_key,
            allow_cls_token=allow_cls_token,
        )["embed"]
        embed = self.projector(torch.cat([pixel_embed, proprio_embed], dim=-1))
        return {
            "embed": embed,
            "pixel_embed": pixel_embed,
            "proprio_embed": proprio_embed,
        }


class ProjectedPredictor(nn.Module):
    """Predictor followed by its projection head."""

    def __init__(self, predictor, projector=None):
        super().__init__()
        self.predictor = predictor
        self.projector = projector or nn.Identity()

    def forward(
        self,
        emb,
        act_emb,
        delta_t: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ):
        if delta_t is not None:
            preds = self.predictor(emb, act_emb, delta_t=delta_t)
        else:
            preds = self.predictor(emb, act_emb)
        B, T = emb.size(0), emb.size(1)
        flat_preds = rearrange(preds, "b t d -> (b t) d")
        if valid_mask is None or isinstance(self.projector, nn.Identity):
            out = self.projector(flat_preds)
            return rearrange(out, "(b t) ... -> b t ...", b=B)

        mask_flat = valid_mask.to(device=flat_preds.device, dtype=torch.bool).reshape(B * T)
        if bool(mask_flat.all().item()):
            out = self.projector(flat_preds)
            return rearrange(out, "(b t) ... -> b t ...", b=B)

        n_valid = int(mask_flat.sum().item())
        if n_valid == 0:
            # Preserve autograd graph through both predictor and projector with zero gradient
            # without updating BatchNorm1d running statistics.
            was_training = self.projector.training
            self.projector.eval()
            try:
                dummy = self.projector(flat_preds[:1])
            finally:
                self.projector.train(was_training)
            out_shape = (B, T, *dummy.shape[1:])
            return dummy.new_zeros(out_shape) + dummy.sum() * 0.0 + flat_preds.sum() * 0.0

        valid_in = flat_preds[mask_flat]
        if n_valid == 1 and self.projector.training:
            # BatchNorm1d cannot compute batch variance on a single sample in train mode.
            was_training = self.projector.training
            self.projector.eval()
            try:
                valid_out = self.projector(valid_in)
            finally:
                self.projector.train(was_training)
        else:
            valid_out = self.projector(valid_in)

        out_flat = valid_out.new_zeros(B * T, *valid_out.shape[1:])
        out_flat[mask_flat] = valid_out
        return rearrange(out_flat, "(b t) ... -> b t ...", b=B)


class JEPA(nn.Module):
    def __init__(
        self,
        encoder,
        predictor,
        action_embed,
        action_encoder=None,
        level:int=1,
        action_queue_size: int = 0,
        temporal_stride: int = 1,
        temporal_window_size: int = 1,
        target_length: int | None = None,
        delta_min: int | None = None,
        delta_max: int | None = None,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_embed = action_embed
        self.action_encoder = action_encoder or nn.Identity()
        self.level = level
        self.temporal_stride = int(temporal_stride)
        self.temporal_window_size = int(temporal_window_size)
        self.target_length = None if target_length is None else int(target_length)
        self.delta_min = None if delta_min is None else int(delta_min)
        self.delta_max = None if delta_max is None else int(delta_max)
        self.elastic_enabled = (
            self.delta_min is not None and self.delta_max is not None
        )
        self.configure_action_queue(action_queue_size)

    def _state_windows(
        self,
        x: torch.Tensor,
        starts: torch.Tensor,
        window_size: int,
    ) -> torch.Tensor:
        """Subsample or chunk a time sequence using full state windows only."""
        if window_size == 1:
            return x.index_select(1, starts)

        offsets = torch.arange(window_size, device=x.device)
        indices = starts[:, None] + offsets[None, :]
        flat = indices.reshape(-1)
        chunks = x.index_select(1, flat)
        return chunks.reshape(x.size(0), starts.numel(), window_size, *x.shape[2:])

    def _action_windows(
        self,
        x: torch.Tensor,
        starts: torch.Tensor,
        state_window_size: int,
        stride: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Chunk actions with zero padding.

        The first action in chunk T aligns with the last state in chunk T.
        The returned mask is True for padded positions.
        """
        seq_len = x.size(1)
        action_starts = starts + state_window_size - 1
        offsets = torch.arange(stride, device=x.device)
        indices = action_starts[:, None] + offsets[None, :]
        valid = indices < seq_len
        padding_mask = ~valid
        indices = indices.clamp(max=seq_len - 1)

        flat = indices.reshape(-1)
        chunks = x.index_select(1, flat)
        chunks = chunks.reshape(x.size(0), starts.numel(), stride, *x.shape[2:])

        valid = valid.unsqueeze(0)
        while valid.ndim < chunks.ndim:
            valid = valid.unsqueeze(-1)
        mask = padding_mask.unsqueeze(0).expand(x.size(0), -1, -1)
        return chunks * valid.to(dtype=chunks.dtype), mask

    def _chunk_temporal_info(
        self,
        info: dict,
        key: str,
        stride: int,
        window_size: int,
    ) -> dict:
        stride = int(stride)
        window_size = int(window_size)
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")

        if key not in info:
            raise KeyError(f"Input key '{key}' not found in info")

        ref = info[key]
        if not torch.is_tensor(ref) or ref.ndim < 3:
            raise ValueError(
                f"Expected '{key}' to be a tensor with shape (B, T, ...), "
                f"got {type(ref)} with shape {getattr(ref, 'shape', None)}"
            )

        seq_len = ref.size(1)
        if seq_len < window_size:
            raise ValueError(
                f"Sequence length {seq_len} is shorter than window_size={window_size}"
            )
        starts = torch.arange(0, seq_len - window_size + 1, stride, device=ref.device)
        chunked = dict(info)

        for info_key, value in info.items():
            if not torch.is_tensor(value) or value.ndim < 3:
                continue
            if value.size(0) != ref.size(0) or value.size(1) != seq_len:
                continue

            if info_key == "action":
                action_chunks, action_mask = self._action_windows(
                    value,
                    starts=starts,
                    state_window_size=window_size,
                    stride=stride,
                )
                chunked[info_key] = action_chunks
                chunked["action_mask"] = action_mask
            elif not info_key.startswith("action"):
                chunked[info_key] = self._state_windows(
                    value,
                    starts=starts,
                    window_size=window_size,
                )

        return chunked

    def configure_action_queue(self, queue_size: int = 0) -> None:
        """Configure latent action queue(s) used to initialize planner priors."""
        queue_size = int(queue_size)

        self.action_queue_size = queue_size
        if queue_size == 0:
            self.latent_action_queue = None
            return

        if getattr(self, "elastic_enabled", False):
            # Pre-allocate fixed-shape per-duration ring buffers so DDP broadcast_buffers=True
            # and strict checkpoint reloads never mismatch shapes.
            num_deltas = self.delta_max - self.delta_min + 1
            action_dim = int(getattr(self.action_encoder, "output_dim", 4))
            self.register_buffer(
                "latent_action_queues",
                torch.zeros(num_deltas, queue_size, action_dim, dtype=torch.float32),
                persistent=True,
            )
            self.register_buffer(
                "latent_action_queue_lens",
                torch.zeros(num_deltas, dtype=torch.long),
                persistent=True,
            )
            self.register_buffer(
                "latent_action_queue_ptrs",
                torch.zeros(num_deltas, dtype=torch.long),
                persistent=True,
            )
            self.latent_action_queue = None
            return

        action_dim = int(getattr(self.action_encoder, "output_dim", 4))
        self.register_buffer(
            "latent_action_queue",
            torch.zeros(queue_size, action_dim, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "latent_action_queue_len",
            torch.zeros((), dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "latent_action_queue_ptr",
            torch.zeros((), dtype=torch.long),
            persistent=True,
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Support both fixed-shape ring-buffer checkpoints (with _len/_ptr) and
        # legacy upstream H-JEPA checkpoints (variable-length latent_action_queue only).
        q_key = prefix + "latent_action_queue"
        len_key = prefix + "latent_action_queue_len"
        ptr_key = prefix + "latent_action_queue_ptr"
        if q_key in state_dict and "latent_action_queue" in self._buffers:
            saved = state_dict[q_key]
            if len_key not in state_dict:
                cur_buf = self._buffers["latent_action_queue"]
                Q = int(self.action_queue_size) if int(self.action_queue_size) > 0 else saved.size(0)
                if saved.ndim == 2 and saved.numel() > 0:
                    A = saved.size(1)
                    k = min(saved.size(0), Q)
                else:
                    A = cur_buf.size(-1) if cur_buf.ndim == 2 and cur_buf.numel() > 0 else 4
                    k = 0
                buf = cur_buf.new_zeros((max(Q, 1), A), dtype=torch.float32) if Q > 0 else cur_buf.new_empty((0, A))
                if k > 0:
                    buf[:k].copy_(saved[-k:].to(device=buf.device, dtype=torch.float32))
                self._buffers["latent_action_queue"] = buf
                if "latent_action_queue_len" in self._buffers:
                    self._buffers["latent_action_queue_len"] = torch.tensor(
                        k, dtype=torch.long, device=buf.device
                    )
                if "latent_action_queue_ptr" in self._buffers:
                    self._buffers["latent_action_queue_ptr"] = torch.tensor(
                        k % max(Q, 1), dtype=torch.long, device=buf.device
                    )
                sd_copy = dict(state_dict)
                sd_copy.pop(q_key, None)
                super()._load_from_state_dict(
                    sd_copy,
                    prefix,
                    local_metadata,
                    strict,
                    missing_keys,
                    unexpected_keys,
                    error_msgs,
                )
                for handled in (q_key, len_key, ptr_key):
                    while handled in missing_keys:
                        missing_keys.remove(handled)
                return
            elif self._buffers["latent_action_queue"].shape != saved.shape:
                self._buffers["latent_action_queue"] = saved.new_empty(saved.shape)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @torch.no_grad()
    def update_elastic_action_queues(
        self,
        latent_actions: torch.Tensor,
        delta_t: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        """Update fixed-shape per-duration ring buffers in place on valid_mask == True."""
        if (
            not self.training
            or self.action_queue_size <= 0
            or not getattr(self, "elastic_enabled", False)
            or "latent_action_queues" not in self._buffers
        ):
            return

        T_trans = min(latent_actions.size(1), delta_t.size(1))
        acts = latent_actions[:, :T_trans].detach()
        dt = delta_t[:, :T_trans].long()
        if valid_mask is None:
            vm = torch.ones_like(dt, dtype=torch.bool)
        else:
            vm = valid_mask[:, :T_trans].to(device=dt.device, dtype=torch.bool)

        Q = int(self.action_queue_size)
        num_deltas = self.delta_max - self.delta_min + 1
        queues = self.latent_action_queues
        lens = self.latent_action_queue_lens
        ptrs = self.latent_action_queue_ptrs

        for d_idx in range(num_deltas):
            d_val = self.delta_min + d_idx
            sel = vm & (dt == d_val)
            if not sel.any():
                continue
            samples = acts[sel].to(device=queues.device, dtype=queues.dtype)
            n = int(samples.size(0))
            if n >= Q:
                queues[d_idx].copy_(samples[-Q:])
                ptrs[d_idx] = 0
                lens[d_idx] = Q
            else:
                ptr = int(ptrs[d_idx].item())
                first = min(n, Q - ptr)
                queues[d_idx, ptr : ptr + first].copy_(samples[:first])
                rem = n - first
                if rem > 0:
                    queues[d_idx, :rem].copy_(samples[first:])
                ptrs[d_idx] = (ptr + n) % Q
                lens[d_idx] = min(Q, int(lens[d_idx].item()) + n)

    def _update_latent_action_queue(
        self,
        latent_actions: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        delta_t: torch.Tensor | None = None,
    ) -> None:
        """latent_actions: (B, T, A_emb); optional valid_mask: (B, T) or (B, T-1) bool."""

        if not self.training or self.action_queue_size <= 0:
            return

        if getattr(self, "elastic_enabled", False) and delta_t is not None:
            self.update_elastic_action_queues(latent_actions, delta_t, valid_mask)
            return

        assert latent_actions.ndim == 3, "latent_actions must be (B, T, A_emb)"

        if valid_mask is None:
            samples = latent_actions[:, 0].detach()
        else:
            vm = valid_mask.to(device=latent_actions.device, dtype=torch.bool)
            T_m = min(vm.size(1), latent_actions.size(1))
            samples = latent_actions[:, :T_m][vm[:, :T_m]].detach()
            if samples.numel() == 0:
                return

        queue = self.latent_action_queue
        if queue is None:
            return
        Q = int(self.action_queue_size)
        if "latent_action_queue_len" in self._buffers and queue.size(0) == Q:
            # In-place fixed-shape ring-buffer update (DDP broadcast_buffers safe).
            samples_f = samples.to(device=queue.device, dtype=queue.dtype)
            n = int(samples_f.size(0))
            if n >= Q:
                queue.copy_(samples_f[-Q:])
                self.latent_action_queue_ptr.zero_()
                self.latent_action_queue_len.fill_(Q)
            else:
                ptr = int(self.latent_action_queue_ptr.item())
                first = min(n, Q - ptr)
                queue[ptr : ptr + first].copy_(samples_f[:first])
                rem = n - first
                if rem > 0:
                    queue[:rem].copy_(samples_f[first:])
                self.latent_action_queue_ptr.fill_((ptr + n) % Q)
                new_len = min(Q, int(self.latent_action_queue_len.item()) + n)
                self.latent_action_queue_len.fill_(new_len)
            return

        if queue.numel() == 0:
            updated = samples
        else:
            updated = torch.cat(
                [queue.to(device=samples.device, dtype=samples.dtype), samples],
                dim=0,
            )

        self._buffers["latent_action_queue"] = updated[-Q:]

    def get_latent_action_queue(self, delta_t: int | None = None) -> torch.Tensor | None:
        """Return latent action queue (optionally for a specific delta_t), or None if empty."""
        if getattr(self, "elastic_enabled", False) and "latent_action_queues" in self._buffers:
            queues = self.latent_action_queues
            lens = self.latent_action_queue_lens
            if delta_t is not None:
                d_idx = int(delta_t) - self.delta_min
                if 0 <= d_idx < queues.size(0):
                    length = int(lens[d_idx].item())
                    if length > 0:
                        return queues[d_idx, :length]
            # Fallback or union across all populated durations.
            parts = [
                queues[i, : int(lens[i].item())]
                for i in range(queues.size(0))
                if int(lens[i].item()) > 0
            ]
            if not parts:
                return None
            return torch.cat(parts, dim=0)

        queue = getattr(self, "latent_action_queue", None)
        if not torch.is_tensor(queue) or queue.numel() == 0:
            return None

        q_len_buf = self._buffers.get("latent_action_queue_len", None)
        if torch.is_tensor(q_len_buf):
            length = int(q_len_buf.item())
            if length <= 0:
                return None
            return queue[:length]

        return queue

    def encode(
        self,
        info,
        key="pixels",
        temporal_stride: int | None = None,
        chunk_temporal_inputs: bool = False,
    ):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys
        """
        chunked_state_input = False
        if chunk_temporal_inputs:
            if temporal_stride is None:
                temporal_stride = getattr(self, "temporal_stride", 1)
            temporal_window_size = getattr(self, "temporal_window_size", 1)
            chunked_state_input = int(temporal_window_size) > 1

            info = self._chunk_temporal_info(
                info,
                key=key,
                stride=temporal_stride,
                window_size=temporal_window_size,
            )

        B = info[key].size(0)
        encoder_outputs = self.encoder.encode_info(
            info,
            key=key,
            allow_cls_token=not chunked_state_input,
        )
        for output_key, value in encoder_outputs.items():
            info[f"{output_key}_0"] = rearrange(
                value,
                "(b t) ... -> b t ...",
                b=B,
            )

        if "action" in info:
            action_mask = info.get("action_mask")
            if action_mask is None:
                latent_actions = self.action_encoder(info["action"])
            else:
                latent_actions = self.action_encoder(info["action"], action_mask)
            self._update_latent_action_queue(
                latent_actions, valid_mask=info.get("action_valid_mask")
            )
            info["action_0"] = self.action_embed(latent_actions)

        return info

    @property
    def predictor_history_size(self) -> int:
        inner = getattr(self.predictor, "predictor", self.predictor)
        pos_emb = getattr(inner, "pos_embedding", None)
        if torch.is_tensor(pos_emb) and pos_emb.ndim >= 2:
            return int(pos_emb.size(1))
        return 3

    def predict(
        self,
        emb,
        act_emb,
        delta_t: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ):
        """Predict next state embedding.
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        delta_t: optional (B, T) integer jump durations
        valid_mask: optional (B, T) bool mask preventing BatchNorm contamination on padded slots
        """
        if isinstance(self.predictor, ProjectedPredictor):
            return self.predictor(emb, act_emb, delta_t=delta_t, valid_mask=valid_mask)
        if delta_t is not None:
            return self.predictor(emb, act_emb, delta_t=delta_t)
        return self.predictor(emb, act_emb)

    @torch.no_grad()
    def predict_one_step_sliding(
        self,
        emb: torch.Tensor,
        act_emb: torch.Tensor,
        delta_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute strictly causal one-step forecasts z_hat[:, 1:] using batched
        causal sliding windows of width c = predictor_history_size (default 3)
        under no_grad so ARPredictor.pos_embedding never sees out-of-distribution
        positions on long clips (T > 4).

        Args:
            emb: (B, T, D) state embeddings
            act_emb: (B, T, A_emb) or (B, T-1, A_emb) embedded actions
            delta_t: optional (B, T-1) or (B, T) integer jump durations

        Returns:
            z_hat: (B, T - 1, D) where z_hat[:, t] forecasts emb[:, t + 1].
        """
        B, T, D = emb.shape
        n_steps = T - 1
        if n_steps <= 0:
            return emb.new_empty(B, 0, D)

        c = self.predictor_history_size
        act_in = act_emb[:, :n_steps]
        dt_in = None if delta_t is None else delta_t[:, :n_steps]

        # First min(c, n_steps) steps fit in a single causal forward pass.
        prefix_len = min(c, n_steps)
        was_training = self.predictor.training
        self.predictor.eval()
        try:
            first_preds = self.predict(
                emb[:, :prefix_len],
                act_in[:, :prefix_len],
                delta_t=None if dt_in is None else dt_in[:, :prefix_len],
            )
            if n_steps <= c:
                return first_preds

            # Steps t = c .. n_steps - 1: batched sliding windows of exact width c.
            # Window for step t covers [t - c + 1, ..., t], predicting emb[:, t + 1].
            # unfold(1, c, 1) on emb[:, 1:n_steps] has windows starting at 1..n_steps-c,
            # i.e. ending at c..n_steps-1!
            emb_win = emb[:, 1:n_steps].unfold(1, c, 1).permute(0, 1, 3, 2).contiguous()
            act_win = act_in[:, 1:n_steps].unfold(1, c, 1).permute(0, 1, 3, 2).contiguous()
            W = emb_win.size(1)
            emb_flat = emb_win.reshape(B * W, c, D)
            act_flat = act_win.reshape(B * W, c, act_in.size(-1))
            if dt_in is not None:
                dt_win = dt_in[:, 1:n_steps].unfold(1, c, 1).contiguous()
                dt_flat = dt_win.reshape(B * W, c)
            else:
                dt_flat = None

            tail_preds = self.predict(emb_flat, act_flat, delta_t=dt_flat)[:, -1]
            tail_preds = tail_preds.reshape(B, W, D)
            return torch.cat([first_preds, tail_preds], dim=1)
        finally:
            self.predictor.train(was_training)

    def parallel_unroll(self, emb, act_emb, nsteps):
        """nsteps passes over the band: each pass predicts frames 1..T-1 from the previous pass (the
        encoder band on pass 0, detached after), with ground-truth frame 0 re-injected on the left.
        Returns every pass stacked: (nsteps, B, T, D), aligned with emb.
        """
        T = emb.size(1) - 1
        pred_input = emb[:, :T]
        passes = []
        for _ in range(nsteps):
            predicted = torch.cat([emb[:, :1], self.predict(pred_input, act_emb[:, :T])], dim=1)
            passes.append(predicted)
            pred_input = torch.cat([emb[:, :1], predicted[:, 1:T].detach()], dim=1)
        return torch.stack(passes)

    def rollout(
        self,
        info,
        action_sequence,
        history_size: int = 1,
        delta_schedule: torch.Tensor | None = None,
    ):
        """Rollout the model given an initial info dict and action sequence.

        Optional delta_schedule: (B, S, T) or (S, T) or (T,) integer jump durations
        matching action_sequence's T dimension for elastic upper predictors.
        """

        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        dt_flat = None
        if delta_schedule is None:
            delta_schedule = info.get("delta_schedule", None)
        if delta_schedule is not None:
            dt = torch.as_tensor(delta_schedule, device=action_sequence.device, dtype=torch.long)
            if dt.ndim == 1:
                dt = dt.view(1, 1, -1).expand(B, S, -1)
            elif dt.ndim == 2:
                if dt.size(0) == B and dt.size(1) == T:
                    dt = dt.unsqueeze(1).expand(B, S, T)
                elif dt.size(0) == S and dt.size(1) == T:
                    dt = dt.unsqueeze(0).expand(B, S, T)
                else:
                    raise ValueError(f"Incompatible 2D delta_schedule shape {tuple(dt.shape)} for (B={B}, S={S}, T={T})")
            dt_flat = rearrange(dt, "b s t -> (b s) t")

        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        if "embed_0" not in _init:
            with torch.no_grad():
                _init = self.encode(_init)
        emb = info["embed_0"] = _init["embed_0"].unsqueeze(1).expand(B, S, -1, -1)
        _init = {k: detach_clone(v) for k, v in _init.items()}

        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        HS = history_size
        for t in range(n_steps):
            act_emb = self.action_embed(act)
            emb_trunc = emb[:, -HS:]  # (BS, HS, D)
            act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
            cur_len = act.size(1)
            dt_trunc = (
                None
                if dt_flat is None
                else dt_flat[:, max(0, cur_len - HS) : cur_len]
            )
            pred_emb = self.predict(emb_trunc, act_trunc, delta_t=dt_trunc)[:, -1:]  # (BS, 1, D)
            emb = torch.cat([emb, pred_emb], dim=1)  # (BS, T+1, D)

            next_act = act_future[:, t : t + 1, :]  # (BS, 1, action_dim)
            act = torch.cat([act, next_act], dim=1)  # (BS, T+1, action_dim)

        # predict the last state
        act_emb = self.action_embed(act)  # (BS, T, A_emb)
        emb_trunc = emb[:, -HS:]  # (BS, HS, D)
        act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
        cur_len = act.size(1)
        dt_trunc = (
            None
            if dt_flat is None
            else dt_flat[:, max(0, cur_len - HS) : cur_len]
        )
        pred_emb = self.predict(emb_trunc, act_trunc, delta_t=dt_trunc)[:, -1:]  # (BS, 1, D)
        emb = torch.cat([emb, pred_emb], dim=1)

        pred_rollout = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_embed_0"] = pred_rollout

        return info

    def criterion(self, info_dict: dict):
        """Planning cost: MSE between the last cost_last_n predicted embeddings and the goal.

        When `schedule_len` (shape (S,) or (B, S)) is present in info_dict for elastic
        duration-schedule planning, each candidate s scores its terminal state at
        index `schedule_len[s] - 1` within `pred_emb = predicted_embed_0[:, :, 1:, :]`.
        """
        pred_emb = info_dict["predicted_embed_0"][:, :, 1:, :]
        schedule_len = info_dict.get("schedule_len", None)
        if schedule_len is not None:
            B, S, T_pred, D = pred_emb.shape
            slen = torch.as_tensor(schedule_len, device=pred_emb.device, dtype=torch.long)
            if slen.ndim == 1:
                slen = slen.unsqueeze(0).expand(B, S)
            elif slen.ndim == 2 and slen.size(0) == 1 and B > 1:
                slen = slen.expand(B, S)
            idx = (slen - 1).clamp(0, T_pred - 1)  # (B, S)
            gather_idx = idx.unsqueeze(-1).unsqueeze(-1).expand(B, S, 1, D)
            pred_term = torch.gather(pred_emb, 2, gather_idx)  # (B, S, 1, D)
            goal_emb = info_dict["goal_embed_0"]
            if goal_emb.ndim == 3:
                goal_emb = goal_emb.unsqueeze(1)
            goal_emb = goal_emb[:, :, -1:, :].expand_as(pred_term).detach()
            cost = F.mse_loss(pred_term, goal_emb, reduction="none")
            return cost.sum(dim=tuple(range(2, cost.ndim)))

        cost_last_n = max(1, int(info_dict.get("cost_last_n", 1)))
        cost_window = min(cost_last_n, pred_emb.shape[-2])

        pred_emb = pred_emb[:, :, -cost_window:, :]
        goal_emb = info_dict["goal_embed_0"].expand_as(pred_emb).detach()
        cost = F.mse_loss(pred_emb, goal_emb, reduction="none")

        intermediate_weight = float(info_dict.get("intermediate_cost_weight", 1.0))
        if intermediate_weight != 1.0 and cost.shape[2] > 1:
            weights = cost.new_ones(cost.shape[2])
            weights[:-1] = intermediate_weight
            cost = cost * weights.view(1, 1, -1, 1)

        return cost.sum(dim=tuple(range(2, cost.ndim)))

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        if "goal_embed_0" not in info_dict:
            assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        if "goal_embed_0" not in info_dict:
            _goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
            _goal["pixels"] = _goal["goal"]

            for k in info_dict:
                if k.startswith("goal_"):
                    _goal[k[len("goal_") :]] = _goal.pop(k)

            _goal.pop("action")
            with torch.no_grad():
                _goal = self.encode(_goal)

            # keep the sample axis, (B, 1, T, D): expand_as against (B, S, W, D) is wrong for B > 1
            info_dict["goal_embed_0"] = _goal["embed_0"].unsqueeze(1)

        info_dict = self.rollout(info_dict, action_candidates)

        return self.criterion(info_dict)
