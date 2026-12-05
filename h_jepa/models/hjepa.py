"""HJEPA Model Implementation"""

from collections.abc import Sequence
import torch
from torch import nn


class HJEPA(nn.Module):
	"""Hierarchical container for multiple JEPA models.

	Args:
		jepas: Ordered JEPA modules where jepas[0] is level 1,
			jepas[1] is level 2, etc.
	"""

	def __init__(self, jepas: Sequence[nn.Module], elastic_cfg: dict | None = None):
		super().__init__()

		if not isinstance(jepas, Sequence):
			raise TypeError("jepas must be a sequence of nn.Module instances")
		if len(jepas) == 0:
			raise ValueError("jepas must contain at least one JEPA module")

		non_modules = [i for i, module in enumerate(jepas) if not isinstance(module, nn.Module)]
		if non_modules:
			raise TypeError(
				"All entries in jepas must be nn.Module instances; "
				f"invalid indices: {non_modules}"
			)

		# ModuleList ensures every JEPA is registered as a submodule.
		self.jepas = nn.ModuleList(jepas)
		self.elastic_cfg = dict(elastic_cfg) if elastic_cfg is not None else {}
		self.elastic_enabled = bool(self.elastic_cfg.get("enabled", False))

		# Register fixed-shape per-duration surprise EMA buffers for upper levels (l >= 2)
		# so checkpoints and DDP broadcast_buffers=True preserve them cleanly.
		if self.elastic_enabled:
			if self.num_levels >= 2:
				self.register_buffer(
					"surprise_ema_l2",
					torch.ones(1, dtype=torch.float32),
					persistent=True,
				)
				self.register_buffer(
					"surprise_ema_init_l2",
					torch.zeros(1, dtype=torch.bool),
					persistent=True,
				)
			for level in range(3, self.num_levels + 1):
				prev_jepa = self.jepas[level - 2]
				if getattr(prev_jepa, "elastic_enabled", False):
					n_prev = prev_jepa.delta_max - prev_jepa.delta_min + 1
					self.register_buffer(
						f"surprise_ema_l{level}",
						torch.ones(n_prev, dtype=torch.float32),
						persistent=True,
					)
					self.register_buffer(
						f"surprise_ema_init_l{level}",
						torch.zeros(n_prev, dtype=torch.bool),
						persistent=True,
					)

	@property
	def num_levels(self) -> int:
		"""Number of levels in the hierarchy."""
		return len(self.jepas)

	def get_level(self, level: int) -> nn.Module:
		"""Get a JEPA by 1-based level index (level=1 -> jepas[0])."""
		if level < 1 or level > self.num_levels:
			raise IndexError(
				f"level must be in [1, {self.num_levels}], got {level}"
			)
		return self.jepas[level - 1]

	def __getitem__(self, idx: int) -> nn.Module:
		"""Get a JEPA by 0-based index (idx=0 -> level 1)."""
		return self.jepas[idx]

	def __len__(self) -> int:
		"""Number of levels in the hierarchy."""
		return self.num_levels

	def _level_uses_proprio(self, level: int) -> bool:
		"""Whether this level encodes pixel and proprio streams with a fusion encoder."""
		encoder = getattr(self.jepas[level - 1], "encoder", None)
		return hasattr(encoder, "pixel_encoder") and hasattr(encoder, "proprio_encoder")

	def _get_level_input_key(self, level: int) -> str:
		"""Key of the previous level's output this level encodes: pixel_embed_{level-1}
		for fusion (proprio) levels, embed_{level-1} otherwise."""
		if self._level_uses_proprio(level):
			return f"pixel_embed_{level - 1}"
		return f"embed_{level - 1}"

	def _collect_level_info(self, info: dict, level: int) -> dict:
		"""Return the entries of info with a "_level{level}" suffix, with the suffix
		stripped (e.g. pixels_level1 -> pixels)."""
		suffix = f"_level{level}"
		level_info = {}
		for info_key, value in info.items():
			if info_key.endswith(suffix):
				level_info[info_key[: -len(suffix)]] = value
		return level_info

	def _add_level_target_aliases(self, info: dict, level: int) -> None:
		"""Keep suffixed target streams alongside unsuffixed encoder inputs."""
		for info_key, value in list(info.items()):
			if info_key.startswith("action"):
				continue
			if not torch.is_tensor(value) or value.ndim < 3:
				continue
			info[f"{info_key}_level{level}"] = value

	def _random_crop_level_outputs(
		self,
		output: dict,
		level: int,
		target_len: int,
		extra_keys: set[str] | None = None,
		start: int | None = None,
	) -> None:
		"""Crop this level's outputs in place to target_len time steps: embed/
		pixel_embed/proprio_embed/action_{level}, every "*_level{level}" key and
		extra_keys, all at the same offset (start, or a random one if None).
		Only tensors whose time length matches the level's are cropped."""
		target_len = int(target_len)
		if target_len <= 0:
			return

		level_keys = {
			f"embed_{level}",
			f"pixel_embed_{level}",
			f"proprio_embed_{level}",
			f"action_{level}",
		}
		ref_keys = [f"embed_{level}", f"action_{level}"]
		if extra_keys:
			level_keys.update(extra_keys)
			ref_keys.extend(sorted(extra_keys))

		ref = None
		for ref_key in ref_keys:
			value = output.get(ref_key)
			if torch.is_tensor(value) and value.ndim >= 3:
				ref = value
				break

		if ref is None or ref.size(1) <= target_len:
			return

		seq_len = ref.size(1)
		if start is None:
			start = self._draw_crop_start(seq_len, target_len, ref.device)
		indices = torch.arange(start, start + target_len, device=ref.device)
		suffix = f"_level{level}"

		for output_key, value in list(output.items()):
			if not torch.is_tensor(value) or value.ndim < 3:
				continue
			if value.size(1) != seq_len:
				continue
			if output_key in level_keys or output_key.endswith(suffix):
				output[output_key] = value.index_select(1, indices)

	def _draw_crop_start(self, seq_len: int, target_len: int, device) -> int:
		"""Uniformly draw the start of a target_len crop of a seq_len sequence on CPU."""
		return int(torch.randint(0, seq_len - target_len + 1, ()).item())

	def _level_geometry(self, level: int) -> tuple[int, int]:
		"""(stride, window_size) with which this level chunks the level below."""
		jepa = self.jepas[level - 1]
		return int(getattr(jepa, "temporal_stride", 1)), int(getattr(jepa, "temporal_window_size", 1))

	def _draw_crops_and_level1_frames(self, seq_len: int, max_level: int, device):
		"""Draw every level's crop start up front and return the level-1 frames
		that any kept step at any level reads (directly or through the windows
		of the levels in between). Frames outside this set would be cropped away
		unseen, so the level-1 encoder can skip them."""
		lengths = {1: int(seq_len)}
		for level in range(2, max_level + 1):
			stride, window = self._level_geometry(level)
			lengths[level] = (lengths[level - 1] - window) // stride + 1

		crop_starts = {}
		kept = {}
		for level in range(1, max_level + 1):
			target_len = getattr(self.jepas[level - 1], "target_length", None)
			if target_len is None or int(target_len) <= 0 or lengths[level] <= int(target_len):
				crop_starts[level] = None
				kept[level] = set(range(lengths[level]))
				continue
			start = self._draw_crop_start(lengths[level], int(target_len), device)
			crop_starts[level] = start
			kept[level] = set(range(start, start + int(target_len)))

		needed = set(kept[max_level])
		for level in range(max_level, 1, -1):
			stride, window = self._level_geometry(level)
			needed = kept[level - 1] | {t * stride + k for t in needed for k in range(window)}
		return crop_starts, sorted(needed)

	def _encode_level1_actions(self, info: dict) -> None:
		"""Encode level-1 primitive actions on the full stream and update queue."""
		if "action" not in info:
			return
		jepa1 = self.jepas[0]
		action_mask = info.get("action_mask")
		if action_mask is None:
			latent_actions = jepa1.action_encoder(info["action"])
		else:
			latent_actions = jepa1.action_encoder(info["action"], action_mask)
		jepa1._update_latent_action_queue(
			latent_actions, valid_mask=info.get("action_valid_mask")
		)
		info["action_1"] = jepa1.action_embed(latent_actions)

	def _encode_level1(
		self,
		info: dict,
		key: str,
		frame_indices,
		valid_mask: torch.Tensor | None = None,
		encode_actions: bool = True,
		eval_mode: bool = False,
	) -> None:
		"""Run the level-1 encoder on the given frames (all of them when dense) and
		scatter the results into zero-filled full-length embed_1 / pixel_embed_1 /
		proprio_embed_1.
		When `valid_mask` (B, T) is provided with padded frames, packs strictly
		valid frames before running the encoder + BatchNorm1d projector so padded
		frames never contaminate BatchNorm stats or waste ViT compute.
		Actions are encoded on the full stream (cheap, and higher-level pooling
		needs every chunk)."""
		ref = info[key]
		B, seq_len = ref.size(0), ref.size(1)
		jepa1 = self.jepas[0]
		saved_training = jepa1.encoder.training
		if eval_mode:
			jepa1.encoder.eval()

		try:
			if valid_mask is not None:
				vm = valid_mask.to(device=ref.device, dtype=torch.bool)
				if not bool(vm.all().item()):
					n_valid = int(vm.sum().item())
					if n_valid == 0:
						# Preserve autograd graph with zero gradient and no BN stat update.
						dummy_info = {key: ref[:1, :1]}
						if "proprio" in info:
							dummy_info["proprio"] = info["proprio"][:1, :1]
						was_training = jepa1.encoder.training
						jepa1.encoder.eval()
						try:
							enc_out = jepa1.encoder.encode_info(dummy_info, key=key, allow_cls_token=True)
						finally:
							jepa1.encoder.train(was_training)
						for output_name in ("embed", "pixel_embed", "proprio_embed"):
							val = enc_out.get(output_name)
							if val is None:
								continue
							info[f"{output_name}_1"] = (
								val.new_zeros(B, seq_len, *val.shape[1:]) + val.sum() * 0.0
							)
					else:
						packed_px = ref[vm]
						packed_pr = info["proprio"][vm] if "proprio" in info else None
						if eval_mode and not torch.is_grad_enabled() and n_valid > 256:
							chunk_size = 256
							chunks_out: dict[str, list[torch.Tensor]] = {}
							for c_start in range(0, n_valid, chunk_size):
								chunk_info = {key: packed_px[c_start : c_start + chunk_size].unsqueeze(0)}
								if packed_pr is not None:
									chunk_info["proprio"] = packed_pr[c_start : c_start + chunk_size].unsqueeze(0)
								c_out = jepa1.encoder.encode_info(chunk_info, key=key, allow_cls_token=True)
								for output_name, c_val in c_out.items():
									chunks_out.setdefault(output_name, []).append(c_val)
							enc_out = {output_name: torch.cat(vs, dim=0) for output_name, vs in chunks_out.items()}
						else:
							packed_info = {key: packed_px.unsqueeze(0)}
							if packed_pr is not None:
								packed_info["proprio"] = packed_pr.unsqueeze(0)
							if n_valid == 1 and jepa1.encoder.training:
								was_training = jepa1.encoder.training
								jepa1.encoder.eval()
								try:
									enc_out = jepa1.encoder.encode_info(packed_info, key=key, allow_cls_token=True)
								finally:
									jepa1.encoder.train(was_training)
							else:
								enc_out = jepa1.encoder.encode_info(packed_info, key=key, allow_cls_token=True)
						for output_name in ("embed", "pixel_embed", "proprio_embed"):
							val = enc_out.get(output_name)
							if val is None:
								continue
							full = val.new_zeros(B, seq_len, *val.shape[1:])
							full[vm] = val
							info[f"{output_name}_1"] = full

					if encode_actions:
						self._encode_level1_actions(info)
					return

			idx = torch.as_tensor(frame_indices, device=ref.device, dtype=torch.long)
			sparse_info = dict(info)
			if not encode_actions:
				sparse_info.pop("action", None)
			sparse_info[key] = ref.index_select(1, idx)
			if "proprio" in info:
				sparse_info["proprio"] = info["proprio"].index_select(1, idx)

			level_out = jepa1.encode(sparse_info, key=key)

			for output_name in ("embed", "pixel_embed", "proprio_embed"):
				sparse = level_out.get(f"{output_name}_0")
				if sparse is None:
					continue
				full = sparse.new_zeros(sparse.size(0), seq_len, *sparse.shape[2:])
				full[:, idx] = sparse
				info[f"{output_name}_1"] = full
			if encode_actions and "action_0" in level_out:
				info["action_1"] = level_out["action_0"]
		finally:
			if eval_mode:
				jepa1.encoder.train(saved_training)

	def _store_chunked_state_outputs(
		self,
		info: dict,
		level_out: dict,
		level: int,
	) -> None:
		"""Copy the target streams that JEPA.encode chunked to this level's time
		steps (level_out's "*_level{level-1}" keys) into info as "*_level{level}"."""
		ref = level_out.get("embed_0")
		if not torch.is_tensor(ref) or ref.ndim < 3:
			return

		current_len = ref.size(1)
		previous_level_suffix = f"_level{level - 1}"
		for info_key, value in level_out.items():
			if (
				info_key.startswith("action")
				or info_key.startswith("embed_")
				or info_key.startswith("pixel_embed_")
				or info_key.startswith("proprio_embed_")
				or info_key.startswith("proprio_input")
			):
				continue
			if not torch.is_tensor(value) or value.ndim < 3:
				continue

			if not info_key.endswith(previous_level_suffix):
				continue
			base_key = info_key[: -len(previous_level_suffix)]
			output_key = f"{base_key}_level{level}"

			if value.size(1) != current_len:
				raise ValueError(
					f"Cannot store '{output_key}': source '{info_key}' has "
					f"time length {value.size(1)}, but level {level} embeddings "
					f"have time length {current_len}."
				)
			info[output_key] = value

	def _draw_valid_bounded_crop_starts(
		self,
		valid_state: torch.Tensor,
		target_len: int,
	) -> torch.Tensor:
		"""Draw per-sample valid-bounded random crop starts on CPU."""
		valid_counts = valid_state.sum(dim=1).cpu().tolist()
		starts = []
		for v in valid_counts:
			v_int = int(v)
			if v_int > target_len:
				starts.append(int(torch.randint(0, v_int - target_len + 1, ()).item()))
			else:
				starts.append(0)
		return torch.tensor(starts, device=valid_state.device, dtype=torch.long)

	def _valid_bounded_crop_level_outputs(
		self,
		output: dict,
		level: int,
		target_len: int,
		valid_state: torch.Tensor,
		extra_keys: set[str] | None = None,
		starts: torch.Tensor | None = None,
	) -> None:
		"""Per-sample valid-bounded random crop of length target_len for variable-length clips."""
		target_len = int(target_len)
		if target_len <= 0:
			return

		level_keys = {
			f"embed_{level}",
			f"pixel_embed_{level}",
			f"proprio_embed_{level}",
			f"action_{level}",
			f"delta_{level}",
			f"valid_state_{level}",
		}
		if extra_keys:
			level_keys.update(extra_keys)

		ref = output.get(f"embed_{level}")
		if ref is None or ref.size(1) <= target_len:
			return

		B, seq_len = ref.size(0), ref.size(1)
		device = ref.device
		if starts is None:
			start_t = self._draw_valid_bounded_crop_starts(valid_state, target_len)
		else:
			start_t = starts.to(device=device, dtype=torch.long).view(B)
		offsets = torch.arange(target_len, device=device, dtype=torch.long)  # (target_len,)
		idx = start_t[:, None] + offsets[None, :]  # (B, target_len)
		suffix = f"_level{level}"

		for output_key, value in list(output.items()):
			if not torch.is_tensor(value) or value.ndim < 2:
				continue
			if value.size(0) != B or value.size(1) != seq_len:
				continue
			if output_key in level_keys or output_key.endswith(suffix):
				view_shape = (B, target_len) + (1,) * (value.ndim - 2)
				expand_shape = (B, target_len) + tuple(value.shape[2:])
				gather_idx = idx.view(*view_shape).expand(*expand_shape)
				output[output_key] = torch.gather(value, 1, gather_idx)

		# Also crop transition-length (seq_len - 1) tensors if present.
		trans_len = seq_len - 1
		trans_target = target_len - 1
		trans_idx = start_t[:, None] + torch.arange(trans_target, device=device, dtype=torch.long)[None, :]
		for tkey in (f"valid_trans_{level}", f"trans_weight_{level}", f"delta_trans_{level}"):
			val = output.get(tkey)
			if torch.is_tensor(val) and val.size(0) == B and val.size(1) == trans_len:
				output[tkey] = torch.gather(val, 1, trans_idx)

		# Keep valid_trans strictly consistent with cropped valid_state.
		cropped_vs = output.get(f"valid_state_{level}")
		if torch.is_tensor(cropped_vs):
			output[f"valid_trans_{level}"] = cropped_vs[:, :-1] & cropped_vs[:, 1:]

	def current_eta(self, global_step: int | None = None) -> float:
		"""Compute current surprise-sampling mixture weight eta with linear warmup."""
		if not self.elastic_enabled:
			return 0.0
		eta_target = float(self.elastic_cfg.get("eta_target", 0.7))
		if eta_target <= 0.0:
			return 0.0
		if global_step is None:
			return eta_target
		w_start = int(self.elastic_cfg.get("eta_warmup_start", 1000))
		w_end = int(self.elastic_cfg.get("eta_warmup_end", 2500))
		step = int(global_step)
		if step < w_start:
			return 0.0
		if w_end <= w_start or step >= w_end:
			return eta_target
		return eta_target * float(step - w_start) / float(w_end - w_start)

	def _elastic_level_cfg(self, level: int) -> dict:
		per_level = self.elastic_cfg.get("levels", {}) or {}
		cfg = dict(per_level.get(f"level{level}", {}) or per_level.get(level, {}) or {})
		jepa = self.jepas[level - 1]
		delta_min = int(cfg.get("delta_min", getattr(jepa, "delta_min", None) or 2))
		delta_max = int(cfg.get("delta_max", getattr(jepa, "delta_max", None) or (4 if level == 2 else 3)))
		# Default slot budgets matching Section 3.2:
		# L=2: (13, 4); L=3: (25, 10, 4); L=4: (49, 18, 8, 4)
		default_slots_map = {
			(2, 2): 4,
			(3, 2): 10,
			(3, 3): 4,
			(4, 2): 18,
			(4, 3): 8,
			(4, 4): 4,
		}
		default_slots = default_slots_map.get((self.num_levels, level), int(getattr(jepa, "target_length", 4) or 4))
		num_slots = int(cfg.get("num_slots", default_slots))
		dw_cfg = cfg.get("duration_weighted_mse", self.elastic_cfg.get("duration_weighted_mse", "auto"))
		if isinstance(dw_cfg, str) and dw_cfg.lower() == "auto":
			duration_weighted = delta_min == 1
		else:
			duration_weighted = bool(dw_cfg)
		return {
			"delta_min": delta_min,
			"delta_max": delta_max,
			"num_slots": num_slots,
			"duration_weighted": duration_weighted,
		}

	@torch.no_grad()
	def compute_slow_surprise(
		self,
		*,
		level: int,
		prev_emb: torch.Tensor,
		prev_act: torch.Tensor,
		prev_delta_trans: torch.Tensor | None = None,
		prev_valid_trans: torch.Tensor | None = None,
		prev_pixel_emb: torch.Tensor | None = None,
		prev_proprio_emb: torch.Tensor | None = None,
		surprise_mode: str | None = None,
		update_ema: bool | None = None,
		normalize_ema: bool = True,
	) -> torch.Tensor:
		"""Compute strictly causal, stop-gradient slow-space surprise u_t^(level)
		of shape (B, L_prev) where index 0 is 0.0 and index t >= 1 measures
		||sg[E^(l)(z_t^(l-1)) - E^(l)(z_hat_t^(l-1))]||_2 (normalized by per-duration
		EMA for l >= 3).
		"""
		prev_jepa = self.jepas[level - 2]
		upper_jepa = self.jepas[level - 1]
		mode = str(surprise_mode or self.elastic_cfg.get("surprise_mode", "slow")).lower()
		B, L_prev, _ = prev_emb.shape
		if L_prev <= 1:
			return prev_emb.new_zeros(B, L_prev, dtype=torch.float32)

		z_hat = prev_jepa.predict_one_step_sliding(
			prev_emb.detach(),
			prev_act.detach(),
			delta_t=None if prev_delta_trans is None else prev_delta_trans.detach(),
		)  # (B, L_prev - 1, D)
		z_true = prev_emb[:, 1:].detach()

		if mode == "raw":
			u_steps = (z_true.float() - z_hat.float()).norm(p=2, dim=-1)
		else:
			was_training = upper_jepa.encoder.training
			upper_jepa.encoder.eval()
			try:
				input_key = self._get_level_input_key(level)
				if self._level_uses_proprio(level) and prev_pixel_emb is not None and prev_proprio_emb is not None:
					px_dim = prev_pixel_emb.size(-1)
					true_info = {
						input_key: prev_pixel_emb[:, 1:].detach(),
						upper_jepa.encoder.proprio_key: prev_proprio_emb[:, 1:].detach(),
					}
					hat_info = {
						input_key: z_hat[..., :px_dim],
						upper_jepa.encoder.proprio_key: z_hat[..., px_dim:],
					}
				else:
					true_info = {input_key: z_true}
					hat_info = {input_key: z_hat}

				e_true = upper_jepa.encoder.encode_info(true_info, key=input_key)["embed"].reshape(B, L_prev - 1, -1)
				e_hat = upper_jepa.encoder.encode_info(hat_info, key=input_key)["embed"].reshape(B, L_prev - 1, -1)
				u_steps = (e_true.float() - e_hat.float()).norm(p=2, dim=-1)
			finally:
				upper_jepa.encoder.train(was_training)

		# Running EMA normalization: keeps softmax temperature (tau_surp=0.5) scale-invariant
		# across latent dim D, training progress, Arm 3 vs Arm 5, and per-duration at l >= 3.
		if normalize_ema:
			do_update = self.training if update_ema is None else bool(update_ema)
			decay = float(self.elastic_cfg.get("ema_decay", 0.99))
			if level == 2 and hasattr(self, "surprise_ema_l2"):
				ema_buf = self.surprise_ema_l2
				init_buf = self.surprise_ema_init_l2
				if do_update:
					vt = (
						torch.ones_like(u_steps, dtype=torch.bool)
						if prev_valid_trans is None
						else prev_valid_trans[:, : L_prev - 1].bool()
					)
					sel = vt & torch.isfinite(u_steps)
					if sel.any():
						batch_mean = u_steps[sel].mean()
						if not bool(init_buf[0].item()):
							ema_buf[0] = batch_mean.clamp_min(1e-4)
							init_buf[0] = True
						else:
							ema_buf[0] = decay * ema_buf[0] + (1.0 - decay) * batch_mean.clamp_min(1e-4)
				u_steps = u_steps / (ema_buf[0].clamp_min(1e-4) + 1e-6)
			else:
				ema_name = f"surprise_ema_l{level}"
				init_name = f"surprise_ema_init_l{level}"
				if level >= 3 and prev_delta_trans is not None and hasattr(self, ema_name):
					ema_buf = getattr(self, ema_name)
					init_buf = getattr(self, init_name)
					prev_dmin = int(getattr(prev_jepa, "delta_min", 2))
					prev_dmax = int(getattr(prev_jepa, "delta_max", prev_dmin + ema_buf.numel() - 1))
					dt_idx = (prev_delta_trans[:, : L_prev - 1].long() - prev_dmin).clamp(0, prev_dmax - prev_dmin)

					if do_update:
						vt = (
							torch.ones_like(dt_idx, dtype=torch.bool)
							if prev_valid_trans is None
							else prev_valid_trans[:, : L_prev - 1].bool()
						)
						for idx in range(ema_buf.numel()):
							sel = vt & (dt_idx == idx) & torch.isfinite(u_steps)
							if sel.any():
								batch_mean = u_steps[sel].mean()
								if not bool(init_buf[idx].item()):
									ema_buf[idx] = batch_mean.clamp_min(1e-4)
									init_buf[idx] = True
								else:
									ema_buf[idx] = decay * ema_buf[idx] + (1.0 - decay) * batch_mean.clamp_min(1e-4)

					denom = ema_buf[dt_idx].clamp_min(1e-4)
					u_steps = u_steps / (denom + 1e-6)

		u_full = u_steps.new_zeros(B, L_prev)
		u_full[:, 1:] = u_steps
		return u_full

	@torch.no_grad()
	def _sample_elastic_segments(
		self,
		*,
		u_tilde: torch.Tensor,
		prev_valid_len: torch.Tensor,
		num_slots: int,
		delta_min: int,
		delta_max: int,
		eta: float,
		tau_surp: float,
	) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
		"""Sample fixed-shape rectangular boundary indices t_0 < ... < t_{n_l-1}."""
		B, L_prev = u_tilde.shape
		device = u_tilde.device
		K = delta_max - delta_min + 1
		d_grid = torch.arange(delta_min, delta_max + 1, device=device, dtype=torch.long)

		t_slots = torch.zeros(B, num_slots, device=device, dtype=torch.long)
		delta_trans = torch.full((B, num_slots - 1), delta_min, device=device, dtype=torch.long)
		valid_state = torch.zeros(B, num_slots, device=device, dtype=torch.bool)
		valid_trans = torch.zeros(B, num_slots - 1, device=device, dtype=torch.bool)

		valid_state[:, 0] = prev_valid_len > 0

		for k in range(num_slots - 1):
			t_cur = t_slots[:, k]  # (B,)
			cand_t = t_cur[:, None] + d_grid[None, :]  # (B, K)
			cand_valid = (cand_t < prev_valid_len[:, None]) & valid_state[:, k : k + 1]
			any_valid = cand_valid.any(dim=1)  # (B,)

			if K == 1:
				chosen_idx = torch.zeros(B, device=device, dtype=torch.long)
			else:
				valid_f = cand_valid.to(dtype=torch.float32)
				p_unif = valid_f / valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
				if eta > 0.0:
					cand_u = torch.gather(u_tilde, 1, cand_t.clamp(max=L_prev - 1))
					cand_u = torch.nan_to_num(cand_u, nan=0.0, posinf=50.0, neginf=0.0)
					logits = (cand_u / max(float(tau_surp), 1e-4)).masked_fill(~cand_valid, -1e9)
					p_surp = torch.softmax(logits, dim=-1) * valid_f
					p_surp = p_surp / p_surp.sum(dim=1, keepdim=True).clamp_min(1e-8)
					probs = (1.0 - float(eta)) * p_unif + float(eta) * p_surp
				else:
					probs = p_unif
				# Safe fallback distribution for invalid or non-finite rows (FP16 transient overflow).
				fallback = torch.zeros_like(probs)
				fallback[:, 0] = 1.0
				safe_fallback = torch.where(any_valid[:, None], p_unif, fallback)
				row_ok = (
					any_valid
					& torch.isfinite(probs).all(dim=1)
					& (probs >= 0.0).all(dim=1)
					& (probs.sum(dim=1) > 0.0)
				)
				probs = torch.where(row_ok[:, None], probs, safe_fallback)
				probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
				chosen_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)

			d_chosen = d_grid[chosen_idx]
			d_final = torch.where(any_valid, d_chosen, torch.full_like(d_chosen, delta_min))
			t_next = torch.where(any_valid, t_cur + d_final, t_cur)

			t_slots[:, k + 1] = t_next
			delta_trans[:, k] = d_final
			valid_trans[:, k] = any_valid
			valid_state[:, k + 1] = any_valid

		return t_slots, delta_trans, valid_state, valid_trans

	def _gather_along_time(self, tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
		"""Gather tensor (B, T, ...) at indices (B, N) along dim=1."""
		B, N = indices.shape
		view_shape = (B, N) + (1,) * (tensor.ndim - 2)
		expand_shape = (B, N) + tuple(tensor.shape[2:])
		return torch.gather(tensor, 1, indices.view(*view_shape).expand(*expand_shape))

	def _needs_surprise_computation(
		self,
		*,
		eta: float,
		global_step: int | None,
		eta_override: float | None,
	) -> bool:
		"""Return True when surprise scoring is needed (eta > 0 or EMA warmup lead window)."""
		if float(eta) > 0.0:
			return True
		if eta_override is not None:
			return False
		eta_target = float(self.elastic_cfg.get("eta_target", 0.7))
		if not self.training or eta_target <= 0.0:
			return False
		if global_step is None:
			return True
		w_start = int(self.elastic_cfg.get("eta_warmup_start", 1000))
		ema_lead = int(self.elastic_cfg.get("ema_warmup_lead", 100))
		return int(global_step) >= max(0, w_start - ema_lead)

	def _encode_elastic_actions(
		self,
		*,
		level: int,
		prev_act: torch.Tensor,
		t_slots: torch.Tensor,
		delta_trans: torch.Tensor,
		valid_trans: torch.Tensor,
		L_prev: int,
	) -> torch.Tensor:
		"""Pool variable-span action slices for level >= 2 and update per-duration ring buffers."""
		jepa = self.jepas[level - 1]
		el_cfg = self._elastic_level_cfg(level)
		delta_min = el_cfg["delta_min"]
		delta_max = el_cfg["delta_max"]
		B, num_slots = t_slots.shape
		device = prev_act.device

		dt_full = torch.cat(
			[delta_trans, torch.full((B, 1), delta_min, device=device, dtype=torch.long)],
			dim=1,
		)  # (B, num_slots)
		j_offsets = torch.arange(delta_max, device=device, dtype=torch.long)  # (delta_max,)
		act_idx = t_slots[:, :, None] + j_offsets[None, None, :]  # (B, num_slots, delta_max)
		in_bounds = act_idx < L_prev
		padding_mask = (j_offsets[None, None, :] >= dt_full[:, :, None]) | (~in_bounds)
		# Ensure at least position 0 is unmasked for safe attention even on dummy/invalid slots.
		padding_mask[:, :, 0] = False
		act_idx_clamped = act_idx.clamp(max=L_prev - 1)

		act_flat_idx = act_idx_clamped.reshape(B, num_slots * delta_max)
		act_chunks = self._gather_along_time(prev_act, act_flat_idx).reshape(
			B, num_slots, delta_max, prev_act.size(-1)
		)
		act_chunks = act_chunks * (~padding_mask).to(dtype=act_chunks.dtype).unsqueeze(-1)

		latent_actions = jepa.action_encoder(
			act_chunks, padding_mask=padding_mask, delta_t=dt_full
		)
		jepa._update_latent_action_queue(
			latent_actions, valid_mask=valid_trans, delta_t=delta_trans
		)
		return jepa.action_embed(latent_actions)

	def _encode_upper_state_masked(
		self,
		*,
		level: int,
		prev_info: dict,
		t_slots: torch.Tensor,
		needed_mask: torch.Tensor | None = None,
		eval_mode: bool = False,
	) -> dict[str, torch.Tensor]:
		"""Gather boundary states at t_slots and encode strictly needed_mask == True slots."""
		jepa = self.jepas[level - 1]
		B, num_slots = t_slots.shape
		input_key = self._get_level_input_key(level)
		gathered_input = self._gather_along_time(prev_info[input_key], t_slots)
		use_proprio = self._level_uses_proprio(level)
		gathered_proprio = (
			self._gather_along_time(prev_info[f"proprio_embed_{level - 1}"], t_slots)
			if use_proprio
			else None
		)

		saved_training = jepa.encoder.training
		if eval_mode:
			jepa.encoder.eval()
		try:
			if needed_mask is not None:
				vm = needed_mask.to(device=t_slots.device, dtype=torch.bool)
				if not bool(vm.all().item()):
					n_valid = int(vm.sum().item())
					if n_valid == 0:
						dummy_info = {input_key: gathered_input[:1, :1]}
						if use_proprio and gathered_proprio is not None:
							dummy_info[jepa.encoder.proprio_key] = gathered_proprio[:1, :1]
						inner_training = jepa.encoder.training
						jepa.encoder.eval()
						try:
							enc_out = jepa.encoder.encode_info(dummy_info, key=input_key, allow_cls_token=True)
						finally:
							jepa.encoder.train(inner_training)
						return {
							f"{output_name}_{level}": (
								val.new_zeros(B, num_slots, *val.shape[1:]) + val.sum() * 0.0
							)
							for output_name, val in enc_out.items()
						}

					packed_info = {input_key: gathered_input[vm].unsqueeze(0)}
					if use_proprio and gathered_proprio is not None:
						packed_info[jepa.encoder.proprio_key] = gathered_proprio[vm].unsqueeze(0)
					if n_valid == 1 and jepa.encoder.training:
						inner_training = jepa.encoder.training
						jepa.encoder.eval()
						try:
							enc_out = jepa.encoder.encode_info(packed_info, key=input_key, allow_cls_token=True)
						finally:
							jepa.encoder.train(inner_training)
					else:
						enc_out = jepa.encoder.encode_info(packed_info, key=input_key, allow_cls_token=True)
					out: dict[str, torch.Tensor] = {}
					for output_name, val in enc_out.items():
						full = val.new_zeros(B, num_slots, *val.shape[1:])
						full[vm] = val
						out[f"{output_name}_{level}"] = full
					return out

			state_info = {input_key: gathered_input}
			if use_proprio and gathered_proprio is not None:
				state_info[jepa.encoder.proprio_key] = gathered_proprio
			enc_out = jepa.encoder.encode_info(state_info, key=input_key, allow_cls_token=True)
			return {
				f"{output_name}_{level}": val.reshape(B, num_slots, *val.shape[1:])
				for output_name, val in enc_out.items()
			}
		finally:
			if eval_mode:
				jepa.encoder.train(saved_training)

	def _compute_needed_slots_top_down(
		self,
		*,
		valid_states: dict[int, torch.Tensor],
		crop_starts: dict[int, torch.Tensor | None],
		t_slots_map: dict[int, torch.Tensor] | None = None,
	) -> dict[int, torch.Tensor]:
		"""Propagate kept crop windows top-down to identify the minimal Level-1..L slots
		that contribute to any level's loss."""
		needed_slots: dict[int, torch.Tensor] = {}
		for level in range(1, self.num_levels + 1):
			vs_l = valid_states[level]
			B, L_l = vs_l.shape
			device = vs_l.device
			starts = crop_starts.get(level)
			target_len = getattr(self.jepas[level - 1], "target_length", None)
			if starts is None or target_len is None or L_l <= int(target_len):
				needed_slots[level] = vs_l.clone()
			else:
				t_len = int(target_len)
				offsets = torch.arange(t_len, device=device, dtype=torch.long)
				idx = starts.to(device=device, dtype=torch.long)[:, None] + offsets[None, :]
				kept = torch.zeros(B, L_l, device=device, dtype=torch.bool)
				kept.scatter_(1, idx.clamp(max=L_l - 1), True)
				needed_slots[level] = kept & vs_l

		for level in range(self.num_levels, 1, -1):
			prev_vs = valid_states[level - 1]
			B, L_prev = prev_vs.shape
			device = prev_vs.device
			counts = torch.zeros(B, L_prev, device=device, dtype=torch.long)
			need_l = needed_slots[level].to(torch.long)
			if t_slots_map is not None and level in t_slots_map:
				counts.scatter_add_(1, t_slots_map[level], need_l)
			else:
				stride, window = self._level_geometry(level)
				starts = torch.arange(0, L_prev - window + 1, stride, device=device, dtype=torch.long)
				for w in range(window):
					w_idx = (starts + w)[None, :].expand(B, -1)
					counts.scatter_add_(1, w_idx, need_l)
			needed_slots[level - 1] = (needed_slots[level - 1] | (counts > 0)) & prev_vs

		return needed_slots

	def _gather_aux_probe_streams(
		self,
		source_info: dict,
		target_info: dict,
		*,
		level: int,
		t_slots: torch.Tensor,
		L_prev: int,
	) -> None:
		"""Gather auxiliary probe target streams ("*_level{level-1}") to "*_level{level}"."""
		prev_suffix = f"_level{level - 1}"
		for info_key, value in list(source_info.items()):
			if (
				info_key.startswith("action")
				or info_key.startswith("embed_")
				or info_key.startswith("pixel_embed_")
				or info_key.startswith("proprio_embed_")
				or info_key.startswith("proprio_input")
			):
				continue
			if not torch.is_tensor(value) or value.ndim < 3 or value.size(1) != L_prev:
				continue
			if info_key.endswith(prev_suffix):
				base_key = info_key[: -len(prev_suffix)]
				target_info[f"{base_key}_level{level}"] = self._gather_along_time(value, t_slots)

	def _encode_elastic_upper_level(
		self,
		level_info: dict,
		*,
		level: int,
		prev_valid_state: torch.Tensor,
		prev_valid_trans: torch.Tensor,
		prev_delta_trans: torch.Tensor | None,
		eta: float,
		tau_surp: float,
	) -> dict:
		"""Run causal slow-space surprise scoring, rectangular segment sampling,
		pointwise state encoding, and variable-span masked action pooling for level >= 2."""
		el_cfg = self._elastic_level_cfg(level)
		delta_min = el_cfg["delta_min"]
		delta_max = el_cfg["delta_max"]
		num_slots = el_cfg["num_slots"]

		prev_emb = level_info[f"embed_{level - 1}"]
		prev_act = level_info[f"action_{level - 1}"]
		L_prev = prev_emb.shape[1]

		# 1) Parameter-free causal surprise (no_grad, sliding width c_{l-1} = 3)
		u_tilde = self.compute_slow_surprise(
			level=level,
			prev_emb=prev_emb,
			prev_act=prev_act,
			prev_delta_trans=prev_delta_trans,
			prev_valid_trans=prev_valid_trans,
			prev_pixel_emb=level_info.get(f"pixel_embed_{level - 1}"),
			prev_proprio_emb=level_info.get(f"proprio_embed_{level - 1}"),
		)

		# 2) Rectangular surprise-biased segment sampling
		prev_valid_len = prev_valid_state.sum(dim=1).long()
		t_slots, delta_trans, valid_state, valid_trans = self._sample_elastic_segments(
			u_tilde=u_tilde,
			prev_valid_len=prev_valid_len,
			num_slots=num_slots,
			delta_min=delta_min,
			delta_max=delta_max,
			eta=eta,
			tau_surp=tau_surp,
		)

		# 3) Gather boundary states and run unchanged pointwise state encoder (w_l = 1)
		out = self._encode_upper_state_masked(
			level=level,
			prev_info=level_info,
			t_slots=t_slots,
			needed_mask=None,
			eval_mode=False,
		)

		# Gather auxiliary probe target streams ("*_level{level-1}") to "*_level{level}".
		self._gather_aux_probe_streams(level_info, out, level=level, t_slots=t_slots, L_prev=L_prev)

		# 4) Gather padded variable-span action slices (B, num_slots, delta_max, D_a)
		out[f"action_{level}"] = self._encode_elastic_actions(
			level=level,
			prev_act=prev_act,
			t_slots=t_slots,
			delta_trans=delta_trans,
			valid_trans=valid_trans,
			L_prev=L_prev,
		)
		out[f"valid_state_{level}"] = valid_state
		out[f"valid_trans_{level}"] = valid_trans
		out[f"delta_trans_{level}"] = delta_trans
		out[f"t_slots_{level}"] = t_slots
		out[f"surprise_{level}"] = u_tilde
		if el_cfg["duration_weighted"]:
			mean_d = 0.5 * float(delta_min + delta_max)
			out[f"trans_weight_{level}"] = delta_trans.to(dtype=torch.float32) / mean_d
		return out

	def encode_hierarchical(
		self,
		info: dict,
		sparse_level1_encode: bool = True,
		global_step: int | None = None,
		eta_override: float | None = None,
	) -> dict:
		"""Encode the level-1 sequence ("pixels_level1", "action_level1") through
		all levels and randomly crop each level's outputs to its target length."""
		level_info = self._collect_level_info(info, 1)
		self._add_level_target_aliases(level_info, 1)
		level1_working_keys = set(level_info)

		seq_len = level_info["pixels"].size(1)
		B = level_info["pixels"].size(0)
		device = level_info["pixels"].device
		valid_len = info.get("valid_len", None)
		has_var_len = valid_len is not None or self.elastic_enabled

		delta_trans_map: dict[int, torch.Tensor] = {}
		trans_weight_map: dict[int, torch.Tensor] = {}
		t_slots_map: dict[int, torch.Tensor] = {}
		surprise_map: dict[int, torch.Tensor] = {}

		eta = float(eta_override) if eta_override is not None else self.current_eta(global_step)
		tau_surp = float(self.elastic_cfg.get("tau_surp", 0.5))

		if has_var_len:
			if valid_len is None:
				valid_len_t = torch.full((B,), seq_len, device=device, dtype=torch.long)
			else:
				valid_len_t = torch.as_tensor(valid_len, device=device, dtype=torch.long).view(B)
			valid_states = {
				1: torch.arange(seq_len, device=device)[None, :] < valid_len_t[:, None]
			}
			valid_trans = {1: valid_states[1][:, :-1] & valid_states[1][:, 1:]}
			crop_starts: dict[int, torch.Tensor | None] = {}

			if self.elastic_enabled and sparse_level1_encode:
				# Two-pass sparse-grad ViT:
				# 1) Encode action_1 once (cheap, ViT-free).
				self._encode_level1_actions(level_info)
				need_surprise = self._needs_surprise_computation(
					eta=eta,
					global_step=global_step,
					eta_override=eta_override,
				)

				# 2) Sample segment boundaries t_slots[2..L] (either via no_grad Pass-1
				#    surprise or zero-ViT uniform sampling when eta == 0).
				pass1_info: dict = {}
				if need_surprise:
					with torch.no_grad():
						pass1_info = {"pixels": level_info["pixels"]}
						if "proprio" in level_info:
							pass1_info["proprio"] = level_info["proprio"]
						self._encode_level1(
							pass1_info,
							"pixels",
							range(seq_len),
							valid_mask=valid_states[1],
							encode_actions=False,
							eval_mode=True,
						)

				for level in range(2, self.num_levels + 1):
					el_cfg = self._elastic_level_cfg(level)
					delta_min = el_cfg["delta_min"]
					delta_max = el_cfg["delta_max"]
					num_slots = el_cfg["num_slots"]
					prev_vs = valid_states[level - 1]
					L_prev = prev_vs.size(1)
					prev_act = level_info[f"action_{level - 1}"]

					if need_surprise:
						u_tilde = self.compute_slow_surprise(
							level=level,
							prev_emb=pass1_info[f"embed_{level - 1}"],
							prev_act=prev_act.detach(),
							prev_delta_trans=delta_trans_map.get(level - 1),
							prev_valid_trans=valid_trans[level - 1],
							prev_pixel_emb=pass1_info.get(f"pixel_embed_{level - 1}"),
							prev_proprio_emb=pass1_info.get(f"proprio_embed_{level - 1}"),
						)
						sample_eta = eta
					else:
						u_tilde = prev_act.new_zeros(B, L_prev, dtype=torch.float32)
						sample_eta = 0.0

					t_slots, delta_trans, valid_state, valid_trans_l = self._sample_elastic_segments(
						u_tilde=u_tilde,
						prev_valid_len=prev_vs.sum(dim=1).long(),
						num_slots=num_slots,
						delta_min=delta_min,
						delta_max=delta_max,
						eta=sample_eta,
						tau_surp=tau_surp,
					)
					level_info[f"action_{level}"] = self._encode_elastic_actions(
						level=level,
						prev_act=prev_act,
						t_slots=t_slots,
						delta_trans=delta_trans,
						valid_trans=valid_trans_l,
						L_prev=L_prev,
					)

					if need_surprise and level < self.num_levels:
						with torch.no_grad():
							p1_upper = self._encode_upper_state_masked(
								level=level,
								prev_info=pass1_info,
								t_slots=t_slots,
								needed_mask=valid_state,
								eval_mode=True,
							)
							pass1_info.update(p1_upper)

					valid_states[level] = valid_state
					valid_trans[level] = valid_trans_l
					delta_trans_map[level] = delta_trans
					t_slots_map[level] = t_slots
					surprise_map[level] = u_tilde
					if el_cfg["duration_weighted"]:
						mean_d = 0.5 * float(delta_min + delta_max)
						trans_weight_map[level] = delta_trans.to(dtype=torch.float32) / mean_d

				# 3) Pre-draw valid-bounded crop starts and trace needed slots top-down.
				for level in range(1, self.num_levels + 1):
					target_len = getattr(self.jepas[level - 1], "target_length", None)
					vs_l = valid_states[level]
					if target_len is None or vs_l.size(1) <= int(target_len):
						crop_starts[level] = None
					else:
						crop_starts[level] = self._draw_valid_bounded_crop_starts(vs_l, int(target_len))

				needed_slots = self._compute_needed_slots_top_down(
					valid_states=valid_states,
					crop_starts=crop_starts,
					t_slots_map=t_slots_map,
				)

				# 4) Pass-2 differentiable state encoding strictly on kept frames/slots.
				self._encode_level1(
					level_info,
					"pixels",
					range(seq_len),
					valid_mask=needed_slots[1],
					encode_actions=False,
					eval_mode=False,
				)
				for level in range(2, self.num_levels + 1):
					t_slots = t_slots_map[level]
					L_prev = valid_states[level - 1].size(1)
					upper_enc = self._encode_upper_state_masked(
						level=level,
						prev_info=level_info,
						t_slots=t_slots,
						needed_mask=needed_slots[level],
						eval_mode=False,
					)
					level_info.update(upper_enc)
					self._gather_aux_probe_streams(
						level_info, level_info, level=level, t_slots=t_slots, L_prev=L_prev
					)
			elif not self.elastic_enabled and sparse_level1_encode:
				# Arm 1b: pre-compute fixed-stride validity & crop starts so ViT encodes only kept frames.
				for level in range(2, self.num_levels + 1):
					stride, window = self._level_geometry(level)
					prev_vs = valid_states[level - 1]
					prev_len = prev_vs.size(1)
					starts = torch.arange(0, prev_len - window + 1, stride, device=device)
					prev_vlen = prev_vs.sum(dim=1)
					vs_l = (starts[None, :] + window - 1) < prev_vlen[:, None]
					vt_l = vs_l[:, :-1] & vs_l[:, 1:]
					valid_states[level] = vs_l
					valid_trans[level] = vt_l

				for level in range(1, self.num_levels + 1):
					target_len = getattr(self.jepas[level - 1], "target_length", None)
					vs_l = valid_states[level]
					if target_len is None or vs_l.size(1) <= int(target_len):
						crop_starts[level] = None
					else:
						crop_starts[level] = self._draw_valid_bounded_crop_starts(vs_l, int(target_len))

				needed_slots = self._compute_needed_slots_top_down(
					valid_states=valid_states,
					crop_starts=crop_starts,
					t_slots_map=None,
				)
				self._encode_level1(
					level_info,
					"pixels",
					range(seq_len),
					valid_mask=needed_slots[1],
					encode_actions=True,
					eval_mode=False,
				)
				for level in range(2, self.num_levels + 1):
					jepa = self.jepas[level - 1]
					level_info["action"] = level_info[f"action_{level - 1}"]
					if self._level_uses_proprio(level):
						level_info[jepa.encoder.proprio_key] = level_info[f"proprio_embed_{level - 1}"]
					level_info["action_valid_mask"] = valid_trans[level]
					level_out = jepa.encode(
						level_info,
						key=self._get_level_input_key(level),
						chunk_temporal_inputs=True,
					)
					self._store_chunked_state_outputs(level_info, level_out, level)
					for output_name in ("embed", "pixel_embed", "proprio_embed"):
						if f"{output_name}_0" in level_out:
							level_info[f"{output_name}_{level}"] = level_out[f"{output_name}_0"]
					level_info[f"action_{level}"] = level_out["action_0"]
			else:
				# Dense single-pass fallback (sparse_level1_encode=False)
				self._encode_level1(
					level_info,
					"pixels",
					range(seq_len),
					valid_mask=valid_states.get(1),
				)
				for level in range(2, self.num_levels + 1):
					jepa = self.jepas[level - 1]
					if self.elastic_enabled and getattr(jepa, "elastic_enabled", False):
						el_out = self._encode_elastic_upper_level(
							level_info,
							level=level,
							prev_valid_state=valid_states[level - 1],
							prev_valid_trans=valid_trans[level - 1],
							prev_delta_trans=delta_trans_map.get(level - 1),
							eta=eta,
							tau_surp=tau_surp,
						)
						for k, v in el_out.items():
							if k == f"valid_state_{level}":
								valid_states[level] = v
							elif k == f"valid_trans_{level}":
								valid_trans[level] = v
							elif k == f"delta_trans_{level}":
								delta_trans_map[level] = v
							elif k == f"trans_weight_{level}":
								trans_weight_map[level] = v
							elif k == f"t_slots_{level}":
								t_slots_map[level] = v
							elif k == f"surprise_{level}":
								surprise_map[level] = v
							else:
								level_info[k] = v
						continue

					level_info["action"] = level_info[f"action_{level - 1}"]
					if self._level_uses_proprio(level):
						level_info[jepa.encoder.proprio_key] = level_info[f"proprio_embed_{level - 1}"]

					stride, window = self._level_geometry(level)
					prev_vs = valid_states[level - 1]
					prev_len = prev_vs.size(1)
					starts = torch.arange(0, prev_len - window + 1, stride, device=device)
					prev_vlen = prev_vs.sum(dim=1)
					vs_l = (starts[None, :] + window - 1) < prev_vlen[:, None]
					vt_l = vs_l[:, :-1] & vs_l[:, 1:]
					valid_states[level] = vs_l
					valid_trans[level] = vt_l
					level_info["action_valid_mask"] = vt_l

					level_out = jepa.encode(
						level_info,
						key=self._get_level_input_key(level),
						chunk_temporal_inputs=True,
					)
					self._store_chunked_state_outputs(level_info, level_out, level)
					for output_name in ("embed", "pixel_embed", "proprio_embed"):
						if f"{output_name}_0" in level_out:
							level_info[f"{output_name}_{level}"] = level_out[f"{output_name}_0"]
					level_info[f"action_{level}"] = level_out["action_0"]
		else:
			valid_states = {}
			valid_trans = {}
			if sparse_level1_encode:
				crop_starts, frame_indices = self._draw_crops_and_level1_frames(
					seq_len, self.num_levels, device
				)
			else:
				crop_starts, frame_indices = {}, range(seq_len)
			self._encode_level1(
				level_info,
				"pixels",
				frame_indices,
				valid_mask=None,
			)
			for level in range(2, self.num_levels + 1):
				jepa = self.jepas[level - 1]
				level_info["action"] = level_info[f"action_{level - 1}"]
				if self._level_uses_proprio(level):
					level_info[jepa.encoder.proprio_key] = level_info[f"proprio_embed_{level - 1}"]
				level_info.pop("action_valid_mask", None)

				level_out = jepa.encode(
					level_info,
					key=self._get_level_input_key(level),
					chunk_temporal_inputs=True,
				)
				self._store_chunked_state_outputs(level_info, level_out, level)
				for output_name in ("embed", "pixel_embed", "proprio_embed"):
					if f"{output_name}_0" in level_out:
						level_info[f"{output_name}_{level}"] = level_out[f"{output_name}_0"]
				level_info[f"action_{level}"] = level_out["action_0"]

		output = dict(info)
		output.update(
			{
				output_key: value
				for output_key, value in level_info.items()
				if output_key not in level1_working_keys
				and output_key not in ("proprio_input", "action_valid_mask")
			}
		)
		if has_var_len:
			for level in range(1, self.num_levels + 1):
				output[f"valid_state_{level}"] = valid_states[level]
				output[f"valid_trans_{level}"] = valid_trans[level]
				if level in delta_trans_map:
					output[f"delta_trans_{level}"] = delta_trans_map[level]
				if level in trans_weight_map:
					output[f"trans_weight_{level}"] = trans_weight_map[level]
				if level in t_slots_map:
					output[f"t_slots_{level}"] = t_slots_map[level]
				if level in surprise_map:
					output[f"surprise_{level}"] = surprise_map[level]

		for level in range(1, self.num_levels + 1):
			target_len = getattr(self.jepas[level - 1], "target_length", None)
			if target_len is None:
				continue
			extra_keys = level1_working_keys if level == 1 else None
			if has_var_len:
				self._valid_bounded_crop_level_outputs(
					output,
					level=level,
					target_len=target_len,
					valid_state=output[f"valid_state_{level}"],
					extra_keys=extra_keys,
					starts=crop_starts.get(level),
				)
			else:
				self._random_crop_level_outputs(
					output,
					level=level,
					target_len=target_len,
					extra_keys=extra_keys,
					start=crop_starts.get(level),
				)

		return output
