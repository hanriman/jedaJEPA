import torch
from loguru import logger as logging
from torch.nn import functional as F

from loss import masked_mse_loss, rankme_effective_rank


def _should_log_erank(module, stage: str) -> bool:
    """Throttle SVD effective-rank computation during fit to log steps."""
    if stage != "fit":
        return True
    trainer = getattr(module, "_trainer", None)
    if trainer is None:
        return True
    step = int(getattr(trainer, "global_step", 0))
    log_every = max(1, int(getattr(trainer, "log_every_n_steps", 50)))
    if step == 0 or (step + 1) % log_every == 0:
        return True
    try:
        num_batches = trainer.num_training_batches
        batch_idx = trainer.fit_loop.batch_idx
        if isinstance(num_batches, int) and num_batches > 0 and batch_idx + 1 >= num_batches:
            return True
    except Exception:
        pass
    return False


def _compute_level_erank_min(
    emb: torch.Tensor,
    valid_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute min over timesteps of uncentered RankMe effective rank."""
    T = emb.size(1)
    eranks = []
    for t in range(T):
        z_t = emb[:, t]
        if valid_state is not None:
            m_t = valid_state[:, t].bool()
            if not m_t.any():
                continue
            z_t = z_t[m_t]
        eranks.append(rankme_effective_rank(z_t, center=False))
    if not eranks:
        return emb.new_tensor(0.0, dtype=torch.float32)
    return torch.stack(eranks).min()


def _is_fp16_mixed_fit(module, stage: str, cfg) -> bool:
    if stage != "fit":
        return False
    trainer = getattr(module, "_trainer", None)
    precision = getattr(trainer, "precision", None) if trainer is not None else None
    if precision is None and cfg is not None and "trainer" in cfg:
        precision = cfg.trainer.get("precision", "")
    prec_str = str(precision or "").lower()
    return ("16" in prec_str) and ("bf16" not in prec_str)


def _infer_max_level1_frames(cfg) -> int:
    dataset_cfg = cfg.get("data", {}).get("dataset", {}) if hasattr(cfg, "get") else {}
    explicit = dataset_cfg.get("max_level1_frames", None) if hasattr(dataset_cfg, "get") else None
    if explicit is not None:
        return int(explicit)
    num_levels = int(cfg.num_levels)
    req = int(cfg[f"level{num_levels}"].wm.history_size) + int(
        cfg[f"level{num_levels}"].wm.get("rollout_n", 1)
    )
    for lvl in range(num_levels, 1, -1):
        lvl_cfg = cfg[f"level{lvl}"]
        stride = int(lvl_cfg.get("stride", 2))
        window = int(lvl_cfg.get("window_size", 1))
        req = (req - 1) * stride + window
    return req


def _loss_components(loss_cfg):
    components = {name: loss_cfg[name] for name in ("embed", "pixel", "proprio") if name in loss_cfg}
    return components or {"embed": loss_cfg}


def _loss_term_enabled(component_cfg, name):
    if name == "pred" and name not in component_cfg:
        return True
    if name not in component_cfg:
        return False
    return bool(component_cfg[name].get("enabled", False))


def _loss_term_weight(component_cfg, name):
    if name == "pred" and name not in component_cfg:
        return 1.0
    return float(component_cfg[name].get("weight", 1.0))


def _component_key(component, level):
    if component == "embed":
        return f"embed_{level}"
    return f"{component}_embed_{level}"


def _component_loss_key(loss_name, component, level_suffix):
    if component == "embed":
        return f"{loss_name}_loss{level_suffix}"
    return f"{loss_name}_loss_{component}{level_suffix}"


def _sigreg_module_name(component, level):
    if component == "embed":
        return f"sigreg_level{level}"
    return f"sigreg_{component}_level{level}"


def _pred_component(pred, output, level, component):
    # Fusion-level predictions are [pixel | proprio] along the channel dim (2 for patch
    # tokens, last otherwise).
    if component == "embed":
        return pred
    pixel_embed = output[f"pixel_embed_{level}"]
    dim = 2 if pixel_embed.ndim >= 5 else -1
    pixel_size = pixel_embed.size(dim)
    if component == "pixel":
        return pred.narrow(dim, 0, pixel_size)
    return pred.narrow(dim, pixel_size, pred.size(dim) - pixel_size)


def hjepa_forward(
    self,
    batch,
    stage,
    cfg,
    *,
    normalize_batch,
    sparse_level1_encode: bool = True,
):
    """Encode HJEPA inputs, predict next states, and compute per-level losses."""
    normalize_batch(batch)

    trainer = getattr(self, "_trainer", None)
    global_step = (
        int(getattr(trainer, "global_step", 0))
        if trainer is not None
        else getattr(self, "global_step", None)
    )
    if getattr(self.model, "elastic_enabled", False):
        output = self.model.encode_hierarchical(
            batch,
            sparse_level1_encode=sparse_level1_encode,
            global_step=global_step,
            eta_override=None if stage == "fit" else 0.0,
        )
    else:
        output = self.model.encode_hierarchical(
            batch,
            sparse_level1_encode=sparse_level1_encode,
        )
    log_erank = _should_log_erank(self, stage)
    allow_fp16_nonfinite = _is_fp16_mixed_fit(self, stage, cfg)
    has_nonfinite = False

    total_loss = None
    for level in range(1, int(cfg.num_levels) + 1):
        level_suffix = f"_level{level}"
        level_cfg = cfg[f"level{level}"]
        history_size = int(level_cfg.wm.history_size)
        rollout_n = int(level_cfg.wm.get("rollout_n", 1))
        rollout_loss_weight = float(level_cfg.wm.get("rollout_loss_weight", 1.0))
        jepa = self.model.get_level(level)
        emb = output[f"embed_{level}"]
        act_emb = output[f"action_{level}"]
        valid_state = output.get(f"valid_state_{level}", None)
        valid_trans = output.get(f"valid_trans_{level}", None)
        trans_weight = output.get(f"trans_weight_{level}", None)
        delta_trans = output.get(f"delta_trans_{level}", None)

        nsteps = level_cfg.wm.get("nsteps", None)
        if nsteps is not None:
            pred_passes = jepa.parallel_unroll(emb, act_emb, int(nsteps))
            pred_emb = pred_passes.mean(dim=0)[:, 1:]
            tgt_emb = emb[:, 1:]
            tf_mask = valid_trans
            tf_weights = trans_weight
        elif rollout_n == 1:
            dt_in = None if delta_trans is None else delta_trans[:, :history_size]
            tf_mask = None if valid_trans is None else valid_trans[:, :history_size]
            tf_weights = None if trans_weight is None else trans_weight[:, :history_size]
            teacher_pred = (
                jepa.predict(
                    emb[:, :history_size],
                    act_emb[:, :history_size],
                    delta_t=dt_in,
                    valid_mask=tf_mask,
                )
                if dt_in is not None
                else jepa.predict(
                    emb[:, :history_size],
                    act_emb[:, :history_size],
                    valid_mask=tf_mask,
                )
            )
            pred_emb = teacher_pred
            tgt_emb = emb[:, 1 : history_size + 1]
        else:
            dt_in = None if delta_trans is None else delta_trans[:, :history_size]
            tf_mask = None if valid_trans is None else valid_trans[:, :history_size]
            tf_weights = None if trans_weight is None else trans_weight[:, :history_size]
            teacher_pred = (
                jepa.predict(
                    emb[:, :history_size],
                    act_emb[:, :history_size],
                    delta_t=dt_in,
                    valid_mask=tf_mask,
                )
                if dt_in is not None
                else jepa.predict(
                    emb[:, :history_size],
                    act_emb[:, :history_size],
                    valid_mask=tf_mask,
                )
            )
            rollout = emb[:, :history_size]
            for step in range(rollout_n):
                dt_step = None if delta_trans is None else delta_trans[:, step : step + history_size]
                step_mask = None if valid_trans is None else valid_trans[:, step : step + history_size]
                pred_step = (
                    jepa.predict(
                        rollout[:, -history_size:],
                        act_emb[:, step : step + history_size],
                        delta_t=dt_step,
                        valid_mask=step_mask,
                    )[:, -1:]
                    if dt_step is not None
                    else jepa.predict(
                        rollout[:, -history_size:],
                        act_emb[:, step : step + history_size],
                        valid_mask=step_mask,
                    )[:, -1:]
                )
                rollout = torch.cat([rollout, pred_step], dim=1)
            pred_emb = rollout[:, history_size:]
            tgt_emb = emb[:, history_size : history_size + rollout_n]

        rollout_mask = (
            None
            if valid_trans is None
            else (
                tf_mask
                if rollout_n == 1
                else valid_trans[:, history_size - 1 : history_size - 1 + rollout_n]
            )
        )
        rollout_weights = (
            None
            if trans_weight is None
            else (
                tf_weights
                if rollout_n == 1
                else trans_weight[:, history_size - 1 : history_size - 1 + rollout_n]
            )
        )

        with torch.no_grad():
            if rollout_mask is None:
                output[f"mse_loss{level_suffix}"] = F.mse_loss(pred_emb, tgt_emb)
                output[f"l1_loss{level_suffix}"] = F.smooth_l1_loss(pred_emb, tgt_emb)
                stat_tgt = tgt_emb
            else:
                output[f"mse_loss{level_suffix}"] = masked_mse_loss(pred_emb, tgt_emb, rollout_mask)
                if rollout_mask.any():
                    output[f"l1_loss{level_suffix}"] = F.smooth_l1_loss(
                        pred_emb[rollout_mask], tgt_emb[rollout_mask]
                    )
                    stat_tgt = tgt_emb[rollout_mask]
                else:
                    output[f"l1_loss{level_suffix}"] = tgt_emb.new_tensor(0.0)
                    stat_tgt = None

            if stat_tgt is not None and stat_tgt.numel() > 0:
                output[f"dim_mean_loss{level_suffix}"] = stat_tgt.mean()
                output[f"dim_std_loss{level_suffix}"] = (
                    stat_tgt.std() if stat_tgt.numel() > 1 else tgt_emb.new_tensor(0.0)
                )
                output[f"dim_min_loss{level_suffix}"] = stat_tgt.min()
                output[f"dim_max_loss{level_suffix}"] = stat_tgt.max()
            else:
                zero = tgt_emb.new_tensor(0.0)
                output[f"dim_mean_loss{level_suffix}"] = zero
                output[f"dim_std_loss{level_suffix}"] = zero
                output[f"dim_min_loss{level_suffix}"] = zero
                output[f"dim_max_loss{level_suffix}"] = zero
            if log_erank:
                output[f"erank_min{level_suffix}"] = _compute_level_erank_min(
                    emb, valid_state
                )

        level_loss = None
        for component, component_cfg in _loss_components(level_cfg.loss).items():
            component_emb = output[_component_key(component, level)]
            component_loss = None
            tgt_component = (
                component_emb.detach() if level_cfg.wm.get("detach_pred_target") else component_emb
            )

            if _loss_term_enabled(component_cfg, "pred") and nsteps is not None:
                # Position 0 is the re-injected ground truth: score frames 1..T only, as teacher forcing.
                pred_component = _pred_component(pred_passes, output, level, component)[:, :, 1:]
                tgt_expanded = tgt_component[:, 1:].unsqueeze(0).expand_as(pred_component)
                if tf_mask is None and tf_weights is None:
                    pred_loss = F.mse_loss(pred_component, tgt_expanded)
                else:
                    n_p = pred_component.size(0)
                    pred_loss = masked_mse_loss(
                        pred_component.flatten(0, 1),
                        tgt_expanded.flatten(0, 1),
                        None if tf_mask is None else tf_mask.unsqueeze(0).expand(n_p, -1, -1).flatten(0, 1),
                        None if tf_weights is None else tf_weights.unsqueeze(0).expand(n_p, -1, -1).flatten(0, 1),
                    )
                output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss
            elif _loss_term_enabled(component_cfg, "pred"):
                teacher_forcing_loss = masked_mse_loss(
                    _pred_component(teacher_pred, output, level, component),
                    tgt_component[:, 1 : history_size + 1],
                    valid_mask=tf_mask,
                    weights=tf_weights,
                )
                output[_component_loss_key("teacher_forcing", component, level_suffix)] = (
                    teacher_forcing_loss
                )
                if rollout_n == 1:
                    pred_loss = teacher_forcing_loss
                else:
                    rollout_loss = masked_mse_loss(
                        _pred_component(pred_emb, output, level, component),
                        tgt_component[:, history_size : history_size + rollout_n],
                        valid_mask=rollout_mask,
                        weights=rollout_weights,
                    )
                    output[_component_loss_key("rollout", component, level_suffix)] = rollout_loss
                    if history_size > 1:
                        pred_loss = teacher_forcing_loss + rollout_loss_weight * rollout_loss
                    else:
                        pred_loss = rollout_loss_weight * rollout_loss
                output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss

            if _loss_term_enabled(component_cfg, "sigreg"):
                sigreg = getattr(self, _sigreg_module_name(component, level))
                sigreg_mask = None if valid_state is None else valid_state.transpose(0, 1)
                sigreg_loss = sigreg(
                    component_emb.flatten(2).transpose(0, 1),
                    valid_mask=sigreg_mask,
                )
                output[_component_loss_key("sigreg", component, level_suffix)] = sigreg_loss
                weighted_sigreg_loss = _loss_term_weight(component_cfg, "sigreg") * sigreg_loss
                component_loss = (
                    weighted_sigreg_loss
                    if component_loss is None
                    else component_loss + weighted_sigreg_loss
                )

            if component_loss is None:
                continue
            output[f"{component}_loss{level_suffix}"] = component_loss
            level_loss = component_loss if level_loss is None else level_loss + component_loss

        action_sigreg_coeff = float(level_cfg.get("action_sigreg_coeff", 0.0))
        if action_sigreg_coeff > 0:
            action_sigreg_loss = getattr(self, _sigreg_module_name("action", level))(
                act_emb[:, : emb.size(1) - 1].transpose(0, 1)
            )
            output[_component_loss_key("sigreg", "action", level_suffix)] = action_sigreg_loss
            level_loss = level_loss + action_sigreg_coeff * action_sigreg_loss

        idm_coeff = float(level_cfg.get("idm_coeff", 0.0))
        if idm_coeff > 0:
            idm_loss = jepa.idm_loss_fn(emb, act_emb)
            output[f"idm_loss{level_suffix}"] = idm_loss
            level_loss = level_loss + idm_coeff * idm_loss

        if level_loss is None:
            continue
        output[f"loss{level_suffix}"] = level_loss
        if not torch.isfinite(level_loss):
            has_nonfinite = True
            if not allow_fp16_nonfinite:
                raise ValueError(f"Non-finite loss encountered at level {level}!")
        total_loss = level_loss if total_loss is None else total_loss + level_loss

    if has_nonfinite or (total_loss is not None and not torch.isfinite(total_loss)):
        streak = int(getattr(self, "_nonfinite_streak", 0)) + 1
        self._nonfinite_streak = streak
        if not allow_fp16_nonfinite or streak >= 5:
            raise ValueError(
                f"Non-finite loss encountered (consecutive streak={streak})!"
            )
        logging.warning(
            f"Transient non-finite loss under 16-mixed fit (streak={streak}/5); "
            "deferring to GradScaler backoff."
        )
    else:
        self._nonfinite_streak = 0

    output["loss"] = total_loss

    metrics_dict = {
        f"{stage}/{k}": v.detach()
        for k, v in output.items()
        if ("loss" in k or k.startswith("erank_min")) and torch.is_tensor(v)
    }
    self.log_dict(metrics_dict, on_step=True, sync_dist=(stage != "fit"))

    return output


def create_world_model(cfg):
    from loss import InverseDynamicsLoss, InverseDynamicsModel, SIGReg
    from models.encoders.build_encoder import build_encoder
    from models.encoders.seq_encoder import SequenceEncoder, SequenceMLPEncoder
    from models.hjepa import HJEPA
    from models.jepa import FusionEncoder, JEPA, ProjectedEncoder, ProjectedPredictor
    from models.module import Embedder, build_projector
    from models.predictors.predictors import ARPredictor, CausalTransformerPredictor

    from omegaconf import OmegaConf

    elastic_raw = cfg.get("elastic", None) if hasattr(cfg, "get") else getattr(cfg, "elastic", None)
    if elastic_raw is not None:
        elastic_cfg = (
            OmegaConf.to_container(elastic_raw, resolve=True)
            if OmegaConf.is_config(elastic_raw)
            else dict(elastic_raw)
        )
    else:
        elastic_cfg = {}
    elastic_enabled = bool(elastic_cfg.get("enabled", False))

    jepas = []
    embed_dims = {}
    pixel_embed_dims = {}
    proprio_embed_dims = {}
    max_level1_frames = _infer_max_level1_frames(cfg)

    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        target_length = int(level_cfg.wm.history_size) + int(level_cfg.wm.get("rollout_n", 1))
        lvl_delta_min = None
        lvl_delta_max = None
        if elastic_enabled and level >= 2:
            per_lvl = (elastic_cfg.get("levels") or {}).get(f"level{level}") or {}
            lvl_delta_min = int(per_lvl.get("delta_min", elastic_cfg.get("delta_min", 2)))
            default_dmax = 4 if level == 2 else 3
            lvl_delta_max = int(per_lvl.get("delta_max", elastic_cfg.get("delta_max", default_dmax)))
        encoder_cfg = dict(level_cfg.encoder)
        encoder_projector_cfg = encoder_cfg.pop("projector")

        if level_cfg.wm.get("use_proprio", False):
            pixel_spec = encoder_cfg.pop("pixel_encoder")
            proprio_spec = encoder_cfg.pop("proprio_encoder")

            pixel_base_encoder, hidden_dim = build_encoder(
                dict(pixel_spec["encoder"]),
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
                max_level1_frames=max_level1_frames,
            )
            pixel_output_dim = int(pixel_spec["projector"].get("output_dim", hidden_dim))
            pixel_encoder = ProjectedEncoder(
                pixel_base_encoder,
                build_projector(
                    pixel_spec["projector"],
                    input_dim=hidden_dim,
                    output_dim=pixel_output_dim,
                ),
            )

            proprio_encoder_cfg = dict(proprio_spec["encoder"])
            proprio_encoder_cfg.setdefault("input_dim", int(level_cfg.wm.proprio_dim))
            proprio_encoder_cfg.setdefault("output_dim", int(level_cfg.wm.proprio_emb_dim))
            proprio_base_encoder, proprio_hidden_dim = build_encoder(
                proprio_encoder_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            proprio_output_dim = int(
                proprio_spec["projector"].get("output_dim", proprio_encoder_cfg["output_dim"])
            )
            proprio_encoder = ProjectedEncoder(
                proprio_base_encoder,
                build_projector(
                    proprio_spec["projector"],
                    input_dim=proprio_hidden_dim,
                    output_dim=proprio_output_dim,
                ),
            )

            hidden_dim = int(hidden_dim)
            embed_dim = int(level_cfg.wm.get("embed_dim", hidden_dim))
            pixel_embed_dims[level] = pixel_output_dim
            proprio_embed_dims[level] = proprio_output_dim
            encoder = FusionEncoder(
                pixel_encoder=pixel_encoder,
                proprio_encoder=proprio_encoder,
                projector=build_projector(
                    encoder_projector_cfg,
                    input_dim=pixel_output_dim + proprio_output_dim,
                    output_dim=embed_dim,
                ),
                proprio_key="proprio" if level == 1 else "proprio_input",
            )
        else:
            base_encoder, hidden_dim = build_encoder(
                encoder_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
                max_level1_frames=max_level1_frames,
            )
            embed_dim = int(level_cfg.wm.get("embed_dim", hidden_dim))
            encoder = ProjectedEncoder(
                base_encoder,
                build_projector(
                    encoder_projector_cfg,
                    input_dim=hidden_dim,
                    output_dim=embed_dim,
                ),
            )
        embed_dims[level] = embed_dim

        predictor_cfg = dict(level_cfg.predictor)
        if predictor_cfg.pop("type", None) == "causal_transformer":
            predictor = CausalTransformerPredictor(input_dim=embed_dim, **predictor_cfg)
        else:
            predictor_projector_cfg = predictor_cfg.pop("projector")
            predictor = ProjectedPredictor(
                ARPredictor(
                    num_frames=level_cfg.wm.history_size,
                    input_dim=embed_dim,
                    output_dim=hidden_dim,
                    delta_min=lvl_delta_min,
                    delta_max=lvl_delta_max,
                    **predictor_cfg,
                ),
                build_projector(
                    predictor_projector_cfg,
                    input_dim=hidden_dim,
                    output_dim=embed_dim,
                ),
            )

        action_encoder = None
        queue_size = 0
        if "action_encoder" in level_cfg:
            action_encoder_kwargs = dict(level_cfg.action_encoder)
            queue_size = int(action_encoder_kwargs.pop("queue_size", 0))
            if action_encoder_kwargs.pop("type", "sequence") == "mlp":
                action_encoder = SequenceMLPEncoder(
                    temporal_stride=int(level_cfg.get("stride", 1)), **action_encoder_kwargs
                )
            else:
                if lvl_delta_min is not None and lvl_delta_max is not None:
                    action_encoder_kwargs["delta_min"] = lvl_delta_min
                    action_encoder_kwargs["delta_max"] = lvl_delta_max
                    action_encoder_kwargs["max_chunk"] = max(
                        int(action_encoder_kwargs.get("max_chunk", lvl_delta_max)),
                        lvl_delta_max,
                    )
                action_encoder = SequenceEncoder(**action_encoder_kwargs)

        action_embed_kwargs = dict(level_cfg.get("action_embed", {}))
        if action_embed_kwargs.pop("type", None) == "identity":
            action_embed = torch.nn.Identity()
        else:
            if level == 1:
                action_embed_kwargs["input_dim"] = (
                    cfg.data.dataset.level1.frameskip * cfg.level1.wm.action_dim
                )
            action_embed_kwargs["emb_dim"] = embed_dim
            action_embed = Embedder(**action_embed_kwargs)

        jepa = JEPA(
            encoder=encoder,
            predictor=predictor,
            action_embed=action_embed,
            action_encoder=action_encoder,
            level=level,
            action_queue_size=queue_size,
            temporal_stride=int(level_cfg.get("stride", 1)),
            temporal_window_size=int(level_cfg.get("window_size", 1)),
            target_length=target_length,
            delta_min=lvl_delta_min,
            delta_max=lvl_delta_max,
        )

        if float(level_cfg.get("idm_coeff", 0.0)) > 0:
            jepa.idm_loss_fn = InverseDynamicsLoss(
                InverseDynamicsModel(
                    state_dim=embed_dim,
                    hidden_dim=int(level_cfg.idm.hidden_dim),
                    action_dim=int(level_cfg.predictor.action_dim),
                )
            )

        jepas.append(jepa)

    world_model = HJEPA(jepas=jepas, elastic_cfg=elastic_cfg)
    world_model.embed_dims = embed_dims
    world_model.pixel_embed_dims = pixel_embed_dims
    world_model.proprio_embed_dims = proprio_embed_dims

    losses = {}
    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        for component, component_cfg in _loss_components(level_cfg.loss).items():
            if not _loss_term_enabled(component_cfg, "sigreg"):
                continue
            sigreg_cfg = component_cfg.sigreg
            sigreg_kwargs = {
                k: v for k, v in sigreg_cfg.items() if k not in {"enabled", "weight"}
            }
            losses[_sigreg_module_name(component, level)] = SIGReg(**sigreg_kwargs)
        if float(level_cfg.get("action_sigreg_coeff", 0.0)) > 0:
            losses[_sigreg_module_name("action", level)] = SIGReg()

    return world_model, losses
