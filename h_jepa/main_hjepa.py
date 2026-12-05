import os

os.environ['MUJOCO_GL'] = 'egl'

from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
import uuid

import hydra
import lightning as pl
from lightning.pytorch.strategies import DDPStrategy
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from loguru import logger as logging
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from hjepa_utils import create_world_model, hjepa_forward
from surprise_calibration import SurpriseCalibrationCallback
from utils import (
    ModelObjectCallBack,
    DebugArtifactCleanupCallback,
    PlanningEvalCallback,
    ResumeCheckpoint,
)
from final_probing_decoding_eval import FinalProbingDecodingEvalCallback
from data import (
    Compose,
    build_normalizer_artifact,
    build_hdf5_dataset,
    get_column_normalizer,
    save_normalizer_artifact,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _is_rank_zero() -> bool:
    for var in ("RANK", "SLURM_PROCID", "LOCAL_RANK"):
        val = os.environ.get(var)
        if val is not None:
            try:
                return int(val) == 0
            except ValueError:
                pass
    return True


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def detect_runtime_precision(requested_precision, accelerator: str = "gpu") -> str:
    """Auto-adapt precision across Ampere+ (bf16-mixed), Turing/Pascal (16-mixed), and CPU (32-true)."""
    req = str(requested_precision or "auto").strip().lower()
    if str(accelerator).lower() == "cpu" or not torch.cuda.is_available():
        if req in ("auto", "bf16", "bf16-mixed", "16", "16-mixed"):
            return "32-true"
        return str(requested_precision)

    native_bf16 = (
        torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported(including_emulation=False)
    )
    if req == "auto":
        return "bf16-mixed" if native_bf16 else "16-mixed"
    if req in ("bf16", "bf16-mixed") and not native_bf16:
        logging.warning(
            f"GPU does not support native bf16; adapting precision '{requested_precision}' -> '16-mixed'."
        )
        return "16-mixed"
    return str(requested_precision)


def _resolve_device_count(devices, accelerator: str) -> int:
    if str(accelerator).lower() == "cpu" or not torch.cuda.is_available():
        return 1 if devices in ("auto", None) else max(1, int(devices) if isinstance(devices, int) else len(devices))
    if devices in ("auto", None):
        return max(1, torch.cuda.device_count())
    if isinstance(devices, int):
        return max(1, devices)
    if isinstance(devices, str) and devices.isdigit():
        return max(1, int(devices))
    try:
        return max(1, len(devices))
    except TypeError:
        return 1


def _detect_host_ram_gb() -> float | None:
    """Return physical host RAM in GiB on POSIX systems, or None if unavailable."""
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return (page_size * phys_pages) / (1024.0 ** 3)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _sanitize_loader_kwargs(
    loader_cfg: dict,
    *,
    is_val: bool = False,
    host_ram_gb: float | None = None,
) -> dict:
    """Sanitize DataLoader kwargs, bounding worker/prefetch RAM on low-memory runtimes."""
    cfg = dict(loader_cfg)
    cfg.pop("global_batch_size", None)
    num_workers = int(cfg.get("num_workers", 0))
    if num_workers <= 0:
        cfg["persistent_workers"] = False
        cfg.pop("prefetch_factor", None)
        return cfg

    ram_gb = _detect_host_ram_gb() if host_ram_gb is None else float(host_ram_gb)
    if is_val:
        cfg["persistent_workers"] = False
        if "prefetch_factor" in cfg and cfg["prefetch_factor"] is not None:
            cfg["prefetch_factor"] = min(2, int(cfg["prefetch_factor"]))
        if ram_gb is not None and ram_gb < 16.0:
            cfg["num_workers"] = min(2, num_workers)
            cfg["pin_memory"] = False
        return cfg

    if ram_gb is not None:
        if ram_gb < 16.0:
            orig_workers = num_workers
            orig_prefetch = cfg.get("prefetch_factor")
            cfg["num_workers"] = min(2, num_workers)
            if "prefetch_factor" in cfg and cfg["prefetch_factor"] is not None:
                cfg["prefetch_factor"] = min(2, int(cfg["prefetch_factor"]))
            cfg["pin_memory"] = False
            cfg["persistent_workers"] = False
            logging.warning(
                f"Low host RAM detected ({ram_gb:.1f} GiB < 16 GiB): capping train DataLoader "
                f"(num_workers {orig_workers}->{cfg['num_workers']}, "
                f"prefetch_factor {orig_prefetch}->{cfg.get('prefetch_factor')}, "
                "pin_memory=False, persistent_workers=False)."
            )
        elif ram_gb < 64.0 and "prefetch_factor" in cfg and cfg["prefetch_factor"] is not None:
            orig_prefetch = int(cfg["prefetch_factor"])
            capped_prefetch = min(2, orig_prefetch)
            if capped_prefetch != orig_prefetch:
                cfg["prefetch_factor"] = capped_prefetch
                logging.info(
                    f"Host RAM {ram_gb:.1f} GiB (< 64 GiB): capping train DataLoader "
                    f"prefetch_factor {orig_prefetch}->{capped_prefetch}."
                )
    return cfg


class GradClipModule(spt.Module):
    def clip_gradients(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        if not self._train_cfg.get("grad_clip_per_level", False):
            return super().clip_gradients(optimizer, gradient_clip_val, gradient_clip_algorithm)
        # grad_clip_per_level: each param group (level{N}) gets its own norm budget.
        for group in optimizer.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if params:
                torch.nn.utils.clip_grad_norm_(params, float(gradient_clip_val))


class ResumableManager(spt.Manager):
    """spt.Manager that resumes from the run dir's `ResumeCheckpoint` file.

    With `resume_file` set, any start (new job id or SLURM requeue) loads it with full state
    when it exists and otherwise starts fresh (from `ckpt_path` if given). spt's own requeue
    index is never used then: it is keyed by SLURM job id, so a second run inside the same job
    would restore the first run's state. With `resume_file=None`, spt decides, except that a
    requeue preempted before spt's first epoch-end checkpoint starts fresh instead of raising.
    """

    def __init__(self, *args, resume_file: Path | None, **kwargs):
        super().__init__(*args, **kwargs)
        self.resume_file = None if resume_file is None else Path(resume_file)

    def _resolve_load_path(self, run_dir):
        if self.resume_file is not None:
            if self.resume_file.is_file():
                logging.info(f"Resuming full training state from {self.resume_file}")
                return str(self.resume_file), False
            logging.info(f"No resume file at {self.resume_file}; starting from ckpt_path={self.ckpt_path}")
            return (str(self.ckpt_path), self.weights_only) if self.ckpt_path else (None, None)
        try:
            return super()._resolve_load_path(run_dir)
        except RuntimeError as e:
            if "no last.ckpt" not in str(e):
                raise
            logging.warning(f"Requeue with nothing to resume from; starting fresh ({e})")
            return None, None


def _build_hjepa_optimizer_factory(model, cfg):
    optimizer_cfg = OmegaConf.to_container(cfg.optimizer, resolve=True)
    optimizer_cfg.pop("warmup_ratio", None)

    def optimizer_factory(params):
        param_groups = []
        for level in range(1, int(cfg.num_levels) + 1):
            level_params = [
                param for param in model.get_level(level).parameters() if param.requires_grad
            ]
            param_groups.append(
                {
                    "params": level_params,
                    "lr": cfg[f"level{level}"].lr,
                    "name": f"level{level}",
                }
            )

        rows = [
            (group["name"], group["lr"], len(group["params"]))
            for group in param_groups
        ]
        logging.info(f"HJEPA optimizer parameter groups: {rows}")
        return spt.optim.create_optimizer(param_groups, optimizer_cfg)

    return optimizer_factory


def _configure_runtime_performance():
    torch.set_float32_matmul_precision("high")

    if not torch.cuda.is_available():
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def _normalize_uint8_images_on_device(batch):
    for key, value in list(batch.items()):
        if not key.startswith("pixels"):
            continue
        if not torch.is_tensor(value) or value.dtype != torch.uint8:
            continue
        if value.ndim < 4 or value.size(-3) != 3:
            raise ValueError(
                f"Expected uint8 pixel tensor '{key}' to have channel-first RGB "
                f"shape (..., 3, H, W), got {tuple(value.shape)}"
            )

        view_shape = [1] * value.ndim
        view_shape[-3] = 3
        mean = value.new_tensor(IMAGENET_MEAN, dtype=torch.float32).view(*view_shape)
        std = value.new_tensor(IMAGENET_STD, dtype=torch.float32).view(*view_shape)
        batch[key] = value.float().div(255.0).sub(mean).div(std)


def _hjepa_training_forward(self, batch, stage, cfg):
    return hjepa_forward(
        self,
        batch,
        stage,
        cfg,
        normalize_batch=_normalize_uint8_images_on_device,
    )


@hydra.main(version_base=None, config_path="config/train", config_name=None)
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    _configure_runtime_performance()

    cache_dir = os.environ.get("HJEPA_HOME", None)

    dataset_cfg = {k: v for k, v in cfg.data.dataset.items() if k != "val_name"}
    val_total_transitions = dataset_cfg.pop("val_total_transitions", None)
    val_name = cfg.data.dataset.get("val_name", None)
    train_dataset = build_hdf5_dataset(dataset_cfg, cache_dir=cache_dir)

    val_dataset_cfg = {
        k: v for k, v in dataset_cfg.items()
        if k not in ("total_transitions", "data_path")
    }
    val_dataset_cfg["name"] = val_name
    if val_total_transitions is not None:
        val_dataset_cfg["total_transitions"] = int(val_total_transitions)
    val_dataset = build_hdf5_dataset(val_dataset_cfg, cache_dir=cache_dir)

    # Stored images already match img_size; uint8 pixels are normalized on device.
    extra_transforms = [
        get_column_normalizer(train_dataset, col, col)
        for col in cfg.data.dataset.keys_to_load
        if not col.startswith("pixels")
    ]
    transform = Compose(*extra_transforms)
    train_dataset.transform = transform
    val_dataset.transform = transform

    trainer_cfg = OmegaConf.to_container(cfg.trainer, resolve=True)
    accelerator = str(trainer_cfg.get("accelerator", "gpu"))
    if accelerator == "gpu" and not torch.cuda.is_available():
        accelerator = "cpu"
        trainer_cfg["accelerator"] = "cpu"
    trainer_cfg["precision"] = detect_runtime_precision(
        trainer_cfg.get("precision", "auto"), accelerator=accelerator
    )
    actual_devices = _resolve_device_count(trainer_cfg.get("devices", "auto"), accelerator)

    train_loader_cfg = OmegaConf.to_container(cfg.loader, resolve=True)
    global_bs = train_loader_cfg.pop("global_batch_size", None)
    if global_bs is not None:
        global_bs = int(global_bs)
        if global_bs % actual_devices != 0:
            raise ValueError(
                f"global_batch_size={global_bs} is not divisible by actual_devices={actual_devices}"
            )
        train_loader_cfg["batch_size"] = global_bs // actual_devices
    train_loader_cfg = _sanitize_loader_kwargs(train_loader_cfg, is_val=False)

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train = DataLoader(
        train_dataset,
        **train_loader_cfg,
        generator=rnd_gen,
    )
    val_cfg = _sanitize_loader_kwargs(train_loader_cfg, is_val=True)
    val_cfg["shuffle"] = True
    val_cfg["drop_last"] = False
    val_gen = torch.Generator().manual_seed(int(cfg.seed))
    val = DataLoader(val_dataset, **val_cfg, generator=val_gen)

    ##############################
    ##       model / optim      ##
    ##############################

    normalizer_artifact = build_normalizer_artifact(cfg, train_dataset)
    world_model, losses = create_world_model(cfg)
    world_model.normalizer_artifact = normalizer_artifact
    models = {
        "model": world_model,
    }

    optimizers = {}
    hjepa_optimizer = _build_hjepa_optimizer_factory(world_model, cfg)
    scheduler = {"type": "LinearWarmupCosineAnnealingLR"}
    warmup_ratio = cfg.optimizer.get("warmup_ratio", None)
    if warmup_ratio is not None:
        def scheduler(optimizer, module):
            total_steps = int(module.trainer.estimated_stepping_batches)
            return spt.optim.create_scheduler(
                optimizer,
                {
                    "type": "LinearWarmupCosineAnnealingLR",
                    "warmup_steps": max(1, round(float(warmup_ratio) * total_steps)),
                    "max_steps": total_steps,
                },
                module,
            )

    scheduler_interval = "step" if warmup_ratio is not None else "epoch"
    for model_name in models.keys():
        optimizers[f"{model_name}_opt"] = {
            "modules": str(model_name),
            "optimizer": hjepa_optimizer,
            "scheduler": scheduler,
            "interval": scheduler_interval,
        }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = GradClipModule(
        **models,
        **losses,
        forward=partial(_hjepa_training_forward, cfg=cfg),
        optim=optimizers,
    )
    world_model._train_cfg = cfg
    world_model._output_model_name = cfg.output_model_name

    ##########################
    ##       training       ##
    ##########################

    # run_id = cfg.get("subdir") or ""

    # use rand_str to ensure unique run_dir for each run if subdir is not specified in cfg.
    rand_str = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
    run_id = cfg.get("subdir") or rand_str

    ckpt_root = Path(os.getenv("HJEPA_HOME", str(swm.data.utils.get_cache_dir()))) / "ckpts"
    run_dir = ckpt_root / run_id
    spt.set(cache_dir=str(run_dir / "spt"))
    logging.info(f"🫆🫆🫆 Run ID: {run_id} 🫆🫆🫆")

    logger = None
    if cfg.wandb.enabled and not cfg.get("quick_debug", False):
        from lightning.pytorch.loggers import WandbLogger
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))
    else:
        # Without an explicit logger, Lightning defaults the CSVLogger to the cwd,
        # so concurrent jobs sharing one snapshot dir all write the same
        # lightning_logs/version_0/metrics.csv and corrupt each other's header
        # rewrites. Root it at the per-run run_dir instead.
        from lightning.pytorch.loggers import CSVLogger
        logger = CSVLogger(save_dir=str(run_dir), name="lightning_logs")

    run_dir.mkdir(parents=True, exist_ok=True)
    if _is_rank_zero():
        _atomic_write_text(run_dir / "config.yaml", OmegaConf.to_yaml(cfg))
        normalizer_path = save_normalizer_artifact(normalizer_artifact, run_dir)
        logging.info(f"Saved training normalizer artifact to {normalizer_path}")

    lr_callback = pl.pytorch.callbacks.LearningRateMonitor(logging_interval="step")
    object_dump_callback = ModelObjectCallBack(
        dirpath=run_dir,
        filename=cfg.output_model_name,
        epoch_interval=int(cfg.save_every_n_epochs),
    )
    debug_cleanup_callback = DebugArtifactCleanupCallback(
        enabled=bool(cfg.get("quick_debug", False)),
        run_dir=run_dir,
    )
    _pe = cfg.planning_eval
    planning_eval_callback = PlanningEvalCallback(
        enabled=bool(_pe.enabled),
        eval_cfg=_pe,
        run_dir=run_dir,
        seed=cfg.seed,
        output_subdir=_pe.output_subdir,
        run_on_train_end=bool(_pe.run_on_train_end),
        every_n_epochs=int(_pe.every_n_epochs),
    )
    final_probing_decoding_eval_cfg = cfg.final_probing_decoding_eval
    final_probing_decoding_eval_callback = FinalProbingDecodingEvalCallback(
        eval_cfg=final_probing_decoding_eval_cfg,
        run_dir=run_dir,
        output_subdir=final_probing_decoding_eval_cfg.get(
            "output_subdir",
            "final_probing_decoding_eval",
        ),
    )

    resume_file = run_dir / "lightning_resume" / "last.ckpt"
    resume_every = cfg.get("resume_every_n_steps", 2000)
    resume_callbacks = [ResumeCheckpoint(resume_file, resume_every)] if resume_every else []
    spt.set(requeue_checkpoint=bool(os.environ.get("SLURM_JOB_ID")) and not resume_every)

    ddp_timeout_sec = cfg.get("ddp_timeout_sec", None)
    if (
        ddp_timeout_sec is not None
        and str(trainer_cfg.get("strategy", "")).lower() == "ddp"
        and actual_devices > 1
    ):
        trainer_cfg["strategy"] = DDPStrategy(
            timeout=timedelta(seconds=int(ddp_timeout_sec)),
            find_unused_parameters=False,
        )

    surprise_calibration_callback = SurpriseCalibrationCallback(
        run_dir=run_dir,
        val_loader=val,
    )

    trainer = pl.Trainer(
        **trainer_cfg,
        callbacks=[
        *resume_callbacks,
        debug_cleanup_callback,
        object_dump_callback,
        surprise_calibration_callback,
        planning_eval_callback,
        final_probing_decoding_eval_callback,
        lr_callback,
        ],
        logger=logger,
        enable_checkpointing=False,
    )

    manager_ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    if cfg.get("quick_debug", False) or not manager_ckpt_path.exists():
        manager_ckpt_path = None

    manager = ResumableManager(
        resume_file=resume_file if resume_every else None,
        trainer=trainer,
        module=world_model,
        data=data_module,
        seed=cfg.seed,
        ckpt_path=manager_ckpt_path,
    )

    manager()
    return


if __name__ == "__main__":
    run()
