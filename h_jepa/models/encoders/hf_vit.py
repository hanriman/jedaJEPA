import torch
from torch import nn
from transformers import ViTConfig, ViTModel


VIT_SIZE_CONFIGS = {
    "tiny": {"hidden_size": 192, "num_hidden_layers": 12, "num_attention_heads": 3},
    "small": {"hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 6},
    "base": {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12},
    "large": {"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16},
    "huge": {"hidden_size": 1280, "num_hidden_layers": 32, "num_attention_heads": 16},
}


def should_enable_vit_grad_checkpointing(
    mode: bool | str = "auto",
    *,
    max_level1_frames: int = 4,
) -> bool:
    """Resolve level1.encoder.grad_checkpointing: auto | true | false."""
    if isinstance(mode, bool):
        return mode
    mode_str = str(mode).strip().lower()
    if mode_str in ("true", "1", "yes", "on"):
        return True
    if mode_str in ("false", "0", "no", "off"):
        return False
    if mode_str != "auto":
        raise ValueError(
            f"Unsupported grad_checkpointing mode {mode!r}; expected auto|true|false."
        )
    if not torch.cuda.is_available():
        return False
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    # Sparse-grad ViT bounds grad-tracked frames to <= 12 per clip, so 24 GB+ GPUs (L4/A100)
    # run safely without ViT activation checkpointing; < 20 GB (15 GB T4 / 16 GB P100) keep it on.
    return vram_gb < 20.0


def create_hf_vit(
    size: str = "tiny",
    patch_size: int = 16,
    image_size: int = 224,
    use_mask_token: bool = False,
    grad_checkpointing: bool | str = False,
    max_level1_frames: int = 4,
    **kwargs,
) -> nn.Module:
    if size not in VIT_SIZE_CONFIGS:
        raise ValueError(
            f"Invalid size '{size}'. Choose from {list(VIT_SIZE_CONFIGS.keys())}"
        )

    config_params = dict(VIT_SIZE_CONFIGS[size])
    config_params["intermediate_size"] = config_params["hidden_size"] * 4
    config_params["image_size"] = image_size
    config_params["patch_size"] = patch_size
    config_params.update(kwargs)

    config = ViTConfig(**config_params)
    model = ViTModel(
        config,
        add_pooling_layer=False,
        use_mask_token=use_mask_token,
    )

    model.config.interpolate_pos_encoding = True
    if should_enable_vit_grad_checkpointing(
        grad_checkpointing, max_level1_frames=max_level1_frames
    ):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model
