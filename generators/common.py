from __future__ import annotations

from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

from generators.config import AppConfig, control_source_path

DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_torch_dtype(dtype: str) -> torch.dtype:
    try:
        return DTYPE_MAP[dtype]
    except KeyError as error:
        supported_dtypes = ", ".join(sorted(DTYPE_MAP))
        raise ValueError(f"Unsupported dtype '{dtype}'. Use one of: {supported_dtypes}.") from error


def load_image(path: str, mode: str, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path)
    image = image.convert(mode)
    return image.resize(size)


def build_output_path(config: AppConfig) -> Path:
    output_dir = Path(config.output.directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"{config.output.file_prefix}_{timestamp}.png"
    return output_dir / file_name


def create_generator(config: AppConfig) -> torch.Generator:
    return torch.Generator(device=config.model.device).manual_seed(config.generation.seed)


def image_size(config: AppConfig) -> tuple[int, int]:
    return (config.generation.width, config.generation.height)


def inspect_lora_architecture(lora_path: str) -> str:
    with safe_open(lora_path, framework="pt", device="cpu") as lora_file:
        keys = list(lora_file.keys())

    if any(key.startswith("transformer.single_transformer_blocks.") for key in keys):
        return "flux_or_sd3"

    if any(key.startswith("transformer.transformer_blocks.") for key in keys):
        return "sdxl_or_transformer"

    if any("lora_unet" in key or key.startswith("unet.") for key in keys):
        return "stable_diffusion_unet"

    return "unknown"


def validate_lora_compatibility(config: AppConfig) -> None:
    if not config.model.lora_model:
        return

    family = config.model.family
    lora_architecture = inspect_lora_architecture(config.model.lora_model)

    if family in {"sd15", "sdxl"} and lora_architecture == "flux_or_sd3":
        raise ValueError(
            "The selected LoRA appears to target a transformer-based family such as FLUX or SD3, "
            "but the current model.family is SD1.5/SDXL. Please switch to the matching base model family."
        )

    if family in {"sd35", "flux"} and lora_architecture == "stable_diffusion_unet":
        raise ValueError(
            "The selected LoRA appears to target a UNet-based Stable Diffusion model, "
            "but the current model.family is SD3.5/FLUX. Please switch to the matching base model family."
        )


def apply_lora(pipe, config: AppConfig) -> None:
    if not config.model.lora_model:
        return

    validate_lora_compatibility(config)
    lora_path = Path(config.model.lora_model)
    pipe.load_lora_weights(
        str(lora_path.parent),
        weight_name=lora_path.name,
        local_files_only=config.runtime.offline,
    )


def local_only_kwargs(config: AppConfig) -> dict:
    return {"local_files_only": config.runtime.offline}


def shared_generation_kwargs(config: AppConfig) -> dict:
    return {
        "prompt": config.generation.prompt,
        "negative_prompt": config.generation.negative_prompt or None,
        "num_inference_steps": config.generation.steps,
        "guidance_scale": config.generation.guidance_scale,
        "width": config.generation.width,
        "height": config.generation.height,
        "generator": create_generator(config),
    }


def conditioning_images(config: AppConfig) -> dict:
    size = image_size(config)
    images = {}
    control_source = control_source_path(config)

    if control_source:
        images["control_image"] = load_image(control_source, "RGB", size)

    if config.conditioning.reference_image:
        images["reference_image"] = load_image(config.conditioning.reference_image, "RGB", size)

    if config.conditioning.mask_image:
        images["mask_image"] = load_image(config.conditioning.mask_image, "L", size)

    return images