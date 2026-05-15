from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_FAMILIES = {
    "sd15": "SD1.5",
    "sdxl": "SDXL",
    "sd35": "SD3.5",
    "flux": "FLUX",
}

FAMILY_ALIASES = {
    "sd1.5": "sd15",
    "sd15": "sd15",
    "stable-diffusion-1.5": "sd15",
    "stable_diffusion_1_5": "sd15",
    "sdxl": "sdxl",
    "stable-diffusion-xl": "sdxl",
    "stable_diffusion_xl": "sdxl",
    "sd3": "sd35",
    "sd3.5": "sd35",
    "sd35": "sd35",
    "stable-diffusion-3.5": "sd35",
    "stable_diffusion_3_5": "sd35",
    "flux": "flux",
}


@dataclass
class ModelConfig:
    family: str
    base_model: str
    lora_model: str | None
    controlnet_model: str | None
    device: str
    dtype: str


@dataclass
class GenerationConfig:
    prompt: str
    negative_prompt: str
    steps: int
    guidance_scale: float
    width: int
    height: int
    seed: int
    lora_scale: float
    image_strength: float
    controlnet_conditioning_scale: float


@dataclass
class OutputConfig:
    directory: str
    file_prefix: str


@dataclass
class RuntimeConfig:
    offline: bool = False


@dataclass
class ConditioningConfig:
    uv_mesh: str | None
    control_image: str | None
    mask_image: str | None
    reference_image: str | None


@dataclass
class AppConfig:
    model: ModelConfig
    generation: GenerationConfig
    output: OutputConfig
    runtime: RuntimeConfig
    conditioning: ConditioningConfig


def canonical_family(value: str) -> str:
    normalized = value.strip().lower()
    try:
        return FAMILY_ALIASES[normalized]
    except KeyError as error:
        supported = ", ".join(SUPPORTED_FAMILIES)
        raise ValueError(f"Unsupported model.family '{value}'. Use one of: {supported}.") from error


def resolve_config_path(config_path: str | None, config_dir: Path) -> str | None:
    if not config_path:
        return None

    path = Path(config_path)
    if path.is_absolute():
        return str(path)
    return str((config_dir / path).resolve())


def normalize_config_paths(config: AppConfig, config_dir: Path) -> None:
    config.model.family = canonical_family(config.model.family)
    config.model.base_model = resolve_config_path(config.model.base_model, config_dir) or config.model.base_model
    config.model.lora_model = resolve_config_path(config.model.lora_model, config_dir)
    config.model.controlnet_model = resolve_config_path(config.model.controlnet_model, config_dir)
    config.output.directory = resolve_config_path(config.output.directory, config_dir) or config.output.directory
    config.conditioning.uv_mesh = resolve_config_path(config.conditioning.uv_mesh, config_dir)
    config.conditioning.control_image = resolve_config_path(config.conditioning.control_image, config_dir)
    config.conditioning.mask_image = resolve_config_path(config.conditioning.mask_image, config_dir)
    config.conditioning.reference_image = resolve_config_path(config.conditioning.reference_image, config_dir)


def load_config(config_path: Path) -> AppConfig:
    with config_path.open("r", encoding="utf-8-sig") as file:
        raw_config = json.load(file)

    config = AppConfig(
        model=ModelConfig(**raw_config["model"]),
        generation=GenerationConfig(**raw_config["generation"]),
        output=OutputConfig(**raw_config["output"]),
        runtime=RuntimeConfig(**raw_config.get("runtime", {})),
        conditioning=ConditioningConfig(**raw_config["conditioning"]),
    )
    normalize_config_paths(config, config_path.parent)
    return config


def control_source_path(config: AppConfig) -> str | None:
    return config.conditioning.control_image or config.conditioning.uv_mesh


def has_control_input(config: AppConfig) -> bool:
    return bool(control_source_path(config))


def has_reference_image(config: AppConfig) -> bool:
    return bool(config.conditioning.reference_image)


def has_mask_image(config: AppConfig) -> bool:
    return bool(config.conditioning.mask_image)


def validate_local_path(path_value: str | None, label: str, allow_directory: bool = False) -> None:
    if not path_value:
        return

    path = Path(path_value)
    if allow_directory:
        valid = path.exists()
    else:
        valid = path.is_file()

    if not valid:
        path_kind = "file or directory" if allow_directory else "file"
        raise FileNotFoundError(f"{label} was not found: {path} ({path_kind} expected).")


def validate_config(config: AppConfig) -> None:
    if config.conditioning.uv_mesh and config.conditioning.control_image:
        raise ValueError("Set either conditioning.uv_mesh or conditioning.control_image, not both.")

    has_control = has_control_input(config)
    has_controlnet = bool(config.model.controlnet_model)
    has_reference = has_reference_image(config)
    has_mask = has_mask_image(config)

    if has_control and not has_controlnet:
        raise ValueError("A control image or uv mesh requires model.controlnet_model in generation_config.json.")

    if has_controlnet and not has_control:
        raise ValueError("model.controlnet_model is set, but no conditioning.control_image or conditioning.uv_mesh was provided.")

    if has_mask and not has_reference:
        raise ValueError("conditioning.mask_image requires conditioning.reference_image.")

    if config.model.family == "sd35" and has_control and (has_reference or has_mask):
        raise ValueError(
            "SD3.5 currently supports text-to-image ControlNet in this project, but not ControlNet img2img/inpaint. "
            "Remove control_image/uv_mesh, or switch to SD1.5 / SDXL / FLUX for that conditioning mode."
        )

    if not 0 < config.generation.image_strength <= 1:
        raise ValueError("generation.image_strength must be between 0 and 1.")

    if config.generation.width % 8 != 0 or config.generation.height % 8 != 0:
        raise ValueError("generation.width and generation.height must both be multiples of 8.")

    validate_local_path(config.model.base_model, "model.base_model")
    validate_local_path(config.model.lora_model, "model.lora_model")
    validate_local_path(config.model.controlnet_model, "model.controlnet_model", allow_directory=True)
    validate_local_path(config.conditioning.uv_mesh, "conditioning.uv_mesh")
    validate_local_path(config.conditioning.control_image, "conditioning.control_image")
    validate_local_path(config.conditioning.mask_image, "conditioning.mask_image")
    validate_local_path(config.conditioning.reference_image, "conditioning.reference_image")