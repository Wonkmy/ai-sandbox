from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from generators.config import FAMILY_ALIASES, SUPPORTED_FAMILIES, resolve_config_path


@dataclass
class TrainModelConfig:
    family: str
    base_model: str
    kohya_root: str
    python_executable: str | None = None


@dataclass
class TrainDataConfig:
    train_data_dir: str
    reg_data_dir: str | None = None
    caption_extension: str = ".txt"
    shuffle_caption: bool = False
    keep_tokens: int = 0


@dataclass
class TrainOutputConfig:
    output_dir: str
    logging_dir: str
    output_name: str
    save_model_as: str
    save_every_n_epochs: int
    save_every_n_steps: int | None = None


@dataclass
class TrainParamsConfig:
    resolution: int
    enable_bucket: bool
    min_bucket_reso: int
    max_bucket_reso: int
    bucket_reso_steps: int
    network_module: str
    network_dim: int
    network_alpha: int
    optimizer_type: str
    learning_rate: float
    unet_lr: float
    text_encoder_lr: float
    lr_scheduler: str
    lr_warmup_steps: int
    train_batch_size: int
    gradient_accumulation_steps: int
    max_train_epochs: int
    mixed_precision: str
    save_precision: str
    cache_latents: bool
    gradient_checkpointing: bool
    max_train_steps: int | None = None
    sdpa: bool = False
    xformers: bool = False
    clip_skip: int | None = None
    noise_offset: float | None = None
    cache_text_encoder_outputs: bool = True
    seed: int | None = None


@dataclass
class TrainConfig:
    model: TrainModelConfig
    data: TrainDataConfig
    output: TrainOutputConfig
    training: TrainParamsConfig


def canonical_train_family(value: str) -> str:
    normalized = value.strip().lower()
    try:
        return FAMILY_ALIASES[normalized]
    except KeyError as error:
        supported = ", ".join(SUPPORTED_FAMILIES)
        raise ValueError(f"Unsupported train model.family '{value}'. Use one of: {supported}.") from error


def normalize_train_paths(config: TrainConfig, config_dir: Path) -> None:
    config.model.family = canonical_train_family(config.model.family)
    config.model.base_model = resolve_config_path(config.model.base_model, config_dir) or config.model.base_model
    config.model.kohya_root = resolve_config_path(config.model.kohya_root, config_dir) or config.model.kohya_root
    config.model.python_executable = resolve_config_path(config.model.python_executable, config_dir)
    config.data.train_data_dir = resolve_config_path(config.data.train_data_dir, config_dir) or config.data.train_data_dir
    config.data.reg_data_dir = resolve_config_path(config.data.reg_data_dir, config_dir)
    config.output.output_dir = resolve_config_path(config.output.output_dir, config_dir) or config.output.output_dir
    config.output.logging_dir = resolve_config_path(config.output.logging_dir, config_dir) or config.output.logging_dir


def load_train_config(config_path: Path) -> TrainConfig:
    with config_path.open("r", encoding="utf-8-sig") as file:
        raw_config = json.load(file)

    config = TrainConfig(
        model=TrainModelConfig(**raw_config["model"]),
        data=TrainDataConfig(**raw_config["data"]),
        output=TrainOutputConfig(**raw_config["output"]),
        training=TrainParamsConfig(**raw_config["training"]),
    )
    normalize_train_paths(config, config_path.parent)
    return config


def validate_existing_path(path_value: str | None, label: str, allow_directory: bool = False) -> None:
    if not path_value:
        return

    path = Path(path_value)
    valid = path.exists() if allow_directory else path.is_file()
    if not valid:
        path_kind = "file or directory" if allow_directory else "file"
        raise FileNotFoundError(f"{label} was not found: {path} ({path_kind} expected).")


def validate_train_config(config: TrainConfig) -> None:
    if config.training.resolution < 256:
        raise ValueError("training.resolution must be at least 256.")

    if config.training.train_batch_size < 1:
        raise ValueError("training.train_batch_size must be at least 1.")

    if config.training.gradient_accumulation_steps < 1:
        raise ValueError("training.gradient_accumulation_steps must be at least 1.")

    if config.training.max_train_epochs < 1:
        raise ValueError("training.max_train_epochs must be at least 1.")

    if config.training.max_train_steps is not None and config.training.max_train_steps < 1:
        raise ValueError("training.max_train_steps must be at least 1 when provided.")

    if config.training.network_dim < 1 or config.training.network_alpha < 1:
        raise ValueError("training.network_dim and training.network_alpha must both be at least 1.")

    if config.data.keep_tokens < 0:
        raise ValueError("data.keep_tokens cannot be negative.")

    if config.output.save_every_n_steps is not None and config.output.save_every_n_steps < 1:
        raise ValueError("output.save_every_n_steps must be at least 1 when provided.")

    if config.training.clip_skip is not None and config.training.clip_skip < 1:
        raise ValueError("training.clip_skip must be at least 1 when provided.")

    if config.training.noise_offset is not None and config.training.noise_offset < 0:
        raise ValueError("training.noise_offset cannot be negative.")

    if config.training.sdpa and config.training.xformers:
        raise ValueError("training.sdpa and training.xformers cannot both be true at the same time.")

    validate_existing_path(config.model.base_model, "model.base_model")
    validate_existing_path(config.model.kohya_root, "model.kohya_root", allow_directory=True)
    validate_existing_path(config.model.python_executable, "model.python_executable")
    validate_existing_path(config.data.train_data_dir, "data.train_data_dir", allow_directory=True)
    validate_existing_path(config.data.reg_data_dir, "data.reg_data_dir", allow_directory=True)