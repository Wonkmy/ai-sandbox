from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from trainers.config import TrainConfig


def resolve_kohya_python(config: TrainConfig) -> str:
    candidates: list[Path] = []

    if config.model.python_executable:
        candidates.append(Path(config.model.python_executable))

    kohya_root = Path(config.model.kohya_root)
    candidates.extend(
        [
            kohya_root / ".venv" / "Scripts" / "python.exe",
            kohya_root / "venv" / "Scripts" / "python.exe",
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    return sys.executable


def resolve_train_script(config: TrainConfig, script_name: str) -> str:
    train_script = Path(config.model.kohya_root) / "sd-scripts" / script_name
    if not train_script.is_file():
        raise FileNotFoundError(f"kohya_ss training script was not found: {train_script}")
    return str(train_script)


def append_flag(command: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        command.append(flag)


def common_training_args(config: TrainConfig) -> list[str]:
    args = [
        f"--pretrained_model_name_or_path={config.model.base_model}",
        f"--train_data_dir={config.data.train_data_dir}",
        f"--output_dir={config.output.output_dir}",
        f"--logging_dir={config.output.logging_dir}",
        f"--caption_extension={config.data.caption_extension}",
        f"--resolution={config.training.resolution},{config.training.resolution}",
        f"--network_module={config.training.network_module}",
        f"--network_dim={config.training.network_dim}",
        f"--network_alpha={config.training.network_alpha}",
        f"--optimizer_type={config.training.optimizer_type}",
        f"--learning_rate={config.training.learning_rate}",
        f"--unet_lr={config.training.unet_lr}",
        f"--text_encoder_lr={config.training.text_encoder_lr}",
        f"--lr_scheduler={config.training.lr_scheduler}",
        f"--lr_warmup_steps={config.training.lr_warmup_steps}",
        f"--train_batch_size={config.training.train_batch_size}",
        f"--gradient_accumulation_steps={config.training.gradient_accumulation_steps}",
        f"--max_train_epochs={config.training.max_train_epochs}",
        f"--mixed_precision={config.training.mixed_precision}",
        f"--save_precision={config.training.save_precision}",
        f"--save_model_as={config.output.save_model_as}",
        f"--output_name={config.output.output_name}",
        f"--save_every_n_epochs={config.output.save_every_n_epochs}",
    ]

    if config.data.reg_data_dir:
        args.append(f"--reg_data_dir={config.data.reg_data_dir}")

    if config.data.keep_tokens > 0:
        args.append(f"--keep_tokens={config.data.keep_tokens}")

    if config.training.seed is not None:
        args.append(f"--seed={config.training.seed}")

    if config.training.max_train_steps is not None:
        args.append(f"--max_train_steps={config.training.max_train_steps}")

    if config.output.save_every_n_steps is not None:
        args.append(f"--save_every_n_steps={config.output.save_every_n_steps}")

    if config.training.noise_offset is not None:
        args.append(f"--noise_offset={config.training.noise_offset}")

    if config.training.enable_bucket:
        args.extend(
            [
                "--enable_bucket",
                f"--min_bucket_reso={config.training.min_bucket_reso}",
                f"--max_bucket_reso={config.training.max_bucket_reso}",
                f"--bucket_reso_steps={config.training.bucket_reso_steps}",
            ]
        )

    append_flag(args, "--shuffle_caption", config.data.shuffle_caption)
    append_flag(args, "--cache_latents", config.training.cache_latents)
    append_flag(args, "--gradient_checkpointing", config.training.gradient_checkpointing)
    append_flag(args, "--sdpa", config.training.sdpa)
    append_flag(args, "--xformers", config.training.xformers)
    return args


def launch_training(config: TrainConfig, script_name: str, extra_args: list[str] | None = None) -> list[str]:
    command = [
        resolve_kohya_python(config),
        "-m",
        "accelerate.commands.launch",
        resolve_train_script(config, script_name),
    ]
    command.extend(common_training_args(config))
    if extra_args:
        command.extend(extra_args)
    return command


def run_command(config: TrainConfig, command: list[str]) -> None:
    print("Starting training process...")
    subprocess.run(command, cwd=config.model.kohya_root, check=True)