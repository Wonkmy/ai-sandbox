from __future__ import annotations

from trainers.common import launch_training, run_command
from trainers.config import TrainConfig


def build_command(config: TrainConfig) -> list[str]:
    extra_args: list[str] = []
    if config.training.cache_text_encoder_outputs:
        extra_args.append("--cache_text_encoder_outputs")
    return launch_training(config, "sdxl_train_network.py", extra_args=extra_args)


def run(config: TrainConfig) -> None:
    run_command(config, build_command(config))