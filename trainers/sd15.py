from __future__ import annotations

from trainers.common import launch_training, run_command
from trainers.config import TrainConfig


def build_command(config: TrainConfig) -> list[str]:
    extra_args: list[str] = []
    if config.training.clip_skip is not None:
        extra_args.append(f"--clip_skip={config.training.clip_skip}")
    return launch_training(config, "train_network.py", extra_args=extra_args)


def run(config: TrainConfig) -> None:
    run_command(config, build_command(config))