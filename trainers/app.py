from __future__ import annotations

from pathlib import Path

from trainers.config import load_train_config, validate_train_config
from trainers.router import build_command_preview, run_training

TRAIN_CONFIG_PATH = Path(__file__).resolve().parent.parent / "train_config.json"


def run(config_path: Path = TRAIN_CONFIG_PATH) -> None:
    config = load_train_config(config_path)
    validate_train_config(config)
    Path(config.output.output_dir).mkdir(parents=True, exist_ok=True)
    Path(config.output.logging_dir).mkdir(parents=True, exist_ok=True)

    print("Training command preview:")
    print(" ".join(build_command_preview(config)))
    run_training(config)


def main() -> None:
    run()


if __name__ == "__main__":
    main()