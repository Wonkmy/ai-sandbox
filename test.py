from pathlib import Path

from generators.app import run
from trainers.app import run as run_training


def choose_mode() -> str:
    print("1. Training mode")
    print("2. Inference mode")
    return input("Select mode [1/2]: ").strip()


if __name__ == "__main__":
    choice = choose_mode()

    if choice == "1":
        run_training(Path(__file__).with_name("train_config.json"))
    elif choice == "2":
        run(Path(__file__).with_name("generation_config.json"))
    else:
        raise SystemExit("Invalid choice. Use 1 for training or 2 for inference.")
