from __future__ import annotations

from pathlib import Path

from huggingface_hub.errors import LocalEntryNotFoundError

from generators.common import build_output_path
from generators.config import load_config, validate_config
from generators.router import generate_image
from generators.runtime import configure_runtime

CONFIG_PATH = Path(__file__).resolve().parent.parent / "generation_config.json"


def run(config_path: Path = CONFIG_PATH) -> Path:
    config = load_config(config_path)
    configure_runtime(config.runtime.offline)
    validate_config(config)

    try:
        image = generate_image(config)
    except LocalEntryNotFoundError as error:
        if not config.runtime.offline:
            raise

        print(
            "Offline mode is enabled, but some required model metadata or cached files are missing locally.\n"
            "Set runtime.offline to false in generation_config.json, rerun once with network access, and then switch it back to true."
        )
        raise SystemExit(1) from error

    output_path = build_output_path(config)
    image.save(output_path)
    print(f"Saved image to {output_path}")
    return output_path


def main() -> None:
    run()


if __name__ == "__main__":
    main()