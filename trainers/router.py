from __future__ import annotations

from trainers.config import SUPPORTED_FAMILIES, TrainConfig


def build_command_preview(config: TrainConfig) -> list[str]:
    family = config.model.family

    if family == "sd15":
        from trainers import sd15

        return sd15.build_command(config)

    if family == "sdxl":
        from trainers import sdxl

        return sdxl.build_command(config)

    if family == "sd35":
        raise NotImplementedError("SD3.5 training is not wired into this project yet. Use SD1.5 or SDXL in train_config.json.")

    if family == "flux":
        raise NotImplementedError("FLUX training is not wired into this project yet. Use SD1.5 or SDXL in train_config.json.")

    supported = ", ".join(sorted(SUPPORTED_FAMILIES))
    raise ValueError(f"Unsupported model.family '{family}'. Use one of: {supported}.")


def run_training(config: TrainConfig) -> None:
    family = config.model.family

    if family == "sd15":
        from trainers import sd15

        sd15.run(config)
        return

    if family == "sdxl":
        from trainers import sdxl

        sdxl.run(config)
        return

    if family == "sd35":
        raise NotImplementedError("SD3.5 training is not wired into this project yet. Use SD1.5 or SDXL in train_config.json.")

    if family == "flux":
        raise NotImplementedError("FLUX training is not wired into this project yet. Use SD1.5 or SDXL in train_config.json.")

    supported = ", ".join(sorted(SUPPORTED_FAMILIES))
    raise ValueError(f"Unsupported model.family '{family}'. Use one of: {supported}.")