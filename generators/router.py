from __future__ import annotations

from generators.config import AppConfig, SUPPORTED_FAMILIES


def generate_image(config: AppConfig):
    family = config.model.family

    if family == "sd15":
        from generators import sd15

        return sd15.generate(config)

    if family == "sdxl":
        from generators import sdxl

        return sdxl.generate(config)

    if family == "sd35":
        from generators import sd3

        return sd3.generate(config)

    if family == "flux":
        from generators import flux

        return flux.generate(config)

    supported = ", ".join(sorted(SUPPORTED_FAMILIES))
    raise ValueError(f"Unsupported model.family '{family}'. Use one of: {supported}.")