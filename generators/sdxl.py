from __future__ import annotations

from diffusers import (
    ControlNetModel,
    StableDiffusionXLControlNetImg2ImgPipeline,
    StableDiffusionXLControlNetInpaintPipeline,
    StableDiffusionXLControlNetPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLInpaintPipeline,
    StableDiffusionXLPipeline,
)

from generators.common import apply_lora, conditioning_images, local_only_kwargs, resolve_torch_dtype, shared_generation_kwargs
from generators.config import AppConfig, has_control_input, has_mask_image, has_reference_image


def choose_pipeline_class(config: AppConfig):
    has_control = has_control_input(config)
    has_reference = has_reference_image(config)
    has_mask = has_mask_image(config)

    if has_control and has_reference and has_mask:
        return StableDiffusionXLControlNetInpaintPipeline
    if has_control and has_reference:
        return StableDiffusionXLControlNetImg2ImgPipeline
    if has_control:
        return StableDiffusionXLControlNetPipeline
    if has_reference and has_mask:
        return StableDiffusionXLInpaintPipeline
    if has_reference:
        return StableDiffusionXLImg2ImgPipeline
    return StableDiffusionXLPipeline


def build_pipeline(config: AppConfig):
    pipeline_class = choose_pipeline_class(config)
    torch_dtype = resolve_torch_dtype(config.model.dtype)
    pipeline_kwargs = {"torch_dtype": torch_dtype}

    if has_control_input(config):
        pipeline_kwargs["controlnet"] = ControlNetModel.from_pretrained(
            config.model.controlnet_model,
            torch_dtype=torch_dtype,
            **local_only_kwargs(config),
        )

    pipe = pipeline_class.from_single_file(config.model.base_model, **pipeline_kwargs, **local_only_kwargs(config))
    pipe.to(config.model.device)
    apply_lora(pipe, config)
    return pipe


def generate(config: AppConfig):
    pipe = build_pipeline(config)
    images = conditioning_images(config)
    generation_kwargs = shared_generation_kwargs(config)
    generation_kwargs["prompt_2"] = config.generation.prompt
    generation_kwargs["negative_prompt_2"] = config.generation.negative_prompt or None

    if config.model.lora_model:
        generation_kwargs["cross_attention_kwargs"] = {"scale": config.generation.lora_scale}

    if has_control_input(config):
        generation_kwargs["controlnet_conditioning_scale"] = config.generation.controlnet_conditioning_scale
        if has_reference_image(config):
            generation_kwargs["control_image"] = images["control_image"]
        else:
            generation_kwargs["image"] = images["control_image"]

    if has_reference_image(config):
        generation_kwargs["image"] = images["reference_image"]
        generation_kwargs["strength"] = config.generation.image_strength

    if has_mask_image(config):
        generation_kwargs["mask_image"] = images["mask_image"]

    return pipe(**generation_kwargs).images[0]