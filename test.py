import json
import logging
import os
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["USE_TF"] = "0"

warnings.filterwarnings("ignore")
logging.getLogger("xformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)
logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("diffusers").setLevel(logging.ERROR)

import torch
from PIL import Image
from safetensors import safe_open
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetImg2ImgPipeline,
    StableDiffusionControlNetInpaintPipeline,
    StableDiffusionControlNetPipeline,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionInpaintPipeline,
    StableDiffusionPipeline,
)
from diffusers.utils import logging as diffusers_logging
from transformers.utils import logging as transformers_logging

CONFIG_PATH = Path(__file__).with_name("generation_config.json")
DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
}


@dataclass
class ModelConfig:
    base_model: str
    lora_model: str | None
    controlnet_model: str | None
    device: str
    dtype: str


@dataclass
class GenerationConfig:
    prompt: str
    negative_prompt: str
    steps: int
    guidance_scale: float
    width: int
    height: int
    seed: int
    lora_scale: float
    image_strength: float
    controlnet_conditioning_scale: float


@dataclass
class OutputConfig:
    directory: str
    file_prefix: str


@dataclass
class ConditioningConfig:
    uv_mesh: str | None
    control_image: str | None
    mask_image: str | None
    reference_image: str | None


@dataclass
class AppConfig:
    model: ModelConfig
    generation: GenerationConfig
    output: OutputConfig
    conditioning: ConditioningConfig


def configure_runtime() -> None:
    diffusers_logging.set_verbosity_error()
    transformers_logging.set_verbosity_error()


def load_config(config_path: Path) -> AppConfig:
    with config_path.open("r", encoding="utf-8") as file:
        raw_config = json.load(file)

    config = AppConfig(
        model=ModelConfig(**raw_config["model"]),
        generation=GenerationConfig(**raw_config["generation"]),
        output=OutputConfig(**raw_config["output"]),
        conditioning=ConditioningConfig(**raw_config["conditioning"]),
    )
    normalize_config_paths(config, config_path.parent)
    return config


def resolve_config_path(config_path: str | None, config_dir: Path) -> str | None:
    if not config_path:
        return None

    path = Path(config_path)
    if path.is_absolute():
        return str(path)
    return str((config_dir / path).resolve())


def normalize_config_paths(config: AppConfig, config_dir: Path) -> None:
    config.model.base_model = resolve_config_path(config.model.base_model, config_dir)
    config.model.lora_model = resolve_config_path(config.model.lora_model, config_dir)
    config.model.controlnet_model = resolve_config_path(config.model.controlnet_model, config_dir)
    config.output.directory = resolve_config_path(config.output.directory, config_dir) or config.output.directory
    config.conditioning.uv_mesh = resolve_config_path(config.conditioning.uv_mesh, config_dir)
    config.conditioning.control_image = resolve_config_path(config.conditioning.control_image, config_dir)
    config.conditioning.mask_image = resolve_config_path(config.conditioning.mask_image, config_dir)
    config.conditioning.reference_image = resolve_config_path(config.conditioning.reference_image, config_dir)


def validate_config(config: AppConfig) -> None:
    if config.conditioning.uv_mesh and config.conditioning.control_image:
        raise ValueError("Set either conditioning.uv_mesh or conditioning.control_image, not both.")

    has_control_image = bool(config.conditioning.uv_mesh or config.conditioning.control_image)
    has_controlnet = bool(config.model.controlnet_model)
    has_reference = bool(config.conditioning.reference_image)
    has_mask = bool(config.conditioning.mask_image)

    if has_control_image and not has_controlnet:
        raise ValueError("A control image or uv mesh requires model.controlnet_model in generation_config.json.")

    if has_controlnet and not has_control_image:
        raise ValueError("model.controlnet_model is set, but no conditioning.control_image or conditioning.uv_mesh was provided.")

    if has_mask and not has_reference:
        raise ValueError("conditioning.mask_image requires conditioning.reference_image.")

    if not 0 < config.generation.image_strength <= 1:
        raise ValueError("generation.image_strength must be between 0 and 1.")

    if config.generation.width % 8 != 0 or config.generation.height % 8 != 0:
        raise ValueError("generation.width and generation.height must both be multiples of 8.")


def load_image(path: str, mode: str, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path)
    image = image.convert(mode)
    return image.resize(size)


def choose_pipeline_class(config: AppConfig):
    has_control = bool(config.model.controlnet_model)
    has_reference = bool(config.conditioning.reference_image)
    has_mask = bool(config.conditioning.mask_image)

    if has_control and has_reference and has_mask:
        return StableDiffusionControlNetInpaintPipeline
    if has_control and has_reference:
        return StableDiffusionControlNetImg2ImgPipeline
    if has_control:
        return StableDiffusionControlNetPipeline
    if has_reference and has_mask:
        return StableDiffusionInpaintPipeline
    if has_reference:
        return StableDiffusionImg2ImgPipeline
    return StableDiffusionPipeline


def is_controlnet_pipeline(pipeline_class) -> bool:
    return pipeline_class in {
        StableDiffusionControlNetPipeline,
        StableDiffusionControlNetImg2ImgPipeline,
        StableDiffusionControlNetInpaintPipeline,
    }


def is_img2img_pipeline(pipeline_class) -> bool:
    return pipeline_class in {
        StableDiffusionImg2ImgPipeline,
        StableDiffusionControlNetImg2ImgPipeline,
    }


def is_inpaint_pipeline(pipeline_class) -> bool:
    return pipeline_class in {
        StableDiffusionInpaintPipeline,
        StableDiffusionControlNetInpaintPipeline,
    }


def inspect_lora_architecture(lora_path: str) -> str:
    with safe_open(lora_path, framework="pt", device="cpu") as lora_file:
        keys = list(lora_file.keys())

    if any(key.startswith("transformer.single_transformer_blocks.") for key in keys):
        return "flux_or_sd3"

    if any(key.startswith("transformer.transformer_blocks.") for key in keys):
        return "sdxl_or_transformer"

    if any("lora_unet" in key or key.startswith("unet.") for key in keys):
        return "stable_diffusion_unet"

    return "unknown"


def validate_lora_compatibility(model_config: ModelConfig, pipeline_class) -> None:
    if not model_config.lora_model:
        return

    lora_architecture = inspect_lora_architecture(model_config.lora_model)
    uses_stable_diffusion_pipeline = pipeline_class in {
        StableDiffusionPipeline,
        StableDiffusionImg2ImgPipeline,
        StableDiffusionInpaintPipeline,
        StableDiffusionControlNetPipeline,
        StableDiffusionControlNetImg2ImgPipeline,
        StableDiffusionControlNetInpaintPipeline,
    }

    if uses_stable_diffusion_pipeline and lora_architecture == "flux_or_sd3":
        raise ValueError(
            "The selected LoRA appears to target a transformer-based model family such as FLUX or SD3, "
            "but the current base_model is loaded through a Stable Diffusion pipeline (for example SD1.5/SD2/SDXL-style setup). "
            "This LoRA cannot be applied to the current base model. Please switch to the matching base model family for that LoRA, "
            "or use a LoRA trained for your current base model."
        )


def build_pipeline(config: AppConfig):
    model_config = config.model
    try:
        torch_dtype = DTYPE_MAP[model_config.dtype]
    except KeyError as error:
        supported_dtypes = ", ".join(sorted(DTYPE_MAP))
        raise ValueError(f"Unsupported dtype '{model_config.dtype}'. Use one of: {supported_dtypes}.") from error

    pipeline_class = choose_pipeline_class(config)
    pipeline_kwargs = {
        "torch_dtype": torch_dtype,
    }
    if model_config.controlnet_model:
        pipeline_kwargs["controlnet"] = ControlNetModel.from_pretrained(
            model_config.controlnet_model,
            torch_dtype=torch_dtype,
        )

    pipeline = pipeline_class.from_single_file(
        model_config.base_model,
        **pipeline_kwargs,
    )
    pipeline.to(model_config.device)

    if model_config.lora_model:
        validate_lora_compatibility(model_config, pipeline_class)
        pipeline.load_lora_weights(model_config.lora_model)

    return pipeline


def fit_prompt_to_model(pipe: StableDiffusionPipeline, prompt_text: str) -> str:
    if not prompt_text:
        return ""

    tokenized = pipe.tokenizer(
        prompt_text,
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    return pipe.tokenizer.batch_decode(tokenized.input_ids, skip_special_tokens=True)[0]


def build_output_path(output_config: OutputConfig) -> Path:
    output_dir = Path(output_config.directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"{output_config.file_prefix}_{timestamp}.png"
    return output_dir / file_name


def build_conditioning_inputs(config: AppConfig, pipeline_class) -> dict:
    size = (config.generation.width, config.generation.height)
    conditioning_inputs = {}

    control_source = config.conditioning.control_image or config.conditioning.uv_mesh
    if control_source and is_controlnet_pipeline(pipeline_class):
        control_image = load_image(control_source, "RGB", size)
        control_image_key = "control_image" if is_img2img_pipeline(pipeline_class) or is_inpaint_pipeline(pipeline_class) else "image"
        conditioning_inputs[control_image_key] = control_image
        conditioning_inputs["controlnet_conditioning_scale"] = config.generation.controlnet_conditioning_scale

    if config.conditioning.reference_image and (is_img2img_pipeline(pipeline_class) or is_inpaint_pipeline(pipeline_class)):
        conditioning_inputs["image"] = load_image(config.conditioning.reference_image, "RGB", size)
        conditioning_inputs["strength"] = config.generation.image_strength

    if config.conditioning.mask_image and is_inpaint_pipeline(pipeline_class):
        conditioning_inputs["mask_image"] = load_image(config.conditioning.mask_image, "L", size)

    return conditioning_inputs


def generate_image(
    pipe,
    config: AppConfig,
    model_config: ModelConfig,
    generation_config: GenerationConfig,
):
    prompt = fit_prompt_to_model(pipe, generation_config.prompt)
    negative_prompt = fit_prompt_to_model(pipe, generation_config.negative_prompt)
    generator = torch.Generator(device=model_config.device).manual_seed(generation_config.seed)

    generation_kwargs = {
        "prompt": prompt,
        "negative_prompt": negative_prompt or None,
        "num_inference_steps": generation_config.steps,
        "guidance_scale": generation_config.guidance_scale,
        "width": generation_config.width,
        "height": generation_config.height,
        "generator": generator,
    }
    if model_config.lora_model:
        generation_kwargs["cross_attention_kwargs"] = {"scale": generation_config.lora_scale}

    generation_kwargs.update(build_conditioning_inputs(config, pipe.__class__))

    return pipe(**generation_kwargs).images[0]


def main() -> None:
    configure_runtime()
    config = load_config(CONFIG_PATH)
    validate_config(config)

    pipe = build_pipeline(config)
    image = generate_image(pipe, config, config.model, config.generation)
    output_path = build_output_path(config.output)
    image.save(output_path)


if __name__ == "__main__":
    main()
