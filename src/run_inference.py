"""
Run inference with a trained LoRA model.

Usage:
    python src/run_inference.py \
        --model path/to/base_model \
        --lora path/to/lora.safetensors \
        --prompt "your prompt here" \
        --strength 0.8 \
        --steps 30 \
        --output output.png
"""

import torch
import argparse
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from pathlib import Path


def run_inference(
    model_path: str,
    lora_path: str,
    prompt: str,
    negative_prompt: str = "",
    lora_strength: float = 0.8,
    steps: int = 30,
    guidance_scale: float = 7.5,
    width: int = 512,
    height: int = 512,
    seed: int = None,
    output_path: str = "output.png",
):
    print(f"Loading model from {model_path}...")
    pipeline = StableDiffusionPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to("cuda")

    # Default to DPM++ 2M Karras — best general quality from ablation study
    pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
        pipeline.scheduler.config,
        use_karras_sigmas=True,
    )

    print(f"Loading LoRA from {lora_path} at strength {lora_strength}...")
    pipeline.load_lora_weights(lora_path)
    pipeline.fuse_lora(lora_scale=lora_strength)
    pipeline.enable_attention_slicing()

    generator = None
    if seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(seed)

    print("Generating image...")
    image = pipeline(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
        generator=generator,
    ).images[0]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    print(f"Saved to {output_path}")
    return image


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with a LoRA model")
    parser.add_argument("--model", required=True, help="Path to base SD model")
    parser.add_argument("--lora", required=True, help="Path to LoRA .safetensors")
    parser.add_argument("--prompt", required=True, help="Positive prompt")
    parser.add_argument("--negative_prompt", default="", help="Negative prompt")
    parser.add_argument("--strength", type=float, default=0.8, help="LoRA strength")
    parser.add_argument("--steps", type=int, default=30, help="Inference steps")
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default="output.png", help="Output image path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(
        model_path=args.model,
        lora_path=args.lora,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        lora_strength=args.strength,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        width=args.width,
        height=args.height,
        seed=args.seed,
        output_path=args.output,
    )
