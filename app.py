"""
Gradio interface for LoRA inference.
Run with: python app.py
"""

import torch
import gradio as gr
from diffusers import (
    StableDiffusionPipeline,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    PNDMScheduler,
    UniPCMultistepScheduler,
)

SAMPLERS = {
    "DPM++ 2M Karras (recommended)": lambda cfg: DPMSolverMultistepScheduler.from_config(
        cfg, use_karras_sigmas=True
    ),
    "DPM++ 2M SDE Karras": lambda cfg: DPMSolverMultistepScheduler.from_config(
        cfg, algorithm_type="sde-dpmsolver++", use_karras_sigmas=True
    ),
    "DDIM": lambda cfg: DDIMScheduler.from_config(cfg),
    "Euler a": lambda cfg: EulerAncestralDiscreteScheduler.from_config(cfg),
    "PLMS": lambda cfg: PNDMScheduler.from_config(cfg),
    "UniPC": lambda cfg: UniPCMultistepScheduler.from_config(cfg),
}

pipeline = None
current_model = None
current_lora = None


def load_pipeline(model_path, lora_path, lora_strength, sampler_name):
    global pipeline, current_model, current_lora

    if pipeline is None or model_path != current_model or lora_path != current_lora:
        if pipeline is not None:
            del pipeline
            torch.cuda.empty_cache()

        pipeline = StableDiffusionPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            safety_checker=None,
        ).to("cuda")

        pipeline.load_lora_weights(lora_path)
        current_model = model_path
        current_lora = lora_path

    pipeline.scheduler = SAMPLERS[sampler_name](pipeline.scheduler.config)
    pipeline.fuse_lora(lora_scale=lora_strength)
    pipeline.enable_attention_slicing()

    return pipeline


def generate(
    model_path, lora_path, positive_prompt, negative_prompt,
    lora_strength, steps, guidance_scale, width, height,
    sampler_name, seed, use_seed
):
    if not model_path or not lora_path:
        return None, "Please provide both model and LoRA paths."
    if not positive_prompt:
        return None, "Please enter a prompt."

    try:
        pipe = load_pipeline(model_path, lora_path, lora_strength, sampler_name)

        generator = None
        if use_seed:
            generator = torch.Generator(device="cuda").manual_seed(int(seed))

        image = pipe(
            prompt=positive_prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=int(steps),
            guidance_scale=guidance_scale,
            width=int(width),
            height=int(height),
            generator=generator,
        ).images[0]

        return image, "Done."
    except Exception as e:
        return None, f"Error: {str(e)}"


with gr.Blocks(title="LoRA Inference") as demo:
    gr.Markdown("# LoRA Inference\nLoad a Stable Diffusion base model and a trained LoRA to generate images.")

    with gr.Row():
        with gr.Column():
            model_path = gr.Textbox(label="Base model path", placeholder="path/to/stable-diffusion-v1-5")
            lora_path = gr.Textbox(label="LoRA path (.safetensors)", placeholder="path/to/lora.safetensors")
            positive_prompt = gr.Textbox(label="Positive prompt", lines=3)
            negative_prompt = gr.Textbox(label="Negative prompt", lines=2,
                value="easynegative, verybadimagenegative_v1.3, bad-hands-5")

            with gr.Row():
                lora_strength = gr.Slider(0.1, 1.0, value=0.8, step=0.1, label="LoRA strength")
                steps = gr.Slider(10, 80, value=30, step=5, label="Steps")

            with gr.Row():
                guidance_scale = gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="Guidance scale")
                sampler = gr.Dropdown(list(SAMPLERS.keys()), value=list(SAMPLERS.keys())[0], label="Sampler")

            with gr.Row():
                width = gr.Dropdown([256, 512, 768, 1024], value=512, label="Width")
                height = gr.Dropdown([256, 512, 768, 1024], value=512, label="Height")

            with gr.Row():
                use_seed = gr.Checkbox(label="Use fixed seed", value=True)
                seed = gr.Number(value=3372287738, label="Seed")

            generate_btn = gr.Button("Generate", variant="primary")

        with gr.Column():
            output_image = gr.Image(label="Output", type="pil")
            status = gr.Textbox(label="Status", interactive=False)

    generate_btn.click(
        fn=generate,
        inputs=[model_path, lora_path, positive_prompt, negative_prompt,
                lora_strength, steps, guidance_scale, width, height,
                sampler, seed, use_seed],
        outputs=[output_image, status],
    )

if __name__ == "__main__":
    demo.launch(share=False)
