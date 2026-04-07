

def parse_args():
    parser = argparse.ArgumentParser(description="LoRA sampler ablation study")
    parser.add_argument("--model", required=True, help="Path to base SD model")
    parser.add_argument("--lora", required=True, help="Path to LoRA .safetensors file")
    parser.add_argument("--prompt", required=True, help="Positive prompt")
    parser.add_argument("--negative_prompt", default="", help="Negative prompt")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--seed", type=int, default=3372287738, help="Random seed")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument(
        "--samplers", nargs="+", default=None,
        help=f"Samplers to test. Options: {list(SAMPLERS.keys())}"
    )
    parser.add_argument(
        "--strengths", nargs="+", type=float, default=None,
        help="LoRA strength values (e.g. 0.1 0.2 ... 1.0)"
    )
    parser.add_argument(
        "--steps", nargs="+", type=int, default=None,
        help="Inference step counts (e.g. 20 30 40 50)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ablation(
        model_path=args.model,
        lora_path=args.lora,
        positive_prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        output_dir=args.output,
        seed=args.seed,
        lora_strengths=args.strengths,
        step_values=args.steps,
        samplers=args.samplers,
        width=args.width,
        height=args.height,
    )
