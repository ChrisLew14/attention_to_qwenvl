#!/usr/bin/env python
"""Run the real Qwen3-VL-MoE MLX 4bit model through the installed mlx-vlm.

This is the "production path"; it contains no model code. For the model
itself see vendor/mlx_vlm_ref/ (reading) and tiny/ (hand-written miniature).

Example:
    source ~/envs/vlm/bin/activate
    export VL_MODEL_DIR=~/models/Qwen3-VL-30B-A3B-Instruct-4bit
    python scripts/run_vl.py --image test.png --prompt "请描述这张图"
"""

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=os.environ.get("VL_MODEL_DIR"),
        help="本地 MLX 4bit 模型目录；默认取环境变量 VL_MODEL_DIR",
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", default="请用中文详细描述这张图片。")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    if not args.model:
        raise SystemExit("请用 --model 或环境变量 VL_MODEL_DIR 指定 MLX 模型目录")

    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    model, processor = load(args.model)
    config = load_config(args.model)
    prompt = apply_chat_template(processor, config, args.prompt, num_images=1)
    result = generate(
        model,
        processor,
        prompt,
        image=args.image,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        verbose=True,
    )
    print("\n===== 输出 =====")
    print(getattr(result, "text", result))


if __name__ == "__main__":
    main()
