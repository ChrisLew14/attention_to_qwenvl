#!/usr/bin/env python
"""Print the module tree and parameter shapes of the real MLX model.

Example:
    source ~/envs/vlm/bin/activate
    export VL_MODEL_DIR=~/models/Qwen3-VL-30B-A3B-Instruct-4bit
    python scripts/inspect_model.py --filter layers.0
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
    parser.add_argument("--filter", default="", help="只显示名字包含该子串的条目")
    parser.add_argument("--no-modules", action="store_true")
    parser.add_argument("--no-params", action="store_true")
    args = parser.parse_args()

    if not args.model:
        raise SystemExit("请用 --model 或环境变量 VL_MODEL_DIR 指定 MLX 模型目录")

    from mlx.utils import tree_flatten
    from mlx_vlm import load

    model, _processor = load(args.model)
    print(f"模型类: {type(model).__name__}")

    if not args.no_modules:
        print("\n== modules ==")
        for name, module in model.named_modules():
            if args.filter and args.filter not in name:
                continue
            print(f"{name:<66s} {type(module).__name__}")

    if not args.no_params:
        print("\n== parameters ==")
        total = 0
        for name, value in tree_flatten(model.parameters()):
            total += value.size
            if args.filter and args.filter not in name:
                continue
            print(f"{name:<82s} {str(tuple(value.shape)):<22s} {value.dtype}")
        print(f"\n参数量合计: {total:,}")


if __name__ == "__main__":
    main()
