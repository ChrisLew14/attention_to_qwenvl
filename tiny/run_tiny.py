"""Run the tiny Qwen3-VL-MoE.

Two modes (from the workspace root, after `source ~/envs/vlm/bin/activate`):

1. Real image (this is the one added for the screenshot):

       python -m tiny.run_tiny --image assets/real_1920x1068.png

   Add ``--attention`` to also print, for every decoder layer and head, the
   positions that the last query token attends to.

   The image is (re)sized to 1920x1068, pushed through the REAL Qwen3-VL
   processor shipped with the downloaded MLX-4bit checkpoint, and the
   resulting input_ids / pixel_values / image_grid_thw go through the tiny
   model. Weights are random, so the decoded token is meaningless; what you
   see is the real preprocessing and the real tensor flow.

2. Synthetic tiny demo (fast, no checkpoint needed):

       python -m tiny.run_tiny
"""

import argparse
import json
import os
import time

try:  # allow both "python -m tiny.run_tiny" and "python tiny/run_tiny.py"
    from .config import ModelConfig
    from .model import TinyQwen3VLMoE, topk_route
except ImportError:  # pragma: no cover
    from config import ModelConfig
    from model import TinyQwen3VLMoE, topk_route

import mlx.core as mx
from mlx.utils import tree_flatten

DEFAULT_MODEL_DIR = os.environ.get("VL_MODEL_DIR") or os.path.expanduser(
    "~/models/Qwen3-VL-20B-A3B-Instruct"
)
DEFAULT_PROMPT = "请用中文详细描述这张图片。"


def show(name: str, value) -> None:
    if hasattr(value, "shape"):
        print(f"  {name:<46s} {str(tuple(value.shape)):<22s} {value.dtype}")
    else:
        print(f"  {name:<46s} {value}")


def show_attention(details, top_k: int = 3) -> None:
    """Print what the last query of each layer/head attends to."""
    weights = details.get("attention_weights")
    if not weights:
        return
    print("\n== 注意力权重（每个头，最后一个 query 关注的位置）==")
    print(
        f"  {len(weights)} 层, 每层 shape = {tuple(weights[0].shape)} "
        "[batch, heads, seq, seq]"
    )
    for layer_idx, layer_weights in enumerate(weights):
        for head_idx in range(layer_weights.shape[1]):
            row = layer_weights[0, head_idx, -1].tolist()
            ranked = sorted(
                enumerate(row), key=lambda item: item[1], reverse=True
            )[:top_k]
            text = ", ".join(f"pos {pos} ({value:.3f})" for pos, value in ranked)
            print(f"  layer {layer_idx} head {head_idx}: {text}")


# ---------------------------------------------------------------------------
# 1. real image -> real processor -> tiny
# ---------------------------------------------------------------------------


def run_image(
    image_path: str, model_dir: str, prompt: str, show_attn: bool = False
) -> None:
    import numpy as np
    from PIL import Image

    # Importing the mlx-vlm model package installs its torch-free
    # Qwen3VLProcessor patch on transformers.AutoProcessor.
    import mlx_vlm.models.qwen3_vl_moe  # noqa: F401
    from transformers import AutoProcessor

    target = (1920, 1068)
    image = Image.open(image_path).convert("RGB")
    if image.size != target:
        print(f"resize {image.size[0]}x{image.size[1]} -> {target[0]}x{target[1]}")
        image = image.resize(target, Image.LANCZOS)

    print("== 真实图像 -> 真实 Qwen3-VL processor -> tiny ==")
    print(f"图像: {image.size[0]}x{image.size[1]}  ({image_path})")

    processor = AutoProcessor.from_pretrained(model_dir)
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    out = processor(text=[text], images=[image], return_tensors="np")

    def as_mx(value):
        return value if isinstance(value, mx.array) else mx.array(value)

    input_ids = as_mx(out["input_ids"]).astype(mx.int32)
    pixel_values = as_mx(out["pixel_values"]).astype(mx.float32)
    grid = as_mx(out["image_grid_thw"]).astype(mx.int32)

    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        model_cfg = json.load(f)
    vision_cfg = model_cfg["vision_config"]
    text_cfg = model_cfg["text_config"]

    # Start from the tiny config, then adopt the real checkpoint's *input
    # contract* so a real image can flow through: patch geometry, merge size,
    # vocabulary size and the four special token ids. Hidden sizes, depth,
    # experts etc. stay tiny.
    cfg = ModelConfig()
    cfg.vision_config.patch_size = int(vision_cfg["patch_size"])
    cfg.vision_config.temporal_patch_size = int(vision_cfg["temporal_patch_size"])
    cfg.vision_config.in_channels = int(vision_cfg["in_channels"])
    cfg.vision_config.spatial_merge_size = int(vision_cfg["spatial_merge_size"])
    cfg.vision_config.num_position_embeddings = int(
        vision_cfg["num_position_embeddings"]
    )
    cfg.text_config.vocab_size = int(text_cfg["vocab_size"])
    cfg.image_token_id = int(model_cfg["image_token_id"])
    cfg.video_token_id = int(model_cfg["video_token_id"])
    cfg.vision_start_token_id = int(model_cfg["vision_start_token_id"])
    cfg.vision_end_token_id = int(model_cfg["vision_end_token_id"])

    grid_list = grid.tolist()
    t, h, w = grid_list[0]
    merge = cfg.vision_config.spatial_merge_size
    num_patches = int(pixel_values.shape[0])
    n_image_tokens = t * (h // merge) * (w // merge)
    ids_np = np.array(input_ids)
    n_pad = int((ids_np == cfg.image_token_id).sum())

    print(f"processor: {type(processor).__name__}")
    print(f"image_processor: {type(processor.image_processor).__name__}")
    print(f"chat template 结尾: {text[-90:]!r}")
    print(f"image_grid_thw = {grid_list}  (t, h, w，patch 网格)")
    print(
        f"pixel_values = {tuple(pixel_values.shape)}  "
        f"(每行 C*T*P*P = {int(pixel_values.shape[1])})"
    )
    print(
        f"patch 数 {num_patches} -> merge({merge}x{merge}) 后 "
        f"视觉 token {n_image_tokens} 个"
    )
    print(
        f"input_ids = {tuple(input_ids.shape)}, "
        f"image_pad 数量 {n_pad}（与视觉 token 数一致: {n_pad == n_image_tokens}）"
    )
    print(
        f"tiny: vision {cfg.vision_config.depth} 层/文本 "
        f"{cfg.text_config.num_hidden_layers} 层/"
        f"{cfg.text_config.num_experts} 专家选 {cfg.text_config.num_experts_per_tok}"
        "（随机权重）"
    )
    assert n_pad == n_image_tokens

    model = TinyQwen3VLMoE(cfg)
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in tree_flatten(model.parameters()))
    print(f"tiny 参数量: {n_params:,}（vocab 放大到 {cfg.text_config.vocab_size}）")

    t0 = time.perf_counter()
    logits, details = model(
        input_ids,
        pixel_values=pixel_values,
        image_grid_thw=grid,
        return_details=True,
        logits_to_keep=1,
        return_attention=show_attn,
    )
    mx.eval(logits)
    elapsed = time.perf_counter() - t0

    print("\n== tiny 内部（真实图像数据） ==")
    show("pixel_values", pixel_values)
    show("PatchMerger 输出（视觉 token）", details["vision_merged"])
    for i, feature in enumerate(details["deepstack"]):
        show(f"DeepStack[{i}]（ViT 第 {i} 层后）", feature)
    show("position_ids [3, 1, L]", details["position_ids"])
    print(
        "  position_ids 各轴最大值:",
        [int(details["position_ids"][axis].max().item()) for axis in range(3)],
    )
    show("inputs_embeds（图像 token 已替换）", details["inputs_embeds"])
    show("hidden_states（decoder + DeepStack）", details["hidden_states"])
    show("logits（只算最后 1 个位置）", logits)
    image_positions = details["image_positions"].tolist()
    print(
        f"  图像 token 位置: {len(image_positions)} 个, "
        f"第一个 {image_positions[0]}, 最后一个 {image_positions[-1]}"
    )
    diff = mx.max(
        mx.abs(
            details["inputs_embeds"][0, details["image_positions"], :]
            - details["vision_merged"]
        )
    )
    print("  图像嵌入替换误差（应为 0）:", float(diff))
    assert float(diff) == 0.0
    assert tuple(details["position_ids"].shape) == (3, 1, int(input_ids.shape[1]))
    assert n_pad == details["vision_merged"].shape[0]

    top_id = int(mx.argmax(logits[0, -1], axis=-1).item())
    print(f"  最后位置 argmax token: {top_id} -> {processor.tokenizer.decode([top_id])!r}")
    print(f"  forward 耗时: {elapsed:.2f}s")
    print("  tiny 权重是随机的，这个 token 没有语义；真实语义要用 4bit 权重跑 mlx-vlm。")
    show_attention(details)
    print("\nOK")


# ---------------------------------------------------------------------------
# 2. synthetic tiny demo
# ---------------------------------------------------------------------------


def run_synthetic(show_attn: bool = False) -> None:
    mx.random.seed(0)
    cfg = ModelConfig()
    model = TinyQwen3VLMoE(cfg)
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in tree_flatten(model.parameters()))

    vision = cfg.vision_config
    text = cfg.text_config

    # One synthetic image: t=1, h=4, w=4 patches (in patch units, before merge).
    grid = mx.array([[1, 4, 4]], dtype=mx.int32)
    num_patches = 1 * 4 * 4
    patch_dim = (
        vision.in_channels
        * vision.temporal_patch_size
        * vision.patch_size
        * vision.patch_size
    )
    pixel_values = mx.random.normal((num_patches, patch_dim))
    n_image_tokens = num_patches // (vision.spatial_merge_size**2)

    input_ids_list = (
        [1, 2, 3, 4, 5, cfg.vision_start_token_id]
        + [cfg.image_token_id] * n_image_tokens
        + [cfg.vision_end_token_id, 6, 7, 8]
    )
    input_ids = mx.array([input_ids_list], dtype=mx.int32)

    print("== 0. 模型与输入 ==")
    print(f"  参数量（随机权重）                  {n_params:,}")
    print(f"  grid_thw (t,h,w, patch 单位)        {grid.tolist()}")
    print(f"  patch 数 / 合并后视觉 token 数      {num_patches} / {n_image_tokens}")
    print(f"  input_ids ({len(input_ids_list)} tokens)   {input_ids_list}")
    print(
        f"  text: {text.num_hidden_layers} 层, hidden={text.hidden_size}, "
        f"{text.num_experts} 专家选 {text.num_experts_per_tok}, "
        f"{text.num_attention_heads}/{text.num_key_value_heads} = GQA"
    )
    print(
        f"  vision: {vision.depth} 层, hidden={vision.hidden_size}, "
        f"patch={vision.patch_size}, merge={vision.spatial_merge_size}, "
        f"deepstack={vision.deepstack_visual_indexes}"
    )

    print("\n== 1. 视觉塔 ==")
    vt = model.vision_tower
    show("pixel_values [patch, C*T*P*P]", pixel_values)
    patches = vt.patch_embed(pixel_values)
    show("PatchEmbed (Conv3d 2x4x4) -> patch 向量", patches)
    pos_embeds = vt.fast_pos_embed_interpolate(grid)
    show("学习位置嵌入 + 双线性插值（merge 序）", pos_embeds)
    rotary = vt.rot_pos_emb(grid)
    show("视觉 2D RoPE 频率 (h 与 w 拼接)", rotary)
    vision_merged, deepstack = vt(pixel_values, grid)
    show("主 PatchMerger -> 视觉 token (out_hidden)", vision_merged)
    for i, feature in enumerate(deepstack):
        show(f"DeepStack[{i}] <- ViT 第 {vt.deepstack_visual_indexes[i]} 层后", feature)

    print("\n== 2. MRoPE 三维位置 ==")
    position_ids = model.get_mrope_position_ids(input_ids, grid)
    show("position_ids [3, 1, L]", position_ids)
    print("  t 轴:", position_ids[0, 0].tolist())
    print("  h 轴:", position_ids[1, 0].tolist())
    print("  w 轴:", position_ids[2, 0].tolist())
    expected = [
        [0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 8, 9, 10, 11],
        [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 9, 10, 11],
        [0, 1, 2, 3, 4, 5, 6, 7, 6, 7, 8, 9, 10, 11],
    ]
    assert position_ids.tolist() == [[expected[0]], [expected[1]], [expected[2]]]
    print("  与手工推导一致: OK")

    print("\n== 3. MoE 路由（单独演示） ==")
    gate = model.language_model.layers[0].mlp.gate
    sample = mx.random.normal((3, text.hidden_size))
    router_logits = gate(sample)
    inds, scores = topk_route(
        router_logits, text.num_experts_per_tok, text.norm_topk_prob
    )
    show("router logits", router_logits)
    show("top-k 专家索引", inds)
    show("top-k 权重", scores)
    print("  每 token 权重和:", mx.sum(scores, axis=-1).tolist())
    assert float(mx.max(mx.abs(mx.sum(scores, axis=-1) - 1.0))) < 1e-5

    print("\n== 4. 整模型前向 ==")
    logits, details = model(
        input_ids,
        pixel_values=pixel_values,
        image_grid_thw=grid,
        return_details=True,
        return_attention=show_attn,
    )
    mx.eval(logits)
    show("inputs_embeds（图像 token 已替换）", details["inputs_embeds"])
    show("hidden_states（decoder + DeepStack）", details["hidden_states"])
    show("logits (lm_head)", logits)
    show("causal attention mask", details["attention_mask"])
    diff = mx.max(
        mx.abs(
            details["inputs_embeds"][0, details["image_positions"], :] - vision_merged
        )
    )
    print("  图像嵌入替换误差（应为 0）:", float(diff))
    assert float(diff) == 0.0
    next_id = int(mx.argmax(logits[0, -1], axis=-1).item())
    print(f"  最后位置 argmax token id: {next_id}（随机权重，无意义）")
    assert tuple(logits.shape) == (1, len(input_ids_list), text.vocab_size)
    show_attention(details)
    print("\nOK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image",
        default=None,
        help="真实图片路径；不给则跑合成数据演示",
    )
    parser.add_argument(
        "--model-dir",
        default=DEFAULT_MODEL_DIR,
        help="含 processor/config 的本地模型目录（默认 VL_MODEL_DIR 或 ~/models/Qwen3-VL-20B-A3B-Instruct）",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--attention",
        action="store_true",
        help="打印每层/每个头最后 1 个 query 的注意力分布",
    )
    args = parser.parse_args()
    if args.image:
        run_image(
            args.image,
            os.path.expanduser(args.model_dir),
            args.prompt,
            show_attn=args.attention,
        )
    else:
        run_synthetic(show_attn=args.attention)


if __name__ == "__main__":
    main()
