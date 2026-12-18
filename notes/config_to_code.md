# config.json ↔ 代码对照（Qwen3-VL-30B-A3B-Instruct）

对照的三份代码：

- **真实配置**：`~/models/Qwen3-VL-20B-A3B-Instruct/config.json`（目录名有偏差，README 与 config 表明是 30B-A3B）
- **MLX 实现（机器上实际执行的）**：mlx-vlm 0.7.12，见 `vendor/mlx_vlm_ref/`
- **Transformers 参考实现（语义基准）**：transformers 5.22.2，见
  `~/envs/vlm/lib/python3.15/site-packages/transformers/models/qwen3_vl_moe/modeling_qwen3_vl_moe.py`

> transformers 这一份是 `modular_qwen3_vl_moe.py` 生成的完整文件；`modular`
> 里能看到它继承了 `qwen3_vl`（视觉/公共部分）与 `qwen3_moe`（MoE decoder）。
> 文件名、行号以本机安装的 5.22.2 为准。

## 顶层

| `config.json` 字段 | 本模型的值 | 含义 | mlx-vlm（`vendor/mlx_vlm_ref/...`） | transformers |
|---|---|---|---|---|
| `architectures` | `Qwen3VLMoeForConditionalGeneration` | 顶层模型类 | `models/qwen3_vl_moe/qwen3_vl_moe.py:35` `Model` | `modeling_qwen3_vl_moe.py:1437` |
| `model_type` | `qwen3_vl_moe` | 决定加载哪个实现 | `models/qwen3_vl_moe/config.py:76`；`utils.py:203-280` 按 model_type 导入 `models.<type>` | `transformers/models/auto/modeling_auto.py` 的映射 |
| `image_token_id` | 151655 | 文本序列里图像占位 token | `qwen3_vl_moe.py` 的 `merge_input_ids_with_image_features` | `Qwen3VLMoeModel.forward` |
| `video_token_id` | 151656 | 视频占位 token | 同上（tiny 未实现视频） | 同上 |
| `vision_start_token_id` / `vision_end_token_id` | 151652 / 151653 | 视觉块起止（`get_rope_index` 用它找图像块） | `language.py:325` `get_rope_index` | `modeling_qwen3_vl_moe.py:1037` |

## 文本（`text_config`）

| 字段 | 值 | 含义 | mlx-vlm | transformers |
|---|---|---|---|---|
| `hidden_size` | 2048 | 文本 hidden | `language.py`（`Attention`/`DecoderLayer` 中的 `dim`） | `modeling_qwen3_vl_moe.py` |
| `num_hidden_layers` | 48 | Decoder 层数 | `language.py:215` `self.layers` | `:824` `Qwen3VLMoeTextModel` |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | 32 / 4 / 128 | GQA | `language.py:44` `Attention` | `:228` `Qwen3VLMoeTextAttention` |
| `rms_norm_eps` | 1e-6 | RMSNorm | `nn.RMSNorm` | `Qwen3VLMoeTextRMSNorm` |
| `rope_theta` | 5000000 | RoPE 基频 | `rope_utils.py` | `Qwen3VLMoeTextRotaryEmbedding` |
| `rope_scaling.mrope_section` | [24, 20, 20] | 三轴频率槽位（和为 head_dim/2=64） | `rope_utils.py:512` `_interleaved_position_selector` | `modeling_qwen3_vl_moe.py:753` |
| `rope_scaling.mrope_interleaved` | true | 交错式三维位置 | `Qwen3VLMoERotaryEmbedding`（`language.py:23`） | 同上 |
| `num_experts` / `num_experts_per_tok` | 128 / 8 | MoE 路由（top-8） | `language.py:134` `Qwen3VLMoESparseMoeBlock` → `switch_layers.py:233` `SwitchGLU` | `:124` Router、`:143` SparseMoeBlock |
| `moe_intermediate_size` | 768 | 每个专家的中间维度 | `SwitchGLU` 的 `intermediate_size` | `:85` `Qwen3VLMoeTextExperts` |
| `intermediate_size` | 6144 | 仅非 MoE 层用（本模型 `mlp_only_layers=[]`，全为 MoE） | `DecoderLayer` 的 dense 分支 | 同上 |
| `norm_topk_prob` | true | top-8 权重归一化 | `language.py:134`（softmax → topk → 归一化） | `:124` Router |
| `decoder_sparse_step` / `mlp_only_layers` | 1 / [] | 哪些层用 MoE | `language.py:175` 的分支 | `:318` DecoderLayer |
| `vocab_size` | 151936 | 词表 | `language.py:312` `lm_head` | ForConditionalGeneration |

## 视觉（`vision_config`）

| 字段 | 值 | 含义 | mlx-vlm | transformers |
|---|---|---|---|---|
| `depth` | 27 | ViT 层数 | `vision.py:189` `VisionModel` 的 `blocks` | `:647` `Qwen3VLMoeVisionModel` |
| `hidden_size` | 1152 | ViT 隐藏维度 | 同上 | 同上 |
| `intermediate_size` | 4304 | ViT FFN 维度 | `vision.py:159` `MLP` | 同上 |
| `num_heads` | 16 | ViT 注意力头数 | `vision.py:120` `Attention` | 同上 |
| `patch_size` | 16 | 空间 patch | `vision.py:63` `PatchEmbed`（`Conv3d`） | `:611` `Qwen3VLMoeVisionPatchEmbed` |
| `temporal_patch_size` | 2 | 时间 patch | 同上 | 同上 |
| `in_channels` | 3 | RGB | 同上 | 同上 |
| `spatial_merge_size` | 2 | 2×2 合并成一个视觉 token | `vision.py:100` `PatchMerger`（hidden×4） | `:631` `Qwen3VLMoeVisionPatchMerger` |
| `num_position_embeddings` | 2304 | 学习位置表（48×48） | `vision.py:288` 插值 | 同上（`nn.Embedding`） |
| `out_hidden_size` | 2048 | 合并后视觉 token 维度（= 文本 hidden） | 同上 | 同上 |
| `deepstack_visual_indexes` | [8, 16, 24] | 取哪些 ViT 层的特征做 DeepStack | `vision.py:189` 中的 `deepstack_merger_list`；`language.py:276` `_deepstack_process` | `modeling_qwen3_vl_moe.py:729-745`、`:932-939` |

## 一次前向的数据流

```
input_ids (含 <|image_pad|>)
        │
        ├─ pixel_values + grid_thw
        │        └─ PatchEmbed(Conv3d 2×16×16) → 27 × ViT blocks
        │                ├─ 第 8/16/24 层 → deepstack merger ×3
        │                └─ 最后一层 → 主 merger → 视觉 token (2048d)
        ├─ embed_tokens(input_ids)
        ├─ 用视觉 token 替换 <|image_pad|> 位置的 embedding
        ├─ get_rope_index → 3 轴 position_ids
        └─ 48 × DecoderLayer（GQA + interleaved MRoPE + MoE）
                ├─ 前 3 层后分别加上 3 份 DeepStack 特征（图像 token 位置）
                └─ norm → lm_head → logits
```

## 读 MLX 实现 vs 读 transformers 参考实现

相同（语义）：PatchEmbed 的 Conv3d 核、2×2 merger、DeepStack 索引与注入位置、
三维 MRoPE 的 section/交错方式、q/k RMSNorm、GQA、MoE 的 softmax→top-k→
重归一化、eos/token id。

不同（工程）：transformers 用 PyTorch 的 SDPA/flash 派发与 `DynamicCache`；mlx-vlm
用 `mx.fast`/自带的 mask 构造与 KV cache；MLX 多了量化层（`nn.quantize` 后的
`scales`/`biases`）和权重名转换（`sanitize`：`model.visual.*` → `vision_tower.*`，
`gate_up_proj` 拆成 `gate_proj`/`up_proj` 等）；transformers 用 cu_seqlens
打包视觉序列，MLX 用 `mx.split` 分帧。

## tiny 版的取舍（`tiny/`）

保留：Conv3d patch embed、位置插值、2D vision RoPE、ViT block、2×2 merger、
DeepStack、interleaved MRoPE、GQA + q/k norm、MoE（top-k + SwiGLU）、
DeepStack 注入、因果 mask、lm_head。

`tiny/model.py` 的 `TextAttention` 与真实实现同构，额外提供 `return_attn=True`
返回 `[batch, heads, seq, seq]` 的 softmax 权重；顶层 `TinyQwen3VLMoE` 用
`return_attention=True`（配 `return_details=True`）把每层权重放进
`details["attention_weights"]`。纯注意力本体见 `tiny/learn_attention.py`。

简化/去掉：单 batch、只有图像、没有视频；没有权重加载/量化、KV cache、
generate 循环、processor/chat template、分片、融合 kernel。视觉注意力使用
每帧独立的非因果注意力（与 mlx-vlm 相同，真实实现还依赖 `ensure_fused_sdpa`）。
`tiny/config.py` 里的数值全部缩小，但字段名与真实 config 一一对应。
