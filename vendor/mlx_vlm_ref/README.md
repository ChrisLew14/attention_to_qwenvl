# mlx_vlm_ref —— 只读参考镜像

来源：本机已安装的 **mlx-vlm 0.7.12**（MIT 许可，见 `LICENSE`）

```
/Users/chris/envs/vlm/lib/python3.15/site-packages/mlx_vlm
```

## 这个目录是什么

从上面这个包里拷出来的、与 qwen3_vl_moe 直接相关的源码快照，用于阅读和
批注。**它不是独立可运行的工程**：文件里的相对 import（例如
`from ..base import ...`）仍然指向已安装的 `mlx_vlm` 包；模型加载还依赖
包里的 `utils.load()`、权重加载/量化、processor 和 generate 循环。

要运行真实模型，请继续用已安装的 mlx-vlm（见根目录 README）。

## 文件清单

| 文件 | 内容 |
|---|---|
| `models/qwen3_vl_moe/qwen3_vl_moe.py` | 顶层 `Model`：视觉塔 + 语言模型、图像 token 替换、`get_rope_index`、权重名转换 |
| `models/qwen3_vl_moe/language.py` | `Attention`（GQA + q/k norm）、MoE、`DecoderLayer`、`LanguageModel`、`get_rope_index` |
| `models/qwen3_vl_moe/vision.py` | `PatchEmbed`、位置嵌入插值、2D RoPE、ViT block、`PatchMerger`、DeepStack |
| `models/qwen3_vl_moe/config.py` | `VisionConfig` / `TextConfig` / `ModelConfig` 数据类 |
| `models/qwen3_vl/config.py`、`processing_qwen3_vl.py` | 共享配置字段与输入处理（图像/视频 → patch 与 token） |
| `models/base.py` | mask、SDPA 封装、`LanguageModelOutput` 等公共工具 |
| `models/cache.py`、`mlp.py`、`switch_layers.py` | KV cache、SwiGLU、`SwitchGLU`（MoE 专家计算） |
| `models/rope_utils.py` | MRoPE（interleaved selector）与旋转工具 |

## 建议的阅读顺序

1. `config.py`：先看 `ModelConfig` 的字段，和真实 `config.json` 对应。
2. `vision.py`：`PatchEmbed` → `VisionModel.__call__`（含 DeepStack）。
3. `qwen3_vl_moe.py`：顶层 `Model`，看图像 token 如何被视觉特征替换。
4. `language.py`：`Attention`、MoE、`LanguageModel.__call__`（含 `_deepstack_process`）。
5. `rope_utils.py` 的 `MRoPERotaryEmbedding` 与 `_interleaved_position_selector`。

字段 ↔ 代码的对照表见 `notes/config_to_code.md`。
