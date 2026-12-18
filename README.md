# Qwen3-VL 学习工作区

目标：从「程序入口 → 框架函数 → 模型参数 → 推理 → 输出」这条熟悉的链路出发，
把 Qwen3-VL-MoE 的**模型结构**读透，并有一份可以随时运行的轻量对照实现。

## 环境

```bash
source ~/envs/vlm/bin/activate
# Python 3.15.0, mlx 0.32.4, mlx-vlm 0.7.12, transformers 5.22.2, torch 2.15.0
```

## 目录

```
qwen3_vl_ws/
├─ tiny/                     手写轻量版（仅依赖 mlx，随机权重即可运行）
│  ├─ config.py              缩小版 config（字段名与真实 config 一致）
│  ├─ learn_attention.py     独立的多头注意力（MHA/GQA/MQA），建议从这里开始
│  ├─ learn_single_head.py   单头注意力的训练+推理：按 key 检索 value，看 Q/K/V 分工
│  ├─ model.py               视觉塔 / MRoPE / GQA / MoE / DeepStack / lm_head
│  └─ run_tiny.py            逐步打印 shape 的运行入口
├─ vendor/mlx_vlm_ref/       mlx-vlm 0.7.12 的只读源码镜像（不是独立工程）
├─ scripts/
│  ├─ run_vl.py              真实 4bit 模型的最小入口（用已装 mlx-vlm）
│  └─ inspect_model.py       打印真实模型的模块树与参数 shape
├─ assets/real_1920x1068.png 真实截图（已缩放到 1920x1068）
└─ notes/config_to_code.md   真实 config 字段 ↔ 两份代码的对照表
```

## 快速开始

### 0) 先只看注意力（推荐起点，无需下载权重）

```bash
source ~/envs/vlm/bin/activate
python -m tiny.learn_attention
```

`learn_attention.py` 把 Qwen3-VL 注意力里的“纯注意力”抽出来：投影 → 分头 →
`softmax(QKᵀ/√D)V` → 合并 → `o_proj`，不含 RoPE/RMSNorm/MoE。运行时会打印每步
shape、与逐头循环及 NumPy 参考实现的数值校验、causal mask 效果，以及
MHA/GQA/MQA 的参数对比和“GQA = KV 权重绑定的 MHA”的等价验证。

### 0b) 单头注意力的训练与推理（无需下载权重）

```bash
source ~/envs/vlm/bin/activate
python -m tiny.learn_single_head
```

任务：上下文是 4 张卡片（每个 card 是一个独立 token，对应一个 `(key, value)` 对，
含义由 embedding 从数据中学，顺序打乱），最后跟一个 query key，模型要输出该 key
对应的 value token。模型只有 embedding + **一个 attention head** + linear 分类器，
训练只给最终答案。

脚本会打印：Q/K/V 的形状与含义 → 训练过程（几步内准确率到 100%）→ 推理时
`q·k/√d` 与 attention 权重表 → 只换 query 看权重转移（Q/K 的作用）→ 只交换 V
看输出跟着变而权重不变（V 的作用）。

### 1) 轻量教学模型（无需下载权重，秒级）

```bash
source ~/envs/vlm/bin/activate
python -m tiny.run_tiny
```

输出会依次显示：patch 嵌入 → 位置嵌入/视觉 RoPE → 视觉 token 与 DeepStack →
MRoPE 三维位置 → MoE 路由 → 替换图像 token 后的 embedding → logits。
加 `--attention` 会额外打印每层/每个头最后一个 query 关注的位置及其权重。

### 1b) 真实图像走一遍 tiny（真实 processor + 随机权重）

```bash
source ~/envs/vlm/bin/activate
python -m tiny.run_tiny --image assets/real_1920x1068.png
```

脚本会把图像缩放到 1920×1068，用下载模型里的 Qwen3-VL processor 得到真实的
`input_ids` / `pixel_values` / `image_grid_thw`，再喂给 tiny。tiny 会临时采用
真实 checkpoint 的输入契约（patch=16、merge=2、vocab=151936、四个特殊 token id），
但层数/隐藏维度/专家数仍是缩小版，权重是随机的——所以它验证的是**数据流**，
末尾解码出的 token 没有语义。实测该图经 processor 变为：
`grid_thw=[[1, 66, 120]]`、`pixel_values=(7920, 1536)`、视觉 token 1980 个、
`input_ids=(1, 1998)`。

### 2) 真实 4bit 模型（用下好的 MLX 版）

```bash
source ~/envs/vlm/bin/activate
export VL_MODEL_DIR=~/models/<你的 Qwen3-VL-30B-A3B-Instruct-4bit 目录>

# 预备一张测试图
python -c "from PIL import Image; Image.new('RGB',(256,256),(180,30,30)).save('test.png')"

# 入口 A：mlx-vlm 自带 CLI
mlx_vlm.generate --model "$VL_MODEL_DIR" --prompt "请描述这张图" \
  --image test.png --max-tokens 128 --temperature 0.0

# 入口 B：最小 Python 脚本
python scripts/run_vl.py --image test.png --prompt "请描述这张图"

# 看结构
python scripts/inspect_model.py --filter layers.0
```

`scripts/run_vl.py` 本身**不包含任何模型定义**：它只是 load → chat template →
generate。层的代码在 `vendor/mlx_vlm_ref/`（已装 mlx-vlm 的镜像）里。

### 3) 只读镜像（`vendor/mlx_vlm_ref/`）

从已安装的 mlx-vlm 0.7.12（MIT）拷出的 `qwen3_vl_moe` 核心代码及其依赖，
用于阅读/批注。相对 import 仍指向已安装的 `mlx_vlm`，所以它**不能独立运行**；
运行仍用已装库。字段对照见 `notes/config_to_code.md`。

## 学习路线建议

1. 读/跑 `tiny/learn_attention.py`：纯 MHA，然后把 `num_kv_heads` 改成 1 或
   `num_heads` 观察 MQA/GQA 的变化。
2. 跑 `python -m tiny.learn_single_head`：用单头注意力做一个小训练任务，
   通过“换 query”和“换 V”两个对照实验，确认 Q/K 决定权重、V 决定内容。
3. 再跑 `python -m tiny.run_tiny`（可加 `--attention`），对照输出看每一段 shape；
   读 `tiny/model.py` 的 `TextAttention` 时，把本文件的内容当“骨架”，
   把 MRoPE、q/k RMSNorm、GQA、causal mask 当作 Qwen 的增量。
4. 读 `notes/config_to_code.md`，拿真实 `config.json` 的每个字段去定位代码。
5. 读 `vendor/.../vision.py`：PatchEmbed → 位置插值 → 2D RoPE → ViT → DeepStack → merger。
6. 读 `vendor/.../language.py`：MRoPE → GQA attention → MoE → DeepStack 注入。
7. 读 `vendor/.../qwen3_vl_moe.py`：图像 token 如何替换、顶层组装。
8. 对照 transformers 的 `modeling_qwen3_vl_moe.py`（语义基准）理解“哪些是模型本身，
   哪些是运行时优化”，必要时用小随机 config + PyTorch hook 做数值对照。

## tiny 与真实模型的差别

tiny 保留了 Qwen3-VL-MoE 的算法要件（见 `tiny/model.py` 文件头），删掉了工程设施：
权重加载/4bit 量化、KV cache、generate 循环、processor/chat template、分片、
融合 kernel、视频、batch>1。视觉处理沿用 mlx-vlm 的「每帧独立注意力」，
只是数据规模缩小了。它**不能**加载真实权重；真实推理请用 mlx-vlm。
