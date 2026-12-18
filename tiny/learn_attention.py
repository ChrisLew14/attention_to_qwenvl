"""tiny/learn_attention.py - standalone multi-head attention in MLX.

This file isolates the part of attention that is just attention: no RoPE,
no q/k RMSNorm, no Qwen-specific MoE/DeepStack, no vision sequence packing.

Core idea:

    projected x -> split into H heads -> softmax(Q K^T / sqrt(D)) V
                -> concat heads -> output projection

``num_kv_heads`` selects the variant:

    num_kv_heads == num_heads  -> MHA
    num_kv_heads == 1          -> MQA
    in between                 -> GQA

Run from the workspace root:

    source ~/envs/vlm/bin/activate
    python -m tiny.learn_attention
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------


def causal_mask(seq_len: int) -> mx.array:
    """Additive mask (L, L): 0 = may attend, -1e9 = future token."""
    idx = mx.arange(seq_len)
    allowed = mx.expand_dims(idx, 1) >= mx.expand_dims(idx, 0)
    return (1.0 - allowed.astype(mx.float32)) * -1e9


def single_head_attention(q, k, v, mask=None):
    """Single-head attention. q,k,v: [..., L, D] (e.g. [B, L, D] or [B, H, L, D]).

    weights[..., i, j] = softmax(q[..., i] . k[..., j] / sqrt(D)) over j.
    """
    scale = q.shape[-1] ** -0.5
    scores = (q @ k.swapaxes(-1, -2)) * scale
    if mask is not None:
        scores = scores + mask
    weights = mx.softmax(scores, axis=-1, precise=True)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """Plain multi-head self-attention without RoPE / RMSNorm / MoE.

    x: [B, L, d_model] -> out: [B, L, d_model]
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        causal: bool = False,
    ) -> None:
        super().__init__()
        if num_kv_heads is None:
            num_kv_heads = num_heads
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.causal = causal
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)

    @property
    def mode(self) -> str:
        if self.num_kv_heads == self.num_heads:
            return "MHA"
        if self.num_kv_heads == 1:
            return "MQA"
        return "GQA"

    def __call__(self, x, mask=None, return_attention: bool = False):
        batch, seq_len, _ = x.shape

        # (1) project and reshape to [B, heads, L, head_dim]
        q = self.q_proj(x).reshape(
            batch, seq_len, self.num_heads, self.head_dim
        ).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(
            batch, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(
            batch, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(0, 2, 1, 3)

        # (2) GQA / MQA: copy each KV head to its group of query heads
        groups = self.num_heads // self.num_kv_heads
        if groups > 1:
            k = mx.repeat(k, groups, axis=1)
            v = mx.repeat(v, groups, axis=1)

        # (3) scaled dot-product attention, (4) merge heads
        if mask is None and self.causal:
            mask = causal_mask(seq_len)
        out, weights = single_head_attention(q, k, v, mask)
        out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)

        # (5) output projection
        out = self.o_proj(out)
        if return_attention:
            return out, weights  # weights: [B, heads, L, L]
        return out


# ---------------------------------------------------------------------------
# references used only to verify the vectorized implementation
# ---------------------------------------------------------------------------


def per_head_attention(mha: MultiHeadAttention, x, mask):
    """Same math as MultiHeadAttention, but loop head by head.

    Shows that "multi-head" is just several independent single-head
    attentions, concatenated and passed through o_proj.
    """
    batch, seq_len, _ = x.shape
    q = mha.q_proj(x).reshape(batch, seq_len, mha.num_heads, mha.head_dim)
    k = mha.k_proj(x).reshape(batch, seq_len, mha.num_kv_heads, mha.head_dim)
    v = mha.v_proj(x).reshape(batch, seq_len, mha.num_kv_heads, mha.head_dim)
    groups = mha.num_heads // mha.num_kv_heads
    outputs, weights = [], []
    for head in range(mha.num_heads):
        kv_head = head // groups
        out, w = single_head_attention(
            q[:, :, head, :], k[:, :, kv_head, :], v[:, :, kv_head, :], mask
        )
        outputs.append(out)
        weights.append(w)
    out = mx.concatenate(outputs, axis=-1)
    return mha.o_proj(out), weights


def numpy_reference(mha: MultiHeadAttention, x, causal: bool):
    """Independent NumPy implementation of the same attention."""
    x_np = np.array(x, dtype=np.float32)
    wq = np.array(mha.q_proj.weight, dtype=np.float32)
    wk = np.array(mha.k_proj.weight, dtype=np.float32)
    wv = np.array(mha.v_proj.weight, dtype=np.float32)
    wo = np.array(mha.o_proj.weight, dtype=np.float32)

    batch, seq_len, _ = x_np.shape
    heads, kv_heads, head_dim = mha.num_heads, mha.num_kv_heads, mha.head_dim

    q = (x_np @ wq.T).reshape(batch, seq_len, heads, head_dim).transpose(0, 2, 1, 3)
    k = (x_np @ wk.T).reshape(batch, seq_len, kv_heads, head_dim).transpose(0, 2, 1, 3)
    v = (x_np @ wv.T).reshape(batch, seq_len, kv_heads, head_dim).transpose(0, 2, 1, 3)
    k = np.repeat(k, heads // kv_heads, axis=1)
    v = np.repeat(v, heads // kv_heads, axis=1)

    scores = q @ k.transpose(0, 1, 3, 2) * (head_dim**-0.5)
    if causal:
        scores = scores + np.triu(np.full((seq_len, seq_len), -1e9), k=1)
    scores = scores - scores.max(axis=-1, keepdims=True)
    exp = np.exp(scores)
    weights = exp / exp.sum(axis=-1, keepdims=True)
    out = (weights @ v).transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)
    return out @ wo.T


# ---------------------------------------------------------------------------
# demos
# ---------------------------------------------------------------------------


def show(name, value) -> None:
    if hasattr(value, "shape"):
        print(f"  {name:<38s} {str(tuple(value.shape)):<18s} {value.dtype}")
    else:
        print(f"  {name:<38s} {value}")


def demo_shapes() -> None:
    print("== 1. 形状：多头 = 把 d_model 切成 H 份 head_dim ==")
    mx.random.seed(0)
    batch, seq_len, d_model, heads = 2, 5, 8, 4
    mha = MultiHeadAttention(d_model, heads, causal=True)
    x = mx.random.normal((batch, seq_len, d_model))

    q = mha.q_proj(x)
    show("x [B, L, d_model]", x)
    show("q_proj(x) [B, L, H*D]", q)
    show("q 分头 [B, H, L, D]", q.reshape(batch, seq_len, heads, mha.head_dim).transpose(0, 2, 1, 3))
    out, weights = mha(x, return_attention=True)
    show("attention weights [B, H, L, L]", weights)
    show("out [B, L, d_model]", out)
    print(f"  head_dim = {mha.head_dim}, H * head_dim = {heads * mha.head_dim} = d_model")
    print("  每个头用自己那份 Wq/Wk/Wv，互相独立，最后 concat 再 o_proj")


def demo_verify() -> None:
    print("== 2. 数值校验：向量化 == 逐头循环 == 纯 NumPy ==")
    mx.random.seed(1)
    batch, seq_len, d_model, heads = 2, 6, 12, 4
    for kv_heads in (heads, 2, 1):
        mha = MultiHeadAttention(d_model, heads, kv_heads, causal=True)
        x = mx.random.normal((batch, seq_len, d_model))
        out, weights = mha(x, return_attention=True)
        loop_out, loop_weights = per_head_attention(mha, x, causal_mask(seq_len))
        ref = numpy_reference(mha, x, causal=True)

        diff_loop = float(mx.max(mx.abs(out - loop_out)))
        diff_numpy = float(np.max(np.abs(np.array(out) - ref)))
        diff_weights = float(
            mx.max(mx.abs(weights - mx.stack(loop_weights, axis=1)))
        )
        print(
            f"  {mha.mode:<3s} kv_heads={kv_heads}: "
            f"vs 逐头 {diff_loop:.2e}, vs numpy {diff_numpy:.2e}, "
            f"weights {diff_weights:.2e}"
        )
        assert diff_loop < 1e-4 and diff_numpy < 1e-4 and diff_weights < 1e-4


def demo_softmax_and_mask() -> None:
    print("== 3. softmax：对 V 做加权平均；causal mask 屏蔽未来 ==")
    seq_len, head_dim = 4, 2
    q = mx.zeros((1, seq_len, head_dim))
    k = mx.zeros((1, seq_len, head_dim))
    v = mx.array([[[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 2.0]]])
    out, weights = single_head_attention(q, k, v, causal_mask(seq_len))

    w = np.array(weights)[0]
    o = np.array(out)[0]
    v_np = np.array(v)[0]
    print("  q=k=0 时，允许位置上的分数相同，权重就是均匀分配：")
    print("  weights [L, L]:")
    for row in w:
        print("   " + " ".join(f"{value:.2f}" for value in row))
    print("  out [L, D]（第 i 行 = v[0..i] 的平均）:")
    for row in o:
        print("   " + " ".join(f"{value:.2f}" for value in row))

    assert np.allclose(w.sum(axis=-1), 1.0)
    assert np.allclose(np.triu(w, k=1), 0.0)  # future positions get 0
    expected = np.array([v_np[: i + 1].mean(axis=0) for i in range(seq_len)])
    assert np.allclose(o, expected)
    print("  weights 每行和为 1、上三角为 0、out 等于前缀平均: OK")


def demo_modes() -> None:
    print("== 4. MHA / GQA / MQA：只改 KV 头数 ==")
    mx.random.seed(2)
    batch, seq_len, d_model, heads = 1, 4, 32, 8
    x = mx.random.normal((batch, seq_len, d_model))
    for kv_heads in (heads, 2, 1):
        mha = MultiHeadAttention(d_model, heads, kv_heads, causal=True)
        out, weights = mha(x, return_attention=True)
        n_params = sum(p.size for _, p in tree_flatten(mha.parameters()))
        n_kv = mha.k_proj.weight.size + mha.v_proj.weight.size
        print(
            f"  {mha.mode:<3s} heads={heads} kv_heads={kv_heads}: "
            f"weights {tuple(weights.shape)}, K/V 投影参数 {n_kv}, 总参数 {n_params}"
        )
    print("  GQA/MQA 复制的是 KV 张量，不新增参数；q_proj 和 o_proj 不变")


def demo_gqa_is_tied_mha() -> None:
    print("== 5. GQA 等价于“KV 权重绑定”的 MHA ==")
    mx.random.seed(3)
    batch, seq_len, d_model, heads, kv_heads = 2, 5, 12, 4, 2
    head_dim = d_model // heads
    groups = heads // kv_heads

    gqa = MultiHeadAttention(d_model, heads, kv_heads, causal=True)
    tied = MultiHeadAttention(d_model, heads, heads, causal=True)
    tied.q_proj.weight = gqa.q_proj.weight
    tied.o_proj.weight = gqa.o_proj.weight
    # make each query head's own K/V copy equal to its GQA KV head
    tied.k_proj.weight = mx.repeat(
        gqa.k_proj.weight.reshape(kv_heads, head_dim, d_model), groups, axis=0
    ).reshape(heads * head_dim, d_model)
    tied.v_proj.weight = mx.repeat(
        gqa.v_proj.weight.reshape(kv_heads, head_dim, d_model), groups, axis=0
    ).reshape(heads * head_dim, d_model)

    x = mx.random.normal((batch, seq_len, d_model))
    diff = float(mx.max(mx.abs(gqa(x) - tied(x))))
    print(f"  相同权重下 GQA 与绑定后的 MHA 输出最大误差: {diff:.2e}")
    assert diff < 1e-4


def main() -> None:
    demo_shapes()
    print()
    demo_verify()
    print()
    demo_softmax_and_mask()
    print()
    demo_modes()
    print()
    demo_gqa_is_tied_mha()
    print()
    print("== 6. 和 tiny/model.py 的 TextAttention 对照 ==")
    print("  本文件:          投影 → 分头 → softmax(QKᵀ/√D)V → 合并 → o_proj")
    print("  TextAttention:   同上 + q/k RMSNorm + MRoPE + GQA + causal mask")
    print("  先在本文件看纯注意力，再去 model.py 看 Qwen3-VL 加了哪些东西")
    print("  想训练一个头、观察 Q/K/V 各自学会什么：python -m tiny.learn_single_head")


if __name__ == "__main__":
    main()
