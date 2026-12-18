"""tiny/model.py - a minimal, hand-written Qwen3-VL-MoE in MLX.

Adapted (and simplified) from mlx-vlm 0.7.12 (MIT):

  mlx_vlm/models/qwen3_vl_moe/vision.py     PatchEmbed, PatchMerger, Attention,
                                            VisionModel, rot_pos_emb, pos emb interp
  mlx_vlm/models/qwen3_vl_moe/language.py   Attention (GQA + q/k norm), MRoPE use,
                                            SparseMoeBlock, DecoderLayer, get_rope_index
  mlx_vlm/models/rope_utils.py              interleaved MRoPE selector / cos-sin
  mlx_vlm/models/switch_layers.py           SwitchGLU (here: the local Experts class)

Kept - the model semantics:
  vision : Conv3d patch embedding, learned position embedding + bilinear
           interpolation, 2D vision RoPE, ViT blocks, PatchMerger, DeepStack
  text   : 3-axis interleaved MRoPE, GQA with q/k RMSNorm, sparse MoE
           (top-k router + SwiGLU experts), DeepStack injection after the
           first decoder layers, causal LM head

Dropped - engineering, not architecture:
  weight loading / quantization, KV cache, generation loop, processor and chat
  template, batching > 1, video, sharding, fused kernels.

Run:  python -m tiny.run_tiny
"""

from itertools import accumulate
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import ModelConfig, TextConfig, VisionConfig


# ---------------------------------------------------------------------------
# small math helpers
# ---------------------------------------------------------------------------


def silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def causal_mask(seq_len: int) -> mx.array:
    """Additive causal mask, shape (seq_len, seq_len)."""
    idx = mx.arange(seq_len)
    allowed = mx.expand_dims(idx, 1) >= mx.expand_dims(idx, 0)
    return (1.0 - allowed.astype(mx.float32)) * -1e9


# ---------------------------------------------------------------------------
# vision tower
# ---------------------------------------------------------------------------


class VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta

    def __call__(self, seqlen: int) -> mx.array:
        inv_freq = 1.0 / (
            self.theta ** (mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim)
        )
        seq = mx.arange(seqlen, dtype=inv_freq.dtype)
        return mx.outer(seq, inv_freq)


def apply_rotary_pos_emb_vision(tensor: mx.array, freqs: mx.array) -> mx.array:
    orig_dtype = tensor.dtype
    cos = mx.cos(freqs)
    sin = mx.sin(freqs)
    cos = mx.expand_dims(cos, axis=1)
    cos = mx.tile(cos, (1, 1, 2))
    cos = mx.expand_dims(cos, axis=0)
    sin = mx.expand_dims(sin, axis=1)
    sin = mx.tile(sin, (1, 1, 2))
    sin = mx.expand_dims(sin, axis=0)
    output = (tensor * cos) + (rotate_half(tensor) * sin)
    return output.astype(orig_dtype)


class PatchEmbed(nn.Module):
    """A 3D convolution over (temporal, height, width) patches."""

    def __init__(
        self,
        patch_size: int,
        temporal_patch_size: int,
        in_channels: int,
        hidden_size: int,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        kernel_size = [temporal_patch_size, patch_size, patch_size]
        self.proj = nn.Conv3d(
            in_channels,
            hidden_size,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

    def __call__(self, hidden_states: mx.array) -> mx.array:
        # pixel_values: [num_patches, C * T * P * P]
        hidden_states = hidden_states.reshape(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        ).moveaxis(1, 4)  # MLX conv3d wants channels last: [N, T, H, W, C]
        hidden_states = self.proj(hidden_states)
        return hidden_states.reshape(-1, self.hidden_size)


class PatchMerger(nn.Module):
    """2x2 spatial merge + MLP -> text hidden size."""

    def __init__(self, config: VisionConfig, use_postshuffle_norm: bool = False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(
            self.hidden_size if use_postshuffle_norm else config.hidden_size,
            eps=1e-6,
        )
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU(approx="tanh")
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(
            x.reshape(-1, self.hidden_size) if self.use_postshuffle_norm else x
        ).reshape(-1, self.hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


def _attention(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    """Non-causal attention. q,k,v: [batch, heads, seq, head_dim].

    Mathematically this is softmax(q @ k.T * scale) @ v. We call MLX's fused
    kernel (the same thing mlx-vlm's ``ensure_fused_sdpa`` uses) so that a
    real 1920x1068 image (7920 patches) does not materialize a 7920x7920
    attention matrix; the hand-written text attention below keeps the
    explicit version for comparison.
    """
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)


class VisionAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def __call__(
        self,
        x: mx.array,
        cu_seqlens: mx.array,
        rotary_pos_emb: mx.array,
    ) -> mx.array:
        seq_length = x.shape[0]
        qkv = (
            self.qkv(x)
            .reshape(seq_length, 3, self.num_heads, -1)
            .transpose(1, 0, 2, 3)
        )
        q, k, v = mx.split(qkv, 3)
        q = apply_rotary_pos_emb_vision(mx.expand_dims(q, 0), rotary_pos_emb)[0]
        k = apply_rotary_pos_emb_vision(mx.expand_dims(k, 0), rotary_pos_emb)[0]
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        # cu_seqlens marks frame boundaries: images are packed, attention is
        # computed independently inside each frame.
        splits = [
            mx.split(tensor, cu_seqlens[1:-1].tolist(), axis=2)
            for tensor in (q, k, v)
        ]
        attn_outputs = [_attention(qi, ki, vi, self.scale) for qi, ki, vi in zip(*splits)]
        output = mx.concatenate(attn_outputs, axis=2)
        output = output.transpose(0, 2, 1, 3)
        output = output.reshape(seq_length, -1)
        return self.proj(output)


class VisionMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.linear_fc2 = nn.Linear(hidden_dim, dim, bias=True)
        self.act_fn = nn.GELU()

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class VisionBlock(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = VisionAttention(dim=config.hidden_size, num_heads=config.num_heads)
        self.mlp = VisionMLP(dim=config.hidden_size, hidden_dim=config.intermediate_size)

    def __call__(self, hidden_states, cu_seqlens, rotary_pos_emb) -> mx.array:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class VisionModel(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = PatchEmbed(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.in_channels,
            hidden_size=config.hidden_size,
        )
        head_dim = config.hidden_size // config.num_heads
        # 2D RoPE: half of the rotary dimension for the h axis, half for w.
        self.rotary_pos_emb = VisionRotaryEmbedding(head_dim // 2)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.blocks = [VisionBlock(config) for _ in range(config.depth)]
        self.merger = PatchMerger(config=config, use_postshuffle_norm=False)
        self.deepstack_visual_indexes = config.deepstack_visual_indexes
        self.deepstack_merger_list = [
            PatchMerger(config=config, use_postshuffle_norm=True)
            for _ in range(len(config.deepstack_visual_indexes))
        ]

    def rot_pos_emb(self, grid_thw: mx.array) -> mx.array:
        """2D rotary frequencies for every patch, in grid order."""
        merge_size = self.spatial_merge_size
        max_hw = int(mx.max(grid_thw[:, 1:]).item())
        freq_table = self.rotary_pos_emb(max_hw)
        pos_ids = []
        for num_frames, height, width in grid_thw.tolist():
            num_frames, height, width = int(num_frames), int(height), int(width)
            merged_h, merged_w = height // merge_size, width // merge_size
            block_rows = mx.arange(merged_h)
            block_cols = mx.arange(merged_w)
            intra_row = mx.arange(merge_size)
            intra_col = mx.arange(merge_size)
            row_idx = (
                block_rows[:, None, None, None] * merge_size
                + intra_row[None, None, :, None]
            )
            col_idx = (
                block_cols[None, :, None, None] * merge_size
                + intra_col[None, None, None, :]
            )
            row_idx = mx.broadcast_to(
                row_idx, (merged_h, merged_w, merge_size, merge_size)
            ).reshape(-1)
            col_idx = mx.broadcast_to(
                col_idx, (merged_h, merged_w, merge_size, merge_size)
            ).reshape(-1)
            coords = mx.stack([row_idx, col_idx], axis=-1)
            if num_frames > 1:
                coords = mx.tile(coords, (num_frames, 1))
            pos_ids.append(coords)
        pos_ids = mx.concatenate(pos_ids, axis=0)
        h_embeddings = freq_table[pos_ids[:, 0]]
        w_embeddings = freq_table[pos_ids[:, 1]]
        return mx.concatenate([h_embeddings, w_embeddings], axis=-1)

    def fast_pos_embed_interpolate(self, grid_thw: mx.array) -> mx.array:
        """Bilinearly resample the square learned grid to every image's grid."""
        grid_thw_list = grid_thw.tolist()
        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]
        for t, h, w in grid_thw_list:
            h, w, t = int(h), int(w), int(t)
            h_idxs = mx.linspace(0, self.num_grid_per_side - 1, h)
            w_idxs = mx.linspace(0, self.num_grid_per_side - 1, w)
            h_idxs_floor = h_idxs.astype(mx.int32)
            w_idxs_floor = w_idxs.astype(mx.int32)
            h_idxs_ceil = mx.minimum(h_idxs_floor + 1, self.num_grid_per_side - 1)
            w_idxs_ceil = mx.minimum(w_idxs_floor + 1, self.num_grid_per_side - 1)
            dh = h_idxs - h_idxs_floor.astype(mx.float32)
            dw = w_idxs - w_idxs_floor.astype(mx.float32)
            base_h = h_idxs_floor * self.num_grid_per_side
            base_h_ceil = h_idxs_ceil * self.num_grid_per_side
            indices = [
                (base_h[:, None] + w_idxs_floor[None, :]).flatten(),
                (base_h[:, None] + w_idxs_ceil[None, :]).flatten(),
                (base_h_ceil[:, None] + w_idxs_floor[None, :]).flatten(),
                (base_h_ceil[:, None] + w_idxs_ceil[None, :]).flatten(),
            ]
            weights = [
                ((1 - dh)[:, None] * (1 - dw)[None, :]).flatten(),
                ((1 - dh)[:, None] * dw[None, :]).flatten(),
                (dh[:, None] * (1 - dw)[None, :]).flatten(),
                (dh[:, None] * dw[None, :]).flatten(),
            ]
            for i in range(4):
                idx_list[i].extend(indices[i].tolist())
                weight_list[i].extend(weights[i].tolist())
        idx_tensor = mx.array(idx_list, dtype=mx.int32)
        pos_embeds = self.pos_embed(idx_tensor)
        weight_tensor = mx.array(weight_list, dtype=pos_embeds.dtype)
        pos_embeds = pos_embeds * weight_tensor[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
        split_sizes = [int(h * w) for t, h, w in grid_thw_list]
        if len(split_sizes) > 1:
            split_indices = list(accumulate(split_sizes[:-1]))
            patch_pos_embeds_split = mx.split(patch_pos_embeds, split_indices, axis=0)
        else:
            patch_pos_embeds_split = [patch_pos_embeds]
        patch_pos_embeds_permute = []
        merge_size = self.config.spatial_merge_size
        for pos_embed, (t, h, w) in zip(patch_pos_embeds_split, grid_thw_list):
            t, h, w = int(t), int(h), int(w)
            feature_dim = pos_embed.shape[-1]
            pos_embed = mx.tile(pos_embed, (t, 1))
            pos_embed = pos_embed.reshape(t, h, w, feature_dim)
            pos_embed = (
                pos_embed.reshape(
                    t,
                    h // merge_size,
                    merge_size,
                    w // merge_size,
                    merge_size,
                    feature_dim,
                )
                .transpose(0, 1, 3, 2, 4, 5)
                .reshape(-1, feature_dim)
            )
            patch_pos_embeds_permute.append(pos_embed)
        return mx.concatenate(patch_pos_embeds_permute)

    def __call__(self, hidden_states: mx.array, grid_thw: mx.array):
        hidden_states = self.patch_embed(hidden_states)
        hidden_states = hidden_states + self.fast_pos_embed_interpolate(grid_thw)
        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        seq_len = hidden_states.shape[0]
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)

        cu_seqlens = []
        for i in range(grid_thw.shape[0]):
            frame_len = grid_thw[i, 1] * grid_thw[i, 2]
            cu_seqlens.append(mx.repeat(frame_len, int(grid_thw[i, 0])))
        cu_seqlens = mx.cumsum(mx.concatenate(cu_seqlens).astype(mx.int32), axis=0)
        cu_seqlens = mx.pad(cu_seqlens, (1, 0), mode="constant", constant_values=0)

        deepstack_feature_lists = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb=rotary_pos_emb,
            )
            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[
                    self.deepstack_visual_indexes.index(layer_num)
                ](hidden_states)
                deepstack_feature_lists.append(deepstack_feature)
        hidden_states = self.merger(hidden_states)
        return hidden_states, deepstack_feature_lists


# ---------------------------------------------------------------------------
# text / decoder
# ---------------------------------------------------------------------------


class MRoPE(nn.Module):
    """Interleaved multi-axis RoPE: each frequency selects t, h or w position.

    Mirrors mlx_vlm/models/rope_utils.py::_interleaved_position_selector:
    axis 0 fills the slots that axis 1/2 do not claim, stepping by 3.
    """

    def __init__(self, head_dim: int, theta: float, mrope_section: list[int]) -> None:
        super().__init__()
        freq_dim = head_dim // 2
        if sum(mrope_section) != freq_dim:
            raise ValueError(
                f"sum(mrope_section)={sum(mrope_section)} must equal "
                f"head_dim // 2 = {freq_dim}"
            )
        self.inv_freq = 1.0 / (
            theta ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim)
        )
        selector = [0] * freq_dim
        for axis, offset in enumerate((1, 2), start=1):
            for idx in range(offset, min(mrope_section[axis] * 3, freq_dim), 3):
                selector[idx] = axis
        self.selector = mx.array(selector, dtype=mx.int32)

    def __call__(self, position_ids: mx.array):
        """position_ids: [3, B, L] -> cos/sin [B, L, head_dim]."""
        positions = mx.take(position_ids, self.selector, axis=0).transpose(1, 2, 0)
        freqs = positions.astype(mx.float32) * self.inv_freq
        emb = mx.concatenate([freqs, freqs], axis=-1)
        return mx.cos(emb), mx.sin(emb)


def apply_mrope_rotary(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array):
    cos = mx.expand_dims(cos, axis=1)  # [B, 1, L, D]
    sin = mx.expand_dims(sin, axis=1)
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot.astype(q.dtype), k_rot.astype(k.dtype)


def topk_route(router_logits: mx.array, k: int, norm_topk_prob: bool = True):
    """Softmax -> top-k -> optional renormalization. Returns (indices, weights)."""
    probs = mx.softmax(router_logits, axis=-1, precise=True)
    inds = mx.argpartition(probs, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(probs, inds, axis=-1)
    if norm_topk_prob:
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)
    return inds, scores


class Experts(nn.Module):
    """All experts stored as packed 3D weight tensors (like mlx-vlm SwitchGLU).

    Semantics: for every token, for each of its top-k experts, run
    down(silu(gate(x)) * up(x)) and weight the result by the router score.
    """

    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        # nn.Linear weight layout is [out, in]; reshape to [experts, out, in].
        self.gate_proj = nn.Linear(
            hidden_size, num_experts * intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            hidden_size, num_experts * intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            intermediate_size, num_experts * hidden_size, bias=False
        )

    def __call__(self, x: mx.array, inds: mx.array, scores: mx.array) -> mx.array:
        gate = self.gate_proj.weight.reshape(
            self.num_experts, self.intermediate_size, self.hidden_size
        )
        up = self.up_proj.weight.reshape(
            self.num_experts, self.intermediate_size, self.hidden_size
        )
        down = self.down_proj.weight.reshape(
            self.num_experts, self.hidden_size, self.intermediate_size
        )
        out = mx.zeros_like(x)
        for k in range(inds.shape[1]):
            expert = inds[:, k]
            g = mx.einsum("nd,nid->ni", x, gate[expert])
            u = mx.einsum("nd,nid->ni", x, up[expert])
            h = silu(g) * u
            y = mx.einsum("ni,ndi->nd", h, down[expert])
            out = out + y * scores[:, k : k + 1]
        return out


class SparseMoeBlock(nn.Module):
    def __init__(self, args: TextConfig) -> None:
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob
        self.gate = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.experts = Experts(
            args.num_experts, args.hidden_size, args.moe_intermediate_size
        )

    def __call__(self, x: mx.array) -> mx.array:
        batch, seq_len, hidden_dim = x.shape
        flat = x.reshape(-1, hidden_dim)
        inds, scores = topk_route(self.gate(flat), self.top_k, self.norm_topk_prob)
        out = self.experts(flat, inds, scores)
        return out.reshape(batch, seq_len, hidden_dim)


class SwiGLUMLP(nn.Module):
    """Used only if a layer is excluded from MoE (mlp_only_layers)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))


class TextAttention(nn.Module):
    def __init__(self, args: TextConfig) -> None:
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(args.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, args.hidden_size, bias=False)
        # Qwen3-VL also normalizes q/k per head (Qwen3-style).
        self.q_norm = nn.RMSNorm(dims=self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(dims=self.head_dim, eps=args.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array,
        cos: mx.array,
        sin: mx.array,
        return_attn: bool = False,
    ):
        batch, seq_len, _ = x.shape
        q = self.q_norm(
            self.q_proj(x).reshape(batch, seq_len, self.n_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        k = self.k_norm(
            self.k_proj(x).reshape(batch, seq_len, self.n_kv_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(
            batch, seq_len, self.n_kv_heads, self.head_dim
        ).transpose(0, 2, 1, 3)
        q, k = apply_mrope_rotary(q, k, cos, sin)
        # GQA: repeat each kv head so it lines up with its query-head group.
        groups = self.n_heads // self.n_kv_heads
        k = mx.repeat(k, groups, axis=1)
        v = mx.repeat(v, groups, axis=1)
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale + mask
        weights = mx.softmax(scores, axis=-1, precise=True)
        out = (weights @ v).transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)
        out = self.o_proj(out)
        if return_attn:
            # weights: [batch, n_heads, seq_len, seq_len]
            return out, weights
        return out


class DecoderLayer(nn.Module):
    def __init__(self, args: TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = TextAttention(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        use_moe = (
            layer_idx not in args.mlp_only_layers
            and args.num_experts > 0
            and (layer_idx + 1) % args.decoder_sparse_step == 0
        )
        if use_moe:
            self.mlp = SparseMoeBlock(args)
        else:
            self.mlp = SwiGLUMLP(args.hidden_size, args.intermediate_size)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array,
        cos: mx.array,
        sin: mx.array,
        return_attn: bool = False,
    ):
        if return_attn:
            attn_out, attn_weights = self.self_attn(
                self.input_layernorm(x), mask, cos, sin, return_attn=True
            )
            h = x + attn_out
        else:
            h = x + self.self_attn(self.input_layernorm(x), mask, cos, sin)
        h = h + self.mlp(self.post_attention_layernorm(h))
        if return_attn:
            return h, attn_weights
        return h


class TextModel(nn.Module):
    def __init__(self, args: TextConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.rope = MRoPE(args.head_dim, args.rope_theta, args.mrope_section)

    def __call__(
        self,
        inputs_embeds: mx.array,
        mask: mx.array,
        position_ids: mx.array,
        image_positions: Optional[mx.array] = None,
        deepstack: Optional[list[mx.array]] = None,
        attention_weights: Optional[list] = None,
    ) -> mx.array:
        cos, sin = self.rope(position_ids)
        h = inputs_embeds
        for layer_idx, layer in enumerate(self.layers):
            if attention_weights is not None:
                h, attn_weights = layer(h, mask, cos, sin, return_attn=True)
                attention_weights.append(attn_weights)
            else:
                h = layer(h, mask, cos, sin)
            # DeepStack: add one extra visual feature map after each of the
            # first len(deepstack) decoder layers, at the image-token slots.
            if deepstack is not None and layer_idx < len(deepstack):
                h[:, image_positions, :] = (
                    h[:, image_positions, :] + deepstack[layer_idx][None]
                )
        return self.norm(h)


# ---------------------------------------------------------------------------
# top level
# ---------------------------------------------------------------------------


class TinyQwen3VLMoE(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.vision_tower = VisionModel(config.vision_config)
        self.language_model = TextModel(config.text_config)
        self.lm_head = None
        if not config.text_config.tie_word_embeddings:
            self.lm_head = nn.Linear(
                config.text_config.hidden_size,
                config.text_config.vocab_size,
                bias=False,
            )

    def get_mrope_position_ids(
            self, input_ids: mx.array, image_grid_thw: Optional[mx.array] = None
    ) -> mx.array:
        """
        多模态旋转位置编码
        类似gripmap的坐标系，对于patch的坐标网格可以映射到(66, 120)
        对于patch_merge后即按照factor来映射的网格则是(33, 60)
        这里频繁出现的h//2即是这个概念，最终以factor为准的映射网格gridmap作为最终坐标系坐标

        -axis position ids equal to mlx-vlm's get_rope_index (batch=1, images).

        Text tokens advance all three axes together. A run of image tokens
        gets (t, h, w) grid coordinates starting where the text left off; the
        next text token continues from the maximum position used by the image.
        """
        seq = input_ids[0].tolist()
        length = len(seq)
        if image_grid_thw is None:
            pos = mx.arange(length, dtype=mx.int32)
            return mx.broadcast_to(pos[None, None, :], (3, 1, length))
        merge = self.config.vision_config.spatial_merge_size
        image_token_id = self.config.image_token_id
        grids = [list(map(int, g)) for g in image_grid_thw.tolist()]
        parts = []
        last_max = -1
        grid_index = 0
        i = 0
        while i < length:
            if seq[i] == image_token_id and grid_index < len(grids):
                t, h, w = grids[grid_index]
                grid_index += 1
                gh, gw = h // merge, w // merge
                n_tokens = t * gh * gw
                if any(tok != image_token_id for tok in seq[i : i + n_tokens]):
                    raise ValueError("image token block is shorter than the grid")
                base = last_max + 1
                t_idx = mx.broadcast_to(
                    mx.arange(t, dtype=mx.int32)[:, None], (t, gh * gw)
                ).flatten()
                h_idx = mx.broadcast_to(
                    mx.arange(gh, dtype=mx.int32)[None, :, None], (t, gh, gw)
                ).flatten()
                w_idx = mx.broadcast_to(
                    mx.arange(gw, dtype=mx.int32)[None, None, :], (t, gh, gw)
                ).flatten()
                parts.append(mx.stack([t_idx, h_idx, w_idx], axis=0) + base)
                last_max = base + max(t - 1, gh - 1, gw - 1)
                i += n_tokens
            else:
                last_max += 1
                parts.append(
                    mx.array([[last_max], [last_max], [last_max]], dtype=mx.int32)
                )
                i += 1
        if grid_index != len(grids):
            raise ValueError("more image grids than image-token blocks")
        positions = mx.concatenate(parts, axis=1)  # [3, L]
        return positions[:, None, :]

    def __call__(
            self,
            input_ids: mx.array,
            pixel_values: Optional[mx.array] = None,
            image_grid_thw: Optional[mx.array] = None,
            return_details: bool = False,
            logits_to_keep: Optional[int] = None,
            return_attention: bool = False,
    ):
        """Forward pass.

        ``return_attention=True`` collects the softmax weights of every decoder
        layer, each of shape [batch, n_heads, seq_len, seq_len]. With
        ``return_details=True`` they are put in ``details["attention_weights"]``;
        otherwise the return value becomes ``(logits, attention_weights)``.
        """
        batch, length = input_ids.shape
        if batch != 1:
            raise ValueError("tiny version supports batch=1 only")

        inputs_embeds = self.language_model.embed_tokens(input_ids)
        image_positions = None
        vision_merged = None
        deepstack = None
        if pixel_values is not None:
            """
            vision_merged：主 PatchMerger 的输出，形状 (1980, 64)，即每 4 个 patch 合成 1 个视觉 token，共 1980 个，是最终视觉token
            deepstack：一个列表，包含 DeepStack[0] 和 DeepStack[1]，各 (1980, 64)（真实模型是 3 个，来自 ViT 第 8/16/24 层）
            """
            vision_merged, deepstack = self.vision_tower(pixel_values, image_grid_thw)
            image_positions = mx.array(
                np.where(np.array(input_ids[0]) == self.config.image_token_id)[0].astype(
                    np.uint32
                )
            ) # 找到视觉token所在的位置
            if image_positions.size != vision_merged.shape[0]:
                raise ValueError(
                    "image features and image tokens do not match: "
                    f"{image_positions.size} tokens vs {vision_merged.shape[0]} features"
                )
            # Replace the embedding of every <image_pad> token with a vision token.
            inputs_embeds[:, image_positions, :] = vision_merged[None]

        position_ids = self.get_mrope_position_ids(input_ids, image_grid_thw)
        mask = causal_mask(length)
        attention_weights = [] if return_attention else None
        hidden = self.language_model(
            inputs_embeds,
            mask,
            position_ids,
            image_positions=image_positions,
            deepstack=deepstack,
            attention_weights=attention_weights,
        )
        # For inference only the last position(s) need logits; this keeps the
        # 151936-wide lm_head from materializing (seq_len, vocab_size).
        logits_hidden = hidden if logits_to_keep is None else hidden[:, -logits_to_keep:, :]
        if self.lm_head is not None:
            logits = self.lm_head(logits_hidden)
        else:
            logits = logits_hidden @ self.language_model.embed_tokens.weight.T

        if return_details:
            details = {
                "inputs_embeds": inputs_embeds,
                "hidden_states": hidden,
                "logits": logits,
                "position_ids": position_ids,
                "attention_mask": mask,
                "image_positions": image_positions,
                "vision_merged": vision_merged,
                "deepstack": deepstack,
            }
            if return_attention:
                details["attention_weights"] = attention_weights
            return logits, details
        if return_attention:
            return logits, attention_weights
        return logits
