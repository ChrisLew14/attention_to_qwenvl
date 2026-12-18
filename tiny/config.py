"""Small stand-in for the Qwen3-VL-MoE config.

Field names follow the Hugging Face ``config.json`` (and hence mlx-vlm's
dataclasses) so every tiny knob has a real counterpart to look up.
The numbers are scaled down; the structure is the same.
"""

from dataclasses import dataclass, field


@dataclass
class VisionConfig:
    in_channels: int = 3
    patch_size: int = 4
    temporal_patch_size: int = 2
    hidden_size: int = 32
    intermediate_size: int = 64
    num_heads: int = 4
    depth: int = 2
    out_hidden_size: int = 64          # must equal TextConfig.hidden_size
    num_position_embeddings: int = 16  # 4x4 learned grid
    spatial_merge_size: int = 2
    deepstack_visual_indexes: list[int] = field(default_factory=lambda: [0, 1])


@dataclass
class TextConfig:
    vocab_size: int = 128
    hidden_size: int = 64
    num_hidden_layers: int = 2
    intermediate_size: int = 32       # only used by non-MoE layers
    moe_intermediate_size: int = 32   # per expert
    num_attention_heads: int = 4
    num_key_value_heads: int = 2      # GQA: 2 queries per kv head
    head_dim: int = 16
    num_experts: int = 4
    num_experts_per_tok: int = 2
    norm_topk_prob: bool = True
    decoder_sparse_step: int = 1
    mlp_only_layers: list[int] = field(default_factory=list)
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    # sum(mrope_section) must be head_dim // 2; real model: [24, 20, 20]
    mrope_section: list[int] = field(default_factory=lambda: [4, 2, 2])
    max_position_embeddings: int = 256
    tie_word_embeddings: bool = False


@dataclass
class ModelConfig:
    vision_config: VisionConfig = field(default_factory=VisionConfig)
    text_config: TextConfig = field(default_factory=TextConfig)
    image_token_id: int = 100
    video_token_id: int = 101
    vision_start_token_id: int = 102
    vision_end_token_id: int = 103
