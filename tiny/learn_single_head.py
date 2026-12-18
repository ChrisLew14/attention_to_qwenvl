"""tiny/learn_single_head.py - train and query one attention head.

Task (content-based associative recall):

    tokens 0..3   : key tokens     k0 k1 k2 k3
    tokens 4..7   : value tokens   v0 v1 v2 v3
    tokens 8..23  : card tokens, one per (key, value) pair, e.g. c(k2,v3)

    input  = [4 cards, one per key, shuffled] + [query key]
    target = the value token paired with the query key

    example: [c(k1,v0), c(k3,v1), c(k0,v2), c(k2,v3), k2] -> v3

Model: embedding -> one attention head -> linear classifier.

    x      = embed(input_ids)            [B, L, d]
    Q      = x @ Wq.T                    "what am I looking for?"
    K      = x @ Wk.T                    "what can I be found by?"
    V      = x @ Wv.T                    "what do I offer if selected?"
    scores = Q @ K.T / sqrt(d)           [B, L, L]
    weights= softmax(scores)             [B, L, L]
    context= weights @ V                 [B, L, d]
    logits = context @ Wo.T @ Wout.T     [B, L, vocab]

Only the last position (the query) is trained.  It sits at the end of the
sequence, so plain attention and causal attention are identical here.

可训练参数一览（形状按本文件默认值）：

    embed.weight        [24, 32]   每个 token 的 embedding 向量
    attn.q_proj.weight  [32, 32]   Wq，把 embedding 变成 query 向量
    attn.k_proj.weight  [32, 32]   Wk，把 embedding 变成 key 向量
    attn.v_proj.weight  [32, 32]   Wv，把 embedding 变成 value 向量
    attn.o_proj.weight  [32, 32]   Wo，把加权后的内容投影回 d 维
    lm_head.weight      [24, 32]   分类到词表
    lm_head.bias        [24]       分类偏置

Run:

    source ~/envs/vlm/bin/activate
    python -m tiny.learn_single_head
"""

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.optimizers import Adam


# ---------------------------------------------------------------------------
# 任务规模参数
# ---------------------------------------------------------------------------

# key 的种类数。每个 key 对应一张卡片，同时也是一种查询 token。
# 调大它：要区分的 key 更多，任务更难（但在这个小任务里通常仍能学会）。
NUM_KEYS = 4
# value 的种类数。每个 key 在每条样本里随机配一个 value，
# 所以模型不能死记 "k0 -> v2"，必须从上下文卡片里检索当前样本的配对。
NUM_VALUES = 4
# card token 总数：每个 (key, value) 组合占一个独立 token。
# 4 × 4 = 16 个 card token，卡片承载的是“哪个 key 配哪个 value”的信息。
NUM_CARDS = NUM_KEYS * NUM_VALUES
# 各类 token 的 id 起始位置：
#   key token   : 0 .. NUM_KEYS-1
#   value token : NUM_KEYS .. CARD_OFFSET-1
#   card token  : CARD_OFFSET .. VOCAB_SIZE-1
# 用偏移量分段，token_name() 才能从 id 反推出它的含义。
CARD_OFFSET = NUM_KEYS + NUM_VALUES
# 词表大小 = key + value + card 三类 token 总数（默认 24）。
VOCAB_SIZE = CARD_OFFSET + NUM_CARDS
# 输入序列长度 = NUM_KEYS 张卡片 + 1 个 query key（默认 5）。
SEQ_LEN = NUM_KEYS + 1

# ---------------------------------------------------------------------------
# 训练超参数
# ---------------------------------------------------------------------------

# 每个 token 的向量维度 d；单头注意力下它同时是 Q/K/V 每个头的维度。
# 调大它表达能力更强，但参数和计算量也会增加。
D_MODEL = 32
# 每一步参数更新使用多少条样本（每条样本独立采样）。
BATCH_SIZE = 64
# 训练总步数（每步 = 采样新 batch + 前向 + 反向 + Adam 更新）。
# 本任务大约 100 步内就能达到 100% 准确率，600 步留有余量。
STEPS = 6000
# Adam 优化器的学习率：每一步沿梯度方向更新参数的幅度。
LEARNING_RATE = 1e-4
# 每隔多少步打印一次 loss 和评估集准确率。
LOG_EVERY = 20


# ---------------------------------------------------------------------------
# 任务数据的生成与解码
# ---------------------------------------------------------------------------


def card_id(key: int, value: int) -> int:
    """把 (key, value) 组合映射成一个 card token id。

    Args:
        key: key 编号，范围 [0, NUM_KEYS)；默认 0..3。
        value: value 编号，范围 [0, NUM_VALUES)；默认 0..3。

    Returns:
        唯一的 card token id。默认参数下 card_id(2, 3) = 8 + 2*4 + 3 = 19。
    """
    return CARD_OFFSET + key * NUM_VALUES + value


def token_name(token: int) -> str:
    """把 token id 变成人能读的名字，只用于打印。

    Args:
        token: 任意合法 token id（key / value / card 之一）。

    Returns:
        例如 "k2"（key）、"v3"（value）、"c(k2,v3)"（card）。
    """
    if token < NUM_KEYS:
        return f"k{token}"
    if token < CARD_OFFSET:
        return f"v{token - NUM_KEYS}"
    card = token - CARD_OFFSET
    return f"c(k{card // NUM_VALUES},v{card % NUM_VALUES})"


def make_batch(batch_size: int, rng: np.random.Generator):
    """随机生成一批关联回忆（associative recall）训练样本。

    Args:
        batch_size: 本批样本条数；每条样本独立随机生成。
        rng: NumPy 随机数生成器；传入固定种子可以复现实验。

    Returns:
        inputs:  int32 张量 [batch_size, SEQ_LEN]，每行 = 4 张卡片 + 1 个 query key。
        targets: int32 张量 [batch_size]，每个元素 = 该 query 对应的 value token id。
    """
    inputs = np.empty((batch_size, SEQ_LEN), dtype=np.int32)
    targets = np.empty(batch_size, dtype=np.int32)
    for i in range(batch_size):
        # values[k] = 这条样本中 key k 随机配到的 value 编号
        values = rng.integers(0, NUM_VALUES, size=NUM_KEYS)
        # cards[k] = key k 对应的 card token；每个 key 恰好一张卡片
        cards = CARD_OFFSET + np.arange(NUM_KEYS) * NUM_VALUES + values
        ## 这一步本质上是把4*4的卡片对展开为1-16了，经过card_offset就是9-24，那么如果value=3，他可能是03 13 23 33，就分别对应11 15 19 23

        # 打乱卡片顺序，位置不能作为捷径，模型必须根据 token 内容匹配
        inputs[i, :NUM_KEYS] = cards[rng.permutation(NUM_KEYS)]
        # 随机选一个 key 作为查询，放在序列最后一个位置
        query = int(rng.integers(NUM_KEYS))
        # query token 的 id 就是 key 编号（0..3）
        inputs[i, NUM_KEYS] = query
        # 正确答案 = 与 query 配对的 value token（value token id = NUM_KEYS + value）
        targets[i] = NUM_KEYS + values[query]
    return mx.array(inputs), mx.array(targets)


# ---------------------------------------------------------------------------
# 模型：embedding + 单个注意力头 + 线性分类器
# ---------------------------------------------------------------------------


class SingleHeadAttention(nn.Module):
    """单头注意力：Q/K/V 是对同一个 x 的三组独立线性投影。

    构造参数：
        d_model: 输入/输出向量维度，同时也是 Q/K/V 每个向量的维度
            （单头时 head_dim = d_model）。

    可训练参数（均为 d_model × d_model、无 bias）：
        q_proj: Wq，生成 Q，“当前 token 想找什么”
        k_proj: Wk，生成 K，“每个位置能被怎样匹配”
        v_proj: Wv，生成 V，“每个位置被选中后会送出什么内容”
        o_proj: Wo，把加权平均得到的 context 映射回 d_model 维

    非训练属性：
        scale: 1/√d_model，缩放 Q·K，避免维度变大时点积过大、softmax 饱和。
    """

    def __init__(self, d_model: int) -> None:
        """初始化四组投影权重。

        Args:
            d_model: 每个 token 的向量维度 d；决定 Q/K/V 的宽度，
                也决定四组投影矩阵的形状 [d_model, d_model]。
        """
        super().__init__()
        self.d_model = d_model
        # Q·K 会随 d 增大而变大，除以 √d 保持数值范围适中（标准缩放点积注意力）
        self.scale = d_model**-0.5
        # Wq：输入 x [B, L, d] -> Q [B, L, d]，权重 shape [d, d]，无可学习 bias
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        # Wk：输入 x [B, L, d] -> K [B, L, d]，权重 shape [d, d]，无可学习 bias
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        # Wv：输入 x [B, L, d] -> V [B, L, d]，权重 shape [d, d]，无可学习 bias
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        # Wo：attention 输出 context [B, L, d] -> 输出 [B, L, d]，权重 shape [d, d]
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def __call__(self, x, return_details: bool = False):
        """单头注意力前向。

        Args:
            x: 输入张量 [B, L, d]，一般为 token embedding。
            return_details: 为 True 时除了输出还返回中间量字典
                （q/k/v/scores/weights/context），供打印观察；训练时传 False。

        Returns:
            out: [B, L, d] 的注意力输出（已经过 Wo）。
            若 return_details=True，返回 (out, details)。
        """
        # 三个不同的线性视角（权重独立、都由训练得到）
        q = self.q_proj(x)  # [B, L, d]  query：当前位置“想找什么”
        k = self.k_proj(x)  # [B, L, d]  key：每个位置“能被什么匹配到”
        v = self.v_proj(x)  # [B, L, d]  value：每个位置“被选中后提供的内容”

        # Q·Kᵀ：第 i 行第 j 列 = 位置 i 的 query 与位置 j 的 key 的相似度
        # swapaxes(-1, -2) 把 K 的最后一维和倒数第二维交换，即做矩阵转置
        scores = (q @ k.swapaxes(-1, -2)) * self.scale  # [B, L, L]

        # 沿最后一维（key 的位置）做 softmax：每一行权重和为 1。
        # 注意：权重只来自 Q/K，V 不参与“往哪里看”的决定。
        weights = mx.softmax(scores, axis=-1, precise=True)  # [B, L, L]

        # 每个位置 i 的输出 = Σ_j weights[i, j] * V[j]，即对 V 的加权平均
        context = weights @ v  # [B, L, d]
        # 输出投影：把混合后的内容再线性变换一次
        out = self.o_proj(context)  # [B, L, d]

        if return_details:
            return out, {
                "q": q,  # [B, L, d] 查询向量
                "k": k,  # [B, L, d] 键向量
                "v": v,  # [B, L, d] 值向量
                "scores": scores,  # [B, L, L] 未归一化的匹配分数
                "weights": weights,  # [B, L, L] softmax 后的注意力权重
                "context": context,  # [B, L, d] 对 V 的加权平均
            }
        return out


class SingleHeadLM(nn.Module):
    """embedding + 一个注意力头 + 词表分类头。

    构造参数：
        vocab_size: 词表大小；决定 embedding 有多少行、最终 logits 有多少类。
        d_model: 每个 token 向量（以及 Q/K/V）的维度。

    可训练参数：
        embed:   nn.Embedding，权重 [vocab_size, d_model]，每个 token 一个向量
        attn:    SingleHeadAttention，含 Wq/Wk/Wv/Wo 四个 [d_model, d_model] 权重
        lm_head: nn.Linear(d_model -> vocab_size)，权重 [vocab_size, d_model]，
                 默认带 bias [vocab_size]（分类偏置）
    """

    def __init__(self, vocab_size: int, d_model: int) -> None:
        """初始化 embedding、注意力和分类头。

        Args:
            vocab_size: 词表大小（本任务默认 24）。
            d_model: 每个 token 的向量维度（本任务默认 32）。
        """
        super().__init__()
        # embedding 表：输入 token id [B, L] -> 向量 [B, L, d]
        # embed的本质，是将input_ids中的id替换为“W向量矩阵中对每个token_id分配的向量”
        '''
        embed内部维护了一个W矩阵，W的尺寸为[vocal_size, d_model]，即词汇表长度*单词汇维度
        因此W可视为W=[w1, w2, w3, w4, w5, w6, w7, w8]每个wi相当于一个d_model等长向量，
        表征的是精准对应每个token_id的向量，也可以理解为，每个token按id都有且能找到一个自己的独一无二的向量
        考虑input为一个token的id组成的input=[[3,4,5]]，那么token_id=3对应的这个token在W中是w3
        那么input就可以换为 [[w3, w4, w5]]
        '''
        self.embed = nn.Embedding(vocab_size, d_model)
        # 唯一的注意力头（没有位置编码，也没有 MLP）
        self.attn = SingleHeadAttention(d_model)
        # 线性分类器：context [B, L, d] -> logits [B, L, vocab_size]；
        # 这里 bias 默认 True，所以多一个可学习的 bias 向量
        self.lm_head = nn.Linear(d_model, vocab_size)

    def __call__(self, input_ids, return_details: bool = False):
        """前向：token ids -> embedding -> 注意力 -> 词表 logits。

        Args:
            input_ids: 整数张量 [B, L]，每行是一条样本的 token id 序列。
            return_details: 为 True 时返回 (logits, details)，
                details 里包含 embeds / q / k / v / scores / weights / context / logits。

        Returns:
            logits: [B, L, vocab_size]，每个位置对下一个 token 的预测分数；
                    训练时只使用最后一个位置（query）的 logits。
        """
        # embed的本质，是将input_ids中的id替换为“W向量矩阵中对每个token_id分配的向量”
        x = self.embed(input_ids)  # [B, L, d]
        if return_details:
            out, details = self.attn(x, return_details=True)
            details["embeds"] = x  # [B, L, d] token 向量
            details["logits"] = self.lm_head(out)  # [B, L, vocab]
            return details["logits"], details
        return self.lm_head(self.attn(x))


# ---------------------------------------------------------------------------
# 训练与推理辅助函数
# ---------------------------------------------------------------------------


def loss_fn(model, input_ids, targets):
    """计算一批样本的交叉熵 loss（只在最后一个位置计算）。

    Args:
        model: SingleHeadLM 实例，提供可训练参数。
        input_ids: [B, L] 整数张量，喂给模型的 token 序列。
        targets: [B] 整数张量，正确 value token 的 id。

    Returns:
        标量 loss：对 batch 内每条样本最后一个位置 logits 的交叉熵取平均。
    """
    # 只取最后一个位置（query）的输出；前面卡片位置的 logits 不参与 loss
    logits = model(input_ids)[:, -1, :]  # [B, vocab]
    # print(logits.shape)
    return mx.mean(nn.losses.cross_entropy(logits, targets))


def accuracy(model, input_ids, targets) -> float:
    """在给定数据上算“预测正确率”（只比较最后一个位置的预测）。

    Args:
        model: SingleHeadLM 实例。
        input_ids: [B, L] 输入的 token 序列。
        targets: [B] 正确 value token id。

    Returns:
        0~1 之间的浮点数：预测正确的样本比例。
    """
    logits = model(input_ids)[:, -1, :]  # [B, vocab]
    preds = mx.argmax(logits, axis=-1)  # [B] 每行概率最大的 token id
    return float(mx.mean(preds == targets))


def last_query_terms(model, input_ids):
    """手工拆出最后一个 query 位置的 Q/K/V/scores/weights/context/logits。

    作用和模型的 attention 相同，只是只算最后一个位置，
    并把中间变量全部返回，方便观察每一项的含义。

    Args:
        model: SingleHeadLM 实例（用它的 embed / q_proj / k_proj /
            v_proj / scale / o_proj / lm_head）。
        input_ids: [B, L] token 序列，最后一个是 query key。

    Returns:
        字典，键与形状：
            q,k,v:   [B, L, d]  各位置的查询/键/值向量（全序列）
            scores:  [B, 1, L]  最后的位置对所有位置的匹配分数
            weights: [B, 1, L]  对最后一维 softmax 后的权重
            context: [B, 1, d]  对 V 加权求和的结果
            logits:  [B, 1, vocab] 最后的预测分布
    """
    x = model.embed(input_ids)  # [B, L, d]
    q = model.attn.q_proj(x)  # [B, L, d]
    k = model.attn.k_proj(x)  # [B, L, d]
    v = model.attn.v_proj(x)  # [B, L, d]

    # 只取最后位置（query）的 Q，并加一维变 [B, 1, d] 以对齐注意力形状
    q_last = mx.expand_dims(q[:, -1, :], 1)  # [B, 1, d]
    # 用 q_last 和所有位置的 K 点积，得到 [B, 1, L] 的分数
    scores = (q_last @ k.swapaxes(-1, -2)) * model.attn.scale  # [B, 1, L]
    # 只在 L 维做 softmax：最后位置对各位置的权重
    weights = mx.softmax(scores, axis=-1, precise=True)  # [B, 1, L]
    # 对 V 加权求和：[B, 1, L] @ [B, L, d] -> [B, 1, d]
    context = weights @ v  # [B, 1, d]
    # 先 Wo 再 lm_head，得到预测分布
    logits = model.lm_head(model.attn.o_proj(context))  # [B, 1, vocab]
    return {
        "q": q,
        "k": k,
        "v": v,
        "scores": scores,
        "weights": weights,
        "context": context,
        "logits": logits,
    }


def answer_for(cards, query: int) -> int:
    """由卡片列表和查询 key 推出正确答案（用于打印对照）。

    Args:
        cards: list[int]，4 个 card token id，顺序随意。
        query: int，查询的 key 编号（0..NUM_KEYS-1）。

    Returns:
        与 query 配对的那个 value token id（不是 value 编号）。

    Raises:
        ValueError: 卡片里没有这个 key（正常样本不会出现）。
    """
    for token in cards:
        card = token - CARD_OFFSET  # 恢复到 card 内部编号 [0, NUM_CARDS)
        key, value = card // NUM_VALUES, card % NUM_VALUES  # 拆回 (key, value)
        if key == query:
            # value token 的 id = NUM_KEYS + value 编号
            return NUM_KEYS + value
    raise ValueError(f"query k{query} is not on any card")


# ---------------------------------------------------------------------------
# 演示与训练流程
# ---------------------------------------------------------------------------


def demo_task() -> None:
    """打印任务说明和一个固定例子。"""
    print("== 0. 任务：按 key 检索 value ==")
    print(f"  词表 {VOCAB_SIZE} 个 token = {NUM_KEYS} 个 key + {NUM_VALUES} 个 value "
          f"+ {NUM_CARDS} 个 card (card 是 (key,value) 对)")
    print("  输入: 4 张卡片（每个 key 各一张，顺序打乱）+ 最后 1 个 query key")
    print("  目标: 只输出该 key 对应的 value token")
    print("  每张 card 只是一个独立 token；它代表哪对 (key,value) 要模型自己从数据里学")
    # 固定例子：key 1/3/0/2 分别配 value 0/1/2/3，卡片按这个顺序打乱排列
    cards = [card_id(1, 0), card_id(3, 1), card_id(0, 2), card_id(2, 3)]
    query = 2  # 查询 key2，它对应的 value 是 v3
    print("  例: " + str([token_name(t) for t in cards + [query]])
          + " -> " + token_name(answer_for(cards, query)))


def demo_shapes(model) -> None:
    """打印一次随机前向里 Q/K/V 等中间量的形状和含义。

    Args:
        model: SingleHeadLM 实例（权重尚未训练，只看形状）。
    """
    print("== 1. 单头注意力：Q/K/V 的形状和含义 ==")
    # 维度说明：B=1 条样本，L=5 个 token（4 张卡片 + 1 个查询）
    x = mx.array([[card_id(1, 0), card_id(3, 1), card_id(0, 2), card_id(2, 3), 2]])
    _, info = model(x, return_details=True)
    embeds = info["embeds"]  # [B, L, d]
    print(f"  embedding [B, L, d] = {tuple(embeds.shape)}")
    print(f"  Q = Wq·emb [B, L, d] = {tuple(info['q'].shape)}   当前 token 想找什么")
    print(f"  K = Wk·emb [B, L, d] = {tuple(info['k'].shape)}   每个位置能被怎样匹配")
    print(f"  V = Wv·emb [B, L, d] = {tuple(info['v'].shape)}   每个位置能提供什么内容")
    print(f"  scores = QKᵀ/√d [B, L, L] = {tuple(info['scores'].shape)}")
    print(f"  weights = softmax(scores) [B, L, L] = {tuple(info['weights'].shape)}")
    print(f"  context = weights·V [B, L, d] = {tuple(info['context'].shape)}")
    print(f"  logits = Wout·Wo·context [B, L, vocab] = {tuple(info['logits'].shape)}")
    print(f"  Wq/Wk/Wv/Wo 的形状 = {tuple(model.attn.q_proj.weight.shape)} (d × d，可学习)")
    print("  Q/K/V 分别用 3 组不同的权重 (Wq/Wk/Wv)；训练时三组都会被更新")


def train_model(model, rng) -> None:
    """用 Adam 训练模型，让 Q/K/W 从“最终答案”的误差里自己学出来。

    Args:
        model: SingleHeadLM 实例，会被原地更新参数。
        rng: NumPy 随机数生成器，用来每次采样新的训练 batch。
    """
    print("== 2. 训练：只给 (输入, 正确的 value token)，让 Q/K/V 自己学 ==")
    # Adam 维护每个参数的一阶/二阶动量；这里只给学习率
    optimizer = Adam(learning_rate=LEARNING_RATE)
    # nn.value_and_grad 返回 (loss, grads)；grads 结构与 model.parameters() 相同
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    # 固定一个评估集（512 条），每 LOG_EVERY 步测一次准确率，不参与训练
    eval_x, eval_y = make_batch(512, np.random.default_rng(123))
    for step in range(1, STEPS + 1):
        # 每步重新采样训练 batch：让模型见到所有 key/value/顺序组合
        x, y = make_batch(BATCH_SIZE, rng)
        # 前向算 loss + 反向算每个参数的梯度

        ## 重中之重，需要deepseek详细拆开这个函数内部的实现原理，参考./transformer-attention并行前向等价于依次前缀计算的核心原因.html
        loss, grads = loss_and_grad(model, x, y)

        # 用 Adam 根据梯度更新 model 的参数（Wq/Wk/Wv/Wo/embed/lm_head）
        optimizer.update(model, grads)
        # MLX 是惰性求值：显式触发参数和优化器状态的真正计算
        mx.eval(model.parameters(), optimizer.state)
        if step % LOG_EVERY == 0 or step == 1:
            print(
                f"  step {step:4d}  loss {float(loss):.4f}  "
                f"eval_acc {accuracy(model, eval_x, eval_y):.3f}"
            )
    print("  训练完的注意力已经学会：query key 与对应 card 的 K 相似，"
          "而不是看位置")


def demo_inference(model, cards, query) -> None:
    """对一条样本做推理，并打印最后一个 query 对各位置的注意力权重。

    Args:
        model: 已训练的 SingleHeadLM 实例。
        cards: list[int]，4 个 card token id（每个 key 恰好一张）。
        query: int，查询的 key 编号。
    """
    print("== 3. 推理：看训练后的注意力落在哪 ==")
    # 把 4 张卡片和 query 拼成一条长度为 5 的输入，再加 batch 维
    input_ids = mx.array([cards + [query]])
    # logits: [B, L, vocab]；info 是 attention 的中间量字典
    logits, info = model(input_ids, return_details=True)
    print("infer logits: ", logits)
    # 只取最后一个位置（query）的分数和权重，转成 Python list 便于打印
    scores = info["scores"][0, -1].tolist()  # [L] 未归一化分数
    weights = info["weights"][0, -1].tolist()  # [L] softmax 权重
    print("infer scores: ", scores)
    print("infer weights: ", weights)

    print("  输入: " + str([token_name(t) for t in cards + [query]]))
    # 表头：pos=位置，token=该位置 token 名，q·k/√d=分数，weight=注意力权重
    print(f"  {'pos':>3}  {'token':<13} {'q·k/√d':>9} {'weight':>8}")
    for pos, (token, score, weight) in enumerate(zip(cards + [query], scores, weights)):
        print(f"  {pos:>3}  {token_name(token):<13} {score:>9.3f} {weight:>8.3f}")

    # 取最后一个位置的预测 token：argmax over 词表
    pred = int(mx.argmax(logits[0, -1]).item())
    # 由卡片内容手算出正确答案，用来对照
    expected = answer_for(cards, query)
    # 注意力权重最大的位置（观察它是不是那张正确的卡片）
    top_pos = int(mx.argmax(info["weights"][0, -1]).item())
    print(f"  注意力最高位置: {top_pos} ({token_name(cards[top_pos])})")
    print(f"  预测: {token_name(pred)}   期望: {token_name(expected)}  "
          f"{'正确' if pred == expected else '错误'}")
    print("  Q_last 由最后的 query token 产生；每个 card 的 K/V 由 card token 产生")
    print("  logits = lm_head(o_proj(Σ_i weight_i · V_i))")


def demo_query_swap(model, cards) -> None:
    """固定卡片，只更换最后的 query key，观察权重如何转移。

    Args:
        model: 已训练的 SingleHeadLM 实例。
        cards: list[int]，4 个 card token id（保持不变的上下文）。
    """
    print("== 4. Q/K 的作用：只换最后的 query，卡片 K/V 不变，权重就转移 ==")
    # 对每个可能的 key 都当一次 query：k0..k3
    for query in range(NUM_KEYS):
        # 同一组卡片 + 不同的 query（只改最后一个 token）
        input_ids = mx.array([cards + [query]])
        logits, info = model(input_ids, return_details=True)
        weights = info["weights"][0, -1]  # 最后一个位置对 5 个位置的权重，[L]
        top_pos = int(mx.argmax(weights).item())  # 权重最高的位置
        pred = int(mx.argmax(logits[0, -1]).item())  # 预测的 value token
        expected = answer_for(cards, query)  # 正确答案
        print(
            f"  query {token_name(query)}: 权重最高 -> 位置 {top_pos} "
            f"{token_name(cards[top_pos])} ({float(weights[top_pos]):.3f}), "
            f"预测 {token_name(pred)} (期望 {token_name(expected)})"
        )
    print("  Q 换了 -> Q·K 分数变了 -> softmax 权重变了；K 和 V 本身没变")


def demo_v_swap(model, cards, query) -> None:
    """固定 Q/K 和权重，只交换两个位置的 V，观察预测结果如何变化。

    Args:
        model: 已训练的 SingleHeadLM 实例。
        cards: list[int]，4 个 card token id。
        query: int，查询的 key 编号。
    """
    print("== 5. V 的作用：只交换 V，Q/K 与权重完全不变，结果跟着 V 走 ==")
    input_ids = mx.array([cards + [query]])
    # terms 里的 weights 是 [B, 1, L]，v 是 [B, L, d]
    terms = last_query_terms(model, input_ids)
    weights = terms["weights"]  # [B, 1, L] 最后 query 的注意力权重
    v = terms["v"]  # [B, L, d] 每个位置的 value 向量

    # 找到权重最大的位置，以及一个用来交换的其它位置
    top_pos = int(mx.argmax(weights[0, 0]).item())
    other_pos = 0 if top_pos != 0 else 1  # 避开自己，选位置 0（或 1）

    # 原始输出：用原始 context 走 Wo + lm_head
    base_logits = model.lm_head(model.attn.o_proj(terms["context"]))
    base_pred = int(mx.argmax(base_logits[0, 0]).item())

    # 复制一份 V，只交换两个位置的 V 行；Q 和 K 完全不动
    v_np = np.array(v)
    v_swapped = v_np.copy()
    v_swapped[0, [top_pos, other_pos]] = v_swapped[0, [other_pos, top_pos]]
    # 用同一组 weights 对交换后的 V 重新加权求和
    swapped_context = weights @ mx.array(v_swapped)
    swapped_logits = model.lm_head(model.attn.o_proj(swapped_context))
    swapped_pred = int(mx.argmax(swapped_logits[0, 0]).item())

    print(f"  权重最高位置 {top_pos} ({token_name(cards[top_pos])})，"
          f"交换它与位置 {other_pos} ({token_name(cards[other_pos])}) 的 V")
    print(f"  原预测 {token_name(base_pred)} -> 交换后预测 {token_name(swapped_pred)}")
    print("  两边用的是同一个 weights，只是参与加权平均的 V 变了")
    print("  所以：Q/K 决定「看哪里」，V 决定「取回什么内容」")


def main() -> None:
    """按顺序跑：说明任务 → 看形状 → 训练 → 推理 → 两个对照实验。"""
    demo_task()
    print()

    # 固定随机种子：同一版本/硬件上重复运行结果一致，方便对照学习
    mx.random.seed(0)  # 模型权重初始化种子（MLX）
    rng = np.random.default_rng(0)  # 数据采样种子（NumPy）
    model = SingleHeadLM(VOCAB_SIZE, D_MODEL)
    demo_shapes(model)
    print()

    train_model(model, rng)
    print()

    # 推理用的一组固定卡片：key 1/3/0/2 分别配 value 0/1/2/3
    cards = [card_id(1, 0), card_id(3, 1), card_id(0, 2), card_id(2, 3)]
    query = 2  # 查 key2 -> 应输出 v3
    demo_inference(model, cards, query)
    print()
    demo_query_swap(model, cards)
    print()
    demo_v_swap(model, cards, query)
    print()
    print("== 6. 记住这三句话 ==")
    print("  Q 和 K 做匹配：softmax(QKᵀ/√d) 决定每个位置被选中的权重")
    print("  V 是被搬运的内容：输出是各位置 V 的加权平均")
    print("  训练只给最终答案，Q/K/V 的权重都是靠梯度自己学出来的")


if __name__ == "__main__":
    main()
