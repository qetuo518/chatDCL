"""chatDCL 配置：所有可调的东西都在这里。"""

PROJECT = "chatDCL"

# ---------------------------------------------------------------- 模型尺寸
# 扩容规则（重要）：
#   层数 n_layer 是一次性决策 —— 改动它必须"插层"，旧权重只能部分继承。
#   宽度 d_model / ffn 是可调旋钮 —— 用 grow.py 净宽扩宽，权重整体续训，不丢步数。
#   所以 n_layer 定死为 7，以后想变大只加 d_model / n_ff，并且 head_dim 始终保持 32
#   （head_dim 一变 RoPE 频率就变，位置信息全部作废）。
#   上下文字段 block_size 可以改大，RoPE 是按 block_size 现算的，不占权重。
ARCH_LAYERS = 7

PRESETS = {
    # 名字       层数  头数  宽度  上下文   ffn 宽度   参数量(约)
    "1M":   dict(n_layer=3, n_head=4, d_model=128, block_size=256, n_ff=352),   # ~1.01M
    "5M":   dict(n_layer=6, n_head=8, d_model=256, block_size=384, n_ff=704),   # ~5.9M
    "7M":   dict(n_layer=6, n_head=9, d_model=288, block_size=384, n_ff=768),   # ~7.16M，head_dim 保持 32
    "8M":   dict(n_layer=6, n_head=9, d_model=288, block_size=384, n_ff=928),   # ~7.98M，只加宽 ffn
    "8.5M": dict(n_layer=6, n_head=9, d_model=288, block_size=384, n_ff=1024),  # ~8.48M，ffn 再加宽，head_dim 仍 32
    "9M":   dict(n_layer=6, n_head=9, d_model=288, block_size=384, n_ff=1124),  # ~9.00M，仍然只加宽 ffn
    "10M":  dict(n_layer=7, n_head=9, d_model=288, block_size=384, n_ff=1074),  # 10,001,952，深度定稿
    # 以下三档都是 10M 的"净宽扩宽"，层数不变、head_dim 仍 32，
    # 用 grow.py --to 目标名 迁移即可，不需要重训。
    "12.2M": dict(n_layer=7, n_head=10, d_model=320, block_size=384, n_ff=1200),  # 12,246,720
    "14.7M": dict(n_layer=7, n_head=11, d_model=352, block_size=384, n_ff=1320),  # 14,673,824
    "20M":  dict(n_layer=8, n_head=13, d_model=416, block_size=512, n_ff=1248),  # 19,708,832，插层 + 加宽
    "28M":  dict(n_layer=8, n_head=16, d_model=512, block_size=512, n_ff=1408),  # 27,796,000，再往上
}
PRESET = "10M"

MODEL = dict(
    PRESETS[PRESET],
    vocab_target=4096,    # 词表总大小：特殊 token + 字 + 256 个字节 token
    n_byte_tokens=256,    # 字节回退 token，llama.cpp 的 SPM 分词器靠它处理生僻字
    norm_eps=1e-5,
    rope_base=10000.0,
    # 636 万 token 的训练集配 8M 参数，原本 gap 到 0.55 nat，基本靠记忆。
    # 开一点 dropout 压住过拟合，这是"越训越好"的前提。
    dropout=0.08,
)

# ---------------------------------------------------------------- 训练超参
TRAIN = dict(
    batch_size=64,        # CPU 上大 batch 吞吐更高（实测 4646 vs 4026 tok/s）
    max_steps=6800,
    lr=2e-3,
    # 学习率地板原来卡在 2e-4（峰值的 10%），末段等于一直在谷底附近横跳，
    # 收不进去。降到 1e-5，让最后几百步能真正落进极小值。
    min_lr=1e-5,
    warmup_steps=100,
    weight_decay=0.05,
    grad_clip=1.0,
    eval_interval=200,
    eval_batches=20,      # val 只有 33 万 token，10 个 batch 的噪声约 ±0.03
    ckpt_interval=50,      # 50 步存一次盘：随时喊停最多只丢 50 步（约 7 分钟）
    log_interval=20,
    patience=6,           # 连续 6 次评估（1200 步）没刷新 val 就早停
    seed=1337,
)
