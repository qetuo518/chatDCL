"""chatDCL 配置：所有可调的东西都在这里。"""

PROJECT = "chatDCL"

# ---------------------------------------------------------------- 模型尺寸
# 当前目标：约 1M 参数。想变大就换下面的 preset 名字，或者自己改数字。
PRESETS = {
    # 名字       层数  头数  宽度  上下文   ffn 宽度   参数量(约)
    "1M":   dict(n_layer=3, n_head=4, d_model=128, block_size=256, n_ff=352),   # ~1.01M
    "5M":   dict(n_layer=6, n_head=8, d_model=256, block_size=384, n_ff=704),   # ~5.9M
    "7M":   dict(n_layer=6, n_head=9, d_model=288, block_size=384, n_ff=768),   # ~7.16M，head_dim 保持 32
    "20M":  dict(n_layer=8, n_head=8, d_model=512, block_size=512, n_ff=1408),  # ~20M
}
PRESET = "7M"

MODEL = dict(
    PRESETS[PRESET],
    vocab_target=4096,    # 词表总大小：特殊 token + 字 + 256 个字节 token
    n_byte_tokens=256,    # 字节回退 token，llama.cpp 的 SPM 分词器靠它处理生僻字
    norm_eps=1e-5,
    rope_base=10000.0,
    dropout=0.0,
)

# ---------------------------------------------------------------- 训练超参
TRAIN = dict(
    batch_size=16,
    max_steps=6000,
    lr=2e-3,
    min_lr=2e-4,
    warmup_steps=100,
    weight_decay=0.01,
    grad_clip=1.0,
    eval_interval=250,
    eval_batches=20,
    ckpt_interval=500,
    log_interval=20,
    seed=1337,
)
