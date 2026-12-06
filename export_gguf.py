"""把 checkpoints/last.pt 导出成 llama.cpp 能直接加载的 GGUF。

架构声明为 `llama`：RoPE + RMSNorm + SwiGLU + 无 bias + 权重共享，
词表用 SentencePiece 风格（字符 token + <0xNN> 字节回退）。

用法：
    python export_gguf.py
    python export_gguf.py --ckpt checkpoints/best.pt --out chatDCL-1M-f16.gguf --dtype f16
"""

import argparse
import os
import sys

import numpy as np
import torch
from gguf import GGUFWriter

from tokenizer import is_byte_token, load_vocab

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TOKEN_NORMAL, TOKEN_UNKNOWN, TOKEN_CONTROL, TOKEN_BYTE = 1, 2, 3, 6

# 写进 GGUF 的对话模板：客户端直接发 {"role":"user","content":"你好"}，
# llama.cpp / Ollama 会自己拼成模型训练时见过的 <|user|>…<|end|><|assistant|>。
CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'user' %}<|user|>{{ m['content'] }}<|end|>"
    "{% elif m['role'] == 'assistant' %}<|assistant|>{{ m['content'] }}<|end|>"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "checkpoints", "last.pt"))
    ap.add_argument("--vocab", default=os.path.join(HERE, "data", "vocab.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--dtype", default="f32", choices=["f16", "f32"])
    ap.add_argument("--bpe", default=None,
                    help="走字节级 BPE 词表：给 bpe.py 产出的 json，分词器类型写 gpt2 + merges")
    ap.add_argument("--bpe-pre", default="default", help="BPE 预切分规则：default / qwen2 / deepseek-llm 等")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = ck["cfg"]
    sd = ck["model"]
    bpe = None
    if args.bpe:
        from bpe import load as load_bpe
        bpe_tokens, bpe_merges = load_bpe(args.bpe)
        itos = bpe_tokens
    else:
        itos, _ = load_vocab(args.vocab)

    n_layer = cfg["n_layer"]
    n_head = cfg["n_head"]
    n_embd = cfg["d_model"]
    n_ctx = cfg["block_size"]
    n_vocab = cfg["vocab_size"]
    n_ff = cfg["n_ff"]
    head_dim = n_embd // n_head
    # lm_head 与 embedding 共享权重，只算一次
    n_params = sum(v.numel() for v in sd.values()) - sd["lm_head.weight"].numel()
    if args.out is None:
        args.out = os.path.join(HERE, f"chatDCL-{n_params/1e6:.1f}M-{args.dtype}.gguf")
    assert len(itos) == n_vocab, f"词表 {len(itos)} 和模型 {n_vocab} 不一致"
    dt = np.float16 if args.dtype == "f16" else np.float32

    def conv(t):
        return t.detach().cpu().numpy().astype(dt)

    def permute_qk(w):
        """把 HF 的 (i, i+d/2) 配对旋转，换成 llama.cpp 的相邻配对旋转。

        llama.cpp 的 llama 架构用 NORM 方式做 RoPE（相邻两维一组），
        而 PyTorch 侧用的是 rotate_half（前后两半配对）。不换的话 RoPE 会错位，
        模型能加载但输出是乱的。
        """
        return (w.reshape(n_head, 2, head_dim // 2, w.shape[1])
                 .swapaxes(1, 2)
                 .reshape(w.shape))

    w = GGUFWriter(args.out, "llama")
    w.add_name(f"chatDCL-{n_params/1e6:.1f}M")
    w.add_description(f"chatDCL {ck.get('step', 0)} steps, char-level, {n_params/1e6:.1f}M params")
    w.add_context_length(n_ctx)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layer)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head)
    w.add_layer_norm_rms_eps(cfg.get("norm_eps", 1e-5))
    w.add_rope_dimension_count(head_dim)
    w.add_rope_freq_base(cfg.get("rope_base", 10000.0))
    w.add_file_type(1 if args.dtype == "f16" else 0)
    w.add_quantization_version(2)

    # ---- 词表：特殊 token + 字 + 字节回退
    types = []
    for i, t in enumerate(itos):
        if i == 4:
            types.append(TOKEN_UNKNOWN)
        elif i < 5:
            types.append(TOKEN_CONTROL)
        elif is_byte_token(t):
            types.append(TOKEN_BYTE)
        else:
            types.append(TOKEN_NORMAL)

    if args.bpe:
        # 字节级 BPE：llama.cpp 的 gpt2 分词器，靠 merges 表合并，
        # 词表里的 token 已经是 bytes_to_unicode 映射后的形式（见 bpe.py）。
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre(args.bpe_pre)      # 不做正则预切分，整段文本直接跑 BPE
        w.add_token_list(itos)
        w.add_token_types(types)
        w.add_token_merges([f"{itos[a]} {itos[b]}" for a, b in bpe_merges])
        w.add_bos_token_id(1)
        w.add_eos_token_id(3)
        w.add_unk_token_id(4)
        w.add_pad_token_id(0)
        w.add_add_bos_token(False)
        w.add_add_eos_token(False)
        w.add_chat_template(CHAT_TEMPLATE)
    else:
        w.add_tokenizer_model("llama")
        w.add_token_list(itos)
        w.add_token_types(types)
        w.add_token_scores([0.0] * len(itos))
        w.add_bos_token_id(1)
        w.add_eos_token_id(3)
        w.add_unk_token_id(4)
        w.add_pad_token_id(0)
        w.add_add_bos_token(False)
        w.add_add_space_prefix(False)      # 中文不需要 sentencepiece 的空格前缀
        w.add_remove_extra_whitespaces(False)
        w.add_chat_template(CHAT_TEMPLATE)

    # ---- 权重：llama.cpp 的 llama 架构张量名
    w.add_tensor("token_embd.weight", conv(sd["tok_emb.weight"]))
    for i in range(n_layer):
        p = f"blocks.{i}."
        w.add_tensor(f"blk.{i}.attn_norm.weight", conv(sd[p + "norm1.weight"]))
        w.add_tensor(f"blk.{i}.attn_q.weight", permute_qk(conv(sd[p + "attn.q_proj.weight"])).astype(dt))
        w.add_tensor(f"blk.{i}.attn_k.weight", permute_qk(conv(sd[p + "attn.k_proj.weight"])).astype(dt))
        w.add_tensor(f"blk.{i}.attn_v.weight", conv(sd[p + "attn.v_proj.weight"]))
        w.add_tensor(f"blk.{i}.attn_output.weight", conv(sd[p + "attn.o_proj.weight"]))
        w.add_tensor(f"blk.{i}.ffn_norm.weight", conv(sd[p + "norm2.weight"]))
        w.add_tensor(f"blk.{i}.ffn_gate.weight", conv(sd[p + "mlp.gate.weight"]))
        w.add_tensor(f"blk.{i}.ffn_up.weight", conv(sd[p + "mlp.up.weight"]))
        w.add_tensor(f"blk.{i}.ffn_down.weight", conv(sd[p + "mlp.down.weight"]))
    w.add_tensor("output_norm.weight", conv(sd["norm.weight"]))
    w.add_tensor("output.weight", conv(sd["tok_emb.weight"]))   # 权重共享

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    size = os.path.getsize(args.out)
    print(f"已导出 {args.out}")
    print(f"  架构 llama | 层 {n_layer} | 宽 {n_embd} | 头 {n_head} | ffn {n_ff} | 上下文 {n_ctx} | 词表 {n_vocab}")
    print(f"  步数 {ck.get('step')} | 精度 {args.dtype} | 大小 {size/1024/1024:.2f} MB")


if __name__ == "__main__":
    main()
