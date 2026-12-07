"""chatDCL 的模型本体：LLaMA 风格的 decoder-only Transformer。

和 v1 的差别：RoPE 位置编码、RMSNorm、SwiGLU 前馈、无 bias、权重共享。
这样导出的 GGUF 是 llama.cpp 的 `llama` 架构，能直接被 llama.cpp / Ollama 加载。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * self.weight


def build_rope(head_dim, max_len, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    freqs = torch.outer(t, inv_freq)               # [T, D/2]
    emb = torch.cat([freqs, freqs], dim=-1)        # [T, D]
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    # x: [B, H, T, D]   cos/sin: [T, D] -> [1, 1, T, D]
    return x * cos[None, None] + rotate_half(x) * sin[None, None]


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg["n_head"]
        self.head_dim = cfg["d_model"] // cfg["n_head"]
        self.q_proj = nn.Linear(cfg["d_model"], cfg["d_model"], bias=False)
        self.k_proj = nn.Linear(cfg["d_model"], cfg["d_model"], bias=False)
        self.v_proj = nn.Linear(cfg["d_model"], cfg["d_model"], bias=False)
        self.o_proj = nn.Linear(cfg["d_model"], cfg["d_model"], bias=False)
        self.dropout = cfg["dropout"]

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # 这里固定 dropout_p=0：CPU 上只要 dropout_p>0，PyTorch 就走不了融合的
        # SDPA 实现，退化到朴素路径，实测 6.5 s/步 变 20 s/步、内存从 2.5 GB 涨到 4.9 GB。
        # 正则化交给 embedding / MLP 的 dropout（config 里的 cfg["dropout"]）。
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg["d_model"], cfg["n_ff"], bias=False)
        self.up = nn.Linear(cfg["d_model"], cfg["n_ff"], bias=False)
        self.down = nn.Linear(cfg["n_ff"], cfg["d_model"], bias=False)
        self.drop = nn.Dropout(cfg["dropout"])

    def forward(self, x):
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg["d_model"], cfg["norm_eps"])
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg["d_model"], cfg["norm_eps"])
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class ChatDCL(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.block_size = cfg["block_size"]
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
        self.drop = nn.Dropout(cfg["dropout"])
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg["n_layer"])])
        self.norm = RMSNorm(cfg["d_model"], cfg["norm_eps"])
        self.lm_head = nn.Linear(cfg["d_model"], cfg["vocab_size"], bias=False)
        self.lm_head.weight = self.tok_emb.weight  # 权重共享
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg["n_layer"]))
        head_dim = cfg["d_model"] // cfg["n_head"]
        cos, sin = build_rope(head_dim, cfg["block_size"], cfg.get("rope_base", 10000.0))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok_emb(idx))
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=120, temperature=0.8, top_k=40, top_p=1.0,
                 repetition_penalty=1.0, stop_id=None):
        self.eval()
        # 只惩罚本次新生成的 token：把提示词也一起惩罚会让模型刻意躲开问题里的字
        base_len = idx.shape[1]
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size:])
            logits = logits[:, -1, :].float()

            # 重复惩罚：已经出现过的字，压低它的分数，避免车轱辘话
            if repetition_penalty and repetition_penalty != 1.0 and idx.shape[1] > base_len:
                gen_ids = idx[:, base_len:]
                score = torch.gather(logits, 1, gen_ids)
                score = torch.where(score < 0, score * repetition_penalty,
                                    score / repetition_penalty)
                logits = logits.scatter(1, gen_ids, score)

            logits = logits / max(temperature, 1e-4)
            if top_k:
                k = min(top_k, logits.size(-1))
                thresh = torch.topk(logits, k)[0][..., -1, None]
                logits = logits.masked_fill(logits < thresh, float("-inf"))
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                remove = probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if stop_id is not None and (next_id == stop_id).all():
                break
        return idx
