"""把 5.9M 的检查点扩宽成 7.16M，而不是从头再训一遍。

做法是"保持函数基本不变"的扩宽：
- d_model 256 -> 288，正好多出一个完整的 head（head_dim 仍是 32），
  RoPE 频率完全不变，旧 8 个头原样搬过去，第 9 个头用小噪声起头。
- ffn 704 -> 768，多出来的 64 个神经元 gate/up 用小噪声、down 用 0 起头，
  初始时几乎不贡献，训练中慢慢长出来。
- embedding 的新维度给小噪声，output 侧新维度填 0（初始不输出）。

这样扩展后模型的初始输出和旧模型几乎一致，续训等于"接着学 + 长新容量"。

用法：
    python grow.py                       # checkpoints/last.pt -> checkpoints/last.pt（旧版备份为 v5m.pt）
    python grow.py --src checkpoints/last.pt --dst checkpoints/last.pt
"""

import argparse
import os
import shutil
import sys

import torch

from config import MODEL
from model import ChatDCL

HERE = os.path.dirname(os.path.abspath(__file__))
NOISE = 0.02
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def pad(w, rows, cols, row_noise=0.0, col_noise=0.0):
    """把 (r,c) 放进 (rows,cols) 的左上角，新增区域按需填噪声。"""
    out = torch.zeros(rows, cols)
    r, c = w.shape
    out[:r, :c] = w
    if rows > r and row_noise:
        out[r:, :c].normal_(0.0, row_noise)
    if cols > c and col_noise:
        out[:r, c:].normal_(0.0, col_noise)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "checkpoints", "last.pt"))
    ap.add_argument("--dst", default=os.path.join(HERE, "checkpoints", "last.pt"))
    ap.add_argument("--backup", default=os.path.join(HERE, "checkpoints", "v5m.pt"))
    args = ap.parse_args()

    ck = torch.load(args.src, map_location="cpu")
    old_cfg, old_sd = ck["cfg"], ck["model"]
    new_cfg = dict(MODEL)
    new_cfg["vocab_size"] = old_cfg["vocab_size"]
    d0, d1 = old_cfg["d_model"], new_cfg["d_model"]
    f0, f1 = old_cfg["n_ff"], new_cfg["n_ff"]
    h0, h1 = old_cfg["n_head"], new_cfg["n_head"]
    assert d1 // h1 == d0 // h0, "head_dim 必须保持不变，否则 RoPE 频率会变"

    new_model = ChatDCL(new_cfg)
    new_sd = new_model.state_dict()
    out = {}

    out["tok_emb.weight"] = pad(old_sd["tok_emb.weight"], old_sd["tok_emb.weight"].shape[0], d1, col_noise=NOISE)
    out["lm_head.weight"] = out["tok_emb.weight"].clone()   # 权重共享，保持一致
    out["norm.weight"] = pad(old_sd["norm.weight"].reshape(1, -1), 1, d1).flatten()
    out["norm.weight"][d0:] = 1.0

    for i in range(new_cfg["n_layer"]):
        p, o = f"blocks.{i}.", f"blocks.{i}."
        out[o + "norm1.weight"] = pad(old_sd[p + "norm1.weight"].reshape(1, -1), 1, d1).flatten()
        out[o + "norm1.weight"][d0:] = 1.0
        out[o + "norm2.weight"] = pad(old_sd[p + "norm2.weight"].reshape(1, -1), 1, d1).flatten()
        out[o + "norm2.weight"][d0:] = 1.0

        # q/k/v: (d, d) = (n_head*head_dim, d_model)，新增的头在输出侧，新增特征在输入侧
        for name in ("q_proj", "k_proj", "v_proj"):
            out[o + f"attn.{name}.weight"] = pad(old_sd[p + f"attn.{name}.weight"], d1, d1, row_noise=NOISE)
        # o_proj: 输入侧是拼接的头，新增头对应新增列
        out[o + "attn.o_proj.weight"] = pad(old_sd[p + "attn.o_proj.weight"], d1, d1, col_noise=NOISE)

        # SwiGLU: gate/up (ffn, d)，新增神经元在行；down (d, ffn)，新增神经元在列
        out[o + "mlp.gate.weight"] = pad(old_sd[p + "mlp.gate.weight"], f1, d1, row_noise=NOISE)
        out[o + "mlp.up.weight"] = pad(old_sd[p + "mlp.up.weight"], f1, d1, row_noise=NOISE)
        out[o + "mlp.down.weight"] = pad(old_sd[p + "mlp.down.weight"], d1, f1, col_noise=NOISE)

    missing = set(new_sd) - set(out)
    assert not missing, f"漏了权重: {missing}"
    for k, v in out.items():
        assert v.shape == new_sd[k].shape, f"{k}: {v.shape} != {new_sd[k].shape}"
    new_model.load_state_dict(out)

    if os.path.abspath(args.src) == os.path.abspath(args.dst) and not os.path.exists(args.backup):
        shutil.copy2(args.src, args.backup)
        print(f"旧检查点备份到 {args.backup}")

    torch.save({"model": new_model.state_dict(), "step": ck["step"], "cfg": new_cfg,
                "best_val": ck.get("best_val", float("inf"))}, args.dst)
    print(f"{ck['step']} 步的 {sum(v.numel() for v in old_sd.values())/1e6:.2f}M -> "
          f"{new_model.num_params()/1e6:.2f}M，已写入 {args.dst}")
    print(f"  层 {new_cfg['n_layer']} | 宽 {d1} | 头 {h1} | ffn {f1} | 上下文 {new_cfg['block_size']}")


if __name__ == "__main__":
    main()
