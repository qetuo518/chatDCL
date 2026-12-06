"""把已经训过的检查点扩容成更大的模型，而不是从头再训一遍。

支持两种扩容，可以单独用，也可以一起用：

1) 净宽扩宽（--to 目标 preset）：只改 d_model / n_ff，层数不变。
   - d_model 288 -> 320 这类：正好多出完整的 head（head_dim 保持 32），
     RoPE 频率完全不变，旧的头原样搬过去，新头用小噪声起头。
   - ffn 1074 -> 1200：新增的 gate/up 行用噪声、down 的新列用噪声起头，
     初始几乎不贡献，训练中慢慢长出来。
   - embedding 的新维度给小噪声，o_proj 新头列给噪声，norm 新维度置 1。

2) 插层加深（--depth N）：层数增加。
   - 复制中间层（相邻层表征最相似），插在它后面；
   - 把复制层的 o_proj / down 乘一个缩放系数（--gamma，默认 0.5），
     新层初始只贡献一半，前向输出分布不突变，续训时 loss 不跳。
     这是 SOLAR / Llama Pro 那套 depth up-scaling 的做法。
   - 注意：插层是"不用推倒重来"，但不是无损，深模型会有一段重新适应期。
     所以层数最好一次定到位（见 config.py 的 ARCH_LAYERS）。

做完会用 val.bin 实测扩容前后的 loss，确认没把模型搞坏。

用法：
    python grow.py --to 12.2M                     # 10M -> 12.2M，只加宽
    python grow.py --depth 9                      # 7 层 -> 9 层，只加深
    python grow.py --to 20M --depth 8             # 一起做
    python grow.py --to 12.2M --dst checkpoints/v12m.pt --verify 12
"""

import argparse
import os
import shutil
import sys

import numpy as np
import torch

from config import MODEL, PRESETS
from model import ChatDCL

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
NOISE = 0.02
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------ 基础工具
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


def split_layers(sd):
    """把 state dict 拆成 (全局权重 dict, 逐层 list[dict])。"""
    glob, tmp = {}, []
    for k, v in sd.items():
        if k.startswith("blocks."):
            _, n, rest = k.split(".", 2)
            tmp.append((int(n), rest, v))
        else:
            glob[k] = v
    n_layer = max(n for n, _, _ in tmp) + 1
    layers = [dict() for _ in range(n_layer)]
    for n, rest, v in tmp:
        layers[n][rest] = v
    return glob, layers


def join_layers(glob, layers):
    sd = dict(glob)
    for i, lay in enumerate(layers):
        for rest, v in lay.items():
            sd[f"blocks.{i}.{rest}"] = v
    return sd


# ------------------------------------------------------------------ 插层
def grow_depth(sd, old_L, new_L, gamma=0.5, verbose=True):
    """复制中间层并缩放残差分支，把层数从 old_L 扩到 new_L。"""
    if new_L == old_L:
        return sd
    if new_L < old_L:
        raise SystemExit(f"层数只能增加：{old_L} -> {new_L}")
    glob, layers = split_layers(sd)
    src = (old_L - 1) // 2                     # 取中层：相邻层最像，复制损伤最小
    add = new_L - old_L

    new_layers = layers[: src + 1]
    for _ in range(add):
        dup = {k: v.clone() for k, v in layers[src].items()}
        for nm in ("attn.o_proj.weight", "mlp.down.weight"):
            if nm in dup:
                dup[nm] = dup[nm] * gamma      # 新层只贡献 gamma 倍，前向分布不突变
        new_layers.append(dup)
    new_layers += layers[src + 1:]

    assert len(new_layers) == new_L, f"层数对不上 {len(new_layers)} != {new_L}"
    if verbose:
        print(f"  插层：复制第 {src} 层 ×{add}，残差缩放 gamma={gamma}，{old_L} 层 -> {new_L} 层")
    return join_layers(glob, new_layers)


# ------------------------------------------------------------------ 加宽
def grow_width(sd, old_cfg, new_cfg, verbose=True):
    d0, d1 = old_cfg["d_model"], new_cfg["d_model"]
    f0, f1 = old_cfg["n_ff"], new_cfg["n_ff"]
    h0, h1 = old_cfg["n_head"], new_cfg["n_head"]
    if (d0, f0, h0) == (d1, f1, h1):
        return sd
    assert d1 // h1 == d0 // h0, "head_dim 必须保持不变，否则 RoPE 频率会变"
    assert d1 >= d0 and f1 >= f0 and h1 >= h0, "宽度/ffn/头数都只能增加"

    glob, layers = split_layers(sd)
    out = {}

    emb = glob["tok_emb.weight"]
    out["tok_emb.weight"] = pad(emb, emb.shape[0], d1, col_noise=NOISE)
    out["lm_head.weight"] = out["tok_emb.weight"].clone()   # 权重共享，保持一致
    out["norm.weight"] = pad(glob["norm.weight"].reshape(1, -1), 1, d1).flatten()
    out["norm.weight"][d0:] = 1.0

    for i, lay in enumerate(layers):
        o = {}
        for nm in ("norm1", "norm2"):
            v = pad(lay[f"{nm}.weight"].reshape(1, -1), 1, d1).flatten()
            v[d0:] = 1.0
            o[f"{nm}.weight"] = v
        # q/k/v: (n_head*head_dim, d_model)，新增的头在输出侧，新增特征在输入侧
        for nm in ("q_proj", "k_proj", "v_proj"):
            o[f"attn.{nm}.weight"] = pad(lay[f"attn.{nm}.weight"], d1, d1, row_noise=NOISE)
        # o_proj: 输入侧是拼接的头，新增头对应新增列
        o["attn.o_proj.weight"] = pad(lay["attn.o_proj.weight"], d1, d1, col_noise=NOISE)
        # SwiGLU: gate/up (ffn, d)，新增神经元在行；down (d, ffn)，新增神经元在列
        o["mlp.gate.weight"] = pad(lay["mlp.gate.weight"], f1, d1, row_noise=NOISE)
        o["mlp.up.weight"] = pad(lay["mlp.up.weight"], f1, d1, row_noise=NOISE)
        o["mlp.down.weight"] = pad(lay["mlp.down.weight"], d1, f1, col_noise=NOISE)
        layers[i] = o

    if verbose:
        print(f"  加宽：宽 {d0}->{d1} | 头 {h0}->{h1} (head_dim {d0 // h0}) | ffn {f0}->{f1}")
    return join_layers(out, layers)


# ------------------------------------------------------------------ 校验
def verify_loss(cfg, sd, batches, block_size, seed=0):
    """在 val.bin 上用固定窗口算平均 loss，用于对比扩容前后。"""
    path = os.path.join(DATA_DIR, "val.bin")
    if not os.path.exists(path) or batches <= 0:
        return None
    data = np.fromfile(path, dtype=np.uint16)
    model = ChatDCL(cfg)
    model.load_state_dict(sd)
    model.eval()
    g = torch.Generator().manual_seed(seed)
    bs = 8
    tot, n = 0.0, 0
    with torch.no_grad():
        for _ in range(batches):
            ix = torch.randint(len(data) - block_size - 1, (bs,), generator=g)
            x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
            y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
            _, loss = model(x, y)
            tot += loss.item()
            n += 1
    return tot / n


# ------------------------------------------------------------------ 主流程
def build_target_cfg(old_cfg, to_name, depth):
    if to_name:
        if to_name not in PRESETS:
            raise SystemExit(f"没有这个 preset：{to_name}（可选：{', '.join(PRESETS)}）")
        new_cfg = dict(MODEL, **PRESETS[to_name])
    else:
        new_cfg = dict(MODEL)
    new_cfg["vocab_size"] = old_cfg["vocab_size"]
    if depth:
        new_cfg["n_layer"] = depth
    return new_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "checkpoints", "last.pt"))
    ap.add_argument("--dst", default=os.path.join(HERE, "checkpoints", "last.pt"))
    ap.add_argument("--to", default=None, help="目标 preset 名，例如 12.2M；不给就沿用 config 的当前 PRESET")
    ap.add_argument("--depth", type=int, default=0, help="目标层数，不给就用目标 cfg 的层数")
    ap.add_argument("--gamma", type=float, default=0.5, help="插层时复制层残差分支的缩放系数")
    ap.add_argument("--verify", type=int, default=8, help="扩容前后各在 val 上测几个 batch（0 关闭）")
    ap.add_argument("--backup", default=None, help="src==dst 时旧检查点的备份路径")
    args = ap.parse_args()

    if not os.path.exists(args.src):
        raise SystemExit(f"找不到检查点：{args.src}")
    ck = torch.load(args.src, map_location="cpu")
    old_cfg, old_sd = ck["cfg"], ck["model"]
    new_cfg = build_target_cfg(old_cfg, args.to, args.depth)

    print(f"源：{args.src} @ {ck['step']} 步")
    print(f"旧：层 {old_cfg['n_layer']} | 宽 {old_cfg['d_model']} | 头 {old_cfg['n_head']} "
          f"| ffn {old_cfg['n_ff']} | 上下文 {old_cfg['block_size']}")

    sd = grow_depth(old_sd, old_cfg["n_layer"], new_cfg["n_layer"], args.gamma)
    sd = grow_width(sd, old_cfg, new_cfg)

    model = ChatDCL(new_cfg)
    tgt = model.state_dict()
    missing = set(tgt) - set(sd)
    assert not missing, f"漏了权重: {missing}"
    for k, v in sd.items():
        assert v.shape == tgt[k].shape, f"{k}: {v.shape} != {tgt[k].shape}"
    model.load_state_dict(sd)

    old_n = ChatDCL(old_cfg).num_params()   # 权重共享的 lm_head 不能重复计数
    print(f"新：层 {new_cfg['n_layer']} | 宽 {new_cfg['d_model']} | 头 {new_cfg['n_head']} "
          f"| ffn {new_cfg['n_ff']} | 上下文 {new_cfg['block_size']}")
    print(f"参数：{old_n / 1e6:.2f}M -> {model.num_params() / 1e6:.2f}M")

    if args.verify > 0:
        b = min(new_cfg["block_size"], old_cfg["block_size"])
        lo = verify_loss(old_cfg, old_sd, args.verify, b)
        ln = verify_loss(new_cfg, sd, args.verify, b)
        if lo is None:
            print("val.bin 不存在，跳过 loss 校验")
        else:
            flag = "正常" if abs(ln - lo) < 0.35 else "偏大：把 --gamma 调小，或分几次小步加深"
            print(f"val loss（同一批随机窗口，{args.verify}×8 条）：{lo:.4f} -> {ln:.4f}"
                  f"（Δ {ln - lo:+.4f}，{flag}）")

    if os.path.abspath(args.src) == os.path.abspath(args.dst):
        bak = args.backup or os.path.join(
            HERE, "checkpoints",
            f"pre_grow_L{old_cfg['n_layer']}_d{old_cfg['d_model']}_f{old_cfg['n_ff']}_step{ck['step']}.pt")
        if not os.path.exists(bak):
            shutil.copy2(args.src, bak)
            print(f"旧检查点备份到 {bak}")

    blob = {"model": model.state_dict(), "step": ck["step"], "cfg": new_cfg,
            "best_val": ck.get("best_val", float("inf"))}
    # 保留 lr 曲线锚点，续训时不会把学习率重算回去
    for k in ("total_steps", "lr_start_step"):
        if k in ck:
            blob[k] = ck[k]
    torch.save(blob, args.dst)
    print(f"已写入 {args.dst}（{os.path.getsize(args.dst) / 1e6:.1f} MB）")
    print("续训：把 config.py 的 PRESET 改成目标名，然后 python train.py --resume --steps <总步数>")


if __name__ == "__main__":
    main()
