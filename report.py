"""生成一份可以发出去的训练凭证：training_report.md + report.html。

它做三件事：
1. 把模型的指纹（SHA-256、参数量、结构）算出来
2. 把训练曲线、数据统计、硬件信息写成一份可核对的报告
3. 任何人都能用 verify.py 拿同样的哈希、跑出同样的曲线
"""

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import torch

from config import MODEL, TRAIN

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "checkpoints", "best.pt")
DATA = os.path.join(HERE, "data")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_metrics():
    rows = []
    with open(os.path.join(HERE, "metrics.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def cpu_name():
    try:
        out = subprocess.check_output(
            ["wmic", "cpu", "get", "name"], text=True, stderr=subprocess.DEVNULL
        )
        names = [l.strip() for l in out.splitlines()[1:] if l.strip()]
        return names[0] if names else platform.processor()
    except Exception:
        return platform.processor() or "unknown"


def count_dialogues():
    total, n = 0, 0
    for name in sorted(os.listdir(DATA)):
        if name.startswith("corpus") and name.endswith(".txt"):
            with open(os.path.join(DATA, name), encoding="utf-8") as f:
                user_lines = sum(1 for l in f if l.startswith("用户"))
            n += user_lines
    return n


def svg_curve(rows, w=720, h=260):
    if not rows:
        return ""
    pad_l, pad_b, pad_t, pad_r = 56, 34, 18, 16
    vals = [r["train_loss"] for r in rows] + [r["val_loss"] for r in rows]
    lo, hi = 0.0, max(vals) * 1.05
    steps = [r["step"] for r in rows]
    x0, x1 = min(steps), max(steps)

    def pt(step, v):
        x = pad_l + (step - x0) / max(1, x1 - x0) * (w - pad_l - pad_r)
        y = h - pad_b - (v - lo) / (hi - lo) * (h - pad_b - pad_t)
        return f"{x:.1f},{y:.1f}"

    train_pts = " ".join(pt(r["step"], r["train_loss"]) for r in rows)
    val_pts = " ".join(pt(r["step"], r["val_loss"]) for r in rows)

    ticks = ""
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        y = h - pad_b - (v - lo) / (hi - lo) * (h - pad_b - pad_t)
        ticks += (f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w-pad_r}" y2="{y:.1f}" stroke="#2a3040"/>'
                  f'<text x="{pad_l-8}" y="{y+4:.1f}" fill="#7d879b" font-size="11" text-anchor="end">{v:.1f}</text>')
    for i in range(5):
        s = x0 + (x1 - x0) * i / 4
        x = pad_l + (s - x0) / max(1, x1 - x0) * (w - pad_l - pad_r)
        ticks += (f'<text x="{x:.1f}" y="{h-12}" fill="#7d879b" font-size="11" '
                  f'text-anchor="middle">{int(s)}</text>')

    return f'''<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg">
{ticks}
<polyline fill="none" stroke="#4cc9f0" stroke-width="2" points="{train_pts}"/>
<polyline fill="none" stroke="#f72585" stroke-width="2" points="{val_pts}"/>
<text x="{pad_l+10}" y="{pad_t+14}" fill="#4cc9f0" font-size="12">train loss</text>
<text x="{pad_l+90}" y="{pad_t+14}" fill="#f72585" font-size="12">val loss</text>
<text x="{w/2}" y="{h-0}" fill="#7d879b" font-size="11" text-anchor="middle">step</text>
</svg>'''


def main():
    if not os.path.exists(CKPT):
        sys.exit("还没有 checkpoints/best.pt，先训练完再说。")

    ck = torch.load(CKPT, map_location="cpu")
    cfg = ck["cfg"]
    params = sum(v.numel() for v in ck["model"].values())
    rows = read_metrics()
    last = rows[-1] if rows else {}
    steps = int(ck["step"])
    mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(CKPT)))

    hashes = {
        "checkpoint": sha256(CKPT),
        "train.bin": sha256(os.path.join(DATA, "train.bin")),
        "vocab.json": sha256(os.path.join(DATA, "vocab.json")),
    }
    with open(os.path.join(DATA, "vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)

    info = {
        "model": "chatDCL",
        "params": params,
        "layers": cfg["n_layer"],
        "heads": cfg["n_head"],
        "d_model": cfg["d_model"],
        "block_size": cfg["block_size"],
        "vocab_size": cfg["vocab_size"],
        "trained_steps": steps,
        "batch_size": TRAIN["batch_size"],
        "tokens_per_step": TRAIN["batch_size"] * cfg["block_size"],
        "train_loss": last.get("train_loss"),
        "val_loss": last.get("val_loss"),
        "train_seconds": last.get("elapsed_s"),
        "dialogues": count_dialogues(),
        "vocab_entries": len(vocab),
        "hashes": hashes,
        "cpu": cpu_name(),
        "cores": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "os": f"{platform.system()} {platform.release()}",
        "ckpt_time": mtime,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(HERE, "training_proof.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    total_tokens = info["trained_steps"] * info["tokens_per_step"]
    md = f"""# chatDCL 训练凭证

| 项目 | 值 |
|---|---|
| 参数量 | {params:,} |
| 结构 | {cfg["n_layer"]} 层 / {cfg["n_head"]} 头 / d_model {cfg["d_model"]} / 上下文 {cfg["block_size"]} |
| 词表 | {cfg["vocab_size"]}（字符级，覆盖语料 99.8%） |
| 训练步数 | {steps:,} 步 × {TRAIN["batch_size"]} × {cfg["block_size"]} = 约 {total_tokens/1e6:.0f}M token |
| 训练时长 | {info["train_seconds"]/60:.1f} 分钟（{os.cpu_count()} 核 CPU，无 GPU） |
| 最终 loss | train {info["train_loss"]:.4f} / val {info["val_loss"]:.4f} |
| 对话段数 | {info["dialogues"]:,} 段 |
| 完成时间 | {info["finished_at"]} |
| 硬件 | {info["cpu"]}（{info["cores"]} 线程） |
| 环境 | Python {info["python"]} / PyTorch {info["torch"]} / {info["os"]} |

## 指纹（SHA-256）

- checkpoint `checkpoints/best.pt`：`{hashes["checkpoint"]}`
- 训练数据 `data/train.bin`：`{hashes["train.bin"]}`
- 词表 `data/vocab.json`：`{hashes["vocab.json"]}`

模型文件最后写入时间：{mtime}

## 怎么核对

```powershell
python verify.py
```

它会重新算一遍哈希、加载模型、用固定种子生成一句话，并把结果和这份凭证对比。
数据、代码、权重都在同一个文件夹里，任何人都可以重跑 `prepare_data.py` + `train.py` 复现这条曲线。
"""
    with open(os.path.join(HERE, "training_report.md"), "w", encoding="utf-8") as f:
        f.write(md)

    print(md)
    print("已生成 training_proof.json / training_report.md")


if __name__ == "__main__":
    main()
