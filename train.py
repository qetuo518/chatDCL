"""训练 chatDCL。

用法：
    python prepare_data.py         # 先准备数据
    python train.py                # 从头训练
    python train.py --steps 8000   # 多训一点
    python train.py --resume       # 接着上次的检查点继续
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

from config import MODEL, TRAIN
from model import ChatDCL

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
CKPT_DIR = os.path.join(HERE, "checkpoints")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_vocab():
    with open(os.path.join(DATA_DIR, "vocab.json"), encoding="utf-8") as f:
        itos = json.load(f)
    return itos, {ch: i for i, ch in enumerate(itos)}


def build_model(vocab_actual):
    cfg = dict(MODEL)
    cfg["vocab_size"] = max(cfg.pop("vocab_target"), math.ceil(vocab_actual / 128) * 128)
    return ChatDCL(cfg), cfg


def get_batch(data, batch_size, block_size, device, mask=None):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    if mask is not None:
        m = torch.stack([torch.from_numpy(mask[i + 1:i + 1 + block_size]) for i in ix])
        y = y.masked_fill(~m, -1)
    return x.to(device), y.to(device)


def build_answer_mask(ids, stoi):
    """标记"这个 token 该不该算 loss"：只算 <|assistant|> 之后到 <|end|> 之间的答案。

    同样的算力全部花在学"怎么答"上，而不是一半花在复现用户问句。
    """
    specials = np.where(np.isin(ids, [stoi["<|user|>"], stoi["<|assistant|>"], stoi["<|end|>"]]))[0]
    mask = np.zeros(len(ids), dtype=bool)
    for j in range(len(specials) - 1):
        s, e = specials[j], specials[j + 1]
        if ids[s] == stoi["<|assistant|>"]:
            mask[s + 1:e + 1] = True     # 含结尾的 <|end|>，模型要学会停
    return mask


def lr_at(step, args):
    if step < TRAIN["warmup_steps"]:
        return args.lr * (step + 1) / TRAIN["warmup_steps"]
    ratio = (step - TRAIN["warmup_steps"]) / max(1, args.steps - TRAIN["warmup_steps"])
    ratio = min(1.0, ratio)
    return TRAIN["min_lr"] + 0.5 * (args.lr - TRAIN["min_lr"]) * (1 + math.cos(math.pi * ratio))


@torch.no_grad()
def estimate_loss(model, data, device, batches, mask=None):
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = get_batch(data, TRAIN["batch_size"], model.block_size, device, mask)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def preview(model, stoi, itos, device, prompt="你好"):
    from tokenizer import decode as tok_decode, encode as tok_encode
    ids = [stoi["<|user|>"]] + tok_encode(prompt, stoi) + [stoi["<|end|>"], stoi["<|assistant|>"]]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=80, temperature=0.8, top_k=40,
                         stop_id=stoi["<|end|>"])
    text = tok_decode(out[0, len(ids):].tolist(), itos)
    return text.replace("<|end|>", "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=TRAIN["max_steps"])
    ap.add_argument("--batch", type=int, default=TRAIN["batch_size"])
    ap.add_argument("--lr", type=float, default=TRAIN["lr"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-answer-mask", action="store_true", help="关闭 assistant-only loss")
    args = ap.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.manual_seed(TRAIN["seed"])
    # CPU 训练时把线程数拉满，默认只用到一半核
    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_data = np.fromfile(os.path.join(DATA_DIR, "train.bin"), dtype=np.uint16)
    val_data = np.fromfile(os.path.join(DATA_DIR, "val.bin"), dtype=np.uint16)
    if len(train_data) < 1000:
        sys.exit("训练数据太少，先跑 prepare_data.py，或者往语料里再多写点对话。")
    itos, stoi = load_vocab()

    train_mask = None
    val_mask = None
    if not args.no_answer_mask:
        train_mask = build_answer_mask(train_data, stoi)
        val_mask = build_answer_mask(val_data, stoi)
        print(f"答案掩码 | train 计入 loss 的 token {train_mask.sum():,}/{len(train_mask):,} ({train_mask.mean()*100:.1f}%)")

    model, cfg = build_model(len(itos))
    model.to(device)
    print(f"chatDCL | 参数 {model.num_params():,} | 词表 {cfg['vocab_size']} | 上下文 {cfg['block_size']} | 设备 {device}")
    print(f"数据 | train {len(train_data):,} tokens | val {len(val_data):,} tokens")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=TRAIN["weight_decay"])

    start_step = 0
    best_val = float("inf")
    ckpt_path = os.path.join(CKPT_DIR, "last.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            try:
                opt.load_state_dict(ck["opt"])
            except ValueError:
                print("优化器状态和模型形状对不上（模型被扩宽过），重新初始化优化器")
        start_step = ck["step"]
        best_val = ck.get("best_val", best_val)
        print(f"从第 {start_step} 步继续")

    log_path = os.path.join(HERE, "metrics.csv")
    if start_step == 0 or not os.path.exists(log_path):
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("step,train_loss,val_loss,lr,elapsed_s\n")

    def save(step, val, is_best=False):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                    "cfg": cfg, "best_val": val}, ckpt_path)
        if is_best:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "cfg": cfg, "best_val": val},
                       os.path.join(CKPT_DIR, "best.pt"))

    model.train()
    t0 = time.time()
    running = None
    for step in range(start_step, args.steps):
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = get_batch(train_data, args.batch, model.block_size, device, train_mask)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN["grad_clip"])
        opt.step()

        l = loss.item()
        running = l if running is None else 0.9 * running + 0.1 * l

        if (step + 1) % TRAIN["log_interval"] == 0:
            speed = (time.time() - t0) / (step + 1 - start_step)
            print(f"step {step+1:5d}/{args.steps} | loss {running:.4f} | lr {lr:.2e} | {speed*1000:.0f} ms/step")

        if (step + 1) % TRAIN["eval_interval"] == 0 or step + 1 == args.steps:
            val = estimate_loss(model, val_data, device, TRAIN["eval_batches"], val_mask)
            elapsed = time.time() - t0
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step+1},{running:.4f},{val:.4f},{lr:.6e},{elapsed:.1f}\n")
            print(f"  eval @ {step+1}: train {running:.4f} | val {val:.4f} | {preview(model, stoi, itos, device)!r}")
            is_best = val < best_val
            best_val = min(best_val, val)
            save(step + 1, best_val, is_best)

        if (step + 1) % TRAIN["ckpt_interval"] == 0:
            save(step + 1, best_val)

    save(args.steps, best_val, not os.path.exists(os.path.join(CKPT_DIR, "best.pt")))
    print(f"训练结束，检查点存在 {CKPT_DIR}")
    print("试试效果：python sample.py")


if __name__ == "__main__":
    main()
