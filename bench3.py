"""找出这台机器上最快的「线程数 × batch」组合。

只测真正决定吞吐的两件事：线程数和 batch。dropout 按 config 里当前的值来，
保证测出来的数字就是训练时的数字。
"""

import os
import sys
import time

import numpy as np
import torch

from config import MODEL
from model import ChatDCL

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
data = np.fromfile(os.path.join(HERE, "data", "train.bin"), dtype=np.uint16)

cfg = dict(MODEL)
cfg["vocab_size"] = 4096
T = cfg["block_size"]
print(f"dropout {cfg['dropout']} | 上下文 {T} | 参数约 7.98M | 物理核 8 / 逻辑 16")
print(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY')}")
print()

torch.set_flush_denormal(True)
model = ChatDCL(cfg)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.05)


def make(B):
    ix = torch.randint(len(data) - T - 1, (B,))
    x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
    return x, y


def run(B, iters=3):
    model.train()
    for _ in range(1):                      # 预热一步，把首次分配/预热线程的开销排除
        x, y = make(B)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    t0 = time.time()
    for _ in range(iters):
        x, y = make(B)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    dt = (time.time() - t0) / iters
    return dt, B * T / dt


print(f"{'线程':>4} {'batch':>6} {'s/步':>8} {'tok/s':>9}")
best = None
for nt in (8, 16):
    torch.set_num_threads(nt)
    for B in (64, 96):
        dt, tps = run(B)
        print(f"{nt:>4} {B:>6} {dt:>8.2f} {tps:>9.0f}")
        if best is None or tps > best[0]:
            best = (tps, nt, B, dt)

print()
print(f"最快：线程 {best[1]} × batch {best[2]}，{best[3]:.2f} s/步，{best[0]:.0f} tok/s")
