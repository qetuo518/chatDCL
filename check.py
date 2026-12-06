"""快速体检：加载检查点，算 val loss，试一句话，报参数量和速度。"""

import os
import sys
import time

import numpy as np
import torch

from model import ChatDCL
from tokenizer import encode, decode

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
torch.set_num_threads(os.cpu_count() or 4)

ck = torch.load(os.path.join(HERE, "checkpoints", "last.pt"), map_location="cpu")
model = ChatDCL(ck["cfg"])
model.load_state_dict(ck["model"])
model.eval()

import json
with open(os.path.join(DATA_DIR, "vocab.json"), encoding="utf-8") as f:
    itos = json.load(f)
stoi = {c: i for i, c in enumerate(itos)}

val = np.fromfile(os.path.join(DATA_DIR, "val.bin"), dtype=np.uint16)
T = model.block_size


def build_mask(ids):
    sp = np.where(np.isin(ids, [stoi["<|user|>"], stoi["<|assistant|>"], stoi["<|end|>"]]))[0]
    m = np.zeros(len(ids), dtype=bool)
    for j in range(len(sp) - 1):
        s, e = sp[j], sp[j + 1]
        if ids[s] == stoi["<|assistant|>"]:
            m[s + 1:e + 1] = True
    return m


@torch.no_grad()
def val_loss(batches=20):
    mask = build_mask(val)
    ls = []
    for _ in range(batches):
        ix = torch.randint(len(val) - T - 1, (16,))
        x = torch.stack([torch.from_numpy(val[i:i + T].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(val[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
        m = torch.stack([torch.from_numpy(mask[i + 1:i + 1 + T]) for i in ix])
        _, loss = model(x, y.masked_fill(~m, -1))
        ls.append(loss.item())
    return sum(ls) / len(ls)


print(f"参数 {model.num_params():,} | 步 {ck['step']} | 层 {ck['cfg']['n_layer']} "
      f"| 宽 {ck['cfg']['d_model']} | ffn {ck['cfg']['n_ff']} | ctx {T}")
print(f"val loss {val_loss():.4f}")

for q in ("你好", "今天天气怎么样", "你是谁"):
    ids = [stoi["<|user|>"]] + encode(q, stoi) + [stoi["<|end|>"], stoi["<|assistant|>"]]
    out = model.generate(torch.tensor([ids]), max_new_tokens=60, temperature=0.3, top_k=40,
                         repetition_penalty=1.15, stop_id=stoi["<|end|>"])
    print(f"  你: {q}\n  它: {decode(out[0, len(ids):].tolist(), itos).replace('<|end|>', '').strip()}")
