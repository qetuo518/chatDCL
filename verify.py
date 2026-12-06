"""核对这份模型是不是真的、是不是同一个。

做三件事：
1. 重算 checkpoint / 训练数据 / 词表的 SHA-256，和 training_proof.json 对比
2. 加载模型，打印参数量，确认结构
3. 用固定种子生成一句话，结果可复现
"""

import hashlib
import json
import os
import sys

import torch

from model import ChatDCL

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "checkpoints", "best.pt")
PROOF = os.path.join(HERE, "training_proof.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if not os.path.exists(PROOF):
        sys.exit("没有 training_proof.json，先跑 report.py")

    proof = json.load(open(PROOF, encoding="utf-8"))
    ok = True

    print("== 1. 文件指纹")
    for key, path in [
        ("checkpoint", CKPT),
        ("train.bin", os.path.join(HERE, "data", "train.bin")),
        ("vocab.json", os.path.join(HERE, "data", "vocab.json")),
    ]:
        now = sha256(path)
        want = proof["hashes"][key]
        same = now == want
        ok &= same
        print(f"  {key:12s} {'一致' if same else '不一致'}  {now[:32]}…")

    print("== 2. 模型结构")
    ck = torch.load(CKPT, map_location="cpu")
    model = ChatDCL(ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval()
    params = model.num_params()
    same = params == proof["params"]
    ok &= same
    print(f"  参数量 {params:,}（凭证 {proof['params']:,}，{'一致' if same else '不一致'}）")
    print(f"  结构 {ck['cfg']['n_layer']} 层 / {ck['cfg']['n_head']} 头 / d_model {ck['cfg']['d_model']}")
    print(f"  训练步数 {ck['step']}")

    print("== 3. 复现一句话（固定种子）")
    itos = json.load(open(os.path.join(HERE, "data", "vocab.json"), encoding="utf-8"))
    stoi = {c: i for i, c in enumerate(itos)}
    torch.manual_seed(0)
    ids = [stoi["<|user|>"]] + [stoi.get(c, stoi["<unk>"]) for c in "你好"] + [stoi["<|end|>"], stoi["<|assistant|>"]]
    out = model.generate(torch.tensor([ids]), max_new_tokens=60, temperature=0.8, top_k=40,
                         stop_id=stoi["<|end|>"])
    text = "".join(itos[i] for i in out[0, len(ids):].tolist() if i < len(itos))
    print(f"  用户：你好")
    print(f"  chatDCL：{text.split('<|end|>')[0].strip()}")

    print("\n结论：" + ("全部通过，这就是凭证里那个模型。" if ok else "有文件对不上，模型被替换或修改过。"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
