"""把 data/corpus.txt 变成模型能读的数字。

语料格式（一行一句，可以有很多段对话）：
    用户：你好
    助手：你好呀
空行代表一段对话结束。

输出（都在 data/ 下）：
    vocab.json   字表
    train.bin    训练用 token 序列 (uint16)
    val.bin      验证用 token 序列 (uint16)
"""

import glob
import json
import os
import random
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
CORPUS = os.path.join(DATA_DIR, "corpus.txt")

SPECIALS = ["<pad>", "<|user|>", "<|assistant|>", "<|end|>", "<unk>"]
PAD, USER, ASSIST, END, UNK = 0, 1, 2, 3, 4

def parse(path):
    """返回 [[(role, text), ...], ...]，每段是一轮对话。"""
    dialogues, turns = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if turns:
                    dialogues.append(turns)
                    turns = []
                continue
            for prefix, role in (("用户：", "user"), ("用户:", "user"),
                                 ("助手：", "assistant"), ("助手:", "assistant"),
                                 ("<用户>", "user"), ("<助手>", "assistant")):
                if line.startswith(prefix):
                    # 上一句是助手、这一句又是用户，说明是一段新对话
                    if role == "user" and turns and turns[-1][0] == "assistant":
                        dialogues.append(turns)
                        turns = []
                    turns.append((role, line[len(prefix):].strip()))
                    break
            else:
                # 没有前缀的行当作上一句的续行
                if turns:
                    role, text = turns[-1]
                    turns[-1] = (role, text + line)
    if turns:
        dialogues.append(turns)
    return dialogues


def main():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "corpus*.txt")))
    if not files:
        sys.exit(f"找不到语料文件：{CORPUS}")

    dialogues = []
    for path in files:
        part = parse(path)
        print(f"读入 {os.path.basename(path)}: {len(part):,} 段")
        dialogues += part
    if not dialogues:
        sys.exit("语料是空的，先按 用户：/助手： 的格式写点对话吧。")

    from config import MODEL
    from tokenizer import encode as tok_encode, byte_token

    n_bytes = MODEL.get("n_byte_tokens", 256)
    max_chars = MODEL["vocab_target"] - len(SPECIALS) - n_bytes

    # 按字频取前 max_chars 个字；剩下的字不丢弃，编码时拆成字节 token
    freq = Counter(ch for d in dialogues for _, t in d for ch in t)
    kept_chars = [ch for ch, _ in freq.most_common(max_chars)]
    total = sum(freq.values())
    covered = sum(c for _, c in freq.most_common(max_chars))
    itos = SPECIALS + sorted(kept_chars) + [byte_token(i) for i in range(n_bytes)]
    stoi = {ch: i for i, ch in enumerate(itos)}
    vocab_size = len(itos)
    print(f"对话段数: {len(dialogues):,}")
    print(f"字符总数: {total:,}")
    print(f"不同字符: {len(freq):,}，保留 {len(kept_chars):,} 个，覆盖 {covered / total:.3%}")
    print(f"词表大小: {vocab_size}（含 {n_bytes} 个字节回退 token）")

    def encode(text):
        return tok_encode(text, stoi)

    def encode_dialogue(turns):
        out = []
        for role, text in turns:
            out.append(USER if role == "user" else ASSIST)
            out += encode(text)
            out.append(END)
        return out

    random.seed(0)
    random.shuffle(dialogues)
    n_val = max(1, int(len(dialogues) * 0.05))
    val_d, train_d = dialogues[:n_val], dialogues[n_val:]

    train_ids = np.array([i for d in train_d for i in encode_dialogue(d)], dtype=np.uint16)
    val_ids = np.array([i for d in val_d for i in encode_dialogue(d)], dtype=np.uint16)

    train_ids.tofile(os.path.join(DATA_DIR, "train.bin"))
    val_ids.tofile(os.path.join(DATA_DIR, "val.bin"))
    with open(os.path.join(DATA_DIR, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(itos, f, ensure_ascii=False)

    print(f"train tokens: {len(train_ids):,}  val tokens: {len(val_ids):,}")
    print("完成，可以开始训练了：python train.py")


if __name__ == "__main__":
    main()
