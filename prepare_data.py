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
                    # 连续两条 user（说明上一段没写助手回复）当作新对话；
                    # 其余情况一律并进同一段 —— 这样一段可以有很多轮，
                    # 模型才学得到"上一句指代什么"。
                    if role == "user" and turns and turns[-1][0] == "user":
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
    import argparse

    ap = argparse.ArgumentParser(description="语料 -> vocab.json + train.bin / val.bin")
    ap.add_argument("--vocab", default=None,
                    help="复用已有的 vocab.json（换了语料但想接着用老检查点时必加，"
                         "否则字频排序变化会让 token id 全部错位）")
    ap.add_argument("--corpus", default=None,
                    help="只读这几份语料（逗号分隔，相对 data/ 或绝对路径）。"
                         "不写就按老规矩读 data/corpus*.txt 全部")
    args = ap.parse_args()

    if args.corpus:
        files = []
        for p in args.corpus.split(","):
            p = p.strip()
            files.append(p if os.path.isabs(p) else os.path.join(DATA_DIR, p))
        for p in files:
            if not os.path.exists(p):
                sys.exit(f"找不到语料文件：{p}")
    else:
        files = sorted(glob.glob(os.path.join(DATA_DIR, "corpus*.txt")))
        if not files:
            sys.exit(f"找不到语料文件：{CORPUS}")
        if len(files) > 1:
            print(f"注意：data/ 下匹配到 {len(files)} 个 corpus*.txt，会全部读进来：")
            for p in files:
                print(f"  - {os.path.basename(p)}")
            print("  只想要其中一份就加 --corpus data/xxx.txt")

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

    if args.vocab:
        with open(args.vocab, encoding="utf-8") as f:
            itos = json.load(f)
        stoi = {t: i for i, t in enumerate(itos)}
        total = sum(len(t) for d in dialogues for _, t in d)
        covered = sum(1 for d in dialogues for _, t in d for ch in t if ch in stoi)
        print(f"复用词表 {args.vocab}（{len(itos)} 项），字面覆盖率 {covered / total:.3%}")
    else:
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
    if args.vocab:
        print(f"词表大小: {len(itos)}（复用，覆盖 {covered / total:.3%} 的字）")
    else:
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
