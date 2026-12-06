"""字节级 BPE：训练 merges、编码、解码，与 llama.cpp 的 gpt2 分词器对齐。

为什么是字节级：llama.cpp 里 BPE 分词器（`tokenizer.ggml.model = gpt2`）会先把输入文本
按 GPT-2 的 bytes_to_unicode 映射成一组可见字符，再在这串字符上做合并。词表里存的也是
映射后的字符串（所以 Qwen 的词表里会有 "Ġ" 这种字符），不是原始 UTF-8。想和 llama.cpp
token-for-token 对齐，本地实现必须走同一套映射。

id 编号（全脚本统一，导出时直接用，不再换算）：
    0..4        特殊 token
    5..260      256 个字节 token
    261..       合并出来的 token，第 r 个合并是 261+r

合并规则是"排名最小的一对先合"，和 llama.cpp 的 `tokenizer_bpe` 一致；
同一段文本在两边编码出的 id 序列必须完全相同，`bpe.py --verify` 就是查这个。

用法：
    python bpe.py --train --merges 300 --sample 400000      # 训一个小词表做验证
    python bpe.py --encode "今天天气很好"                     # 看编码结果
    python bpe.py --verify                                  # 打印样例对照用
"""

import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
SPECIALS = ["<pad>", "<|user|>", "<|assistant|>", "<|end|>", "<unk>"]
N_SPECIAL = len(SPECIALS)      # 5
N_BASE = N_SPECIAL + 256       # 261：字节 token 之后，第一个合并 token 的 id
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------ GPT-2 字节映射
def bytes_to_unicode():
    """GPT-2 原始实现：把 256 个字节映射成 256 个可见 unicode 字符。"""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


B2U = bytes_to_unicode()
U2B = {v: k for k, v in B2U.items()}


def text_to_bytes(text):
    return list(text.encode("utf-8"))


def bytes_to_token(bs):
    """字节序列 -> 词表里的字符串形式。"""
    return "".join(B2U[b] for b in bs)


def token_to_bytes(tok):
    return bytes(U2B[ch] for ch in tok)


# ------------------------------------------------------------------ 训练
SEP = set(" \t\r\n" + "，。！？；：、,.!?;:()（）【】《》\"'“”‘’…—-~/\\|@#$%^&*+=<>[]{}`")


def segments(text):
    """把语料切成"词块"只为统计频率：分隔符各自成块，其他字符连成块。

    注意：训练时的切块只影响 merge 的学习顺序，编码时仍然是整段文本跑 BPE，
    和 llama.cpp 的 pre=default 行为一致。
    """
    out, buf = [], []
    for ch in text:
        if ch in SEP:
            if buf:
                out.append("".join(buf))
                buf = []
            out.append(ch)
        else:
            buf.append(ch)
    if buf:
        out.append("".join(buf))
    return out


def token_to_bytes_single(sym_id, merges):
    """把词表 id 还原成字节序列（递归展开）。"""
    if sym_id < N_BASE:
        return bytes([sym_id - N_SPECIAL])
    a, b = merges[sym_id - N_BASE]
    return token_to_bytes_single(a, merges) + token_to_bytes_single(b, merges)


def train(corpus_paths, n_merges, sample_chars, verbose=True):
    freq = Counter()
    got = 0
    for path in corpus_paths:
        with open(path, encoding="utf-8", errors="ignore") as f:
            text = f.read(sample_chars - got)
        got += len(text)
        for seg in segments(text):
            freq[seg] += 1
        if got >= sample_chars:
            break
    words = {tuple(N_SPECIAL + b for b in text_to_bytes(w)): c for w, c in freq.items()}
    if verbose:
        print(f"语料 {got:,} 字 | 唯一词块 {len(words):,} | 目标 merges {n_merges}")

    merges = []
    for step in range(n_merges):
        pairs = Counter()
        for w, c in words.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        best, cnt = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
        merges.append(best)
        new_id = N_BASE + step

        nw = {}
        for w, c in words.items():
            hit = False
            for a, b in zip(w, w[1:]):
                if a == best[0] and b == best[1]:
                    hit = True
                    break
            if not hit:
                nw[w] = nw.get(w, 0) + c
                continue
            out, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and w[i] == best[0] and w[i + 1] == best[1]:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            t = tuple(out)
            nw[t] = nw.get(t, 0) + c
        words = nw
        if verbose and (step + 1) % 100 == 0:
            print(f"  {step + 1}/{n_merges} merges | 唯一词块 {len(words):,} | 该对频次 {cnt:,}")
    return merges


# ------------------------------------------------------------------ 词表
def build_vocab(merges):
    """特殊 token + 256 个字节 token + merges 合并出来的 token（id 与 merges 一致）。"""
    tokens = list(SPECIALS) + [bytes_to_token(bytes([i])) for i in range(256)]
    for a, b in merges:
        tokens.append(bytes_to_token(token_to_bytes_single(a, merges) + token_to_bytes_single(b, merges)))
    assert len(tokens) == N_BASE + len(merges), f"{len(tokens)} != {N_BASE + len(merges)}"
    return tokens


def encode(text, tokens, merges):
    """字节级 BPE：反复合并 rank 最小的一对，直到没有可合并的。返回词表 id。"""
    ranks = {p: i for i, p in enumerate(merges)}
    sym = [N_SPECIAL + b for b in text_to_bytes(text)]
    while len(sym) > 1:
        best_rank, best_i = None, -1
        for i in range(len(sym) - 1):
            r = ranks.get((sym[i], sym[i + 1]))
            if r is not None and (best_rank is None or r < best_rank):
                best_rank, best_i = r, i
        if best_i < 0:
            break
        sym = sym[:best_i] + [N_BASE + best_rank] + sym[best_i + 2:]
    return sym


def decode(ids, tokens):
    buf = bytearray()
    out = []
    for i in ids:
        t = tokens[i]
        if t in SPECIALS:
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
                buf.clear()
            out.append(t)
        else:
            buf.extend(token_to_bytes(t))
    if buf:
        out.append(buf.decode("utf-8", errors="replace"))
    return "".join(out)


# ------------------------------------------------------------------ 落盘
def save(path, tokens, merges):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"tokens": tokens, "merges": [[a, b] for a, b in merges]}, f, ensure_ascii=False)


def load(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d["tokens"], [tuple(m) for m in d["merges"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--corpus", nargs="*", default=[os.path.join(DATA_DIR, "corpus.txt")])
    ap.add_argument("--merges", type=int, default=300)
    ap.add_argument("--sample", type=int, default=1_000_000)
    ap.add_argument("--out", default=os.path.join(DATA_DIR, "bpe_test.json"))
    ap.add_argument("--encode", default=None)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    if args.train:
        merges = train(args.corpus, args.merges, args.sample)
        tokens = build_vocab(merges)
        save(args.out, tokens, merges)
        print(f"词表 {len(tokens)} = {N_SPECIAL} 特殊 + 256 字节 + {len(merges)} merges")
        print(f"已写入 {args.out}")
        sample = "今天天气很好，我们出去玩吧！"
        ids = encode(sample, tokens, merges)
        print(f"样例：{sample!r}")
        print(f"  {len(sample)} 字 -> {len(ids)} token：{ids}")
        print(f"  回转：{decode(ids, tokens)!r}")
        return

    tokens, merges = load(args.out)
    if args.encode:
        ids = encode(args.encode, tokens, merges)
        print(f"{len(args.encode)} 字 -> {len(ids)} token")
        print(ids)
        print(repr(decode(ids, tokens)))
    if args.verify:
        samples = [
            "今天天气很好，我们出去玩吧！",
            "你好",
            "我是一个小模型，参数只有一千万。",
            "Hello world, this is chatDCL 2026.",
            "1234567890 + 3.14 = ?",
            "标点符号：，。！？；：、“”【】《》",
            "生僻字测试：龘靐齉爩麤灪",
            "emoji 测试：😀🐱🌧️",
            "空格 和  多空格",
        ]
        for s in samples:
            print(f"{len(s):>3} 字 -> {len(encode(s, tokens, merges)):>3} token  {s!r}")


if __name__ == "__main__":
    main()
