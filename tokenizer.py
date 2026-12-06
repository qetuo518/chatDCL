"""chatDCL 的分词：字符级 + 字节回退。

每个汉字是一个 token；词表里没有的字，拆成 UTF-8 字节，用 `<0xNN>` token 表示。
这套约定正好是 llama.cpp 的 SentencePiece 词表格式，所以导出的 GGUF 能被它直接加载。
"""

import json

PAD, USER, ASSIST, END, UNK = 0, 1, 2, 3, 4
SPECIALS = ["<pad>", "<|user|>", "<|assistant|>", "<|end|>", "<unk>"]


def byte_token(i):
    return f"<0x{i:02X}>"


def is_byte_token(tok):
    return len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">")


def load_vocab(path):
    with open(path, encoding="utf-8") as f:
        itos = json.load(f)
    stoi = {t: i for i, t in enumerate(itos)}
    return itos, stoi


def encode(text, stoi):
    out = []
    for ch in text:
        i = stoi.get(ch)
        if i is not None:
            out.append(i)
        else:
            for b in ch.encode("utf-8"):
                out.append(stoi[byte_token(b)])
    return out


def decode(ids, itos):
    out, buf = [], bytearray()

    def flush():
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
            buf.clear()

    for i in ids:
        if i < 0 or i >= len(itos):
            continue
        t = itos[i]
        if is_byte_token(t):
            buf.append(int(t[3:5], 16))
        else:
            flush()
            out.append(t)
    flush()
    return "".join(out)
