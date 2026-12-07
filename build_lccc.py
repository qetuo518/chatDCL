"""把 LCCC（清华多轮中文对话）转成 chatDCL 的语料格式。

LCCC 每条是一个"会话"：一个 JSON 数组，里面是 2~N 句交替的发言。
本脚本把它映射成 用户 / 助手 交替的多轮对话，写到 data/corpus_lccc.txt：

    用户：第一句
    助手：第二句
    用户：第三句

    （空行分段落）

这样 prepare_data.py 的 parse() 就能直接吃进去，编码成
<|user|>…<|end|><|assistant|>…<|end|>… 的多轮序列 —— 这是原语料完全没有的能力。

用法：
    python build_lccc.py --src raw/lccc/x/LCCC-base_train.json --chars 10000000
"""

import argparse
import json
import os
import re
import sys

CJK = re.compile(r"[\u4e00-\u9fff]")
HERE = os.path.dirname(os.path.abspath(__file__))


def iter_sessions(path):
    """流式解析顶层 JSON 数组，逐条 yield 一个会话（不把 900MB 全读进内存）。"""
    with open(path, encoding="utf-8") as f:
        depth = 0
        buf = []
        in_str = False
        esc = False
        started = False
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            for ch in chunk:
                if in_str:
                    buf.append(ch)
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                    buf.append(ch)
                    continue
                if ch == "[":
                    depth += 1
                    if depth == 2:
                        started = True
                        buf = ["["]
                    elif depth == 1:
                        continue
                    continue
                if ch == "]":
                    depth -= 1
                    if depth == 1 and started:
                        buf.append("]")
                        try:
                            yield json.loads("".join(buf))
                        except Exception:
                            pass
                        started = False
                        buf = []
                    continue
                if started:
                    buf.append(ch)


def clean_utt(text):
    # LCCC 是"字 与 字 之间加空格"的格式，去掉空格即还原；顺带压掉多余空白
    s = text.replace(" ", "").replace("\u3000", "").strip()
    s = re.sub(r"\s+", "", s)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "raw", "lccc", "x", "LCCC-base_train.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "corpus_lccc.txt"))
    ap.add_argument("--chars", type=int, default=10_000_000, help="目标字符数（按写入量截断）")
    ap.add_argument("--min-turn", type=int, default=4, help="至少几轮才收（4 轮 = 2 个来回）")
    ap.add_argument("--max-turn", type=int, default=8)
    ap.add_argument("--max-utt", type=int, default=50, help="单句最长字符数")
    ap.add_argument("--max-session", type=int, default=300, help="整段会话最长字符数")
    args = ap.parse_args()

    if not os.path.exists(args.src):
        sys.exit(f"找不到 {args.src}")

    written = 0
    n_ok = n_seen = 0
    seen = set()
    turns_hist = {}

    with open(args.out, "w", encoding="utf-8") as fo:
        for sess in iter_sessions(args.src):
            n_seen += 1
            if not isinstance(sess, list):
                continue
            utts = [clean_utt(u) for u in sess if isinstance(u, str)]
            utts = [u for u in utts if u]
            if not (args.min_turn <= len(utts) <= args.max_turn):
                continue
            if any(len(u) > args.max_utt or len(u) < 2 for u in utts):
                continue
            if not all(CJK.search(u) for u in utts):
                continue
            total = sum(len(u) for u in utts)
            if total > args.max_session:
                continue
            key = utts[0] + "|" + utts[1]
            if key in seen:
                continue
            seen.add(key)

            lines = []
            for i, u in enumerate(utts):
                lines.append(("用户：" if i % 2 == 0 else "助手：") + u)
            block = "\n".join(lines) + "\n\n"
            fo.write(block)
            written += len(block)
            n_ok += 1
            turns_hist[len(utts)] = turns_hist.get(len(utts), 0) + 1
            if n_ok % 20000 == 0:
                print(f"  已收 {n_ok:,} 段 / {written/1e6:.1f}M 字（扫过 {n_seen:,} 段）", flush=True)
            if written >= args.chars:
                break

    print(f"扫描 {n_seen:,} 段，收录 {n_ok:,} 段，共 {written/1e6:.2f}M 字")
    print("轮数分布:", dict(sorted(turns_hist.items())))
    print("输出:", args.out)


if __name__ == "__main__":
    main()
