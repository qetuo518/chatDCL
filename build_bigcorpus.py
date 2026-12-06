"""把小黄鸡 + COIG-CQIA 合成一份约 2500 万字的对话语料。

原则：
1. 一段话必须能在 384 上下文里装下，所以长答案按句切段，每段 <= LIMIT 字。
2. 切出来的段仍然挂原来的问题，保证"问—答"对照关系不丢。
3. 先做精确去重（问题+答案的归一化哈希），再按字数配额按领域抽样，避免
   医疗/经济这类大领域把整份语料淹掉。

输出：data/corpus.txt（用户：/助手： 格式，空行分段）
"""

import collections
import glob
import hashlib
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RAW = os.path.join(HERE, "raw")
OUT = os.path.join(DATA, "corpus.txt")

LIMIT = 330            # 单段答案上限（字）
MIN_ANS = 4            # 太短没信息量
TARGET_CHARS = 25_000_000
KEEP = re.compile(r"[\u4e00-\u9fffA-Za-z0-9，。！？、；：,.!?~…\-—（）()《》“”\"'％%：\s]")
SPLIT = re.compile(r"(?<=[。！？；\n])")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def ok(s):
    """过滤网址、表情、乱码、整段英文。"""
    if not s:
        return False
    bad = sum(1 for ch in s if not KEEP.match(ch))
    if bad > len(s) * 0.08:
        return False
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return cjk >= len(s) * 0.25


def clean(s):
    s = s.replace("\u3000", " ").replace("\r", "")
    s = re.sub(r"https?://\S+", "", s)
    # 关键：答案里的换行必须压成空格。语料是"一行一句、空行分段"的格式，
    # 段落之间的空行会被 prepare_data 当成对话结束，后半段直接丢掉（实测丢了 640 万字）。
    s = re.sub(r"\s*\n+\s*", " ", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def split_answer(text):
    """按句切成长度 <= LIMIT 的片段，返回 [片段, ...]。"""
    pieces, buf = [], ""
    for sent in SPLIT.split(text):
        if not sent:
            continue
        if len(buf) + len(sent) <= LIMIT:
            buf += sent
        else:
            if buf.strip():
                pieces.append(buf.strip())
            # 单句就超长：按硬截断处理，避免整段丢弃
            if len(sent) > LIMIT:
                for i in range(0, len(sent), LIMIT):
                    pieces.append(sent[i:i + LIMIT].strip())
                buf = ""
            else:
                buf = sent
    if buf.strip():
        pieces.append(buf.strip())
    return [p for p in pieces if len(p) >= MIN_ANS and ok(p)]


def key(q, a):
    h = hashlib.blake2b((q + "\x00" + a).encode("utf-8"), digest_size=16)
    return h.digest()


def main():
    random.seed(0)
    pairs = []          # (domain, q, a)
    seen = set()
    stats = collections.Counter()

    # ---- 1. 小黄鸡：已经是 用户：/助手： 格式，直接读回归一化
    for path in sorted(glob.glob(os.path.join(DATA, "corpus*.txt"))):
        if os.path.basename(path) == os.path.basename(OUT):
            continue
        q = None
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("用户："):
                    q = clean(line[3:])
                elif line.startswith("助手：") and q:
                    a = clean(line[3:])
                    k = key(q, a)
                    if ok(q) and ok(a) and k not in seen:
                        seen.add(k)
                        pairs.append(("闲聊", q, a))
                        stats["小黄鸡"] += 1
                    q = None
        print(f"小黄鸡 {os.path.basename(path)}: 累计 {stats['小黄鸡']:,} 对")

    # ---- 2. COIG-CQIA：instruction/input/output
    path = os.path.join(RAW, "coig_cqia.jsonl")
    if not os.path.exists(path) and stats["COIG"] == 0:
        sys.exit(f"缺 {path}")
    coig_total = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            ins = clean(o.get("instruction") or "")
            inp = clean(o.get("input") or "")[:200]
            out = clean(o.get("output") or "")
            if not ins or len(out) < MIN_ANS:
                continue
            q = (ins + ("\n" + inp if inp else ""))[:LIMIT]
            if not ok(q):
                continue
            dom = o.get("domain")
            if isinstance(dom, list):
                dom = ",".join(map(str, dom))
            dom = (dom or "通用").split(",")[0][:6]
            for piece in split_answer(out):
                k = key(q, piece)
                if k in seen:
                    continue
                seen.add(k)
                pairs.append((dom, q, piece))
                coig_total += 1
    stats["COIG"] = coig_total
    print(f"COIG 切段后 {coig_total:,} 对")

    # ---- 3. 按领域配额抽到目标字数
    by_dom = collections.defaultdict(list)
    for dom, q, a in pairs:
        by_dom[dom].append((q, a))
    total_chars = sum(len(q) + len(a) for _, q, a in pairs)
    print(f"去重后合计 {len(pairs):,} 对 / {total_chars:,} 字，领域 {len(by_dom)} 个")

    ratio = min(1.0, TARGET_CHARS / max(1, total_chars))
    final = []
    for dom, items in by_dom.items():
        random.shuffle(items)
        quota = int(len(items) * ratio)
        final += items[:quota]
    random.shuffle(final)
    chars = sum(len(q) + len(a) for q, a in final)

    # ---- 4. 写盘
    if os.path.exists(OUT):
        os.replace(OUT, OUT + ".bak")
    with open(OUT, "w", encoding="utf-8") as f:
        for q, a in final:
            f.write(f"用户：{q}\n助手：{a}\n\n")

    freq = collections.Counter(ch for q, a in final for ch in q + a)
    print(f"写出 {OUT}")
    print(f"对话段数 {len(final):,} | 字数 {chars:,} ({chars/1e4:.0f} 万)")
    print(f"不同字符 {len(freq):,} | 前 4092 字覆盖 {sum(c for _, c in freq.most_common(4092))/chars:.3%}")


if __name__ == "__main__":
    main()
