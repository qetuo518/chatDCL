"""把 .conv 原始语料清洗成 chatDCL 的对话格式。

原始格式：E 分隔一段对话，每行以 "M " 开头是一句话。
输出：data/corpus_xiaohuangji.txt，格式为 用户：/助手： 交替。

过滤规则：长度、乱码、非中文字符、脏话、完全重复。
"""

import os
import re
import sys
import zipfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(HERE, "raw", "xiaohuangji.zip")
OUT = os.path.join(HERE, "data", "corpus_xiaohuangji.txt")

MAX_TURNS = 4
MIN_LEN, MAX_LEN = 2, 40
TARGET_TURNS = 130_000          # 大约 60~80 万字，1M 模型够用了

# 只保留中文、常见标点、数字和少量英文，其他一律丢掉
ALLOWED = re.compile(
    r"^[\u4e00-\u9fff0-9a-zA-Z，。！？、；：“”‘’（）《》…—～·\s,.!?;:'\"()\-+*/%]+$"
)

BANNED = [
    "傻逼", "煞笔", "沙比", "操你", "草你", "日你", "干你", "上你", "睡你",
    "妈的", "你妈", "尼玛", "滚你", "贱人", "婊", "妓", "做爱", "约炮", "裸",
    "鸡巴", "屌", "奶子", "处女", "强奸", "色情", "黄片", "自慰", "撸管",
    "fuck", "porn", "sex", "shit",
]

TAIL_NOISE = re.compile(r"[~～。！？…\s]+$")


def clean_line(s):
    s = s.replace("\ufffd", "").replace("\u200b", "").strip()
    s = re.sub(r"\s+", " ", s)
    if not (MIN_LEN <= len(s) <= MAX_LEN):
        return None
    if not ALLOWED.match(s):
        return None
    low = s.lower()
    if any(b in low for b in BANNED):
        return None
    if not re.search(r"[\u4e00-\u9fff]", s):   # 一句里至少要有中文
        return None
    return s


def main():
    if not os.path.exists(ZIP):
        sys.exit(f"找不到原始语料：{ZIP}")

    zf = zipfile.ZipFile(ZIP)
    raw = zf.read(zf.namelist()[0]).decode("utf-8", "ignore")

    dialogues, turns = [], []
    for line in raw.splitlines():
        line = line.strip()
        if line == "E":
            if len(turns) >= 2:
                dialogues.append(turns)
            turns = []
            continue
        if not line.startswith("M "):
            continue
        s = clean_line(line[2:])
        if s:
            turns.append(s)
        else:
            # 一句有噪音就把整段对话丢掉，避免问答错位
            turns = ["__bad__"]

    seen, kept, kept_turns = set(), [], 0
    for d in dialogues:
        if "__bad__" in d:
            continue
        d = d[:MAX_TURNS]
        if len(d) < 2 or len(d) % 2 != 0:
            d = d[:-1]
        if len(d) < 2:
            continue
        key = "\u0001".join(d)
        if key in seen:
            continue
        seen.add(key)
        kept.append(d)
        kept_turns += len(d)
        if kept_turns >= TARGET_TURNS:
            break

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    chars = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for d in kept:
            for i, s in enumerate(d):
                role = "用户" if i % 2 == 0 else "助手"
                f.write(f"{role}：{s}\n")
                chars += len(s)
            f.write("\n")   # 空行分段，prepare_data 也会按角色切换切段

    length = Counter(len(s) for d in kept for s in d)
    print(f"对话段: {len(dialogues):,}")
    print(f"保留对话段: {len(kept):,}  句子: {kept_turns:,}  字数: {chars:,}")
    print(f"平均句长: {chars / max(1, kept_turns):.1f}  常见长度: {length.most_common(5)}")
    print(f"输出: {OUT}")


if __name__ == "__main__":
    main()
