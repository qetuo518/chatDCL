"""把原始小黄鸡数据集 (raw/xiaohuangji.zip 里的 .conv) 转成项目用的对话文本。

.conv 格式：一行 `E` 开一段对话，之后每行 `M 内容` 是一句，按出现顺序交替算用户/助手。

用法：python parse_conv.py    # 输出 data/corpus_xiaohuangji50w.txt
"""

import os
import re
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(HERE, "raw", "xiaohuangji.zip")
OUT = os.path.join(HERE, "data", "corpus_xiaohuangji50w.txt")

MAX_LEN = 60          # 单句上限，太长的是复读机/刷屏
KEEP = re.compile(r"[\u4e00-\u9fffA-Za-z0-9，。！？、,.!?~…\-\s]")


def clean(s):
    s = s.replace("\u3000", " ").strip()
    # 只留中文/字母/数字和常见标点，网址、表情符号、乱码一律丢掉
    bad = sum(1 for ch in s if not KEEP.match(ch))
    if bad > len(s) * 0.1 or len(s) < 1 or len(s) > MAX_LEN:
        return None
    return s


def main():
    z = zipfile.ZipFile(ZIP)
    name = [n for n in z.namelist() if n.endswith(".conv")][0]
    raw = z.read(name).decode("utf-8", errors="replace")

    turns, pairs, skipped = [], [], 0
    for line in raw.split("\n"):
        line = line.rstrip()
        if line == "E":
            for i in range(0, len(turns) - 1, 2):
                q, a = turns[i], turns[i + 1]
                if q and a and q != a:
                    pairs.append((q, a))
                else:
                    skipped += 1
            turns = []
        elif line.startswith("M "):
            t = clean(line[2:])
            if t is None:
                skipped += 1
                turns.append(None)      # 占位，保证交替不错位
            else:
                turns.append(t)

    with open(OUT, "w", encoding="utf-8") as f:
        for q, a in pairs:
            f.write(f"用户：{q}\n助手：{a}\n\n")

    chars = set()
    for q, a in pairs:
        chars.update(q)
        chars.update(a)
    total = sum(len(q) + len(a) for q, a in pairs)
    print(f"对话对 {len(pairs):,} | 字数 {total:,} | 不同字符 {len(chars):,} | 丢弃 {skipped:,}")
    print(f"写到 {OUT}")


if __name__ == "__main__":
    main()
