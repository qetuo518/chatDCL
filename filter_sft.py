"""按"问答对"给 SFT 语料做质量过滤，输出干净版 + 体检报告。

为什么按对过滤：训练只对 <assistant> 到 <end> 的 token 算 loss，
所以真正决定行为的是"这一问配这一答"。一条脏答句 = 一条被反复强化的行为。

规则（每条都单独计数，可以关掉）：
  abuse   对骂/攻击答句（闭嘴 / 你才 / 关你屁事…）        —— 硬删
  counter 反问式答句（整句就是一个反问："你也问了？"）     —— 硬删
          小模型学会"用问句回答"之后，凡没把握就反问，这是 chatDCL 现在的主要毛病
  dup     完全重复的问答对                                —— 只留第一次
  long    超过 48 字的答句（百科问答腔，不是对话）          —— 硬删
  broken  空答句 / 无中文 / 同一字连续 4 次以上（复读）     —— 硬删
  cap     高频模板降采样：同一个答句出现 ≥100 次时只留 max(60, 5%)
          兜底句（"嗯嗯""好的""我也是"）就是靠这条降频，而不是整类删掉
  id      身份句单独一档：默认只留 4000 条（原语料里"我是 chatDCL"单句 13,940 条，
          占全部问答对 8.6%，是最高频答句——兜底行为就是这么练出来的）

用法：
    python filter_sft.py --audit                  # 只统计，不写文件
    python filter_sft.py                          # 写 data/corpus_sft_clean.txt
    python filter_sft.py --id-keep 0              # 身份句一条不动
    python filter_sft.py --no-counter             # 不删反问式答句
"""

import argparse
import hashlib
import io
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IN = os.path.join(HERE, "data", "corpus_sft.txt")
DEFAULT_OUT = os.path.join(HERE, "data", "corpus_sft_clean.txt")
SAMPLE_OUT = os.path.join(HERE, "data", "clean_samples.txt")

ABUSE = [
    "傻逼", "煞笔", "沙比", "白痴", "脑残", "智障", "弱智", "傻子",
    "有病", "神经病", "精神病", "变态", "贱人", "婊", "混蛋", "王八",
    "滚蛋", "滚开", "滚吧", "去死", "找死", "欠揍", "揍你", "掐死",
    "闭嘴", "少来", "管你", "关你屁事", "关我屁事", "你算老几", "你才",
    "你妈", "妈的", "尼玛", "他妈的", "操你", "我操", "老子", "你妹",
    "不要脸", "没素质", "没教养", "烦不烦", "别烦我", "讨厌你",
]
QUESTION = r"[？?]\s*$"
REPEAT = r"(.)\1{3,}"
MAX_ANS = 48
CAP_MIN_COUNT = 100        # 只有出现 ≥100 次的答句才降采样
DEFLECT = {"没什么", "不知道", "没有", "嗯", "哦", "呵呵", "是啊", "是的",
           "好吧", "随便", "我也是", "不清楚", "还行", "嗯嗯", "哦哦", "好的"}


def parse(path):
    segs, cur = [], []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if cur:
                    segs.append(cur)
                cur = []
                continue
            if line.startswith("用户：") or line.startswith("用户:"):
                cur.append(("u", line[3:].strip()))
            elif line.startswith("助手：") or line.startswith("助手:"):
                cur.append(("a", line[3:].strip()))
            elif cur:
                r, t = cur[-1]
                cur[-1] = (r, t + line)
    if cur:
        segs.append(cur)
    return segs


def pairs_of(seg):
    out, i = [], 0
    while i + 1 < len(seg):
        if seg[i][0] == "u" and seg[i + 1][0] == "a":
            out.append((seg[i][1], seg[i + 1][1]))
            i += 2
        else:
            i += 1
    return out


def is_identity(a):
    return "chatDCL" in a or "chatdcl" in a.lower()


def classify(u, a, no_counter=False, keep_long=False):
    """返回 (标签, 原因)；标签 None 表示合格。"""
    if not a:
        return "broken", "空答句"
    if not any("\u4e00" <= c <= "\u9fff" for c in a):
        return "broken", "无中文"
    import re
    if re.search(REPEAT, a):
        return "broken", "复读"
    if len(a) > MAX_ANS and not keep_long:
        return "long", f"{len(a)} 字"
    if len(a) <= 24:
        for w in ABUSE:
            if w in a:
                return "abuse", w
    if not no_counter and len(a) <= 16:
        import re
        if re.search(QUESTION, a):
            body = re.sub(QUESTION, "", a).strip()
            if len(body) <= 14 and (body.startswith(("你", "那", "难", "为", "怎", "谁", "不", "我"))
                                    or body.endswith(("呢", "吗"))):
                return "counter", body
    return None, ""


def hkey(u, a):
    return hashlib.md5((u + "\u0001" + a).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", default=DEFAULT_IN)
    ap.add_argument("--out", dest="dst", default=DEFAULT_OUT)
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--no-counter", action="store_true")
    ap.add_argument("--id-keep", type=int, default=1500,
                    help="身份句最多留多少条（默认 1500 ≈ 1%%）；0 = 一条不动")
    ap.add_argument("--keep-long", action="store_true", help="保留 >48 字的百科腔答句")
    args = ap.parse_args()

    segs = parse(args.src)
    all_pairs = [p for s in segs for p in pairs_of(s)]
    n_pairs = len(all_pairs)
    n_chars = sum(len(u) + len(a) for u, a in all_pairs)
    print(f"输入 {os.path.basename(args.src)}: {len(segs):,} 段 / {n_pairs:,} 对 / {n_chars:,} 字")

    stat, stat_chars, samples = Counter(), Counter(), defaultdict(list)
    kept = []                     # (seg_index, u, a)
    seen = set()
    for si, seg in enumerate(segs):
        for u, a in pairs_of(seg):
            tag, why = classify(u, a, args.no_counter, args.keep_long)
            if tag is None and not is_identity(a):
                key = u + "\u0001" + a
                if key in seen:
                    tag, why = "dup", "重复"
                seen.add(key)
            if tag is None:
                kept.append((si, u, a))
            else:
                stat[tag] += 1
                stat_chars[tag] += len(u) + len(a)
                if len(samples[tag]) < 10:
                    samples[tag].append((u, a, why))

    # ---- 高频模板降采样 ----
    by_ans = defaultdict(list)
    for i, (si, u, a) in enumerate(kept):
        by_ans[a].append(i)
    drop = set()
    stat_cap = stat_cap_chars = 0
    for a, idxs in by_ans.items():
        if is_identity(a):
            continue
        c = len(idxs)
        if c < CAP_MIN_COUNT:
            continue
        limit = max(60, c // 20)
        if limit >= c:
            continue
        ranked = sorted(idxs, key=lambda i: hkey(kept[i][1], kept[i][2]))
        for i in ranked[limit:]:
            drop.add(i)
        stat_cap += c - limit
        stat_cap_chars += sum(len(kept[i][1]) + len(kept[i][2]) for i in ranked[limit:])

    # ---- 身份句单独限额 ----
    id_idx = [i for i, (si, u, a) in enumerate(kept) if is_identity(a)]
    stat_id = 0
    if args.id_keep and len(id_idx) > args.id_keep:
        ranked = sorted(id_idx, key=lambda i: hkey(kept[i][1], kept[i][2]))
        for i in ranked[args.id_keep:]:
            drop.add(i)
        stat_id = len(id_idx) - args.id_keep

    final = [p for i, p in enumerate(kept) if i not in drop]

    print("\n--- 体检结果（按问答复对计）---")
    for k, label in (("abuse", "对骂/攻击答句"), ("counter", "反问式答句"),
                     ("dup", "重复问答对"), ("long", "过长答句(>48字)"),
                     ("broken", "空/无中文/复读")):
        c = stat[k]
        print(f"  {label:<16s} {c:7,d}  {c / n_pairs:6.2%}   {stat_chars[k]:9,d} 字")
    print(f"  {'高频模板降采样':<16s} {stat_cap:7,d}  {stat_cap / n_pairs:6.2%}")
    print(f"  {'身份句限额':<16s} {stat_id:7,d}  {stat_id / n_pairs:6.2%}")
    total_del = sum(stat.values()) + stat_cap + stat_id
    print(f"  {'删除合计':<16s} {total_del:7,d}  {total_del / n_pairs:6.2%}")

    kc = sum(len(u) + len(a) for _, u, a in final)
    print(f"\n保留 {len(final):,} 对 / {kc:,} 字（原字数的 {kc / n_chars:.1%}）")
    n_id_after = sum(1 for _, u, a in final if is_identity(a))
    print(f"身份句 {len(id_idx):,} -> {n_id_after:,}（占保留对 {n_id_after / max(1, len(final)):.2%}）")
    print(f"  其中唯一问答组合只有 {len({(u, a) for _, u, a in kept if is_identity(a)}):,} 种"
          f"（原语料把它们复制了 {len(id_idx):,} 遍）")

    print("\n原语料 Top12 答句:")
    for a, c in Counter(a for _, a in all_pairs).most_common(12):
        print(f"  {c:6,d}  {a}")
    print("清理后 Top12 答句:")
    for a, c in Counter(a for _, _, a in final).most_common(12):
        print(f"  {c:6,d}  {a}")

    # 分段的完整性（多轮段被打散后还剩几轮）
    seg_keep = Counter(si for si, _, _ in final)
    multi = sum(1 for v in seg_keep.values() if v >= 2)
    print(f"\n保留下来的多轮段: {multi:,}（每段 ≥2 轮）")

    if args.audit:
        print("\n（--audit 模式，未写文件）")
        return

    order = defaultdict(list)
    for si, u, a in final:
        order[si].append((u, a))
    with io.open(args.dst, "w", encoding="utf-8") as f:
        for si in sorted(order):
            lines = []
            for u, a in order[si]:
                lines.append("用户：" + u)
                lines.append("助手：" + a)
            f.write("\n".join(lines) + "\n\n")
    print(f"\n写出 {args.dst}")

    with io.open(SAMPLE_OUT, "w", encoding="utf-8") as f:
        for k, rows in samples.items():
            f.write(f"### {k}\n")
            for u, a, why in rows:
                f.write(f"  问：{u}\n  答：{a}    <- {why}\n")
            f.write("\n")
    print(f"误杀核对样例 {SAMPLE_OUT}")


if __name__ == "__main__":
    main()
