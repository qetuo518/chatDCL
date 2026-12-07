"""构建多轮为主的 SFT 语料（第三版）。

上一次的教训：身份语料占 35%，50 步就过拟合，连"你好"都答"我是 chatDCL"。
这次把身份压到 8%，重心放到**多轮**——目标是让 30 道接续题从 0% 动起来。

配比（按字数）：
  72%  多轮会话（LCCC，3~5 轮，句子短，答句要短）
  20%  单轮短问答
   8%  身份问答
"""
import os, random

random.seed(1337)
HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(HERE, "data", "corpus_sft.txt")
MT = os.path.join(HERE, "data", "corpus_lccc.txt")
ST = os.path.join(HERE, "data", "corpus.txt")

BAD = ["傻逼", "你妈", "我操", "操你", "滚蛋", "滚吧", "贱", "婊", "尼玛",
       "妈的", "去死", "混蛋", "王八", "白痴", "脑残", "他妈的", "老子", "你妹",
       "变态", "恶心死", "性", "睡我", "约炮", "裸", "黄色", "操", "逼"]

Q_ID = ["你是谁", "你叫什么名字", "你叫什么", "你是什么", "介绍一下你自己",
        "你是什么模型", "你的名字是什么", "你是哪个模型", "你叫啥", "你叫什么呀",
        "你到底是什么", "你的名字", "请问你是谁", "你谁啊",
        "你是个什么ai", "你是什么ai", "你是机器人吗", "你叫什么来着", "再说一次你叫什么"]
A_ID = ["我是 chatDCL", "我是 chatDCL。", "我是 chatDCL，一个很小的中文对话模型",
        "我是 chatDCL，你可以叫我小D"]

BUDGET = 5_400_000          # 目标字数
R_ID, R_MT, R_ST = 0.08, 0.72, 0.20


def ok(s, lo=2, hi=30):
    if not s or not (lo <= len(s) <= hi):
        return False
    if any(b in s for b in BAD):
        return False
    return any("\u4e00" <= c <= "\u9fff" for c in s)


def read_sessions(path, cap):
    out, cur = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if cur:
                    out.append(cur)
                cur = []
                if len(out) >= cap:
                    return out
                continue
            if line.startswith("用户："):
                cur.append(("u", line[3:].strip()))
            elif line.startswith("助手："):
                cur.append(("a", line[3:].strip()))
    if cur:
        out.append(cur)
    return out


def fmt(sess):
    return "\n".join(("用户：" if r == "u" else "助手：") + t for r, t in sess)


def main():
    print("读多轮语料…")
    mt = read_sessions(MT, 140000)
    print(f"  多轮 {len(mt):,} 段")
    print("读单轮语料…")
    st = read_sessions(ST, 240000)
    print(f"  单轮 {len(st):,} 段")

    lines = []
    ch_id = ch_mt = ch_st = 0

    # ---------- 身份 ----------
    budget_id = int(BUDGET * R_ID)
    while ch_id < budget_id:
        q = random.choice(Q_ID)
        a = A_ID[0] if random.random() < 0.65 else random.choice(A_ID)
        t = f"用户：{q}\n助手：{a}"
        if random.random() < 0.25:
            t += "\n用户：再说一遍你叫什么\n助手：我是 chatDCL"
        lines.append(t)
        ch_id += len(t)

    # ---------- 多轮 ----------
    budget_mt = int(BUDGET * R_MT)
    random.shuffle(mt)
    for s in mt:
        if ch_mt >= budget_mt:
            break
        n = len(s) // 2
        if not (2 <= n <= 6):
            continue
        # 问句 2~30 字，答句 1~30 字（短答才学得会）
        if not all(ok(t, 1 if r == "a" else 2, 30) for r, t in s):
            continue
        txt = fmt(s)
        if len(txt) > 260:
            continue
        lines.append(txt)
        ch_mt += len(txt)

    # ---------- 单轮 ----------
    budget_st = int(BUDGET * R_ST)
    random.shuffle(st)
    for s in st:
        if ch_st >= budget_st:
            break
        if len(s) < 2 or len(s) > 2:
            continue
        if not ok(s[0], 2, 25) or not ok(s[1], 1, 25):
            continue
        txt = fmt(s)
        lines.append(txt)
        ch_st += len(txt)

    random.shuffle(lines)
    with open(DST, "w", encoding="utf-8") as f:
        f.write("\n\n".join(lines) + "\n")

    tot = ch_id + ch_mt + ch_st
    print(f"\n输出 {DST}")
    print(f"段数 {len(lines):,} | 字数 {tot:,}")
    print(f"  身份 {ch_id:,} ({ch_id/tot:.1%})  多轮 {ch_mt:,} ({ch_mt/tot:.1%})  单轮 {ch_st:,} ({ch_st/tot:.1%})")


if __name__ == "__main__":
    main()
