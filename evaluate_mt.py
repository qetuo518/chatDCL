"""多轮接续评测：测模型记不记得上一句。

跟 evaluate.py（单轮、人工打分）不同，这里全自动：
    - 每题 2~3 轮，第二轮问的是第一轮给过的信息（名字/地点/数字）
    - 答案里出现 expect 任一关键词就算命中
    - 额外检查复读：答案里同一字符连续 >=4 次直接判 0

用法：
    python evaluate_mt.py                        # 跑全部 30 题
    python evaluate_mt.py --limit 5              # 先试 5 题
    python evaluate_mt.py --ckpt checkpoints/best.pt --out eval/mt_v10m.csv
"""

import argparse
import csv
import json
import os
import re
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from model import ChatDCL
from tokenizer import load_vocab, encode, decode, USER, ASSIST, END


def bad_repeat(s):
    return re.search(r"(.)\1{3,}", s) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "checkpoints", "best.pt"))
    ap.add_argument("--prompts", default=os.path.join(HERE, "eval", "mt_prompts.json"))
    ap.add_argument("--vocab", default=os.path.join(HERE, "data", "vocab.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=40)
    ap.add_argument("--rep", type=float, default=1.0, help="重复惩罚，1.0 为关闭")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    itos, stoi = load_vocab(args.vocab)
    state = torch.load(args.ckpt, map_location="cpu")
    model = ChatDCL(state["cfg"])
    model.load_state_dict(state["model"])
    model.eval()
    print(f"ckpt {args.ckpt} | step {state.get('step')} | val {state.get('best_val')}")

    items = json.load(open(args.prompts, encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]

    rows, t0 = [], time.time()
    n_ans = n_rep = 0
    for it in items:
        ids, hit, nknow, answers = [], 0, 0, []
        for turn in it["turns"]:
            ids += [USER] + encode(turn["u"], stoi) + [END, ASSIST]
            idx = torch.tensor([ids[-model.block_size:]], dtype=torch.long)
            with torch.no_grad():
                out = model.generate(idx, max_new_tokens=args.max_new,
                                     temperature=1e-2, top_k=1, stop_id=END,
                                     repetition_penalty=args.rep)
            gen = out[0][idx.shape[1]:].tolist()
            if END in gen:
                gen = gen[: gen.index(END)]
            ans = decode(gen, itos).strip()
            answers.append(ans)
            n_ans += 1
            if bad_repeat(ans):
                n_rep += 1
            ids += gen + [END]
            if turn["e"]:
                nknow += 1
                if any(k in ans for k in turn["e"]) and not bad_repeat(ans):
                    hit += 1
        score = hit / nknow if nknow else None
        rows.append({"id": it["id"], "cat": it["cat"], "score": score,
                     "answers": " | ".join(answers)})
        flag = "OK " if score == 1 else ("-- " if score == 0 else "?  ")
        print(f"{flag}{it['id']} [{it['cat']}] {score if score is not None else '-'}  {rows[-1]['answers']}")

    scored = [r for r in rows if r["score"] is not None]
    total_hit = sum(r["score"] for r in scored)
    print("\n=== 汇总 ===")
    print(f"题数 {len(rows)} | 可判分题 {len(scored)} | 命中率 {total_hit / max(1, len(scored)):.1%}")
    print(f"复读率 {n_rep}/{n_ans} = {n_rep / max(1, n_ans):.1%} (rep={args.rep})")
    for cat in ["记忆", "指代", "追问", "延续", "纠错"]:
        sub = [r for r in scored if r["cat"] == cat]
        if sub:
            print(f"  {cat}: {sum(r['score'] for r in sub) / len(sub):.1%} ({len(sub)} 题)")
    print(f"耗时 {time.time() - t0:.1f}s")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "cat", "score", "answers"])
            w.writeheader()
            w.writerows(rows)
        print("结果写入", args.out)


if __name__ == "__main__":
    main()
