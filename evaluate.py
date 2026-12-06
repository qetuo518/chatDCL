"""chatDCL 固定评测集：跑一套题、存成 CSV、人工打分、再比较两个版本。

为什么要人工打分：val loss 只能说明"更会预测训练分布"，说明不了"更像人话"。
这个脚本负责把"哪版更好"变成可以逐条对比的东西。

三步：
    # 1) 跑一批题，结果写到 eval/results_<tag>.csv（score 列留空等你填）
    python evaluate.py --ckpt checkpoints/best.pt --tag v10m

    # 2) 在 Excel/WPS 里打开那个 CSV，按 0/1/2 打分（评分标准见 prompts.json）
    #    0 = 不通顺或完全答非所问；1 = 通顺但空/跑题；2 = 通顺且基本对题

    # 3) 看统计，或者比较两版
    python evaluate.py --summary eval/results_v10m.csv
    python evaluate.py --compare eval/results_v8m.csv eval/results_v10m.csv

默认用贪心解码（top_k=1），同一个 checkpoint 每次跑出来完全一样，
所以两版之间的差异只来自模型本身，不是采样噪声。
"""

import argparse
import csv
import json
import os
import sys
import time

import torch

from model import ChatDCL
from tokenizer import ASSIST, END, USER, decode, encode, load_vocab

HERE = os.path.dirname(os.path.abspath(__file__))
EARLY_STOP = {ASSIST, USER, END}

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------ 基础
def load_prompts(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["items"]


def load_model(ckpt_path, threads=0):
    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = dict(ck["cfg"])
    torch.set_num_threads(threads if threads > 0 else max(1, (os.cpu_count() or 4)))
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    model = ChatDCL(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    meta = {
        "ckpt": os.path.abspath(ckpt_path),
        "step": ck.get("step"),
        "params": model.num_params(),
        "n_layer": cfg["n_layer"],
        "d_model": cfg["d_model"],
        "n_ff": cfg["n_ff"],
        "best_val": ck.get("best_val"),
    }
    return model, cfg, meta


@torch.no_grad()
def answer(model, cfg, itos, stoi, prompt, max_new=48, greedy=True, temp=0.7, seed=0):
    ids = [USER] + encode(prompt, stoi) + [END, ASSIST]
    x = torch.tensor([ids[-cfg["block_size"]:]], dtype=torch.long)
    if greedy:
        out = model.generate(x, max_new_tokens=max_new, temperature=1e-2, top_k=1,
                             top_p=1.0, repetition_penalty=1.0, stop_id=END)
    else:
        torch.manual_seed(seed)
        out = model.generate(x, max_new_tokens=max_new, temperature=temp, top_k=40,
                             top_p=0.9, repetition_penalty=1.15, stop_id=END)
    gen = out[0, x.shape[1]:].tolist()
    # 截到第一个停止标记，丢掉后续（理论上不会出现，保险）
    for i, t in enumerate(gen):
        if t in EARLY_STOP:
            gen = gen[:i]
            break
    return decode(gen, itos).strip()


# ------------------------------------------------------------------ 跑分
def run(args):
    itos, stoi = load_vocab(os.path.join(HERE, "data", "vocab.json"))
    items = load_prompts(args.prompts)
    if args.limit:
        items = items[: args.limit]
    model, cfg, meta = load_model(args.ckpt, args.threads)

    tag = args.tag or os.path.splitext(os.path.basename(args.ckpt))[0]
    out_path = args.out or os.path.join(HERE, "eval", f"results_{tag}.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print(f"模型：{meta['ckpt']} @ {meta['step']} 步 | 参数 {meta['params']:,} "
          f"| 最优 val {meta['best_val']}")
    print(f"题量：{len(items)} | 解码：{'贪心' if args.greedy else f'采样 temp={args.temp}'} "
          f"| 最多 {args.max_new} token")
    print(f"输出：{out_path}\n")

    t0 = time.time()
    rows = []
    for k, it in enumerate(items, 1):
        a = answer(model, cfg, itos, stoi, it["prompt"], args.max_new, args.greedy, args.temp)
        rows.append({"id": it["id"], "cat": it["cat"], "prompt": it["prompt"],
                     "answer": a, "score": "", "note": ""})
        print(f"[{k}/{len(items)}] {it['prompt']} -> {a}")
    dt = time.time() - t0

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "cat", "prompt", "answer", "score", "note"])
        w.writeheader()
        w.writerows(rows)

    meta_path = os.path.splitext(out_path)[0] + ".meta.txt"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"ckpt: {meta['ckpt']}\nstep: {meta['step']}\nparams: {meta['params']}\n"
                f"layer/width/ffn: {meta['n_layer']}/{meta['d_model']}/{meta['n_ff']}\n"
                f"best_val: {meta['best_val']}\ngreedy: {args.greedy}\ntemp: {args.temp}\n"
                f"max_new: {args.max_new}\nitems: {len(items)}\n"
                f"elapsed_s: {dt:.1f}\n")
    print(f"\n用时 {dt:.0f} 秒（{dt / max(1, len(items)):.1f} 秒/条），已写入 {out_path}")
    print("下一步：打开这个 CSV，在 score 列填 0/1/2，然后 python evaluate.py --summary " + out_path)


# ------------------------------------------------------------------ 统计
def read_rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def summarize(path):
    rows = read_rows(path)
    scored = [r for r in rows if str(r.get("score", "")).strip() != ""]
    if not scored:
        print(f"{len(rows)} 条题都还没打分，先在 CSV 的 score 列填 0/1/2")
        return
    cats = []
    for r in rows:
        if r["cat"] not in cats:
            cats.append(r["cat"])

    def mean(rs):
        vals = [float(r["score"]) for r in rs if str(r.get("score", "")).strip() != ""]
        return sum(vals) / len(vals) if vals else float("nan")

    print(f"{os.path.basename(path)} | 已打分 {len(scored)}/{len(rows)} 条")
    print(f"  总分均值 {mean(rows):.3f}（满分 2）")
    for c in cats:
        rs = [r for r in rows if r["cat"] == c]
        print(f"  {c:>2} | 均值 {mean(rs):.3f} | 已打分 {sum(1 for r in rs if str(r.get('score', '')).strip())}/{len(rs)}")
    bad = [r for r in scored if str(r["score"]).strip() == "0"]
    if bad:
        print(f"  0 分 {len(bad)} 条：")
        for r in bad[:10]:
            print(f"    #{r['id']} {r['prompt']} -> {r['answer']}")
    excel = [r for r in scored if str(r["score"]).strip() == "2"]
    if excel:
        print(f"  2 分 {len(excel)} 条")


def compare(path_a, path_b):
    a = {r["id"]: r for r in read_rows(path_a)}
    b = {r["id"]: r for r in read_rows(path_b)}
    common = [i for i in a if i in b and str(a[i].get("score", "")).strip() and str(b[i].get("score", "")).strip()]
    if not common:
        print("两个 CSV 里没有同时打过分的题，先都打分")
        return
    sa = sum(float(a[i]["score"]) for i in common) / len(common)
    sb = sum(float(b[i]["score"]) for i in common) / len(common)
    win = sum(1 for i in common if float(b[i]["score"]) > float(a[i]["score"]))
    loss = sum(1 for i in common if float(b[i]["score"]) < float(a[i]["score"]))
    tie = len(common) - win - loss

    name_a, name_b = os.path.basename(path_a), os.path.basename(path_b)
    print(f"A = {name_a}   B = {name_b}   共同已打分 {len(common)} 条")
    print(f"  均值：A {sa:.3f} -> B {sb:.3f}（Δ {sb - sa:+.3f}）")
    print(f"  B 更好 {win} 条 | 持平 {tie} 条 | B 更差 {loss} 条")

    cats = []
    for i in common:
        if a[i]["cat"] not in cats:
            cats.append(a[i]["cat"])
    for c in cats:
        ids = [i for i in common if a[i]["cat"] == c]
        ca = sum(float(a[i]["score"]) for i in ids) / len(ids)
        cb = sum(float(b[i]["score"]) for i in ids) / len(ids)
        print(f"  {c:>2} | A {ca:.3f} -> B {cb:.3f}（Δ {cb - ca:+.3f}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "checkpoints", "best.pt"))
    ap.add_argument("--prompts", default=os.path.join(HERE, "eval", "prompts.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条，冒烟测试用")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--sample", action="store_true", help="用采样而不是贪心（默认贪心，结果可复现）")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--summary", default=None, help="给一个 results CSV，打印分项统计")
    ap.add_argument("--compare", nargs=2, default=None, help="比较两个 results CSV：A B")
    args = ap.parse_args()
    args.greedy = not args.sample

    if args.summary:
        summarize(args.summary)
    elif args.compare:
        compare(*args.compare)
    else:
        run(args)


if __name__ == "__main__":
    main()
