"""生成一张可以直接截图发出去的 report.html：曲线、样本、指纹全在一页。"""

import html
import json
import os
import sys

import torch

from model import ChatDCL
from report import read_metrics, svg_curve, HERE, CKPT

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROMPTS = ["你好", "你是机器人吗", "我好无聊", "今天天气怎么样", "我有点难过", "你喜欢什么"]


@torch.no_grad()
def replies(model, itos, stoi, prompts):
    out = []
    for p in prompts:
        ids = ([stoi["<|user|>"]] + [stoi.get(c, stoi["<unk>"]) for c in p]
               + [stoi["<|end|>"], stoi["<|assistant|>"]])
        seq = model.generate(torch.tensor([ids]), max_new_tokens=50, temperature=0.8, top_k=40,
                             stop_id=stoi["<|end|>"])
        text = "".join(itos[i] for i in seq[0, len(ids):].tolist() if i < len(itos))
        out.append((p, text.split("<|end|>")[0].strip()))
    return out


def main():
    proof = json.load(open(os.path.join(HERE, "training_proof.json"), encoding="utf-8"))
    rows = read_metrics()
    ck = torch.load(CKPT, map_location="cpu")
    model = ChatDCL(ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval()
    itos = json.load(open(os.path.join(HERE, "data", "vocab.json"), encoding="utf-8"))
    stoi = {c: i for i, c in enumerate(itos)}

    pairs = replies(model, itos, stoi, PROMPTS)
    cards = "\n".join(
        f'<div class="chat"><div class="q">你：{html.escape(q)}</div>'
        f'<div class="a">chatDCL：{html.escape(a)}</div></div>'
        for q, a in pairs
    )

    html_doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>chatDCL · {proof['params']:,} 参数 · 我自己训练的</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; padding:48px 24px; background:#0d1017; color:#e6e9f0;
         font:15px/1.7 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif; }}
  .wrap {{ max-width: 860px; margin: 0 auto; }}
  h1 {{ font-size: 34px; margin: 0 0 6px; letter-spacing:.5px; }}
  .sub {{ color:#8b93a7; margin-bottom:34px; }}
  .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:30px; }}
  .cell {{ background:#151a24; border:1px solid #222a38; border-radius:12px; padding:14px 16px; }}
  .cell b {{ display:block; font-size:22px; color:#4cc9f0; }}
  .cell span {{ font-size:12px; color:#8b93a7; }}
  h2 {{ font-size:15px; color:#8b93a7; font-weight:600; letter-spacing:1px;
        margin:34px 0 12px; text-transform:uppercase; }}
  .panel {{ background:#151a24; border:1px solid #222a38; border-radius:14px; padding:14px; }}
  .chat {{ border-bottom:1px solid #1d2531; padding:10px 4px; }}
  .chat:last-child {{ border-bottom:0; }}
  .q {{ color:#8b93a7; }} .a {{ color:#e6e9f0; }}
  code {{ background:#0b0e14; border:1px solid #222a38; border-radius:6px; padding:2px 6px;
          font-size:12px; color:#9fe8b0; word-break:break-all; }}
  .note {{ color:#6c7488; font-size:13px; margin-top:26px; }}
</style></head>
<body><div class="wrap">
  <h1>chatDCL</h1>
  <div class="sub">一台 CPU、{proof['train_seconds']/60:.0f} 分钟、{proof['dialogues']:,} 段对话，训出来的一百万参数小模型。</div>

  <div class="grid">
    <div class="cell"><b>{proof['params']:,}</b><span>参数量</span></div>
    <div class="cell"><b>{proof['layers']}×{proof['heads']}</b><span>层数 × 头数</span></div>
    <div class="cell"><b>{proof['vocab_size']}</b><span>字符表</span></div>
    <div class="cell"><b>{proof['trained_steps']:,}</b><span>训练步数</span></div>
    <div class="cell"><b>{proof['train_loss']:.3f}</b><span>训练 loss</span></div>
    <div class="cell"><b>{proof['val_loss']:.3f}</b><span>验证 loss</span></div>
    <div class="cell"><b>{proof['tokens_per_step']*proof['trained_steps']/1e6:.0f}M</b><span>喂进去的 token</span></div>
    <div class="cell"><b>{proof['cores']}</b><span>CPU 线程</span></div>
  </div>

  <h2>训练曲线</h2>
  <div class="panel">{svg_curve(rows)}</div>

  <h2>它现在会说什么</h2>
  <div class="panel">{cards}</div>

  <h2>指纹</h2>
  <div class="panel">
    <div style="font-size:13px;color:#8b93a7;margin-bottom:8px">checkpoint SHA-256</div>
    <code>{proof['hashes']['checkpoint']}</code>
    <div style="font-size:13px;color:#8b93a7;margin:14px 0 8px">训练数据 SHA-256</div>
    <code>{proof['hashes']['train.bin']}</code>
    <div style="font-size:13px;color:#8b93a7;margin:14px 0 8px">环境</div>
    <code>{html.escape(proof['cpu'])} · {proof['cores']} 线程 · Python {proof['python']} · PyTorch {proof['torch']}</code>
    <div style="font-size:13px;color:#8b93a7;margin:14px 0 8px">完成时间</div>
    <code>{proof['finished_at']}</code>
  </div>

  <div class="note">
    这个模型只有一百万参数，它背下了聊天语料里的句式，但理解不了复杂问题——说错话是它的常态，不是 bug。
    任何人在拿到这个文件夹后跑 <code>python verify.py</code>，都能对上上面这两个哈希，并用固定随机种子复现同样的输出。
  </div>
</div></body></html>"""

    path = os.path.join(HERE, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    print(f"已生成 {path}")
    for q, a in pairs:
        print(f"你：{q}\nchatDCL：{a}")


if __name__ == "__main__":
    main()
