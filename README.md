# chatDCL flash 1.1

**一个从零训练、7,155,360 参数的中文对话模型，权重是标准 GGUF，能直接在 llama.cpp / Ollama 里跑。**

训练代码不到 700 行，不含任何第三方模型，从分词器到 GGUF 导出全部自己写。它的目标不是"好用"，而是**把一个小语言模型的完整链路走通**：语料 → 分词 → 训练 → 导出 GGUF → 在通用推理引擎上跑起来。

```
$ llama-cli -m chatDCL-7.2M-q8_0.gguf --jinja -c 512 -n 64
> 你好
```

## 模型规格

| 项目 | 值 |
|---|---|
| 参数量 | **7,155,360** |
| 架构 | LLaMA 风格 decoder-only（RoPE + RMSNorm + SwiGLU + 无 bias + 权重共享） |
| 层数 / 头数 | 6 / 9（KV 头同 9，head_dim 32） |
| 隐藏宽度 | 288，FFN 宽度 768 |
| 上下文 | 384 token |
| 词表 | 4096 = 5 个特殊 token + 3835 个汉字 + 256 个 `<0xNN>` 字节回退 |
| 位置编码 | RoPE，base 10000，全维度 32 |
| 归一化 | RMSNorm，eps 1e-5 |
| 训练设备 | 纯 CPU（16 核，无需显卡） |

## 训练数据

| 项目 | 值 |
|---|---|
| 语料 | 351,631 段对话，527 万字，636 万 train token / 33.4 万 val token |
| 字表覆盖 | 5,543 个不同字符，保留高频 3,835 个（覆盖 99.914%），其余走字节回退 |
| 优化器 | AdamW，lr 2e-3 余弦退火到 2e-4，warmup 100，weight decay 0.01，梯度裁剪 1.0 |
| 损失 | 只对 `<|assistant|>` 到 `<|end|>` 的答案 token 回传梯度（`--answer-mask`，默认开） |
| 训练过程 | 5.9M 从头训 3000 步 → `grow.py` 扩宽到 7.16M（保持函数基本不变）→ 续训到 6000 步 |

## 在 llama.cpp 里跑

对话模板已经写进 GGUF（`tokenizer.chat_template`），加 `--jinja` 就会自动拼好，**直接打字就行，不用手写任何标记**：

```bash
# 交互对话
llama-cli -m chatDCL-7.2M-q8_0.gguf --jinja -c 512 -t 4 --temp 0.3 -n 64
> 你好

# 起一个 OpenAI 兼容服务，之后发的就是标准 messages 格式
llama-server -m chatDCL-7.2M-q8_0.gguf --jinja --port 8080 -c 384
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"你好"}]}'
```

模型底层只认三个特殊 token：`<|user|>`、`<|assistant|>`、`<|end|>`，模板做的就是把你的一句话包成 `<|user|>你好<|end|><|assistant|>`。别用 `--chat-template chatml` 之类的其他模板覆盖，词表里没有那些 token，输入会变成乱码。

## 在 Ollama 里跑

```bash
ollama create chatdcl -f Modelfile
ollama run chatdcl "你好"
```

`Modelfile` 已按 `<|user|>…<|end|><|assistant|>` 模板写好，`stop` 两个标记。换模型时把 `FROM` 指向新的 GGUF。

## 从零复现

```bash
pip install -r requirements.txt

python parse_conv.py              # 可选：把原始 .conv 数据集转成对话文本
python prepare_data.py            # 语料 -> vocab.json + train.bin / val.bin
python train.py --steps 3000      # 训练（CPU 也能跑）

python export_gguf.py             # 导出 f32 GGUF
llama-quantize chatDCL-7.2M-f32.gguf chatDCL-7.2M-q8_0.gguf q8_0
```

## 扩容但不用从头训

小模型迭代最容易踩的坑是"想变大就推倒重来"。这里把两个旋钮分开：

- **层数 `n_layer` 是一次性决策**，定死在 `config.py` 的 `ARCH_LAYERS`。改它必须插层，旧权重只能部分继承。
- **宽度 `d_model` / `ffn` 是可调旋钮**，用 `grow.py` 净宽扩宽，权重整体续训，一步都不丢。

两条都要求 `head_dim` 恒为 32 —— 它是 RoPE 频率的分母，一变位置信息就全部作废。

```bash
# 只加宽：10M -> 12.2M，旧权重按块搬进新矩阵，新维度用噪声起头
python grow.py --to 12.2M

# 只加深：复制中间层 + 残差乘 0.5（depth up-scaling），前向分布不突变
python grow.py --depth 9

# 两个一起：10M -> 19.7M / 8 层
python grow.py --to 20M --depth 8
```

`grow.py` 会先在 val 上用同一批随机窗口实测扩容前后的 loss，Δ 很小才算迁移成功。做完直接 `python train.py --resume` 就行，`train.py` 发现检查点形状和当前 `PRESET` 不一致时会按检查点的形状重建模型，不用手改配置。


## 固定评测集：判断"变聪明了没有"

val loss 只能说明"更会预测训练分布"，说明不了"更像人话"。`eval/prompts.json` 里是 150 道固定题（闲聊 / 情绪 / 常识 / 指令 / 开放，各 30 条），配合 `evaluate.py` 把版本对比变成逐条可查的表格。

```bash
# 跑一套题，输出 eval/results_<tag>.csv，score 列留空
python evaluate.py --ckpt checkpoints/best.pt --tag v10m

# 在 Excel/WPS 里按 0/1/2 打分，然后看统计
python evaluate.py --summary eval/results_v10m.csv

# 比较两版：谁更好、好在哪一类
python evaluate.py --compare eval/results_v8m.csv eval/results_v10m.csv
```

打分标准：**0** 不通顺或完全答非所问，**1** 通顺但空/跑题，**2** 通顺且基本对题。默认贪心解码（`top_k=1`），同一个 checkpoint 每次跑出来一字不差，版本间的差异只来自模型本身。

## BPE 词表能不能用：验证结论

要把字符级词表换成 BPE，最大的风险不是训练，而是**导出 GGUF 后 llama.cpp 分出来的 token 和本地不一致**——那样模型能加载，输出却是错的。这段验证已经做完：

- 本地实现走 GPT-2 的 `bytes_to_unicode` 映射（llama.cpp 的 `gpt2` 分词器就是这么干的），GGUF 里写 `tokenizer.ggml.model = gpt2` + `merges` 表 + `pre = default`；
- 用 `llama-tokenize --ids` 对比四段文本（中文、中英混排、纯数字符号），**id 序列与本地实现逐位相同**；
- 踩到的坑：训练时的符号编号和最终词表 id 差了 5（前面有 5 个特殊 token），导致 merges 表指向错位——表现是 merges 完全不生效、退化成按字节切。

结论：**技术路径通了**，但有一个定量的坏消息：

| 词表 | 14 字样例的 token 数 | 说明 |
|---|---|---|
| 字符级（当前） | 14 | 1 字 = 1 token |
| 字节级 BPE 300 merges | 22 | 每字 3 字节起，300 个 merge 只够覆盖约 150 个汉字 |
| 字节级 BPE 8k merges | ≈14（预估） | 3835 个常用字各需约 2 次合并才回到 1 token/字，8k 刚好用光 |

也就是说，中文走字节级 BPE，**8k 词表基本只是打平字符级**，真正的收益要到 16k~24k（留出几千个 merge 去合双字词）才明显。要做就一次做到 16k，别做 8k。


## 目录结构

```
chatDCL/
├─ config.py           模型尺寸（多档预设 + 架构常量 ARCH_LAYERS）与训练超参
├─ tokenizer.py        字符级分词 + 字节回退
├─ parse_conv.py       原始 .conv 数据集 -> data/corpus*.txt
├─ prepare_data.py     语料 -> 词表与 token 流
├─ model.py            RoPE / RMSNorm / SwiGLU 的 LLaMA 风格实现
├─ train.py            训练循环、验证、检查点、训练中抽样
├─ export_gguf.py      .pt -> GGUF（llama 架构，含 q/k 置换与对话模板）
├─ grow.py             扩容不重训：净宽扩宽 + 插层加深 + 扩容前后 loss 校验
├─ evaluate.py         固定评测集跑分、打分统计、两版对比
├─ eval/               prompts.json（150 道固定题）与 results_*.csv
├─ Modelfile           Ollama 模板
├─ data/               corpus*.txt 语料
└─ checkpoints/        last.pt / best.pt（1m/ 下是旧版模型与 GGUF）
```

## 三个容易踩的坑（都已处理）

1. **RoPE 布局**：PyTorch 用前后两半配对，llama.cpp 的 `llama` 架构用相邻两维配对。导出时必须把 q/k 权重按 head 做交错置换，否则模型能加载、loss 也像样，但输出是乱的。
2. **空格前缀**：SentencePiece 默认给首句加 `▁`，中文语料没有这个 token，会退化成 3 个字节 token 污染提示。导出时置 `add_space_prefix = false`。
3. **f16 在这颗 CPU 上跑不了**：当前 llama.cpp CPU 后端对 f16 张量做 binary op 会报 `unsupported types`。用 f32 或量化版（q8_0 / q4_0）都正常。

## 实际输出

q8_0 + llama.cpp，temp 0.3 / top_p 0.9 / repeat_penalty 1.15，6000 步的检查点：

| 输入 | 输出 |
|---|---|
| 你好 | 我的麻麻你啦 |
| 今天天气怎么样 | 不是她们俩吗？ |
| 我有点难过 | 有啊，比你大很多 |
| 早上好 | 主人别难过，你还有我 |
| 晚安 | 晚安，云帮主，愿星族照亮你前行的道路 |

句子通顺、断句自然，但意思经常对不上。6000 步时 train 1.64 / val 2.05（答案 token 口径），比 5.9M 版同口径的 2.33 降了 0.28。语料是网络中文短对话，所以 chatDCL 学到的是这类口语对话的平均腔调——更像人说话，不代表更懂你在说什么。

## 已知限制

- 590 万参数在面对 527 万字语料时仍然很小：能学到"什么样的问法配什么样的答法"，但不会推理、不掌握事实
- 字符级词表，没有 BPE，长句容易重复
- 上下文 384，多轮只能记最近几轮
- 语料以短对话为主，模型倾向回一句短的，不会长篇输出

## 开源前的 checklist

- [x] LICENSE（MIT）
- [x] requirements / .gitignore / Ollama Modelfile
- [x] 可复现的训练与导出脚本
- [ ] ⚠️ **语料授权**：训练语料是网络上流传的中文对话数据集，来源与许可不明确。所以这个仓库**只放代码，不分发语料和权重**；要权重请自己按下面的步骤重训。想发布可再分发的权重，请换成 LCCC 等许可清晰的数据集
- [ ] 需要时把 GGUF 挂到 release（仓库里 `.gitignore` 已排除大文件）

## Roadmap

| 阶段 | 做法 | 参数量 |
|---|---|---|
| ✅ v0.1 | 1M 版，验证 llama.cpp 全链路 | 1.0M |
| ✅ v0.2 | 5.9M 版，3000 步，val 2.29 | 5.9M |
| ✅ **flash 1.1** | 当前版本：扩宽到 7.16M 再续训 3000 步 | 7.16M |
| 下一步 | 词表换 BPE，语料换许可清晰的 5000 万字 | 20M |
| 之后 | 多轮上下文 1024，SFT 对齐 | 20M+ |

---

English: **chatDCL flash 1.1** is a 7.16M-parameter Chinese chat model trained from scratch (no pretrained weights), shipped as standard GGUF. It runs on llama.cpp and Ollama with a built-in chat template; the conversion is verified token-for-token against the PyTorch reference. It is a pipeline demo, not a useful assistant. The repo contains code only — training data and weights are not distributed.
