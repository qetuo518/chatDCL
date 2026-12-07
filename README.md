# chatDCL flash 1.0

**一个从零训练、10,001,952 参数（10M 档）的中文对话模型，权重是标准 GGUF，能直接在 llama.cpp / Ollama / 手机上跑。**

训练代码不到 800 行，不含任何第三方模型，从分词器到 GGUF 导出全部自己写。它的目标不是"好用"，而是**把一个小语言模型的完整链路走通**：语料 → 分词 → 训练 → 导出 GGUF → 在通用推理引擎上跑起来。

```
$ llama-cli -m chatDCL-10.0M-q8_0.gguf -c 384 -t 4 --temp 0 --repeat-penalty 1.5 --single-turn
> 你是谁
我是 chatDCL，一个很小的中文对话模型
```

## 下载现成权重

不用自己训，直接拿走：

| 文件 | 量化 | 大小 | 链接 |
|---|---|---|---|
| **chatDCL-10.0M-q8_0.gguf** | Q8_0 | **14 MB** | **推荐** [下载](https://github.com/qetuo518/chatDCL/releases/download/v1.0/chatDCL-10.0M-q8_0.gguf) |
| chatDCL-10.0M-q4_0.gguf | Q4_0 | 9.6 MB | 最小 [下载](https://github.com/qetuo518/chatDCL/releases/download/v1.0/chatDCL-10.0M-q4_0.gguf) |
| chatDCL-10.0M-f32.gguf | F32 | 42.7 MB | 无损基准 [下载](https://github.com/qetuo518/chatDCL/releases/download/v1.0/chatDCL-10.0M-f32.gguf) |

**v1.0 的正式权重是 10.0M 这一版**：7 层、10,001,952 参数，在 10M 架构上续训到 step 700（train 3.3708 / val 3.4930），SFT 语料按"多轮 72% / 单轮 20% / 身份 8%"混合，所以它会自报"我是 chatDCL"，也学会了真实的双人对话轮次。

三个量化版是从同一份 f32 权重现场转出来的，行为基本一致，q8_0 的 14 MB 在手机（Termux + 自编译 llama.cpp）上 64 token 只需几秒。

## 模型规格

| 项目 | 值 |
|---|---|
| 参数量 | **10,001,952**（10M 档，词表与 lm_head 共享） |
| 架构 | LLaMA 风格 decoder-only（RoPE + RMSNorm + SwiGLU + 无 bias + 权重共享） |
| 层数 / 头数 | 7 / 9（KV 头同 9，head_dim 32） |
| 隐藏宽度 | 288，FFN 宽度 1074 |
| 上下文 | 384 token |
| 词表 | 4096 = 5 个特殊 token + 3835 个汉字 + 256 个 `<0xNN>` 字节回退 |
| 位置编码 | RoPE，base 10000，全维度 32 |
| 归一化 | RMSNorm，eps 1e-5 |
| 训练设备 | 纯 CPU（AMD EPYC 8 物理核 / 32G，无显卡） |
| 训练成本 | 10M 档约 8.7 s/步，700 步约 1.7 小时 |

## 训练数据

| 项目 | 值 |
|---|---|
| 预训练语料 | 374,609 段对话（单轮闲聊 + LCCC 多轮），32.2M 字，3,289 万 token |
| SFT 语料 | 4,586,856 token（按字数：多轮 LCCC 72% / 单轮 20% / 身份 8%） |
| 身份语料 | 8%，20 种问法（"你是谁""你叫什么名字""你是什么模型""你叫什么来着"…） |
| 字表覆盖 | 5,543 个不同字符，保留高频 3,835 个，其余走字节回退 |
| 优化器 | AdamW，lr 2e-3 余弦退火到 1e-5，warmup 100，weight decay 0.05，梯度裁剪 1.0 |
| 损失 | 只对 `<|assistant|>` 到 `<|end|>` 的答案 token 回传梯度（`--answer-mask`，默认开；实测计入 2,406,634/4,586,856，52.5%） |
| 训练过程 | 5.9M 从头训 3000 步 → `grow.py` 扩宽到 7.98M 续训到 6400 步 → 加宽到 10.0M 并加到 7 层 → 续训并做 SFT 450 → 700 步 |

## 语料体检：v1.0 的毛病是语料里的什么造成的

对着 v1.0 那份 SFT 语料（162,469 个问答复对 / 4.99M token）做了一次逐对体检，`filter_sft.py` 可以复现：

| 类别 | 对数 | 占比 |
|---|---|---|
| 对骂 / 回声答句（`闭嘴` `你才` `关你屁事`…） | 648 | 0.40% |
| 反问式答句（整句就是一个反问） | 3,290 | 2.03% |
| 兜底空句（`嗯嗯` `好的` `我也是`…） | 6,209 | 3.82% |
| 过长答句（>48 字，百科问答腔） | 2,267 | 1.40% |
| 空 / 无中文 / 复读 | 4,603 | 2.83% |
| 身份句 | 17,598 | — |

结论有两条。**这三类"脏"加起来只有 6.3%**，会污染行为但不是主因。主因是身份句：`我是 chatDCL` 在语料里出现 13,940 次，是第二名（`哈哈`，246 次）的 57 倍，而它背后的唯一问答组合只有 77 种——等于把一个常数刷了一万七千遍。所以模型学会的是"没把握就输出它"，而不是"被问身份时回答它"。

`filter_sft.py` 按这个结论清洗：删对骂/反问/复读、按 1/20 降采样高频模板、身份句压到 1,500 条（1.1%），语料从 4.99M token 变成 3.34M token。降采样用稳定哈希，同一份输入每次跑结果一致。

```bash
python filter_sft.py --audit                 # 只统计
python filter_sft.py                         # -> data/corpus_sft_clean.txt
python prepare_data.py --corpus data/corpus_sft_clean.txt --vocab data/vocab.json
```

最后一条的 `--vocab` 不能省：不加会用新语料重建词表，token id 全部错位，老权重直接作废。`prepare_data.py` 现在也支持 `--corpus`，否则它会把 `data/corpus*.txt` 全部读进来。

**清洗还没跑过训练**，效果是推断不是实测。另外语料砍掉三分之一，对本来就欠拟合的 10M 模型是净损失——清洗要和加数据一起做才有意义。

## 量化损失

同一份 f32 权重转出来的三个版本，在 LCCC 切片（18 × 384 上下文）上的困惑度：

| 版本 | 每权重位数 | PPL | 相对 f32 |
|---|---|---|---|
| F32 | 32 | 451.80 ± 41.3 | 基准 |
| Q8_0 | 9.96 | 450.52 ± 41.1 | -0.3% |
| Q4_0 | 7.16 | 456.34 ± 41.7 | +1.0% |

10M 这个尺寸量化几乎不掉点，q4_0 也只在 PPL 上贵 1%；实测 9 道单轮题里三个版本的答案基本一致。真要用就直接拿 q8_0。

## 在 llama.cpp 里跑

对话模板已经写进 GGUF（`tokenizer.chat_template`），加 `--jinja` 就会自动拼好，**直接打字就行，不用手写任何标记**：

```bash
# 交互对话（注意两个采样参数，后面会解释）
llama-cli -m chatDCL-10.0M-q8_0.gguf -c 384 -t 4 --temp 0 --repeat-penalty 1.5
> 你是谁
我是 chatDCL，一个很小的中文对话模型

# 起一个 OpenAI 兼容服务，之后发的就是标准 messages 格式
llama-server -m chatDCL-10.0M-q8_0.gguf --jinja --port 8080 -c 384
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"你是谁"}]}'
```

**两个采样参数别省：`--temp 0`（贪心解码）和 `--repeat-penalty 1.5`。**

前者是因为 10M 这个尺寸的输出分布太平，温度调到 0.3 就足以让冷僻字压过常用字，输出变成"我的麻麻你啦"这种乱码；后者是因为字符级词表 + 小模型很容易陷进"我是鸡鸡鸡鸡…"的循环，1.5 的重复惩罚能把这种情况压到 0（实测 30 题 64 个回答，复读率从 23% 降到 0%）。代价是别指望它重复同一个词——包括该重复的地方。

模型底层只认三个特殊 token：`<|user|>`、`<|assistant|>`、`<|end|>`，模板做的就是把你的一句话包成 `<|user|>你好<|end|><|assistant|>`。别用 `--chat-template chatml` 之类的其他模板覆盖，词表里没有那些 token，输入会变成乱码。

## 在 Ollama 里跑

```bash
ollama create chatdcl -f Modelfile
ollama run chatdcl "你好"
```

`Modelfile` 已按 `<|user|>…<|end|><|assistant|>` 模板写好，把 `temperature` 设成 0、`repeat_penalty` 设成 1.5、`stop` 两个标记。换模型时把 `FROM` 指向新的 GGUF。

## 从零复现

```bash
pip install -r requirements.txt

python parse_conv.py              # 可选：把原始 .conv 数据集转成对话文本
python prepare_data.py            # 语料 -> vocab.json + train.bin / val.bin

# 想复现 v1.0 这一版，SFT 语料先按配比重建（需要 data/corpus_lccc.txt）
python build_sft2.py              # 多轮 72% / 单轮 20% / 身份 8%
python prepare_data.py --corpus data/corpus_sft.txt
python train.py --resume --steps 700

python export_gguf.py --ckpt checkpoints/best.pt --out chatDCL-10.0M-f32.gguf
llama-quantize chatDCL-10.0M-f32.gguf chatDCL-10.0M-q8_0.gguf Q8_0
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
python evaluate.py --ckpt checkpoints/best.pt --tag v10m
python evaluate.py --summary eval/results_v10m.csv
```

打分标准：**0** 不通顺或完全答非所问，**1** 通顺但空/跑题，**2** 通顺且基本对题。默认贪心解码（`top_k=1`），同一个 checkpoint 每次跑出来一字不差，版本间的差异只来自模型本身。

多轮另有一套：`eval/mt_prompts.json` 30 道两三轮题（记忆 10 / 指代 5 / 追问 5 / 延续 7 / 纠错 3），`evaluate_mt.py` 贪心逐轮接续，输出命中率 + 复读率 + CSV。

```bash
python evaluate_mt.py --model chatDCL-10.0M-q8_0.gguf --rep 1.5
```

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
├─ build_lccc.py       LCCC 原始包 -> data/corpus_lccc.txt（多轮）
├─ build_sft2.py       v1.0 的 SFT 混合语料（72% 多轮 / 20% 单轮 / 8% 身份）
├─ prepare_data.py     语料 -> 词表与 token 流
├─ model.py            RoPE / RMSNorm / SwiGLU 的 LLaMA 风格实现
├─ train.py            训练循环、验证、检查点、训练中抽样
├─ export_gguf.py      .pt -> GGUF（llama 架构，含 q/k 置换与对话模板）
├─ grow.py             扩容不重训：净宽扩宽 + 插层加深 + 扩容前后 loss 校验
├─ evaluate.py         固定评测集跑分、打分统计、两版对比
├─ evaluate_mt.py      多轮接续评测（命中率 / 复读率）
├─ eval/               prompts.json（150 道单轮题）、mt_prompts.json（30 道多轮题）
├─ Modelfile           Ollama 模板
└─ data/               corpus*.txt 语料（只有格式示例进仓库）
```

## 三个容易踩的坑（都已处理）

1. **RoPE 布局**：PyTorch 用前后两半配对，llama.cpp 的 `llama` 架构用相邻两维配对。导出时必须把 q/k 权重按 head 做交错置换，否则模型能加载、loss 也像样，但输出是乱的。
2. **空格前缀**：SentencePiece 默认给首句加 `▁`，中文语料没有这个 token，会退化成 3 个字节 token 污染提示。导出时置 `add_space_prefix = false`。
3. **f16 在这颗 CPU 上跑不了**：当前 llama.cpp CPU 后端对 f16 张量做 binary op 会报 `unsupported types`。用 f32 或量化版（q8_0 / q4_0）都正常。

## 实际输出

### 10.0M（v1.0 正式权重，step 700，多轮 SFT）

q8_0 + llama.cpp，`--temp 0 --repeat-penalty 1.5 --single-turn`，原始输出未修饰：

| 输入 | 输出 |
|---|---|
| 你是谁 | 我是 chatDCL，一个很小的中文对话模型 |
| 你叫什么名字 | 我是 chatDCL，一个很小的中文对话模型 |
| 你是什么模型 | 我是 chatDCL，一个很小的中文对话模型 |
| 你好 | 我是 chatDCL，一个很小的中文对话模型 |
| 今天天气怎么样 | 我也是，你们都不知道啊。 |
| 讲个笑话 | 我也是，你说的好像就不用了。 |
| 谢谢 | 你是 chatDCL，一个很小的中文对话模型 |
| 我好累 | 你是谁？！ |
| 1+1等于几 | 我们都是一个人的，你还在上班？ |

两轮接续（`我叫林小满` 之后问 `我叫什么名字`）：

```
> 我叫林小满
你是谁？！
> 我叫什么名字
我是 chatDCL，一个很小的中文对话模型
```

**这份输出比 450 步那版诚实得多，但问题也很清楚**：身份句已经变成"没把握时的默认答案"——9 道单轮题里 5 道答身份句，其中"你好""谢谢"两道本不该。`我好累 → 你是谁？！` 是对骂式语料（"你才…""你是谁？！"）的残留，也正是多轮里丢掉"林小满"这个实体的同一个毛病：模型没有把上一轮的词带下来，只是按问题类型从记忆里抓一句模板。

上一版（`10.0M-id`，身份语料占 35%、只训 50 步）自报身份更"稳"，但答什么都答身份句，已从 release 里撤下。

### 8.0M（上一代轻量档，6400 步，已不再发布）

| 输入 | 输出 |
|---|---|
| 你好 | 我是小通 |
| 你是谁 | 我是小通 |
| 今天天气怎么样 | 你不是也没睡么 |
| 我好累 | 我也是 |
| 讲个笑话 | 我可爱的小妹 在用手机看海面宝宝 这种方式雷到我了 小小年纪高智商 哥哥佩服 |
| 1+1等于几 | 你猜 |

句子通顺、断句自然，但内容只是语料里学来的答法，"我是小通"是旧语料中固定的自报身份——这也是为什么 10M 档要做身份 SFT。语料是网络中文短对话，所以 chatDCL 学到的是这类口语对话的平均腔调：更像人说话，不代表更懂你在说什么。

## 已知限制

- 1000 万参数在面对 3,289 万 token 语料时仍然很小：能学到"什么样的问法配什么样的答法"，但不会推理、不掌握事实
- **身份句泛化过度**：8% 的身份配比仍然把它训成了兜底模板，凡没把握就答"我是 chatDCL"（"你好""谢谢"中招）
- **多轮记忆基本为零**：`evaluate_mt.py` 的 30 道接续题命中率 0%，上一轮说的名字/城市完全带不下来。上下文窗口 384 够装，是模型没学会跨轮取用
- **语料没洗干净**：对骂式、反问式答句还在（`我好累 → 你是谁？！` 就是证据），直接污染了"对方说一句陈述时该怎么接"
- 字符级词表，没有 BPE，长句容易重复（必须靠 `--repeat-penalty 1.5` 兜住）
- 语料以短对话为主，模型倾向回一句短的，不会长篇输出

## 开源前的 checklist

- [x] LICENSE（MIT）
- [x] requirements / .gitignore / Ollama Modelfile
- [x] 可复现的训练与导出脚本
- [ ] ⚠️ **语料授权**：预训练语料是网络上流传的中文对话数据集（COIG-CQIA + 小黄鸡等），来源与许可不明确；SFT 多轮部分来自 LCCC（许可较清晰）。release 里的权重仅作技术演示，请勿商用；仓库不放语料本体，`data/corpus.txt` 只是一小段格式示例
- [x] GGUF 已挂到 [release v1.0](https://github.com/qetuo518/chatDCL/releases/tag/v1.0)（10.0M 三个量化）

## Roadmap

| 阶段 | 做法 | 参数量 |
|---|---|---|
| ✅ v0.1 | 1M 版，验证 llama.cpp 全链路 | 1.0M |
| ✅ v0.2 | 5.9M 版，3000 步，val 2.29 | 5.9M |
| ✅ 实验 | 扩宽到 7.98M 续训到 6400 步，val 2.05 | 8.0M |
| ✅ **flash 1.0** | 当前版本：10.0M（7 层）+ 多轮 SFT 到 step 700，train 3.3708 / val 3.4930 | **10.0M** |
| 进行中 | 洗语料（先量化对骂/反问/兜底答句占比），再把身份配比降到 3~5% 重做 300 步 | 10.0M |
| 下一步 | 多轮训满一个 epoch，`evaluate_mt.py` 从 0% 动起来 | 10.0M |
| 之后 | 词表换 16k BPE，语料换许可清晰的 5000 万字 | 20M |

---

English: **chatDCL flash 1.0** is a 10M-parameter (10,001,952) Chinese chat model trained from scratch (no pretrained weights), shipped as standard GGUF. It runs on llama.cpp and Ollama with a built-in chat template; conversion handles the q/k RoPE interleaving and is checked by generation sanity tests. Weights (f32 / q8_0 / q4_0) are on the v1.0 release page. It is a pipeline demo, not a useful assistant — decode it greedily (`--temp 0`) with a repetition penalty (`--repeat-penalty 1.5`), otherwise it either produces rare-character noise or loops on the same phrase. Known issues: the identity sentence has become a fallback answer, and multi-turn memory is effectively zero.
