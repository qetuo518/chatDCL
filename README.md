# chatDCL flash 1.1

**一个从零训练、10,001,952 参数（10M 档）的中文对话模型，权重是标准 GGUF，能直接在 llama.cpp / Ollama / 手机上跑。**

训练代码不到 900 行，不含任何第三方模型，从分词器到 GGUF 导出全部自己写。它的目标不是"好用"，而是**把一个小语言模型的完整链路走通，并把每一步的失败也记下来**：语料 → 分词 → 训练 → 导出 GGUF → 在通用推理引擎上跑起来。

> **v1.1 是"数据重建版"，不是"质量提升版"。** 语料从 4.59M token 扩到 55.5M token（12 倍），但只训了 300 步（0.14 个 epoch）。结果是：**兜底句从"我是 chatDCL"换成了"你是不是我的小通，我也觉得很好吃"，坍缩没有消失，只是换了一句。** 详细对照见 [三版对照](#三版对照坍缩不是语料问题)。
>
> 想要身份一致的那版 → 下 [v1.0](https://github.com/qetuo518/chatDCL/releases/tag/v1.0)。想看"语料基建做完、模型还没训起来"的中间态 → 下 v1.1。

```
$ llama-cli -m chatDCL-10.0M-v1.1-q8_0.gguf -c 384 -t 4 --temp 0 --repeat-penalty 1.5 --single-turn
> 你是谁
你是不是我的小通，我也觉得很好看了。
```

## 下载现成权重

不用自己训，直接拿走：

| 文件 | 量化 | 大小 | 链接 |
|---|---|---|---|
| **chatDCL-10.0M-v1.1-q8_0.gguf** | Q8_0 | **13.4 MB** | **推荐** [下载](https://github.com/qetuo518/chatDCL/releases/download/v1.1/chatDCL-10.0M-v1.1-q8_0.gguf) |
| chatDCL-10.0M-v1.1-q4_0.gguf | Q4_0 | 9.6 MB | 最小 [下载](https://github.com/qetuo518/chatDCL/releases/download/v1.1/chatDCL-10.0M-v1.1-q4_0.gguf) |
| chatDCL-10.0M-v1.1-f32.gguf | F32 | 42.7 MB | 无损基准 [下载](https://github.com/qetuo518/chatDCL/releases/download/v1.1/chatDCL-10.0M-v1.1-f32.gguf) |
| chatDCL-10.0M-q8_0.gguf（v1.0） | Q8_0 | 14.0 MB | 身份更稳 [下载](https://github.com/qetuo518/chatDCL/releases/download/v1.0/chatDCL-10.0M-q8_0.gguf) |

**v1.1 的权重**：7 层、10,001,952 参数，在 55.5M token 的新语料上从零训到 step 300（train 4.1641 / val 4.1817，gap 仅 0.018）。三个量化版从同一份 f32 权重现场转出，q8_0 的 13.4 MB 在手机（Termux + 自编译 llama.cpp）上 64 token 只需几秒。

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
| 训练成本 | 约 9.7 s/步，300 步约 48 分钟；一个 epoch（2,147 步）约 5.8 小时 |

## 训练数据：v1.1 只是把一直躺在磁盘上的东西用上

v1.0 用 4.59M token，v1.0 的语料体检又把它砍到 3.04M。扩数据这件事之前一直被当成"要去下载新语料"，实际上**原始数据从第一天就在本地，只是被抽取脚本的默认预算截断了**：

| 来源 | 文件 | 体积 | 之前实际用到 |
|---|---|---|---|
| LCCC 全量多轮 | `raw/lccc/x/LCCC-base_train.json` | 932 MB | 9M 字（默认 `--chars 10M` 截断，用了 1/7） |
| COIG-CQIA 指令 | `raw/coig_cqia.jsonl` | 149 MB | 未使用 |
| 单轮闲聊 + 指令 | `data/corpus.txt` | 27.1M 字 | 按 20% 配额取 1.08M 字 |

实测 LCCC 全量：扫 6,820,506 段 → 可用 1,342,742 段多轮 / 70.3M 字（`build_lccc.py --chars 70000000`）。

| 项目 | 值 |
|---|---|
| 多轮 LCCC | 970,461 段 / 68.1M 字 |
| 单轮 + 指令 | 236,399 段 / 26.6M 字 |
| 身份问答 | 3,000 对（0.14%） |
| 清洗前合计 | 1,209,860 段 / 94.8M 字 |
| **清洗后** | **1,105,528 段 / 2,101,808 对 / 46.9M 字** |
| **token 数** | **train 52,764,635 + val 2,783,670 = 55.5M** |
| 答案 token（实际回传梯度） | 23,876,060 / 52,764,635 = **45.3%** |
| 字表覆盖 | 99.729%（复用 `data/vocab.json`，token id 与原权重完全对齐） |

**一个 epoch 从 124 步变成 2,147 步。** 这行数字解释了之前所有的困惑：v1.0 的"700 步"在 4.59M token 上是跑了 3.7 个 epoch，属于反复背同一批句子；而 v1.1 的 300 步只有 0.14 个 epoch，连一轮都没看完。

清洗（`filter_sft.py`）删掉 11.94% 的问答对，其中"过长答句（>48 字、百科腔）"只占 2.45% 的对、却占了 1,700 万字：

| 类别 | 对数 | 占比 |
|---|---|---|
| 对骂 / 回声答句 | 12,699 | 0.53% |
| 反问式答句 | 51,313 | 2.15% |
| 重复问答对 | 3,278 | 0.14% |
| 过长答句（>48 字） | 58,379 | 2.45% |
| 空 / 无中文 / 复读 | 87,147 | 3.65% |
| 高频模板降采样 | 72,292 | 3.03% |
| 合计删除 | 285,108 | 11.94% |

## 语料体检：v1.0 的毛病是语料里的什么造成的

对着 v1.0 那份 SFT 语料（162,469 个问答复对 / 4.99M token）逐对体检（`filter_sft.py --audit`）：

| 类别 | 对数 | 占比 |
|---|---|---|
| 对骂 / 回声答句（`闭嘴` `你才` `关你屁事`…） | 648 | 0.40% |
| 反问式答句（整句就是一个反问） | 3,290 | 2.03% |
| 兜底空句（`嗯嗯` `好的` `我也是`…） | 6,209 | 3.82% |
| 过长答句（>48 字，百科问答腔） | 2,267 | 1.40% |
| 空 / 无中文 / 复读 | 4,603 | 2.83% |
| 身份句 | 17,598 | — |

结论两条。**这三类"脏"加起来只有 6.3%**，会污染行为但不是主因。主因是身份句：`我是 chatDCL` 出现 13,940 次，是第二名（`哈哈`，246 次）的 57 倍，而背后唯一问答组合只有 77 种——等于把一个常数刷了一万七千遍。模型学会的是"没把握就输出它"，而不是"被问身份时回答它"。

清洗用稳定哈希降采样（同一份输入每次跑结果一致），身份句压到 1,500 条（1.1%），最高频答句的领先倍数从 57 倍降到 7 倍。

```bash
python filter_sft.py --audit                 # 只统计
python filter_sft.py                         # -> data/corpus_sft_clean.txt
python prepare_data.py --corpus data/corpus_sft_clean.txt --vocab data/vocab.json
```

最后一条的 `--vocab` 不能省：不加会用新语料重建词表，token id 全部错位，老权重直接作废。`prepare_data.py` 现在也支持 `--corpus`，否则它会把 `data/corpus*.txt` 全部读进来。

## 三版对照：坍缩不是语料问题

同一套 8 道题、同一套解码参数（`--temp 0 --repeat-penalty 1.5 --single-turn`），三个权重的原始输出：

| 输入 | v1.0（step 700，4.59M 语料） | clean250（3.04M 清洗语料，250 步） | v1.1（step 300，55.5M 语料） |
|---|---|---|---|
| 你是谁 | 我是 chatDCL，你可以叫我小D | 我也是，你们都不知道了。 | 你是不是我的小通，我也觉得很好看了。 |
| 你好 | 我是 chatDCL，你可以叫我小D | 你是不是我的，我也没有人家了。 | 你是我的小通，不要这样子了。 |
| 今天天气不错 | 我是 chatDCL，你可以叫我小D | ，我也是。。。。 | 你是不是我的小通，我也觉得很好吃了。 |
| 我有点难过 | 我是 chatDCL，你可以叫我小D | 我也是，你们都不知道了。 | 你是不是我的小通，我也觉得很好吃。 |
| 介绍下你自己 | 我是 chatDCL，你可以叫我小D | 我是 chatDCL，一个很小的中文对话模型 | 你是不是我的小通，我也觉得很好吃。 |
| 你会写诗吗 | 我是 chatDCL，你可以叫我小D | 我也是，你们都不知道了。 | 你是不要这么说的，我也想吃了。 |
| 推荐一部电影 | 我是 chatDCL，你可以叫我小D | 我是 chatDCL，一个很小的中文对话模型 | 我也觉得好吃的，不过你们这边有点儿子了。 |
| 1+1等于几 | 我是 chatDCL，你可以叫我小D | 我也是，你们都不知道了。 | 我也觉得很好看的，不过你是什么情况？！ |

三列分别代表三种状态：

1. **v1.0 = 身份句坍缩**：8/8 全输出同一条身份句，正确答案率看起来是"8/8"，其实是 1/8 —— 它只在被问身份时该答这句。
2. **clean250 = 半坍缩**：6/8 落到 `我也是，你们都不知道了`，但两道题（身份/自我介绍）答对了，说明**条件化映射开始出现**。
3. **v1.1 = 闲聊句坍缩**：8/8 落到 `你是不是我的小通，我也觉得很好吃`——这是 LCCC 里最典型的高频闲聊接头，语料放大 12 倍后它成为最强的先验。

由此得到一个比"配比调优"更重要的判断：**在小模型 + 欠训的情况下，输出坍缩不是"哪句话太多"的问题，而是"模型还没学会条件化"的问题**。删掉一句兜底，只会让下一高频句顶上来；真正要解决，得让训练量（epoch 数）和模型容量同时到位。v1.1 的 300 步只有 0.14 个 epoch，这个结果本来就在预期之内——它测的是"数据基建是否可用"，不是"模型是否变好"。

## 量化损失

同一份 f32 权重转出的三个版本，在 `data/corpus_big_clean.txt` 前 400 段（13.8 KB）上跑 `llama-perplexity`（`-c 384 -b 384 --no-warmup`）：

| 版本 | 每权重位数 | PPL | 相对 f32 |
|---|---|---|---|
| F32 | 32 | 448.86 ± 38.2 | 基准 |
| Q8_0 | 9.96 | 448.85 ± 38.2 | -0.002% |
| Q4_0 | 7.16 | 444.41 ± 37.8 | -1.0% |

10M 这个尺寸量化几乎不掉点，q4_0 甚至因为量化噪声轻微"更好看"了一点（在误差范围内）。实测三版答案基本一致，真要用就直接拿 q8_0。

## 在 llama.cpp 里跑

对话模板已经写进 GGUF（`tokenizer.chat_template`），加 `--jinja` 就会自动拼好，**直接打字就行，不用手写任何标记**：

```bash
# 交互对话（注意两个采样参数，后面会解释）
llama-cli -m chatDCL-10.0M-v1.1-q8_0.gguf -c 384 -t 4 --temp 0 --repeat-penalty 1.5
> 你是谁
你是不是我的小通，我也觉得很好看了。

# 起一个 OpenAI 兼容服务，之后发的就是标准 messages 格式
llama-server -m chatDCL-10.0M-v1.1-q8_0.gguf --jinja --port 8080 -c 384
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"你是谁"}]}'
```

**两个采样参数别省：`--temp 0`（贪心解码）和 `--repeat-penalty 1.5`。**

前者是因为 10M 这个尺寸的输出分布太平，温度调到 0.3 就足以让冷僻字压过常用字，输出变成"我的麻麻你啦"这种乱码；后者是因为字符级词表 + 小模型很容易陷进"我是鸡鸡鸡鸡…"的循环，1.5 的重复惩罚能把这种情况压到 0。代价是别指望它重复同一个词——包括该重复的地方。

模型底层只认三个特殊 token：`<|user|>`、`<|assistant|>`、`<|end|>`，模板做的就是把你的一句话包成 `<|user|>你好<|end|><|assistant|>`。别用 `--chat-template chatml` 之类的其他模板覆盖，词表里没有那些 token，输入会变成乱码。

## 在 Ollama 里跑

```bash
ollama create chatdcl -f Modelfile
ollama run chatdcl "你好"
```

`Modelfile` 已按 `<|user|>…<|end|><|assistant|>` 模板写好，`temperature 0`、`repeat_penalty 1.5`、两个 stop 标记。换模型时把 `FROM` 指向新的 GGUF。

## 从零复现

```bash
pip install -r requirements.txt

python parse_conv.py              # 可选：把原始 .conv 数据集转成对话文本
python build_lccc.py --chars 70000000    # LCCC 原始包 -> 68M 字多轮语料
python build_corpus_big.py               # 多轮 + 单轮 + 身份 合成 -> 94.8M 字
python filter_sft.py --in data/corpus_big.txt --out data/corpus_big_clean.txt --id-keep 3000
python prepare_data.py --corpus data/corpus_big_clean.txt --vocab data/vocab.json
python train.py --steps 300               # v1.1 就是这 300 步

python export_gguf.py --ckpt checkpoints/last.pt --out chatDCL-10.0M-v1.1-f32.gguf
llama-quantize chatDCL-10.0M-v1.1-f32.gguf chatDCL-10.0M-v1.1-q8_0.gguf Q8_0
llama-quantize chatDCL-10.0M-v1.1-f32.gguf chatDCL-10.0M-v1.1-q4_0.gguf Q4_0
```

复现一次约 48 分钟（纯 CPU）。`--vocab` 必须给，理由同上。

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
python evaluate.py --ckpt checkpoints/last.pt --tag v11
python evaluate.py --summary eval/results_v11.csv
```

打分标准：**0** 不通顺或完全答非所问，**1** 通顺但空/跑题，**2** 通顺且基本对题。默认贪心解码（`top_k=1`），同一个 checkpoint 每次跑出来一字不差，版本间的差异只来自模型本身。

多轮另有一套：`eval/mt_prompts.json` 30 道两三轮题（记忆 10 / 指代 5 / 追问 5 / 延续 7 / 纠错 3），`evaluate_mt.py` 贪心逐轮接续，输出命中率 + 复读率 + CSV。

```bash
python evaluate_mt.py --model chatDCL-10.0M-v1.1-q8_0.gguf --rep 1.5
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
├─ build_lccc.py       LCCC 原始包 -> data/corpus_lccc*.txt（多轮）
├─ build_corpus_big.py v1.1 的合成语料（LCCC 全量 + 单轮 + 身份 3000）
├─ build_sft2.py       v1.0 的 SFT 混合语料（72% 多轮 / 20% 单轮 / 8% 身份）
├─ filter_sft.py       语料清洗（五类规则 + 稳定哈希降采样 + 身份句限额）
├─ prepare_data.py     语料 -> 词表与 token 流（支持 --corpus / --vocab）
├─ model.py            RoPE / RMSNorm / SwiGLU 的 LLaMA 风格实现
├─ train.py            训练循环、验证、检查点、训练中抽样
├─ export_gguf.py      .pt -> GGUF（llama 架构，含 q/k 置换与对话模板）
├─ val_loss.py         直接算某个 ckpt 的 train/val loss（绕过 eval_interval）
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

### v1.1（step 300，55.5M token 语料，q8_0）

`--temp 0 --repeat-penalty 1.5 --single-turn`，原始输出未修饰：

| 输入 | 输出 |
|---|---|
| 你是谁 | 你是不是我的小通，我也觉得很好看了。 |
| 你好 | 你是我的小通，不要这样子了。 |
| 今天天气不错 | 你是不是我的小通，我也觉得很好吃了。 |
| 我有点难过 | 你是不是我的小通，我也觉得很好吃。 |
| 介绍下你自己 | 你是不是我的小通，我也觉得很好吃。 |
| 你会写诗吗 | 你是不要这么说的，我也想吃了。 |
| 推荐一部电影 | 我也觉得好吃的，不过你们这边有点儿子了。 |
| 1+1等于几 | 我也觉得很好看的，不过你是什么情况？！ |

`你是不是我的小通` 本身就是 LCCC 语料里的固定接头（"你是不是我的XX"是一类高频句式），300 步不足以把它按题意分开。

### v1.0（step 700，4.59M 语料，身份句坍缩）

| 输入 | 输出 |
|---|---|
| 你是谁 / 你叫什么名字 / 你是什么模型 | 我是 chatDCL，一个很小的中文对话模型 |
| 你好 | 我是 chatDCL，一个很小的中文对话模型 |
| 谢谢 | 你是 chatDCL，一个很小的中文对话模型 |
| 今天天气怎么样 | 我也是，你们都不知道啊。 |
| 我好累 | 你是谁？！ |

两轮接续（`我叫林小满` 之后问 `我叫什么名字`）：

```
> 我叫林小满
你是谁？！
> 我叫什么名字
我是 chatDCL，一个很小的中文对话模型
```

### 8.0M（上一代轻量档，6400 步，已不再发布）

| 输入 | 输出 |
|---|---|
| 你好 | 我是小通 |
| 今天天气怎么样 | 你不是也没睡么 |
| 讲个笑话 | 我可爱的小妹 在用手机看海面宝宝 这种方式雷到我了 小小年纪高智商 哥哥佩服 |
| 1+1等于几 | 你猜 |

句子通顺、断句自然，但内容只是语料里学来的答法，"我是小通"是旧语料中固定的自报身份——这也是为什么 10M 档要做身份 SFT。语料是网络中文短对话，所以 chatDCL 学到的是这类口语对话的平均腔调：更像人说话，不代表更懂你在说什么。

## 已知限制

- 1000 万参数面对 55.5M token 语料仍然很小：v1.1 只训了 0.14 个 epoch，属于"刚开始学字词分布"，不是可用对话模型
- **输出坍缩**：三版都坍缩，只是坍缩到不同的高频句。这不是配比能修的，需要把 epoch 数（至少 1 个，2,147 步约 5.8 小时）和参数量同时提上去
- **身份句泛化过度（v1.0 遗留）**：身份配比降到 0.14% 也无法消除"凡没把握就答它"的倾向
- **多轮记忆基本为零**：`evaluate_mt.py` 的 30 道接续题命中率 0%，上一轮说的名字/城市完全带不下来。上下文窗口 384 够装，是模型没学会跨轮取用
- 字符级词表，没有 BPE，长句容易重复（必须靠 `--repeat-penalty 1.5` 兜住）
- 语料以短对话为主，模型倾向回一句短的，不会长篇输出

## 开源前的 checklist

- [x] LICENSE（MIT）
- [x] requirements / .gitignore / Ollama Modelfile
- [x] 可复现的训练与导出脚本
- [ ] ⚠️ **语料授权**：预训练语料是网络上流传的中文对话数据集（COIG-CQIA + 小黄鸡等），来源与许可不明确；多轮部分来自 LCCC（许可较清晰）。release 里的权重仅作技术演示，请勿商用；仓库不放语料本体，`data/corpus.txt` 只是一小段格式示例
- [x] GGUF 挂到 [release v1.1](https://github.com/qetuo518/chatDCL/releases/tag/v1.1)（10.0M 三个量化），v1.0 仍在 [v1.0](https://github.com/qetuo518/chatDCL/releases/tag/v1.0)

## Roadmap

| 阶段 | 做法 | 参数量 |
|---|---|---|
| ✅ v0.1 | 1M 版，验证 llama.cpp 全链路 | 1.0M |
| ✅ v0.2 | 5.9M 版，3000 步，val 2.29 | 5.9M |
| ✅ 实验 | 扩宽到 7.98M 续训到 6400 步，val 2.05 | 8.0M |
| ✅ flash 1.0 | 10.0M（7 层）+ 多轮 SFT 到 step 700 | 10.0M |
| ✅ 语料重建 | LCCC 全量 + 单轮 + 身份 = 94.8M 字 → 清洗 46.9M 字 / 55.5M token | 10.0M |
| ✅ **flash 1.1** | 新语料从零训 300 步（0.14 epoch），train 4.1641 / val 4.1817 | **10.0M** |
| 下一步 | 在新语料上训满 1 个 epoch（约 2,147 步 / 5.8 小时），看坍缩是否解除 | 10.0M |
| 之后 | 16k BPE 词表 + 20M 档，语料换许可清晰的 5000 万字 | 20M |

---

English: **chatDCL flash 1.1** is a 10M-parameter (10,001,952) Chinese chat model trained from scratch (no pretrained weights), shipped as standard GGUF. v1.1 rebuilds the corpus from 4.59M to 55.5M tokens (LCCC full split + single-turn chitchat + a 3,000-pair identity set, cleaned to 46.9M characters) and trains only 300 steps — 0.14 of an epoch. It is a data-infrastructure release, **not** a quality improvement: the fallback sentence simply changed from "我是 chatDCL" to a high-frequency chitchat line, so the model still collapses to a single continuation regardless of the prompt. The three-way comparison in the Chinese section above documents this. Files (f32 / q8_0 / q4_0) are on the v1.1 release page; v1.0 remains available for the more identity-consistent (but equally limited) weights. Decode greedily (`--temp 0`) with `--repeat-penalty 1.5`, otherwise it produces rare-character noise or loops.
