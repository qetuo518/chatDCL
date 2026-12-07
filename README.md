# chatDCL flash 1.0

**一个从零训练、10,001,952 参数（10M 档）的中文对话模型，权重是标准 GGUF，能直接在 llama.cpp / Ollama / 手机上跑。**

训练代码不到 800 行，不含任何第三方模型，从分词器到 GGUF 导出全部自己写。它的目标不是"好用"，而是**把一个小语言模型的完整链路走通**：语料 → 分词 → 训练 → 导出 GGUF → 在通用推理引擎上跑起来。

```
$ llama-cli -m chatDCL-10.0M-id-q8_0.gguf -c 384 -t 4 --temp 0 --repeat-penalty 1.5 --single-turn
> 你是谁
我是 chatDCL，一个很小的中文对话模型
```

## 下载现成权重

不用自己训，直接拿走：

| 文件 | 量化 | 大小 | 链接 |
|---|---|---|---|
| **chatDCL-10.0M-id-q8_0.gguf** | Q8_0 | **14 MB** | **推荐** [下载](https://github.com/qetuo518/chatDCL/releases/download/v1.0/chatDCL-10.0M-id-q8_0.gguf) |
| chatDCL-10.0M-id-f32.gguf | F32 | 42.7 MB | [下载](https://github.com/qetuo518/chatDCL/releases/download/v1.0/chatDCL-10.0M-id-f32.gguf) |
| chatDCL-8.0M-q8_0.gguf | Q8_0 | 9.4 MB | 轻量版 [下载](https://github.com/qetuo518/chatDCL/releases/download/v1.0/chatDCL-8.0M-q8_0.gguf) |
| chatDCL-8.0M-q4_0.gguf | Q4_0 | 5.6 MB | 最小 [下载](https://github.com/qetuo518/chatDCL/releases/download/v1.0/chatDCL-8.0M-q4_0.gguf) |
| chatDCL-8.0M-f32.gguf | F32 | 35 MB | [下载](https://github.com/qetuo518/chatDCL/releases/download/v1.0/chatDCL-8.0M-f32.gguf) |

**v1.0 的正式权重是 10.0M-id**：把容量抬到 10,001,952 参数（7 层），并在通用对话上续训后做了一轮身份 SFT，所以它会正确自报"我是 chatDCL"。q8_0 的 14 MB 在手机（Termux + 自编译 llama.cpp）上 64 token 只需几秒。

8.0M 是上一代的轻量档，体积更小但不会报名字（自报"我是小通"，那是旧语料里学来的）。想要最小体积用它。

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
| 训练设备 | 纯 CPU（16 核，无需显卡） |

## 训练数据

| 项目 | 值 |
|---|---|
| 语料 | 374,609 段对话（单轮闲聊 + LCCC 多轮），32.2M 字，3,289 万 train token |
| 身份语料 | 6.3 万段身份问答（20 种问法），约 320 万字，占 SFT 阶段 35% |
| 字表覆盖 | 5,543 个不同字符，保留高频 3,835 个，其余走字节回退 |
| 优化器 | AdamW，lr 2e-3 余弦退火到 1e-5，warmup 100，weight decay 0.05，梯度裁剪 1.0 |
| 损失 | 只对 `<|assistant|>` 到 `<|end|>` 的答案 token 回传梯度（`--answer-mask`，默认开） |
| 训练过程 | 5.9M 从头训 3000 步 → `grow.py` 扩宽到 7.98M → 续训到 6400 步 → 加宽并加到 7 层至 10.0M → 续训 → 身份 SFT 50 步 |

## 在 llama.cpp 里跑

对话模板已经写进 GGUF（`tokenizer.chat_template`），加 `--jinja` 就会自动拼好，**直接打字就行，不用手写任何标记**：

```bash
# 交互对话（注意两个采样参数，后面会解释）
llama-cli -m chatDCL-10.0M-id-q8_0.gguf -c 384 -t 4 --temp 0 --repeat-penalty 1.5
> 你是谁
我是 chatDCL，一个很小的中文对话模型

# 起一个 OpenAI 兼容服务，之后发的就是标准 messages 格式
llama-server -m chatDCL-10.0M-id-q8_0.gguf --jinja --port 8080 -c 384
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

`Modelfile` 已按 `<|user|>…<|end|><|assistant|>` 模板写好，`stop` 两个标记。换模型时把 `FROM` 指向新的 GGUF。

## 从零复现

```bash
pip install -r requirements.txt

python parse_conv.py              # 可选：把原始 .conv 数据集转成对话文本
python prepare_data.py            # 语料 -> vocab.json + train.bin / val.bin
python train.py --steps 3000      # 训练（CPU 也能跑）

python export_gguf.py --ckpt checkpoints/last.pt --out chatDCL-10.0M-id-f32.gguf
llama-quantize chatDCL-10.0M-id-f32.gguf chatDCL-10.0M-id-q8_0.gguf Q8_0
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

### 10.0M-id（v1.0 正式权重，step 450 + 身份 SFT）

q8_0 + llama.cpp，`--temp 0 --repeat-penalty 1.5`：

| 输入 | 输出 |
|---|---|
| 你是谁 | 我是 chatDCL，一个很小的中文对话模型 |
| 你叫什么名字 | 我是 chatDCL，一个很小的中文对话模型 |
| 你是什么模型 | 我是 chatDCL，一个很小的中文对话模型 |
| 今天天气怎么样 | 我也是不知道啊，你还没有这个好像的人都很可爱了。 |
| 我叫林小满 | 你是的，不要这么多人说过来了。 |

**坦白说：身份这一题是过拟合换来的。** 身份语料占了 SFT 阶段的 35%，50 步就把"自报家门"练成了条件反射，副作用是连"你好"都会答"我是 chatDCL"。真正自然的做法是身份配比降到 5% 左右再训 300 步，这一步还没做。后面两行说明它其它方面仍然很弱——多轮记忆在 30 道题上命中率是 0%。

### 8.0M（上一代轻量档，6400 步）

| 输入 | 输出 |
|---|---|
| 你好 | 我是小通 |
| 你是谁 | 我是小通 |
| 今天天气怎么样 | 你不是也没睡么 |
| 我好累 | 我也是 |
| 讲个笑话 | 我可爱的小妹 在用手机看海面宝宝 这种方式雷到我了 小小年纪高智商 哥哥佩服 |
| 1+1等于几 | 你猜 |
| 你喜欢我吗 | 我喜欢你你男朋友会揍我的 |

句子通顺、断句自然，但内容只是语料里学来的答法，"我是小通"是旧语料中固定的自报身份——这也是为什么 10M 档要做身份 SFT。语料是网络中文短对话，所以 chatDCL 学到的是这类口语对话的平均腔调：更像人说话，不代表更懂你在说什么。

## 已知限制

- 1000 万参数在面对 3,289 万 token 语料时仍然很小：能学到"什么样的问法配什么样的答法"，但不会推理、不掌握事实
- 字符级词表，没有 BPE，长句容易重复（必须靠 `--repeat-penalty 1.5` 兜住）
- **多轮记忆基本为零**：`evaluate_mt.py` 的 30 道接续题（记忆 / 指代 / 追问 / 延续 / 纠错）命中率 0%。上下文窗口是 384，够装；问题在于只训了 400 步，没走完一个 epoch
- 身份 SFT 只做了 50 步，过拟合明显：问"你好"也会答"我是 chatDCL"
- 语料以短对话为主，模型倾向回一句短的，不会长篇输出

## 开源前的 checklist

- [x] LICENSE（MIT）
- [x] requirements / .gitignore / Ollama Modelfile
- [x] 可复现的训练与导出脚本
- [ ] ⚠️ **语料授权**：训练语料是网络上流传的中文对话数据集（COIG-CQIA + 小黄鸡等），来源与许可不明确。release 里的权重仅作技术演示，请勿商用；仓库不放语料本体，`data/corpus.txt` 只是一小段格式示例。要可再分发的权重请用 LCCC 等许可清晰的数据集重训
- [x] GGUF 已挂到 [release v1.0](https://github.com/qetuo518/chatDCL/releases/tag/v1.0)

## Roadmap

| 阶段 | 做法 | 参数量 |
|---|---|---|
| ✅ v0.1 | 1M 版，验证 llama.cpp 全链路 | 1.0M |
| ✅ v0.2 | 5.9M 版，3000 步，val 2.29 | 5.9M |
| ✅ 实验 | 扩宽到 7.98M 再续训到 6400 步，val 2.05（保留为 8.0M 轻量档） | 8.0M |
| ✅ **flash 1.0** | 当前版本：[v1.0 release](https://github.com/qetuo518/chatDCL/releases/tag/v1.0)，容量抬到 10.0M（7 层）+ 身份 SFT，loss 3.77 → 2.53 | **10.0M** |
| 进行中 | 身份配比降到 5%，多轮语料训练满一个 epoch（约 1338 步） | 10.0M |
| 下一步 | 词表换 16k BPE，语料换许可清晰的 5000 万字 | 20M |
| 之后 | 多轮上下文 1024，SFT 对齐 | 20M+ |

---

English: **chatDCL flash 1.0** is a 10M-parameter (10,001,952) Chinese chat model trained from scratch (no pretrained weights), shipped as standard GGUF. It runs on llama.cpp and Ollama with a built-in chat template; the conversion is verified token-for-token against the PyTorch reference. Weights are on the v1.0 release page. It is a pipeline demo, not a useful assistant — decode it greedily (`--temp 0`) with a repetition penalty (`--repeat-penalty 1.5`), otherwise it either produces rare-character noise or loops on the same phrase.
