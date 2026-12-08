# 第 2 章 分词器

> **本章主线**：围绕「**文本如何变成模型可计算的整数 ID？**」这一核心问题，依次拆解 **编码底层（Unicode / UTF-8）→ 四类分词粒度权衡（字 / 词 / 字节 / 子词）→ BPE 核心算法（预分词 + 统计合并 + 特殊词元）→ 现代字节级 BPE 工程实现（GPT-2 / DeepSeek）**。

大语言模型（LLM）无法直接处理原始文本，只能计算离散数字。**分词器（tokenizer）**作为独立预训练并固定的前置模块，将文本切分为可复用的词元（token）并映射为整数 ID，作为模型的输入接口。

切分粒度是分词器设计的核心权衡：高频组合保持完整以缩短序列，罕见词拆分为可复用的子词片段。例如 `incredible` 切分为 `['in', 'credible']`，既避免了 `['i', 'n', 'cr', 'e', 'dible']` 的过度碎片化，也避免了整词存储导致的词表膨胀。

<div align="center">
  <img src="./images/2-1-分词器与LLM.png" alt="分词器与LLM" width="800">
  <p><em>图 1. 分词器与LLM</em></p>
</div>

---

## 1 本章学习目标

要回答「文本如何变成模型可计算的整数 ID」，需沿编码底层、算法原理、粒度权衡与工业实现展开，本章学习目标如下：

- 掌握常见分词算法（BPE、WordPiece、Unigram）与 SentencePiece 框架的核心机制与训练流程。
- 辨析字/字节/词/子词四类切分粒度对序列长度、词表规模与模型能力的影响，理解 BPE 成为主流的原因。
- 结合 DeepSeek 官方分词器与可运行代码，拆解现代字节级 BPE 的工程落地细节。

*正式开始前，可先通过[分词器](https://tiktokenizer.vercel.app/?model=gpt-4-1106-preview)在线工具直观体验切分效果。*

## 2 训练分词器

文本进入模型前，需先通过独立训练的分词器建立从原始字符/字节到整数 ID 的映射；本节从语料准备与 **Unicode / UTF-8 编码底层**出发，拆解完整的四步训练流程：

> **四步训练流程**：准备语料 → 初始化基础单元（不同算法可省略） → 统计并迭代合并 → 输出产物并用于编码、解码。

<div align="center">
  <img src="./images/2-2-分词器训练流程.png" alt="分词器训练流程" width="800">
  <p><em>图 2. 分词器训练流程</em></p>
</div>

> 注：图 2 步骤 3 中的“基于阈值合并 / 贝叶斯准则”仅为示意性概括；实际主流算法中，BPE/WordPiece 按频次或似然增益贪心合并，Unigram 则通过 EM 迭代与似然损失剪枝收缩词表。

### 2.1 准备语料

**Step1 收集并均衡语料**：语料应覆盖目标场景的多文体（小说、论文、代码）与多语言。若原始分布严重失衡（如下表），高频语言会主导统计合并，导致低资源语言严重碎片化：

| 语言 | 语料量 | 原始占比 |
| :--- | :---: | :---: |
| 中文 | **200 GB** | **54.8%** |
| 英文 | 150 GB | 41.1% |
| 法语 | 10 GB | 2.7% |
| 韩文 | **5 GB** | **1.4%** |

对此需对高资源语言下采样、低资源语言过采样，调至目标配比（如 `中文:英文:法语:韩文 = 4:4:1:1`）后再训练词表。

**Step2 清洗、标准化与脱敏**：去除乱码与无关元数据、统一字符编码，并完成合规检查与敏感信息脱敏。

**[根据NER技术进行数据脱敏处理的示例](#51-附录1数据脱敏处理示例)的输出分析**

处理前

> 小明的邮箱是test111@gmail.com，电话是13312311111，现在居住于重庆两江新区的xxx小区。

脱敏后

> [NAME]的邮箱是[EMAIL]，电话是[PHONE]，现在居住于[PLACE]。

- **分层脱敏策略**：先用正则替换高确定性字段（手机号、邮箱），再用 NER 模型识别姓名、地址等非标准实体以降低漏检。
- **收益与边界**：脱敏既满足隐私合规，也剔除了手机号、身份证号等高熵低频噪声；但若下游任务依赖真实实体（如信息抽取），需避免过度脱敏。

**Step3 划分验证集**：保留少量未参与训练的语料（如 `99:1`），用于评估编码效率与平均 token 长度。

<a id="22-预分词阶段"></a>

### 2.2 预分词阶段

**Step1 选择切分策略**：预分词负责将原始文本切分为可统计、可合并的基础单元（注：SentencePiece 等框架将标准化与预分词内置，无需外部显式执行），常见策略有三类：

- **空格与标点切分**：遇空格或标点（`.,!?[]{}...`）即拆分为独立 token，适用于以空格为词界的语言。

```python
# 基于空格和标点切分的实现示例
import re

def part(text):
    # 将标点符号单独拆开，并按照空格进行分割
    text = re.sub(r'([.,!?;:()"\'\[\]{}])', r' \1 ', text)
    return text.split()

if __name__ == "__main__":
    s = "I like Datawhale."
    print(part(s))
```

输入
> I like Datawhale.

输出 token 划分
> ['I', 'like', 'Datawhale', '.']

- **Unicode 类别切分**：按字符的 Unicode 类别（字母、数字、标点、汉字等）分段，使同一 token 内字符类型一致，天然适合多语言混合文本。

**[根据Unicode类别划分策略的示例](#52-附录2基于unicode的划分策略)的输出分析**

输入
> Hello👋👋，Datawhale成立于2018年！！！

输出
> ['Hello', '👋👋', '，', 'Datawhale', '成立于', '2018', '年', '！！！']

- **字节级切分**：将字符编码为 [UTF-8 字节序列](https://datatracker.ietf.org/doc/html/rfc3629)，以单字节为独立 token，不依赖语种或字符集。

**根据字节级划分策略的输出分析**

```python
def tokenize_byte_level(text):
    tokens = []
    for ch in text:
        # 字符对应的 UTF-8 字节序列
        utf8_bytes = ch.encode("utf-8")
        hex_bytes = [f"{b:02X}" for b in utf8_bytes]
        print(f"{ch} 转化为UTF-8字节序列：{hex_bytes}")
        tokens.extend(hex_bytes)
    return tokens

if __name__ == "__main__":
    s = "All for learners！"
    print(tokenize_byte_level(s))
```

输入
> All for learners！

输出 token 划分
> ['41', '6C', '6C', '20', '66', '6F', '72', '20', '6C', '65', '61', '72', '6E', '65', '72', '73', 'EF', 'BC', '81']

*英文与空格属于 ASCII，UTF-8 占 1 字节；全角 `！` 占 3 字节（`EF BC 81`）。*

**Unicode 与常见编码方案对比**：Unicode 为每个字符分配唯一码点（如 `A` 为 `U+0041`、“中”为 `U+4E2D`），而 UTF-8 / UTF-16 / UTF-32 定义码点到字节的序列化方式：

| 编码方案 | 字节宽度 | 英文 / 常用汉字 | LLM 适用性 |
| :--- | :---: | :---: | :--- |
| **UTF-8** | **变长（1–4 B）** | **1 B / 3 B**（兼容 ASCII） | **主流首选**：英文与代码最紧凑，无字节序问题 |
| UTF-16 | 变长（2 或 4 B） | 2 B / 2 B | 英文与代码体积翻倍，需区分大小端字节序 |
| UTF-32 | 定长（4 B） | 4 B / 4 B | **空间开销最大**，不适合语料序列化与字节级建模 |

**三类预分词策略对比**：

| 预分词策略 | 切分依据 | 核心优势 | 主要局限 |
| :--- | :--- | :--- | :--- |
| **空格与标点切分** | 空格及标点符号 | 实现简单，贴合英文词界 | 缺乏显式分隔符（如中、日文）时易退化 |
| **Unicode 类别切分** | 字母/数字/汉字/标点类别 | 天然适配多语言混合文本 | 出现长段同类连续字符时难以细切 |
| **UTF-8 字节级切分** | 单字节序列（0–255） | **彻底消除 OOV**，覆盖任意文本 | 起始粒度最细，需**更多轮合并**压缩为紧凑子词 |

<div align="center">
  <img src="./images/2-3-词元序列长度与注意力计算.png" alt="token序列长度对注意力机制的影响" width="800">
  <p><em>图 3. token序列长度对注意力机制的影响</em></p>
</div>

> 注：图 3 中示意文本“AI正在改变我们的生活”实际为 11 个字符（非 10）；此外，标准缩放点积注意力应先计算 $QK^\top$ 得到 $N \times N$ 分数矩阵，经 Softmax 归一化后再乘以 $V$（即 $\text{Softmax}(QK^\top / \sqrt{d_k})V$）。

如图 3 所示，token 越碎片化（序列长度 $N$ 越大），自注意力计算复杂度按 $O(N^2)$ 激增，同时加速消耗上下文窗口。

**Step2 适配语言特征**：空格分词语言常先按正则切分词界与标点；中、日文等无空格语言则以单字或 UTF-8 字节作为初始单元以保障覆盖率。

**Step3 保留位置信息**：遍历字符并编码为 UTF-8 字节的同时，记录每个字符的起止偏移（`start`/`end`），以便后续迭代统计与位置回溯：

```python
def btp_hex_list(text):
    tokens, t = [], []
    for idx, char in enumerate(text):
        utf8_bytes = char.encode('utf-8')
        tokens.append({
            'char': char,
            'bytes': ' '.join(f"{b:02X}" for b in utf8_bytes),
            'start': idx, 'end': idx + 1,
        })
        t.extend(f"{b:02X}" for b in utf8_bytes)
    return tokens, t
```

<details>
<summary>展开查看完整可运行代码（约 25 行）</summary>

```python
def btp_hex_list(text):
    """
    UTF-8字节级预分词，返回：
        1. tokens: 每个字符的字节序列+位置信息
        2. t: 所有字节的十六进制字符串列表
    """
    tokens = []
    t = []
    for idx, char in enumerate(text):
        utf8_bytes = char.encode('utf-8')
        hex_bytes = ' '.join(f"{b:02X}" for b in utf8_bytes)
        tokens.append({
            'char': char,
            'bytes': hex_bytes, # 单个字符对应的UTF-8字节序列
            'start': idx,   # 文本信息起始位置
            'end': idx + 1   # 文本信息结束位置
        })
        t.extend([f"{b:02X}" for b in utf8_bytes])
    return tokens, t
if __name__ == "__main__":
   text = "Hi，你好🐋"
   tokens, t = btp_hex_list(text)
   for i in tokens:
       print(i)
   print(t)
```

</details>

输入
> "Hi，你好🐋"

输出字节编码结果
> ['48', '69', 'EF', 'BC', '8C', 'E4', 'BD', 'A0', 'E5', 'A5', 'BD', 'F0', '9F', '90', '8B']

### 2.3 统计并迭代更新

**Step1 算法与框架选型**：预分词完成后进入词表学习阶段，主流方案包含三种子词算法与一个端到端训练框架：

| 算法 / 框架 | 核心特点与适用场景 | 常见实现方式 | 典型 LLM / 模型 |
| :--- | :--- | :--- | :--- |
| [BPE](https://arxiv.org/pdf/1508.07909) | **简单高效**，高频子词压缩好，适合大规模语料 | 字节级 BPE、字符/码点级 BPE | **GPT 系列**（如 tiktoken）、**LLaMA 3**、RoBERTa、**DeepSeek 系列** |
| [WordPiece](https://huggingface.co/learn/llm-course/en/chapter6/6) | 控制词表大小、减少 OOV，适合 MLM 类模型 | 字符级、码点级 | BERT（原始实现）、DistilBERT |
| [Unigram LM](https://arxiv.org/abs/1804.10959) | 概率建模子词，对低频词友好，多语言适配强 | SentencePiece（Unigram 模式，支持 byte-fallback） | T5、mT5、UL2（Google 系） |
| [SentencePiece](https://arxiv.org/abs/1808.06226)（框架） | 语言无关、端到端训练，适合多语种 | **BPE 或 Unigram 的训练框架**（非新算法），支持 byte-fallback | LLaMA 1/2（SP-BPE）、Gemma（SP-BPE）、T5（SP-Unigram） |

> 注：[T5](https://ai.younglimit.com/deep-learning/nlp-pretraining/encoder-decoder-bart-and-t5/t5) 是 Google 提出的“文本到文本”预训练框架，mT5（多语言）与 UL2（混合去噪目标）为其扩展，三者均采用 SentencePiece（Unigram 模式）。

**Step2 迭代更新机制**

- **BPE**：每轮贪心合并共现频次最高的相邻 token 对并动态更新统计，直至达到目标词表规模。
- **WordPiece**：优先合并最能提升语料似然的子词对（Google 未公开完整细节，参考 [HuggingFace 原理介绍](https://huggingface.co/learn/llm-course/en/chapter6/6)），常用近似评分为：

$$
\text{score}(A,B)=\frac{P(A,B)}{P(A) \times P(B)}
$$

> 当 $\text{score} > 1$ 时说明 $A$ 与 $B$ 的共现强于独立随机出现，更值得合并。

- **Unigram**：从超大种子词表出发，将句子概率定义为所有合法切分路径概率之和，借 EM 算法迭代收缩词表：
  1. **E 步**：用前向-后向（Forward-Backward）算法汇总所有可能切分路径，计算各子词的期望使用次数；
  2. **M 步**：依据期望次数更新子词概率，最大化语料整体似然；
  3. **似然损失剪枝**：计算移除各候选 token 造成的似然损失，淘汰损失最小的底部 10%–20%（保留单字符防 OOV），循环直至目标词表大小。

- **SentencePiece（框架）**：直接以原始文本为输入，无需外部[预分词步骤](#22-预分词阶段)；内部将空格与词首边界统一编码为 `▁`，再运行 BPE 或 Unigram。

迭代期间，特殊控制词元（`<PAD>`、`<UNK>`、`<CLS>`、`<MASK>` 等）必须锁定不参与合并或剪枝，确保 ID 固定且不被拆碎。

> **核心结论**：分词器本身不具备语言理解能力，但其学习出的紧凑一致切分直接决定下游 Transformer 的训练效率；上述方案均围绕“候选更新 → 词表收敛 → 质量评估”展开，差异仅在于合并或剪枝准则。

### 2.4 输出产物并用于编码与解码

**Step1 导出核心产物**：以主流 BPE 为例，训练完成后导出两类核心文件（也可统一打包为 `tokenizer.json`）：

<div align="center">
  <img src="./images/2-4-词表与合并规则文件.png" alt="vocab、merges文件示例" width="800">
  <p><em>图 4. vocab、merges文件示例</em></p>
</div>

- **vocab 文件**：保存 token 与整数 ID 的双向映射表。
- **merges 文件（BPE 特有）**：按优先级记录全部子词合并规则，与 `vocab` 共同决定 BPE 编解码。
  - *注：WordPiece 仅需 `vocab.txt`（编码时贪心最长匹配）；Unigram LM 保存子词及其对数概率（如 SentencePiece 的 `tokenizer.model`），二者均无 `merges` 文件。*

**Step2 验证与扩表**：在验证集上重点监控三项指标——`平均/最大 token 长度`（显存与吞吐）、`关键实体碎片化`与`跨语言平衡度`。

> **扩表注意事项**：
> - **增量追加、禁止删旧**：新增领域术语时必须保持原有 ID 映射不变，切忌删除旧 token（否则破坏 Embedding 对齐与 BPE 合并链）。
> - **同步扩容与回归测试**：同步扩展模型的 Embedding 层与输出层权重并增量训练，扩表后回归测试确保旧 ID 无冲突且编解码无损。

---

## 3 常用的分词器

掌握训练流水线后，核心设计决策落在切分粒度的取舍：字符、字节、词与子词（BPE）四类分词器如何在“序列长度、词表规模与 OOV”之间权衡？

### 3.1 字符分词器

字符分词器将文本直接切分为单个字符（如英文字母 `a, b, c` 或汉字 `你, 好`）。其单语词表小、生僻词可组合表示，但序列过长且单字符语义稀疏；固定小字符表遇生僻字或 Emoji 仍会 OOV，而覆盖全 Unicode 又会使词表膨胀至 15 万以上。

**[字符分词器的代码运行](#53-附录3字符分词器)的输出分析**

输入
> hi，很好的，terrific！🐋

输出
> 编码ID: [104, 105, 65292, 24456, 22909, 30340, 65292, 116, 101, 114, 114, 105, 102, 105, 99, 65281, 128011]
>
> 压缩比率: 1.8823529411764706

### 3.2 字节分词器

字节分词器直接编码 UTF-8 底层字节，仅需 256 个基础 token（`0x00`–`0xFF`），彻底消除跨语言与 Emoji 的 OOV。现代 LLM（如 GPT-4、LLaMA、DeepSeek）通常将其作为 BPE 的底层单元（BBPE），而非单独使用。

**[BPE、字符级、字节级的分词器效果对比示例](#54-附录4bpe字符级字节级的分词器效果对比)的输出分析**

测试输入：`Hello, 🌍! 你好!`（原始 UTF-8 字节长度为 **20**）：

| 分词方式 | Token 数量 | 压缩率（byte/token） | 核心特点 |
| :--- | :---: | :---: | :--- |
| 字节级 | 20 | **1.00** | 无压缩，最稳定 |
| 字符级 | 13 | **1.54** | 利用 UTF-8 多字节字符压缩（中文/Emoji 更明显） |
| **BPE** | **11** | **1.82** | **数据驱动压缩**：学习高频子串，效果最优（最接近真实 LLM） |

字节级分词将每个 UTF-8 字节直接映射为 1 个 token（$\text{token 数量} = N$），无压缩能力，压缩比恒为 1：

$$
\text{compression\_ratio}
= \frac{\text{UTF-8 字节长度}}{\text{token 数量}}
= \frac{N}{N}
= 1
$$

### 3.3 词级分词器

词级分词器按空格或中文分词工具切出完整单词，曾是 RNN 时代的主流。单个 token 保留完整语义（如 `apple`），但形态变化（`look/looks/looked/looking` 占 4 个独立 ID）导致词表动辄数十万至上百万，且未登录词只能回退为 `<UNK>` 造成信息丢失。

**[词级分词器的代码运行](#55-附录5词级分词器)的输出分析**

输入
> It's so supercalifragilisticexpialidocious!👋👋

输出
> 基础正则分词结果：
>
> ['It', "'", 's', ' ', 'so', ' ', 'supercalifragilisticexpialidocious', '!', '👋', '👋']
>
> deepseek风格分词结果：['It', "'", 's', ' ', 'so', ' ', 'supercalifragilisticexpialidocious', '!👋👋']
>
> 词表大小： 7
>
> 编码token IDs：[3, 2, 4, 0, 5, 0, 6, 1]
>
> 压缩率： 6.375

### 3.4 BPE分词器

BPE 在<ins>字符/字节级（过细）</ins>与<ins>词级（过粗）</ins>之间取得平衡，成为 GPT、LLaMA、DeepSeek 等主流 LLM 的首选（BERT 则采用按似然增益合并的 WordPiece）。

> **核心思想**：统计相邻符号对共现频率，迭代将**最高频对**合并为新 token。

**[简易版BPE训练过程示例](#56-附录6bpe分词器简易训练)的输出分析：**

输入
> test_text = "敏捷的棕色狐狸🦊"

输出
> BPE合并: [(' ', '`</w>`'), ('t', 'h'), ('th', 'e'), ('the', '`</w>`'), ('这', '只'), ('这只', '猫'), ('这只猫', '`</w>`'), ('🐈', '`</w>`'), ('很', '可'), ('很可', '爱'), ('很可爱', '`</w>`'), ('q', 'u'), ('qu', 'i'), ('qui', 'c'), ('quic', 'k'), ('quick', '`</w>`'), ('b', 'r'), ('br', 'o'), ('bro', 'w'), ('brow', 'n')]
>
> 编码: ['敏', '捷', '的', '棕', '色', '狐', '狸', '`</w>`', '🦊', '`</w>`']

经典词边界 BPE（Sennrich et al., 2016）先通过预分词阻止跨词合并，再在词尾附加 `</w>` 结束符，作用有二：

- **区分词尾与词中子词**：如词尾 `er</w>` 与词中 `er` 的位置语义差异。
- **还原词边界**：解码时将 `</w>` 换回空格（附录 6 的简化代码已在正则预分词中保留独立空格 token，故解码时直接移除 `</w>` 即可）。

**4 种分词器核心对比**

| 分词器类型 | 粒度与序列长度 | 词表规模与 OOV | 代表模型 |
| :--- | :--- | :--- | :--- |
| 字符级 | 细 · 序列**很长** | 单语 100–5k（全 Unicode >150k）；超字符集仍有 OOV | Char-RNN |
| 字节级 | 最细（字节）· 序列**非常长** | 极小（~256–1k）；**零 OOV** | ByT5 |
| 词级 | 粗 · 序列**短** | 极大（>100k）；**OOV 严重** | Word2Vec, GloVe |
| **子词级（BPE）** | **自适应 · 长度适中** | **适中（32k–256k）**；**字节级 BPE 零 OOV**（字符级极少） | **GPT-2/4 / LLaMA 3 / DeepSeek** |

综合四类权衡可见，只有将子词 BPE 的自适应压缩与字节级基底结合，才能同时解决序列膨胀、词表爆炸与 OOV 三大瓶颈。

---

## 4 分析DeepSeek的分词器

明确子词 BPE 的优势后，现代大模型还需将经典 `</w>` 词边界 BPE 升级为兼顾多语言、代码与零 OOV 的**字节级 BPE（GPT-2 / DeepSeek 范式）**——本节剖析 DeepSeek 官方分词器的工程实现。

### 4.1 加载DeepSeek Tokenizer

安装依赖：

```bash
# 安装 transformers 与 torch 库
pip install transformers torch
```

加载 `deepseek-ai/deepseek-coder-6.7b-instruct` 分词器：

```python
from transformers import AutoTokenizer
# 使用DeepSeek Coder系列模型的分词器
MODEL_NAME = "deepseek-ai/deepseek-coder-6.7b-instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print(f"成功加载模型: {MODEL_NAME} 的分词器。")
print(f"分词器词表大小V: {len(tokenizer.get_vocab())}")
```

### 4.2 DeepSeek分词器的处理逻辑

DeepSeek 优化的字节级 BPE 对中文高频词簇与代码缩进做了精细建模，以下以中英与 Emoji 混合文本观察其编码输出：

```python
chinese_text = "注意力机制是AI的核心技术。 🚀 🚀"
# 编码
encoded_ids = tokenizer.encode(chinese_text, add_special_tokens=False)
# 解码回Token字符串 (用于观察子词)
tokens = tokenizer.convert_ids_to_tokens(encoded_ids)
print(f"\n原文: {chinese_text}")
print(f"编码: {tokens}")
print(f"IDs:{encoded_ids}")
```

`convert_ids_to_tokens` 输出看似“乱码”并非编码出错，而是 `ByteLevel` 将每个 UTF-8 字节（0–255）一对一映射为可打印字符所致（1 个汉字的 3 个字节即便合并为单个 token，也显示为 3 个映射字符）；调用 `tokenizer.decode(encoded_ids)` 即可无损还原。

**经典词边界 BPE vs 现代字节级 BPE（GPT-2 / DeepSeek）**

| 对比维度 | 经典词边界 BPE（Sennrich 2016） | 字节级 BPE（GPT-2 / DeepSeek） |
| :--- | :--- | :--- |
| 基础单元 | Unicode 字符 + `</w>` 词尾符 | **256 个原始 UTF-8 字节** |
| 词表外（OOV） | 遇罕见字符/Emoji 仍可能 OOV | **完全零 OOV**，覆盖任意字节流 |
| 空格与边界处理 | 词尾附加 `</w>`，解码时换回空格 | 正则预切分，**空格作为字节保留**（`0x20 → Ġ`） |
| 字节显示映射 | 直接使用原字符 | `ByteLevel`（`bytes_to_unicode()`）平移 68 个控制/空白字节 |

下面结合简化实现观察 DeepSeek 风格的预分词与字节级 BPE 编码特征：

**[DeepSeek的正则化处理+BPE训练示例](#57-附录7deepseek风格的tokenizer简易实现示例)的输出分析：**

输入测试样例
> 注意力机制是AI的核心技术。 🚀 🚀

输出分析
> 相同字符片段（如重复出现的空格或 `🚀`）始终映射到相同的 token ID（或 ID 序列）：`token ↔ id` 映射仅取决于内容本身，与位置无关（位置信息交由后续模型的位置编码提供）。

> **为什么附录 7 用 `latin-1`，而真实 DeepSeek 用 `ByteLevel`？**
>
> - **教学简化（`latin-1`）**：将单个 UTF-8 字节（0–255）直接一对一映射为 `U+0000–U+00FF` 单字符，避免直接按 UTF-8 解码半个多字节字符报错，代码最简。
> - **工程落地（`ByteLevel`）**：`latin-1` 含空格及大量不可打印控制符，会干扰文本格式的词表与 `merges` 规则；真实 DeepSeek 沿用 GPT-2 的 `bytes_to_unicode()`，将这 68 个空白/控制字节平移至 `U+0100–U+0143` 可打印区，兼顾完全可逆与零控制符干扰。

### 4.3 快速体验DeepSeek分词器

<div align="center">
  <img src="./images/2-5-DeepSeek分词器可视化.png" alt="DeepSeek分词器" width="800">
  <p><em>图 5. DeepSeek分词器</em></p>
</div>

输入文本：`你好 , hello,  world !  🌏 !`。

> 在 [DeepSeek 的分词器](https://tiktokenizer.vercel.app/?model=deepseek-ai%2FDeepSeek-R1) 可视化结果中，三处不同位置单独切分出的空格均映射到 ID `223`，再次印证 `token ↔ id` 映射与位置无关。

---

## 5 附录（代码实验部分）

前文涉及的语料脱敏、编码底层、四类分词粒度对比与字节级 BPE 实现，均可通过下方 7 组渐进式代码实验复现（正文展示核心片段，折叠区为完整可运行脚本）。

<a id="51-附录1数据脱敏处理示例"></a>

### 5.1 附录1：数据脱敏处理示例

本示例结合正则规则与命名实体识别（Named Entity Recognition，NER），采用“**高确定性正则优先 + NER 语义兜底**”的分层流水线实现文本脱敏（核心编排与高确定性规则如下）：

```python
class DesensitizationPipeline:
    """按顺序串联正则替换与 NER 脱敏步骤"""
    def __init__(self):
        self.steps: List[Callable[[str], str]] = []

    def add_step(self, func: Callable[[str], str]):
        self.steps.append(func)

    def run(self, text: str) -> str:
        for step in self.steps:
            text = step(text)
        return text

# 高确定性规则优先：先替换手机号与邮箱，再交由 NER 识别姓名与地址
def mask_phone(text: str) -> str:
    return re.sub(r'1[3-9]\d{9}', '[PHONE]', text)

def mask_email(text: str) -> str:
    return re.sub(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', '[EMAIL]', text)
```

<details>
<summary>展开查看完整可运行代码（约 171 行，含 BIOES 实体区间合并、流水线编排与测试入口）</summary>

```python
import re
from typing import List, Callable
from transformers import pipeline


# 1. 深度学习模型初始化
# 初始化命名实体识别（NER）流水线
# 注：ckiplab/bert-base-chinese-ner 采用 BIOES 标签体系（B-/I-/E-/S-），
# 如 PERSON（人名）、GPE/LOC/FAC（地名/地理实体），因此设 aggregation_strategy="none" 自行合并 BIOES 区间
ner_pipeline = pipeline(
    "ner",
    model="ckiplab/bert-base-chinese-ner",
    aggregation_strategy="none"
)

def ner_mask(text: str) -> str:
    """
    利用深度学习模型进行语义级别的脱敏（人名与地名）
    """
    entities = ner_pipeline(text)
    spans = []

    # 解析 BIOES 标签并还原完整实体区间
    cur_type, cur_start, cur_end = None, None, None
    def flush_entity():
        nonlocal cur_type, cur_start, cur_end
        if cur_type == "PERSON":
            spans.append((cur_start, cur_end, "[NAME]"))
        elif cur_type in {"GPE", "LOC", "FAC"}:
            spans.append((cur_start, cur_end, "[PLACE]"))
        cur_type, cur_start, cur_end = None, None, None

    for ent in entities:
        raw_label = ent["entity"]
        start, end = ent["start"], ent["end"]
        if "-" not in raw_label:
            flush_entity()
            continue
        prefix, ent_type = raw_label.split("-", 1)
        if prefix == "S":
            flush_entity()
            cur_type, cur_start, cur_end = ent_type, start, end
            flush_entity()
        elif prefix == "B":
            flush_entity()
            cur_type, cur_start, cur_end = ent_type, start, end
        elif prefix == "I" and cur_type == ent_type:
            cur_end = end
        elif prefix == "E" and cur_type == ent_type:
            cur_end = end
            flush_entity()
        else:
            flush_entity()
    flush_entity()

    # 排序逻辑：按起始位置升序；如果起始位置相同，按长度降序（优先处理长实体）
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    # 解决冲突：去除重叠或包含关系的实体区间
    filtered_spans = []
    last_end = -1
    for start, end, tag in spans:
        if start >= last_end:  # 只有当当前实体起始位置在上一实体结束之后，才保留
            filtered_spans.append((start, end, tag))
            last_end = end

    # 根据过滤后的区间重建文本
    result = []
    last_idx = 0
    for start, end, tag in filtered_spans:
        result.append(text[last_idx:start]) # 拼接非敏感部分
        result.append(tag)                  # 拼接占位符
        last_idx = end
    result.append(text[last_idx:])          # 拼接剩余文本

    return "".join(result)


# 2. 脱敏流水线架构设计
class DesensitizationPipeline:
    """
    脱敏任务管理器：允许按顺序添加多个处理步骤
    """
    def __init__(self):
        self.steps: List[Callable[[str], str]] = []

    def add_step(self, func: Callable[[str], str]):
        """添加处理环节（如正则替换、NER替换等）"""
        self.steps.append(func)

    def run(self, text: str) -> str:
        """按顺序执行所有脱敏步骤"""
        for step in self.steps:
            text = step(text)
        return text

# 3. 具体处理步骤实现
def normalize_text(text: str) -> str:
    """文本预处理：去除首尾空格"""
    return text.strip()

# 高确定性规则（强特征：手机号、邮箱）
def mask_phone(text: str) -> str:
    """正则匹配 11 位中国手机号"""
    return re.sub(r'1[3-9]\d{9}', '[PHONE]', text)

def mask_email(text: str) -> str:
    """正则匹配常见邮箱格式"""
    return re.sub(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', '[EMAIL]', text)

# 中确定性规则（基于关键词上下文）
def mask_address(text: str) -> str:
    """通过“居住于”等关键词引导的地址匹配（兼容 NER 已替换的 [PLACE] 并合并残余地址）"""
    return re.sub(
        r'(居住于|现居住于|现居于|地址)(?:\[PLACE\]|[\u4e00-\u9fa5A-Za-z0-9])+',
        r'\1[PLACE]',
        text
    )

# 低确定性规则（基于语法结构的简单兜底）
def mask_name(text: str) -> str:
    """
    兜底策略：匹配出现在句首或标点后的“某某某的”结构
    注：容易误伤，通常放在 NER 步骤之后作为补充
    """
    return re.sub(
        r'(?:(?<=^)|(?<=[，。！？]))([\u4e00-\u9fa5]{2,3})(的)',
        r'[NAME]\2',
        text
    )

def clean_punctuation(text: str) -> str:
    """后处理环节：可根据需求规范化标点符号"""
    return text


# 4. 构建与测试
def build_pipeline():
    """
    组装流水线：建议遵循“预处理 -> 高准确率正则 -> AI识别 -> 低准确率正则兜底”的顺序
    """
    p = DesensitizationPipeline()

    # 基础清理
    p.add_step(normalize_text)

    # 静态规则（手机、邮箱这类模式固定的最先处理，防止被NER误切）
    p.add_step(mask_phone)
    p.add_step(mask_email)

    # AI语义识别（主力：处理复杂的人名、地名）
    p.add_step(ner_mask)

    # 动态规则兜底（针对模型可能漏掉的特定话术）
    p.add_step(mask_address)
    p.add_step(mask_name)

    # 收尾处理
    p.add_step(clean_punctuation)

    return p

if __name__ == "__main__":
    # 测试用例：包含人名、邮箱、电话、地名及详细地址
    test_text = "小明的邮箱是test111@gmail.com，电话是13312311111，现在居住于重庆两江新区的xxx小区。"

    ds_pipeline = build_pipeline()

    print("--- 脱敏系统测试 ---")
    print("处理前:", test_text)
    print("处理后:", ds_pipeline.run(test_text))
```

</details>

[数据脱敏处理完整代码](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter2/de_identified_data_processing.py)

<a id="52-附录2基于unicode的划分策略"></a>

### 5.2 附录2：基于Unicode的划分策略

核心逻辑是一次线性扫描：结合汉字码点区间、`isdigit()`/`isalpha()` 与 `unicodedata.category` 将字符归入 `CJK / DIGIT / ALPHA / PUNCT / OTHER` 五类，相邻同类合并，遇类别切换即切出新片段：

```python
def segment_by_unicode_category(text: str):
    if not text:
        return []
    segments, buffer = [], [text[0]]
    prev_type = get_char_category(text[0])

    for ch in text[1:]:
        curr_type = get_char_category(ch)
        if curr_type == prev_type:
            buffer.append(ch)
        else:
            segments.append("".join(buffer))
            buffer, prev_type = [ch], curr_type

    segments.append("".join(buffer))
    return segments
```

<details>
<summary>展开查看完整可运行代码（约 63 行，含 Unicode 类别判定与测试示例）</summary>

```python
import unicodedata

def get_char_category(ch: str) -> str:
    # 获取Unicode标准定义的分类（如'Lu'代表大写字母,'Po'代表其它标点）
    cat = unicodedata.category(ch)

    # 判定是否为中文字符（常用基本汉字区间）
    if '\u4e00' <= ch <= '\u9fff':
        return "CJK"
    
    # 判定是否为数字
    if ch.isdigit():
        return "DIGIT"
    
    # 判定是否为英文字母（或其他语言的字母）
    if ch.isalpha():
        return "ALPHA"

    # 判定是否为标点符号（Unicode 分类以 'P' 开头的均为标点）
    if cat.startswith("P"):
        return "PUNCT"

    # 其余字符（如 Emoji、空格、控制符等）统一归为 OTHER
    return "OTHER"


def segment_by_unicode_category(text: str):
    if not text:
        return []
    segments = []
    # 初始化缓冲区，放入第一个字符
    buffer = [text[0]]
    # 获取第一个字符的类别作为初始参考标准
    prev_type = get_char_category(text[0])

    # 第一阶段：线性扫描文本，按类别切分
    for ch in text[1:]:
        curr_type = get_char_category(ch)

        # 如果当前字符类别与前一个字符相同，则存入缓冲区合并
        if curr_type == prev_type:
            buffer.append(ch)
        else:
            # 类别发生变化，将缓冲区内容作为一个片段存入结果列表
            segments.append(("".join(buffer), prev_type))
            # 重置缓冲区，开始记录新类别的字符
            buffer = [ch]
            prev_type = curr_type

    # 处理最后一个留在缓冲区里的片段
    segments.append(("".join(buffer), prev_type))

    # 第二阶段：提取分段后的字符串内容
    tokens = [seg for seg, _ in segments]
    return tokens

# 测试运行
if __name__ == "__main__":
    # 测试字符串包含：英文、Emoji、中文标点、中文、数字、英文标点
    s = "Hello👋👋，Datawhale成立于2018年！！！"
    result = segment_by_unicode_category(s)
    print("原始文本:", s)
    print("分段结果:", result)
```

</details>

<a id="53-附录3字符分词器"></a>

### 5.3 附录3：字符分词器

字符分词器直接利用 `ord()` 与 `chr()` 在字符和 Unicode 码点之间无损互转，无需维护额外词表；压缩率统一按 `原始 UTF-8 字节数 / token 数量` 计算：

```python
class CharacterTokenizer:
    def encode(self, text):
        """将字符串编码为 Unicode 码点列表"""
        return [ord(ch) for ch in text]

    def decode(self, indices):
        """将码点列表还原为字符串"""
        return ''.join(chr(i) for i in indices)

# 压缩率（byte / token）
compression_ratio = len(text.encode('utf-8')) / len(indices)
```

<details>
<summary>展开查看完整可运行代码（约 45 行，含可逆校验、最小 ID 空间与压缩率计算）</summary>

```python
# 字符Tokenizer
class CharacterTokenizer:
    def __init__(self):
        pass  # 不需要额外参数，直接用ord、chr

    def encode(self, text):
        """
        将字符串编码为字符索引列表（Unicode code points）
        """
        return [ord(ch) for ch in text]

    def decode(self, indices):
        """
        将索引列表解码为字符串
        """
        return ''.join([chr(i) for i in indices])

# 测试代码
if __name__ == "__main__":
    tokenizer = CharacterTokenizer()
    string = "hi，很好的，terrific！🐋"  # 测试字符串

    # 编码
    indices = tokenizer.encode(string)
    print("编码ID:", indices)

    # 解码
    reconstructed_string = tokenizer.decode(indices)
    print("解码:", reconstructed_string)

    # 验证是否可逆
    assert string == reconstructed_string, "字符编码、解码不一致!"

    # 覆盖当前样本所需的最小 ID 空间（最大 Unicode code point + 1；完整 Unicode 码点上限为 1,114,112）
    min_id_space = max(indices) + 1
    print("覆盖当前样本所需的最小ID空间:", min_id_space)

    # 压缩率计算（与后文统一：byte / token）
    def get_compression_ratio(text, indices):
        # 压缩率 = 原字符串 UTF-8 字节数 / token 数量
        original_bytes = len(text.encode('utf-8'))
        return original_bytes / len(indices) if len(indices) > 0 else 1

    compression_ratio = get_compression_ratio(string, indices)
    print("压缩比率:", compression_ratio)
```

</details>

<a id="54-附录4bpe字符级字节级的分词器效果对比"></a>

### 5.4 附录4：BPE、字符级、字节级的分词器效果对比

对比实验中，字节级与字符级均为静态编码，而 BPE 在 256 个基础字节之上通过“**统计相邻对频次 + 定向合并**”两步核心操作实现数据驱动压缩：

```python
# BPE 核心两步：统计相邻 token 对频次 + 将目标 pair 合并为新 token
def get_stats(self, tokens):
    pairs = Counter()
    for i in range(len(tokens) - 1):
        pairs[(tokens[i], tokens[i + 1])] += 1
    return pairs

def merge_tokens(self, tokens, pair, new_token):
    i, new_tokens = 0, []
    while i < len(tokens):
        if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
            new_tokens.append(new_token)
            i += 2
        else:
            new_tokens.append(tokens[i])
            i += 1
    return new_tokens
```

<details>
<summary>展开查看完整可运行代码（约 155 行，含 ByteTokenizer / CharTokenizer / BPETokenizer 与压缩率对比测试）</summary>

```python
# 字节级Tokenizer
from collections import Counter
class ByteTokenizer:
    def __init__(self):
        self.vocab_size = 256

    def encode(self, text: str):
        return list(text.encode("utf-8"))

    def decode(self, indices):
        return bytes(indices).decode("utf-8")

# 字符级Tokenizer
class CharTokenizer:
    def __init__(self):
        self.vocab = {}
        self.inverse_vocab = {}

    def encode(self, text: str):
        tokens = []
        for ch in text:
            if ch not in self.vocab:
                idx = len(self.vocab)
                self.vocab[ch] = idx
                self.inverse_vocab[idx] = ch
            tokens.append(self.vocab[ch])
        return tokens

    def decode(self, indices):
        return "".join(self.inverse_vocab[i] for i in indices)

# 计算压缩率（byte/token）
def get_compression_ratio(text: str, token_len: int):
    input_byte_len = len(text.encode("utf-8"))
    return input_byte_len / token_len if token_len > 0 else 1


# 简易 BPE Tokenizer
class BPETokenizer:
    def __init__(self, num_merges):
        self.num_merges = num_merges
        self.merges = {}  # {(a,b): new_token_id}
        self.vocab_size = 256  # 从byte开始

    def get_stats(self, tokens):
        pairs = Counter()
        for i in range(len(tokens) - 1):
            pairs[(tokens[i], tokens[i+1])] += 1
        return pairs

    def merge_tokens(self, tokens, pair, new_token):
        i = 0
        new_tokens = []
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == pair:
                new_tokens.append(new_token)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        return new_tokens

    def train(self, text: str):
        tokens = list(text.encode("utf-8"))

        for _ in range(self.num_merges):
            pairs = self.get_stats(tokens)
            if not pairs:
                break

            best_pair = max(pairs, key=pairs.get)
            new_token = self.vocab_size
            self.vocab_size += 1

            self.merges[best_pair] = new_token
            tokens = self.merge_tokens(tokens, best_pair, new_token)

    def encode(self, text: str):
        tokens = list(text.encode("utf-8"))

        # 按训练好的 merges 顺序应用
        for pair, new_token in self.merges.items():
            tokens = self.merge_tokens(tokens, pair, new_token)

        return tokens

    def decode(self, tokens):
        # 需要反向展开merges（递归）
        reverse_merges = {v: k for k, v in self.merges.items()}

        def expand(token):
            if token < 256:
                return [token]
            else:
                left, right = reverse_merges[token]
                return expand(left) + expand(right)

        byte_seq = []
        for t in tokens:
            byte_seq.extend(expand(t))

        return bytes(byte_seq).decode("utf-8")

if __name__ == "__main__":

    print("=== UTF-8测试 ===")
    assert bytes("a", encoding="utf-8") == b"a"
    assert bytes("🌍", encoding="utf-8") == b"\xf0\x9f\x8c\x8d"
    print("测试通过\n")

    text = "Hello, 🌍! 你好!"
    print("原始字符串：", text)
    print("原始字节长度：", len(text.encode("utf-8")))

    # 字节级
    byte_tokenizer = ByteTokenizer()
    byte_tokens = byte_tokenizer.encode(text)
    byte_ratio = get_compression_ratio(text, len(byte_tokens))

    # 字符级
    char_tokenizer = CharTokenizer()
    char_tokens = char_tokenizer.encode(text)
    char_ratio = get_compression_ratio(text, len(char_tokens))

    # BPE
    train_text = """
    Hello world! Hello world!
    Machine learning is fun.
    你好 世界 你好 世界
    """

    bpe_tokenizer = BPETokenizer(num_merges=20)
    bpe_tokenizer.train(train_text)

    bpe_tokens = bpe_tokenizer.encode(text)
    bpe_ratio = get_compression_ratio(text, len(bpe_tokens))

    # 对比输出
    print("\n=== 对比总结 ===")
    print(f"字节级 token数: {len(byte_tokens)}")
    print(f"字符级 token数: {len(char_tokens)}")
    print(f"BPE token数: {len(bpe_tokens)}")

    print("\n=== 压缩率(byte/token) ===")
    print(f"字节级: {byte_ratio:.2f}")
    print(f"字符级: {char_ratio:.2f}")
    print(f"BPE: {bpe_ratio:.2f}")

    print("\n=== 结论 ===")
    print("1️⃣ 字节级：无压缩，最稳定")
    print("2️⃣ 字符级：用UTF-8字符压缩（中文/emoji更明显）")
    print("3️⃣ BPE：通过学习高频子串，实现真正“数据驱动压缩”")

    if bpe_ratio > char_ratio:
        print("\n由此可得，BPE压缩效果最好（最接近真实LLM tokenizer）")
```

</details>

[BPE、字符级、字节级的分词器效果对比](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter2/BPE_character_byte_level_word_segmentation_Comparison.py)

<a id="55-附录5词级分词器"></a>

### 5.5 附录5：词级分词器

词级分词器使用 `regex` 的 Unicode 类别正则切出完整词块，并维护 `word2id` / `id2word` 双向词表；遇到词表外片段时统一回退为 `-1`（解码显示 `<UNK>`）：

```python
# DeepSeek 风格预分词正则（简化版）：依次匹配字母/汉字、数字、标点/Emoji、空白
TOKENIZER_REGEX = r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+"

class WordTokenizer:
    def __init__(self, pattern=r"\w+|."):
        self.pattern = pattern
        self.word2id, self.id2word = {}, {}

    def encode(self, text):
        segments = regex.findall(self.pattern, text)
        return [self.word2id.get(seg, -1) for seg in segments], segments

    def decode(self, ids):
        return "".join(self.id2word.get(i, "<UNK>") for i in ids)
```

<details>
<summary>展开查看完整可运行代码（约 87 行，含词表构建、双正则对比与压缩率测试）</summary>

```python
import regex

# deepseek tokenizer中使用的经典正则表达式（简化版）
TOKENIZER_REGEX =  r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+"

# 压缩率计算
def get_compression_ratio(text: str, segments):
    byte_len = len(text.encode("utf-8"))
    token_count = len(segments)
    return byte_len / token_count if token_count > 0 else 1


# Word-level Tokenizer实现
class WordTokenizer:
    def __init__(self, pattern=r"\w+|."):
        """
        pattern: 正则表达式（默认基础版：把连续字母数字合成一个词）
        """
        self.pattern = pattern
        self.word2id = {}
        self.id2word = {}

    def build_vocab(self, texts):
        """
        根据训练文本列表建立词表
        """
        vocab = set()
        for text in texts:
            segments = regex.findall(self.pattern, text)
            vocab.update(segments)

        vocab = sorted(vocab)
        self.word2id = {w: i for i, w in enumerate(vocab)}
        self.id2word = {i: w for w, i in self.word2id.items()}

    def encode(self, text):
        """
        文本 → 字符串片段 → token id列表
        未登录词 UNK = -1
        """
        segments = regex.findall(self.pattern, text)
        return [self.word2id.get(seg, -1) for seg in segments], segments

    def decode(self, ids):
        """
        token ID → 原始片段 → 拼成字符串
        """
        return "".join(self.id2word.get(i, "<UNK>") for i in ids)

# 测试
if __name__ == "__main__":

    string = "It's so supercalifragilisticexpialidocious!👋👋"
    print("原始字符串：", string)

    # 使用基础正则分词（基于空格和标点切分）
    basic_segments = regex.findall(r"\w+|.", string)
    print("基础正则分词结果：")
    print(basic_segments)

    # 使用deepseek风格正则
    segments = regex.findall(TOKENIZER_REGEX, string)
    print(f"deepseek风格分词结果：{segments}")

    # 构建词表
    tokenizer = WordTokenizer(pattern=TOKENIZER_REGEX)
    tokenizer.build_vocab([string])

    print("词表大小：", len(tokenizer.word2id))

    # 编码
    ids, segs = tokenizer.encode(string)
    print(f"编码token IDs：{ids}")

    # 字节序列
    byte_tokens = [b for b in string.encode("utf-8")]
    print(f"UTF-8字节序列：{byte_tokens}")

    print(f"编码segments：{segs}")

    # 解码
    decoded = tokenizer.decode(ids)
    print("解码结果：", decoded)

    # 压缩率
    ratio = get_compression_ratio(string, segs)
    print("压缩率：", ratio)
```

</details>

<a id="56-附录6bpe分词器简易训练"></a>

### 5.6 附录6：BPE分词器简易训练

本示例先按正则预分词并用字素簇（`\X`）保护复合 Emoji，在词尾附加 `</w>` 后，每轮按词频加权统计相邻符号对并贪心合并最高频对：

```python
# 1. 预分词并用字素簇（\X）保持 Emoji 完整，词尾附加 </w>
DEEPSEEK_REGEX = r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+"
split_graphemes = lambda token: tuple(regex.findall(r'\X', token))

# 2. 核心训练循环：每轮统计相邻符号对频次，将最高频对写入 merges
for _ in range(num_merges):
    pairs = Counter()
    for word, freq in vocab.items():
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += freq
    if not pairs:
        break
    best_pair = max(pairs, key=pairs.get)
    merges.append(best_pair)
    # 随后遍历 vocab，将所有命中的 best_pair 合并为 word[i] + word[i+1]
```

<details>
<summary>展开查看完整可运行代码（约 98 行，含 train_bpe 与 BPETokenizer 编解码实现）</summary>

```python
import regex
from collections import Counter

# DeepSeek风格正则
DEEPSEEK_REGEX = r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+"

# 使用grapheme cluster保持emoji不被拆分
def split_graphemes(token):
    return tuple(regex.findall(r'\X', token))

# BPE训练函数
def train_bpe(texts, num_merges=50):
    """
    texts: 文本列表（用于训练BPE）
    num_merges: BPE 迭代合并的次数
    """
    # 1.构建初始vocab（字符级+</w>结束符）
    vocab = Counter()
    for text in texts:
        tokens = regex.findall(DEEPSEEK_REGEX, text)
        for token in tokens:
            chars = split_graphemes(token) + ('</w>',)
            vocab[chars] += 1
    merges = []
    for _ in range(num_merges):
        # 统计相邻pair出现次数
        pairs = Counter()
        for word, freq in vocab.items():
            for i in range(len(word)-1):
                pairs[(word[i], word[i+1])] += freq
        if not pairs:
            break

        # 找到最常见pair
        best_pair = max(pairs, key=pairs.get)
        merges.append(best_pair)

        # 合并所有vocab中的该pair
        new_vocab = {}
        for word, freq in vocab.items():
            w = []
            i = 0
            while i < len(word):
                if i < len(word)-1 and (word[i], word[i+1]) == best_pair:
                    w.append(word[i]+word[i+1])
                    i += 2
                else:
                    w.append(word[i])
                    i += 1
            new_vocab[tuple(w)] = freq
        vocab = new_vocab
    return merges, vocab

# BPE Tokenizer类
class BPETokenizer:
    def __init__(self, merges):
        self.merges = merges

    def encode_word(self, token):
        # 初始分成字符+</w>
        word = list(split_graphemes(token)) + ['</w>']
        # 按merge顺序依次合并
        for pair in self.merges:
            i = 0
            new_word = []
            while i < len(word):
                if i < len(word)-1 and (word[i], word[i+1]) == pair:
                    new_word.append(word[i]+word[i+1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        return word

    def encode(self, text):
        tokens = regex.findall(DEEPSEEK_REGEX, text)
        bpe_tokens = []
        for t in tokens:
            bpe_tokens.extend(self.encode_word(t))
        return bpe_tokens

    def decode(self, tokens):
        # 拼接tokens并去掉结尾</w>
        text = ''.join(tokens).replace('</w>', '')
        return text

# 测试
if __name__ == "__main__":
    train_texts = ["这只猫🐈很可爱", "the quick brown fox jumps over the lazy 🐕‍🦺"]
    merges, vocab = train_bpe(train_texts, num_merges=20)
    print("BPE合并:", merges)
    tokenizer = BPETokenizer(merges)
    test_text = "敏捷的棕色狐狸🦊"
    encoded = tokenizer.encode(test_text)
    print("编码:", encoded)
    decoded = tokenizer.decode(encoded)
    print("解码:", decoded)
```

</details>

<a id="57-附录7deepseek风格的tokenizer简易实现示例"></a>

### 5.7 附录7：DeepSeek风格的Tokenizer简易实现示例

本示例完整实现了“正则预分词 + 字节级 BPE 训练 + 特殊 token + JSON/Base64 持久化”流程，核心逻辑可拆解为两步：

**① 正则预分词与 UTF-8 字节编码**：按 DeepSeek 风格正则切出语义块（防止跨块合并），再将每块转为 UTF-8 字节并通过 `latin1` 映射为单字符 token 序列：

```python
DEEPSEEK_REGEX = r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+"

def bytes2tokens(b: bytes):
    # 每个字节 (0–255) 经 latin1 一对一映射为单字符，便于按字符串合并
    return [bytes([x]).decode("latin1") for x in b]

def build_corpus(texts):
    corpus = []
    for text in texts:
        for chunk in re.findall(DEEPSEEK_REGEX, text):
            corpus.append(bytes2tokens(chunk.encode("utf-8")))
    return corpus
```

**② 特殊词表初始化与按序合并编码**：初始词表由 4 个特殊控制 token 与 256 个基础字节组成；编码时按 `self.merges` 的训练顺序逐轮合并，对未登录片段拆回基础字节兜底：

```python
# 初始词表 = 特殊控制 token + 256 基础字节，其余名额由高频 pair 合并填充
special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
base_tokens = [bytes([i]).decode("latin1") for i in range(256)]

def encode_chunk(self, chunk: str) -> List[str]:
    tokens = bytes2tokens(chunk.encode("utf-8"))
    for pair in self.merges:                    # 按训练得到的合并优先级依次应用
        tokens = merge_pair(tokens, pair)
    out = []
    for t in tokens:
        if t in self.token2id:
            out.append(t)
        else:                                   # OOV 拆回单字节保底
            out.extend(ch if ch in self.token2id else self.unk_token for ch in t)
    return out
```

<details>
<summary>展开查看完整可运行代码（约 269 行，含 BPE 训练、编解码与 Base64 持久化）</summary>

```python
"""
DeepSeek-V3 Tokenizer简易实现示例
（核心包含：字节级BPE+DeepSeek风格正则预分词）
"""
import regex as re
from collections import Counter
from typing import List, Tuple, Dict, Iterable
import json
import base64


# 配置：DeepSeek 正则模式（预分词）
# \p{L}+   连续字母（中文、英文、所有 Unicode 字母）
# \p{N}+   连续数字
# [^\p{L}\p{N}\s]+  非字母数字空白的字符（如标点、emoji）
# \s+      连续空白符
DEEPSEEK_REGEX = r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+"


# 基础函数：预分词与字节处理
def pretokenize(text:str):
    """按DeepSeek风格的正则进行预分词"""
    return re.findall(DEEPSEEK_REGEX, text)

def bytes2tokens(b:bytes):
    """
    将UTF-8字节序列转为latin1可表示的token列表。
    每个字节0–255都能被latin1直接映射到字符。
    """
    return [bytes([x]).decode('latin1') for x in b]

def tokens2bytes(tokens):
    """将latin1 token列表重新转回原始bytes"""
    return b''.join([t.encode('latin1') for t in tokens])


# BPE训练相关
def build_corpus(texts):
    """
    构建byte-level语料。
    步骤：预分词 → UTF-8编码 → 分解为单字节 → 作为初始token序列。
    """
    corpus = []
    for text in texts:
        for chunk in pretokenize(text):
            corpus.append(bytes2tokens(chunk.encode('utf-8')))
    return corpus

def pair_freq(corpus: List[List[str]]):
    """统计所有token序列中相邻token pair的出现频率"""
    pairs = Counter()
    for word in corpus:
        for i in range(len(word)-1):
            pairs[(word[i], word[i+1])] += 1
    return pairs

def merge_pair(word: List[str], pair: Tuple[str,str]):
    """将指定的token pair合并成一个token"""
    a, b = pair
    merged = []
    i = 0
    while i < len(word):
        if i < len(word)-1 and word[i]==a and word[i+1]==b:
            merged.append(a+b)   # 合并为一个新token
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return merged

def train_bpe(texts: Iterable[str], vocab_size: int=5000, num_merges: int=None) -> Tuple[List[Tuple[str,str]], List[str]]:
    """
    训练字节级BPE
    """
    corpus = build_corpus(texts)
    special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
    base_tokens = [bytes([i]).decode('latin1') for i in range(256)]
    merges: List[Tuple[str,str]] = []
    merged_set = set()
    cur_vocab_size = len(special_tokens) + len(base_tokens)  # 4 + 256 = 260

    # 若未指定合并次数，则由target vocab来决定
    merge_steps = num_merges if num_merges is not None else max(0, vocab_size - cur_vocab_size)

    for _ in range(merge_steps):
        pfreq = pair_freq(corpus)
        if not pfreq:
            break

        # 找到出现频率最高的pair
        best_pair, _ = pfreq.most_common(1)[0]

        if cur_vocab_size + 1 > vocab_size:
            break

        merges.append(best_pair)

        # 对整个语料进行合并替换
        corpus = [merge_pair(word, best_pair) for word in corpus]

        # 将新token记入词表
        merged_set.add(best_pair[0]+best_pair[1])
        cur_vocab_size += 1

    # vocab = 特殊token + 256 byte token + BPE合并的新token
    vocab_tokens = special_tokens + base_tokens + sorted(merged_set)

    return merges, vocab_tokens



# Tokenizer类
class DeepSeekV3Tokenizer:
    def __init__(self, merges: List[Tuple[str,str]], vocab_tokens: List[str]):
        self.merges = merges
        self.vocab_tokens = vocab_tokens

        # token ↔ id映射
        self.token2id = {tok:i for i, tok in enumerate(vocab_tokens)}
        self.id2token = {i:tok for tok,i in self.token2id.items()}

        # merges pair → 排序index
        self.ranks = {pair:i for i,pair in enumerate(merges)}

        # 特殊token
        self.pad_token = "<pad>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.unk_token = "<unk>"

    def encode_chunk(self, chunk: str) -> List[str]:
        """
        对一个预分词做BPE编码：
        - 转字节token
        - 逐步应用merges
        - 处理OOV：未知token拆回字节或标记为<unk>
        """
        tokens = bytes2tokens(chunk.encode('utf-8'))

        # 应用BPE合并规则
        for pair in self.merges:
            tokens = merge_pair(tokens, pair)

        # OOV token拆回字节
        out = []
        for t in tokens:
            if t in self.token2id:
                out.append(t)
            else:
                # 拆分成字节token，如果字节token也不在词表 → <unk>
                out.extend([ch if ch in self.token2id else self.unk_token for ch in t])
        return out

    def encode(self, text: str, add_bos=False, add_eos=False, print_chunks=False):
        """
        编码完整文本：
        - 先预分词
        - 再逐chunk编码
        - 可选打印中间过程
        """
        ids = []

        if add_bos:
            ids.append(self.token2id[self.bos_token])
            if print_chunks: print(f"[Special] <bos> -> {self.token2id[self.bos_token]}")

        for chunk in pretokenize(text):
            toks = self.encode_chunk(chunk)
            chunk_ids = [self.token2id.get(t, self.token2id[self.unk_token]) for t in toks]

            if print_chunks:
                readable = []
                for t in toks:
                    try:
                        # 尝试恢复utf-8
                        r = tokens2bytes([t]).decode('utf-8', errors='ignore')
                        readable.append(r if r else t.encode('latin1').hex())
                    except Exception:
                        readable.append(t.encode('latin1').hex())

                print(f"[Chunk] \"{chunk}\" -> {readable} -> IDs: {chunk_ids}")

            ids.extend(chunk_ids)

        if add_eos:
            ids.append(self.token2id[self.eos_token])
            if print_chunks: print(f"[Special] <eos> -> {self.token2id[self.eos_token]}")
        return ids

    def decode(self, ids: Iterable[int]):
        """
        将ID序列还原为utf-8文本：
        """
        byte_seq = bytearray()
        for i in ids:
            tok = self.id2token.get(i, self.unk_token)
            if tok in {self.pad_token, self.bos_token, self.eos_token}:
                continue
            byte_seq.extend(tokens2bytes(list(tok)))
        return byte_seq.decode('utf-8', errors='replace')

    def save(self, vocab_path: str, merges_path: str):

        # 保存vocab（token2id）
        with open(vocab_path, 'w', encoding='utf-8') as f:
            json.dump(self.token2id, f, ensure_ascii=False, indent=2)

        # 保存merges：每个token用base64
        merges_b64 = []
        for a, b in self.merges:
            a_bytes = a.encode('latin1')
            b_bytes = b.encode('latin1')
            merges_b64.append((
                base64.b64encode(a_bytes).decode('ascii'),
                base64.b64encode(b_bytes).decode('ascii')
            ))

        with open(merges_path, 'w', encoding='utf-8') as f:
            json.dump(merges_b64, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, vocab_path: str, merges_path: str):

        # 加载vocab
        with open(vocab_path, 'r', encoding='utf-8') as f:
            token2id = json.load(f)
        vocab_tokens = [None] * (max(token2id.values()) + 1)
        for tok, idx in token2id.items():
            vocab_tokens[idx] = tok

        # 加载merges（base64 → bytes → latin1）
        with open(merges_path, 'r', encoding='utf-8') as f:
            merges_b64 = json.load(f)

        merges = []
        for a_b64, b_b64 in merges_b64:
            a = base64.b64decode(a_b64).decode('latin1')
            b = base64.b64decode(b_b64).decode('latin1')
            merges.append((a, b))
        return cls(merges, vocab_tokens)


# 提供训练函数
def train_tokenizer(texts, vocab_size=5000, num_merges=None):
    merges, vocab_tokens = train_bpe(texts, vocab_size=vocab_size, num_merges=num_merges)
    return DeepSeekV3Tokenizer(merges, vocab_tokens)

# 示例
if __name__ == "__main__":
    texts = [
        "Transformer是AI的核心技术。",
        "DeepSeek分词器支持中文、英文、emoji等多语言。",
        "Hello, 世界! 🌍🚀",
    ]

    print("训练 Tokenizer (vocab_size=1024)")
    tokenizer = train_tokenizer(texts, vocab_size=1024)
    print(f"完成训练，词表大小: {len(tokenizer.vocab_tokens)}")
    print("-"*50)

    txt = "注意力机制是AI的核心技术。 🚀 🚀"
    print(f"编码文本: {txt}")
    ids = tokenizer.encode(txt, add_bos=True, add_eos=True, print_chunks=True)

    print("-"*50)
    print("Token ID:", ids)
    decoded = tokenizer.decode(ids)
    print("解码结果:", decoded)
    print("是否可逆:", decoded == txt)
```

</details>

## 6 总结与测试题

### 6.1 课程总结

回到本章主线——「**文本如何变成模型可计算的整数 ID？**」，全章脉络可收束为四个递进环节：

1. **编码底层（Unicode / UTF-8）**：Unicode 为全球字符分配统一码点，UTF-8 以变长字节兼顾 ASCII 紧凑性与多语言覆盖，是现代字节级分词的基石。
2. **四类分词粒度权衡（字 / 词 / 字节 / 子词）**：字符/字节过细导致序列膨胀与 $O(N^2)$ 注意力开销激增，词级过粗引发词表爆炸与严重 OOV，子词级在序列长度、词表规模与泛化能力间取得平衡。
3. **BPE 核心算法（预分词 + 统计合并 + 特殊词元）**：通过预分词阻断跨类合并、按共现频次迭代贪心合并高频对、锁定特殊控制词元并导出 `vocab` 与 `merges`；WordPiece 与 Unigram 分别提供了似然增益与概率剪枝两种替代范式（常由 SentencePiece 统一封装）。
4. **现代字节级 BPE 工程实现（GPT-2 / DeepSeek）**：以 256 个原始 UTF-8 字节为基底彻底消除 OOV，借助 `ByteLevel`（`bytes_to_unicode()`）将空白与控制字节无损映射为可打印字符，最终输出位置无关的离散 ID 序列，交由下游 Embedding 与 Transformer 层建模。

### 6.2 测试题

1. BPE、WordPiece、Unigram这三种分词算法的区别是什么，它们与SentencePiece框架是什么关系，为什么现在主流LLM的tokenizer多选择了基于BPE实现？

2. 如何衡量“一个好的分词器”，其在压缩效率与语义一致性之间应如何trade-off？

3. 分词器如何影响实际LLM的最终表现？

4. 有研究表明，视觉特征能够增强LLM的理解能力，但并非适用于所有语言任务。那么是否可以在视觉表征与离散token之间寻求一种动态“平衡点”：同时为模型提供两类表征方式，并借鉴MoE的思想设计轻量级动态路由，使模型能够在不同任务或文本片段中自动选择或融合最合适的embedding方法，从而显著提升跨场景的适配能力？

5. （开放思考）是否可以借助可微子词模块、元学习或强化学习等方法，让分词器能够从少量对话或任务样本中自动发现最合适的 token 划分方式，从而降低下游任务对数据的依赖，同时提升模型的鲁棒性和泛化能力？

## 参考资料

- [hugging face介绍四种分词器算法](https://huggingface.co/learn/llm-course/en/chapter6/1)
- [BPE算法](https://arxiv.org/pdf/1508.07909)
- [CS336的Lecture1课程资料](https://stanford-cs336.github.io/spring2025-lectures/?trace=var%2Ftraces%2Flecture_01.json&source=lecture_01.py&line=238)
- [分词器](https://tiktokenizer.vercel.app/?model=gpt-4-1106-preview)
- [UTF-8字节序列](https://datatracker.ietf.org/doc/html/rfc3629)
- [WordPiece](https://huggingface.co/learn/llm-course/en/chapter6/6)
- [Unigram LM](https://arxiv.org/abs/1804.10959)
- [SentencePiece](https://arxiv.org/abs/1808.06226)
- [T5](https://ai.younglimit.com/deep-learning/nlp-pretraining/encoder-decoder-bart-and-t5/t5)
- [DeepSeek的分词器](https://tiktokenizer.vercel.app/?model=deepseek-ai%2FDeepSeek-R1)
- [数据脱敏处理完整代码](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter2/de_identified_data_processing.py)
- [BPE、字符级、字节级的分词器效果对比](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter2/BPE_character_byte_level_word_segmentation_Comparison.py)
