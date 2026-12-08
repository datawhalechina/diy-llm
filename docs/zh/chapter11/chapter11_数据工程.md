# 第 11 章 数据工程

前序章节在训练数据既定的前提下讨论了模型架构、优化、分词与规模扩展；本章转向更根本的问题：**语言模型究竟应该用什么数据来训练？**

主流大模型往往公开架构与训练流程，却对数据配方高度保密。数据清洗、过滤与配比直接决定模型的知识上限，而语料的**长尾特性**（罕见与专业样本单类占比极低、种类却极为庞大）最终划定了模型在真实世界中的泛化边界。

> **本章主线**：「“垃圾进、垃圾出”——如何把海量原始网页炼成高质量预训练与对齐语料？」沿着“**数据配比全景 → 质量过滤四级流水线 → 大规模三阶去重 → 安全与隐私防线**”递进展开，从宏观语料演进（GPT-3 / The Pile / OLMo 2 / Qwen3）落到过滤（启发式规则 → CCNet 困惑度 → FastText 分类器 → DSIR 重采样）、去重（精确哈希 → Bloom Filter → MinHash+LSH）与数据安全治理。

<div align="center">
  <img src="./images/11-1-数据工程与大模型训练.png" alt="数据工程与大模型训练" width="800">
  <p><em>图 1. 数据工程与大模型训练</em></p>
</div>

## 1 本章学习目标

- 厘清现代大模型预训练、中期训练与后训练的数据来源及配比演进。
- 掌握质量过滤四级方法（启发式规则、困惑度、FastText 分类、DSIR）与大规模三阶去重（精确哈希、Bloom Filter、MinHash+LSH）的原理与实现。
- 识别版权合规、数据投毒与黑盒记忆审计等核心数据安全问题。

## 2 数据获取

沿着主线第一步，在动手清洗之前，我们先厘清现代 LLM 各训练阶段的数据配方、来源演进与安全合规前提，再切入原始网页的初步清洗。

无论 Llama 3 还是 DeepSeek，均开源权重却对训练配方讳莫如深——**数据配比与清洗工程**正是核心壁垒。现代训练按阶段分工：

- **预训练（Pre-training）**：采用万亿至数十万亿级 Token（如 3T–36T）的网页、书籍与百科语料，学习语言统计规律与通用世界知识。
- **中期训练（Mid-training）**：精选百亿至千亿级高密度 **STEM（数学、代码）**与**长上下文**文档，在保持通用能力的同时定向拉升推理与长文本表现。
- **后训练（Post-training）**：以人工标注或合成的指令微调（SFT）、多轮对话与偏好反馈（DPO/RLHF/RLVR）为主，对齐人类指令与安全准则。

### 2.1 训练数据

主流训练语料并非一步到位，而是经历了从“纯净小语料”到“大规模网页清洗”，再到“多阶段配比 + 合成数据协同”的演进：

1. **BERT（文档级纯净语料）**：基于 BooksCorpus（约 8 亿词）与英文维基百科（约 25 亿词），刻意剔除维基百科中的列表、表格与标题。相比随机打乱句子的语料（如 Billion Word Benchmark），连续文档级文本才能让双向 Transformer 学到跨句与跨段语义依赖。
2. **GPT-2 WebText（社区代理筛选）**：面对高噪声互联网文本，OpenAI 抽取 Reddit 中获得至少 **3 个赞**的帖子外链网页构建 WebText，以人类社区投票作启发式代理，低成本滤除大量广告与垃圾页。
3. **GPT-3（规模化清洗与混配）**：引入海量 Common Crawl，并通过三步流水线控制质量：
   - **分类器重采样**：以 WebText 等高质量语料为正例、原始 Common Crawl 为负例训练逻辑回归分类器，按 Pareto 分布概率重采样。
   - **模糊去重**：在 Spark 上执行文档级 MinHashLSH 去重，抑制记忆过拟合并缓解测试集污染。
   - **精选混配**：与 WebText2、Books1、Books2 和英文维基百科混合训练。GPT-3 证明：单靠堆数据规模不足以训出强模型，**质量过滤、模糊去重与多样性配比**三者缺一不可。
4. **The Pile（开源多样性标杆）**：EleutherAI 于 2020 年底开源约 **825 GiB**、由 **22 个子语料**组成的多领域数据集（覆盖 ArXiv、GitHub、StackExchange、技术邮件等），支撑了 GPT-Neo、GPT-J 与 Pythia 等开源模型。
5. **OLMo 2（全透明三阶段管线）**：将训练清晰拆分为预训练、中期退火与 Tülu 3 后训练。

<div align="center">
  <img src="./images/11-2-预训练数据来源.png" alt="预训练数据来源" width="800">
  <p><em>图 2. 预训练数据来源</em></p>
</div>

- **预训练（占总算力 90%–95%）**：`OLMo-mix-1124` 约 **3.9 万亿 tokens**，其中超 95% 为 DCLM-Baseline 网页文本（3.71T），辅以过滤后的 StarCoder 代码（83B）、peS2o 学术论文（58.6B）、arXiv（20.8B）、OpenWebMath、Algebraic Stack 与 Wikipedia（图 2）。

<div align="center">
  <img src="./images/11-3-中期训练数据来源.png" alt="中期训练数据来源" width="800">
  <p><em>图 3. 中期训练数据来源</em></p>
</div>

- **中期训练（占总算力 5%–10%）**：Dolmino 语料池包含约 **8,326 亿 tokens 高质量子集**（同时满足 FastText 得分前 7% 且 FineWeb 评分 $\ge 2$ 的 DCLM 网页 752B，以及 peS2o、FLAN、Wikipedia、Stack Exchange）与约 **107 亿 tokens 数学增强**（含 TinyGSM-MIND、MathCoder2 合成书籍、TuluMath 等，图 3）。

<div align="center">
  <img src="./images/11-4-后期训练数据来源.png" alt="后期训练数据来源" width="800">
  <p><em>图 4. 后期训练数据来源</em></p>
</div>

- **后训练（Tülu 3 三阶段对齐，图 4）**：
  - **SFT**：OLMo 2 7B/13B 使用约 **93.9 万条**（939,344；1B/32B 用进一步过滤的约 86.6 万条）指令数据，其中约 **28.5 万条**由 PersonaHub 合成，其余来自 WildChat、FLAN v2、Aya、Evol CodeAlpaca 等。
  - **DPO**：从二十余个模型池及 OLMo 2 自身 SFT 模型采样候选回复，借 UltraFeedback 流程由 GPT-4o 打分构建专属偏好集（Tülu 3 原配方提示池约 42.5 万条；OLMo 2 调整后 7B/13B 分别使用 36.67 万 / 37.77 万条提示、开源偏好集约 37.8 万对，UltraFeedback 仅作提示来源之一）。
  - **RLVR（可验证奖励强化学习）**：在 GSM8K、MATH 及精确指令遵循等有客观判定标准的任务上强化推理稳定性。

6. **Qwen3（超大规模多语与合成协同）**：预训练总规模约 **36 万亿 tokens**（覆盖 **119 种语言与方言**），分三阶段预训练加四阶段后训练：
   - **Stage 1（通用预训练，>30T tokens，4,096 上下文）**：除网页外，用微调后的 `Qwen2.5-VL` 解析海量 PDF 文本，再经 `Qwen2.5` 清洗提质。
   - **Stage 2（推理强化，+5T tokens）**：大幅提升 STEM、代码与逻辑占比，并用专家模型 `Qwen2.5-Math`、`Qwen2.5-Coder` 合成数理题解、代码与教科书语料。
   - **Stage 3（长上下文扩展）**：以数千亿 tokens 的高质量长文档语料结合 RoPE 基频调整，将上下文从 4,096 扩至 **32,768 tokens**。
   - **后训练**：经“长思维链冷启动 → 推理强化学习 → 思考模式融合 → 通用强化学习”四阶段完成对齐。

**代表性大模型预训练 / 后训练数据管线对比**

| 模型 / 数据集 | 数据规模 | 阶段划分 | 核心清洗与配比策略 |
| :--- | :--- | :--- | :--- |
| **GPT-3** | 海量 Common Crawl 过滤语料 + 精选语料 | 单阶段预训练 | 逻辑回归分类器 + Pareto 概率重采样 + MinHashLSH 去重 + 混入精选语料 |
| **The Pile** | 约 825 GiB | 开源多领域混合语料 | 22 个高质量子语料（ArXiv、GitHub、StackExchange 等）系统性互补 |
| **OLMo 2 & Tülu 3** | 预训练 3.9T + 中期 ~843B 语料池（含 107 亿数学）+ 93.9 万 SFT | 预训练 → 中期训练 → 后训练（SFT/DPO/RLVR） | DCLM 网页打底 + 顶部高质量精选与合成数学强化 + PersonaHub/DPO/RLVR 对齐 |
| **Qwen3** | 约 36T tokens（119 种语言与方言） | 通用(30T) → 推理强化(5T) → 长上下文 → 四阶段后训练 | Qwen2.5-VL 解析 PDF 清洗 + 专家模型合成数理/代码 + RoPE 扩至 32K + 思考模式融合 |

现代训练已形成“**真实数据奠基、合成数据精调**”的协同分工：基础预训练以大规模真实文本习得语言规律与世界知识；中期与后训练则高度依赖专家模型生成的合成语料。

**为何流行用大模型合成数据训练新模型？** 不同模型学习语言与逻辑规律的模式相通，借助成熟专家模型生成示范题解与指令响应，相当于由“资深教师”出示范题指导新模型学习，带来两大收益：

- **质量与结构更优**：合成样本逻辑清晰、步骤完整，比随机抓取的网页文本更利于习得复杂推理与问答。
- **大幅压低标注成本**：无需投入海量人力编写审核，即可低成本获取多样化、覆盖稀缺长尾场景的训练数据。

### 2.2 特殊领域数据

仅靠通用网页只能习得日常语言与常识；要让模型具备严密推理、长程理解与专业解题能力，必须引入高密度领域语料。各类数据的核心价值与工程约束如下：

- **代码（GitHub 等）**：严禁直接全量克隆仓库（夹杂图片、模板与自动生成噪声），须经去重、**License 许可证过滤**与低质项目剔除。代码数据（如算法实现、SQL 优化）不仅赋予编程能力，更显著增强多步问题分解与抽象推理能力。
- **书籍**：提供远超网页的连贯叙事与论证链条，适合训练小说、科普与教材场景下的长上下文理解与因果追踪。工程中须规避影子图书馆来源（如存在版权争议的 Books3），优先选用 Gutenberg 等公版或正版授权书籍，并按章节切分标注。
- **数学与科学（ArXiv、StackExchange 等）**：ArXiv 经 LaTeX 解析提供高密度公式与理论推导；StackExchange 的“提问—最佳答案—多步讨论”天然契合指令遵循。清洗时做好公式解析与问答对齐，两者结合可兼顾理论知识与实战解题能力。

**特殊领域数据汇总**

| 数据类型 | 代表来源 | 核心价值 | 关键注意事项 |
| :--- | :--- | :--- | :--- |
| **代码** | GitHub | 编程生成、多步逻辑分解与抽象推理 | 去重、License 过滤、剔除自动生成与低质仓库 |
| **书籍** | Gutenberg 等公版/授权书 | 长文本理解、叙事连贯性与因果论证 | 规避影子图书馆版权风险，做好章节切分 |
| **数学与科学** | ArXiv、StackExchange | 专业科学推理、公式理解与指令问答 | LaTeX 公式解析、文本清洗与问答对齐 |

> **核心结论**：通用网页教模型“认识世界”，专业语料教模型“推理世界”；两者配比互补方能突破复杂任务瓶颈。

### 2.3 数据安全问题

数据获取阶段即伴随两类不可回避的前置雷区（后文第 4 节将进一步给出投毒量化实验与黑盒审计方法）：

- **版权与爬虫合规**：互联网文本即便未明示声明也默认受版权保护。尽管 AI 厂商常主张“学习统计规律”属于合理使用，但《纽约时报》诉 OpenAI 等案件警示着高昂的授权与诉讼风险。工程实践应遵守目标站点 `robots.txt` 等爬虫协议，优先选用公版、开源许可或自有授权数据。
- **数据投毒**：攻击者在维基百科或公开论坛植入恶意触发模式或虚假信息，即便站点事后回滚，恶意快照仍可能已被 Common Crawl 抓取并混入训练集，在医疗、金融、法律等高风险场景诱发严重失误，须前置清洗过滤、关键域抽检与训后安全评估。

> **核心结论**：数据获取阶段必须守住**版权授权、爬虫协议合规与防数据投毒**三条底线。

### 2.4 互联网数据清洗

拿到海量原始网页后，正式进入主线的第二步——**质量过滤四级流水线**。本节先介绍前两级（低成本粗洗）：**启发式规则**与**基于模型困惑度的过滤**。

**1. 启发式规则过滤（第一级）**

参考 C4 清洗思路，通过人工规则依据 HTML 结构与文本表面特征（标签、标点、段落长度等）快速剔除导航栏、表格与碎片噪声。该方法吞吐极高，适合作为流水线入口粗洗；但泛化有限，易误伤代码、诗歌等非典型格式。

**启发式网页清洗核心逻辑**

```python
def clean_web_text_strict(html_text: str) -> str:
    soup = BeautifulSoup(html_text, "html.parser")
    # 1. 剔除非正文 HTML 标签（表格、代码、列表、引用等）
    for tag in ["table", "pre", "code", "ul", "ol", "li", "blockquote", "sup", "sub"]:
        for element in soup.find_all(tag):
            element.decompose()

    paragraphs = [p.strip() for p in soup.get_text(separator="\n").split("\n") if p.strip()]
    filtered = []
    for para in paragraphs:
        if not re.search(r"[。！？\.!?]$", para):      # 规则 A：必须以句末标点结尾
            continue
        if len(re.findall(r"[。！？\.!?]", para)) < 3: # 规则 B：至少包含 3 句话
            continue
        filtered.append(para)
    return re.sub(r"\n{2,}", "\n", "\n".join(filtered))
```

上述核心流程先移除表格、代码块、列表与引用等非正文标签，再以“句末标点完整”和“至少包含 3 句”两条规则快速筛除标题、导航栏及碎片文本。

<details>
<summary>展开查看完整可运行代码（约 70 行，含 HTML 测试用例）</summary>

```python
import re
from bs4 import BeautifulSoup

def clean_web_text_strict(html_text):
    """
    启发式清洗网页文本（参考部分C4原则）：
    """
    # 使用BeautifulSoup解析HTML内容
    soup = BeautifulSoup(html_text, 'html.parser')

    # 剔除非正文性质的HTML标签
    # table: 表格, pre、code: 代码块, ul、ol、li: 列表
    # blockquote: 引用的脚注或上下标
    for tag in ['table', 'pre', 'code', 'ul', 'ol', 'li', 'blockquote', 'sup', 'sub']:
        for element in soup.find_all(tag):
            element.decompose()  # 彻底删除该元素及其子元素

    # 获取纯文本，separator='\n' 确保块级元素之间有换行，避免文字粘连
    text = soup.get_text(separator='\n')

    # 按行拆分，并去除每一行首尾的空格，过滤掉空的行
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]

    filtered_paragraphs = []
    for para in paragraphs:
        # 过滤规则 A：删除不以标点结尾的段落
        # 这里的正则表达式匹配中文的 。！？ 和英文的 .!?
        # 如果段落结尾没有这些符号，通常认为是不完整的句子或导航栏、标题
        if not re.search(r'[。！？\.!?]$', para):
            continue

        # 过滤规则 B：删除少于三句话的段落，通过统计段落中出现的终止标点数量来估算句子数量
        # re.findall会返回所有匹配标点的列表，len()计算其长度
        sentence_count = len(re.findall(r'[。！？\.!?]', para))
        if sentence_count < 3:
            continue

        # 经过层层筛选，保留高质量段落（同时满足A、B规则）
        filtered_paragraphs.append(para)

    # 后处理：合并段落，使用单个换行符连接所有保留的段落
    cleaned_text = '\n'.join(filtered_paragraphs)

    # 正则替换：将两个或更多连续的换行符替换为单个换行符，确保输出文本格式整洁
    cleaned_text = re.sub(r'\n{2,}', '\n', cleaned_text)

    return cleaned_text


# --- 测试区域 ---
html_example = """
<html>
<body>
    <h1>网页标题</h1> 
    <p>这是第一段，内容完整。第二句。第三句。</p> 
    <p>短段落。仅两句不保留。</p> 
    <pre>代码块内容，不保留</pre> 
    <table><tr><td>表格内容</td></tr></table>
    <ul><li>列表内容，不保留</li></ul>
    <blockquote>引用内容，不保留</blockquote> 
    <p>另一段自然语言。第二句。第三句。</p> 
    <p>第三段，保留。第二句。第三句。</p>
</body>
</html>
"""

# 执行清洗并打印结果
cleaned_text = clean_web_text_strict(html_example)
print("--- 清洗后的文本 ---")
print(cleaned_text)
```

</details>

**2. 基于困惑度的质量过滤：CCNet（第二级）**

启发式规则无法辨别“格式完整但语无伦次”的垃圾文本。为此，可利用参考语言模型（n-gram 或预训练 LM）计算文本**困惑度（Perplexity, PPL）**：规范自然语言更符合语言分布、困惑度较低；乱码、堆砌词与广告困惑度显著偏高。

[CCNet](https://arxiv.org/pdf/1911.00359) 给出了一套经典的多语言自动化清洗流水线（图 5）：先执行**段落级哈希去重**与 FastText **语言识别（LID）**，再用各语种维基百科训练的 5-gram KenLM 对文档计算困惑度。

由于不同语种的维基百科规模差异显著，各语种的 PPL 分布峰值与离散程度迥异，绝不能套用全局固定阈值。

CCNet **按语种在候选网页语料上独立计算 33.33% 与 66.66% 三分位点**，将文档等分为 `head`（困惑度最低、最接近百科）、`middle`、`tail` 三桶。下游按需取用（追求高质量应取 `head` 或 `head + middle`），切忌在干净维基百科本身上取三分位，否则会把 1/3 的优质参考文本误判为噪声。

<div align="center">
  <img src="./images/11-5-CCNet工作原理.png" alt="CCNet工作原理" width="800">
  <p><em>图 5. CCNet工作原理</em></p>
</div>

**CCNet 核心困惑度计算与三分位分桶**

```python
class AutoPerplexityFilter:
    def calculate_score(self, text: str) -> float:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
        if inputs["input_ids"].size(1) <= 1:
            return 999.9
        with torch.no_grad():
            loss = self.model(**inputs, labels=inputs["input_ids"]).loss
            return torch.exp(loss).item()  # PPL = exp(Cross-Entropy-Loss)

    def calibrate(self, lang: str, candidate_web_texts: List[str]):
        # 在待筛选候选网页语料（而非干净维基百科）上统计各语种三分位点
        scores = [self.calculate_score(t) for t in candidate_web_texts]
        self.thresholds[lang] = (np.percentile(scores, 33.33), np.percentile(scores, 66.66))

    def filter_text(self, lang: str, text: str) -> str:
        score, (t1, t2) = self.calculate_score(text), self.thresholds[lang]
        return "head" if score <= t1 else ("middle" if score <= t2 else "tail")
```

核心流程分两步：先截断长文本并计算 $\text{PPL} = \exp(\text{Loss})$，再按各语种候选网页的三分位阈值归桶。

> **工程注记**：下方演示用轻量级 `distilgpt2` 便于快速验证困惑度打分与语种内分位校准流程（尽管它对中文绝对 PPL 不够精确，但在语种内分位框架下仍可区分自然文本与明显乱码）；真实千亿级工程则按语种单独训练超高速 KenLM。需注意，困惑度过滤偏向规范书面语，可能折损口语与长尾表达的多样性。

<details>
<summary>展开查看完整可运行代码（约 137 行，含中英文候选语料校准与测试流水线）</summary>

```python
import torch
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from typing import List

class AutoPerplexityFilter:
    def __init__(self, model_name='distilgpt2'):
        """
        初始化：distilgpt2是GPT-2的蒸馏版，体积更小，运行更快。
        """
        print(f"正在加载语言模型: {model_name}...")
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        # 语言模型：计算文本概率分布
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        # 开启显式Loss计算模式
        self.model.config.loss_type = "ForCausalLMLoss"
        # 设为评估模式
        self.model.eval()

        # 用于存储不同语种的校准阈值(字典结构)
        self.thresholds = {}

    def calculate_score(self, text: str) -> float:
        """
        核心数学计算：自动计算一段文本的困惑度(PPL)。
        公式：PPL = exp(Cross-Entropy-Loss)
        """
        # 将文本编码并转换为PyTorch张量；显式截断至 1024 个 token（distilgpt2 最大位置长度），避免长网页越界报错
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)

        # 如果文本太短（Token数量少于或等于1），模型无法计算预测概率，返回最大困惑度
        if inputs['input_ids'].size(1) <= 1:
            return 999.9

        # 禁用梯度计算，节省显存并加快速度
        with torch.no_grad():
            # labels=inputs["input_ids"] 告诉模型我们要根据当前词预测下一个词
            outputs = self.model(**inputs, labels=inputs["input_ids"])
            # loss是交叉熵损失
            loss = outputs.loss
            # 困惑度是Loss的指数形式，反映了模型对这段话的“疑惑程度”
            ppl = torch.exp(loss).item()
        return ppl

    def calibrate(self, lang: str, candidate_web_texts: List[str]):
        """
        CCNet核心校准：在代表性候选网页语料上计算该语种的三分位动态阈值。
        注意：在真实 CCNet 流程中，干净的维基百科用于“训练”各语种的参考语言模型（KenLM，
        此处用预训练 distilgpt2 代替演示），而 33.33% / 66.66% 三分位阈值必须在
        待筛选的候选网页语料（混合高质量、普通与噪声文本）上统计，不能在干净维基百科上取三分位
        （否则会把 1/3 的干净参考文本误判为噪声）。
        """
        print(f"正在进行 [{lang}] 语种候选语料分位校准...")
        # 计算该语种候选网页样本集中每一条文本的 PPL
        scores = [self.calculate_score(t) for t in candidate_web_texts]

        # 将候选网页样本按PPL从小到大排序，取出 33.33% 和 66.66% 三分位点，对应 head / middle / tail
        # t1 (33.33%): head 桶上界，低于此值的属于候选语料中最接近参考分布的高质量部分
        t1 = np.percentile(scores, 33.33)
        # t2 (66.66%): middle 桶上界，高于此值的落入 tail 桶（常见于广告、乱码或低质量网页）
        t2 = np.percentile(scores, 66.66)

        self.thresholds[lang] = (t1, t2)
        print(f"[{lang}] 校准完成 -> head/middle 界限 t1: {t1:.2f}, middle/tail 界限 t2: {t2:.2f}")

    def filter_text(self, lang: str, text: str) -> str:
        """
        执行分桶分类：根据计算出的PPL与候选语料三分位阈值进行比对。
        """
        score = self.calculate_score(text)

        # 容错：如果该语种没经过calibrate校准，则无法分类
        if lang not in self.thresholds:
            return f"PPL={score:.1f} (该语种尚未建立阈值标准)"

        t1, t2 = self.thresholds[lang]

        # 分类逻辑（对应 CCNet 的 head / middle / tail 三桶）
        if score <= t1:
            return f"PPL={score:.1f} -> [head / 优质] (困惑度最低三分之一，符合参考分布的精华语料)"
        elif score <= t2:
            return f"PPL={score:.1f} -> [middle / 中等] (中间三分之一，一般自然语言)"
        else:
            return f"PPL={score:.1f} -> [tail / 噪声] (困惑度最高三分之一，可能含乱码或广告)"


# 模拟CCNet运行流水线
# 构造代表性的“候选网页语料样本”（混合高质量百科文本、普通口语/博客文本与明显广告/乱码文本）
# 用于估计该语种网页分布的三分位点 (head / middle / tail)
zh_web_candidates = [
    "人工智能是计算机科学的一个分支，旨在模拟人类智能。",
    "深度学习模型需要大量的高质量标注数据进行训练。",
    "故宫是中国古代宫廷建筑的精华，每年吸引大量游客。",
    "周末去公园逛了一圈，顺便买杯奶茶晒太阳挺舒服的。",
    "这个教程讲得还行吧，就是有些步骤稍微有点跳。",
    "大家觉得今年夏天会不会比去年更热啊，空调都开上了。",
    "点击领取VIP优惠券!!! 888元现金限时秒杀###www.spam.xyz",
    "@@@123456 乱码$$$测试 %%% 无意义拼接文本 999",
    "asdfg qwerty 111 222 ??? 广告弹窗 立即下载!!!"
]

en_web_candidates = [
    "Machine learning is the study of computer algorithms that improve automatically.",
    "The capital of France is Paris, known for its iconic Eiffel Tower.",
    "Open-source software allows anyone to inspect, modify, and enhance the code.",
    "Honestly I tried cooking pasta yesterday and kinda forgot the salt lol.",
    "Just checked the weather app, looks like rain all weekend again.",
    "Anyone know a decent coffee shop near the downtown station?",
    "BUY CHEAP WATCHES NOW!!! CLICK HERE $$$ FREE PRIZE 9999!!!",
    "zxqvbnm plokijuhy 12345 ### $$$ %%% random noise string",
    "http://spam.example.com/click?id=99999 win free gift card today!!!"
]

# 初始化自动过滤器，此时会下载/加载模型，可能需要几分钟（视网速而定）
cleaner = AutoPerplexityFilter()

# 在候选网页语料上校准分位阈值（真实 CCNet 先用维基百科训练各语种 KenLM，再在 Common Crawl 上算三分位）
cleaner.calibrate("zh", zh_web_candidates)
cleaner.calibrate("en", en_web_candidates)

# 测试实际抓取的网页数据
print("\n" + "=" * 60)
print(f"{'语种':<4} | {'文本片段':<25} | {'检测结果'}")
print("-" * 60)

test_data = [
    ("zh", "机器学习是研究计算机如何模拟人类学习行为的科学。"),
    ("zh", "123 !! #￥%…… 乱码测试456"),
    ("en", "Machine learning is the cornerstone of artificial intelligence."),
    ("en", "asdfghjkl qwert yuiop zxcvbnm"),
]

for lang, text in test_data:
    result = cleaner.filter_text(lang, text)
    # 截取前20个字符显示，方便观察表格
    short_text = text[:20] + "..." if len(text) > 20 else text
    print(f"{lang:<6} | {short_text:<28} | {result}")
```

</details>

## 3 数据智能筛选

启发式规则与静态困惑度只能完成粗洗，难以精细刻画特定目标语料的分布；本节先将质量过滤推进至后两级（模型分类与分布重采样），再落实主线第三步——通过三阶去重消除冗余记忆与隐私泄露隐患。

<div align="center">
  <img src="./images/11-6-原始数据与处理后的数据关系.png" alt="原始数据与处理后的数据关系" width="800">
  <p><em>图 6. 原始数据与处理后的数据关系</em></p>
</div>

抽象而言，数据筛选即给定高质量目标语料 $T$ 与海量原始语料 $R$，以极低算力开销从 $R$ 中捞出与 $T$ 分布相近的子集 $T'$（图 6）。

### 3.1 数据过滤

面对万亿级网页直接跑大模型打分成本过高，工业界普遍采用以下三类轻量统计/线性方法（与前文启发式规则共同构成**四级质量过滤流水线**）：

**1. KenLM（高速 n-gram 困惑度引擎）**

KenLM 是 CCNet 背后的经典统计语言模型工具，支持大规模语料的高效训练与毫秒级困惑度查询。其训练先以最大似然估计统计 n-gram 频次，再通过 **Kneser–Ney 平滑**利用低阶分布插值与折扣概率，缓解长尾零概率问题。

> **局限性**：随着 $n$ 增大，高阶 n-gram 组合极度稀疏、估计不可靠，且存储与计算开销呈指数膨胀（维度灾难）。

**2. FastText（第三级：线性分类器过滤）**

FastText 是一种极高吞吐的线性文本分类器（DCLM 等语料均重度依赖），专门用于从原始网页中快速打分筛选目标风格文本。其完整链路为：`文本 → n-gram 词袋 → 哈希桶映射 → Embedding 查表 → 掩码平均池化 → 线性分类`。

普通 1-gram 词袋丢失词序（无法区分 `"I like AI"` 与 `"AI like I"`），因此 FastText 同步抽取连续 1/2/3-gram 构成 **n-gram 词袋特征**以捕捉局部词序。以 `"I like AI"` 为例：

| n-gram | `"I"` | `"like"` | `"AI"` | `"I like"` | `"like AI"` | `"I like AI"` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **出现次数** | 1 | 1 | 1 | 1 | 1 | 1 |

为避免大规模语料下 n-gram 词表内存爆炸，FastText 用**哈希映射**将特征压入固定数量的桶中；不同特征偶发冲突可以接受，分类器仍能从海量桶特征中学习有效规律（下例以 1-gram 和 2-gram 映射到 8 个桶为例）：

```python
import zlib

n_grams = ["I like", "like AI", "I", "like", "AI"]
num_bins = 8
# 使用确定性 CRC32 哈希（避免 Python 内置 hash() 跨进程随机化）
hashed = [zlib.crc32(g.encode("utf-8")) % num_bins for g in n_grams]
print(hashed)  # 输出：[4, 0, 1, 3, 7]
```

**FastText 核心哈希映射与掩码平均池化**

```python
PAD_IDX = 0  # 0 严格保留给 PAD，真实哈希桶映射到 1..num_buckets

def hash_ngrams(tokens, num_buckets, ngram):
    ngrams = get_ngrams(tokens, ngram)
    if not ngrams:
        return torch.tensor([PAD_IDX], dtype=torch.long)
    ids = [(zlib.crc32(g.encode("utf-8")) % num_buckets) + 1 for g in ngrams]
    return torch.tensor(ids, dtype=torch.long)

class FastTextClassifier(nn.Module):
    def __init__(self, num_buckets, embed_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(num_buckets + 1, embed_dim, padding_idx=PAD_IDX)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        mask = (x != PAD_IDX).unsqueeze(-1).to(embedded.dtype)
        lengths = (x != PAD_IDX).sum(dim=1, keepdim=True).clamp(min=1).to(embedded.dtype)
        return self.fc((embedded * mask).sum(dim=1) / lengths)
```

实现关键有三点：采用确定性 CRC32 哈希确保跨进程可复现、将 `0` 严格留作 `padding_idx`（真实桶映射至 `1..num_buckets`），并在前向传播做**掩码平均池化**防止填充位稀释句向量。

<details>
<summary>展开查看完整模块代码（约 105 行，含导入、n-gram 提取、Dataset 与 collate_fn）</summary>

```python
import zlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

PAD_IDX = 0  # 0 严格保留给 PAD，真实哈希桶映射到 1..num_buckets，避免与 0 号桶冲突


def deterministic_hash(text: str) -> int:
    """使用确定性 CRC32 哈希，避免 Python 内置 hash() 跨进程随机化导致模型失效。"""
    return zlib.crc32(text.encode("utf-8"))


# 词袋n-gram获取函数
def get_ngrams(tokens, n):
    """
    生成n-gram词组，这是FastText捕捉局部词序的关键。
    """
    ngrams = []
    for i in range(len(tokens)):
        for j in range(1, n + 1):  # 循环生成 1-gram 到 n-gram
            if i + j <= len(tokens):
                # 将词组拼接成字符串，作为特征
                ngrams.append(" ".join(tokens[i:i + j]))
    return ngrams


def hash_ngrams(tokens, num_buckets, ngram):
    """
    确定性哈希映射：将 n-gram 映射到 1..num_buckets，0 严格保留给 PAD。
    """
    ngrams = get_ngrams(tokens, ngram)
    if not ngrams:
        return torch.tensor([PAD_IDX], dtype=torch.long)
    # 对每一个生成的特征求确定性哈希并映射到 [1, num_buckets]，避免与 PAD_IDX=0 冲突
    return torch.tensor(
        [(deterministic_hash(g) % num_buckets) + 1 for g in ngrams],
        dtype=torch.long,
    )


class TextDataset(Dataset):
    """
    数据封装：将原始文本转化为哈希索引序列。
    """
    def __init__(self, texts, labels, num_buckets=16, ngram=2):
        self.texts = texts
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.num_buckets = num_buckets
        self.ngram = ngram

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # 预处理：统一转小写并按空格分词
        tokens = self.texts[idx].lower().split()
        # 将词和n-gram映射为哈希桶索引（范围 1..num_buckets）
        hashed_ids = hash_ngrams(tokens, self.num_buckets, self.ngram)
        label = self.labels[idx]
        return hashed_ids, label


def collate_fn(batch):
    """
    整理函数：因为每句话包含的n-gram数量不同，使用 PAD_IDX=0 对齐长度才能放入Batch训练。
    """
    # 找到当前Batch中最长的序列长度
    max_len = max(len(x[0]) for x in batch)
    padded = []
    labels = []

    for hashed_ids, label in batch:
        # 计算需要填充的长度
        pad_len = max_len - len(hashed_ids)
        # 在序列末尾填充 PAD_IDX=0（0 不对应任何真实哈希桶）
        padded_ids = F.pad(hashed_ids, (0, pad_len), value=PAD_IDX)
        padded.append(padded_ids)
        labels.append(label)
    # 堆叠为 [Batch_Size, Max_Len] 形状的张量
    return torch.stack(padded), torch.tensor(labels, dtype=torch.long)


class FastTextClassifier(nn.Module):
    def __init__(self, num_buckets, embed_dim, num_classes):
        super().__init__()
        # 嵌入层大小设为 num_buckets + 1，索引 0 严格作为 padding_idx（向量恒为 0 且不更新梯度）
        self.embedding = nn.Embedding(num_buckets + 1, embed_dim, padding_idx=PAD_IDX)

        # 全连接层：直接将掩码平均后的嵌入向量映射到类别得分（线性分类）
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # 查表：[Batch_Size, Seq_Len] -> [Batch_Size, Seq_Len, Embed_Dim]
        embedded = self.embedding(x)

        # 掩码平均池化：仅对非 PAD 位置求均值，避免填充位置稀释特征表示
        non_pad_mask = (x != PAD_IDX).unsqueeze(-1).to(embedded.dtype)  # [Batch_Size, Seq_Len, 1]
        lengths = (x != PAD_IDX).sum(dim=1, keepdim=True).clamp(min=1).to(embedded.dtype)  # [Batch_Size, 1]
        avg_embedded = (embedded * non_pad_mask).sum(dim=1) / lengths  # [Batch_Size, Embed_Dim]

        # 输出层：计算每个类别的得分 (Logits)
        logits = self.fc(avg_embedded)
        return logits
```

</details>

> **完整训练与推理脚本**：参见 [FastText.py](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter11/FastText.py)。运行后对 `"I hate this product"` 输出示例：`预测概率: 正面=0.0136, 负面=0.9864 | 预测类别: 负面`。演示语料与哈希桶（16 桶）规模极小，仅用于验证原理；工业级数据过滤通常设置千万级哈希桶，并固定确定性哈希与随机种子保证跨进程可复现。

**3. DSIR（第四级：重要性重采样分布对齐）**

<div align="center">
  <img src="./images/11-7-DSIR处理.png" alt="DSIR处理" width="800">
  <p><em>图 7. DSIR处理</em></p>
</div>

分类器容易过拟合于有限正例的表面特征，**DSIR（Data Selection via Importance Resampling）**则从无监督分布对齐出发（图 7）：用小而精的目标语料 $D_p$ 估计目标分布 $\tilde{p}(x)$，用海量候选池 $D_q$ 估计候选分布 $\tilde{q}(x)$，为每个候选样本计算近似密度比：

$$
w(x) = \frac{\tilde{p}(x)}{\tilde{q}(x)}
$$

- $w(x)$ 越大，说明样本在目标分布中高频而在原始池中相对稀有，应以更高概率保留；
- $w(x)$ 越小，说明样本偏离目标分布或在噪声池中泛滥，应降低采样权重或丢弃。

工程实现中，DSIR 用带平滑的哈希 n-gram 词袋模型分别拟合 $\hat{p}$ 与 $\hat{q}$，并在对数空间累加重要性权重 $\log w(x) = \sum (\log \hat{p}_i - \log \hat{q}_i)$ 以避免概率连乘下溢（空文本置为 $-\infty$，防止空乘积得到 $1.0$ 的边界误判）。

随后借助 **Gumbel Top-k** 技巧（给 $\log w(x)$ 加上独立同分布的 Gumbel 噪声后取 Top-k），在对数空间一步等价完成按权重比例的**无放回重要性重采样**。

**DSIR 对数密度比与 Gumbel Top-k 重采样核心逻辑**

```python
# 1. 分别估计目标分布 p_hat(D_p) 与候选分布 q_hat(D_q)
p_hat = fit_hashed_ngram_dist(target_docs, n, num_bins)
q_hat = fit_hashed_ngram_dist(raw_docs, n, num_bins)

# 2. 在对数空间计算重要性权重 log w(x) = sum(log p_hat - log q_hat)
log_weights = []
for doc in raw_docs:
    idxs = get_hashed_ngrams(doc, n, num_bins)
    lw = -np.inf if not idxs else sum(np.log(p_hat[i]) - np.log(q_hat[i]) for i in idxs)
    log_weights.append(lw)
log_weights = np.array(log_weights, dtype=np.float64)

# 3. Gumbel Top-k：在对数空间执行无放回重要性重采样
rng = np.random.default_rng(42)
gumbel_scores = log_weights + rng.gumbel(size=len(raw_docs))
selected_indices = np.argsort(gumbel_scores)[::-1][:k_select]
```

<details>
<summary>展开查看完整可运行代码（约 81 行，含平滑分布估计与 n=1/n=2 对比演示）</summary>

```python
import zlib
import numpy as np
from collections import Counter


def get_hashed_ngrams(text: str, n: int, num_bins: int):
    """提取 1-gram 到 n-gram 并通过确定性哈希映射到 [0, num_bins)。"""
    tokens = text.lower().split()
    ngrams = [
        " ".join(tokens[i:i + k])
        for k in range(1, n + 1)
        for i in range(len(tokens) - k + 1)
    ]
    return [zlib.crc32(g.encode("utf-8")) % num_bins for g in ngrams]


def fit_hashed_ngram_dist(texts, n: int, num_bins: int, alpha: float = 1e-2):
    """带平滑的哈希 n-gram 分布估计。"""
    counts = Counter()
    for text in texts:
        counts.update(get_hashed_ngrams(text, n, num_bins))
    probs = np.array([counts[i] + alpha for i in range(num_bins)], dtype=np.float64)
    return probs / probs.sum()


def dsir_main(n: int = 2, num_bins: int = 64, k_select: int = 2):
    # 目标数据集 D_p（规模较小但高质量）
    target_docs = [
        "the cat in the hat",
        "the cat sat on the mat",
    ]
    # 候选数据池 D_q（包含目标相近文本、短文本、噪声文本与空文本）
    raw_docs = [
        "the cat in the hat",
        "the cat sat on the mat",
        "the cat",
        "buy cheap watches now click here",
        "random spam advertisement link",
        "xyz",
        "",
    ]

    # 1. 分别估计目标分布 p_hat(D_p) 与候选分布 q_hat(D_q)
    p_hat = fit_hashed_ngram_dist(target_docs, n, num_bins)
    q_hat = fit_hashed_ngram_dist(raw_docs, n, num_bins)

    # 2. 在对数空间计算重要性权重 log w(x) = sum(log(p_hat / q_hat))
    log_weights = []
    for doc in raw_docs:
        idxs = get_hashed_ngrams(doc, n, num_bins)
        if not idxs:
            # 空文本或无法提取特征时设为 -inf，避免空乘积得到 1.0 的边界错误
            log_weights.append(-np.inf)
        else:
            lw = sum(np.log(p_hat[i]) - np.log(q_hat[i]) for i in idxs)
            log_weights.append(lw)
    log_weights = np.array(log_weights, dtype=np.float64)

    # 3. 数值稳定的权重归一化（softmax）
    finite_mask = np.isfinite(log_weights)
    weights = np.zeros_like(log_weights)
    if np.any(finite_mask):
        shifted = log_weights[finite_mask] - np.max(log_weights[finite_mask])
        exp_w = np.exp(shifted)
        weights[finite_mask] = exp_w / exp_w.sum()

    # 4. 使用 Gumbel Top-k 在对数空间执行无放回重要性重采样（与 DSIR 论文一致）
    rng = np.random.default_rng(42)
    gumbel_scores = log_weights + rng.gumbel(size=len(raw_docs))
    selected_indices = np.argsort(gumbel_scores)[::-1][:k_select]

    print(f"=== DSIR 演示 (n={n}, num_bins={num_bins}) ===")
    for doc, lw, w in zip(raw_docs, log_weights, weights):
        print(f"log w(x)={lw:8.3f} | weight={w:.4f} | {doc!r}")
    print("重采样选中样本:", [raw_docs[i] for i in selected_indices])


if __name__ == "__main__":
    dsir_main(n=1)
    print()
    dsir_main(n=2)
```

</details>

> **规模提示**：上述极小示例用于完整演示“估计 $\hat{p}, \hat{q}$ → 计算 $\log w(x)$ → Gumbel Top-k 重采样”链路；真实工程通常在千万级以上候选语料与 $10^4\sim 10^6$ 哈希桶上运行。

**数据质量过滤方法对比**

| 过滤方法 | 核心原理 | 计算成本 | 优缺点 |
| :--- | :--- | :--- | :--- |
| **启发式规则**（如 C4） | 基于 HTML 标签、标点与长度等表面规则筛查 | 极低（正则 / DOM 解析） | 速度快、适合早期粗洗；易误删代码与诗歌等非典型文本 |
| **困惑度过滤**（CCNet / KenLM） | 用参考语言模型计算 PPL，按语种三分位分桶（`head`/`middle`/`tail`） | 低至中（KenLM 极快，神经 LM 较高） | 无需人工规则、适配多语言；偏向规范书面语，可能损失口语与长尾表达 |
| **模型分类器**（FastText） | 哈希 n-gram 词袋 + 线性分类器区分正负例打分 | 低（线性模型 + 固定哈希桶） | 吞吐极高、可按目标语料定制；依赖正负样本选取，存在哈希冲突与过拟合风险 |
| **重要性重采样**（DSIR） | 估计目标与候选哈希 n-gram 密度比 $w(x)=\tilde{p}(x)/\tilde{q}(x)$，Gumbel Top-k 采样 | 低（轻量统计特征 + 对数空间计算） | 无监督实现分布对齐、保留多样性；依赖特征粒度，小样本下估计方差较大 |

### 3.2 数据去重

高质量过滤并不能消除海量网页中的镜像转载与模板复读，由此进入主线第三步——**大规模三阶去重**。去重带来两项核心收益：

- **效率与泛化提升**：[Lee et al. (2021)](https://arxiv.org/pdf/2107.06499) 证明，去重可大幅降低逐字记忆（verbatim memorization），并在相同甚至更少步数下取得更优的验证集困惑度。
- **隐私风险缓解**：[Kandpal et al. (2022)](https://arxiv.org/pdf/2202.06539) 发现，模型复现训练样本的概率与样本重复次数呈**超线性关系**，去重可显著抑制成员推断与训练数据提取。

大规模去重高度依赖哈希压缩，必须权衡**哈希冲突代价**：在精确哈希或布隆过滤器中，冲突表现为单侧**假阳性**（误删唯一文档、无假阴性）；在无符号特征计数中则会抬高桶计数（需配合随机符号哈希消除偏差）。下面按“精确 → 省内存 → 模糊相似”三阶递进展开。

**1. 精确去重（第一阶）**

为每条文档计算确定性哈希，仅保留首次出现的唯一标识；速度快、零假阴性，但无法捕捉轻微改写或排版变动。

```python
import mmh3

def exact_deduplication():
    items = ["Hello", "hello", "hello there", "hello", "hi", "bye", "🤔", "🤔"]
    # 工业界采用 128 位哈希（也可用标准库 hashlib.sha256(item.encode("utf-8")).digest()）
    seen_hashes = set()
    deduped_items = []
    for item in items:
        h = mmh3.hash128(item)
        if h not in seen_hashes:
            seen_hashes.add(h)
            deduped_items.append(item)
    print("原始数据:", items)
    print("去重结果:", deduped_items)

if __name__ == "__main__":
    exact_deduplication()
```

> **工程警示**：严禁在大规模去重中使用 32 位哈希（如 `mmh3.hash`，值域仅 $2^{32}\approx 4.29\times 10^9$）。据生日悖论，约 **7.7 万**条独立文档即有 50% 概率冲突，在亿级语料上会误删海量唯一文档；应至少用 64 位，推荐 **128 位（`mmh3.hash128`）或 256 位（SHA-256）**。

**2. [Bloom Filter](https://en.wikipedia.org/wiki/Bloom_filter)（第二阶：极低内存流式精确去重）**

<div align="center">
  <img src="./images/11-8-Bloom Filter示意图.png" alt="Bloom Filter示意图" width="800">
  <p><em>图 8. Bloom Filter示意图</em></p>
</div>

当全量哈希集合撑爆内存时，Bloom Filter 仅维护长度为 $m$ 的位数组：插入时用 $k$ 个独立哈希将对应位置 `1`；查询时所有位均为 `1` 才判“可能存在”，任一位为 `0` 即**一票否决（一定不存在）**（图 8）。插入 $n$ 个元素后，其假阳性率近似为：

$$
p \approx (1 - e^{-kn/m})^k, \quad k^* = \frac{m}{n}\ln 2
$$

> **调参结论**：能否通过增加哈希函数 $k$ 降低假阳性率，取决于**每元素分配的位数 $m/n$**；当 $k < k^*$ 时增大 $k$ 有效，一旦越过最优值 $k^*$（或位数组过于拥挤），继续增加 $k$ 反而抬高假阳性率。

**微型演算：判断单词是否出现过**

设长度为 8 的位数组初始为 `[0, 0, 0, 0, 0, 0, 0, 0]`，两个哈希函数为 `h1(w) = len(w) % 8`、`h2(w) = sum(ord(c)) % 8`（完整脚本见 [Bloom Filter 简化实现示例](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter11/bloom%20Filter%E7%AE%80%E5%8C%96%E5%AE%9E%E7%8E%B0)）：

- **Step 1 插入 `"cat"`**：`h1=3`、`h2=(99+97+116)%8=0`，置位后为 `[1, 0, 0, 1, 0, 0, 0, 0]`。
- **Step 2 插入 `"dog"`**：`h1=3`（已为 1）、`h2=(100+111+103)%8=2`，置位后为 `[1, 0, 1, 1, 0, 0, 0, 0]`。
- **Step 3 查询 `"bird"`**：`h1=4`、`h2=(98+105+114+100)%8=1`，查询位均为 `0` → 触发一票否决，**确定一定未出现过**。
- **Step 4 查询 `"god"`**：`h1=3`、`h2=(103+111+100)%8=2`，两位恰好均为 `1` → 判定“可能出现过”，但 `"god"` 实际不在集合中，这就是典型的**假阳性误判**。

**3. 局部敏感哈希 MinHash + LSH（第三阶：大规模模糊去重）**

精确去重挡不住“换几个字或改排版”的近重复网页，而亿级文档两两比对复杂度为 $O(N^2)$。**MinHash + LSH** 通过三步将其降至亚线性开销：

- **Step 1：k-Shingling 与 Jaccard 相似度**。将文本切成长度为 $k$ 的连续片段集合（如 `"今天天气很好"` 的 2-shingle 为 `{"今天","天天","天气","气很","很好"}`），文档 $A, B$ 的重叠度由 Jaccard 相似度定义：

$$
J(A,B) = \frac{|S_A \cap S_B|}{|S_A \cup S_B|} \in [0, 1]
$$

- **Step 2：MinHash 降维签名**。对所有词项做随机排列（工程上用 $n$ 个独立随机哈希函数模拟），每次记录集合 $S$ 中哈希值最小的元素，组成长度为 $n$ 的定长签名向量：

$$
\text{Signature}(S) = [h_1(S), h_2(S), \dots, h_n(S)]
$$

  其核心数学性质是：**两集合在任意单个哈希下的 MinHash 值相等的概率严格等于它们的 Jaccard 相似度 $s$**，从而用百维数字向量近似替代数万词的原始集合。
- **Step 3：LSH 分桶（Band 切分）**。面对百万级以上文档，即使两两比较百维签名仍很慢。LSH 将长度为 $n=b\times r$ 的签名切分为 $b$ 个 **band**（每组 $r$ 行），规定**只要任意一个 band 完全一致，两篇文档即落入同桶成为候选相似对**。设相似度为 $s$ 且各 band 相互独立：
  1. 单个 band 全匹配的概率：$P_{\text{band}} = s^r$；
  2. 单个 band 不匹配的概率：$1 - s^r$；
  3. 全部 $b$ 个 band 均不匹配的概率：$(1 - s^r)^b$；
  4. **至少一个 band 碰撞成为候选对的概率**（形成陡峭的 **S 型曲线**，低相似度几乎不碰撞、高相似度碰撞概率趋近 1）：

$$
P_{\text{collision}} = 1 - (1 - s^r)^b
$$

<div align="center">
  <img src="./images/11-9-bank与相似度关系.png" alt="band与相似度关系" width="800">
  <p><em>图 9. band 与相似度关系（固定签名总长度 n = b × r = 100 时不同 b 值对应的碰撞概率 S 曲线；注：原示意图中最右侧标为 b = 5 的青绿曲线实际对应 n = 100 下的 b = 10、r = 10，其 P = 0.5 拐点约在 s ≈ 0.76；真实的 b = 5、r = 20 曲线拐点位于 s ≈ 0.90）</em></p>
</div>

调节 S 曲线拐点（近似阈值 $t \approx (1/b)^{1/r}$）即可控噪：固定 $b$ **增大 $r$** 提高单 band 门槛，阈值右移（更严格）；固定 $r$ 或总长 $n=b\times r$ 时**增大 $b$** 增加碰撞机会，阈值左移（召回更宽，如图 9）。三步分工如下：

| 阶段 | 解决的问题 | 核心代价 |
| :--- | :--- | :--- |
| **k-Shingling** | 文本 → 数学集合 | 集合空间占用大 |
| **MinHash** | 压缩集合并保持 Jaccard 相似度 | 有限签名引入估计方差 |
| **LSH** | 避免 $O(N^2)$ 全量比对，实现亚线性召回 | 存在少量漏检与候选误报 |

**MinHash 签名与 LSH Band 匹配核心逻辑**

```python
def minhash_signature(S: Set[str], n_hash: int):
    """使用 n_hash 个随机种子为 shingle 集合生成定长 MinHash 签名（空集合返回空列表）。"""
    if not S:
        return []
    return [min(mmh3.hash(x, seed) for x in S) for seed in range(n_hash)]

def lsh_candidate(sigA, sigB, b: int, r: int) -> bool:
    """将签名切分为 b 个 band（每组 r 行），任一 band 完全一致即成为候选相似对。"""
    if len(sigA) < b * r or len(sigB) < b * r:
        return False
    for i in range(b):
        start = i * r
        if sigA[start:start + r] == sigB[start:start + r]:
            return True
    return False
```

工程实践中，LSH 仅充当高速初筛漏斗：将 shingle 集合压缩为 $n = b\times r$ 维签名并按 band 桶召回候选相似对，随后再仅对候选对执行精确 Jaccard 相似度校验。

<details>
<summary>展开查看完整可运行代码（约 60 行，含 k-Shingling、Jaccard 对比与中文示例）</summary>

```python
import mmh3
from typing import Set

# 文本 → k-Shingling
def text_to_set(text: str, k: int = 2) -> Set[str]:
    """
    k-shingling，将文本转为集合（短于 k 时退化为整串，避免空集合异常）
    """
    if len(text) < k:
        return {text} if text else set()
    return {text[i:i+k] for i in range(len(text) - k + 1)}

def jaccard(A: Set[str], B: Set[str]) -> float:
    return len(A & B) / len(A | B) if (A | B) else 0.0

# 示例文本
text1 = "今天天气真好，我很想出去散步"
text2 = "今天天气很好，我想去散步"
A = text_to_set(text1)
B = text_to_set(text2)
print("真实Jaccard相似度:", jaccard(A, B))

# MinHash
def minhash_signature(S: Set[str], n_hash: int):
    """
    为集合生成MinHash签名（空集合返回空列表）
    """
    if not S:
        return []
    sig = []
    for seed in range(n_hash):
        sig.append(min(mmh3.hash(x, seed) for x in S))
    return sig

# 参数
b = 30
r = 2
n_hash = b * r
sigA = minhash_signature(A, n_hash)
sigB = minhash_signature(B, n_hash)

# LSH Band切分+exact match
def lsh_candidate(sigA, sigB, b, r) -> bool:
    """
    判断两个签名是否在LSH中成为候选对
    """
    if len(sigA) < b * r or len(sigB) < b * r:
        return False
    for i in range(b):
        start = i * r
        end = start + r
        bandA = sigA[start:end]
        bandB = sigB[start:end]

        # band级别exact match
        if bandA == bandB:
            print(f"命中band:{i}")
            return True
    return False

is_candidate = lsh_candidate(sigA, sigB, b, r)
print("是否成为LSH候选相似对:", is_candidate)
# “是否成为LSH候选相似对”就是两个文档通过LSH过滤器后，是否需要进入精确相似度计算阶段。
```

</details>

**大规模去重方法对比**

| 去重方法 | 匹配粒度 | 内存占用与误判特征 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **128-bit 精确哈希** | 文档 / 段落完全一致 | 内存中等（存全部 128 位哈希值）；冲突概率极低，近乎零假阳性、无假阴性 | 网页精确去重、数据清洗流水线前置去重 |
| **Bloom Filter** | 精确存在性查询 | 内存极低（仅维护 $m$ 位 bit 数组）；单侧假阳性 $p \approx (1 - e^{-kn/m})^k$、零假阴性 | 内存受限的超大规模流式精确去重 |
| **MinHash + LSH** | 近似 / 模糊文本相似 | 内存低至中（定长签名向量 + 分桶索引）；存在少量假阳性与漏检（由 $b, r$ 曲线权衡） | 海量网页近重复清洗与防测试集污染 |

## 4 数据相关研究

即便经历了多级质量过滤与三阶去重，预训练语料依然面临极低门槛的隐蔽投毒与黑盒记忆泄露风险；本节落实主线最后一步——构建**数据安全与隐私防线**，并延伸关注合成科学数据的前沿范式。

### 4.1 训练数据安全

Anthropic 联合英国 AI 安全研究所（UK AISI）、艾伦·图灵研究所等的[实证研究](https://arxiv.org/abs/2510.07192)打破了“大语料可稀释投毒”的直觉：**模型中毒门槛呈近似常数，而非随语料规模等比上升**。

- **关键发现**：在 600M–13B 参数模型（Chinchilla 最优训练 6B–260B tokens）上，仅注入约 **250 份恶意文档**即可稳定植入“见触发词输出乱码”的拒绝服务后门，所需绝对样本数与模型规模及数据总量基本无关。
- **边界与启示**：该结论能否外推至更大模型或敏感信息泄露类后门仍有待验证，但已明确要求在训练前前置严格的数据源审计与防御性过滤。

### 4.2 数据可用性与合成科学数据

在 [LLM 驱动的科学研究](https://www.weforum.org/stories/2025/12/data-ai-training-synthetic)新范式中，数据不再只是历史世界的被动记录，而正演进为可主动设计与验证的研究资源：

- **因果可信的合成空间**：借助自动化实验平台与受物理定律约束的大型定量模型（LQM），研究者可构建因果可信、全流程可追溯的新型合成数据空间。
- **突破研发瓶颈**：依托数字孪生与虚拟实验（如虚拟患者、分子交互模拟），显著突破传统研发在成本、周期与历史偏见上的结构性制约。

> **核心趋势**：科研与产业竞争的重心正从“谁掌握更多存量数据”，转向“谁能持续、可靠地生成高价值合成数据”。

### 4.3 数据评估与大模型记忆行为

<div align="center">
  <img src="./images/11-10-数据评估大模型记忆行为.png" alt="数据评估大模型记忆行为" width="800">
  <p><em>图 10. 数据评估大模型记忆行为</em></p>
</div>

针对闭源模型训练语料不透明的痛点，[信息引导探针](https://arxiv.org/abs/2503.12072)提出了一种无需访问模型权重或输出概率的**黑盒审计方法**（图 10）。其核心基于香农信息论计算目标 token 的惊奇度（Surprisal）：

$$
\mathrm{Surprisal}(w_t) = -\log P_{\text{ref}}(w_t \mid h_t)
$$

其中：

- $P_{\text{ref}}(w_t \mid h_t)$ 由**外部开源参考模型**（论文采用 `bert-base-uncased`，而非待测闭源模型本身）在上下文 $h_t$ 下给出，从而实现完全黑盒评估；
- $w_t$ 为待评估并将在探针中被替换为 `[MASK]` 的高信息量关键 token（如人名、专有名词、领域术语）；
- $\mathrm{Surprisal}(w_t)$ 越大，说明仅凭常规语言先验越难猜中该词。

**探针构造与判别机制**：长尾专有名词先验极低——模型仅靠语言能力能判断“此处应填人名或术语”，却很难猜中“具体是哪一个”。因此，将高 Surprisal 词掩码构造**完形填空（cloze）探针**喂给黑盒模型，若其还原准确率显著高于先验，便构成版权记忆或基准污染的强统计证据（而非存储全文的直接证明）。

**数据安全与隐私检测对比**

| 对比维度 | 数据投毒（250 文档实验） | 信息引导黑盒探针 |
| :--- | :--- | :--- |
| **核心问题** | 评估预训练阶段植入恶意后门所需的样本量门槛 | 在无法访问权重与概率分布时审计训练数据记忆与污染 |
| **技术机制** | 注入含特定触发词的恶意样本，诱导模型输出乱码（拒绝服务后门） | 用外部开源参考模型计算 $\mathrm{Surprisal}(w_t) = -\log P_{\text{ref}}(w_t \mid h_t)$，掩码高信息量词构造完形填空探针 |
| **主要结论** | 600M–13B 模型仅需约 250 份恶意文档即可植入后门，与数据总量基本无关 | 在版权识别与评测基准污染检测上优于前缀补全，且对安全过滤更具鲁棒性 |
| **工程启示 / 边界** | 必须前置数据源审计与防御性过滤；更大模型及敏感信息泄露型后门仍待验证 | 提供黑盒条件下的统计证据，而非模型存储完整训练样本的直接证明 |

## 5 总结与测试题

### 5.1 课程总结

回扣本章主线——把海量原始网页炼成高质量训练语料，需要打通**配比全景、四级过滤、三阶去重与安全防线**四个环节，并贯穿现代 LLM 三阶段训练：

- **配比与阶段协同**：Pre-training 以海量真实网页与百科奠基，Mid-training 注入高密度代码、数学合成与长上下文强化推理，Post-training 通过 SFT/DPO/RLVR 完成对齐。
- **质量过滤四级流水线**：按“启发式规则粗洗 → KenLM/CCNet 语种内三分位困惑度分桶 → FastText 线性分类打分 → DSIR 无监督密度比重采样”逐级提纯。
- **大规模三阶去重**：组合 128-bit 精确哈希、低内存 Bloom Filter 与 MinHash+LSH 模糊去重，兼顾训练效率与超线性隐私风险缓解。
- **安全与合规治理**：前置版权授权、爬虫合规与防常数门槛投毒过滤，并辅以信息引导黑盒探针审计记忆痕迹与基准污染。

### 5.2 测试题

1. 结合本章介绍的数据清洗与过滤实践，总结一份“优质预训练文档”通常应具备哪些关键特征，并说明启发式规则、困惑度分桶与分类器分别在过滤哪类噪声？

2. 如何从语义层面对数据进行去重处理？

## 参考资料

- [Lee et al. (Google Research): Deduplicating Training Data Makes Language Models Better](https://arxiv.org/pdf/2107.06499)
- [Kandpal et al.: Deduplicating Training Data Mitigates Privacy Risks in Language Models](https://arxiv.org/pdf/2202.06539)
- [LSH数据去重](http://infolab.stanford.edu/~ullman/mmds/ch3n.pdf)
- [CCNet研究](https://arxiv.org/pdf/1911.00359)
- [FastText](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter11/FastText.py)
- [bloom过滤器](https://en.wikipedia.org/wiki/Bloom_filter)
- [Bloom Filter简化实现示例](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter11/bloom%20Filter%E7%AE%80%E5%8C%96%E5%AE%9E%E7%8E%B0)
- [最新研究（Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples）](https://arxiv.org/abs/2510.07192)
- [LLM驱动的科学研究](https://www.weforum.org/stories/2025/12/data-ai-training-synthetic)
- [LLM数据评估研究](https://arxiv.org/abs/2503.12072)
