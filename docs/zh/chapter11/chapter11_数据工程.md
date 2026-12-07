# 第 11 章 数据工程

在前面的课程中，我们主要在训练数据已给定的前提下，讨论了架构设计、优化方法、分词技术与规模扩展；从本章开始，我们将转向一个更根本的问题：**语言模型究竟应该用什么数据来训练？**

现实中的 LLM 研发表明，**数据往往比模型结构本身更关键**。主流基础模型几乎都会公开架构与训练流程，却对训练数据的具体构成高度保密——数据的收集、清洗、过滤与配比直接决定了模型能学到什么、学不到什么，而数据的长尾特性最终定义了模型在真实世界中的能力边界。

<div align="center">
  <img src="./images/11-1-数据工程与大模型训练.png" alt="数据工程与大模型训练" width="800">
  <p><em>图 1. 数据工程与大模型训练</em></p>
</div>

> **数据的长尾特性**：常见样本在训练语料中高频出现，而专业领域或罕见场景的样本在单一类别中占比极低；但由于这类少见样本的种类极为庞大，它们共同决定了大语言模型能力的覆盖范围与泛化边界。

## 1 本章学习目标

学习完本章，应该能明白这些问题：

- 数据获取途径有哪些？
- 数据智能筛选、处理的方法有哪些？


## 2 数据获取

无论是**Llama 3**还是**DeepSeek**，他们不仅开源权重，甚至公开架构细节，**但唯独对数据闭口不谈**。除了商业机密和法律风险外，更因为**数据清洗和配方** 才是现代LLM的核心。

- **预训练（Pre-training）**：主要来源于大规模原始语料（如 Common Crawl 网页抓取、书籍与维基百科等），规模通常达**万亿级 Token（约 3T–15T）**。核心目标是学习自然语言的统计规律、语法结构与广泛世界知识，奠定通用语言建模能力（本章重点）。

- **中期训练（Mid-training）**：来源于严格筛选的高质量文本，突出 **STEM 类数据**（数学、代码）与**长上下文文档**，规模一般为**百亿至千亿级 Token**。核心目标是在保持通用能力的同时，定向强化推理、数学、代码与长文本理解，衔接预训练与后训练。

- **后训练（Post-training）**：以**人工构造或标注数据**为主，涵盖指令微调（SFT）、多轮对话与人类偏好反馈（如 RLHF）。核心目标并非扩展知识规模，而是引导模型遵循指令、进行安全且有帮助的交互，并在行为上与人类价值观对齐。

### 2.1 训练数据

当今被广泛采用的数据与训练标准，并非凭空产生而是在长期实践与不断试错中逐步演化而来的。

1. **BERT**

BERT的预训练并非简单地“堆数据量”，而是有明确的数据结构假设。其训练语料来自BooksCorpus约8亿词和英文维基百科约25亿词，两者的共同特点是**包含大量长、连续、自然形成的文档级文本**。
在维基百科中，仅使用正文段落并刻意剔除了列表、表格和标题等结构化内容，以避免干扰语言的自然上下文流动，这一选择直接服务于BERT的核心目标——学习跨句甚至跨段的语义依赖关系。

> **思考：为什么 BERT 强调文档级语料，而非随机打乱的句子级语料？**
>
> 相比诸如 Billion Word Benchmark 这类将句子随机打乱的语料，BERT 的双向 Transformer 需要连续的文档级上下文才能学习跨句与跨段语义依赖；短句或被打乱的句子会明显削弱语义表示能力。

2. **GPT-2从网页中“淘金”**

早期的语言模型训练多依赖**单一、高质量但规模有限的语料**，例如图书和维基百科。虽然网络数据覆盖面广，但噪声严重直接使用会影响模型效果。为此，OpenAI提出了一种巧妙的**启发式数据筛选方法**：

- WebText数据集构建：并非直接抓取整个网络，而是从**Reddit**社区精选外部链接。
- 筛选标准：仅收录那些出现在获得至少**3个赞** 的帖子中的链接对应网页。
- 设计逻辑：如果至少有3个用户认为该链接有价值，那么该网页被认为具有一定可信度从而有效排除了大量垃圾广告和低质量内容。

> 这一策略在保证网络数据规模的同时有效提升了数据质量，为大规模语言模型训练奠定了早期经验基础。

3. **GPT-3规模化与多样性**

随着模型规模不断扩大，单一的数据源已经无法满足训练需求，GPT-3引入了**更大规模、更复杂的数据策略**：

- **Common Crawl的引入**
  Common Crawl爬取整个互联网的网页，为语言模型提供海量原始文本。虽然覆盖面广，但其中存在大量噪声。

- **GPT‑3 的质量控制策略**
  为了从庞大的Common Crawl数据中提取高价值语料，OpenAI采用了三步处理流程：

  - **基于分类器的质量过滤**：以WebText等高质量语料为正例、原始Common Crawl为负例训练逻辑回归分类器，并基于打分按Pareto分布概率重采样，从原始抓取数据中筛选高质量文档。
  - **模糊去重**：在文档级使用MinHashLSH（Spark实现）进行数据集内及跨数据集模糊去重，避免模型过度记忆重复内容并减少测试集污染。
  - **混入精选高质量语料**：补充WebText2、Books1、Books2和英文维基百科，构成最终训练混合语料。

> **核心结论**：GPT-3 的实践表明，单纯追求数据规模不足以训练出高性能模型；在保持海量语料的同时做好**质量过滤、模糊去重与多样性配比**，才是提升泛化能力的关键。

4. **The Pile 开源多样化语料集**

在GPT-3发布后，EleutherAI社区于2020年底开源了**The Pile**（约825 GiB），为开源社区提供与GPT-3训练语料多样性相媲美的预训练数据集：

- 数据由22个高质量子语料组成，涵盖ArXiv科研论文、GitHub代码、StackExchange问答、技术邮件等多元领域。
- 这种做法不仅保留了网络文本的规模优势，还系统补充了学术、专业和对话文本，显著提升了开源模型（如GPT-Neo/GPT-J/Pythia）对不同任务和领域的适应能力。

5. **近期大语言模型训练数据来源**
  - **OLMo 2训练数据**

<div align="center">
  <img src="./images/11-2-预训练数据来源.png" alt="预训练数据来源" width="800">
  <p><em>图 2. 预训练数据来源</em></p>
</div>

**1)预训练阶段**

包含大量通用文本，这个阶段目的建立模型的通用语言理解和基础知识能力。
  - **数据占比**：占总训练计算量的**90%–95%**。
  - **数据组合**：约**3.9 万亿 tokens**，其中超过95%来源于网页文本。

    - **DCLM-Baseline**：提供基础网页文本，占大部分。
    - **StarCoder**：提供高质量代码数据，剔除了低星项目和非文本文件。
    - **其他来源**：包括学术论文、arXiv（STEM论文）、OpenWebMath 和Algebraic Stack（数学与证明）、Wikipedia（百科知识）。

**2)中期训练阶段**

数据占比是占总训练计算量的**5%–10%**，**数据组合**为注入特定领域知识并强化数学能力，这个阶段目的是提升模型在特定领域的推理、数学和专业能力。

<div align="center">
  <img src="./images/11-3-中期训练数据来源.png" alt="中期训练数据来源" width="800">
  <p><em>图 3. 中期训练数据来源</em></p>
</div>

  - **高质量网页**：从DCLM中筛选得分最高的7%数据，以及FineWeb指标高的内容。
  - **课程数据**：包括FLAN指令数据、Stack Exchange问答数据、学术论文和 Wikipedia。
  - **数学增强**：约107 亿 tokens，包括TuluMath（合成数学题）、TinyGSM-MIND（合成数学对话）、MathCoder2（合成书籍）。

**3)后训练阶段**

<div align="center">
  <img src="./images/11-4-后期训练数据来源.png" alt="后期训练数据来源" width="800">
  <p><em>图 4. 后期训练数据来源</em></p>
</div>

该阶段的目标是提升 OLMo 2 在指令遵循、人类偏好对齐以及数学推理等高可靠性任务上的表现，采用 **Tülu 3 框架**下的三阶段多策略对齐流程：

- **SFT（监督微调）**：在 OLMo 2 7B/13B 中使用约 93.9 万条（939,344；1B/32B 采用进一步过滤后的约 86.6 万条版本）指令微调混合数据。其中约 28.5 万条基于 PersonaHub 方法合成（覆盖数学、代码与指令遵循），其余来自 WildChat、FLAN v2、Aya、Evol CodeAlpaca 等公开数据集。
- **DPO（直接偏好优化）**：从涵盖多个模型家族的二十余个不同规模模型池以及 OLMo 2 自身 SFT 模型中采样候选回答，借鉴 UltraFeedback 流程由 GPT-4o 进行偏好打分，构建 OLMo 2 专属偏好数据集（UltraFeedback 本身仅作为提示来源之一），对齐模型输出与人类偏好。
- **RLVR（基于可验证奖励的强化学习）**：在数学等具有客观正确答案的任务上，使用 GSM8K、MATH 等数据集进行强化训练，显著提升推理结果的稳定性与正确性。

- **Qwen3训练数据集**

Qwen3 预训练语料**总规模达到约 36 万亿 tokens**（几乎是 Qwen2.5 的两倍），覆盖 **119 种语言和方言**，整个预训练分为三个阶段：

**1) 通用预训练阶段（Stage 1）**

在第一阶段，模型在**超过 30 万亿 tokens** 的通用网页文本与多语种语料上，以 4,096 上下文长度进行训练，旨在建立坚实的通用语言能力与世界知识基础。

为提升基础语料质量，团队除互联网文本外，还从大量 PDF 文档中提取结构化文本：先用微调后的 **Qwen2.5‑VL** 视觉‑语言模型识别 PDF 内嵌文字，再通过 Qwen2.5 基础模型进行清洗与质量提升，获得高质量训练 `tokens`。

**2) 推理强化阶段（Stage 2）**

第二阶段的重点转向**高质量知识密集型内容**，显著提高科学、技术、工程、数学（STEM）、逻辑推理、编程等数据的占比，额外补充约 **5 万亿**高质量 tokens。除精选真实语料外，还利用**特定领域专家模型**合成训练数据：

  - 使用 `Qwen2.5‑Math` 生成数学问题及解析语料；
  - 使用 `Qwen2.5‑Coder` 生成代码示例和程序语料；
  - 生成教科书式文本、问答对等丰富推理语料。

**3) 长上下文预训练阶段（Stage 3）**

第三阶段重点**扩展长文本处理能力**：使用数千亿高质量**长上下文语料**（结合 RoPE 基频调整等技术），将上下文长度从 4,096 tokens 扩展到 32,768 tokens。

**4) 后训练阶段**

预训练完成后，Qwen3 采用独立的**四阶段后训练流程**（长思维链冷启动 → 推理强化学习 → 思考模式融合 → 通用强化学习），结合真实与合成数据完成指令遵循、多步推理及人类偏好对齐。

#### 代表性大模型预训练 / 后训练数据管线对比

| 模型 / 数据集 | 数据规模 | 阶段划分 | 核心清洗与配比策略 |
| :--- | :--- | :--- | :--- |
| **GPT-3** | 海量 Common Crawl 过滤语料 + 精选语料 | 单阶段预训练 | 逻辑回归分类器 + Pareto 概率重采样 + MinHashLSH 去重 + 混入精选语料 |
| **The Pile** | 约 825 GiB | 开源多领域混合语料 | 22 个高质量子语料（ArXiv、GitHub、StackExchange 等）系统性互补 |
| **OLMo 2 & Tülu 3** | 预训练约 3.9T + 中期 107 亿数学增强 + 约 93.9 万条 SFT | 预训练 → 中期训练 → 后训练（SFT/DPO/RLVR） | DCLM 网页打底 + 顶部 7% 精选与合成数学强化 + PersonaHub/DPO/RLVR 多策略对齐 |
| **Qwen3** | 约 36T tokens（119 种语言与方言） | 通用(30T) → 推理强化(5T) → 长上下文 → 四阶段后训练 | Qwen2.5-VL 解析 PDF 清洗 + 专家模型合成数理/代码 + RoPE 扩至 32K + 思考模式融合 |

**合成数据已成为加速模型训练、增强稀缺与长尾场景泛化能力的重要手段。** 其作用可类比于教师精心设计的练习题——虽不完全等同于真实考试情境，却能在可控环境中系统训练逻辑推理与解题能力。当前大语言模型呈现出清晰的数据分工：

- **基础预训练阶段**：主要依赖大规模真实世界文本，学习语言结构、世界知识与统计共现规律；
- **指令对齐与后训练阶段**：高度依赖合成数据，由专家模型或规则系统生成高质量指令—响应样本，训练指令遵循、多步推理与人类偏好对齐。

> **核心结论**：“真实数据奠基、合成数据精调”的数据协同范式，已成为现代大模型训练流程中的关键组成部分。

**为什么流行用大模型生成的数据去训练另一个模型？**

不同大模型在学习`语言规律`与`逻辑关系`时往往呈现出相似的模式。借助成熟大模型生成示范答案或解题模板，相当于为新模型提供高质量的学习样本，主要带来两方面收益：

1. **提供高质量示例**：生成数据通常逻辑清晰、表达自然，比随机抓取或拼凑的网页文本更利于学习推理与问答能力。
2. **节省人工标注成本**：无需投入大量人力编写与审核，即可低成本获得结构化、多样化的训练样本。

> **类比理解**：这就像让“有经验的老师”（大模型）用示范题指导“新学生”（新模型）学习，帮助新模型更快、更稳地掌握复杂任务，同时降低时间与标注成本。

### 2.2 特殊领域数据

通用网页文本，比如维基百科、新闻、社交平台的交流记录等，只能让模型掌握基础常识和日常语言模式。要让模型真正“聪明”，能够解决复杂问题、进行逻辑推理或掌握专业知识，就需要引入一些高质量、专业化的数据源，覆盖逻辑推理、科学知识、编程、数学等领域。

1. **代码**

**来源与特点**
GitHub是目前最大的开源代码平台，包含各种编程语言、项目类型和应用场景，但是直接clone全仓库不可取，原因是大量非代码文件（文档、图片等）会增加噪声，且存在重复内容或模板代码会影响模型多样性学习，自动生成代码和低质量仓库可能引入错误模式。

**处理方式**

- **去重**：删除重复代码片段或相似仓库，确保数据多样性。
- **许可证过滤**：解析每个仓库的 License，避免训练使用未授权的代码。
- **质量筛选**：剔除自动生成代码、空仓库或没有 README 的低质量项目。

**作用与意义**

- **写代码能力**：模型可以生成、补全、调试和优化代码。
- **逻辑推理能力**：研究显示，训练在代码上的模型，在多步骤推理、问题分解和抽象思维方面能力显著增强。
- **示例**：Python 算法实现、SQL查询优化、数学公式计算等都能从代码数据中学到模式和结构。

2. **书籍**

**意义**

- 书籍通常提供比网页更长的上下文，叙事连贯、结构完整。
- 有助于模型学习：

  - **长文本理解**：追踪情节、推理人物动机或逻辑关系。
  - **故事逻辑**：理解事件顺序、因果关系和论证链条。

**版权**

公版书：如Gutenberg项目提供的经典书籍，版权明确、安全可用；
非公版书籍：如Books3数据集，可能来源于影子图书馆，存在版权风险。

**使用提示**

- **优先使用公版或授权书籍**，既保证法律合规，又确保高质量文本。
- 可以对书籍进行**章节拆分、段落标注**，便于模型学习上下文关系。
- 示例：小说、科普书、专业教材等，尤其适合训练长上下文理解和叙事生成能力。

3. **数学与科学**

**ArXiv论文**

提供经过LaTeX转换的高密度科学文本，包括公式、图表和结构化推理内容，适合训练模型的：

  - **科学理解能力**：学习术语、概念和推理方法。
  - **专业问答能力**：解决科学、技术、工程、数学等问题。

**StackExchange问答**

- 问答形式天然适合**指令遵循训练**。
- 每个问题通常附带最佳答案、评论和多步推理过程，有助于模型：
  学习问题拆解与推理流程；
  提升生成准确、清晰回答的能力。

**使用注意**

对科学数据可进行**公式解析、文本清洗、问题-答案对齐**，提升训练效果，可结合ArXiv与StackExchange，让模型既掌握**理论知识**，又具备**实战问题解决能力**。

**总结**

| 数据类型  | 来源                  | 核心价值                  | 注意事项                  |
| ----- | ------------------- | --------------------- | --------------------- |
| 代码    | GitHub              | 提升逻辑推理、多步骤问题处理、代码生成能力 | 去重、License解析、剔除低质量仓库 |
| 书籍    | Gutenberg、公版书       | 长文本理解、故事逻辑、连贯叙事       | 避免版权风险，优先授权或公版书       |
| 数学与科学 | ArXiv、StackExchange | 专业知识、科学推理、指令遵循        | 解析公式、清洗文本、对齐问答        |

> **核心结论**：通用文本教模型“看世界”（认识事物与日常常识），特殊领域数据教模型“理解世界”（分析问题与推理判断）；两者结合，才能让模型具备应对复杂任务的能力。

### 2.3 数据安全问题

在大模型的数据工程中，**安全问题是无法回避的雷区**。不处理好这些问题，可能会导致法律风险、模型偏差，甚至被攻击者利用。

1. **版权困境**

**现状**：
几乎所有互联网内容，即便没有明确声明版权，也默认受到保护包括博客、新闻、书籍、代码等。训练大模型使用这些内容，可能涉及版权问题。

**合理使用**：
AI公司通常给出一些合理的解释：
模型不是简单复制内容，而是从大量文本中学习**统计规律和语言模式**；
输出的是生成文本，而不是直接再现训练数据的原文，
比如OpenAI和其他大模型公司在法庭上主张训练属于合理使用的一部分。

**风险**：

- 各大新闻机构如《纽约时报》正在对OpenAI提起版权诉讼，如果败诉则AI训练可能需要大量购买版权许可，成本显著上升。
- 对开发者的启示：使用有版权的数据进行训练或微调时，要特别注意授权，优先选用公版、开源或自有数据。

2. **数据投毒**

**概念**：
数据投毒指攻击者在公开数据源中注入特定“恶意触发模式”或错误信息，当这些数据被抓取并用于训练时，模型可能学习到错误行为或生成不安全输出。

**实例**：

- 维基百科或论坛帖子中，攻击者可能插入恶意文本或虚假信息。
- 即便有数据回滚机制，一些恶意内容已经被CommonCrawl等爬虫抓取，进入训练集。

**影响**
模型可能生成带偏见或错误的回答，这在一些高风险领域（如医疗、金融、法律）可能导致严重后果。

**应对策略**：

- 数据清洗与过滤：移除明显异常或恶意内容；
- 数据验证：对关键领域数据进行人工或半自动审核；
- 持续监控：训练后对模型输出进行安全评估。

> **核心结论**：大模型训练中的核心安全隐患主要包括**版权风险、数据投毒与爬虫协议合规**。

### 2.4 互联网数据清洗

互联网数据常用的数据清理方法包括：

- **启发式（规则）**

通过人工设计的规则依据文本表面特征过滤网页噪声（如 C4 数据集的清洗策略）。该方法实现简单、计算效率高，适合数据清洗的早期预处理；但规则覆盖面有限，容易误删代码、诗歌等非典型文本。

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

上述核心流程先移除表格、代码块与列表等非正文标签，再以“句末标点完整”和“段落至少 3 句”两条规则滤除标题、导航栏及碎片文本。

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

- **基于模型困惑度的文本质量清洗数据**

一种常用的文本质量筛选方法是利用**n‑gram模型或预训练语言模型**计算文本的**困惑度（Perplexity）**，核心思想是：

- **低困惑度文本** 通常语法正确、语义合理，质量接近百科级，有助于减少训练噪声。
- **高困惑度文本** 可能包含乱码、语法错误或不连贯内容。

**优点**：提高语料质量，减少模型训练中的噪声；保留规范书面语，适合对文本质量要求高的场景。

**缺点**：可能丢失长尾、口语化或创新表达；降低数据多样性。

**实践**：
CCNet通过语言模型困惑度对文本质量进行自动评估，利用低困惑度文本更符合自然语言分布的特性，实现了无需人工规则的大规模多语言文本清洗。
- [CCNet研究](https://arxiv.org/pdf/1911.00359)发现，不同语言的困惑度分布差异显著：

  - 一些语言困惑度分布峰值很高，而另一些语言困惑度分布分散。
  - 这种差异主要与训练语言模型时的维基百科语料量有关，而不是高质量内容不足。

因此，对多语言语料库**需要为每种语言单独设置困惑度阈值**。

阈值选择采用分位数策略：CCNet 为每种语言计算困惑度三分位点，将候选语料等分为 `head`（困惑度最低、最接近维基百科）、`middle` 和 `tail` 三个桶。它不直接按分数删除文本，而是交由下游按质量与规模需求选用（若优先保证质量，应保留 `head` 或 `head + middle`，而非仅保留中间部分）。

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

核心流程分为两步：先截断至最大长度并用参考语言模型计算 $\text{PPL} = \exp(\text{Loss})$，再在**各语种的候选网页语料**上统计 33.33% 与 66.66% 三分位点，将文档划入 `head` / `middle` / `tail` 三桶。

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

上述简易 CCNet 的核心原理在于：高质量自然语言符合语法与语义规律，语言模型更易预测，困惑度较低；而乱码、广告或非自然文本偏离语言分布，困惑度显著升高。

> **为什么示例选用轻量级 GPT-2（`distilgpt2`）？**
>
> `distilgpt2` 便于快速演示基于困惑度的质量打分流程。尽管它对中文困惑度的绝对值不够精确，但在“语言内分位校准”框架下仍能有效区分自然文本与明显噪声，适合概念验证（真实大规模工程则按语种单独训练 KenLM）。

## 3 数据智能筛选

研究各类基于模型的数据筛选算法——即通过训练分类器或其他预测模型来对数据进行智能筛选，展示这些基础方法在不同筛选任务中的广泛应用，并探讨几种高效的策略。

<div align="center">
  <img src="./images/11-6-原始数据与处理后的数据关系.png" alt="原始数据与处理后的数据关系" width="800">
  <p><em>图 6. 原始数据与处理后的数据关系</em></p>
</div>

其中给定某些目标数据 $T$ 和大量原始数据 $R$ ，从 $R$ 中找出与 $T$ 相似的子集 $T'$ 。

### 3.1 数据过滤

当原始数据量很大比如Common Crawl网络数据，而且我们希望既得到高质量信息又保持处理速度时，直接用大型模型并不划算，下面介绍3种高效的数据处理方法：

1. **KenLM**

- **Kneser–Ney 平滑**：一种经典的 `n-gram` 平滑方法，利用低阶 n-gram 的分布信息通过插值与概率重分配调整高阶 n-gram，从而缓解零概率问题并改善长尾 n-gram 估计。
- **困惑度筛选与工具实现**：训练时先通过最大似然估计统计各 `token` 频率并估计条件概率，再据此计算句子困惑度——困惑度越低说明语言模型预测越可靠，越适合保留。开源工具 **KenLM** 支持大规模 n-gram 模型的高效训练、查询与困惑度计算。

> **局限性**：某些高阶 n-gram 组合在语料中极少出现甚至未出现，概率估计不可靠；且随着 $n$ 增大，需要存储与计算的 n-gram 数量呈指数级膨胀（维度灾难）。

2. **FastText**

FastText 是一种高效线性文本分类器，通过词嵌入降维显著减少参数并加速推理，同时结合 `n-gram 词袋` 增强局部词序表示，并用 `哈希映射` 控制特征维度。

> **FastText 处理流程**：文本 → n-gram → 哈希桶（索引映射到 embedding） → embedding → 掩码平均池化 → 线性分类。

**n-gram词袋以及哈希映射解释**

**n-gram是把文本拆成连续的n个词的组合。**

举例文本："I like AI"

- **1-gram**：["I", "like", "AI"]
- **2-gram**：["I like", "like AI"]
- **3-gram**：["I like AI"]

**n-gram词袋**就是把这些n-gram当作特征向量，统计它们在文本里出现的次数：

| n-gram    | 出现次数 |
| --------- | ---- |
| "I"       | 1    |
| "like"    | 1    |
| "AI"      | 1    |
| "I like"  | 1    |
| "like AI" | 1    |
|"I like AI"| 1    |

**每个维度对应一个n-gram。**

当文本很大时，n-gram的数量可能爆炸因为存储每个n-gram非常浪费内存，**哈希映射**的思路是：

- 不存n-gram的完整词表，而是用一个哈希函数把n-gram映射到固定数量的桶（bin）里。
- 不同的n-gram可能映射到同一个桶即哈希冲突可以接受，LLM仍能学习到规律。

举例假设我们只准备**8个桶（0~7）**，用简单哈希映射：

```python
import zlib

n_grams = ["I like", "like AI", "I", "like", "AI"]
num_bins = 8
# 使用确定性 CRC32 哈希（避免 Python 内置 hash() 跨进程随机化）
hashed = [zlib.crc32(g.encode("utf-8")) % num_bins for g in n_grams]
print(hashed)  # 输出：[4, 0, 1, 3, 7]
```

> 即便不同n-gram即单个token或者连续几个token组成的特征向量映射到同一个桶，也不会影响整体模型学习。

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

实现要点在于用确定性 CRC32 哈希将 n-gram 映射到 `1..num_buckets`（避开 `padding_idx=0`），并在前向传播时对非填充位执行**掩码平均池化**，防止变长批处理中的填充位稀释文本表征。

<details>
<summary>展开查看完整模块代码（约 101 行，含 n-gram 提取、Dataset 与 collate_fn）</summary>

```python
import zlib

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
    def __init__(self, texts, labels, num_buckets=num_buckets, ngram=ngram):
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

> **完整可运行训练与推理脚本**：参见 [FastText.py](./FastText.py)。

输出示例
> 输入文本: I hate this product
>
> 预测概率: 正面=0.0136, 负面=0.9864
>
> 预测类别: 负面

这里的演示语料规模极小、哈希桶数量较少（仍存在一定哈希冲突），因此模型泛化能力有限；通过改用确定性哈希（CRC32）、为填充位保留专用索引 `padding_idx=0` 并固定随机种子，可以确保批处理结果无填充污染且跨进程完全可复现。

3. **DSIR**

<div align="center">
  <img src="./images/11-7-DSIR处理.png" alt="DSIR处理" width="800">
  <p><em>图 7. DSIR处理</em></p>
</div>

用低成本的统计特征近似语言分布，通过重要性重采样实现大规模语料的分布对齐，是一种无监督数据选择方法。

-  目标数据集 $D_p$
   规模较小但质量高的数据集比如维基百科，用于刻画我们希望语言模型最终学习到的目标分布 $\tilde{p}(x)$ 。
-  候选数据池 $D_q$
   规模巨大、来源广泛但质量参差不齐的数据集合比如网页抓取文本，近似服从候选分布 $\tilde{q}(x)$ 。
- **核心目标为重要性重采样**
   对候选池中的每个样本 $x \in D_q$ ，估计其在目标分布与候选分布下的近似密度比 $w(x) = \frac{\tilde{p}(x)}{\tilde{q}(x)}$  ，其中 $w(x)$ 衡量样本 $x$ 与目标分布的“相似程度”。

   - $w(x)$ 较大：样本在目标分布中较常见，而在候选分布中相对稀有 → **更值得保留**。
   - $w(x)$ 较小：样本偏离目标分布，或在候选数据中常见 → **降低采样概率或丢弃**。

> **核心结论**：DSIR 的本质是用一个小而干净的目标数据集定义“好文本”的统计分布，再按重要性密度比从海量原始数据中无监督重采样。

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

算法先用哈希 n-gram 分别拟合目标分布 $\hat{p}$ 与候选分布 $\hat{q}$，再在对数空间累加密度比 $\log \hat{p} - \log \hat{q}$（空样本置为 $-\infty$ 以免出现空乘积误判），最后用 Gumbel Top-k 实现无放回采样。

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

> **规模提示**：上述极小示例仅用于演示 DSIR “估计 $\tilde{p},\tilde{q}$ → 计算 $\log w(x)$ → Gumbel 重采样”的完整计算流程；真实工程通常在千万级以上语料与 $10^4\sim 10^6$ 哈希桶上运行。

#### 数据质量过滤方法对比

| 过滤方法 | 核心原理 | 计算成本 | 优缺点 |
| :--- | :--- | :--- | :--- |
| **启发式规则**（如 C4） | 基于 HTML 标签、标点与长度等表面规则筛查 | 极低（正则 / DOM 解析） | 速度快、适合早期粗洗；易误删代码与诗歌等非典型文本 |
| **困惑度过滤**（CCNet / KenLM） | 用参考语言模型计算 PPL，按语种三分位分桶（`head`/`middle`/`tail`） | 低至中（KenLM 极快，神经 LM 较高） | 无需人工规则、适配多语言；偏向规范书面语，可能损失口语与长尾表达 |
| **模型分类器**（FastText） | 哈希 n-gram 词袋 + 线性分类器区分正负例打分 | 低（线性模型 + 固定哈希桶） | 吞吐极高、可按目标语料定制；依赖正负样本选取，存在哈希冲突与过拟合风险 |
| **重要性重采样**（DSIR） | 估计目标与候选哈希 n-gram 密度比 $w(x)=\tilde{p}(x)/\tilde{q}(x)$，Gumbel Top-k 采样 | 低（轻量统计特征 + 对数空间计算） | 无监督实现分布对齐、保留多样性；依赖特征粒度，小样本下估计方差较大 |

### 3.2 数据去重

在大规模语言模型的数据工程中，原始语料普遍存在大量重复与近重复文本，必须经过系统性去重处理：

- **训练效率与泛化提升**：[Google 研究团队（Lee et al., 2021）](https://arxiv.org/pdf/2107.06499)指出，去重能大幅降低模型的逐字记忆（verbatim memorization），并在相同甚至更少的训练步数下取得不逊于甚至优于未去重数据的验证集困惑度。
- **隐私风险缓解**：[后续隐私安全研究（Kandpal et al., 2022）](https://arxiv.org/pdf/2202.06539)进一步发现，语言模型复现训练样本的概率与样本在训练集中的重复次数呈**超线性关系**，严格去重可显著缓解成员推断与训练数据提取风险。

**哈希映射的效率与冲突代价**

在大规模数据处理中，`哈希函数`常用于将高维或高基数文本压缩至固定哈希空间以降低存储与计算开销，但不同对象映射到同一哈希值会产生`哈希冲突`：

- **去重任务（精确哈希 / 布隆过滤器）**：哈希冲突会带来单侧的**假阳性误判**——把原本不重复的样本误判为重复并丢弃（不会产生假阴性）。
- **无符号特征计数场景**：冲突会导致桶计数偏高（仅当配合随机符号哈希等机制时才可消除内积估计的系统偏差）。因此需结合数据规模合理选择哈希位数与桶数量，将冲突概率控制在可接受范围内。

接下来介绍3种去重算法：

1. **精确去重**

精确去重基于完全一致的匹配原则，即对每一个数据样本（如一条文本）计算一个确定性的标识符（例如字符串本身或其哈希值），并通过比较标识符是否相同来判断样本是否完全一致（例如“hi”和“hi”会得到相同的标识）。
对于具有相同标识的样本仅保留其中一个，其余样本被移除。该方法实现简单、计算效率高，能够有效消除完全重复的数据样本，但无法识别语义相同或高度相似的重复内容例如轻微改写、格式变化或局部修改的文本。
```python
import mmh3
def exact_deduplication():
    # 原始数据
    items = ["Hello", "hello", "hello there", "hello", "hi", "bye", "🤔", "🤔"]
    print("原始数据:")
    print(items)

    # 使用 128 位哈希进行精确去重（若不依赖第三方库，也可使用标准库 hashlib.sha256(item.encode("utf-8")).digest()）
    seen_hashes = set()
    deduped_items = []
    for item in items:
        h = mmh3.hash128(item)
        if h not in seen_hashes:
            seen_hashes.add(h)
            deduped_items.append(item)
    print("\n去重处理以后:")
    print(deduped_items)
if __name__ == "__main__":
    exact_deduplication()
```

> **工程提示**：大规模网页语料去重切勿使用 32 位哈希（如 `mmh3.hash`，值域仅 $2^{32}\approx 4.29\times 10^9$）。
>
> 根据生日悖论，32 位哈希在约 7.7 万条独立文档时已有 50% 概率冲突，在 $10^8\sim 10^9$ 级语料上会错误丢弃数百万乃至数亿条唯一文档。精确去重应至少采用 64 位，工业界通常使用 128 位（`mmh3.hash128`）或 256 位哈希（`hashlib.sha256`）。

2. **[bloom过滤器](https://en.wikipedia.org/wiki/Bloom_filter)**

<div align="center">
  <img src="./images/11-8-Bloom Filter示意图.png" alt="Bloom Filter示意图" width="800">
  <p><em>图 8. Bloom Filter示意图</em></p>
</div>

`Bloom Filter`不存储对象本身，而是使用 $k$ 个独立哈希函数将对象映射到长度为 $m$ 的位数组中并置 1；查询时需所有对应位均为 1 才判定“可能出现过”。

插入 $n$ 个元素后，其假阳性概率近似为 $p \approx (1 - e^{-kn/m})^k$，当 $k^* = \frac{m}{n}\ln 2$ 时假阳性率最小。

> **关键结论**：增加哈希函数数量能否降低假阳性率，取决于**每元素分配的位数 $m/n$**（而非绝对样本量）：当 $k < k^*$ 时增加 $k$ 可降低假阳性率；一旦 $k > k^*$（或位数组相对于元素数过小导致过多位被置 1），继续增加哈希函数反而会使假阳性率上升。

**示例分析：判断单词是否出现过**

假设我们有一组单词：

```text
items = ["cat", "dog"]
```

并准备一个**长度为 8 的位数组**：

> bit_array = [0, 0, 0, 0, 0, 0, 0, 0]

使用**两个简单哈希函数**：

- hash1(word) = len(word) % 8
- hash2(word) = (sum(ord(c) for c in word)) % 8

Step1 表示单词 "cat"

- hash1("cat") = 3 % 8 = 3 → 设置`bit_array[3] = 1`
- hash2("cat") = (99+97+116) % 8 = 312 % 8 = 0 → 设置`bit_array[0] = 1`

> bit_array = [1, 0, 0, 1, 0, 0, 0, 0]

Step2 表示单词 "dog"

- hash1("dog") = 3 % 8 = 3 → `bit_array[3]` 已经是1，不变
- hash2("dog") = (100+111+103) % 8 = 314 % 8 = 2 → 设置`bit_array[2] = 1`

> bit_array = [1, 0, 1, 1, 0, 0, 0, 0]

Step3 查询新单词 "bird"

- hash1("bird") = 4 % 8 = 4 → 查询`bit_array[4] = 0`
- hash2("bird") = (98+105+114+100) % 8 = 417 % 8 = 1 → 查询`bit_array[1] = 0`

> 由于**至少有一个位置为0**，Bloom Filter可以确定"bird"**一定没出现过**，这是“一票否决”特性。

Step4 查询另一个新单词"god"

- hash1("god") = 3 % 8 = 3 → 查询`bit_array[3] = 1`
- hash2("god") = (103+111+100) % 8 = 314 % 8 = 2 → 查询`bit_array[2] = 1`

> 两个位置都为1则Bloom Filter判断"god"**可能出现过**，但实际上"god"并未出现在items = ["cat", "dog"]中，这也就是**假阳性**（误判）。

> **完整可运行代码**：参见 [Bloom Filter 简化实现示例](./bloom%20Filter简化实现)。

3. **局部敏感哈希（LSH）**

LSH的核心目标是：**在大规模文本集合中，快速找出相似文档，而无需对所有文档两两计算相似度**，整个流程可以拆成三个核心步骤：

**Step1 特征提取从文本到集合**

为了计算相似度，我们首先需要把文本量化为集合`k-Shingling`：

  - 将文本切分为长度为k的连续片段，例如文本`"今天天气很好"`分为连续两个字（字符级 2-shingle）为一组`{"今天", "天天", "天气", "气很", "很好"}`。
   - **原理**：如果两个文本相似，它们会共享很多相同的词组。
   - **数学表示**：
      文档A → 集合 $S_A$ ，文档B → 集合 $S_B$ ，相似度衡量**Jaccard相似度**。

      Jaccard 相似度定义为：

$$
J(A,B) = \frac{|S_A ∩ S_B|}{|S_A ∪ S_B|}
$$

它衡量两个集合的重叠程度，取值范围为 [0, 1]。

**Step2 MinHash降维生成签名**

当集合规模过大、直接比较开销过高时，可用定长“MinHash 签名”代替原集合。它将 k-shingling 集合经多个哈希函数映射为定长数字向量（每维取该哈希下的最小值），近似保持文本间的 Jaccard 相似度。

> **核心特性**：两个集合的 MinHash 值相等的概率 ≈ 它们的 Jaccard 相似度。

1). **随机排列**，将所有可能的词项随机排序。

2). **取最小值**，对集合 $S$ 中的词项，找到在随机排列中序号最小的那个元素，它的序号或哈希值就是MinHash值。

3). **生成“签名向量”**，使用 $n$ 个不同随机排列（或不同哈希函数），得到长度为 $n$ 的签名向量：

$$
\text{Signature}(S) = [h_1(S), h_2(S), ..., h_n(S)]
$$

> 优点：比较两个长度为100的签名向量相较于比较10万词集合快得多。

**Step3 LSH分桶过滤**

即便有了“签名向量”，如果文档数百万两两比较仍然很慢LSH用**分桶策略**进一步加速。

**核心思想**：
将“签名向量”切分为 $b$ 个**band组**，每band包含 $r$ 行。
规则：**只要两个文档在任意一个band中完全一致，就将它们投入同一个“桶”**，成为候选相似对。

假设两个文档对应集合的Jaccard相似度为 $s$ 。根据MinHash的性质任意一个哈希函数在两个文档上的取值相等的概率为 $s$ ，将MinHash签名划分为 $b$ 个 band，每个band包含 $r$ 行则：

1). 一个band全匹配的概率： $P_\text{band} = s^r$ .

2). 一个band不匹配的概率： $1 - s^r$ .

3). 所有b个band都不匹配的概率： $(1 - s^r)^b$ .

4). **至少有一个band匹配的概率（候选相似对）**： $P_\text{collision} = 1 - (1 - s^r)^b$ .

LSH中band级别的匹配概率，用的不是一个新的相似度，而是整体相似度 $s$ 的概率。这里的不同band之间的匹配事件是相互独立，这些公式描述了LSH中典型的S型碰撞概率曲线，用于区分高相似度与低相似度文档。

> 这就是LSH的**S型曲线**效果：
>
> - **低相似度文档**：几乎不碰撞。
> - **高相似度文档**：碰撞概率接近1。

**调整阈值**

<div align="center">
  <img src="./images/11-9-bank与相似度关系.png" alt="band与相似度关系" width="800">
  <p><em>图 9. band 与相似度关系（固定签名总长度 n = b × r = 100 时不同 b 值对应的碰撞概率 S 曲线）</em></p>
</div>

- **增加r**（保持 $b$ 不变）：提高单个band的全匹配门槛，使只有高相似度文档才可能发生碰撞，阈值右移。
- **增加b**（保持 $r$ 不变，或固定签名总长度 $n=b\times r$ 使 $r=n/b$ 同步减小，如图 9 中 $n=100$ 所示）：增加发生碰撞的“尝试次数”，使较低相似度文档也可能成为候选，阈值左移。

**三步分工合作**

| 阶段            | 解决的问题          | 核心代价                 |
| ------------- | -------------- | -------------------- |
| **特征提取** | 文本 → 数学集合      | 空间占用大                |
| **MinHash**   | 压缩集合，保持相似度     | 估计误差                 |
| **LSH**       | 避免全量对比，实现亚线性搜索 | 少量漏检 |

> **特征提取构建集合，MinHash压缩集合，LSH快速筛选候选相似对**。

**MinHash 签名与 LSH Band 匹配核心逻辑**

```python
def minhash_signature(S: Set[str], n_hash: int):
    """使用 n_hash 个随机种子为 shingle 集合生成定长 MinHash 签名。"""
    return [min(mmh3.hash(x, seed) for x in S) for seed in range(n_hash)]

def lsh_candidate(sigA, sigB, b: int, r: int) -> bool:
    """将签名切分为 b 个 band（每组 r 行），任一 band 完全一致即成为候选相似对。"""
    for i in range(b):
        start = i * r
        if sigA[start:start + r] == sigB[start:start + r]:
            return True
    return False
```

上述核心函数先将文本 shingle 集合压缩为长度为 $n = b \times r$ 的 MinHash 签名，再按 band 切分做精确比对；只要任一 band 完全一致即命中候选对，进而进入精确相似度校验阶段。

<details>
<summary>展开查看完整可运行代码（约 57 行，含 k-Shingling、Jaccard 对比与中文示例）</summary>

```python
import mmh3
from typing import List, Set

# 文本 → k-Shingling
def text_to_set(text: str, k=2) :
    """
    k-shingling，将文本转为集合
    """
    return {text[i:i+k] for i in range(len(text) - k + 1)}

def jaccard(A: Set[str], B: Set[str]):
    return len(A & B) / len(A | B)

# 示例文本
text1 = "今天天气真好，我很想出去散步"
text2 = "今天天气很好，我想去散步"
A = text_to_set(text1)
B = text_to_set(text2)
print("真实Jaccard相似度:", jaccard(A, B))

# MinHash
def minhash_signature(S: Set[str], n_hash: int):
    """
    为集合生成MinHash签名
    """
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

#### 大规模去重方法对比

| 去重方法 | 匹配粒度 | 内存占用与误判特征 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **128-bit 精确哈希** | 文档 / 段落完全一致 | 内存中等（存全部 128 位哈希值）；冲突概率极低，近乎零假阳性、无假阴性 | 网页精确去重、数据清洗流水线前置去重 |
| **Bloom Filter** | 精确存在性查询 | 内存极低（仅维护 $m$ 位 bit 数组）；单侧假阳性 $p \approx (1 - e^{-kn/m})^k$、零假阴性 | 内存受限的超大规模流式精确去重 |
| **MinHash + LSH** | 近似 / 模糊文本相似 | 内存低至中（定长签名向量 + 分桶索引）；存在少量假阳性与漏检（由 $b, r$ 曲线权衡） | 海量网页近重复清洗与防测试集污染 |

## 4 数据相关研究

### 4.1 训练数据安全

Anthropic 与英国人工智能安全研究所（UK AISI）、艾伦·图灵研究所等机构合作的[最新研究](https://arxiv.org/abs/2510.07192)揭示了 LLM 在数据安全方面的脆弱性：**“模型中毒”门槛远低于预期**。

- **核心实验发现**：在 6 亿至 130 亿（600M–13B）参数规模模型上，仅需约 **250 份恶意文档**即可稳定植入“遇到特定触发词即输出乱码”的拒绝服务型后门，且所需样本数与模型规模及训练数据总量基本无关。
- **研究边界**：作者同时指出，该规律能否推广到更大规模模型或更具危害性的后门（如敏感数据泄露）目前尚不明确。

> **核心结论**：单靠扩大训练语料规模无法自然稀释投毒风险，必须在 LLM 训练前对数据来源进行严格审计与防御性过滤。

### 4.2 数据可用性与合成科学数据

在[`LLM`驱动的科学研究](https://www.weforum.org/stories/2025/12/data-ai-training-synthetic)新范式中，数据不再只是历史世界的被动记录，而正演化为可被主动设计、生成与验证的研究资源。

- **因果可信的合成空间**：通过自动化物理实验平台与受物理定律约束的计算模拟体系（如大型定量模型 LQM），研究者得以构建具有因果可信度、全流程可追溯且在既有文献中尚不存在的合成数据空间。
- **突破研发瓶颈**：依托数字孪生与虚拟实验（如虚拟患者、分子交互模拟、复杂系统仿真），有效突破传统研发在成本、周期与历史数据偏见方面的结构性限制。

> **核心趋势**：科研与产业竞争的重心正从“谁拥有更多既有数据”，转向“谁能持续、可靠地生成高价值合成数据”，推动生命科学、金融系统建模与智能制造等领域的范式跃迁。

### 4.3 数据评估与大模型记忆行为

<div align="center">
  <img src="./images/11-10-数据评估大模型记忆行为.png" alt="数据评估大模型记忆行为" width="800">
  <p><em>图 10. 数据评估大模型记忆行为</em></p>
</div>

在最新的[LLM数据评估研究](https://arxiv.org/abs/2503.12072)中，针对训练数据透明度不足的问题，**信息引导探针**提出了一种无需访问模型内部权重或输出概率分布的高效“黑盒”审计方法。该方法基于`香农信息论`：

$$
\mathrm{Surprisal}(w_t)
= -\log P_{\text{ref}}(w_t \mid h_t)
$$

其中：

- $P_{\text{ref}}(w_t \mid h_t)$ 由一个**外部开源参考模型**（论文中使用如 `bert-base-uncased` 等开放模型，而非待测黑盒闭源大模型本身）在上下文表示 $h_t$ 下给出，从而在无需访问待测黑盒模型权重与概率分布的前提下评估各 token 的可预测性；
- $w_t$ 表示文本中待评估并在构造探针时将被**掩码（`[MASK]`）的高信息量关键 token**（如特定人名、地名、专有术语或罕见词）；
- $\mathrm{Surprisal}(w_t)$ 表示在**香农信息论框架下**，参考模型在给定上下文 $h_t$ 时对 $w_t$ 的“惊奇度 / 信息量”——数值越大，说明仅凭常规语言上下文越难以猜出该 token。

> **为什么聚焦高信息量 token？**
>
> 人名、专有名词与领域术语位于语言分布的长尾区域，候选空间大、先验概率低，但一旦出现便能大幅消除句子语义的不确定性。换言之，模型仅凭常规语言能力通常能判断“此处应出现什么类型的词”，却很难猜中“具体是哪一个”——异常精准的还原往往指向记忆痕迹。

- **探针构造与检测**：用参考模型筛选高 Surprisal token，在保持上下文不变时将其替换为 `[MASK]` 构造**完形填空式（cloze）重构探针**，测试待测黑盒模型能否以显著高于随机或语言先验的准确率还原该词，从而统计评估记忆痕迹。
- **实验表现**：在版权内容识别（小说、新闻）与数据污染检测（评测基准泄露）任务中，该方法相比传统前缀补全策略具有更高的判别精度，且对安全过滤机制更具鲁棒性，支撑合规审计、版权保护与评测真实性验证。

> **边界说明**：信息引导探针并不直接证明模型存储了完整训练样本，而是提供了一种在“黑盒”条件下检测异常记忆行为的统计证据。

#### 数据安全与隐私检测对比

| 对比维度 | 数据投毒（250 文档实验） | 信息引导黑盒探针 |
| :--- | :--- | :--- |
| **核心问题** | 评估预训练阶段植入恶意后门所需的样本量门槛 | 在无法访问权重与概率分布时审计训练数据记忆与污染 |
| **技术机制** | 注入含特定触发词的恶意样本，诱导模型输出乱码（拒绝服务后门） | 用外部开源参考模型计算 $\mathrm{Surprisal}(w_t) = -\log P_{\text{ref}}(w_t \mid h_t)$，掩码高信息量词构造完形填空探针 |
| **主要结论** | 600M–13B 模型仅需约 250 份恶意文档即可植入后门，与数据总量基本无关 | 在版权识别与评测基准污染检测上优于前缀补全，且对安全过滤更具鲁棒性 |
| **工程启示 / 边界** | 必须前置数据源审计与防御性过滤；更大模型及敏感信息泄露型后门仍待验证 | 提供黑盒条件下的统计证据，而非模型存储完整训练样本的直接证明 |

## 5 总结与测试题

### 5.1 课程总结

与早期“端到端一次性训练”的范式不同，现代大语言模型的数据工程贯穿于目标各异、相互衔接的三个阶段：

- **Pre-training（预训练）**：以万亿级多样化真实语料与系统清洗/去重奠定通用语言建模与世界知识底座；
- **Mid-training（中期训练）**：注入高密度 STEM、代码、数学合成与长上下文语料，定向强化复杂推理与长文本能力；
- **Post-training（后训练）**：依托指令微调（SFT）、偏好对齐（DPO/RLHF）与可验证奖励强化学习（RLVR），最终塑造模型的可用性、可靠性与安全性。

### 5.2 测试题

1. 虽然对优质数据有概念，但尚未具体讨论其实际形态，比如优质文档应该具备什么特征？

2. 如何从语义层面对数据进行去重处理？

## 参考资料

- [Lee et al. (Google Research): Deduplicating Training Data Makes Language Models Better](https://arxiv.org/pdf/2107.06499)
- [Kandpal et al.: Deduplicating Training Data Mitigates Privacy Risks in Language Models](https://arxiv.org/pdf/2202.06539)
- [LSH数据去重](http://infolab.stanford.edu/~ullman/mmds/ch3n.pdf)
- [CCNet研究](https://arxiv.org/pdf/1911.00359)
- [FastText](./FastText.py)
- [bloom过滤器](https://en.wikipedia.org/wiki/Bloom_filter)
- [Bloom Filter简化实现示例](./bloom%20Filter简化实现)
- [最新研究（Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples）](https://arxiv.org/abs/2510.07192)
- [LLM驱动的科学研究](https://www.weforum.org/stories/2025/12/data-ai-training-synthetic)
- [LLM数据评估研究](https://arxiv.org/abs/2503.12072)
