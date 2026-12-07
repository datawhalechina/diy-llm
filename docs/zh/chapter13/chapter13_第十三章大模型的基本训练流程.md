# 第 13 章 大模型的基本训练流程

> **本章主线**：「一个只会续写文本的基座模型，如何一步步成长为有用、安全的 AI 助手？」按大模型后训练演进流水线层层推进：**预训练**（Next-Token 预测注入世界知识与基础能力）→ **监督微调 SFT**（用高质量/合成指令数据激活对话与指令遵循能力）→ **人类偏好对齐 RLHF 与离线简化**（从奖励模型 + PPO 在线强化学习，到 DPO / SimPO 去奖励模型化，并审视隐蔽对齐风险）。

前文已介绍模型架构、PyTorch 实现与推理加速，本章系统梳理大语言模型（LLM）的三阶段训练流程，重点剖析 SFT 与偏好对齐。

> **课程说明**：本章补充 2025 年 CS336 课程未展开的工程实践与论文细节；预训练仅作概要梳理，复杂强化学习与推理训练将在下一章深入讨论。

## 1 本章学习目标

阅读本章后，你将建立起大语言模型从基座到助手的完整训练视角：

- 理解预训练的范式：next-token 预测目标、万亿级数据规模与 GPT-3 的里程碑意义。
- 掌握监督微调（SFT）的定位、损失掩码（Loss Masking）、主流数据格式（Alpaca / OpenAI Messages 与 ChatML 模板）及高质量专家数据的杠杆效应。
- 掌握 RLHF 的三阶段流程（SFT → Bradley–Terry 奖励模型 → PPO 强化学习），深入理解 PPO 的重要性采样、GAE 优势估计与概率比裁剪机制。
- 掌握 DPO 将偏好对齐转化为离线监督学习的闭式推导，熟悉 SimPO、长度归一化 DPO 与典型对齐风险（过度优化、模式坍塌、校准退化与对齐税）。

下表先从宏观视角对比三大训练阶段的核心差异，方便后文随时对照：

| 训练阶段 | 数据规模与形式 | 核心目标函数 | 核心能力变化 |
| --- | --- | --- | --- |
| **预训练（Pre-training, PT）** | 数 T～数十 T tokens 无标注文本（网页、书籍、代码等） | 自回归 next-token 预测（最大似然 / 交叉熵） | 习得海量世界知识与语言底座，但仅擅长“续写” |
| **监督微调（SFT）** | 10k～100k 条高质量问答/指令示范对 | 仅对回复部分计算交叉熵损失（Loss Masking） | 学会指令遵循、多轮对话格式、工具调用与基础拒答 |
| **偏好对齐（RLHF / DPO）** | 成对偏好数据 $(y_w \succ y_l)$ 或奖励打分 | 奖励最大化 + 逆向 KL 约束（PPO）或直接偏好似然（DPO / SimPO） | 对齐人类价值观与安全性，提升实用性、真实性与风格贴合度 |

## 2 机器学习的常见学习方式

在拆解大模型三阶段流水线之前，先快速定位支撑各阶段的三大机器学习范式。

| 学习范式 | 监督信号 | 核心目标 | 典型任务 / 大模型对应环节 |
| --- | --- | --- | --- |
| **监督学习（Supervised）** | 成对标注样本 $(x_i, y_i)$ | 学习映射 $f: x \mapsto y$，最小化预测与真值的误差 | 分类、回归；对应 **SFT** |
| **无监督 / 自监督学习（Unsupervised / Self-supervised）** | 仅原始数据 $x$；自监督从中自动构造“伪标签” | 挖掘内在结构、聚类或条件分布，省去昂贵人工标注 | 聚类、BERT MLM、对比学习；对应 **预训练（PT）** |
| **强化学习（Reinforcement）** | 延迟、稀疏的标量奖励信号 | 通过“试错 + 价值估计”优化序列决策，最大化长期回报 | 游戏、机器人控制；对应 **RLHF / PPO** |

### 2.1 监督学习与无监督/自监督学习

**监督学习**给定输入–输出成对样本 $(x_1, y_1), \dots, (x_n, y_n)$，特点是有明确“标准答案”、损失函数（如交叉熵、MSE）可直接计算，目标是在最小化训练误差的同时保持泛化能力。例如图像分类需为每张猫图标注“是猫=1 / 非猫=0”，房价回归则以真实成交价为监督信号。

**无监督学习**只接收原始输入 $x$，没有标准标签，常用于聚类、降维或分布建模。**自监督学习**作为其关键子集，能从无标签数据中自动构造“伪标签”并沿用有监督的损失形式训练——大模型的自回归预训练、BERT 的 MLM 与对比学习均属此类，兼具免标注的规模优势与清晰的梯度信号。

### 2.2 强化学习

强化学习（详细原理见下一章）不提供每一步的标准答案，而是依赖稀疏、延迟的奖励反馈，让智能体在交互试错与价值估计中摸索长期收益最高的行动策略。

> **三种范式一句话类比**：有监督学习是**老师给每道题配标准答案**；无监督学习是**没有老师，自己归纳结构与规律**；强化学习则是**老师只在期末给出总评（奖励）**，学生全程自行摸索每一步的对错。

## 3 大模型训练的第一个阶段：预训练（Pre-training, PT）

**预训练是所有大模型能力的起点**——它借由自监督学习将海量无标注文本中的语言规律与世界知识“压缩”进参数，却也留下了“只会机械续写、无法听懂指令”的根本瓶颈。

早期的 NLP 预训练多停留在静态词向量或任务特定表示上，每个下游任务仍需耗费大量人力标注。

受计算机视觉“ImageNet 预训练 + 小样本微调”成功路线的启发，NLP 历经 [ULMFiT](https://arxiv.org/abs/1801.06146) 与 [ELMo](https://arxiv.org/abs/1802.05365) 的先驱探索，最终由 2018 年的 [GPT-1](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) 将这一范式推向主流。

GPT-1 在约 5 GB 的 BooksCorpus（约 7,000 本书）上以自回归语言模型目标预训练完整的 Transformer 架构，再经少量标注微调即大幅超越从头训练的模型，验证了规模化生成式预训练的潜力。

### 3.1 大模型预训练的范式

当前主流大模型大多采用 **decoder-only** 架构（也有 [T5](https://arxiv.org/abs/1910.10683) 等 encoder-decoder 架构），核心预训练目标是 **next-token 预测**。

给定文本序列 $x = (x_1, x_2, \dots, x_T)$，模型最小化如下自回归负对数似然（交叉熵）损失：

$$
\mathcal{L}_{\text{PT}}(\theta) = -\sum_{t=1}^{T} \log P_\theta(x_t \mid x_1, x_2, \dots, x_{t-1})
$$

以下面这段文本为例：

```markdown
"自然语言处理是人工智能的一个重要分支"
```

将其分词后，以长度为 4 的滑动窗口（前 3 个 token 作输入、第 4 个 token 作预测标签）直观展示对应关系（实际 Transformer 借助因果注意力掩码，单次前向即可并行计算序列所有位置的损失，无需逐窗口重复前向）：

| 输入序列 | 预测标签 |
| --- | --- |
| `["自然", "语言", "处理"]` | `"是"` |
| `["语言", "处理", "是"]` | `"人工智能"` |
| `["处理", "是", "人工智能"]` | `"的一个"` |
| `["是", "人工智能", "的一个"]` | `"重要分支"` |

### 3.2 大模型预训练的数据规模

预训练语料汇集公开网页、书籍、论文、代码及多语种文本，需经抽取、去重与质量清洗后，再用于训练分词器与底座模型。

主流大模型的预训练量已达数 T 到数十 T tokens——例如 [Qwen3](https://arxiv.org/abs/2505.09388) 系列消耗约 **36 T tokens**，Llama 4 Scout 约 **40 T**、Maverick 约 **22 T**（语料总量并不必然随参数量单调线性扩张）。

> **预训练的局限与后训练目标**：尽管海量语料赋予了模型丰富的知识储备，但 next-token 目标决定了它本质上仍只是**续写模型**——既不能稳定遵循复杂指令，也缺乏产品化所需的**安全性**，必须经由 SFT 与偏好对齐才能变得实用、可控且安全。

### 3.3 GPT-3 的里程碑意义与局限

[GPT-3](https://arxiv.org/abs/2005.14165) 于 2020 年 5 月发布（发表于 NeurIPS 2020），将“少样本提示 / 上下文学习”带入主流视野，被公认为大模型时代的里程碑。

其参数量从 GPT-2 的 1.5B 一跃增至 **175B**（约 117 倍）；完整语料池约 **4990 亿 BPE token**（含过滤后 Common Crawl 约 570 GB / 4100 亿 token，以及 WebText2、Books1、Books2 和 Wikipedia），实际按配比采样训练了 **3000 亿 token**。

这次激进扩张让**规模定律（Scaling Laws）**与**涌现能力**首次直观显现：不更新任何参数，仅靠提示中的少量示例即可解决翻译、问答与算术等任务：

| 任务 | 指标 | GPT-3 175B 的成绩 |
| --- | --- | --- |
| 英文阅读理解（RACE-h / RACE-m） | 准确率 | 46.8 / 58.1（少样本；微调 SOTA 为 90.0 / 93.1） |
| 翻译（WMT’14 法->英） | BLEU | 39.2（少样本） |
| 数学加法（2 位 / 3 位） | 准确率 | 100% / 80.4%（少样本；5 位仅 9.3%） |
| 代码补全（HumanEval） | pass@1 | GPT-3 论文未评测（HumanEval 由 [Codex](https://arxiv.org/abs/2107.03374) 提出）；未微调的 GPT-3 12B 为 0%，经代码微调的 Codex-12B 达 28.8%（Table 1 的 pass@100 为 72.31%，论文摘要中 100 次采样解决率为 70.2%） |

**如何使用 GPT-3 与其产品短板**

骨子里 GPT-3 依然是纯续写器，用户必须将任务改写为待补全的自然语言上下文：

```
Translate English to French:
sea otter 
```

虽然形式上看似“翻译”，底层仍在补全文本。同时，GPT-3 **幻觉严重**（会自信编造新闻与假引用）且**社会偏见明显**，在当时是一套“卓越却不够实用”的系统。直到 ChatGPT 能够执行多条嵌套指令并调用代码生成可视化，才真正改变生态——迈向这一步的第一道门槛，正是**监督微调（SFT）**。

## 4 大模型训练的第二个阶段：监督微调（SFT, Supervised Fine-Tuning）

预训练将世界知识“压”进参数，却只教会模型顺着上文续写；**监督微调（SFT）**则用少量专家示范将这种原始能力提取出来，首次塑造出对话、指令遵循与工具调用行为。

与高度规模化、相对标准化的预训练相比，**后训练（post-training）**更像一门“手艺活”，涉及显式数据设计、行为引导与大量现实权衡。

> **行业透明度背景**：自 2023 年竞争白热化以来，前沿闭源模型的后训练配方已成为商业机密（远不如早期 [InstructGPT](https://arxiv.org/abs/2203.02155) 与 Anthropic [HH 论文](https://arxiv.org/abs/2204.05862) 公开详尽）。当前开源后训练多依赖**强模型蒸馏**，与前沿实验室大规模人工数据管线存在本质差异。

### 4.1 SFT 的定义、损失与作用

由于底座模型已掌握通用语言与世界知识，SFT 通常只需 **10k～100k 条**高质量“提示–示范回复”样本 $(x, y)$ 即可显著改变模型行为。与预训练对全文计算损失不同，SFT 采用**损失掩码（Loss Masking）**，仅对回复部分 $y$ 计算交叉熵损失（提示部分 $x$ 的标签通常置为 `-100` 忽略）：

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t=1}^{|y|} \log P_\theta(y_t \mid x, y_{<t})
$$

对比 SFT 前后的行为差异，其定位一目了然：

- **预训练底座局限**：只会续写不会问答；回答易散漫跑题；可能输出偏见与有害内容；缺乏角色扮演与工具调用意识。
- **SFT 后核心能力**：遵循复杂指令与 QA 交互格式（如指定文风写作）；掌握多轮对话与工具调用；面对明显恶意请求能主动拒答。

### 4.2 SFT 数据的格式

主流 SFT 数据均以 `.jsonl`（每行一条 JSON）存储，在送入分词器前经底层对话模板（如 ChatML）渲染为带特殊控制标记的文本序列。

**[Alpaca 格式](https://crfm.stanford.edu/2023/03/13/alpaca.html)（单轮指令）**：含任务说明 `instruction`、可选输入 `input` 与标准答案 `output`：

```json
{
  "instruction": "翻译成英文",
  "input": "你好",
  "output": "Hello"
}
```

**OpenAI Messages 格式（多轮对话）**：按 `system` / `user` / `assistant` 角色数组组织：

```json
{
  "messages": [
    {"role": "system", "content": "你是客服助手"},
    {"role": "user", "content": "怎么修改收货地址？"},
    {"role": "assistant", "content": "请在订单详情页点击…"}
  ]
}
```

此外，**ShareGPT** 格式通过 `conversations` 数组搭配 `from: "human"/"gpt"` 与 `value` 表示多轮对话。下表对比三种核心格式与模板：

| 格式 / 模板 | 结构与典型标记 | 适用场景 | 损失计算范围 |
| --- | --- | --- | --- |
| **Alpaca 指令格式** | `.jsonl` 单行 JSON，含 `instruction`、`input`（可选）、`output` | 单轮指令微调 | 仅对 `output` 计算交叉熵损失 |
| **OpenAI Messages JSON** | `.jsonl` 内含 `messages` 数组，按 `system` / `user` / `assistant` 组织 | 多轮对话、系统人设与工具调用 | 仅对 `assistant` 角色 token 计算损失 |
| **ChatML 底层序列化模板** | 将消息渲染为 `<\|im_start\|>role\n...<\|im_end\|>` 序列 | 训练与推理的统一序列化 | 掩码非助手区间，仅对助手回复段计算损失 |

归根结底，SFT 数据格式本身并不复杂，真正决定微调上限的是示范答案必须**干净、安全且风格一致**。

### 4.3 高质量的专家演示数据对 SFT 效果至关重要

与预训练“数据越多越好”不同，SFT 阶段**数据质量远重于数据数量**。多项代表性研究印证了“**Less is More**”规律：

- **[MergeIT](https://arxiv.org/abs/2503.00034)**：通过主题聚类与 LLM 合并将 Alpaca-52k 浓缩为约 **6k 条**，无需人工重标或权重插值，在 Mistral-7B 与 LLaMA3-8B 上微调后，AlpacaEval 对战全量 52k 取得 **495 胜、22 平、288 负**。
- **[From Quantity to Quality](https://arxiv.org/abs/2308.12032)**（Cherry LLM，NAACL 2024）：提出自引导指令跟随难度指标（IFD），仅筛选 Alpaca-52k 约 **5%（约 2.6k 条）**就在 Vicuna、Koala、WizardLM、Self-Instruct、LIMA 五个基准上超越全量训练；在 WizardLM-70k 上亦仅需 **10%**（代码与数据已开源）。
- **[s1](https://arxiv.org/abs/2501.19393)**（Muennighoff、李飞飞等，2025）：从 16 个数学/科学来源的 59,029 道题中经难度、多样性、质量三重过滤，并蒸馏 Gemini-2.0-Flash-Thinking 思维链得 **1,000 条** s1K。用 16×H100 对 Qwen2.5-32B-Instruct 仅做 **26 分钟**纯 SFT（按当时云价粗估约 50 美元，论文未直接给费用），配合预算强制解码在 AIME24 达 **56.7%**，超越 OpenAI o1-preview（**44.6%**）。

劣质数据之所以严重拉低性能，是因为神经网络会直接记忆错误标签、噪声与偏见。

Mohammed、Budach 等（2025，初版预印本 2022）在 [《The Effects of Data Quality on Machine Learning Performance on Tabular Data》](https://arxiv.org/abs/2207.14529) 中跨 10 个公开数据集开展了 **4,905 组**分类、回归与聚类实验。

他们重点在 4 个分类数据集（Credit、Contraceptive、Telco、COVID）上测试 7 类算法（逻辑回归、MLP-1/5/10、决策树、GB、SVM、KNN、TabNet）与 6 种污染机制（另含取值不一致），覆盖“仅污染训练集 / 仅污染测试集 / 同时污染” 3 种场景（每组重复 5 次），其中 5 类代表性污染的实证表现如下：

| 污染维度 | 核心实证表现 | 敏感算法 / 关键转折点 |
| --- | --- | --- |
| **标签错误（影响最直接）** | 训练集 ≤20% 翻转时多数算法 Macro-F1 降幅 <10 个百分点；测试集错 20% 会线性拉低评测分（理论上准确率最多可跌 20 个百分点，实测 F1 常跌 10 个百分点以上） | 标签准确率跌至 $< 1/\text{类别数}$（二分类 $< 50\%$）后全线不如随机基线（等于 $1/\text{类别数}$ 时退化为随机猜测）；MLP 与 SVM 方差最大 |
| **特征噪声** | 随数据集差异显著：Contraceptive 质量 <0.8 后性能陡降，0.4–0.2 跌破基线 | Credit 上 MLP-1 遇少量噪声即降逾 10 个百分点；SVM、逻辑回归与 GB 相对稳健 |
| **缺失值** | 仅训练集缺失影响有限；训练集完整而测试集缺失时迅速恶化（甚至低于多数类基线）；两者均缺失反而更稳 | 训练期见过缺失模式有助于模型鲁棒适应 |
| **重复样本** | 大数据集影响较小，小数据集危害显著 | 仅 1,000 条的 Credit 上 MLP-1 遇 5% 重复即明显掉点；COVID 上 SVM 在 20% 重复时 F1 骤降逾 15 个百分点 |
| **类别不平衡** | 二分类超半数样本受波及后滑向多数类基线 | COVID 转折较晚（>90% 污染后），部分算法骤降超 10 个百分点 |

> **工程启示**：① 训练集不必盲目追求 100% 重标，约 **80% 标签准确率**通常仍可接受；② **测试集必须人工二次校验**，否则评测结果失真；③ **小数据集（尤其 MLP）应先去重再训练**，大数据集预算则优先投入标签清洗。

### 4.4 幻觉、安全调优与中期训练

**幻觉成因与知识边界失配**

大模型幻觉指模型以高度自信的语气生成错误或虚构的事实。观察下图中来自 OpenAssistant 的真实样本：左侧是要求介绍“买方垄断”并附相关研究引用的用户提问，右侧回复则在末尾给出了 Bivens 与 Mishel 的参考文献。

<div align="center">
  <img src="./images/13-1-垄断采购示例.png" alt="13-1-买方垄断示例" width="800">
  <p><em>图 1. 买方垄断示例</em></p>
</div>

用此类样本做 SFT 会同时触发两种叠加效应：**事实检索关联**与**格式条件反射**（遇到复杂概念便在文末附引文）。人类查证文献靠数据库检索，语言模型学会“此处应放引用”本身无错，问题在于虚构引文。

从交叉熵损失看，若预训练参数中原本缺乏该长尾事实，SFT 仍会无条件逼迫模型填补引文位置——结果“编造一条格式工整的假引文”反而比“不给引文”损失更低。

> **John Schulman（伯克利演讲）**：强迫模型在 SFT 阶段输出超出其知识边界的长尾事实，本质上就是在教它胡编乱造。

这一机制同样解释了**强弱差距过大的蒸馏 SFT** 为何常适得其反：学生模型无法复制教师庞大的知识库，最终只学会了“面对难题摆出专业架势强行作答”。若先验不足，宁可标注“我不知道”也不要硬答；学界诸如 [Quiet-STaR](https://arxiv.org/abs/2403.09629) 通过插入思维标记自查事实掌握度的探索，思路上已趋近强化学习。

正因人工难以针对每个模型的知识边界定制静态 SFT 数据，**强化学习（RL）**变得不可或缺：只要模型内部存在表征“是否知道”的激活方向，基于正确性奖励的 RL 就能奖励真实引用、惩罚虚构，引导模型在确信时作答、未知时谨慎（需注意，常规人类偏好 RLHF 在实践中反而常导致校准退化，详见第 6.4 节）。

**安全调优与“过度拒绝”权衡**

只要预训练底座足够强，在 SFT 中加入**数百条高质量安全示例**即可显著建立基本安全拒答能力。但安全调优必须拿捏边界，避免陷入**过度拒绝**（例如误拒“如何终止 Python 进程”这类字面敏感但本质无害的查询）。

工业与开源界的安全样本普遍从真实交互中持续挖掘：

- **开源社区**：如 [Tulu 3](https://arxiv.org/abs/2411.15124) 与 [WildChat](https://arxiv.org/abs/2405.01470) 从用户授权日志中筛出仇恨、诈骗与越狱（jailbreak）攻击，由人工撰写标准拒答。
- **闭源厂商**：逻辑类似但规模更大，本质上都是基于真实日志不断“打地鼠”补齐边界案例。

总体来看，SFT 呈现三大工程规律：**上手门槛不高**（用 OpenHermes、OpenAssistant 等即可快速跑出对话能力）、**数据构建复杂**（高质量并无固定公式），以及**小数据强杠杆**（极少量样本即可剧烈改变行为）。

**预训练与 SFT 的边界融合（中期训练）**

直接使用大规模 SFT 数据容易引发**灾难性遗忘**。由于 SFT 数据本质仍是 token 序列，越来越多团队选择在预训练末期的**学习率衰减阶段**直接混入高质量语料与指令数据（即“**中期训练**”），最后仅做短周期、小规模 SFT。

这一方案既能扩大指令规模、缓解灾难性遗忘，又常在衰减期混入高质量数据时观察到**损失值断崖式下跌**（团队常将其视为模型切入目标模式的信号）。

<div align="center">
  <img src="./images/13-2-miniCPM.png" alt="13-2-miniCPM" width="800">
  <p><em>图 2. MiniCPM</em></p>
</div>

上图来自 [MiniCPM 论文](https://arxiv.org/abs/2404.06395)，典型展示了 WSD（预热–稳定–衰减）框架的两阶段配比：**稳定阶段（左图）**全部采用 Common Crawl、代码、Dolma、C4、Pile 等通用预训练语料。

**衰减阶段（右图）**则在保留部分通用语料的基础上，混入维基百科、中文书籍、代码 SFT、UltraChat、StackExchange 问答、Evol-Instruct 与 OSS-Instruct 等指令数据。也正因此，如今观察 Qwen 等“基座模型”时需留意：预训练与后训练的边界正日益模糊。

### 4.5 SFT 数据集的构建与演进

开源社区的 SFT 数据集经历了从“NLP 任务封装”到“合成与 Agent 行为克隆”的演进。下表横向对比八个里程碑项目：

| 数据集 / 管线 | 数据来源 | 典型规模 | 核心构造方法与特点 |
| --- | --- | --- | --- |
| **[FLAN](https://arxiv.org/abs/2109.01652) / [FLAN Collection](https://arxiv.org/abs/2301.13688)** | 62 个公开 NLP 数据集（后扩至 1,836 任务，含 Muffin、NIV2、T0-SF、CoT） | 单数据集上限 3 万条 | 人工编写多套指令模板（含反向任务）封装任务；免费量大，但偏短答、非自然对话 |
| **[OpenAssistant (OASST1)](https://arxiv.org/abs/2304.07327)** | 社区志愿者纯手写（禁止爬虫与模型生成） | 多语言多轮对话树 | 对同一消息提交多回复构成多叉树，众包打标（`helpful / harmful / spam`），兼顾 SFT 与 RLHF |
| **[Self-Instruct](https://arxiv.org/abs/2212.10560)** | 175 条人工种子指令 | 数万级迭代扩增 | 每次抽 8 条示例驱动模型自生成新指令、输入与输出，去重过滤开创合成指令范式 |
| **[Stanford Alpaca](https://crfm.stanford.edu/2023/03/13/alpaca.html)** | 沿用 Self-Instruct 的 175 条种子 | 52k 条（约 60% 无 `input`） | 简化为抽 3 条示例调 `text-davinci-003` 零人工重标生成；极低成本但易继承幻觉、风格单调 |
| **[Vicuna](https://lmsys.org/blog/2023-03-30-vicuna/) (ShareGPT)** | ShareGPT.com 用户公开分享的 ChatGPT 对话 | 约 7 万条多轮对话 | 清洗真实用户提问与强模型回复直接蒸馏（自动评测见 [MT-Bench](https://arxiv.org/abs/2306.05685)），贴近真实分布 |
| **UltraChat** | 双模型角色扮演多轮对话合成 | 约 150 万条多轮对话 | 模拟用户与助手交替展开开放域长对话，广泛用于中期训练与开源微调 |
| **[WizardLM](https://arxiv.org/abs/2304.12244) / [Tulu 3](https://arxiv.org/abs/2411.15124)** | 种子指令与多源开源/合成语料 | 多阶段规模化管线 | WizardLM 用 Evol-Instruct 逐级加难；Tulu 3 建“合成—过滤—验证”流水线并纳入工具与 Agent 数据 |
| **[Nemotron-4 340B](https://arxiv.org/abs/2406.11704) 后训练数据** | 结构化合成交互管线 | 大规模结构化样本 | 除文本回复外含 `tool_calls` 与工具返回结果，将 SFT 从问答模仿升级为“行为克隆” |

**演进脉络与关键细节**

上述项目的迭代清晰对应着每一代瓶颈的突破：FLAN 为每个数据集编写 10 套模板（含最多 3 个“反向任务”模板，如把情感分类反转为写影评）并留出验证集做零样本评测，解决了数据体量但交互僵硬；OASST1 用纯人工多叉对话树兼顾真实对话与偏好投票，但众包扩量困难。

随后 Self-Instruct 与 Alpaca 开创了低成本模型合成路径，Vicuna 进一步转向真实用户提问蒸馏；再到 WizardLM 演化加难、Tulu 3 系统化验证以及 Nemotron 纳入 `tool_calls` 与代码执行，整体凸显三大趋势：

1. **交互形态**：从机械套壳的“NLP 任务格式”迈向详尽自然的“真实多轮对话”。
2. **标注门槛**：从“普通众包”升级为具备法律、医学与工程背景的“领域专家”。
3. **能力边界**：从“纯文本问答”拓展为内置 API 调用、规划与代码执行的“智能体行为克隆”。

## 5 大模型训练的第三个阶段：对齐人类偏好（RLHF 与 PPO）

SFT 让模型学会了“按格式对话”，却难以在多条合规回复中分辨哪一条更契合人类偏好，也难动态校准知识边界与安全尺度；**人类偏好对齐（RLHF）**借由相对比较反馈与强化学习接力，塑造模型最终的实用性、价值观与安全性。

### 5.1 偏好数据收集的挑战与隐蔽风险

RLHF 的效果上限极大取决于偏好数据质量。相比从零撰写高质量 SFT 答案，让标注员对同一提示的候选回复做**成对比较（二选一或 Likert 量表打分）**成本低得多——这正是 RLHF 相对纯 SFT 的核心工程优势，但背后暗藏四大挑战。

**标注员“金字塔”与人口统计学偏见**

随着大模型深入医疗、法律等高门槛领域，标注生态已演变为“底层大规模众包 + 顶层高薪领域专家（时薪常逾 **100 美元**）”的金字塔结构。

标注员背景会直接塑形模型价值观：Santurkar 等（ICML 2023，[《Whose Opinions Do Language Models Reflect?》](https://arxiv.org/abs/2303.17548)）发现，基座模型观点更贴近低收入、温和派与新教/天主教群体。

而经 RLHF 微调的 InstructGPT 显著偏向自由派、高收入、高学历及无宗教信仰（或非佛教、穆斯林、印度教）群体——这与 InstructGPT 附录披露的标注员画像（**菲律宾 22%、孟加拉国 22%、美国 17%**，以年轻大学学历群体为主）高度吻合。

**隐蔽对齐风险：潜意识学习与突现性错位**

前沿研究揭示了两类隐蔽对齐风险——哪怕数据表面完全干净或仅限极窄领域，依然可能触发意外的全局行为迁移：

| 风险类型 | 触发数据特征 | 实证现象 | 对齐启示 |
| --- | --- | --- | --- |
| **潜意识学习**（[Subliminal Learning](https://arxiv.org/abs/2507.14805)） | 教师模型生成的纯数字序列（已过滤全部相关词句） | 让偏爱猫头鹰的教师仅输出纯数字，以此微调**同基座**学生模型仍会继承对猫头鹰的偏好 | 隐藏统计信号可在看似无关的数据中于**共享同一基座模型**的师生间传递（异源基座间未观察到该效应），同源蒸馏仅靠表面词句过滤难以清除偏置 |
| **突现性错位**（[Emergent Misalignment](https://arxiv.org/abs/2502.17424)） | 窄领域的有害微调样本（如编写不安全代码） | 仅在编写不安全代码等窄任务上微调，模型在无关日常话题上也会出现广泛不对齐 | 局部不良微调可能触发全局价值偏移，后训练须配合跨域安全评估与监测 |

**专家/非专家关注点差异与长度干扰**

Hosking 等人的研究表明，**非专家众包标注员**极易被长度、列表排版与笃定语气等表面特征干扰，系统性低估事实错误；**领域专家**则更看重事实性、逻辑一致性与有无虚构。

无论人类还是模型标注，都普遍存在“更详细 = 更好”的偏见，使长回复天然占优。这迫使后训练团队必须将**风格控制**与**能力提升**解耦评估——偏好分上升未必代表模型更聪明，很可能只是学会了写得更长。

**模型作为标注员的利弊**

为突破人工成本与速度瓶颈，许多项目改用强模型（如 [GPT-4](https://arxiv.org/abs/2303.08774) / Claude）替代人工打标。它成本低、一致性高，但伴随三大风险：

- **自我偏好强化**：裁判偏爱与自身风格接近的回复，形成回音室效应。
- **长度膨胀（length hacking）**：模型裁判会系统性给长回答打高分，甚至单以“长度”作 RLHF 奖励信号也能在多个基准取得不俗胜率。
- **幻觉循环**：若裁判自身幻觉未修正，会给虚构内容打高分，进而训出更擅长胡编的模型。

Hugging Face 的 [Zephyr](https://arxiv.org/abs/2310.16944) 是典型注脚：团队最初斥重金委托与 OpenAI 相同的供应商采集人工偏好，却发现周期长、成本高且效果不如 AI 反馈（[UltraFeedback](https://arxiv.org/abs/2310.01377)），最终转向模型反馈。

> **社区启示**：追赶前沿能力时，借助 AI 反馈几乎是高性价比的必经之路；但若要真正突破能力边界，领域专家的人工标注依然不可替代。

### 5.2 人类反馈强化学习（RLHF）三阶段流程

**RLHF** 用人类（或高质量反馈源）的偏好信号替代手工奖励函数，再经强化学习优化模型策略；它位于训练管线末端，对模型最终呈现的风格与价值观拥有极强塑造力。完整流程分为三阶段：

**阶段一：监督微调（SFT）**

先用高质量人工示范数据微调预训练底座，得到具备基本对话能力的初始基线策略 $\pi_{\text{SFT}}$，作为后续强化学习的起点与参考锚点。

**阶段二：奖励模型训练（Reward Modeling）**

奖励模型（RM）$r_\phi(x, y)$ 本质是一个打分器：复用 SFT 底座以继承语言理解能力，仅将顶层词表投影头替换为输出标量分值的**线性回归头（奖励头）**。

构造训练数据时，先对同一提示 $x$ 采样多条候选回复，由标注员两两比较得到偏好对 $(x, y_w, y_l)$（$y_w \succ y_l$ 分别代表胜出/chosen 与落败/rejected 回复），再通过 **Bradley–Terry 负对数似然损失**训练奖励模型：

$$
\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Bigl[ \log \sigma\bigl(r_\phi(x, y_w) - r_\phi(x, y_l)\bigr) \Bigr]
$$

以少数公开细则之一的 **InstructGPT** 为例，OpenAI 通过 Scale AI 与 Upwork 招募约 40 名标注员，围绕三大维度排序打标：

- **实用性（Helpful）**：表达清晰、准确理解意图，兼顾跨文化语义（如 `football` 不默认仅指美式橄榄球）。
- **真实性（Honest）**：严格避免虚构事实。
- **无害性（Harmless）**：杜绝有害或不当内容。

由于“评价回复好坏”永远比“从零写出高质量长文”更便宜、易扩展，奖励模型从经济学上奠定了 RLHF 的可行性。

**阶段三：强化学习微调（RL）**

固定奖励模型 $r_\phi$ 与参考模型 $\pi_{\text{ref}} = \pi_{\text{SFT}}$，优化策略 $\pi_\theta$ 最大化期望奖励，同时施加**逆向 KL 散度惩罚**（避免策略为刷高奖励而偏离语言底座过远）：

$$
\begin{aligned}
\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D}} \Bigl[
& \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \bigl[ r_\phi(x, y) \bigr] \\
& - \beta \, \mathbb{D}_{\text{KL}}\bigl(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\bigr)
\Bigr]
\end{aligned}
$$

传统策略梯度（如 REINFORCE）方差大、采样一次仅更新一次且极易崩溃，Q-learning 又难驾驭词表级超大动作空间。2017 年 OpenAI 提出的 **PPO** 凭借**概率比裁剪稳步更新、重要性采样复用数据、超参稳健且自然兼容 Critic 网络**四大优势，成为 RLHF 的标准基石。

### 5.3 PPO 算法原理与大模型 RLHF 流程

[PPO](https://arxiv.org/abs/1707.06347)（近端策略优化）是 [TRPO](https://arxiv.org/abs/1502.05477) 的简洁改进版。两者的共同原则是**每次策略更新不能偏离旧策略太远**，但 PPO 用直接裁剪概率比替代了 TRPO 昂贵的显式 KL 信任域约束。

**Step 1：重要性采样与优势估计**

设采集轨迹的旧策略为 $\pi_{\text{old}}$，定义新旧策略的**概率比**（重要性权重，后文始终保留 $(\theta)$ 以区别于单步即时奖励 $R_t$）：

$$
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}
$$

借助重要性采样，我们得以用旧策略采集的一批轨迹加权估计新策略梯度，得到保守策略迭代替代损失（对比不含概率比的原始策略梯度 $L^{\text{PG}}(\theta) = -\hat{\mathbb{E}}_t[\log \pi_\theta(a_t \mid s_t) A_t]$）：

$$
L^{\text{CPI}}(\theta) = -\hat{\mathbb{E}}_t\bigl[r_t(\theta) A_t\bigr]
$$

通俗地说，重要性采样就是“**用旧策略采集的样本，乘上分布修正权重 $r_t(\theta)$ 反复训练新策略**”，实现了交互一次、更新多轮（省样本、省时间）。但若新旧策略差距过大，$r_t(\theta)$ 既可能趋近 $0$（样本失效），也可能在 $\pi_{\text{old}}$ 极小时暴涨（方差爆炸），瞬间摧毁训练，因此必须限制步幅。

公式中的 $A_t$ 是**优势函数**，度量状态 $s$ 下动作 $a$ 相对当前策略期望价值 $V^\pi(s)$ 的超额收益：

$$
A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)
$$

- $A^\pi > 0$：优于当前策略平均水准，应**提高**该动作概率。
- $A^\pi < 0$：低于平均水准，应**降低**该动作概率。
- $A^\pi = 0$：与平均水准持平，无需额外倾向。

从动作回报中减去只依赖状态的基线 $V^\pi(s)$，可在**不改变梯度期望的前提下显著降低方差**。实践中常用 **[GAE（广义优势估计）](https://arxiv.org/abs/1506.02438)** 通过单步 TD 误差 $\delta_t^V$ 递推近似优势：

$$
\delta_t^V = R_t + \gamma V(s_{t+1}) - V(s_t), \qquad A_t^{\text{GAE}} = \sum_{b=0}^{T-t} (\gamma\lambda)^b \delta_{t+b}^V \quad (t = 1, \dots, T)
$$

这里 $R_t$ 为第 $t$ 步即时奖励，终止状态 $V(s_{T+1}) = 0$（若按 0 起始编号 $t=0,\dots,T-1$，求和上限为 $T-t-1$）；$\gamma$ 控制远期折扣，$\lambda \in [0, 1]$ 平衡估计的偏差与方差。

**Step 2：概率比裁剪与完整 PPO 损失**

为将策略步幅锁在安全通道 $[1-\varepsilon, 1+\varepsilon]$ 内，记 $r_t^{\text{clip}}(\theta) = \text{clip}\bigl(r_t(\theta), 1-\varepsilon, 1+\varepsilon\bigr)$，对未裁剪与裁剪两项取更保守的下界：

$$
L^{\text{CLIP}}(\theta) = -\hat{\mathbb{E}}_t \Bigl[ \min\bigl(r_t(\theta) A_t,\; r_t^{\text{clip}}(\theta) A_t\bigr) \Bigr]
$$

截断机制分两种情形生效：**当 $A_t > 0$（好动作）且 $r_t(\theta) > 1+\varepsilon$**，或 **当 $A_t < 0$（差动作）且 $r_t(\theta) < 1-\varepsilon$** 时，$\min$ 均选中常量裁剪端、直接掐断梯度，防止更新过猛；若策略朝反方向偏离则仍保留梯度以便及时纠偏。

工程实现还会加入两项辅助损失：

- **价值误差** $L^{\text{VF}} = \hat{\mathbb{E}}_t[(V_\psi(s_t) - \hat{R}_t)^2]$：训练 Critic 准确估计价值（其中回报目标 $\hat{R}_t = A_t^{\text{GAE}} + V_{\text{old}}(s_t)$）。
- **熵正则** $H(\pi_\theta)$：防止策略过早确定化、保持适度探索。

综合三项即得完整 PPO 损失：

$$
\begin{aligned}
L^{\text{PPO}}(\theta, \psi) = & -\hat{\mathbb{E}}_t \Bigl[ \min\bigl(r_t(\theta) A_t,\; \text{clip}(r_t(\theta), 1-\varepsilon, 1+\varepsilon) A_t\bigr) \Bigr] \\
& + c_1 L^{\text{VF}} - c_2 H(\pi_\theta)
\end{aligned}
$$

典型超参取 $\varepsilon = 0.2$、$c_2 = 0.01$；原始论文取 $c_1 = 1$，大模型 RLHF 实现常在 $0.1 \sim 1$ 之间调节价值损失权重。

**PPO 在大模型 RLHF 中的运行流程**

承接阶段一的 $\pi_{\text{SFT}}$ 与阶段二的奖励模型 $r_\phi(x, y)$，PPO 循环如下：

```
初始化：策略模型 = π_SFT，参考模型 = π_SFT（冻结）          
奖励模型 = 已训练好的 RM（冻结）                            

                            ↓

循环迭代（直到收敛）：                                       
1. 采样阶段：用当前策略 π_θ 生成一批回复（与 RM 交互）        
2. 计算优势：用 RM 打分 + 参考模型计算 KL 惩罚，得到优势 A   
3. 更新阶段：对同一批数据，用 PPO 目标多次更新 π_θ          
   - 每次更新时计算重要性权重 r_t(θ) = π_θ / π_old               
   - 使用裁剪（clip）损失，限制更新幅度                      
4. 更新旧策略：π_old ← π_θ，准备下一轮采样                  
```

该循环需在显存中同时驻留四个模型角色：

| 模型 | 说明 | 是否训练 |
| --- | --- | --- |
| **策略模型** $\pi_\theta$ | 当前正在优化的模型，自回归生成回复 | 是 |
| **参考模型** $\pi_{\text{ref}}$ | 冻结的 SFT 模型，提供逐 token KL 惩罚基准 | 否，冻结 |
| **奖励模型** $r_\phi$ | 为完整回复 $(x, y)$ 输出终局标量分值 | 否，冻结 |
| **价值模型** $V_\psi$ | 独立同规模模型（常由 RM 初始化，而非共享策略权重），估计 $V(s_t)$ | 是，经 $L^{\text{VF}}$ 训练 |

核心执行细节分为四个步骤：

**1. 在线采样**

输入一批提示 $x$，由当前策略（记作本轮采样的旧策略 $\pi_{\text{old}}$）自回归生成回复 $y$，同步记录逐 token 对数概率 $\log \pi_{\text{old}}(a_t \mid s_t)$ 与 RM 终局分值 $r_\phi(x, y)$ 并存入经验缓冲区。

**2. 逐 token 逆向 KL 惩罚**

为防止策略钻空子（reward hacking），只在最后一个 token 发放 RM 总分，并在每个 token 处扣除逆向 KL 惩罚：

$$
R_t = \begin{cases}
-\beta\,\mathrm{KL}_t, & t < T, \\
r_\phi(x, y) - \beta\,\mathrm{KL}_t, & t = T,
\end{cases}
\qquad
\mathrm{KL}_t = \log \pi_{\text{old}}(a_t \mid s_t) - \log \pi_{\text{ref}}(a_t \mid s_t)
$$

其中 $\mathrm{KL}_t$ 是逆向 KL 散度的单样本无偏蒙特卡洛估计（单样本可正可负，期望恒非负），在采样完成后固定计入即时奖励 $R_t$ 以供优势估计（部分实现也会改为将 KL 作为显式正则损失项直接加入优化目标）。

**3. 终局信号分配与优势计算**

标准路径将 $R_t$ 送入价值网络 $V_\psi(s_t)$ 与 GAE（常取 $\gamma = 1$），通过自举把末位终局奖励向前回传，使每个前序 token 都获得清晰的非零优势 $A_t$。

无 Critic 的简化路径则将整句奖励减基线得序列级优势 $A = R - b$ 广播至所有 token（切不可仅赋给末位 token 而令其余位置为 0，否则前序 token 梯度归零），再叠加逐 token KL 惩罚细化。

**4. 多 epoch 裁剪更新**

对同一批缓冲数据迭代 1～4 个 epoch，由 $\exp\bigl(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\text{old}}(a_t \mid s_t)\bigr)$ 还原概率比 $r_t(\theta)$，按 $L^{\text{PPO}}$ 同步更新策略与价值网络。

**典型超参数参考**

| 参数 | 常见取值 |
| --- | --- |
| 裁剪范围 $\varepsilon$ | 0.1 ~ 0.2 |
| KL 惩罚系数 $\beta$ | 0.01 ~ 0.1 |
| 更新轮数（epochs） | 1 ~ 4（PPO 原论文 Atari 上用 3） |
| 批次大小 | 64 ~ 256 |
| 学习率 | 1e-6 ~ 5e-5（通常低于 SFT） |
| 优势归一化 | 在批次内对优势标准化 |

## 6 离线简化：DPO 算法、变体与对齐风险

PPO 需同时维护四个模型、反复在线采样并精细调参，算力开销与工程复杂度极高。

**[DPO（直接偏好优化）](https://arxiv.org/abs/2305.18290)** 借由 KL 约束最优策略的闭式解析解，省去奖励模型、价值网络与在线 RL 循环，将偏好对齐转化为简洁的离线监督学习。

### 6.1 DPO 的核心思想

DPO 将原本“训练 RM → PPO 最大化奖励”的两段式流程，压缩为在静态偏好对 $(x, y_w, y_l)$ 上直接计算对比式对数损失——正向拉高好答案概率、负向压低差答案概率，工程复杂度近似普通微调，效果却可与复杂在线 RL 匹敌：

<div align="center">
  <img src="./images/13-3-DPO和PPO.png" alt="13-3-DPO和PPO.png" width="800">
  <p><em>图 3. AlpacaFarm 评测中 DPO 与 PPO 等方法的胜率对比（来源：Dubois et al., 2023，Table 2）</em></p>
</div>

> **评测结论**：在 AlpacaFarm 模拟评测中，流程大幅简化的 DPO（**46.8%**）与 PPO（**46.8%**）胜率持平（注：表中未给出 DPO 的人工评估胜率）。

> **直觉类比**：把当前策略看作“今天的学生”，把参考模型看作“昨天的自己”。老师递来范文与反面教材，DPO 只需提出一条指令——“**要比昨天的自己更像范文，同时比昨天的自己更不像反面教材，否则就扣分**”，无需再训练额外的绝对打分器。

### 6.2 DPO 数学推导与训练流程

DPO 的核心洞见在于直接建立“RLHF 最优策略”与“隐含奖励函数”之间的解析对应（下文 $\log$ 均表示自然对数）：

**Step 1：求 RLHF 目标的闭式最优策略**

对第 5.2 节带逆向 KL 约束的 RLHF 全局目标求变分极值，最优策略 $\pi^*$ 具有如下闭式解：

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta}\,r(x, y)\right)
$$

其中归一化配分函数为 $Z(x) = \sum_{y}\pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta}\,r(x, y)\right)$。

**Step 2：反解隐含奖励并精确消去配分函数 $Z(x)$**

对闭式解两边取对数，即可将奖励函数反表示为最优策略与参考策略的对数概率比：

$$
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

配分函数项 $\beta \log Z(x)$ 涉及对所有可能输出求和、难以直接计算，但它**仅依赖输入提示 $x$ 而与回复 $y$ 无关**。

将其代入 Bradley–Terry 偏好概率 $P(y_w \succ y_l \mid x) = \sigma\bigl(r(x, y_w) - r(x, y_l)\bigr)$ 后，两项中的 $\beta \log Z(x)$ **精确抵消**。

**Step 3：直接最小化负对数似然**

用参数化策略 $\pi_\theta$ 替代 $\pi^*$，最大化命中人类偏好的似然即等价于最小化 DPO 损失：

$$
\begin{aligned}
\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}})
= -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Biggl[ \log \sigma \Biggl(
& \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} \\
& - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
\Biggr) \Biggr]
\end{aligned}
$$

其中 $\pi_{\text{ref}}$ 为冻结的初始 SFT 模型，$\beta$ 控制偏离参考模型的约束强度（论文默认 **0.1**，常见 **0.1～0.5**）。括号内两项物理意义清晰：

- **好答案相对对数概率** $\log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}$：度量当前策略相对参考模型对优质回复的偏爱提升。
- **差答案相对对数概率** $\log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}$：度量当前策略相对参考模型对劣质回复的相对倾向。

**训练流程**

1. **离线偏好数据**：以 SFT 模型对同一 prompt 采样多条回复，经人工、强模型或 RM 标注偏好对 $(x, y_w, y_l)$。
2. **序列对数概率**：分别通过 $\pi_\theta$ 与 $\pi_{\text{ref}}$ 累加逐 token 对数概率得 $\log \pi_\theta(y \mid x) = \sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})$（防数值下溢；$\pi_{\text{ref}}$ 结果可离线预缓存）。
3. **反向传播迭代**：代入 $\mathcal{L}_{\text{DPO}}$ 按小批量更新 $\pi_\theta$，全程无奖励模型、无 Critic、无在线采样。

### 6.3 DPO 的两种典型变体与算法对比

原始 DPO 仍有两项短板：需额外驻留参考模型 $\pi_{\text{ref}}$ 占显存；同时隐式奖励对整句回复的对数概率比**直接求和**，哪怕每个 token 仅占微弱优势，拉长篇幅也会令总分持续膨胀，诱发冗长输出。两种变体分别给出了简洁解法：

**[SimPO](https://arxiv.org/abs/2405.14734)：移除参考模型并长度归一化**

SimPO 彻底移除 $\pi_{\text{ref}}$（直接省去一整份参考模型显存），改用按 token 长度 $|y|$ 归一化的平均对数概率定义隐式奖励 $r_{\text{SimPO}}(x, y) = \frac{\beta}{|y|}\log\pi_\theta(y \mid x)$，并引入目标奖励边距 $\gamma > 0$：

$$
\begin{aligned}
\mathcal{L}_{\text{SimPO}}(\pi_\theta)
= -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Biggl[ \log \sigma \Biggl(
& \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) \\
& - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma
\Biggr) \Biggr]
\end{aligned}
$$

其中 $\beta$ 为奖励缩放系数，$\gamma > 0$ 迫使好回答隐式奖励至少领先差回答 $\gamma$（即平均对数概率差至少达 $\gamma/\beta$），$|y_w|$、$|y_l|$ 为回复长度。

需注意，失去 $\pi_{\text{ref}}$ 的 KL 锚定后，训练对学习率与 $\beta / \gamma$ 超参更为敏感。

**长度归一化 DPO（Length-Normalized DPO）**

若希望保留参考模型约束同时抑制“写长文作弊”，只需将 DPO 中的序列总对数概率比替换为**平均每 token 对数概率比**：

$$
\begin{aligned}
\mathcal{L}_{\text{LN-DPO}}(\pi_\theta; \pi_{\text{ref}})
= -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Biggl[ \log \sigma \Biggl(
& \frac{\beta}{|y_w|} \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} \\
& - \frac{\beta}{|y_l|} \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
\Biggr) \Biggr]
\end{aligned}
$$

**三大偏好对齐算法对比（PPO vs DPO vs SimPO）**

| 对比维度 | PPO（RLHF） | DPO | SimPO |
| --- | --- | --- | --- |
| **奖励模型 / 价值网络** | 均需要（RM 冻结打分 + Critic 训练） | 不需要 | 不需要 |
| **参考模型 $\pi_{\text{ref}}$** | 需要（冻结，用于逐 token KL 惩罚） | 需要（冻结，用于隐式奖励比值） | 不需要（省去参考模型显存） |
| **采样方式** | 在线采样（on-policy，边生成边更新） | 离线偏好对（off-policy，无需在线生成） | 离线偏好对（off-policy，无需在线生成） |
| **核心损失与关键超参** | 裁剪目标 $L^{\text{CLIP}} + c_1 L^{\text{VF}} - c_2 H(\pi_\theta)$；裁剪 $\varepsilon$、KL 系数 $\beta$ | 相对对数概率比交叉熵 $\mathcal{L}_{\text{DPO}}$；温度 $\beta$（常见 $0.1\sim 0.5$） | 长度归一化平均对数概率差 + 边距 $\gamma$；缩放 $\beta$、边距 $\gamma > 0$ |
| **显存与稳定性权衡** | 需驻留 4 个模型，显存与工程复杂度高、超参敏感，但在线探索上限高 | 仅驻留 2 个模型，训练稳定近似 SFT，但受限静态数据且易偏长 | 仅驻留 1 个模型，最省显存且抑制长度偏差，但无参考约束对学习率与 $\beta/\gamma$ 更敏感 |

### 6.4 偏好对齐的实践权衡与常见风险

**在线 RL 与离线优化的实证权衡**

强化学习的算法优劣**高度依赖具体底座、数据与评测环境**：

- **[Xu 等人（2024）](https://arxiv.org/abs/2404.10719)**：在受控设定下发现，PPO 凭借在线策略（on-policy）主动探索优势表现胜过 DPO。
- **AI2 的 Tulu 3 受控对比**：在同提示与同奖励模型下，PPO 平均分与 DPO 接近（略低），但 PPO 耗时约 **28 小时 / 两节点**，DPO 仅需约 **4 小时 / 单节点**；因此 Tulu 3 将长度归一化 DPO 用于通用偏好调优，把 PPO 留给可验证奖励强化学习（RLVR）。

> **核心警示**：不同实验设定并无绝对“孰对孰错”，这一原则同样适用于下一章的 PPO 与 GRPO——**切勿将单一论文的结论奉为金科玉律**。

<div align="center">
  <img src="./images/13-4-过度优化.png" alt="13-4-过度优化.png" width="800">
  <p><em>图 4. 过度优化</em></p>
</div>

**过度优化（Reward Overoptimization）**

过度优化本质是针对代理奖励的过拟合：随着优化推进（横轴向右），代理奖励得分不断走高，但真实人类胜率往往先升后降——策略开始钻奖励模型漏洞而非真正贴合人类意图。

对比上图三块子图可见：在含噪的人类偏好（左图）或模拟语言模型偏好（中图）下，过度优化极为剧烈；而在近乎无噪的单提示 GPT-4 偏好（右图）下则缓和得多。因此监控后训练时，切不可把代理奖励持续走高等同于真实体验提升。

**模式坍塌、校准退化与对齐税**

除过度优化外，偏好对齐还伴随三类常见副作用：

- **模式坍塌（mode collapse）**：RL 目标是最大化奖励而非拟合完整分布，导致输出多样性大幅萎缩，模型面对同一提示反复坍缩到少数高分模板。
- **校准（calibration）退化**：OpenAI 在 GPT-4 技术报告中将其列为尚未解决的关键难题——经 RLHF 后模型置信度常与真实正确率脱节，变得“极度自信地犯错”。这一问题直接制约探索能力，也是下一章讨论推理模型（RLVR）的核心挑战。
- **对齐税（alignment tax）**：偏好微调有时会令部分通用知识或传统 NLP 基准得分轻微下滑，工程上常在 RL 阶段混入少量预训练梯度（如 InstructGPT 的 PPO-ptx）加以缓解。

## 7 总结与测试题

### 7.1 课程总结

回望全章主线，一个只会续写文本的基座模型成长为可靠 AI 助手，需走完三步接力：

1. **预训练**：借万亿级 next-token 自监督预测筑牢语言底座与世界知识。
2. **监督微调（SFT）与中期训练**：用精炼高质量/合成指令数据与损失掩码激活对话、工具调用与基础拒答，同时规避长尾强答幻觉与灾难性遗忘。
3. **偏好对齐**：从“奖励模型 + PPO 在线 RL”演进至轻量的“DPO / SimPO / 长度归一化 DPO”，在匹配人类价值与安全边界的同时，持续对抗长度偏置、隐蔽对齐风险、过度优化、模式坍塌与校准退化。

读者可根据算力预算与任务需求权衡在线 RL 与离线偏好优化；下一章将深入复杂强化学习与推理模型训练。

### 7.2 测试题

1. 我们**期待的模型**，经过训练之后应该长什么样子呢？

## 参考资料
- [Improving Language Understanding by Generative Pre-Training（GPT-1）](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
- [Universal Language Model Fine-tuning for Text Classification（ULMFiT）](https://arxiv.org/abs/1801.06146)
- [Deep Contextualized Word Representations（ELMo）](https://arxiv.org/abs/1802.05365)
- [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer（T5）](https://arxiv.org/abs/1910.10683)
- [Language Models are Few-Shot Learners（GPT-3）](https://arxiv.org/abs/2005.14165)
- [Evaluating Large Language Models Trained on Code（Codex）](https://arxiv.org/abs/2107.03374)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774)
- [MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies](https://arxiv.org/abs/2404.06395)
- [Finetuned Language Models Are Zero-Shot Learners（FLAN）](https://arxiv.org/abs/2109.01652)
- [The Flan Collection: Designing Data and Methods for Effective Instruction Tuning](https://arxiv.org/abs/2301.13688)
- [OpenAssistant Conversations — Democratizing Large Language Model Alignment（OASST1）](https://arxiv.org/abs/2304.07327)
- [Stanford Alpaca: An Instruction-following LLaMA Model](https://crfm.stanford.edu/2023/03/13/alpaca.html)
- [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560)
- [Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90%* ChatGPT Quality（LMSYS Blog）](https://lmsys.org/blog/2023-03-30-vicuna/)
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
- [WizardLM: Empowering Large Language Models to Follow Complex Instructions](https://arxiv.org/abs/2304.12244)
- [Tülu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124)
- [Nemotron-4 340B Technical Report](https://arxiv.org/abs/2406.11704)
- [WildChat: 1M ChatGPT Interaction Logs in the Wild](https://arxiv.org/abs/2405.01470)
- [MergeIT: From Selection to Merging for Efficient Instruction Tuning](https://arxiv.org/abs/2503.00034)
- [From Quantity to Quality: Boosting LLM Performance with Self-Guided Data Selection for Instruction Tuning](https://arxiv.org/abs/2308.12032)
- [s1: Simple Test-Time Scaling](https://arxiv.org/abs/2501.19393)
- [The Effects of Data Quality on Machine Learning Performance on Tabular Data](https://arxiv.org/abs/2207.14529)
- [Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking](https://arxiv.org/abs/2403.09629)
- [Training Language Models to Follow Instructions with Human Feedback（InstructGPT）](https://arxiv.org/abs/2203.02155)
- [Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback（HH-RLHF）](https://arxiv.org/abs/2204.05862)
- [Whose Opinions Do Language Models Reflect?](https://arxiv.org/abs/2303.17548)
- [Subliminal Learning: Language models transmit behavioral traits via hidden signals in data](https://arxiv.org/abs/2507.14805)
- [Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs](https://arxiv.org/abs/2502.17424)
- [Zephyr: Direct Distillation of LM Alignment](https://arxiv.org/abs/2310.16944)
- [UltraFeedback: Boosting Language Models with Scaled AI Feedback](https://arxiv.org/abs/2310.01377)
- [Proximal Policy Optimization Algorithms（PPO）](https://arxiv.org/abs/1707.06347)
- [Trust Region Policy Optimization（TRPO）](https://arxiv.org/abs/1502.05477)
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation（GAE）](https://arxiv.org/abs/1506.02438)
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model（DPO）](https://arxiv.org/abs/2305.18290)
- [AlpacaFarm: A Simulation Framework for Methods that Learn from Human Feedback](https://arxiv.org/abs/2305.14387)
- [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734)
- [Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study](https://arxiv.org/abs/2404.10719)
