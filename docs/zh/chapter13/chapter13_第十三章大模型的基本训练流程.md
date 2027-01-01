# 第 13 章 大模型的基本训练流程

前文已介绍模型架构、PyTorch 实现与推理加速，本章以“预训练 → 监督微调 → 偏好对齐”为主线梳理大语言模型（LLM）的常见训练流程，重点剖析 SFT 与偏好对齐。

> **课程说明**：本章补充 2025 年 CS336 课程未展开的工程实践与论文细节；预训练仅作概要梳理，复杂强化学习与推理训练将在下一章深入讨论。

## 1 本章学习目标

阅读本章后，你将建立起大语言模型从基座到助手的完整训练视角：

- 理解预训练的范式：next-token 预测目标、万亿级数据规模与 GPT-3 的里程碑意义。
- 掌握监督微调（SFT）的定位、损失掩码（Loss Masking）、主流数据格式（Alpaca / OpenAI Messages 与 ChatML 模板）及高质量专家数据的杠杆效应。
- 掌握以 InstructGPT 为代表的 RLHF 三阶段流程（SFT → Bradley–Terry 奖励模型 → PPO 强化学习），深入理解 PPO 的重要性采样、GAE 优势估计与概率比裁剪机制。
- 掌握 DPO 从 KL 正则化最优策略推导离线偏好损失的过程，熟悉 SimPO、长度归一化 DPO 与典型对齐风险（过度优化、模式坍塌、校准退化与对齐税）。

这三个阶段各有侧重：预训练通过自监督预测学习语言、知识与任务能力；SFT 用示范回复塑造指令遵循和交互行为；偏好对齐利用比较反馈进一步调整输出倾向。它们构成常见的训练路线，但不是所有模型都必须按此顺序完成的固定流程，也不保证训练后就能消除幻觉或安全风险。

## 2 机器学习的常见学习方式

理解这条训练路线，需要先区分监督学习、无监督/自监督学习与强化学习的监督信号。

### 2.1 监督学习与无监督/自监督学习

**监督学习**给定输入–输出成对样本 $(x_1, y_1), \dots, (x_n, y_n)$，以观测到的标签或示范输出作为监督目标，可使用交叉熵、均方误差等损失，目标是在最小化训练误差的同时保持泛化能力。例如图像分类需为每张猫图标注“是猫=1 / 非猫=0”，房价回归则以真实成交价为监督信号。

**无监督学习**只接收原始输入 $x$，没有标准标签，常用于聚类、降维或分布建模。**自监督学习**从数据本身构造监督目标，例如用后续 token 作为预测标签；它通常归入广义无监督学习，也常被单独讨论——大模型的自回归预训练、BERT 的 MLM 与基于数据增强构造配对的对比学习均属此类，兼具免标注的规模优势与清晰的梯度信号。

### 2.2 强化学习

强化学习（详细原理见下一章）通过智能体与环境的交互学习策略，目标是最大化期望累积回报。奖励可以即时、稠密，也可以延迟、稀疏；价值估计是常用技术，但并非所有强化学习算法都需要价值网络。

在语言模型的典型 RLHF 设定中，模型逐 token 生成回复，奖励模型通常在回复完成后给出整体分数，因此需要将序列级反馈用于各生成步骤的更新。

## 3 大模型训练的第一个阶段：预训练（Pre-training, PT）

预训练让模型从大规模语料中学习语言规律、知识和可迁移的任务能力。自回归训练形式是预测后续文本，但模型由此获得的能力并不限于机械续写；GPT-3 的上下文学习就是一个例子。

早期 NLP 广泛使用预训练词向量，随后 [ULMFiT](https://arxiv.org/abs/1801.06146)、[ELMo](https://arxiv.org/abs/1802.05365) 等工作推动了上下文表示与语言模型迁移学习。2018 年的 [GPT-1](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) 在含约 7,000 本书的 BooksCorpus 上预训练 12 层 Transformer **解码器**，再对下游任务进行有监督微调，展示了生成式预训练的有效性。

### 3.1 大模型预训练的范式

本节讨论采用 **decoder-only** 架构、以 **next-token 预测**为目标的自回归语言模型。[T5](https://arxiv.org/abs/1910.10683) 等 encoder-decoder 模型也属于预训练语言模型，但其常用的跨度去噪预训练目标与下式不同。

给定文本序列 $x = (x_1, x_2, \dots, x_T)$，单条样本的自回归负对数似然（交叉熵）损失为：

$$
\mathcal{L}_{\text{PT}}(\theta) = -\sum_{t=1}^{T} \log P_\theta(x_t \mid x_1, x_2, \dots, x_{t-1})
$$

训练时再对数据集中的样本或有效 token 聚合损失；$t=1$ 处以空前缀或序列起始标记为条件。

以“自然语言处理是人工智能的一个重要分支”为例，假设为教学演示将其切成 `自然 / 语言 / 处理 / 是 / 人工智能 / 的一个 / 重要分支`（实际切分由分词器决定）。模型依次根据前缀 `自然` 预测 `语言`，根据 `自然 语言` 预测 `处理`，以此类推。在 teacher forcing 训练中，因果注意力允许一次前向计算所有位置的预测；每个位置可见其前面的上下文，而不是必须用长度为 3 的滑动窗口。

### 3.2 大模型预训练的数据规模

预训练语料可包含网页、书籍、论文、代码、多语种文本和合成数据，通常需要抽取、去重与质量筛选。分词器可以单独训练，也可以沿用已有分词器。

公开报告中的部分模型已使用数 T 到数十 T tokens：例如 [Qwen3](https://arxiv.org/abs/2505.09388) 报告了约 **36 T tokens** 的预训练数据；[Llama 4 官方模型卡](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md) 报告 Scout 约 **40 T**、Maverick 约 **22 T**，后两者包含多模态数据。不同分词器、数据模态及重复采样方式会影响这一统计口径，不能只按 token 数比较数据质量或训练效果。

> **预训练的局限与后训练目标**：拟合语料分布并不等于优化用户满意度、事实可靠性或安全性。基座模型可以通过提示完成多种任务，但其指令遵循与安全边界往往不够稳定，后训练旨在改善这些行为。

### 3.3 GPT-3 的里程碑意义与局限

[GPT-3 论文](https://arxiv.org/abs/2005.14165) 于 2020 年 5 月公开（后发表于 NeurIPS 2020），将“少样本提示 / 上下文学习”带入主流视野，被公认为大模型时代的里程碑。

其参数量从 GPT-2 的 1.5B 一跃增至 **175B**（约 117 倍）；完整语料池约 **4990 亿 BPE token**（含过滤后 Common Crawl 约 570 GB / 4100 亿 token，以及 WebText2、Books1、Books2 和 Wikipedia），实际按配比采样训练了 **3000 亿 token**。

GPT-3 展示了规模扩大后的上下文学习能力：不更新参数，仅在提示中提供少量示例，就能完成翻译、问答与算术等任务。论文中的几个少样本结果如下：

- **阅读理解**：RACE-h / RACE-m 准确率为 **46.8% / 58.1%**（Table 3.7），仍明显落后于当时针对这些任务微调的模型。
- **翻译**：WMT’14 法语到英语为 **39.2 BLEU**（Table 3.4，使用该表注明的分词与评分方式）。
- **算术**：两位、三位和五位整数加法准确率分别为 **100%、80.4% 和 9.3%**（Table 3.9），说明能力存在明显边界。

不要将后来的 HumanEval 结果混入 GPT-3 论文：HumanEval 由 2021 年的 [Codex 论文](https://arxiv.org/abs/2107.03374) 提出，其中 Codex-12B 的 pass@1 为 **28.8%**；它是在 GPT 系列模型基础上进行代码训练的模型，并非这里的 GPT-3 175B。

**如何使用 GPT-3 与其产品短板**

GPT-3 的文本补全接口通常通过提示表达任务，例如：

```
Translate English to French:
sea otter
```

这一接口以生成后续 token 的形式执行翻译，并不意味着模型不能理解任务。但基座模型的输出仍可能不符合指令、包含事实错误或复现社会偏见。SFT 是改善指令遵循与交互行为的一条常见路径。

## 4 大模型训练的第二个阶段：监督微调（SFT, Supervised Fine-Tuning）

**监督微调（SFT）**用提示与示范回复继续训练模型，使其更稳定地采用所需的回答方式，包括多轮对话、结构化输出、工具调用和适当拒答。SFT 既可能激发已有能力，也可能学习新知识或技能，其作用取决于底座、数据与训练设置。

SFT 与偏好优化都属于**后训练（post-training）**，后训练也可包含可验证奖励强化学习等其他环节。公开方案同时使用人工数据、已有任务数据与模型合成数据；[InstructGPT](https://arxiv.org/abs/2203.02155)、[HH-RLHF](https://arxiv.org/abs/2204.05862) 和 [Tülu 3](https://arxiv.org/abs/2411.15124) 提供了不同的数据构建与训练实例。

### 4.1 SFT 的定义、损失与作用

SFT 的数据量没有固定范围：小规模实验可以使用千条示范，大规模配方也可能使用百万级样本。给定一条“提示–示范回复”样本 $(x, y)$，一种常用做法是采用**损失掩码（Loss Masking）**，仅对回复 $y$ 计算交叉熵：

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t=1}^{|y|} \log P_\theta(y_t \mid x, y_{<t})
$$

这里提示仍参与前向计算，为回复提供条件，只是不作为预测目标计入损失。在采用 PyTorch 交叉熵默认 `ignore_index=-100` 的实现中，可将相应标签设为 `-100`。多轮训练可监督所有助手轮次，也可只监督最后一轮；另一些配方对完整序列计算损失，因此回复掩码是训练选择，并非 SFT 的定义要求。

### 4.2 SFT 数据的格式

SFT 数据常用 JSON、JSONL（每行一条 JSON）或 Parquet 存储。存储格式、消息结构、序列化模板和损失掩码是不同层次的选择。以下代码块分别展示一条记录；多行展示便于阅读，写入 JSONL 时每条记录应占一行。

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

此外，**ShareGPT** 格式通常通过 `conversations` 数组搭配 `from: "human"/"gpt"` 与 `value` 表示对话，具体字段因数据集而异。

**ChatML 是序列化模板，不是上述 JSON 对象的别名**。它把消息编码成带角色和边界标记的序列，例如 `<|im_start|>user\n...<|im_end|>`。实际训练和推理应使用[与目标模型匹配的模板](https://huggingface.co/docs/transformers/chat_templating)；仅有这些标记不会自动设置 loss mask，训练代码仍需明确哪些 token 参与损失。

数据结构决定如何读取样本，示范内容与训练设置则共同决定微调效果。

### 4.3 高质量的专家演示数据对 SFT 效果至关重要

预训练和 SFT 都受数据质量、数量与覆盖面的共同影响。一些研究发现，在特定底座和评测设置下，精选的小数据集可以超过未经筛选的全量数据，但这不是“数据越少越好”的普遍规律：

- **[MergeIT](https://arxiv.org/abs/2503.00034)**：通过主题筛选与 LLM 合并构造约 **6k 条**指令数据，在 Mistral-7B-v0.3 和 LLaMA3-8B 的 LoRA 微调实验中，部分综合指标优于使用 Alpaca-52k 全量数据的基线（Table 2）。这是数据合并，不是模型权重合并。
- **[From Quantity to Quality](https://arxiv.org/abs/2308.12032)**：提出指令跟随难度指标 IFD。使用 Alpaca 约 **5%** 或 WizardLM 约 **10%** 数据，在论文的指令回答比较中取得了有竞争力的结果；并非所有知识与推理基准都同步提高。
- **[s1](https://arxiv.org/html/2501.19393v1)**：初版从 59,029 道候选题中筛出 **1,000 条**带 Gemini 推理轨迹的样本，在 Qwen2.5-32B-Instruct 上用 **16 张 H100 训练 26 分钟**。结合推理时的 budget forcing，s1-32B 的 AIME24 准确率为 **56.7%**，论文列出的 o1-preview 为 **44.6%**。这里的训练时间仅指该次 SFT，最终分数还包含推理时增加计算的收益。

数据质量研究也需要区分适用范围。Mohammed、Budach 等的 [表格数据研究](https://arxiv.org/abs/2207.14529v6) 涉及分类、回归与聚类，并比较了标签错误、缺失值、重复样本等污染对训练和测试的影响。其发现依赖具体数据集、算法和污染机制，并不能为大模型 SFT 提供统一的标签准确率阈值。更稳妥的做法是分别检查训练数据、评测标签和分布覆盖，再用目标任务实验确定清洗策略。

### 4.4 幻觉、安全调优与中期训练

**幻觉成因与知识边界失配**

大模型可能生成与事实或给定证据不符的内容，语气自信只是常见表现，并不是幻觉的必要条件。例如，要求模型解释“买方垄断”并列出参考文献时，模型既要掌握概念，也要给出真实且相关的文献；格式正确不等于引用可靠。

SFT 的交叉熵只奖励与示范 token 匹配，不会自动验证事实。若示范含有错误引用，训练会直接强化该错误；即使示范正确，当模型未能充分学习其中的长尾知识时，也可能在新问题上模仿引用格式而生成虚构条目。对于任意具体的输出，其交叉熵损失仍取决于目标 token 与预测概率。

可根据任务采用事实核验、检索增强、合适的拒答示范或正确性反馈来改善可靠性。RL 也是一种工具，但奖励必须能够识别错误，并平衡正确作答与拒答；仅存在某个内部“知道/不知道”的表征，并不保证 RL 能学会可靠校准。

需要区分另一项研究 [Quiet-STaR](https://arxiv.org/abs/2403.09629)：它在文本位置生成潜在推理，并用这些推理对后续 token 预测的帮助来构造 REINFORCE 学习信号。这一方法训练的是有助于预测的推理，而非直接核验事实真伪。

**安全调优与“过度拒绝”权衡**

安全 SFT 可以通过示范引导模型拒绝特定有害请求，所需数据量和泛化范围取决于底座、风险类别与评测方式。还应评测**过度拒绝**，例如把“如何终止 Python 进程”这类正常查询误当成有害请求。

[WildChat](https://arxiv.org/abs/2405.01470) 提供经用户同意收集并进行隐私处理的真实交互数据，其中包含有害请求与越狱尝试；它并非专门由人工撰写标准拒答的安全 SFT 集。[Tülu 3](https://arxiv.org/abs/2411.15124) 则组合安全指令数据与多种风险评测，所用 WildJailbreak 数据包含模型合成的请求和回复。日志收集、合成拒答和人工审核是不同环节，不应混为一谈。

**预训练与 SFT 的边界融合（中期训练）**

继续训练时，如果数据分布过窄或更新过强，模型可能遗忘部分原有能力；这并非仅由 SFT 样本数量决定。预训练末期也可以调整数据配比、增加高质量或目标领域语料，再进行 SFT。实践中的“中期训练”通常指连接通用预训练与后训练的过渡阶段，具体目标和边界并不统一，不能简单等同于学习率衰减。

<div align="center">
  <img src="./images/13-2-miniCPM.png" alt="MiniCPM 稳定阶段与衰减阶段的数据配比" width="800">
  <p><em>图 1. MiniCPM 稳定阶段与衰减阶段的数据配比</em></p>
</div>

[MiniCPM](https://arxiv.org/abs/2404.06395) 使用 WSD（预热–稳定–衰减）学习率计划。图中稳定阶段以通用文本与代码为主，衰减阶段加入更多高质量知识和指令数据，包括 Code SFT、UltraChat、Evol-Instruct 等。论文同时研究了学习率衰减带来的损失下降，不能仅凭下降曲线就断言是混入指令数据所致，或证明模型已经完成行为对齐。

### 4.5 SFT 数据集的构建与演进

SFT 数据可以从已有任务转换、人工编写、真实对话和模型合成等渠道获得。下面按构建方式梳理代表性项目：

- **任务模板化：FLAN。** [初代 FLAN](https://arxiv.org/abs/2109.01652) 将 **62 个**已有 NLP 数据集转换成指令任务，每个数据集人工编写 10 个模板，并按任务簇留出评测任务以检验零样本迁移。[后续 Flan Collection](https://arxiv.org/abs/2301.13688) 汇集了 **1,836 个任务**，两者的任务范围与采样设置应分别理解。
- **人工对话：OpenAssistant。** [OASST1](https://arxiv.org/abs/2304.07327) 由志愿者编写并标注多语言对话，以分叉对话树组织候选回复和质量反馈，既能构建 SFT 样本，也能提供偏好信号。
- **模型扩增：Self-Instruct 与 Alpaca。** [Self-Instruct](https://arxiv.org/abs/2212.10560) 从 **175 条**人工种子任务出发，在每次生成提示中提供 8 条任务示例，再过滤模型生成的新任务。[Stanford Alpaca](https://crfm.stanford.edu/2023/03/13/alpaca.html) 简化了该流程，以[默认 3 条示例](https://github.com/tatsu-lab/stanford_alpaca/blob/main/generate_instruction.py)提示 `text-davinci-003`，生成约 **52k 条**指令样本。两者的示例数量不同。
- **真实用户对话：Vicuna。** [初版 Vicuna](https://lmsys.org/blog/2023-03-30-vicuna/) 使用从 ShareGPT.com 收集的约 **7 万条**用户分享的 ChatGPT 对话进行微调。用户提问来自真实交互，回复仍来自模型，并不因此成为人工核验的标准答案。
- **合成多轮对话与复杂指令：UltraChat、WizardLM。** [UltraChat](https://arxiv.org/abs/2305.14233) 让模型分别扮演用户和助手，构造约 **150 万条**多轮对话；[WizardLM](https://arxiv.org/abs/2304.12244) 的 Evol-Instruct 则逐步改写种子指令，提高复杂度或覆盖面。
- **系统化后训练：Tülu 3、Nemotron-4 340B。** [Tülu 3](https://arxiv.org/abs/2411.15124) 公开了 SFT、偏好优化和可验证奖励强化学习的组合配方，但把专门的工具调用与 Agent 训练列为未来工作（§8.3）。[Nemotron-4 340B](https://arxiv.org/abs/2406.11704) 报告其对齐数据超过 **98%** 为合成数据，采用合成对话、偏好数据及迭代改进的管线；不同 Nemotron 系列的数据内容需分别查证。

多轮对话、工具调用和领域专家标注各自解决不同问题，并不是所有数据集都会按同一顺序演进。选择数据时应明确目标能力、反馈来源与验证方式，避免把不同版本或系列的做法混在一起。

## 5 大模型训练的第三个阶段：对齐人类偏好（RLHF 与 PPO）

SFT 通过示范塑造行为，偏好优化则进一步利用多个候选回复之间的比较信号。下面介绍以学习奖励模型和 PPO 为核心的经典 RLHF 路线；实际训练也可以交替进行多轮 SFT 与偏好优化。

### 5.1 偏好数据收集的挑战与隐蔽风险

偏好数据可以来自候选回复的成对比较、多个回复的排序或分别打分。**Likert 量表是评分方式，并不等同于成对二选一**。比较回复通常比从零撰写回复更容易组织，但复杂领域的核验仍可能昂贵，不能保证评估总比生成便宜。

**人群代表性与评估偏差**

[Santurkar 等（2023）](https://arxiv.org/abs/2303.17548) 使用 OpinionQA 比较模型回答与美国人口群体的问卷分布，观察到部分经人类反馈调优的模型更接近自由派、高收入和高学历群体的回答。这个结果反映特定调查与模型中的代表性差异；要确定成因，还需区分预训练数据、标注规则、标注员选择和训练方法等因素。

[Hosking 等的《Human Feedback is not Gold Standard》](https://arxiv.org/abs/2309.16349) 发现，整体偏好评分未充分反映事实性错误，语气的笃定程度也会影响评估。因此应将总体偏好与事实核验、风格、长度等维度分开检查，而不是认为高偏好分必然代表知识或推理能力更强。

**隐蔽行为迁移**

- **[潜意识学习（Subliminal Learning）](https://arxiv.org/abs/2507.14805)**：在论文的实验中，带有动物偏好的教师生成经过过滤的数字序列，用于微调学生后，仍可能传递该偏好。该效应出现在所测的同源师生设置中，不能把未在所测异源模型对中观察到效应理解为普遍不可能发生。
- **[突现性错位（Emergent Misalignment）](https://arxiv.org/abs/2502.17424)**：在生成不安全代码等窄任务上微调，可能使模型在无关问题上也产生不对齐行为。它与潜意识学习的实验设置不同，但都说明后训练评估不能只覆盖训练任务本身。

**模型作为标注员**

强模型可以生成比较反馈，降低部分标注成本；如果反馈主要来自 AI，通常称为 **RLAIF** 或 AI 反馈偏好优化。模型裁判同样可能受回答位置、冗长程度和自身风格影响，也可能漏掉事实错误，相关问题见 [MT-Bench / Chatbot Arena 论文](https://arxiv.org/abs/2306.05685)。

[Zephyr](https://arxiv.org/abs/2310.16944) 是公开实例：先用筛选后的 UltraChat 做 SFT，再将 [UltraFeedback](https://arxiv.org/abs/2310.01377) 的模型评分转为偏好对进行 DPO。人工和 AI 反馈的取舍应由任务、质量核验和成本共同决定。

### 5.2 人类反馈强化学习（RLHF）三阶段流程

**RLHF** 从人类反馈中学习奖励信号，再通过强化学习优化策略。以 [InstructGPT](https://arxiv.org/abs/2203.02155) 为代表的经典流程可以分为三步：

**阶段一：监督微调（SFT）**

先用高质量人工示范数据微调预训练底座，得到具备基本对话能力的初始基线策略 $\pi_{\text{SFT}}$，作为后续强化学习的起点与参考锚点。

**阶段二：奖励模型训练（Reward Modeling）**

奖励模型（RM）$r_\phi(x, y)$ 为提示与回复打分。一种常见实现是在语言模型主干上接标量奖励头，并从回复末位置读出分数；主干通常也参与训练，模型规模不必与策略相同。它虽然输出标量，训练目标却可以是下面的偏好排序损失，而非均方误差回归。

构造训练数据时，先对同一提示 $x$ 采样多条候选回复，由标注员两两比较得到偏好对 $(x, y_w, y_l)$（$y_w \succ y_l$ 分别代表胜出/chosen 与落败/rejected 回复），再通过 **Bradley–Terry 负对数似然损失**训练奖励模型（$\sigma(z)=1/(1+e^{-z})$）：

$$
\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Bigl[ \log \sigma\bigl(r_\phi(x, y_w) - r_\phi(x, y_l)\bigr) \Bigr]
$$

以 **InstructGPT** 为例，OpenAI 通过 Scale AI 与 Upwork 招募约 40 名标注员，围绕三大维度排序打标：

- **实用性（Helpful）**：表达清晰、准确理解意图，兼顾跨文化语义（如 `football` 不默认仅指美式橄榄球）。
- **诚实性（Honest）**：避免编造信息，并在不确定时适当表达不确定性。
- **无害性（Harmless）**：减少有害或不当内容。

这里的奖励是拟合偏好标签的相对分数，不是经过校准的事实正确率；其可靠性仍需独立评估。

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

这里 $\beta>0$ 控制 KL 惩罚强度，$x\sim\mathcal{D}$ 指从训练提示分布采样。下面用 PPO 近似优化这一目标。PPO 可以在同一批在线采样数据上进行多轮小批量更新，是经典 RLHF 的常用方法；REINFORCE 等其他策略梯度方法也可用于语言模型训练，不能将 PPO 视为唯一可行选择。

### 5.3 PPO 算法原理与大模型 RLHF 流程

[PPO](https://arxiv.org/abs/1707.06347)（近端策略优化）旨在抑制过大的策略更新。本节介绍其中的 **PPO-Clip**；原论文还讨论了自适应 KL 惩罚版本。与 [TRPO](https://arxiv.org/abs/1502.05477) 的信任域约束不同，PPO-Clip 修改的是优化目标，并不对新策略施加严格的 KL 或概率比范围约束。

**Step 1：重要性采样与优势估计**

设采集轨迹的旧策略为 $\pi_{\text{old}}$，定义新旧策略的**概率比**（重要性权重，后文始终保留 $(\theta)$ 以区别于单步即时奖励 $R_t$）：

$$
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}
$$

令 $A_t$ 为针对本轮旧策略估计并固定的优势，$\hat{\mathbb{E}}_t$ 为采样批次中有效生成位置的经验平均。概率比修正在给定状态下的动作采样分布，构成下列替代损失。它没有同时校正完整轨迹的状态访问分布，因此不能视为对任意新策略真实回报的精确重要性采样估计：

$$
L^{\text{CPI}}(\theta) = -\hat{\mathbb{E}}_t\bigl[r_t(\theta) A_t\bigr]
$$

在新旧策略相同的位置，该替代目标与标准策略梯度有相同的一阶方向。常见策略梯度损失写作 $L^{\text{PG}}(\theta)=-\hat{\mathbb{E}}_t[\log\pi_\theta(a_t\mid s_t)A_t]$；对固定旧样本进行多轮更新时，概率比目标与它并不等价。策略差距过大也会使替代近似和样本利用变差，因此需要控制更新幅度。

严格的**优势函数**定义为动作价值与状态价值之差，其中 $V^\pi(s)=\mathbb{E}_{a\sim\pi(\cdot\mid s)}[Q^\pi(s,a)]$；它是按策略加权的期望，不是对动作等权平均。PPO 中的 $A_t$ 则是旧策略优势的样本估计：

$$
A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)
$$

- $A^\pi > 0$：优于当前策略平均水准，应**提高**该动作概率。
- $A^\pi < 0$：低于平均水准，应**降低**该动作概率。
- $A^\pi = 0$：与平均水准持平，无需额外倾向。

从回报中减去不依赖当前动作的状态基线，不改变标准策略梯度的期望；合适的基线通常能降低方差。实践中常用 **[GAE（广义优势估计）](https://arxiv.org/abs/1506.02438)**。以下 $V_{\text{old}}$ 是本轮采样时冻结的价值估计：

$$
\delta_t^V = R_t + \gamma V_{\text{old}}(s_{t+1}) - V_{\text{old}}(s_t), \qquad A_t^{\text{GAE}} = \sum_{b=0}^{T-t} (\gamma\lambda)^b \delta_{t+b}^V \quad (t = 1, \dots, T)
$$

这里 $R_t$ 为即时奖励，$\gamma\in[0,1]$ 为折扣因子，$\lambda\in[0,1]$ 调节偏差与方差。若 $T$ 是真实终止步，则 $V_{\text{old}}(s_{T+1})=0$；若只是截断一段尚未结束的轨迹，应按任务定义保留末状态的自举价值。批量计算需掩码 padding，并在终止处停止递推。若从 $t=0$ 编号到 $T-1$，对应求和上限为 $T-t-1$。

**Step 2：概率比裁剪与完整 PPO 损失**

记 $r_t^{\text{clip}}(\theta) = \text{clip}\bigl(r_t(\theta), 1-\varepsilon, 1+\varepsilon\bigr)$，对未裁剪与裁剪两项取更保守的下界：

$$
L^{\text{CLIP}}(\theta) = -\hat{\mathbb{E}}_t \Bigl[ \min\bigl(r_t(\theta) A_t,\; r_t^{\text{clip}}(\theta) A_t\bigr) \Bigr]
$$

当 $A_t>0$ 且 $r_t(\theta)>1+\varepsilon$，或 $A_t<0$ 且 $r_t(\theta)<1-\varepsilon$ 时，该样本的裁剪策略项进入平坦区；朝降低替代回报的方向偏离时，仍保留更新信号。**这不保证概率比始终位于裁剪区间内**：参数共享、其他样本和辅助损失仍可能使它越界。实践中还可监控新旧策略 KL 并提前停止本轮更新。

常见实现还包含价值损失，并可加入熵奖励：

- **价值误差** $L^{\text{VF}}=\hat{\mathbb{E}}_t[(V_\psi(s_t)-\hat{R}_t)^2]$：训练 Critic，其中 $\hat{R}_t=A_t^{\text{GAE}}+V_{\text{old}}(s_t)$ 在本轮更新期间固定并停止梯度。策略损失中的优势也停止梯度。
- **可选的熵奖励** $H(\pi_\theta)=\hat{\mathbb{E}}_t[-\sum_a\pi_\theta(a\mid s_t)\log\pi_\theta(a\mid s_t)]$：鼓励分布保留多样性；有些语言模型实现将其权重设为零。

以最小化损失的符号约定，三项组合为（原 PPO 论文以最大化目标表述，符号相反）：

$$
\begin{aligned}
L^{\text{PPO}}(\theta, \psi) = & -\hat{\mathbb{E}}_t \Bigl[ \min\bigl(r_t(\theta) A_t,\; \text{clip}(r_t(\theta), 1-\varepsilon, 1+\varepsilon) A_t\bigr) \Bigr] \\
& + c_1 L^{\text{VF}} - c_2 H(\pi_\theta)
\end{aligned}
$$

这里 $c_1,c_2\geq0$。原论文 Atari 实验取 $c_1=1$、$c_2=0.01$，裁剪参数从 $0.1$ 线性衰减（Table 5）；这些不是语言模型 RLHF 的统一默认值。损失的求和/平均方式、奖励尺度和参数共享方式都会影响合适的权重。

**PPO 在大模型 RLHF 中的运行流程**

承接阶段一的 $\pi_{\text{SFT}}$ 与阶段二的奖励模型 $r_\phi(x, y)$，PPO 循环如下：

该流程包含四个常见角色：训练中的策略 $\pi_\theta$、冻结的参考策略 $\pi_{\text{ref}}$、冻结的奖励模型 $r_\phi$，以及通过价值损失训练的 Critic $V_\psi$。它们不必是四个同规模、同时驻留一张 GPU 的独立模型：价值网络可以共享主干，也可以独立部署；奖励和参考计算还可以分阶段执行或卸载。

此外，**旧策略 $\pi_{\text{old}}$ 与参考策略 $\pi_{\text{ref}}$ 不同**：前者是本轮采样策略，其对数概率可缓存下来；后者通常在整个偏好训练阶段固定，作为 KL 正则的基准。

核心执行细节分为四个步骤：

**1. 在线采样**

输入提示 $x$，固定本轮采样策略 $\pi_{\text{old}}$ 并生成回复 $y$。令 $s_t=(x,y_{<t})$、$a_t=y_t$，缓存旧策略对数概率与 $V_{\text{old}}(s_t)$，再为完整回复计算 RM 分数。这里的采样分布应与记录的概率一致；若改变温度或使用 top-p 截断，需明确如何处理采样分布与训练策略的差异。

**2. 逐 token 逆向 KL 惩罚**

为限制相对参考策略的漂移，一种常见做法是在最后一个有效回复 token 发放 RM 总分，并在每步加入对数概率比惩罚。KL 正则本身不能保证消除 reward hacking：

$$
R_t = \begin{cases}
-\beta\,\mathrm{KL}_t, & t < T, \\
r_\phi(x, y) - \beta\,\mathrm{KL}_t, & t = T,
\end{cases}
\qquad
\mathrm{KL}_t = \log \pi_{\text{old}}(a_t \mid s_t) - \log \pi_{\text{ref}}(a_t \mid s_t)
$$

给定 $s_t$，若 $a_t\sim\pi_{\text{old}}(\cdot\mid s_t)$，$\mathrm{KL}_t$ 的期望等于 $D_{\mathrm{KL}}(\pi_{\text{old}}(\cdot\mid s_t)\|\pi_{\text{ref}}(\cdot\mid s_t))$，但单个样本可以为负。该奖励在本轮 PPO 更新中固定，不是每次更新后的新策略 KL 的无偏估计。对完整回复，在未折扣且分布支持相容时，各步对数比之和的期望对应序列级 KL；也有实现把 KL 作为独立损失处理，应避免无意重复计入。

**3. 终局信号分配与优势计算**

用各步奖励 $R_t$ 和旧价值估计计算 GAE（未折扣序列目标可取 $\gamma=1$）。价值网络的输入是状态，而不是奖励。终局奖励可通过多步残差和价值估计影响前序位置，但并不保证每个位置的优势非零；传播强度还取决于 $\gamma$、$\lambda$ 和价值估计。

若改用无 Critic 的序列级策略梯度，可把整句奖励减去适当基线得到 $A=R-b(x)$，并乘在 $\sum_t\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})$ 上。这是另一种估计器，不应与 GAE 混称。把终局**即时奖励**放在末位是合理的，但把所有前序 token 的**优势**强行置零，会丢掉这些位置的直接策略梯度项。

**4. 多 epoch 裁剪更新**

对同一批采样数据进行若干轮小批量更新，由 $\exp\bigl(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\text{old}}(a_t \mid s_t)\bigr)$ 还原概率比 $r_t(\theta)$，按 $L^{\text{PPO}}$ 同步更新策略与价值网络。

本轮结束后，用更新后的策略重新采样，而不是无限重复利用旧数据。学习率、批次大小、更新轮数、$\varepsilon$ 与 KL 系数 $\beta$ 应结合奖励尺度和实际监控指标调整；若进行优势标准化，应明确统计范围并排除 padding。

## 6 离线简化：DPO 算法、变体与对齐风险

经典 PPO-RLHF 需要协调策略、价值、奖励与参考计算，并反复在线生成回复，工程开销通常高于直接在已有偏好对上训练。

**[DPO（直接偏好优化）](https://arxiv.org/abs/2305.18290)** 借由 KL 正则化目标的最优策略闭式解，省去奖励模型、价值网络与在线 RL 循环，将偏好对齐转化为简洁的离线监督学习。

### 6.1 DPO 的核心思想

DPO 将“训练 RM → 用 RL 优化策略”的两段式流程改写为对偏好对 $(x,y_w,y_l)$ 的直接优化。它的优化方向是增大好、差回复之间**相对参考策略的对数概率比差**；共享参数下的实际训练不保证每条好回复的绝对概率都增加，或每条差回复的绝对概率都降低。

[AlpacaFarm 的 Table 2](https://arxiv.org/html/2305.14387#S5.T2) 报告 DPO 与 PPO 的模拟评测胜率点估计均为 **46.8%**，这是两种方法分别相对 `text-davinci-003` 基线的评测结果，而非 DPO 与 PPO 直接对战的胜率。该表未报告 DPO 的人工评测结果，因此不能据此断言它们在人工评估中效果相同。

### 6.2 DPO 数学推导与训练流程

DPO 的核心洞见在于直接建立“RLHF 最优策略”与“隐含奖励函数”之间的解析对应（下文 $\log$ 均表示自然对数）：

**Step 1：求 RLHF 目标的闭式最优策略**

固定提示 $x$，设 $\beta>0$、奖励已给定，且策略仅在参考策略的支持集内取值。若下述配分函数 $Z(x)$ 有限，在所有这样的概率分布上优化第 5.2 节目标，可得：

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta}\,r(x, y)\right)
$$

其中 $Z(x)=\sum_y\pi_{\text{ref}}(y\mid x)\exp(r(x,y)/\beta)$。具体地，固定 $x$ 的目标可改写为 $\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi(\cdot\mid x)\|\pi^*(\cdot\mid x))$，因此在 $\pi=\pi^*$ 时达到最大值。这是概率分布空间中的解析结果，不保证有限参数的神经网络训练能达到该最优点。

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

这里通常把初始 SFT 模型作为冻结的 $\pi_{\text{ref}}$。在固定奖励的原始 RLHF 目标中，$\beta$ 是 KL 惩罚系数；在 DPO 损失中，它也缩放偏好 logit。有限数据和有限步数训练时，改变 $\beta$ 不等于直接设定一个固定的 KL 上限，应通过验证集选择。括号中的两项分别是：

- **胜出回复的相对对数概率** $\log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}$：度量当前策略对胜出回复赋予的概率相对参考策略如何变化。
- **落败回复的相对对数概率** $\log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}$：度量当前策略对落败回复赋予的概率相对参考策略如何变化。

**训练流程**

1. **离线偏好数据**：可从 SFT 模型或其他来源获得同一提示的候选回复，经人工、强模型或 RM 标注偏好对 $(x, y_w, y_l)$。
2. **序列对数概率**：分别通过 $\pi_\theta$ 与 $\pi_{\text{ref}}$ 累加逐 token 对数概率得 $\log \pi_\theta(y \mid x) = \sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})$（仅统计有效回复 token，并统一终止标记与截断规则；冻结参考模型在固定数据上的结果可预计算缓存）。
3. **反向传播迭代**：代入 $\mathcal{L}_{\text{DPO}}$ 按小批量更新 $\pi_\theta$，该离线优化阶段不需要显式 RM、Critic 或在线采样；数据准备阶段仍可能用到模型生成和打分。

### 6.3 DPO 的两种典型变体与算法对比

标准 DPO 需要参考策略的概率，但不要求训练期间一直把参考模型放在显存中：固定数据上的参考对数概率可以预计算。长度偏差也不能简单归因于“求和必然鼓励长回答”；对数概率比的增量可正可负，偏好数据本身也可能偏长。以下介绍两种改变奖励参数化的做法，其效果都需要实验验证。

**[SimPO](https://arxiv.org/abs/2405.14734)：移除参考模型并长度归一化**

SimPO 不使用参考策略的概率，改用按 token 长度 $|y|$ 归一化的平均对数概率定义隐式奖励 $r_{\text{SimPO}}(x, y) = \frac{\beta}{|y|}\log\pi_\theta(y \mid x)$，并引入目标奖励边距 $\gamma > 0$：

$$
\begin{aligned}
\mathcal{L}_{\text{SimPO}}(\pi_\theta)
= -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Biggl[ \log \sigma \Biggl(
& \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) \\
& - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma
\Biggr) \Biggr]
\end{aligned}
$$

其中 $\beta>0$ 为奖励缩放系数，$|y_w|$、$|y_l|$ 为有效回复长度。此处 $\gamma>0$ 是目标奖励边距，与 PPO 的折扣因子只是符号相同、含义不同。它将偏好 logit 为零的位置移至奖励差 $\gamma$（平均对数概率差 $\gamma/\beta$），鼓励更大的区分，但**不是保证所有样本都达到该差值的硬约束**。

SimPO 没有对固定参考策略的显式 KL 锚定，需要验证学习率、奖励尺度和边距的组合；不能仅因没有参考模型，就断言其稳定性必然低于 DPO。

**长度归一化 DPO（Length-Normalized DPO）**

一种长度归一化变体将序列总对数概率比替换为**平均每 token 对数概率比**：

$$
\begin{aligned}
\mathcal{L}_{\text{LN-DPO}}(\pi_\theta; \pi_{\text{ref}})
= -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Biggl[ \log \sigma \Biggl(
& \frac{\beta}{|y_w|} \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} \\
& - \frac{\beta}{|y_l|} \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
\Biggr) \Biggr]
\end{aligned}
$$

这个目标保留了参考策略的相对概率，但已经改变了标准 DPO 的参数化，不能直接沿用第 6.2 节“同一序列奖励与同一 KL 目标”的等价推导。尤其是奖励中的仅依赖 $x$ 的常数在分别除以不同长度后，不再必然从差值中消去。是否减轻长度偏差，要结合偏好数据和评测来判断。[Tülu 3](https://arxiv.org/abs/2411.15124) 在其配方中比较并采用了长度归一化 DPO。

从工程上看，经典 PPO-RLHF 的特点是在线采样与奖励/价值估计；标准离线 DPO 使用固定偏好对及参考概率；SimPO 进一步取消参考概率计算。模型驻留数量取决于缓存、参数共享和卸载方案，不能直接等同于算法名称，也不能仅由此推断效果上限。

### 6.4 偏好对齐的实践权衡与常见风险

**在线 RL 与离线优化的实证权衡**

在线 RL 与离线偏好优化的比较结果**高度依赖具体底座、数据与评测环境**：

- **[Xu 等人（2024）](https://arxiv.org/abs/2404.10719)**：在受控设定下发现，PPO 凭借在线策略（on-policy）主动探索优势表现胜过 DPO。
- **[Tülu 3 的受控对比](https://arxiv.org/html/2411.15124v3#S5.SS4.SSS1)**：从一版 DPO 偏好数据训练 RM，并让 PPO 使用相同的提示；DPO 直接使用偏好标签，并不使用这个 RM 打分。在该次未充分调优的设定中，PPO 平均分接近但略低于 DPO，耗时约 **28 小时 / 两节点**，DPO 约 **4 小时 / 单节点**。这是具体配置的用时，不是算法固定的速度比；该项目主要用 DPO 做偏好调优，用 PPO 做 RLVR。

> **核心警示**：不同实验设定并无绝对“孰对孰错”，这一原则同样适用于下一章的 PPO 与 GRPO——**切勿将单一论文的结论奉为金科玉律**。

**过度优化（Reward Overoptimization）**

当策略过度优化一个不完美的代理奖励时，代理得分可能继续上升，而独立评测质量反而下降。[AlpacaFarm 的 Figure 5](https://arxiv.org/html/2305.14387#S4.F5) 中，横轴是代理奖励，纵轴是各自评估器下的胜率：人类偏好与模拟偏好设置出现了先升后降的现象。

其中单一 GPT-4 裁判提示的设置在所测范围内未呈现同样的退化，但它只是标注变异较小，不能称为“无噪声”，也不意味着 GPT-4 偏好永远不会过度优化。这里的 single-prompt 指固定的**裁判提示模板**，不是只用一个用户问题。

**模式坍塌、校准退化与对齐税**

除过度优化外，偏好对齐还可能出现以下副作用：

- **多样性下降与模式坍塌（mode collapse）**：持续偏向少数高奖励输出可能降低生成多样性，但并非所有 RL 训练都会坍塌。参考 KL、熵奖励、数据与解码设置都会影响结果。
- **校准（calibration）退化**：[GPT-4 技术报告](https://arxiv.org/abs/2303.08774) 在特定多选题评测中观察到，后训练模型的概率校准比预训练模型差。这里比较的是预测概率与实际正确率，不能简单等同于回答语气，也不能推广为所有 RLHF 或 RLVR 训练必然使模型更自信地犯错。
- **对齐税（alignment tax）**：偏好微调有时会令部分通用知识或传统 NLP 基准得分轻微下滑，[InstructGPT](https://arxiv.org/abs/2203.02155) 的 PPO-ptx 通过在 RL 更新中加入预训练数据的语言建模梯度来缓解部分退化。

## 7 总结与测试题

### 7.1 课程总结

本章围绕三个常见训练环节展开：

1. **预训练**：从大规模数据中通过自监督目标学习语言、知识与任务能力；预测下一个 token 是训练形式，不是能力边界。
2. **监督微调（SFT）**：用示范数据调整回答行为，明确对话模板和监督范围，并验证事实性、安全性与原有能力是否保留。
3. **偏好对齐**：可通过奖励模型与 PPO 在线优化，也可用 DPO、SimPO 等目标训练已有偏好对。它们是不同选择，不是前者必然被后者取代的单向演进。

两类核心数学关系需要区分：PPO 裁剪限制的是继续改善样本替代目标的激励，并非硬性限制策略；DPO 的解析推导依赖指定的 KL 正则化目标和奖励参数化，改变长度归一化等设置后不能不加说明地沿用原有等价关系。

读者可根据算力预算与任务需求权衡在线 RL 与离线偏好优化；下一章将深入复杂强化学习与推理模型训练。

### 7.2 测试题

1. 为什么 next-token 预测形式不等于“模型只会机械续写”？SFT 的损失掩码又改变了什么？
2. PPO 中的旧策略与参考策略各自承担什么角色？裁剪后的概率比是否必然落在指定区间内？
3. 仅在末位发放即时奖励，与仅令末位 token 的优势非零，有什么区别？
4. DPO 推导中的配分函数为什么能抵消？分别按回复长度归一化后，还能直接声称与原目标等价吗？
5. 模型偏好得分上升时，应增加哪些检查来判断是否出现长度偏差、事实错误或过度优化？

## 参考资料

- [Improving Language Understanding by Generative Pre-Training（GPT-1）](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
- [Universal Language Model Fine-tuning for Text Classification（ULMFiT）](https://arxiv.org/abs/1801.06146)
- [Deep Contextualized Word Representations（ELMo）](https://arxiv.org/abs/1802.05365)
- [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer（T5）](https://arxiv.org/abs/1910.10683)
- [Language Models are Few-Shot Learners（GPT-3）](https://arxiv.org/abs/2005.14165)
- [Evaluating Large Language Models Trained on Code（Codex）](https://arxiv.org/abs/2107.03374)
- [Llama 4 官方模型卡](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774)
- [MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies](https://arxiv.org/abs/2404.06395)
- [Finetuned Language Models Are Zero-Shot Learners（FLAN）](https://arxiv.org/abs/2109.01652)
- [The Flan Collection: Designing Data and Methods for Effective Instruction Tuning](https://arxiv.org/abs/2301.13688)
- [OpenAssistant Conversations — Democratizing Large Language Model Alignment（OASST1）](https://arxiv.org/abs/2304.07327)
- [Alpaca: A Strong, Replicable Instruction-Following Model](https://crfm.stanford.edu/2023/03/13/alpaca.html)
- [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560)
- [Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90%* ChatGPT Quality（LMSYS Blog）](https://lmsys.org/blog/2023-03-30-vicuna/)
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
- [Enhancing Chat Language Models by Scaling High-quality Instructional Conversations（UltraChat）](https://arxiv.org/abs/2305.14233)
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
- [Human Feedback is not Gold Standard](https://arxiv.org/abs/2309.16349)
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
