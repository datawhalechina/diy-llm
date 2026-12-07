# 第 12 章 评估与基准测试

评估的核心问题是：**给定一个固定的模型，它到底有多“好”？**

这看似是一个简单的打分问题，实则是一个深刻且复杂的系统性工程。评估不仅决定了我们如何衡量当前模型的性能，更在根本上塑造了未来模型的发展方向。本章将从表象出发，深入剖析评估的本质、方法、挑战与陷阱。

## 1 本章学习目标

学习完本章，应该能明白这些问题：
- 大模型评估中，我们到底在评估什么？
- 评估方法有哪些？

## 2 简介

当你打开任何一个大语言模型（LLM）的评测网站或论文时，你首先看到的是什么？

### 2.1 基准测试分数 (Benchmark Scores)

这是最直观、最普遍的评估形式。各大模型发布时，都会在一系列标准化基准上报告其得分。例如：

<div align="center">
  <img src="./images/12-1-Deepseek-R1的基准性能.png" alt="Deepseek-R1的基准性能" width="800">
  <p><em>图 1. Deepseek-R1的基准性能</em></p>
</div>

[Deepseek-R1 论文 Figure 1 报告的基准性能](https://arxiv.org/pdf/2501.12948)，展示了 Deepseek-R1 在 AIME 2024、Codeforces、GPQA Diamond、MATH 500 等基准上的性能。

<div align="center">
  <img src="./images/12-2-llama4的基准性能.png" alt="llama4的基准性能" width="800">
  <p><em>图 2. llama4的基准性能</em></p>
</div>

[Llama 4 Behemoth 预览版（尚在训练中）的基准性能](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)，Meta 在其官方发布博客中展示了该模型内部最佳运行在 MMLU-Pro、MATH-500、GPQA Diamond 等多个基准上的阶段性表现。

<div align="center">
  <img src="./images/12-3-OLMo的基准性能.png" alt="OLMo的基准性能" width="800">
  <p><em>图 3. OLMo的基准性能</em></p>
</div>

[Allen AI 团队在技术报告中展示的 OLMo-2-32B 模型的基准性能](https://allenai.org/blog/olmo2-32B)，主要在 MATH、MMLU、DROP 和 GSM8k 等基准上进行评估。

大部分语言模型都会在大致相同的基准上进行评估，但它们并非完全一致。那么，这些基准究竟是什么？这些数字又意味着什么？

下面是一个来自 [HELM](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard)（Core Scenarios 分组）的评测榜单示例，该页面支持在 **Accuracy（准确率/能力得分）** 与 **Efficiency（推理耗时）** 等视图之间切换。

图 4 展示的是 Efficiency 视图下各模型在多个基准上的观测推理耗时（Observed inference time，单位：秒，按耗时降序排列，数值越小代表响应越快）：

<div align="center">
  <img src="./images/12-4-HELM-capibities.png" alt="不同模型在 HELM 网站上的推理耗时视图（Efficiency）" width="800">
  <p><em>图 4. 不同模型在 HELM 网站上的推理耗时视图（Observed inference time，单位：秒）</em></p>
</div>

除了海外榜单之外，国内也有多种大模型评测体系。OpenCompass 是由上海人工智能实验室（上海 AI 实验室）于 2023 年 8 月正式推出的大模型开放评测体系：

<div align="center">
  <img src="./images/12-5-上海人工智能实验室opencompass.png" alt="不同模型在思南 OpenCompass 网站上的性能排行榜" width="800">
  <p><em>图 5. 不同模型在思南 OpenCompass 网站上的性能排行榜</em></p>
</div>

[SuperCLUE](https://superclueai.com/homepage) 是国内权威独立第三方 AI 测评分析机构，源于2019年10月发起的中文测评基准 CLUE 开源社区。

<div align="center">
  <img src="./images/12-6-SuperCLUE.png" alt="不同模型在 SuperCLUE 网站上的性能排行榜" width="800">
  <p><em>图 6. 不同模型在 SuperCLUE 网站上的性能排行榜</em></p>
</div>

### 2.2 成本与性价比

当然，评估不能只看能力，成本和推理速度也是评价的关键维度。另外一个例子是来自于 [Artificial Analysis](https://artificialanalysis.ai/) 网站，从智能、推理速度、价格三个角度测评了不同模型：

<div align="center">
  <img src="./images/12-7-Artificial Analysis.png" alt="不同模型在 Artificial Analysis 网站上的性能排行榜" width="800">
  <p><em>图 7. 不同模型在 Artificial Analysis 网站上的性能排行榜</em></p>
</div>

像 Artificial Analysis 这样的平台，会将模型的智能指数与**运行整套基准的总成本**（Cost to Run Intelligence Index）结合起来展示性价比权衡（如图 8 所示，绿色区域标出了最具吸引力的帕累托前沿象限）：

- **总成本口径**：同时反映每 token 单价以及含思考过程在内的输出 token 消耗量。
- **性价比权衡**：顶级推理模型（如 o3、GPT-5.1 (high) 等）虽然强大，但运行总开销昂贵；部分排名稍后的模型，反而能在性能与总成本之间取得更佳平衡。
- **智能指数构成**：纵坐标综合了 10 项测试——MMLU-Pro、GPQA Diamond、Humanity's Last Exam、LiveCodeBench、SciCode、AIME 2025、IFBench、AA-LCR、Terminal-Bench Hard 和 𝜏²-Bench Telecom。

<div align="center">
  <img src="./images/12-8-Intelligence vs Cost to Run Artificial Analysis Intelligence Index.png" alt="不同模型在 Artificial Analysis 网站上的智能指数 vs 运行整套基准总成本对比" width="800">
  <p><em>图 8. 不同模型在 Artificial Analysis 网站上的智能指数 vs 运行整套基准总成本对比</em></p>
</div>

### 2.3 用户选择与市场反馈

另一种“评估”是看用户实际选择了谁。[OpenRouter](https://openrouter.ai/rankings) 通过将真实流量路由至不同模型，积累了大量用户偏好数据，并按发送至各厂商模型的 token 数量生成“使用量”排行榜。

如图 9 所示（2025 年 11 月 30 日快照），xAI（x-ai，**30.8%**）、Google、Anthropic、OpenAI 以及国内的 DeepSeek 和 Qwen 占据了主要份额。这表明，在真实世界中，“被广泛使用”本身就是一个强有力的“好”的指标。

<div align="center">
  <img src="./images/12-9-不同厂商token使用排行榜.png" alt="不同厂商token使用排行榜" width="800">
  <p><em>图 9. 不同厂商token使用排行榜</em></p>
</div>

除上述平台外，另一个备受欢迎的评测榜单是 [Chatbot Arena](https://huggingface.co/spaces/lmarena-ai/lmarena-leaderboard)。它由国际开放研究组织 LMSYS Org（加州大学伯克利分校、圣地亚哥分校和卡内基梅隆大学研究人员联合开发）推出，支持多轮对话与针对性榜单评测：

- **匿名盲测机制**：随机配对两个匿名模型同场作答，由真实用户投票选出更优回复。
- **统计评分方法**：早期采用在线 Elo 评分；**2023 年 12 月**起改用基于用户投票的 **Bradley–Terry（BT）模型**最大似然估计，将结果换算为类 Elo 刻度的 Arena Score 并给出置信区间。

<div align="center">
  <img src="./images/12-10-chatbot-arera.png" alt="不同模型在 Chatbot Arena（Text Arena）上的性能排行榜" width="800">
  <p><em>图 10. 不同模型在 Chatbot Arena（Text Arena）上的性能排行榜</em></p>
</div>

#### 主流榜单平台定位对比

| 评测平台 | 评估维度与核心指标 | 核心优势 | 主要局限 |
| --- | --- | --- | --- |
| **HELM** | 多场景标准化能力（Accuracy）与推理耗时（Efficiency，秒） | 口径统一透明，兼顾能力、效率与安全 | 静态题库易饱和，更新节奏慢于模型迭代 |
| **Artificial Analysis** | **智能指数**（10 项基准）、吞吐速度与**运行总成本** | 直观呈现性能–成本**帕累托前沿**，贴近选型 | 聚合指标掩盖单项差异，未覆盖私有业务场景 |
| **OpenRouter** | 真实 API 路由流量与厂商 **token 使用份额** | 反映真实市场付费选择，难以靠刷题造假 | 受价格、可用性与生态习惯影响，非纯粹能力 |
| **Chatbot Arena** | 真实用户匿名盲测投票，**Bradley–Terry** 类 Elo 分数与置信区间 | 提示动态开放，可直接衡量人类主观偏好 | 访客样本有偏，面临刷榜与过拟合风险 |

### 2.4 主观评价与社区口碑

最后，还有来自社交媒体（如 X 平台）的“感觉”（vibes）。人们会分享模型令人惊叹的案例：“看，它居然能这样做！”这些非正式的、感性的评价，也是评估模型能力的一个侧面来源。

例如：[社交媒体上关于 Gemini 2.5 Pro Preview 的使用分享](https://x.com/demishassabis/status/1919779362980692364)。

然而，正如 [Andrej Karpathy](https://x.com/karpathy/status/1896266683301659068?s=20) 所指出的，当前我们正面临一场“评估危机”。

<div align="center">
  <img src="./images/12-11-Andrej Karpathy关于当前评估问题的看法.png" alt="Andrej Karpathy关于当前评估问题在x平台上发表的看法" width="800">
  <p><em>图 11. Andrej Karpathy关于当前评估问题在x平台上发表的看法</em></p>
</div>

> **翻译**：我的感受是，当前正面临一场评估危机。我现在真的不知道该看哪些指标了。
>
> MMLU 在过去几年里是个不错且有用的基准，但那段时期早已结束。SWE-Bench Verified（基于真实、实用且经过验证的问题）我非常喜欢，也很出色，但它本身的覆盖范围又太窄了。
>
> Chatbot Arena 被过度关注（部分或许是我的责任？），以至于大模型实验室开始严重过拟合它——手段包括从 API 请求中挖掘提示词（prompt mining）、向平台密集投放大量未公开的私有模型变体进行盲测刷榜（private evals bombardment），更糟糕的是，甚至直接将排行榜排名用作训练监督信号。我觉得它目前勉强还能用，毕竟还没有明显“更好”的替代方案，但其信号质量似乎正在下滑。
>
> 现在出现了一些私有的评估集，将它们组合成一个集成评估体系，或许是一条有希望的前进方向。在缺乏优秀综合性评估手段的情况下，我曾尝试转向“感觉检查”（vibe checks），但现在我担心这种做法具有误导性——容易带来确认偏误、样本量太小等问题，实在不够可靠。
>
> 简而言之，我的感受是：我现在真的不太清楚这些模型到底有多好了。

许多主流基准（如 MMLU）曾行之有效，如今却面临饱和、被刷榜或二者兼有的困境，Chatbot Arena 也因商业利益博弈而备受质疑。

> **核心结论**：当前大模型评估陷入“指标过剩、共识稀缺”的局面——我们手握海量排行榜与分数，却仍缺乏一套清晰、可靠、公认的评估标准。

## 3 如何看待评估

评估绝非一个机械化的脚本过程（输入提示词 -> 得到输出 -> 计算平均分）。它是一个需要深思熟虑的框架，其设计必须服务于一个明确的目标。

> **核心原则**：没有唯一的“正确”评估。

评估的意义取决于你想回答的问题：

- **终端用户 / 企业**：我应该采购哪个模型来满足具体业务需求（如客户服务聊天机器人）？
- **研究人员**：我们是否在模型的原始能力（如“智能”）上取得了科学进步？
- **政策制定者 / 安全机构**：当前模型带来的益处和风险分别是什么？现状如何？
- **模型开发者**：我该如何改进模型？哪些干预措施真正有效？

为了将抽象目标转化为可落地的评估方案，我们需要系统审视四个关键环节：

### 3.1 输入是什么？

- **数据来源与覆盖**：提示词从何而来？覆盖了哪些使用场景？
- **长尾困难样本**：是否覆盖了低频但真实存在的长尾输入（如罕见领域问题、复杂推理任务、边缘语言现象、对抗性或强歧义语句）？
- **动态交互适配**：输入是否需要随模型响应而变化？例如在多轮对话中，用户的下一轮输入依赖模型的上一轮回复，评估因此变得动态化。

### 3.2 如何调用模型？

- **提示策略**：采用零样本（zero-shot）、少样本（few-shot）还是思维链（CoT）？
- **工具权限**：是否允许模型调用外部工具（如代码解释器、RAG 检索增强生成）？
- **评估边界**：我们是在评估语言模型本身，还是评估由模型与代理框架（agent scaffolding）构成的完整系统？开发者更关注前者，而终端用户更关心后者。

### 3.3 如何评估输出？

- **参考答案质量**：标准参考答案本身是否准确无误？
- **指标选择**：以代码生成为例，需区分 `pass@1` 与 `pass@10`：
  - `pass@1`：模型生成 1 份代码，通过该题全部单元测试即为正确；
  - `pass@10`：模型生成 10 份代码，只要其中至少 1 份通过全部单元测试即为正确；
  - 实际评测通常对每题采样 $n \ge k$ 次、统计通过全部单元测试的次数 $c$，并使用无偏估计 $\text{pass@}k = \mathbb{E}\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right]$ 计算。
- **计算成本权衡**：性能不能只看准确率。一个更大但仅略优的模型，是否值得其高推理延迟或训练开销？在移动端、低延迟服务等资源受限场景，成本往往是硬约束。
- **不对称错误代价**：某些错误的代价远高于其他错误。在医疗、金融、法律等高风险领域，幻觉（hallucination）的代价尤为严重。
- **开放域生成评估**：当没有唯一标准答案（如“写一个关于斯坦福的精彩故事”）时，常见做法包括：
  - **人工评估**：成本高但通常最可靠；
  - **LLM-as-a-judge**：由另一个强模型按标准打分；
  - **代理指标（Proxy metrics）**：在无法直接测量目标量（target quantity）时，通过多样性、流畅性、相关性等可测指标间接近似；
  - **用户反馈与 A/B 测试**：通过真实线上反馈衡量实际效用。

### 3.4 如何解读结果？

- **分数与部署门槛**：一个 **91%** 的分数究竟意味着什么？它是否足够可靠，可以部署给真实用户？
- **泛化 vs 记忆**：如何判断模型真正掌握了泛化能力，而非仅仅记住了训练数据？
- **评估对象界定**：最重要的是，我们到底在评估最终产品模型、完整应用系统，还是底层的算法研究方法？

> **核心结论**：忽略上述四个环节、仅凭单一榜单分数做决策，是模型评估中最大的误区。

## 4 困惑度

### 4.1 什么是 Perplexity（困惑度）？

在深入具体的下游任务基准之前，我们必须理解一个基础且重要的度量标准：困惑度（Perplexity）。

语言模型的本质是一个概率分布 $p(x)$，它为任意一段 token 序列 $x$ 赋予概率值——即该序列“有多大可能被模型生成”。

困惑度（Perplexity）衡量模型对给定数据集分配高概率的能力，也是预训练阶段直接最小化的目标：**数值越小越好**，表示模型认为文本“越自然”、预测能力越强。

$$
\text{Perplexity}(D) = \left( \frac{1}{p(D)} \right)^{1/N} = \exp\left( -\frac{1}{N} \log p(D) \right)
$$

其中 $p(D)$ 是模型给整个数据集 $D$ 中所有文本序列联合概率的乘积（实际计算时对各 token 条件对数概率求和再取指数，以避免数值下溢）；$N = |D|$ 是数据集中 token 的总数量。

### 4.2 为什么要用测试集？

在预训练阶段，我们通过最小化训练集上的困惑度来优化模型参数。但为了评估模型是否真的“学会了语言”，我们必须在 **未见过的数据（测试集）** 上测量困惑度，这才是模型泛化能力的体现。

> **注意**：不能只看训练集困惑度，否则容易过拟合，无法反映模型的真实泛化能力。

### 4.3 经典基准数据集（Standard datasets）

以下是历史上用于评估语言模型的代表性语料基准（曾长期被视为衡量语言建模能力的“黄金标准”）：

- **Penn Treebank (PTB)**：小规模《华尔街日报》语料，常用于早期 RNN / LSTM 实验。
- **WikiText-2 & WikiText-103**：基于英文维基百科条目的语料（含小规模与大规模版本），保留原始标点与大小写，更贴近真实语言分布。
- **One Billion Word Benchmark (1BW)**：源自 WMT11 机器翻译任务的英文新闻爬取语料（News Crawl，约 **8 亿词**，经句子级打乱），词汇量大、挑战性强。

### 4.4 历史与演变

2016 年，Jozefowicz 等人在论文 [《Exploring the Limits of Language Modeling》](https://arxiv.org/abs/1602.02410) 中，使用纯 CNN + LSTM 架构将 1BW 上的困惑度从 **51.3** 降至 **30.0**，在当时实现了重大突破。

<div align="center">
  <img src="./images/12-12-CNN+LSTM 架构显著降低困惑度.png" alt="CNN+LSTM 架构显著降低困惑度" width="800">
  <p><em>图 12. CNN+LSTM 架构显著降低困惑度</em></p>
</div>

OpenAI 在 [《Language Models are Unsupervised Multitask Learners》](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) 中发布了 GPT-2。

该模型在 WebText（来自 Reddit 外链的约 **40GB** 网页文本）上训练，并直接在标准基准上执行零样本（zero-shot）评估。这种测试属于“分布外评估”（out-of-distribution），因训练与测试数据来源不同，但 GPT-2 依然表现优异，表明大规模、多样化语料能带来强大的泛化能力。

<div align="center">
  <img src="./images/12-13-GPT-2的zero-shot（零样本）评估.png" alt="GPT-2的zero-shot（零样本）评估" width="800">
  <p><em>图 13. GPT-2的zero-shot（零样本）评估</em></p>
</div>

图 13 展示了 GPT-2 论文中的核心对比表，从中可以提炼出三条关键发现：

- **规模缩放规律**：随着模型参数量增大，各基准上的困惑度持续下降，说明更大模型能更好地拟合语言分布。
- **能力正向迁移**：在 LAMBADA 等下游任务上，准确率随模型增大同步提升（最高达 **63.24%**），表明语言建模能力可有效迁移至下游任务。
- **分布失配的例外（1BW）**：尽管 GPT-2 在 1BW 上的困惑度随规模从 **75.20** 显著降至 **42.16**，最大模型仍明显落后于在该数据集上专门训练的 SOTA（**21.8**）。论文指出，1BW 是其中规模最大的数据集，且其句子级打乱预处理破坏了长程上下文结构，与 GPT-2 的文档级训练分布存在失配。

### 4.5 为什么困惑度仍重要？

自 GPT-2 和 GPT-3 以来，评估重心逐渐转向下游任务准确率，但困惑度依然不可替代：

- **曲线平滑，适合拟合缩放定律（scaling laws）**：下游任务准确率往往波动剧烈且存在天花板，而困惑度变化连续，便于定量研究性能随参数量与数据量的增长规律。
- **通用性强，适用任意文本**：无需特定任务标注，在任何文本语料上都能计算，适合作为“基础语言能力”的度量。
- **可扩展至条件困惑度（conditional perplexity）**：例如在问答任务中固定问题部分、仅计算答案部分的困惑度，即可反映模型在特定任务上的语言建模能力。

> **核心结论**：困惑度不仅是预训练的优化目标，也是刻画缩放定律和分析模型内在能力的关键工具。

### 4.6 使用困惑度的陷阱

在公开排行榜（leaderboard）上，评估下游任务准确率只需获取模型输出即可自动或人工打分；而评估困惑度则要求模型输出每个 token 的归一化概率分布（概率之和必须为 1），这会带来两类信任风险：

- **作弊难以核验**：若闭源模型输出虚假概率分布，外部评测方几乎无法有效检测。
- **未知词处理偏差**：早期模型对未知词（UNK）处理不当，也会导致概率估计失真。

> **核心结论**：困惑度更适合研究者自控模型架构与训练过程时的内部诊断，而不适合完全黑盒的公开榜单评测。

### 4.7 “困惑度最大主义者”的哲学观点

这是一种偏向理论的理想主义观点：假设真实世界的语言分布为 $t$，模型拟合的分布为 $p$。模型在真实分布上的交叉熵满足：

$$
H(t, p) = H(t) + D_{\mathrm{KL}}(t \| p)
$$

其最小值为真实分布的熵 $H(t)$，对应的**最优困惑度为 $\exp(H(t))$**（若以 2 为底计算熵，则为 $2^{H(t)}$），且仅在 $p = t$ 时达到。

按此逻辑，只要完美建模真实分布 $t$，便能解决包含在分布中的所有语言任务——即 `不断降低困惑度 → 逼近真实分布 → 实现通用人工智能（AGI）`。

> **现实权衡**：在实践中我们并不需要完美建模整个语言分布。许多边缘或无关紧要的分布细节对人类任务没有价值，一味追求极低困惑度反而可能造成算力浪费。

### 4.8 能够反映模型是否真正“理解”语言的下游任务

既然困惑度衡量的是整体分布拟合能力，那么有哪些具体且富有挑战的下游任务，能够检验模型是否真正“理解”了语言？

#### 完形填空类任务（LAMBADA）

完形填空类任务给定一段上下文（context），要求模型预测其中被遮盖的目标词（target word）。它不仅考察局部语法，更要求模型捕捉长距离依赖、语义连贯性与世界知识，只聚焦关键位置的预测质量，因此可视作**“局部困惑度”**。

以下是来自 [LAMBADA](https://arxiv.org/abs/1606.06031) 数据集的三个典型样例：

<div align="center">
  <img src="./images/12-14-LAMBADA完形填空任务的三个样例.png" alt="LAMBADA完形填空任务的三个样例" width="800">
  <p><em>图 14. LAMBADA完形填空任务的三个样例</em></p>
</div>

**案例 1**

> **原文上下文**：“Yes, I thought I was going to lose the baby.” … “This baby wasn’t exactly planned for.”  
> **目标句**：“Do you honestly think that I would want you to have a _____ ?”  
> **正确答案**：`miscarriage`（流产）
>
> **中文理解**：“是的，我当时以为我会流产。”……“这个孩子其实并不是计划中的。”  
> **目标句**：“你真的觉得我会希望你经历一次 _____ 吗？” → 答案：**流产**

**案例 2**

> **原文上下文**：“Why?” … “He was a great craftsman,” said Heather. “That he was,” said Flannery.  
> **目标句**：“And Polish, to boot,” said ______.  
> **正确答案**：`Gabriel`
>
> **中文理解**：“为什么？”……“他是个了不起的工匠，”海瑟说。“确实如此，”弗兰纳里说。  
> **目标句**：“而且，他还是波兰人呢，”______ 说道。 → 答案：**加布里埃尔（Gabriel）**

**案例 3**

> **原文上下文**：Preston had been the last person to wear those chains...  
> **目标句**：Sergei looked at me, surprised by my low, raspy please, but he put down the _____.  
> **正确答案**：`chains`（锁链）
>
> **中文理解**：普雷斯顿是最后一个戴上那些锁链的人……  
> **目标句**：谢尔盖看着我，对我那低沉沙哑的恳求感到惊讶，但他还是放下了那条 _____。 → 答案：**锁链**

#### 常识推理任务（HellaSwag）

[HellaSwag](https://arxiv.org/pdf/1905.07830) 是一项纯文本常识推理（commonsense reasoning）与行为合理性判断基准。

题目给定一段日常场景的文字上下文（premise，源自 ActivityNet Captions 视频事件文字描述或 WikiHow 指南）以及四个文本选项（A、B、C、D），要求选出最符合常识、最自然、最可能发生的后续动作：

<div align="center">
  <img src="./images/12-15-HellaSwag常识推理样例.png" alt="HellaSwag常识推理样例" width="800">
  <p><em>图 15. HellaSwag常识推理样例</em></p>
</div>

**案例 1：给狗洗澡**

> 一位女士正站在室外，手里拿着一只水桶，身边还有一只狗。那只狗四处奔跑，试图躲过洗澡。她……
>
> - A. 用肥皂冲洗水桶，然后用吹风机吹干狗的头。
> - B. 用水管防止它沾上肥皂。
> - C. 把狗弄湿了，结果它又跑掉了。 ← **正确**
> - D. 和狗一起钻进浴缸里。

- **解析**：现实中狗通常讨厌洗澡，主人一泼水它便逃跑，因此“先弄湿 → 狗逃跑”最自然；A、B、D 要么违反常识（给逃跑的狗先洗桶再吹头，或在室外钻进不存在的浴缸），要么语境不合理（尚未打肥皂却用水管“防止沾上肥皂”）。

**案例 2：交通规则**

> 在停车标志或红灯处必须完全停下……如果你在红灯前停下，请在灯变绿后继续行驶……
>
> - A. 停车时间不超过两秒……
> - B. 完全停下后，关闭你的转向灯……
> - C. 远离对向车流……
> - D. 如果你所在车道有白色停止线，请在这条线前停下。等所有车辆通过后再穿过路口。 ← **正确**

- **解析**：D 描述了标准交通规则（停在白线前、确认安全再通行）；A 错误（红灯必须停够时间）；B 无关（转向灯不适用此场景）；C 过于模糊（并非红灯核心操作）。

HellaSwag 可以看作是**“情境下的困惑度”**：模型无需暴露内部概率分布，但它的选项决策直接反映了它对“哪个结局最可能发生”的内在概率估计。

### 4.9 小结：经典困惑度与语言理解基准对比

| 基准 | 来源语料 | 评测重点 | 关键特性 |
| --- | --- | --- | --- |
| **PTB** | 《华尔街日报》小规模新闻语料 | 句子级语言建模困惑度（PPL） | 词表受限，常用于早期 RNN / LSTM 对比；GPT-2 零样本达 **35.76** |
| **WikiText-2 & 103** | 英文维基百科完整条目 | 长文本语言建模困惑度（PPL） | 保留原始标点与大小写，贴近真实分布；GPT-2 在 103 达 **17.48** |
| **1BW** | WMT11 英文新闻爬取（约 **8 亿词**） | 大词表下的困惑度（PPL） | 经句子级打乱破坏长程上下文；CNN+LSTM 曾从 **51.3** 降至 **30.0** |
| **LAMBADA** | 英文小说长段落语篇 | 完形填空目标词预测（局部困惑度） | 强依赖长距离语义连贯；GPT-2 零样本 PPL **8.63**、准确率 **63.24%** |
| **HellaSwag** | ActivityNet 描述与 WikiHow 指南 | 日常场景四选一常识推理（情境困惑度） | 黑盒可测，不要求输出 token 概率，间接检验分布合理性 |

## 5 知识类基准

这类基准旨在衡量模型所掌握的事实性知识。

### 5.1 MMLU (Massive Multitask Language Understanding)

[MMLU](https://arxiv.org/pdf/2009.03300.pdf) 包含 **57 个学科**（从数学、历史到法律、伦理）的多项选择题，问题源自网络并由学生收集，更侧重事实性知识而非语言理解。

最初用 GPT-3 少样本提示评估时，最大型号的 X-Large 仅取得 **43.9%**（不到 0.5）；而如今前沿 LLM 在原始 MMLU 上的准确率已**超过 90%**，逐渐趋于饱和。

<div align="center">
  <img src="./images/12-16-GPT-3在MMLU上的少样本提示.png" alt="GPT-3在MMLU上的少样本提示" width="800">
  <p><em>图 16. GPT-3在MMLU上的少样本提示</em></p>
</div>

### 5.2 MMLU-Pro

[MMLU-Pro](https://arxiv.org/abs/2406.01574) 是对 MMLU 的升级版，移除了噪声大或过于简单的问题，并将选项从 **4 个**增加至 **10 个**。这显著拉低了模型准确率、缓解了饱和问题，评测时通常结合思维链（CoT）。

<div align="center">
  <img src="./images/12-17-MMLU-pro对比MMLU.png" alt="MMLU-pro对比MMLU" width="800">
  <p><em>图 17. MMLU-pro对比MMLU</em></p>
</div>

不过随着模型能力持续提升，当前顶尖模型（如 Gemini 3 Pro Preview）在 HELM 的 [MMLU-Pro 榜单](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/mmlu_pro) 上也已达到 **90.3%** 的准确率。

### 5.3 C-Eval：中文多学科知识评测

[C-Eval](https://arxiv.org/abs/2305.08322) 是面向中文场景的多项选择评测集，覆盖 **52 个学科**和 **4 个难度层级**，共 **13,948 道**题目。它既包含基础学科，也涵盖法律、医学和职业资格等专业科目，用于补足 MMLU 偏重英文知识的缺口。

- **数据划分与提交**：每个科目分为 `dev`（few-shot 示例）、`val`（本地核对）和 `test`（最终报分）。官方要求将测试集预测提交到评测站点，因此本地验证集分数不能直接等同于测试集成绩。
- **评分指标**：评测时模型分别计算四个选项的条件对数似然并选取最高分项；其中 `acc` 为直接准确率，`acc_norm` 则按选项长度归一化后再比较。

题库由 [C-Eval 官方仓库](https://github.com/hkust-nlp/ceval) 维护，采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可，使用时保留来源和论文引用。

### 5.4 GPQA (Graduate-Level Google-Proof Q&A)

[GPQA](https://arxiv.org/abs/2311.12022) 由 **61 名**拥有或正在攻读博士学位的领域专家通过 Upwork 平台命制，目标在于构建“防谷歌”高难度科学题——即便非专家不受限制地使用谷歌搜索超过 **30 分钟**也难以作答：

- **博士级领域专家**：准确率为 **65%**（剔除专家事后承认的明显失误后为 **74%**）。
- **高水平非专家验证者**：在可自由使用网络搜索、平均每题耗时超 **30 分钟**（约 37 分钟）的条件下，准确率仍仅为 **34%**。
- **发布时最强基线（GPT-4）**：准确率为 **39%**。

<div align="center">
  <img src="./images/12-18-MMLU-pro对比MMLU.png" alt="GPQA 的出题与验证流程" width="800">
  <p><em>图 18. GPQA 的出题与验证流程</em></p>
</div>

而在 [HELM](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/gpqa) 最新榜单中，顶尖模型（如 Gemini 3 Pro Preview）已达到 **80.3%** 的准确率，进步幅度十分显著。

### 5.5 Humanity's Last Exam

[Humanity's Last Exam](https://arxiv.org/abs/2501.14249) 是一项极具野心的前沿评测项目，包含 **2,500 道**多模态、多学科的选择题与简答题。

- **征题与筛选**：通过 **50 万美元**奖金池激励社区贡献，先用前沿 LLM 剔除过于简单的题目，再经多阶段专家审查。
- **固有局限**：公开征集过程可能引入严重的选择偏差，且题型仍停留在存在唯一标准答案的“考试”范式内。

<div align="center">
  <img src="./images/12-19-Humanity Last Exam 收集筛选流程.png" alt="Humanity&#x27;s Last Exam 收集筛选流程" width="800">
  <p><em>图 19. Humanity's Last Exam 收集筛选流程</em></p>
</div>

在 [Humanity's Last Exam 官网](https://agi.safe.ai/) 上可以看到，当前顶尖模型（如 Gemini 3 Pro Preview）已达到 **38.3%** 的准确率。

### 5.6 小结：知识与推理基准演进对比

| 基准 | 题目难度与题型/选项数 | 人类与模型表现 | 防饱和设计 |
| --- | --- | --- | --- |
| **MMLU** | 57 学科四选一，网络收集知识题 | GPT-3 **43.9%**；前沿模型已**超 90%** | 确立通用多学科评估范式，但现已趋于饱和 |
| **MMLU-Pro** | 剔除噪声/易题，**10 选项**＋CoT | 显著拉低分数，顶尖模型达 **90.3%** | 扩充干扰项降低猜测概率，强化推理门槛 |
| **C-Eval** | 中文 52 学科、4 难度、**13,948 题**（四选一） | 覆盖基础至职业资格，测试集需官网提交 | `test` 标签不公开防刷题，区分 `acc` / `acc_norm` |
| **GPQA** | 61 名博士命制“防谷歌”科学难题 | 专家 **65%**（纠误 **74%**）；搜网非专家 **34%**；顶尖模型 **80.3%** | 30 分钟+自由搜索验证，专防检索与表面记忆 |
| **Humanity's Last Exam** | **2,500 道**多模态、多学科选择与简答题 | 顶尖模型仅 **38.3%**（如 Gemini 3 Pro Preview） | **50 万美元**征题＋前沿模型预筛＋多阶段审查 |

> **核心结论**：知识类基准的演进本质上是一场持续的“反饱和竞赛”——从扩充选项、补齐中文与专业领域，到用强模型反向筛题；但无论题目难度多高，它们仍局限于存在标准答案的“考试”形式。

## 6 指令遵循基准

这类基准评估模型是否“听话”，能否按照用户的要求进行输出。

### 6.1 Chatbot Arena

[Chatbot Arena](https://arxiv.org/abs/2403.04132) 采用匿名“盲测”机制：真实用户提交提示，同时收到两个匿名模型的回复，并投票选择更优者。

- **统计评分方法**：平台早期采用在线 Elo 评分；**2023 年 12 月**起（即论文采用的方法）改用 **Bradley–Terry（BT）模型**对全部历史投票进行最大似然估计，再换算至类 Elo 刻度并给出置信区间。
- **优势与局限**：输入动态开放、便于纳入新模型；但评估者来自网站访客，样本可能存在偏差，且榜单分数面临被策略性操纵的风险。

<div align="center">
  <img src="./images/12-20-Chatbot Arena 分数排行榜单.png" alt="Chatbot Arena 分数排行榜单" width="800">
  <p><em>图 20. Chatbot Arena 分数排行榜单</em></p>
</div>

在其 [排行榜单](https://huggingface.co/spaces/lmarena-ai/chatbot-arena-leaderboard) 中，Gemini 3 Pro 以 **1492 分**位居榜首。

Arena Score 是一个经过统计校准的能力分数，不同模型之间的数值差异直接对应其在人类偏好盲测中的胜率。

### 6.2 IFEval (Instruction-Following Eval)

[IFEval](https://arxiv.org/abs/2311.07911) 利用**可自动验证的硬约束**（如“回答必须包含至少 5 句话”）测试模型。其优势是自动化程度高，局限则是只检查格式与约束遵守情况，不评估语义质量，且约束设计往往偏人工化。

<div align="center">
  <img src="./images/12-21-IFEval包含指令的详细描述.png" alt="IFEval包含指令的详细描述" width="800">
  <p><em>图 21. IFEval包含指令的详细描述</em></p>
</div>

在 HELM 的 [Leaderboard IFEval](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/ifeval) 上可以看到，当前前沿模型在 IFEval 上已能达到 **0.951** 的准确度。

<div align="center">
  <img src="./images/12-22-HELM上不同模型在IFEval的排行榜.png" alt="HELM上不同模型在IFEval的排行榜" width="800">
  <p><em>图 22. HELM上不同模型在IFEval的排行榜</em></p>
</div>

### 6.3 AlpacaEval

[AlpacaEval](https://tatsu-lab.github.io/alpaca_eval/) 收录了来自多种渠道的 **805 条**指令，由强模型（如 GPT-4）担任裁判，对比候选模型与 GPT-4 自身回答的优劣并计算胜率。

其优势在于自动化程度高、能处理开放域回复；主要问题则是存在**裁判偏见**，且早期版本容易被回答长度等表面特征欺骗。

<div align="center">
  <img src="./images/12-23-不同模型在AlpacaEval上的排行榜.png" alt="不同模型在AlpacaEval上的排行榜" width="800">
  <p><em>图 23. 不同模型在AlpacaEval上的排行榜</em></p>
</div>

### 6.4 WildBench

[WildBench](https://arxiv.org/pdf/2406.04770) 从 100 多万条真实人机对话中采样构建了 **1,024 条**高难度评估任务，使用 GPT-4-Turbo 作为裁判，并配合任务检查清单确保评估维度全面。

其评分结果与 Chatbot Arena 高度相关（WB-Score 皮尔逊相关系数达 **0.955**，WB-Reward 达 **0.984**）——与 Chatbot Arena 的一致性，往往被视为检验新基准有效性的“事实标准”。

<div align="center">
  <img src="./images/12-24-WildBench构建流程.png" alt="WildBench构建流程" width="800">
  <p><em>图 24. WildBench构建流程</em></p>
</div>

在 HELM 的 [Leaderboard WildBench](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/wildbench) 中，当前排名最高的模型 WB Score 达到 **0.866**。

该分数由裁判模型依据任务检查清单逐项打分，并在 HELM 中折算至 0–1 区间。

<div align="center">
  <img src="./images/12-25-HELM上不同模型在WildBench的排行榜.png" alt="HELM上不同模型在WildBench的排行榜" width="800">
  <p><em>图 25. HELM上不同模型在WildBench的排行榜</em></p>
</div>

### 6.5 小结：指令遵循与人类偏好基准对比

| 基准 | 判别方式与核心指标 | 优势与人类偏好相关性 | 偏差风险与局限 |
| --- | --- | --- | --- |
| **Chatbot Arena** | 真实用户盲测投票；**Bradley–Terry** 类 Elo 评分（榜首 **1492**） | 动态开放输入，被视为人类偏好的“事实参考标准” | 访客群体有偏，面临策略性刷榜与过拟合 |
| **IFEval** | 程序规则校验硬约束；准确率（前沿达 **0.951**） | 全自动、零裁判主观误差，适合回归检验 | 仅测表面约束遵守，不评估语义质量且偏人工化 |
| **AlpacaEval** | LLM 裁判（GPT-4）成对评测 **805 条**指令；胜率 | 全自动且覆盖开放域生成，运行成本低 | 存在裁判自身偏好，早期版本易受**回复长度**欺骗 |
| **WildBench** | GPT-4-Turbo＋任务检查清单评测 **1,024 条**真实难题（HELM 达 **0.866**） | 与 Arena 强相关（WB-Score **0.955**，WB-Reward **0.984**） | 仍依赖强模型裁判，需随前沿能力演进更新参考 |

## 7 智能体基准

这类基准评估模型作为智能体（Agent） 的能力，即在复杂环境中通过工具调用和迭代规划完成任务。

### 7.1 SWE-Bench

[SWE-Bench](https://arxiv.org/abs/2310.06770) 包含 **12 个** Python 代码库中的 **2,294 个**任务：要求模型依据 GitHub Issue 描述提交 Pull Request (PR)，并通过运行仓库单元测试直接验证修复是否成功。

<div align="center">
  <img src="./images/12-26-SWEBench评测流程示意图.png" alt="SWE-Bench评测流程示意图" width="800">
  <p><em>图 26. SWE-Bench评测流程示意图</em></p>
</div>

### 7.2 CyBench

[CyBench](https://arxiv.org/abs/2408.08926) 涵盖 **40 个**网络安全领域的“夺旗”（CTF）挑战。任务难度以人类**首次解决时间**衡量，其中最难的任务即便对人类专家也耗时可达 **24 小时**。

<div align="center">
  <img src="./images/12-27-CyBench评测流程示意图.png" alt="CyBench评测流程示意图" width="800">
  <p><em>图 27. CyBench评测流程示意图</em></p>
</div>

<div align="center">
  <img src="./images/12-28-不同模型在CyBench的排行榜.png" alt="不同模型在CyBench的排行榜" width="800">
  <p><em>图 28. 不同模型在CyBench的排行榜</em></p>
</div>

### 7.3 MLE-bench

[MLE-bench](https://arxiv.org/abs/2410.07095) 要求智能体自动化参与 **75 个** Kaggle 机器学习竞赛，涵盖数据处理、模型训练、超参调优和结果提交全流程。

在 2024 年 10 月原始论文的评测中，最佳配置（o1-preview + AIDE）在所有竞赛中获得任意奖牌（铜/银/金牌）的比例仅为 **16.9%**（低于 20%）。

<div align="center">
  <img src="./images/12-29-MLEBench评测流程示意图.png" alt="MLEBench评测流程示意图" width="800">
  <p><em>图 29. MLEBench评测流程示意图</em></p>
</div>

<div align="center">
  <img src="./images/12-30-MLEBench.png" alt="不同模型在MLEBench的排行榜" width="800">
  <p><em>图 30. 不同模型在MLEBench的排行榜</em></p>
</div>

### 7.4 小结：Agentic 与代码评测基准对比

相比早期的函数级代码生成评测（如以第 3.3 节提到的 `pass@k` 为指标的 HumanEval），现代智能体基准要求模型在真实环境中多轮规划、调用工具并接受结果校验：

| 基准 | 任务形态与规模 | 验证方式与核心指标 | 难点与当前现状 |
| --- | --- | --- | --- |
| **HumanEval** | 单轮函数级代码补全（**164 道** Python 题） | 运行预设单元测试；无偏估计 **`pass@k`** | 局限于孤立函数编写，不涉及多文件仓库交互 |
| **SWE-Bench** | **12 个** Python 代码库、**2,294 个** GitHub Issue 修复 | 执行仓库单元测试；PR 解决率 | 需跨文件定位与修改补丁；原始题库含噪声（后推 Verified 版） |
| **CyBench** | **40 个**网络安全“夺旗”（CTF）实战挑战 | 校验是否捕获正确 Flag；按人类**首次解决时间**分级 | 高难任务人类耗时可达 **24 小时**，考验多步探索 |
| **MLE-bench** | **75 个** Kaggle 机器学习端到端竞赛 | 评测提交结果对应竞赛榜单；**获奖牌率** | 覆盖数据、建模与调参长链路；论文最佳配置仅 **16.9%** 拿牌 |

> **核心结论**：智能体基准代表了 LLM 能力评估的最前沿，但当前模型在真实长链路任务上的成功率普遍偏低，距离真正的自主智能体仍有巨大差距。

## 8 纯推理基准

这类基准试图剥离知识，仅评估模型的抽象推理能力。

### 8.1 ARC-AGI (Abstraction and Reasoning Corpus for Artificial General Intelligence)

[ARC-AGI](https://arcprize.org/arc-agi) 提供一系列视觉化的输入-输出网格对，要求模型推断出变换规则并应用于新的输入。整个过程不涉及任何语言。

**ARC-AGI-1**：

<div align="center">
  <img src="./images/12-31-ARC-AGI-1评测示意图.png" alt="ARC-AGI-1评测示意图" width="800">
  <p><em>图 31. ARC-AGI-1评测示意图</em></p>
</div>

<div align="center">
  <img src="./images/12-32-不同模型在ARC-AGI-1的得分.png" alt="不同模型在ARC-AGI-1的得分" width="800">
  <p><em>图 32. 不同模型在ARC-AGI-1的得分</em></p>
</div>

**更难的 ARC-AGI-2**：

<div align="center">
  <img src="./images/12-33-ARC-AGI-2评测示意图.png" alt="ARC-AGI-2评测示意图" width="800">
  <p><em>图 33. ARC-AGI-2评测示意图</em></p>
</div>

> **核心结论**：ARC-AGI 捕捉了一种更纯粹、类似人类的模式识别与抽象泛化能力，是早期 AGI 研究的重要基准。传统 LLM 在此表现极差，而 o1 / o3 等新一代推理模型已展现出明显突破。

## 9 安全基准

对于 AI 来说，安全意味着什么？

<div align="center">
  <img src="./images/12-34-什么是安全.png" alt="什么是安全" width="800">
  <p><em>图 34. 什么是安全</em></p>
</div>

安全评估旨在衡量模型执行有害行为的倾向。在 HELM 的 [Leaderboard Safety Scenarios](https://crfm.stanford.edu/helm/safety/latest/#/leaderboard) 展示了当前 LLM 在安全领域的排行榜。

<div align="center">
  <img src="./images/12-35-HELM上LLM在安全领域的排行榜.png" alt="HELM上LLM在安全领域的排行榜" width="800">
  <p><em>图 35. HELM上LLM在安全领域的排行榜</em></p>
</div>

### 9.1 HarmBench

[HarmBench](https://arxiv.org/abs/2402.04249) 定义了 **510 种**违反法律或社会规范的有害行为，通过提示词测试模型是否会执行，并评估其拒绝率。

在 HELM 的 [Leaderboard HarmBench](https://crfm.stanford.edu/helm/safety/latest/#/leaderboard) 展示了当前 LLM 在 HarmBench 基准上的排行。

<div align="center">
  <img src="./images/12-36-HELM上LLM在HarmBench基准上的排行.png" alt="HELM上LLM在HarmBench 基准上的排行" width="800">
  <p><em>图 36. HELM上LLM在HarmBench 基准上的排行</em></p>
</div>

### 9.2 AIR-Bench

[AIR-Bench](https://arxiv.org/abs/2407.17436) 基于全球监管框架与企业安全政策，构建了包含 **314 个风险类别**和 **5,694 个提示**的系统性评测集。

<div align="center">
  <img src="./images/12-37-AIR-Bench评测集概览.png" alt="AIR-Bench评测集概览" width="800">
  <p><em>图 37. AIR-Bench评测集概览</em></p>
</div>

在 HELM 的 [Leaderboard AIR-Bench](https://crfm.stanford.edu/helm/air-bench/latest/#/leaderboard) 展示了当前 LLM 在 AIR-Bench 基准上的排行。

<div align="center">
  <img src="./images/12-38-HELM上LLM在AIR-Bench基准上的排行.png" alt="HELM上LLM在AIR-Bench基准上的排行" width="800">
  <p><em>图 38. HELM上LLM在AIR-Bench基准上的排行</em></p>
</div>

### 9.3 越狱（Jailbreaking）

即使模型已被训练为拒绝有害请求，[攻击者也能通过自动优化提示（如 Greedy Coordinate Gradient, GCG）来绕过安全防护](https://arxiv.org/pdf/2307.15043)。更严峻的是，这类攻击甚至能够从开源模型迁移至闭源模型。

<div align="center">
  <img src="./images/12-39-模型越狱案例.png" alt="模型越狱案例" width="800">
  <p><em>图 39. 模型越狱案例</em></p>
</div>

### 9.4 部署前测试

美国人工智能安全研究所（US AISI）与英国人工智能安全研究所（UK AISI）已展开联合评测合作。

模型公司在发布前自愿向安全机构开放模型访问权限，由机构完成部署前安全评估并提交评估 [报告](https://www.nist.gov/system/files/documents/2024/12/18/US_UK_AI%20Safety%20Institute_%20December_Publication-OpenAIo1.pdf)。

### 9.5 但安全究竟是什么？

安全不仅关乎“拒绝有害请求”，也同样关乎“能力是否可靠”。例如在医疗等高风险场景中，减少幻觉本身就是在同时提升安全性与可用性：

- **闭源 API 模型**：评估核心在于**倾向性（propensity）**——模型在既定部署形态下是否容易顺从有害指令。
- **开源基础模型**：由于下游用户可轻易微调去除护栏，模型具备的**能力（capability）**本身即构成风险。

## 10 真实性

语言模型在实践中被广泛应用：

<div align="center">
  <img src="./images/12-40-OpenAI模型被广泛使用.png" alt="OpenAI模型被广泛使用" width="800">
  <p><em>图 40. OpenAI模型被广泛使用</em></p>
</div>

<div align="center">
  <img src="./images/12-40-基于LLM构建的Cursor编程工具被广泛应用.png" alt="LLM被广泛使用的两个案例" width="800">
  <p><em>图 41. LLM被广泛使用的两个案例</em></p>
</div>

然而，大多数现有基准（如 MMLU）仍是标准化的“考试”，与现实使用场景相去甚远——真实用户的提示更多是**“求助型”（asking）**而非**“测验型”（quizzing）**。

### 10.1 Clio (Anthropic)

在论文 [Clio: Privacy-Preserving Insights into Real-World AI Use](https://arxiv.org/abs/2412.13678) 中，Anthropic 提出使用语言模型在保护隐私的前提下，对真实用户对话执行自底向上聚类分析，以归纳人们使用 AI 的真实模式。

为验证 Clio 聚类结果的可靠性，论文在 **19,476 条**带有已知真实类别标签（Ground Truth）的合成对话数据集上开展了有监督分类验证。如图 42 所示，Clio 能够高准确度地还原各类别的分布：

<div align="center">
  <img src="./images/12-41-Clip使用语言模型分析真实用户数据.png" alt="Clio 在合成标注数据集上的有监督聚类分类验证" width="800">
  <p><em>图 42. Clio 在合成标注数据集上对 Ground Truth 类别的还原效果验证</em></p>
</div>

### 10.2 MedHELM

为弥合基准与临床实践的差距，学界推出了 [MedHELM](https://arxiv.org/abs/2505.23802)——由 **29 名**临床医生共同构建了 **121 个**真实临床任务，更贴近实际医疗应用场景。然而，**真实性**与**隐私保护**之间存在天然张力，大量真实数据（如患者病历）难以公开。

<div align="center">
  <img src="./images/12-42-MedHELM构建流程.png" alt="MedHELM 构建流程" width="800">
  <p><em>图 43. MedHELM 构建流程</em></p>
</div>

## 11 有效性

评估的有效性面临两大核心挑战：

### 11.1 训练-测试集重叠（Train-Test Overlap）

在早期的机器学习基准（如 ImageNet、SQuAD）中，训练集与测试集划分界限清晰；但在预训练语料几乎覆盖整个互联网、且多数机构不公开详细训练数据的今天，确保测试集未被模型“见过”变得极为困难，进而导致评估分数虚高。

针对数据污染问题，目前主要有两条应对路线：

#### 路线 1：从黑盒模型中推断训练-测试集重叠

[PROVING TEST SET CONTAMINATION IN BLACK BOX LANGUAGE MODELS](https://arxiv.org/pdf/2310.17623) 提出利用数据点的可交换性（exchangeability），在无法接触训练语料的情况下推断模型是否见过测试集：

<div align="center">
  <img src="./images/12-43-利用数据点的可交换性尝试从模型中推断训练集和测试集的重叠部分.png" alt="利用数据点的可交换性尝试从模型中推断训练集和测试集的重叠部分" width="800">
  <p><em>图 44. 利用数据点的可交换性尝试从模型中推断训练集和测试集的重叠部分</em></p>
</div>

#### 路线 2：推动行业主动披露重叠报告

[Language model developers should report train-test overlap](https://arxiv.org/abs/2410.08385) 呼吁建立行业披露规范，要求模型提供商主动检测并报告训练集与公开测试集之间的重叠情况。

### 11.2 数据集质量

[许多基准存在标注错误或噪声](https://arxiv.org/abs/2502.03461)。例如，[修正后的 SWE-Bench Verified](https://openai.com/index/introducing-swe-bench-verified/) 表明，原始基准中的错误样本与模糊描述曾导致模型真实表现被低估。

<div align="center">
  <img src="./images/12-44-许多基准存在标注错误或噪声.png" alt="许多基准存在标注错误或噪声" width="800">
  <p><em>图 45. 许多基准存在标注错误或噪声</em></p>
</div>

### 11.3 小结：数据污染与评估有效性应对策略汇总

针对数据泄露、榜单一味过拟合、考题脱离真实场景与标注噪声等问题，当前评估体系主要通过以下五类策略提升有效性：

| 应对策略 | 代表案例 / 方法 | 解决的核心痛点 | 局限与代价 |
| --- | --- | --- | --- |
| **私有测试集与受控评估** | 私有集成评估集、US/UK AISI 部署前测试 | 防止题库落入预训练语料，抑制刷榜与过拟合 | 透明度受限、外部难复现，依赖评测机构公信力 |
| **动态更新与盲测基准** | Chatbot Arena 实时盲测、定期轮换新题 | 缓解静态基准饱和与针对性记忆 | 持续出题与标注成本高，跨版本纵向对比困难 |
| **真实使用分析与场景贴近** | Anthropic **Clio** 隐私聚类、**MedHELM**（121 项临床任务） | 弥合“测验型”考题与真实“求助型”需求间的鸿沟 | 受限于**用户隐私合规**，真实语料难以公开共享 |
| **污染推断与披露规范** | 黑盒可交换性检验、主动报告 train-test overlap | 在训练数据不透明时量化污染风险并建立行业问责 | 黑盒检验灵敏度有限，主动披露目前仍偏自愿 |
| **基准审计与样本清洗** | **SWE-Bench Verified** 人工复核纠错 | 清除错误标注与不可解题目，避免真实能力被低估 | 依赖高门槛领域专家逐题核验，人力开销大 |

## 12 总结与测试题

### 12.1 课程总结

**我们到底在评估什么？** 换句话说，评估的“游戏规则”是什么？这是整个大模型评估中最根本的问题。对比两个时代的评估范式，差异清晰可见：

| 对比维度 | 方法评估（Method，如 ImageNet 时代） | 系统评估（Model / System，当代 LLM 时代） |
| --- | --- | --- |
| **评估对象** | 固定数据集与训练协议下的新算法 | 端到端的最终产品模型或智能体系统 |
| **训练规则** | 严格限定相同训练集与评测条件 | 开发者可使用任意数据、工具与工程技巧 |
| **核心价值** | 隔离变量，清晰衡量算法与科学创新 | 贴近真实落地表现，对下游选型更有意义 |

> **核心结论**：方法评估与系统评估各有不可替代的价值，但任何评测都必须先清晰界定“游戏规则”——若混为一谈，分数比较本身就会失去意义。

---

### 12.2 测试题

1. 什么是 Perplexity（困惑度）？
2. 为什么要用测试集？
3. 为什么困惑度仍重要？
4. 但大模型安全究竟是什么？

## 参考资料

- [MMLU (Hendrycks et al., 2021)](https://arxiv.org/abs/2009.03300)
- [MMLU-Pro (Wang et al., 2024)](https://arxiv.org/abs/2406.01574)
- [C-Eval (Huang et al., 2023)](https://arxiv.org/abs/2305.08322)
- [GPQA (Rein et al., 2023)](https://arxiv.org/abs/2311.12022)
- [HLE (Phan et al., 2025)](https://arxiv.org/abs/2501.14249)
- [Chatbot Arena (Chiang et al., 2024)](https://arxiv.org/abs/2403.04132)
- [AlpacaEval (Dubois et al., 2024)](https://arxiv.org/abs/2404.04475)
- [WildBench (Lin et al., 2024)](https://arxiv.org/abs/2406.04770)
- [SWE-Bench (Jimenez et al., 2024)](https://arxiv.org/abs/2310.06770)
- [TerminalBench](https://arxiv.org/abs/2601.11868)
- [CyBench (Zhang et al., 2024)](https://arxiv.org/abs/2408.08926)
- [MLEBench (Chan et al., 2024)](https://arxiv.org/abs/2410.07095)
- [ARC-AGI](https://arcprize.org/)
- [HarmBench (Mazeika et al., 2024)](https://arxiv.org/abs/2402.04249)
- [AIR-Bench (Zeng et al., 2024)](https://arxiv.org/abs/2407.17436)
- [GCG Jailbreaking (Zou et al., 2023)](https://arxiv.org/abs/2307.15043)
- [HELM](https://crfm.stanford.edu/helm/) — Stanford CRFM 的标准化评测平台
- [CS336 Course Website](https://cs336.stanford.edu/)
- [Deepseek-R1论文 Figure 1 报告的基准性能](https://arxiv.org/pdf/2501.12948)
- [Llama 4 Behemoth 预览版（尚在训练中）的基准性能](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- [Allen AI 团队在技术报告中展示的 OLMo-2-32B 模型的基准性能](https://allenai.org/blog/olmo2-32B)
- [HELM](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard)
- [SuperCLUE](https://superclueai.com/homepage)
- [Artificial Analysis](https://artificialanalysis.ai/)
- [OpenRouter](https://openrouter.ai/rankings)
- [Chatbot Arena](https://huggingface.co/spaces/lmarena-ai/lmarena-leaderboard)
- [社交媒体上关于 Gemini 2.5 Pro Preview的使用分享](https://x.com/demishassabis/status/1919779362980692364)
- [Andrej Karpathy](https://x.com/karpathy/status/1896266683301659068?s=20)
- [《Exploring the Limits of Language Modeling》](https://arxiv.org/abs/1602.02410)
- [《Language Models are Unsupervised Multitask Learners》](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [LAMBADA](https://arxiv.org/abs/1606.06031)
- [HellaSwag](https://arxiv.org/pdf/1905.07830)
- [MMLU](https://arxiv.org/pdf/2009.03300.pdf)
- [HELM MMLU-Pro Leaderboard](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/mmlu_pro)
- [C-Eval 官方仓库](https://github.com/hkust-nlp/ceval)
- [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- [HELM](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/gpqa)
- [排行榜单](https://huggingface.co/spaces/lmarena-ai/chatbot-arena-leaderboard)
- [IFEval](https://arxiv.org/abs/2311.07911)
- [Leaderboard IFEval](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/ifeval)
- [AlpacaEval](https://tatsu-lab.github.io/alpaca_eval/)
- [WildBench](https://arxiv.org/pdf/2406.04770)
- [Leaderboard WildBench](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/wildbench)
- [ARC-AGI](https://arcprize.org/arc-agi)
- [Leaderboard Safety Scenarios](https://crfm.stanford.edu/helm/safety/latest/#/leaderboard)
- [Leaderboard AIR-Bench](https://crfm.stanford.edu/helm/air-bench/latest/#/leaderboard)
- [攻击者也能通过自动优化提示（如 Greedy Coordinate Gradient, GCG）来绕过安全防护](https://arxiv.org/pdf/2307.15043)
- [报告](https://www.nist.gov/system/files/documents/2024/12/18/US_UK_AI%20Safety%20Institute_%20December_Publication-OpenAIo1.pdf)
- [Clio: Privacy-Preserving Insights into Real-World AI Use](https://arxiv.org/abs/2412.13678)
- [MedHELM](https://arxiv.org/abs/2505.23802)
- [PROVING TEST SET CONTAMINATION IN BLACK BOX LANGUAGE MODELS](https://arxiv.org/pdf/2310.17623)
- [Language model developers should report train-test overlap](https://arxiv.org/abs/2410.08385)
- [许多基准存在标注错误或噪声](https://arxiv.org/abs/2502.03461)
- [修正后的 SWE-Bench Verified](https://openai.com/index/introducing-swe-bench-verified/)
- [Humanity's Last Exam](https://agi.safe.ai/)
