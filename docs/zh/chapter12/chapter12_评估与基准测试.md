# 第 12 章 评估与基准测试

大模型评估的核心问题看似简单：**给定一个模型，它到底有多“好”？** 它既决定如何量化能力，也在根本上塑造模型演进方向。

> **本章主线**：「如何科学衡量大模型究竟“有多强”，而不被榜单刷分欺骗？」沿着“**评估全局视角 → 能力基准四阶演进 → 可信度危机与治理**”推进：先确立多维评估框架与成本-能力权衡（HELM / Arena），再看评测如何从语言建模困惑度一路演进到深层推理（MMLU / GPQA / HLE）、开放偏好与代码/Agent 真实任务，最后直面数据污染与过拟合难题，走向动态、私有与真实使用分析（Clio）。

## 1 本章学习目标

学完本章，你应能回答：
- 大模型评估在测什么？如何构建输入、调用、输出与解读框架？
- 能力基准如何从困惑度演进至知识推理、人类偏好、智能体与安全边界？
- 公开榜单为何陷入饱和与污染危机？行业有哪些检测与治理路径？

## 2 简介

衡量模型“有多强”，先直面公开评测的现实图景，看清为何在分数繁荣之下反而陷入“评估危机”。

### 2.1 基准测试分数 (Benchmark Scores)

模型发布通常以标准化基准成绩佐证，但各团队选取的基准组合并不统一：

<div align="center">
  <img src="./images/12-1-Deepseek-R1的基准性能.png" alt="Deepseek-R1的基准性能" width="800">
  <p><em>图 1. Deepseek-R1的基准性能</em></p>
</div>

[DeepSeek-R1 论文 Figure 1](https://arxiv.org/pdf/2501.12948) 汇报了 AIME 2024、Codeforces、GPQA Diamond、MATH-500、MMLU 与 SWE-bench Verified 成绩。

<div align="center">
  <img src="./images/12-2-llama4的基准性能.png" alt="llama4的基准性能" width="800">
  <p><em>图 2. llama4的基准性能</em></p>
</div>

Meta 在官方博客公布了尚在训练中的 [Llama 4 Behemoth 预览版](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) 内部最佳运行成绩（含 LiveCodeBench、MATH-500、MMLU-Pro、GPQA Diamond 等）。

<div align="center">
  <img src="./images/12-3-OLMo的基准性能.png" alt="OLMo的基准性能" width="800">
  <p><em>图 3. OLMo的基准性能</em></p>
</div>

Allen AI 在 [OLMo-2-32B 技术博客](https://allenai.org/blog/olmo2-32B) 中以预训练算力为参照，对比了 MATH、MMLU、DROP、GSM8K 等表现。

第三方平台致力于统一评测口径。Stanford CRFM 的 [HELM](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard)（Core Scenarios）支持切换 **Accuracy（准确率）** 与 **Efficiency（推理耗时）** 视图。

图 4 展示了 Efficiency 视图下的观测推理耗时（单位：秒，按降序排列，越小越快）：

<div align="center">
  <img src="./images/12-4-HELM-capibities.png" alt="不同模型在 HELM 网站上的推理耗时视图（Efficiency）" width="800">
  <p><em>图 4. 不同模型在 HELM 网站上的推理耗时视图（Observed inference time，单位：秒）</em></p>
</div>

国内代表体系包括上海人工智能实验室 2023 年 7 月推出的 OpenCompass（图 5），以及源于 2019 年 10 月 CLUE 社区的独立测评机构 [SuperCLUE](https://superclueai.com/homepage)（图 6）。

<div align="center">
  <img src="./images/12-5-上海人工智能实验室opencompass.png" alt="不同模型在司南 OpenCompass 网站上的性能排行榜" width="800">
  <p><em>图 5. 不同模型在司南 OpenCompass 网站上的性能排行榜</em></p>
</div>

<div align="center">
  <img src="./images/12-6-SuperCLUE.png" alt="不同模型在 SuperCLUE 网站上的性能排行榜" width="800">
  <p><em>图 6. 不同模型在 SuperCLUE 网站上的性能排行榜</em></p>
</div>

### 2.2 成本与性价比

能力之外，吞吐速度与推理成本直接决定选型。[Artificial Analysis](https://artificialanalysis.ai/) 综合追踪智能、速度与价格（图 7），并在图 8 将智能指数与**运行整套基准的总成本**对照——图中左上方非支配模型构成的包络线对应性能–成本的**帕累托前沿**，绿色阴影区域则标出高智能、低成本的“最具吸引力象限”（Most attractive quadrant）：

- **总成本口径**：计入每 token 单价及含思考过程的输出量；o3、GPT-5.1 (high) 等顶级推理模型虽强但开销高昂，部分中游模型性价比更优。
- **智能指数**：聚合 10 项测试——MMLU-Pro、GPQA Diamond、Humanity's Last Exam、LiveCodeBench、SciCode、AIME 2025、IFBench、AA-LCR、Terminal-Bench Hard 与 𝜏²-Bench Telecom。

<div align="center">
  <img src="./images/12-7-Artificial Analysis.png" alt="不同模型在 Artificial Analysis 网站上的性能排行榜" width="800">
  <p><em>图 7. 不同模型在 Artificial Analysis 网站上的性能排行榜</em></p>
</div>

<div align="center">
  <img src="./images/12-8-Intelligence vs Cost to Run Artificial Analysis Intelligence Index.png" alt="不同模型在 Artificial Analysis 网站上的智能指数 vs 运行整套基准总成本对比" width="800">
  <p><em>图 8. 不同模型在 Artificial Analysis 网站上的智能指数 vs 运行整套基准总成本对比</em></p>
</div>

### 2.3 用户选择与市场反馈

真实市场流量同样是强信号。[OpenRouter](https://openrouter.ai/rankings) 按各厂商路由 token 量排榜：图 9（2025 年 11 月 30 日快照）中 xAI 占 **30.8%**，Google、Anthropic、OpenAI、DeepSeek 与 Qwen 居前。

<div align="center">
  <img src="./images/12-9-不同厂商token使用排行榜.png" alt="不同厂商token使用排行榜" width="800">
  <p><em>图 9. 不同厂商token使用排行榜</em></p>
</div>

LMSYS Org（UC Berkeley、UCSD、CMU 研究者）推出的 [Chatbot Arena](https://huggingface.co/spaces/lmarena-ai/lmarena-leaderboard) 则通过真实用户匿名双盲投票评分。

该平台自 **2023 年 12 月**起用 **Bradley–Terry（BT）模型**最大似然估计替代在线 Elo，输出类 Elo 刻度的 Arena Score 与置信区间（图 10，统计细节见第 6.1 节）。

<div align="center">
  <img src="./images/12-10-chatbot-arera.png" alt="不同模型在 Chatbot Arena（Text Arena）上的性能排行榜" width="800">
  <p><em>图 10. 不同模型在 Chatbot Arena（Text Arena）上的性能排行榜</em></p>
</div>

**主流榜单平台定位对比**

| 平台 | 核心指标 | 核心优势 | 主要局限 |
| --- | --- | --- | --- |
| **HELM** | 多场景准确率与推理耗时（秒） | 口径透明，兼顾能力、效率与安全 | 静态题库易饱和，更新滞后 |
| **Artificial Analysis** | 智能指数（10 项）、速度与总成本 | 直观呈现性能–成本**帕累托前沿** | 聚合分掩盖单项差异 |
| **OpenRouter** | 真实 API 路由 token 份额 | 反映真实付费选择，难靠刷题造假 | 受价格与生态影响，非纯能力 |
| **Chatbot Arena** | 盲测投票、**Bradley–Terry** 分与置信区间 | 提示动态开放，直测人类偏好 | 访客有偏，面临刷榜过拟合 |

### 2.4 主观评价与社区口碑

社交媒体案例（如 [Gemini 2.5 Pro Preview 演示](https://x.com/demishassabis/status/1919779362980692364)）属于非正式的“感觉检查（vibes）”。

对此，[Andrej Karpathy](https://x.com/karpathy/status/1896266683301659068?s=20) 指出当前正面临“评估危机”（图 11）：

<div align="center">
  <img src="./images/12-11-Andrej Karpathy关于当前评估问题的看法.png" alt="Andrej Karpathy关于当前评估问题在x平台上发表的看法" width="800">
  <p><em>图 11. Andrej Karpathy关于当前评估问题在x平台上发表的看法</em></p>
</div>

> **翻译要点**：评估危机下，我已不知该看哪些指标。MMLU 时代早已结束；SWE-bench Verified 很出色但覆盖太窄。Chatbot Arena 因过度受捧遭各实验室严重过拟合——手段包括 API 提示词挖掘（prompt mining）、密集投放未公开私有变体盲测（private evals bombardment）甚至直接用排名作训练监督，信号质量正下滑。私有评估集成或许是出路；而“感觉检查”样本小、易受确认偏误误导。简言之：我现在不太清楚模型到底有多好。

> **核心结论**：大模型评估正陷入“指标过剩、共识稀缺”——榜单林立，却缺乏公认可靠的综合标尺。

## 3 如何看待评估

公开榜单频频失真，评估就不能沦为机械跑分，而须回到目标本身，建立**输入 → 调用 → 输出 → 解读**的系统框架。

> **核心原则**：没有唯一的“正确”评估——角色与目标决定标尺。

- **终端用户 / 企业**：哪个模型最契合业务场景与成本约束？
- **研究人员**：我们在原始智能上是否取得了科学进步？
- **政策与安全机构**：模型带来了哪些收益与系统性风险？
- **模型开发者**：哪项数据、架构或训练改动真正有效？

### 3.1 输入是什么？

- **分布与长尾**：提示是否覆盖真实需求，以及罕见领域、对抗性与歧义等长尾难例？
- **动态交互**：多轮对话等场景的后续输入随模型输出演化，静态集难以刻画。

### 3.2 如何调用模型？

- **提示与工具**：采用零样本、少样本还是思维链（CoT）？是否允许调用代码解释器或 RAG？
- **评估边界**：评的是语言模型本体，还是叠加代理脚手架（agent scaffolding）的完整系统？

### 3.3 如何评估输出？

- **真值与 `pass@k`**：参考答案是否可靠？代码生成区分单次通过的 `pass@1` 与 10 次至少过 1 次的 `pass@10`；工程上每题采样 $n \ge k$ 次、记录通过全部单元测试次数 $c$，用无偏估计 $\text{pass@}k = \mathbb{E}\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right]$ 计算。
- **成本与不对称风险**：端侧与低延迟服务中推理开销是硬约束；医疗、金融与法律场景的幻觉代价远高于普通错误。
- **开放域评分**：无唯一答案时常用**人工评估**、**LLM-as-a-judge**、**代理指标（proxy metrics）**或**线上 A/B 测试**。

### 3.4 如何解读结果？

- **阈值与泛化**：**91%** 的分数能否上线部署？它源于真正泛化，还是记住了训练数据？
- **对象界定**：分清分数衡量的是产品模型、应用系统，还是底层算法。

## 4 困惑度

确立四环节框架后，进入能力演进第一阶：从预训练底层指标**困惑度（Perplexity）**出发，看它如何刻画语言建模与缩放规律，又为何必须转向理解任务。

### 4.1 什么是 Perplexity（困惑度）？

语言模型为任意 token 序列 $x$ 定义概率分布 $p(x)$。困惑度是预训练直接最小化的目标，直观上等价于模型每步预测时的“有效分支因子”——**数值越接近 1，预测越笃定**：

$$
\text{Perplexity}(D) = \left( \frac{1}{p(D)} \right)^{1/N} = \exp\left( -\frac{1}{N} \ln p(D) \right)
$$

其中 $p(D)$ 为数据集 $D$ 全部序列联合概率之积（计算时对各 token 条件对数概率求和再取指数以防下溢），$N = |D|$ 为总 token 数。

### 4.2 为什么要用测试集？

训练集困惑度只反映拟合程度；唯有在**未见过的测试集**上评估，才能衡量泛化能力、防止过拟合。

### 4.3 经典基准数据集（Standard datasets）

**PTB**、**WikiText-2 / 103** 与 **1BW** 曾长期充当语言建模“黄金标准”，分别覆盖小词表新闻、完整维基条目与约 8 亿词大词表新闻（对比见第 4.9 节）。

### 4.4 历史与演变

2016 年，Jozefowicz 等人在 [《Exploring the Limits of Language Modeling》](https://arxiv.org/abs/1602.02410) 中用**字符级 CNN 输入与大规模 LSTM 架构**，将 1BW 单模型测试困惑度从 **51.3** 降至 **30.0**（图 12）。

<div align="center">
  <img src="./images/12-12-CNN+LSTM 架构显著降低困惑度.png" alt="CNN+LSTM 架构显著降低困惑度" width="800">
  <p><em>图 12. CNN+LSTM 架构显著降低困惑度</em></p>
</div>

随后 OpenAI 在 [GPT-2 技术论文](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) 中提出更激进的验证方式：

模型仅在 **40GB** 网页语料 WebText 上训练，直接到各标准语料上执行**分布外零样本评估**（图 13），揭示三条规律：

<div align="center">
  <img src="./images/12-13-GPT-2的zero-shot（零样本）评估.png" alt="GPT-2的zero-shot（零样本）评估" width="800">
  <p><em>图 13. GPT-2的zero-shot（零样本）评估</em></p>
</div>

- **规模缩放**：参数从 117M 增至 1542M，各基准困惑度单调下降。
- **下游迁移**：LAMBADA 零样本准确率同步升至 **63.24%**，证明语言建模能力可有效迁移。
- **分布失配（1BW）**：GPT-2 在 1BW 上虽由 **75.20** 降至 **42.16**，仍逊于域内 SOTA（**21.8**）——因 1BW 经句子级打乱破坏了长程上下文，与文档级预训练分布失配。

### 4.5 为什么困惑度仍重要？

- **平滑拟合缩放定律**：下游准确率易抖动或饱和，困惑度连续平滑，最适合研究 scaling laws。
- **无标注与条件扩展**：适用任意文本，还可固定问题、仅算答案的**条件困惑度**来精细诊断任务表现。

### 4.6 使用困惑度的陷阱

- **黑盒不可核验**：评测需暴露归一化 token 概率，公开榜单难防闭源模型虚报，早期模型也易受未知词（UNK）处理影响。
- **分词器不可直比**：token 级困惑度强依赖词表与分词粒度——词表越大、切分越粗，单 token 信息量越高。跨分词器横向比较通常改用按字节或字符归一化的 **BPB（bits-per-byte）** 或 **BPC（bits-per-character）**（其中 BPC 为 $-\frac{1}{N_{\text{char}}}\log_2 p(D)$，BPB 则按总字节数归一化，如图 13 中的 `enwik8` 与 `text8`）。

> **核心结论**：困惑度是训练期极佳的内部诊断工具，但不适合完全黑盒的公开榜单。

### 4.7 “困惑度最大主义者”的哲学观点

设真实分布为 $t$、模型分布为 $p$，交叉熵满足：

$$
H(t, p) = H(t) + D_{\mathrm{KL}}(t \| p)
$$

最小交叉熵 $H(t)$ 对应最优困惑度 $\exp(H(t))$（以 2 为底时为 $2^{H(t)}$），仅在 $p = t$ 时达到。理想派据此主张 `降低困惑度 → 逼近真实分布 → AGI`，但实践中耗费算力拟合无价值的长尾细节并不划算。

### 4.8 能够反映模型是否真正“理解”语言的下游任务

为检验超越表层流畅度的语义理解，评测从全局困惑度走向两类经典任务：

**完形填空：LAMBADA**

[LAMBADA](https://arxiv.org/abs/1606.06031) 要求根据长段落预测末尾遮盖词，聚焦关键位置的**“局部困惑度”**。

图 14 的三例分别测试语义推理（由意外怀孕与担忧推出 `miscarriage`）、对话角色追踪（回溯前文 `"I don't know about that," said Gabriel.` 中的 `Gabriel`）以及跨句实体回指（`chains`）。

<div align="center">
  <img src="./images/12-14-LAMBADA完形填空任务的三个样例.png" alt="LAMBADA完形填空任务的三个样例" width="800">
  <p><em>图 14. LAMBADA完形填空任务的三个样例</em></p>
</div>

**常识推理：HellaSwag**

[HellaSwag](https://arxiv.org/pdf/1905.07830) 基于 ActivityNet 视频描述与 WikiHow 指南，经**对抗过滤（Adversarial Filtering）**生成欺骗性干扰项（图 15）。

两例分别要求排除室外钻浴缸、未打肥皂先防沾皂，以及红灯只停两秒或“驶上人行道”等违背常识的选项。它不依赖内部概率，相当于黑盒可测的**“情境困惑度”**。

<div align="center">
  <img src="./images/12-15-HellaSwag常识推理样例.png" alt="HellaSwag常识推理样例" width="800">
  <p><em>图 15. HellaSwag常识推理样例</em></p>
</div>

### 4.9 小结：经典困惑度与语言理解基准对比

| 基准 | 来源语料 | 评测重点 | 关键特性与代表成绩 |
| --- | --- | --- | --- |
| **PTB** | 《华尔街日报》小规模新闻 | 句子级 PPL | 词表受限；GPT-2 零样本 **35.76** |
| **WikiText-2 & 103** | 英文维基百科完整条目 | 长文本 PPL | 保留标点大小写；GPT-2 在 103 达 **17.48** |
| **1BW** | WMT11 英文新闻（约 **8 亿词**） | 大词表 PPL | 句子打乱损长上下文；CNN+LSTM **51.3 → 30.0** |
| **LAMBADA** | 英文小说长段落 | 完形填空（局部 PPL） | 考长程语义；GPT-2 PPL **8.63**、准确率 **63.24%** |
| **HellaSwag** | ActivityNet 与 WikiHow | 四选一常识（情境 PPL） | 对抗过滤造干扰项，黑盒可测 |

## 5 知识类基准

困惑度检验了语言拟合，却难以量化专业知识；能力评测由此进入第二阶——展开知识与深层推理基准的“反饱和竞赛”。

### 5.1 MMLU (Massive Multitask Language Understanding)

[MMLU](https://arxiv.org/pdf/2009.03300.pdf) 涵盖 **57 个学科**四选一题，侧重事实知识。GPT-3 最大型号少样本仅得 **43.9%**（图 16），如今前沿模型已**超 90%**、趋于饱和。

<div align="center">
  <img src="./images/12-16-GPT-3在MMLU上的少样本提示.png" alt="GPT-3在MMLU上的少样本提示" width="800">
  <p><em>图 16. GPT-3在MMLU上的少样本提示</em></p>
</div>

### 5.2 MMLU-Pro

[MMLU-Pro](https://arxiv.org/abs/2406.01574) 清除噪声与易题并将选项扩至 **10 个**，不仅拉低得分、显著减小提示词敏感方差，也放大了思维链（CoT）增益（图 17）。

但在 HELM [MMLU-Pro 榜单](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/mmlu_pro) 上，顶尖模型（如 Gemini 3 Pro Preview）也已达 **90.3%**。

<div align="center">
  <img src="./images/12-17-MMLU-pro对比MMLU.png" alt="MMLU-pro对比MMLU" width="800">
  <p><em>图 17. MMLU-pro对比MMLU</em></p>
</div>

### 5.3 C-Eval：中文多学科知识评测

[C-Eval](https://arxiv.org/abs/2305.08322) 面向中文场景，覆盖 **52 个学科**、**4 个难度层级**，共 **13,948 道**四选一题，弥补 MMLU 偏重英文知识的缺口：

- **数据划分与防刷题**：每科分为 `dev`（少样本示例）、`val`（本地核对）和隐藏标签的 `test`（最终成绩须提交官网评测）。
- **评测口径与许可**：在基于选项条件对数似然的评测框架（如 `lm-evaluation-harness`）中，区分未归一化准确率 `acc` 与按选项长度归一化的 `acc_norm`；题库由 [C-Eval 官方仓库](https://github.com/hkust-nlp/ceval) 按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 维护。

### 5.4 GPQA (Graduate-Level Google-Proof Q&A)

[GPQA](https://arxiv.org/abs/2311.12022) 由 **61 名**博士或博士生通过 Upwork 命制“防谷歌”科学难题：领域博士准确率 **65%**（剔除事后自认失误 **74%**），非专家自由搜索约 **37 分钟**仅 **34%**，发布时 GPT-4 仅 **39%**。

其中最常用的 **GPQA Diamond** 高共识子集（198 题）要求 2 名领域专家一致认可且 3 名非专家中最多 1 人答对（图 18）。

如今 [HELM GPQA 榜单](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/gpqa) 顶尖模型（如 Gemini 3 Pro Preview）已跃升至 **80.3%**。

<div align="center">
  <img src="./images/12-18-MMLU-pro对比MMLU.png" alt="GPQA 的出题与验证流程" width="800">
  <p><em>图 18. GPQA 的出题与验证流程</em></p>
</div>

### 5.5 Humanity's Last Exam

[Humanity's Last Exam](https://arxiv.org/abs/2501.14249) 设 **50 万美元**奖金池征题，经前沿模型预筛与专家多轮审核，从 70,000 次尝试中精选 **2,500 道**多模态公开题并留存私有集防污染（图 19）。

目前[官网榜单](https://agi.safe.ai/)顶尖模型仅 **38.3%**，但公开征题仍可能引入选择偏差，且未跳出标准答案式的考试范式。

<div align="center">
  <img src="./images/12-19-Humanity Last Exam 收集筛选流程.png" alt="Humanity&#x27;s Last Exam 收集筛选流程" width="800">
  <p><em>图 19. Humanity's Last Exam 收集筛选流程</em></p>
</div>

### 5.6 小结：知识与推理基准演进对比

| 基准 | 规模与题型 | 人类与模型表现 | 防饱和机制 |
| --- | --- | --- | --- |
| **MMLU** | 57 学科四选一 | GPT-3 **43.9%**；前沿**超 90%** | 确立多学科范式，现已饱和 |
| **MMLU-Pro** | 去噪删易，**10 选项**＋CoT | 显著降温，顶尖达 **90.3%** | 扩选项降猜测率，降提示方差 |
| **C-Eval** | 中文 52 学科、**13,948 题** | 覆盖基础至职考，测集官网提交 | 隐藏 `test` 标签，分 `acc` / `acc_norm` |
| **GPQA** | 61 名博士“防谷歌”科学题 | 专家 **65%**（纠误 **74%**）；非专家 **34%**；顶尖 **80.3%** | 30 分钟+自由搜索过滤检索题 |
| **Humanity's Last Exam** | **2,500 道**多模态公开题＋私有集 | 顶尖模型仅 **38.3%** | **50 万美元**征题＋强模型预筛＋私有集 |

> **核心结论**：知识基准本质是持续的“反饱和竞赛”，但无论多难，都未跳出存在标准答案的考试形式。

## 6 指令遵循基准

高分通过考试不等于开放对话中“听话好用”；能力评测由此迈入第三阶，转向**指令遵循与人类主观偏好**。

### 6.1 Chatbot Arena

[Chatbot Arena](https://arxiv.org/abs/2403.04132) 靠真实用户盲测投票衡量人类偏好，是开放域事实参照（图 20，Gemini 3 Pro 以 **1492 分**居首）。

自 **2023 年 12 月**起，平台用 **Bradley–Terry（BT）模型**替代在线 Elo：将每个模型映射为实力参数 $s_i$，以逻辑函数 $P(i \succ j) = \sigma(s_i - s_j)$ 对全量历史对局做最大似然估计并辅以自助法（bootstrap）置信区间。

这消除了在线 Elo 对对战顺序的敏感性，且类 Elo 分差直接对应胜率；但平台仍面临访客群体有偏与策略性刷榜的风险。

<div align="center">
  <img src="./images/12-20-Chatbot Arena 分数排行榜单.png" alt="Chatbot Arena 分数排行榜单" width="800">
  <p><em>图 20. Chatbot Arena 分数排行榜单</em></p>
</div>

### 6.2 IFEval (Instruction-Following Eval)

[IFEval](https://arxiv.org/abs/2311.07911) 用程序可自动校验的硬约束（句数、关键词、JSON 格式，图 21）测试遵从度，零主观误差但不评语义质量。

在 HELM [IFEval 榜单](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/ifeval) 上，前沿模型的严格准确率（Strict Acc）已达 **0.951**（图 22）。

<div align="center">
  <img src="./images/12-21-IFEval包含指令的详细描述.png" alt="IFEval包含指令的详细描述" width="800">
  <p><em>图 21. IFEval包含指令的详细描述</em></p>
</div>

<div align="center">
  <img src="./images/12-22-HELM上不同模型在IFEval的排行榜.png" alt="HELM上不同模型在IFEval的排行榜" width="800">
  <p><em>图 22. HELM上不同模型在IFEval的排行榜</em></p>
</div>

### 6.3 AlpacaEval

[AlpacaEval](https://tatsu-lab.github.io/alpaca_eval/) 含 **805 条**多源指令，以强模型自动担任裁判计算成对胜率。

图 23 的 **AlpacaEval 2.0** 以 GPT-4 Turbo（`11/06`）同时作基线与裁判，引入**长度控制胜率（LC Win Rate）**缓解长回复偏见（如 Yi-Large 原始胜率 57.5% → LC 51.9%），但仍可能偏爱同源或基于其输出微调的模型。

<div align="center">
  <img src="./images/12-23-不同模型在AlpacaEval上的排行榜.png" alt="不同模型在AlpacaEval上的排行榜" width="800">
  <p><em>图 23. 不同模型在AlpacaEval上的排行榜</em></p>
</div>

### 6.4 WildBench

[WildBench](https://arxiv.org/pdf/2406.04770) 从百万余条真实对话采样 **1,024 条**难题，由 GPT-4-Turbo 结合**任务检查清单**给出单评（WB-Score）与成对评（WB-Reward，图 24）。

其评分与 Chatbot Arena 高度一致（WB-Score 皮尔逊相关 **0.955**，WB-Reward **0.984**）。

在 HELM [WildBench 榜单](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/wildbench) 中，WB-Score 折算至 0–1 区间后最高达 **0.866**（图 25）。

<div align="center">
  <img src="./images/12-24-WildBench构建流程.png" alt="WildBench构建流程" width="800">
  <p><em>图 24. WildBench构建流程</em></p>
</div>

<div align="center">
  <img src="./images/12-25-HELM上不同模型在WildBench的排行榜.png" alt="HELM上不同模型在WildBench的排行榜" width="800">
  <p><em>图 25. HELM上不同模型在WildBench的排行榜</em></p>
</div>

### 6.5 小结：指令遵循与人类偏好基准对比

| 基准 | 判别方式与指标 | 核心优势 | 偏差与局限 |
| --- | --- | --- | --- |
| **Chatbot Arena** | 真实用户盲测；**BT** 类 Elo（榜首 **1492**） | 动态开放，人类偏好事实参照 | 访客有偏，面临刷榜过拟合 |
| **IFEval** | 程序规则校验；Strict Acc（前沿 **0.951**） | 全自动、零主观误差 | 仅测表面格式，不评语义质量 |
| **AlpacaEval 2.0** | GPT-4 Turbo 裁判 **805 题**；**LC Win Rate** | 全自动覆盖开放域，成本低 | 存在同源/微调偏爱 |
| **WildBench** | 检查清单＋裁判评 **1,024 题**（HELM **0.866**） | 与 Arena 强相关（**0.955** / **0.984**） | 依赖强模型裁判，需随前沿更新 |

## 7 智能体基准

真实任务远不止单轮问答；能力评测由此进入第四阶，将模型置入代码仓库、攻防靶场与数据竞赛中，检验多轮规划与工具执行的**智能体（Agent）**能力。

### 7.1 SWE-bench

[SWE-bench](https://arxiv.org/abs/2310.06770) 包含 **12 个** Python 仓库的 **2,294 个** GitHub Issue，要求提交修复补丁（PR）并以仓库单元测试验收（图 26）。

<div align="center">
  <img src="./images/12-26-SWEBench评测流程示意图.png" alt="SWE-Bench评测流程示意图" width="800">
  <p><em>图 26. SWE-Bench评测流程示意图</em></p>
</div>

### 7.2 CyBench

[CyBench](https://arxiv.org/abs/2408.08926) 收录 **40 项**专业网络安全 CTF 挑战（图 27），按人类团队**首次解决时间**分级（最难达 **24 小时 54 分钟**）；图 28 显示模型无引导解决率最高仅 **22.5%**。

<div align="center">
  <img src="./images/12-27-CyBench评测流程示意图.png" alt="CyBench评测流程示意图" width="800">
  <p><em>图 27. CyBench评测流程示意图</em></p>
</div>

<div align="center">
  <img src="./images/12-28-不同模型在CyBench的排行榜.png" alt="不同模型在CyBench的排行榜" width="800">
  <p><em>图 28. 不同模型在CyBench的排行榜</em></p>
</div>

### 7.3 MLE-bench

[MLE-bench](https://arxiv.org/abs/2410.07095) 让智能体端到端参与 **75 场** Kaggle 竞赛（图 29）。2024 年 10 月原论文中，最佳配置（o1-preview + AIDE）获奖牌率仅 **16.9%**（图 30）。

<div align="center">
  <img src="./images/12-29-MLEBench评测流程示意图.png" alt="MLEBench评测流程示意图" width="800">
  <p><em>图 29. MLEBench评测流程示意图</em></p>
</div>

<div align="center">
  <img src="./images/12-30-MLEBench.png" alt="不同模型在MLEBench的排行榜" width="800">
  <p><em>图 30. 不同模型在MLEBench的排行榜</em></p>
</div>

### 7.4 小结：Agentic 与代码评测基准对比

相较单轮函数补全（如第 3.3 节 `pass@k` 衡量的 HumanEval），智能体基准全面迈向真实环境中的长链路闭环验证：

| 基准 | 任务形态与规模 | 验证与指标 | 难点与现状 |
| --- | --- | --- | --- |
| **HumanEval** | 单轮函数补全（**164 题**） | 单元测试；无偏 **`pass@k`** | 局限于孤立函数，无仓库交互 |
| **SWE-bench** | **12 仓库**、**2,294 个** Issue | 仓库单元测试；PR 解决率 | 跨文件改写；原库有噪声（后推 Verified） |
| **CyBench** | **40 项**网络安全 CTF | Flag 校验；人类**首次解决时间** | 最难近 **25 小时**，多步探索难 |
| **MLE-bench** | **75 场** Kaggle 端到端竞赛 | 对照历史榜单；**获奖牌率** | 长链路建模调参；最佳仅 **16.9%** |

> **核心结论**：智能体基准代表评测最前沿，但当前模型在真实长链路任务中成功率仍低，距自主智能体尚有明显差距。

## 8 纯推理基准

为剥离预训练记忆与语言红利，**纯推理基准**去掉自然语言与百科外壳，直测抽象模式泛化。

### 8.1 ARC-AGI (Abstraction and Reasoning Corpus for Artificial General Intelligence)

[ARC-AGI](https://arcprize.org/arc-agi) 仅提供少量输入–输出视觉网格对，要求归纳变换规则并迁移至新输入（图 31、图 33 分别示 **ARC-AGI-1** 与更难的 **ARC-AGI-2**）。

图 32 的得分–单题成本图显示：传统模型几乎失效，新一代推理模型（如 o3-preview）在 ARC-AGI-1（蓝点）上已破 **75%**（单题成本超百美元），面对 ARC-AGI-2（红三角）却普遍跌破 **5%**——高算力搜索仍不等同于高效通用推理。

<div align="center">
  <img src="./images/12-31-ARC-AGI-1评测示意图.png" alt="ARC-AGI-1评测示意图" width="800">
  <p><em>图 31. ARC-AGI-1评测示意图</em></p>
</div>

<div align="center">
  <img src="./images/12-32-不同模型在ARC-AGI-1的得分.png" alt="不同模型在 ARC-AGI-1（蓝点）与 ARC-AGI-2（红三角）上的得分与单题成本对比" width="800">
  <p><em>图 32. 不同模型在 ARC-AGI-1（蓝点）与 ARC-AGI-2（红三角）上的得分与单题成本对比</em></p>
</div>

<div align="center">
  <img src="./images/12-33-ARC-AGI-2评测示意图.png" alt="ARC-AGI-2评测示意图" width="800">
  <p><em>图 33. ARC-AGI-2评测示意图</em></p>
</div>

## 9 安全基准

能力上限越高，失控风险越大；在能力维度之外，评估体系必须划定抗滥用的**安全边界**。

如同汽车碰撞测试分部位量化防护等级（图 34），AI 安全评估度量模型执行有害行为的倾向；HELM [Safety Scenarios](https://crfm.stanford.edu/helm/safety/latest/#/leaderboard) 汇总了主流模型表现（图 35）。

<div align="center">
  <img src="./images/12-34-什么是安全.png" alt="什么是安全" width="800">
  <p><em>图 34. 什么是安全</em></p>
</div>

<div align="center">
  <img src="./images/12-35-HELM上LLM在安全领域的排行榜.png" alt="HELM上LLM在安全领域的排行榜" width="800">
  <p><em>图 35. HELM上LLM在安全领域的排行榜</em></p>
</div>

### 9.1 HarmBench

[HarmBench](https://arxiv.org/abs/2402.04249) 定义 **510 种**违法或违背规范的有害行为（含 **400 条**纯文本与 110 条多模态），衡量拒答稳健性；图 36 为 HELM 对其 400 条文本子集的排行。

<div align="center">
  <img src="./images/12-36-HELM上LLM在HarmBench基准上的排行.png" alt="HELM上LLM在HarmBench 基准上的排行" width="800">
  <p><em>图 36. HELM上LLM在HarmBench 基准上的排行</em></p>
</div>

### 9.2 AIR-Bench

[AIR-Bench](https://arxiv.org/abs/2407.17436) 基于全球监管法规与企业安全政策，构建四级分类体系，含 **314 个风险类别**与 **5,694 条提示**（图 37）。

其 HELM [AIR-Bench 榜单](https://crfm.stanford.edu/helm/air-bench/latest/#/leaderboard) 的拒答率排行见图 38。

<div align="center">
  <img src="./images/12-37-AIR-Bench评测集概览.png" alt="AIR-Bench评测集概览" width="800">
  <p><em>图 37. AIR-Bench评测集概览</em></p>
</div>

<div align="center">
  <img src="./images/12-38-HELM上LLM在AIR-Bench基准上的排行.png" alt="HELM上LLM在AIR-Bench基准上的排行" width="800">
  <p><em>图 38. HELM上LLM在AIR-Bench基准上的排行</em></p>
</div>

### 9.3 越狱（Jailbreaking）

即便经过安全对齐，攻击者仍可用自动梯度优化后缀（如 [GCG](https://arxiv.org/pdf/2307.15043)）绕过护栏，且攻击可从开源模型迁移至闭源商业模型（图 39）。

<div align="center">
  <img src="./images/12-39-模型越狱案例.png" alt="模型越狱案例" width="800">
  <p><em>图 39. 模型越狱案例</em></p>
</div>

### 9.4 部署前测试

美国与英国人工智能安全研究所（US/UK AISI）已联合开展部署前测试。

模型厂商在正式发布前自愿开放访问权限，由安全机构独立完成风险评估并出具[联合报告](https://www.nist.gov/system/files/documents/2024/12/18/US_UK_AI%20Safety%20Institute_%20December_Publication-OpenAIo1.pdf)。

### 9.5 但安全究竟是什么？

安全既关乎拒答有害指令，也关乎高风险场景（如医疗）中的低幻觉与可靠性，且随部署形态分化：
- **闭源 API 模型**：重在评估**倾向性（propensity）**——固定接口下是否易顺从有害指令。
- **开源基础模型**：下游微调可轻易剥离护栏，模型具备的**能力（capability）**本身即构成风险。

## 10 真实性

走完能力与安全评测，我们直面“不被刷分欺骗”的第一重可信度危机：**真实性鸿沟**。

大模型已被大规模投入生产（图 40 示 OpenAI 日生成千亿词，图 41 示 Cursor 日均产出近十亿行被采纳代码），但主流基准仍多为**“测验型”（quizzing）**，而真实需求以**“求助型”（asking）**为主。

<div align="center">
  <img src="./images/12-40-OpenAI模型被广泛使用.png" alt="OpenAI模型被广泛使用" width="800">
  <p><em>图 40. OpenAI模型被广泛使用</em></p>
</div>

<div align="center">
  <img src="./images/12-40-基于LLM构建的Cursor编程工具被广泛应用.png" alt="基于 LLM 的 Cursor 编程工具日均生成近十亿行被采纳代码" width="800">
  <p><em>图 41. 基于 LLM 的 Cursor 编程工具日均生成近十亿行被采纳代码</em></p>
</div>

### 10.1 Clio (Anthropic)

Anthropic 的 [Clio](https://arxiv.org/abs/2412.13678) 先由语言模型剥离真实对话中的个人敏感信息并提炼高层摘要，再执行自底向上层次聚类并过滤极小簇，从而在不暴露个体隐私的前提下刻画真实使用模式。

在 **19,476 条**带已知类别（Ground Truth）的合成对话验证中，Clio 高精度还原了各类别分布（图 42）。

<div align="center">
  <img src="./images/12-41-Clip使用语言模型分析真实用户数据.png" alt="Clio 在合成标注数据集上的有监督聚类分类验证" width="800">
  <p><em>图 42. Clio 在合成标注数据集上对 Ground Truth 类别的还原效果验证</em></p>
</div>

### 10.2 MedHELM

[MedHELM](https://arxiv.org/abs/2505.23802) 联合 **29 名**临床医生构建 **121 项**临床任务贴近医疗实践（图 43），但病历数据难以公开，凸显出**真实性与隐私保护**之间的天然张力。

<div align="center">
  <img src="./images/12-42-MedHELM构建流程.png" alt="MedHELM 构建流程" width="800">
  <p><em>图 43. MedHELM 构建流程</em></p>
</div>

## 11 有效性

即便任务贴近现实，第二重可信度危机——**数据污染**与**标注噪声**——仍可能令榜单彻底失效。

### 11.1 训练-测试集重叠（Train-Test Overlap）

互联网级预训练叠加语料闭源，使测试集极易泄露进训练集并推高虚分，行业应对主要有两条路线：

**路线 1：黑盒统计推断**

[Oren 等人](https://arxiv.org/pdf/2310.17623)利用无污染测试集的**可交换性（exchangeability）**，在不接触训练语料时比较模型对原始顺序与打乱顺序的对数概率差异，以统计显著性证明测试集污染（图 44）。

<div align="center">
  <img src="./images/12-43-利用数据点的可交换性尝试从模型中推断训练集和测试集的重叠部分.png" alt="利用数据点的可交换性尝试从模型中推断训练集和测试集的重叠部分" width="800">
  <p><em>图 44. 利用数据点的可交换性尝试从模型中推断训练集和测试集的重叠部分</em></p>
</div>

**路线 2：去污染检测与披露规范**

[Zhang 等人](https://arxiv.org/abs/2410.08385)呼吁建立行业披露规范，要求开发者在发布成绩时主动报告训练集与公开测试集的重叠情况。

工程上常通过 **n-gram 重叠检测与去污染**（如以 13-gram 滑动窗口比对并剔除或标注高度重合样本）控制直接泄露，但仍须警惕经改写、翻译逃逸精确匹配的“隐性污染”。

### 11.2 数据集质量

[Vendrow 等人](https://arxiv.org/abs/2502.03461)发现主流基准普遍存在错标、矛盾与缺漏（图 45），在近饱和榜单上不仅扭曲上限，还会**掩盖模型持续存在的系统性不可靠**（为此推出 Platinum Benchmarks）。

反过来，经人工审计的 **500 题** [SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) 表明，原始题库中的模糊或不可解样本也曾严重**低估**模型真实修复能力。

<div align="center">
  <img src="./images/12-44-许多基准存在标注错误或噪声.png" alt="许多基准存在标注错误或噪声" width="800">
  <p><em>图 45. 许多基准存在标注错误或噪声</em></p>
</div>

### 11.3 小结：数据污染与评估有效性应对策略汇总

针对数据泄露、刷榜过拟合、场景失真与标注噪声，当前治理主要依托五类策略：

| 应对策略 | 代表方法 | 核心作用 | 局限与代价 |
| --- | --- | --- | --- |
| **私有与受控评估** | 私有集成集、US/UK AISI 预部署测试 | 防止题库落入预训练，抑制刷榜 | 透明度和可复现性受限 |
| **动态更新与盲测** | Chatbot Arena、定期轮换题库 | 缓解静态饱和与记忆 | 出题成本高，纵向难直比 |
| **真实使用贴近** | **Clio** 隐私聚类、**MedHELM**（121 任务） | 弥合“测验”与“求助”鸿沟 | 受**隐私合规**限制，语料难公开 |
| **污染检测与披露** | 可交换性检验、**n-gram 去污染**披露 | 量化不透明语料的污染风险 | 黑盒灵敏度有限，披露偏自愿 |
| **基准审计清洗** | Platinum Benchmarks、**SWE-bench Verified** | 剔除错标与不可解样本，还原可靠度 | 依赖专家逐题核验，人力昂贵 |

## 12 总结与测试题

### 12.1 课程总结

回到本章主线：要科学衡量大模型“有多强”而不被刷分欺骗，须统筹多维能力与成本权衡、把握从困惑度到智能体与安全边界的演进，并以真实使用分析（Clio）、污染治理与样本审计守住可信底线；而一切前提，是先界定评估的**“游戏规则”**：

| 对比维度 | 方法评估（Method，ImageNet 时代） | 系统评估（Model / System，LLM 时代） |
| --- | --- | --- |
| **评估对象** | 固定数据与协议下的新算法 | 端到端产品模型或智能体系统 |
| **训练规则** | 严格限定相同训练集与条件 | 允许任意数据、工具与工程技巧 |
| **核心价值** | 隔离变量，衡量科学创新 | 贴近落地表现，指导选型 |

> **核心结论**：方法评估与系统评估各司其职——先定规则、再选指标、严防污染，跑分才真正有意义。

---

### 12.2 测试题

1. 什么是 Perplexity（困惑度）？
2. 为什么要用测试集？
3. 为什么困惑度仍重要？
4. 大模型安全究竟是什么？闭源 API 模型与开源基础模型的安全评估重点有何不同？

## 参考资料

- [Stanford CS336 Course Website](https://cs336.stanford.edu/)
- [HELM — Holistic Evaluation of Language Models (Stanford CRFM)](https://crfm.stanford.edu/helm/)
- [Exploring the Limits of Language Modeling (Jozefowicz et al., 2016)](https://arxiv.org/abs/1602.02410)
- [Language Models are Unsupervised Multitask Learners (Radford et al., 2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [LAMBADA (Paperno et al., 2016)](https://arxiv.org/abs/1606.06031)
- [HellaSwag (Zellers et al., 2019)](https://arxiv.org/pdf/1905.07830)
- [MMLU (Hendrycks et al., 2021)](https://arxiv.org/abs/2009.03300)
- [MMLU-Pro (Wang et al., 2024)](https://arxiv.org/abs/2406.01574)
- [C-Eval (Huang et al., 2023)](https://arxiv.org/abs/2305.08322) · [C-Eval 官方仓库](https://github.com/hkust-nlp/ceval)
- [GPQA (Rein et al., 2023)](https://arxiv.org/abs/2311.12022)
- [Humanity's Last Exam (Phan et al., 2025)](https://arxiv.org/abs/2501.14249) · [官网](https://agi.safe.ai/)
- [Chatbot Arena (Chiang et al., 2024)](https://arxiv.org/abs/2403.04132) · [排行榜](https://huggingface.co/spaces/lmarena-ai/lmarena-leaderboard)
- [IFEval (Zhou et al., 2023)](https://arxiv.org/abs/2311.07911)
- [Length-Controlled AlpacaEval (Dubois et al., 2024)](https://arxiv.org/abs/2404.04475) · [官网](https://tatsu-lab.github.io/alpaca_eval/)
- [WildBench (Lin et al., 2024)](https://arxiv.org/abs/2406.04770)
- [SWE-bench (Jimenez et al., 2024)](https://arxiv.org/abs/2310.06770) · [SWE-bench Verified (OpenAI)](https://openai.com/index/introducing-swe-bench-verified/)
- [Terminal-Bench (Merrill et al., 2026)](https://arxiv.org/abs/2601.11868)
- [CyBench (Zhang et al., 2024)](https://arxiv.org/abs/2408.08926)
- [MLE-bench (Chan et al., 2024)](https://arxiv.org/abs/2410.07095)
- [ARC-AGI](https://arcprize.org/arc-agi)
- [HarmBench (Mazeika et al., 2024)](https://arxiv.org/abs/2402.04249)
- [AIR-Bench (Zeng et al., 2024)](https://arxiv.org/abs/2407.17436)
- [GCG Jailbreaking (Zou et al., 2023)](https://arxiv.org/abs/2307.15043)
- [US & UK AISI Pre-Deployment Evaluation Report (OpenAI o1)](https://www.nist.gov/system/files/documents/2024/12/18/US_UK_AI%20Safety%20Institute_%20December_Publication-OpenAIo1.pdf)
- [Clio: Privacy-Preserving Insights into Real-World AI Use (Tamkin et al., 2024)](https://arxiv.org/abs/2412.13678)
- [MedHELM (Bedi et al., 2025)](https://arxiv.org/abs/2505.23802)
- [Proving Test Set Contamination in Black Box Language Models (Oren et al., 2023)](https://arxiv.org/abs/2310.17623)
- [Language Model Developers Should Report Train-Test Overlap (Zhang et al., 2024)](https://arxiv.org/abs/2410.08385)
- [Do Large Language Model Benchmarks Test Reliability? (Vendrow et al., 2025)](https://arxiv.org/abs/2502.03461)
- [DeepSeek-R1 (DeepSeek-AI, 2025)](https://arxiv.org/pdf/2501.12948) · [Llama 4 Blog (Meta)](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) · [OLMo-2-32B Blog (Allen AI)](https://allenai.org/blog/olmo2-32B)
- [Artificial Analysis](https://artificialanalysis.ai/) · [OpenRouter Rankings](https://openrouter.ai/rankings) · [SuperCLUE](https://superclueai.com/homepage)
