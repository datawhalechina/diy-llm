# 第 9 章 缩放定律

斥资千万美元（例如用十万张 H100 训练一个月）开发前沿大语言模型（LLM）前，团队必须在**基础设施、数据配比、模型架构与超参数**上做出一次性的高风险决策。

传统深度学习依赖在大规模上反复试错调参，这在 LLM 时代已不可行。**缩放定律（Scaling Laws）**提供了破局的工程范式：先在**小规模**低成本拟合性能与规模的数学关系，再可靠外推至千亿级大模型。

> **本章主线**：围绕「**斥资千万美元训练大模型前，如何用小模型可靠外推最优配置与最终效果？**」这一核心工程问题，本章依次展开：**幂律现象与误差衰减直觉**（双对数直线与内在维度）$\to$ **单变量缩放规律**（数据量/质量/重复、架构选择、$\mu$P 超参跨规模迁移）$\to$ **联合缩放与算力最优分配**（Kaplan vs. Chinchilla 差异归因、过度训练与推理成本权衡、扩散/MoE 扩展）$\to$ **工业界低成本缩放实战**（Cerebras-GPT $\mu$Transfer、MiniCPM WSD 复用与 DeepSeek 超参外推）。

## 1 本章学习目标

本章聚焦三大核心问题，帮助你建立从理论直觉到工业落地的完整缩放视角：

- **幂律起源与单变量行为**：理解双对数线性衰减的理论直觉，掌握数据、架构与超参数（尤其是 $\mu$P）的缩放规律。
- **联合缩放与算力分配**：厘清 Kaplan 与 Chinchilla 的分歧成因，理解从训练最优转向推理最优的工程权衡。
- **跨范式扩展与工业实战**：掌握扩散模型、MoE 及 Cerebras-GPT / MiniCPM / DeepSeek 的低成本外推方案。

## 2 缩放定律的历史与背景

要确认「用小模型外推大模型」为何可行，先要看清这一范式的思想源头——缩放定律并非 LLM 时代的偶然发现，而是扎根于统计学习理论与三十年的实证学习曲线研究。

### 2.1 理论起源：样本复杂度

统计学习理论中的**样本复杂度（Sample Complexity）**定量刻画了达到目标精度所需的样本量。例如，VC 维（Vapnik-Chervonenkis dimension）理论给出的泛化误差上界为：

$$ \epsilon(\hat{h}) \le \epsilon(h^*) + \mathcal{O}\left(\sqrt{\frac{d}{m}}\right) $$

这本质上是理论版缩放定律，预测误差随样本量 $m$ 以 $1/\sqrt{m}$ 衰减；但它只刻画最坏情况上界，在实际任务中往往过于悲观。

延伸阅读可参考：
- [卡内基·梅隆大学 - VC Dimension and Model Complexity](https://www.cs.cmu.edu/~epxing/Class/10701/slides/lecture16-VC.pdf)
- [南京大学-高级机器学习-计算学习理论](https://www.lamda.nju.edu.cn/aml22/PPT/Chap12.pdf)

### 2.2 早期实证研究

<div align="center">
  <img src="./images/9-1-引用贝尔实验室论文.png" alt="引用贝尔实验室论文" width="800">
  <p><em>图 1. 引用贝尔实验室论文</em></p>
</div>

<div align="center">
  <img src="./images/9-1-训练数据与损失.png" alt="早期贝尔实验室关于（数据）缩放定律研究" width="800">
  <p><em>图 2. 早期贝尔实验室关于（数据）缩放定律研究</em></p>
</div>

**贝尔实验室（Cortes et al., NeurIPS 1993）**在 [《Learning Curves: Asymptotic Values and Rate of Convergence》](https://proceedings.neurips.cc/paper/1993/file/1aa48fc4880bb0c9b8a3bf979d3b917e-Paper.pdf) 中首次系统观测到：分类器测试误差随训练集增大呈**幂律衰减**，并提出可用小数据集拟合学习曲线以预测大数据表现（图 1、图 2）。

<div align="center">
  <img src="./images/9-2-混淆集消歧任务上的学习曲线.png" alt="混淆集消歧任务上的学习曲线" width="800">
  <p><em>图 3. 混淆集消歧任务上的学习曲线</em></p>
</div>

**Banko & Brill（ACL 2001）**在 [《Scaling to Very Very Large Corpora for Natural Language Disambiguation》](https://aclanthology.org/P01-1005.pdf) 中，以混淆集消歧任务（如据上下文区分 `{to, two, too}`）证明：**数据扩充带来的收益常远超算法微调**（图 3），由此确立了资源分配需权衡「算法研发」与「数据扩充」的工程视角。

<div align="center">
  <img src="./images/9-3-使用不同的曲线簇对测试数据集进行曲线拟合.png" alt="使用不同的曲线簇对测试数据集进行曲线拟合" width="800">
  <p><em>图 4. 使用不同的曲线簇对测试数据集进行曲线拟合</em></p>
</div>

<div align="center">
  <img src="./images/9-3-曲线簇.png" alt="三类候选学习曲线函数簇公式" width="800">
  <p><em>图 5. 三类候选学习曲线函数簇公式</em></p>
</div>

**Kolachina et al.（ACL 2012）**在 [《Prediction of Learning Curves in Machine Translation》](https://aclanthology.org/P12-1003.pdf) 中，用 Moses 系统跨 **30 种**语言对与领域，系统对比了指数簇（$\text{Exp}_{3}$、$\text{Exp}_{4}$、$\text{ExpP}_{3}$）、幂律簇（$Pow_3$、$Pow_4$）与对数簇（$ILog2$）对 BLEU 学习曲线的拟合效果（图 4、图 5）。

结果表明：三参数幂律函数（$Pow_3$）拟合最优，否定了「数据增益快速饱和」的悲观假设；仅凭约 **1 万句**平行语料即可将外推误差控制在 **1.5 BLEU** 以内。

<div align="center">
  <img src="./images/9-4-神经机器翻译学习曲线.png" alt="神经机器翻译学习曲线" width="800">
  <p><em>图 6. 神经机器翻译学习曲线</em></p>
</div>

<div align="center">
  <img src="./images/9-4-幂律学习曲线示意图.png" alt="三阶段幂律学习曲线示意图" width="800">
  <p><em>图 7. 三阶段幂律学习曲线示意图（Hestness et al., 2017）</em></p>
</div>

**Hestness et al.（2017）**的 [《Deep Learning Scaling is Predictable, Empirically》](https://arxiv.org/abs/1712.00409) 是神经网络缩放定律的真正先驱：他们跨越机器翻译、语言建模与语音识别验证了稳定的幂律关系（图 6），并提出经典的**三阶段学习曲线**（小数据区 $\to$ 幂律区 $\to$ 不可约误差区，图 7）。

更具前瞻性的是，作者在 2017 年便勾勒出三大现代 LLM 核心命题（图 8）：小数据区向幂律区跃迁的**准确率悬崖（“涌现”）**、以算力而非仅以数据规模外推目标精度的**计算缩放**，以及用低精度/稀疏加速换取更大规模训练来补回精度损失的**速度-精度权衡**。

<div align="center">
  <img src="./images/9-5-Hestness（2017）提出的关键概念.png" alt="Hestness（2017）提出的关键概念" width="800">
  <p><em>图 8. Hestness（2017）提出的关键概念</em></p>
</div>

## 3 LLM 的缩放行为

确立了学习曲线服从幂律的历史认知后，本章进入核心拆解：在保证其余维度充分饱和的前提下，**数据、模型架构与超参数**这三大单变量各自遵循怎样的缩放规律？

> **核心结论**：OpenAI 在 [《Scaling Laws for Neural Language Models》](https://arxiv.org/abs/2001.08361) 中证实，语言模型测试损失与**计算量**（$C$）、**参数量**（$N$）和**数据量**（$D$）均呈平滑幂律（图 9），且在跨分布测试（WebText2 训练，Wikipedia、Books 或 Common Crawl 测试）下依然成立（图 10）。

<div align="center">
  <img src="./images/9-6-随着模型规模、数据集规模和训练所用计算资源的增加，语言建模性能稳步提升.png" alt="随着模型规模、数据集规模和训练所用计算资源的增加，语言建模性能稳步提升" width="800">
  <p><em>图 9. 随着模型规模、数据集规模和训练所用计算资源的增加，语言建模性能稳步提升</em></p>
</div>

<div align="center">
  <img src="./images/9-7-训练数据和测试数据不同源下的缩放定律.png" alt="训练数据和测试数据不同源下的缩放定律" width="800">
  <p><em>图 10. 训练数据和测试数据不同源下的缩放定律</em></p>
</div>

### 3.1 数据 vs. 性能

数据缩放定律刻画数据集规模 $n$ 与**超额误差（Excess Error）**——即当前泛化误差与理论贝叶斯下限（不可约误差）之差——的映射关系。图 11 与下表概括了误差从最佳猜测衰减至不可约误差的三个阶段：

<div align="center">
  <img src="./images/9-4-幂律学习曲线示意图.png" alt="从最佳猜测误差到不可约误差的幂律学习曲线示意图" width="800">
  <p><em>图 11. 从最佳猜测误差到不可约误差的幂律学习曲线示意图</em></p>
</div>

**经典数据缩放三阶段对比**：

| 对比维度 | 小数据区 (Small Data) | 幂律区 (Power-law) | 不可约误差区 (Irreducible) |
| :--- | :--- | :--- | :--- |
| **典型表现** | 处于**最佳猜测误差**，等同“瞎猜” | 双对数坐标呈**线性下降** | 误差趋于平坦，触及**性能天花板** |
| **增数据收益** | 少量增加数据几乎无帮助 | 指数级增数据带来误差**稳定下降** | 再多数据也**无法继续降误差** |
| **核心瓶颈** | 样本过少，无法提取有效统计规律 | 训练样本量与任务内在缩放指数 $\alpha$ | **贝叶斯噪声误差**（标注/数据噪音）或**模型容量不足** |
| **工程判断** | 需先扩充基础训练语料规模 | 处于“缺数据”状态，**堆数据收益高** | 需换更大模型或提升数据信噪比 |

工程实践最关注幂律区向不可约误差区的拐点，用以判断模型是仍「缺数据」，还是已撞上容量或噪声天花板。

<div align="center">
  <img src="./images/9-9-数据大小与模型误差之间的幂律关系.png" alt="数据大小与模型误差之间的幂律关系" width="800">
  <p><em>图 12. 数据大小与模型误差之间的幂律关系</em></p>
</div>

在横纵轴均按指数刻度的**双对数图（Log-log plot）**上，测试损失（Loss）与训练 Token 数呈一条直线（图 12），数学上等价于幂律关系 $y = c x^{-\alpha}$。为什么误差按幂律衰减，且不同任务斜率悬殊？下面用两个极简理论示例建立直觉。

**示例 1：均值估计（为什么双对数图是直线？）**

设 $x_1, \dots, x_n \sim N(\mu, \sigma^2)$，用样本均值 $\hat{\mu} = \frac{\sum x_i}{n}$ 估计 $\mu$，其均方误差（MSE）满足指数为 $-1$ 的幂律：

$$\mathbb{E}[(\hat{\mu} - \mu)^2] = \frac{\sigma^2}{n}$$

两边取对数即得斜率为 $-1$ 的直线：

$$\log(\text{Error}) = -\log(n) + 2\log(\sigma)$$

一般地，若误差按 $1/n^\alpha$ 衰减，双对数图斜率即为 $-\alpha$。与固定维数参数估计（$\alpha = 1$）不同，神经网络在真实任务上的缩放指数慢得多（图 13）：**语音识别约 $-0.30$、机器翻译约 $-0.13$、语言建模约 $-0.095$**。

<div align="center">
  <img src="./images/9-10-三种不同任务的缩放指数.png" alt="三种不同任务的缩放指数" width="800">
  <p><em>图 13. 三种不同任务的缩放指数</em></p>
</div>

原因在于神经网络属于**非参数模型**（复杂度可随数据持续增长），其收敛速率受数据流形**内在维度（Intrinsic Dimension）$d$**制约——维度越高，指数 $\alpha$ 越小、学习越难。

**示例 2：高维预测与内在维度（为什么斜率变缓？）**

在 $d$ 维单位立方体上均匀采 $n$ 个带高斯噪声的点，可用直方图「切格子」法非参数估计未知函数 $f(x)$：

- **2D 偏差-方差权衡**：格子太小则每格样本过少、方差剧增；太大则函数近似粗糙、偏差过高。二维下取最优边长 $h = n^{-1/4}$，恰得 $\sqrt{n}$ 个格子、每格均值含 $k = \sqrt{n}$ 个样本，误差约 $1/\sqrt{n} = n^{-1/2}$。
- **推广至 $d$ 维**：平衡 $\text{Bias}^2 \propto h^2$ 与 $\text{Variance} \propto \frac{1}{nh^d}$，最优边长为 $h \propto n^{-1/(d+2)}$，均方误差推广为：

$$ \text{Error} \propto n^{-2/(d+2)} $$

取对数得直线 $y = -\frac{2}{d+2}x + C$，可见维度 $d$ 越大、斜率绝对值越小。在 [Bahri 等人 (2021) 的研究](https://arxiv.org/pdf/2102.06701) 的分段线性近似理论中，数据缩放指数为 $\alpha_D \approx 4/d$（图 14 纵轴即 $4/\alpha_D$）。

<div align="center">
  <img src="./images/9-11-维度与scaling laws斜率之间的关系.png" alt="维度与 scaling laws 斜率之间的关系" width="800">
  <p><em>图 14. 维度与 scaling laws 斜率之间的关系</em></p>
</div>

图 14 显示，合成数据（粉色点）紧贴理论黑虚线，CIFAR-10 / MNIST 等真实图像数据也呈明显正相关。但该理论存在局限：自然文本与图像的真实内在维度难以精确估计，现有估算器误差较大，尚不能断定缩放斜率仅由内在维度决定。

**数据构成（Data Composition）如何影响缩放定律？**

除数据总量外，数据分布与配比同样关键。[OpenAI 的 Scaling Laws 原论文](https://arxiv.org/pdf/2001.08361) 表明，改变测试集分布主要平移**截距**而非斜率（图 15），说明跨分布迁移只付出近似恒定的损失代价。

Hashimoto (2021) 在 [Model Performance Scaling with Multiple Data Sources](https://proceedings.mlr.press/v139/hashimoto21a/hashimoto21a.pdf) 中进一步系统刻画了多源混合比例 $q$ 对缩放曲线的影响（图 16）。

<div align="center">
  <img src="./images/9-12-数据组成只影响偏移量.png" alt="不同测试集分布主要只影响偏移量" width="800">
  <p><em>图 15. 不同测试集分布主要只影响偏移量</em></p>
</div>

<div align="center">
  <img src="./images/9-13-数据混合比例如何影响缩放定律.png" alt="数据混合比例如何影响缩放定律" width="800">
  <p><em>图 16. 数据混合比例如何影响缩放定律</em></p>
</div>

图 16 左图显示不同混合比例 $q$ 的曲线**斜率一致、截距不同**；右图表明单一数据源（$q=0$ 或 $1$）误差最高，均衡混合（$q \approx 0.5$）截距最低。这说明**指数 $\alpha$（斜率）由架构与任务内在维度决定，而常数 $C$（截距）由数据质量与多样性配比决定**，为小模型阶段调优数据配比提供了依据。

**数据重复（Data Repetition）与数据选择**

真实语料总量有限，多轮重复训练是否等价于新数据？[Scaling Data-Constrained Language Models](https://arxiv.org/pdf/2305.16264)（图 17）量化了数据受限时的收益衰减：

<div align="center">
  <img src="./images/9-14-重复数据与新数据对模型性能的影响.png" alt="重复数据与新数据对模型性能的影响" width="800">
  <p><em>图 17. 重复数据与新数据对模型性能的影响</em></p>
</div>

- **重复收益递减（图 17 左）**：$\le 4$ Epochs 时重复数据几乎等同新数据；超过 4 轮后收益迅速衰减；至 **$\approx 40$ Epochs** 时趋于完全饱和，继续重复几无价值。
- **数据受限的最优分配（图 17 右）**：固定 $9.3\times 10^{21}$ FLOPs（约 $10^{22}$ FLOPs）、唯一语料为 25B tokens 时，相比标准 Chinchilla 策略（**8.67B** 参数训 178B Tokens / 7.1 Epochs，Loss **2.376**），改用略小模型（**6.34B** 参数训 242B Tokens / 9.7 Epochs）可将 Loss 微降至 **2.359**——但幅度有限，无法根治数据瓶颈。

论文以饱和指数函数量化**有效数据量** $D'$：

$$ D' = U_D + U_D R_D^* \left(1 - e^{-\frac{R_D}{R_D^*}}\right) $$

其中 $U_D$ 为唯一 token 总量，$R_D = \text{Epochs} - 1$ 为额外重复次数（训 1 轮时 $R_D = 0, D' = U_D$），$R_D^* \approx \mathbf{15.4}$ 为衰减特征常数。随 $R_D$ 增大，$(1 - e^{-R_D/R_D^*})$ 趋近上限，表明 $D'$ 存在明确天花板。

面对「重复高质量语料」与「放宽过滤引入次优新数据」的权衡，CMU 研究将数据按质量分为 **E > D > C > A > B > F** 六个池子（图 18）：

<div align="center">
  <img src="./images/9-15-大数据下的数据选择策略.png" alt="大数据下的数据选择策略" width="800">
  <p><em>图 18. 大数据下的数据选择策略</em></p>
</div>

结论直击质量-数量权衡（Quality-Quantity Tradeoff）：**过滤阈值必须随算力预算动态放宽**。小算力下重复精选 E 桶（绿线）最优；中等算力下混入次优数据 E+D（蓝线）反超；大算力下则须放宽至 E+D+C（红线）——此时过度严苛过滤会引发重复饱和，**引入多样新数据比极致过滤更重要**。

### 3.2 模型大小/架构 vs. 性能

同一套小模型缩放曲线法同样适用于架构选型。对比不同参数量下的 Transformer 与 LSTM（图 19），Transformer 曲线始终位于下方，达到同等损失所需参数量远少于 LSTM。

<div align="center">
  <img src="./images/9-16-不同参数规模下Transformer 和 LSTM 性能的对比.png" alt="不同参数规模下Transformer 和 LSTM 性能的对比" width="800">
  <p><em>图 19. 不同参数规模下Transformer 和 LSTM 性能的对比</em></p>
</div>

<div align="center">
  <img src="./images/9-17-不同模型及架构的计算-性能（FLOPs vs 性能）图.png" alt="不同模型及架构的计算-性能（FLOPs vs 性能）图" width="800">
  <p><em>图 20. 不同模型及架构的计算-性能（FLOPs vs 性能）图</em></p>
</div>

[Scaling Laws vs Model Architectures: How does Inductive Bias Influence Scaling?](https://arxiv.org/pdf/2207.10551) 进一步系统比较了标准 Transformer（绿点）与多种架构变体（红点）的 FLOPs-性能曲线（图 20、图 21）。

跨架构与跨规模（Mini 至 XL）下，负对数困惑度与计算量均保持强烈的正相关；但不同归纳偏置会改变截距甚至斜率，因此架构选型必须在小规模绘制完整缩放曲线，切忌仅凭单点精度下结论。

<div align="center">
  <img src="./images/9-18-Transformer 及其各种变体的计算量与性能之间的关系.png" alt="Transformer 及其各种变体的计算量与性能之间的关系" width="800">
  <p><em>图 21. Transformer 及其各种变体的计算量与性能之间的关系</em></p>
</div>

### 3.3 超参数 vs. 性能

**优化器选择：Adam vs. SGD**

在 RHN（循环高速网络）上，[实验表明](https://arxiv.org/pdf/1712.00409) Adam 的测试损失曲线在全数据规模上始终低于 SGD（图 22），缩放特性更优。

<div align="center">
  <img src="./images/9-19-优化器对比.png" alt="优化器对比" width="800">
  <p><em>图 22. 优化器对比</em></p>
</div>

**模型深度与架构比例**

观察 [右图](https://arxiv.org/pdf/2001.08361)（图 23）：从 1 层增至 2 层带来显著跃升，超过 2 层后各深度几乎塌缩到同一条幂律曲线上。但注意左图若计入 Embedding 参数，缩放曲线会明显扭曲——因此 Kaplan 等人仅统计**非嵌入（non-embedding）参数**以剥离查表层干扰。

<div align="center">
  <img src="./images/9-20-layers数量对模型性能的影响.png" alt="layers数量对模型性能的影响" width="800">
  <p><em>图 23. layers数量对模型性能的影响</em></p>
</div>

在固定总参数量时，图 24 表明 Transformer 对三大形状比例均相当钝感：

<div align="center">
  <img src="./images/9-21-模型的宽度和深度对性能的影响.png" alt="模型的宽度和深度对性能的影响" width="800">
  <p><em>图 24. 模型的宽度和深度对性能的影响</em></p>
</div>

- **前馈层比例（$d_{ff} / d_{model}$）**：在 **1～4** 区间内几乎完全平坦（损失增量 $<0.3\%$），至 8 左右微升约 $1.7\%$，超过 **10** 后才显著恶化。
- **宽高比（$d_{model} / n_{layer}$）**：在约 **10～250** 宽泛区间内近乎平缓；同参数量下，**48 层 × 1600 维**与 **6 层 × 4288 维**最终 Loss 差距不到 **3%**。
- **注意力头维度（$d_{model} / n_{head}$）**：总参数不变时，单头维度取 64 或 128 对损失几乎无影响。

**批量大小（Batch Size）**

单批随机采样带来的梯度估计波动称为**噪声尺度（Noise Scale）**。图 25 表明：当批大小低于临界批大小（Critical Batch Size）时，增大批次能有效压低梯度噪声、近线性加速训练（Perfect Scaling）；超过临界值后梯度信号已充分清晰，继续扩批边际收益骤降（Ineffective Scaling）。

<div align="center">
  <img src="./images/9-22-批量大小与临界值.png" alt="批量大小与临界值" width="800">
  <p><em>图 25. 批量大小与临界值</em></p>
</div>

<div align="center">
  <img src="./images/9-23-临界批量大小与模型性能.png" alt="临界批量大小与模型性能" width="800">
  <p><em>图 26. 临界批量大小与模型性能</em></p>
</div>

图 26 进一步揭示了 $B_{\text{crit}} \propto L^{-4.8}$：**目标损失越低，训练能有效利用的临界批大小就越大**。因此在算力扩展时（图 27），可在临界批大小内通过**增大 batch size** 提升并行吞吐（保持更新步数近乎稳定），或**固定 batch size** 增加更新步数。

<div align="center">
  <img src="./images/9-24-选择最优的批量大小.png" alt="选择最优的批量大小" width="800">
  <p><em>图 27. 选择最优的批量大小</em></p>
</div>

**学习率与 $\mu$P 参数化**

标准参数化（SP）下，模型越宽、内部激活与梯度更新尺度越易失衡，导致最优学习率随规模显著下移（图 28 左），每次放大都须重新昂贵搜参。

[$\mu$P (Maximal Update Parametrization)](https://arxiv.org/pdf/2203.03466)（图 28 右）通过尺度感知的初始化与学习率缩放，使特征更新幅度跨宽度保持不变，从而让小模型最优学习率直接迁移至大模型（$\mu$Transfer）。

<div align="center">
  <img src="./images/9-25-标准做法与μP的改进.png" alt="标准做法与μP的改进" width="800">
  <p><em>图 28. 标准做法与μP的改进</em></p>
</div>

图 29 对应的 [表格](https://arxiv.org/pdf/2304.06875) 给出了模型宽度由 $M$ 放大 $r$ 倍至 $M'$ 时的具体变换，与 SP 的关键差异汇总如下表：

<div align="center">
  <img src="./images/9-26-μP的不同实现.png" alt="μP的不同实现" width="800">
  <p><em>图 29. μP的不同实现</em></p>
</div>

**SP vs. $\mu$P 关键超参缩放规则速查表**（Adam / AdamW 优化器，模型宽度扩大 $r$ 倍时；注：图 29 两列展示的是 $\mu$P 下基准模型 $M$ 到放大模型 $M'$ 的变换）：

| 参数类别 / 超参维度 | 标准参数化 (SP) | 最大更新参数化 ($\mu$P，宽度 $\times r$) | 核心作用 |
| :--- | :--- | :--- | :--- |
| **隐藏层矩阵学习率**（AdamW，QKV / 投影 / FFN） | 保持 $l$（最优 LR 随宽度**漂移下移**） | 缩放为 **$l / r$**（注：SGD 下保持 $l$） | 保持不同宽度下特征更新幅度一致 |
| **隐藏层矩阵初始化方差**（matrix-like） | 经典 SP 按 $1/\text{fan\_in}$ 缩为 $\sigma/r$；GPT-2 固定 std（如 0.02）则保持 $\sigma$ | 缩放为 **$\sigma / r$**（标准差 $\div \sqrt{r}$） | 防止网络变宽时激活值量级失衡 |
| **输出层乘子**（LM Head Multiplier） | 保持 $\tau$（无缩放） | 缩放为 **$\tau / r$**（Logits 缩至 $1/r$） | 控制输出 Logits 尺度保持稳定 |
| **Embedding / Bias / LayerNorm**（others） | 保持不变 | 学习率 **$l$**、方差 **$\sigma$**、乘子 **$\tau$** 均**保持不变** | 输入查表与归一化层不受宽度耦合 |
| **跨规模超参迁移** | 每次放大均需**重新搜索** | 支持 **$\mu$Transfer**，小模型调优直迁大模型 | 极大降低大模型调参成本 |

### 3.4 上游困惑度与下游任务的背离

<div align="center">
  <img src="./images/9-27-scaling 在不同的下游任务上表现不同.png" alt="scaling 在不同的下游任务上表现不同" width="800">
  <p><em>图 30. scaling 在不同的下游任务上表现不同</em></p>
</div>

图 30 给出了一条关键警示：左图负对数困惑度（Negative Log-Perplexity）随参数量呈清晰单调趋势，但右图 SuperGLUE 准确率却高度离散、缺乏线性相关性。**缩放定律最直接作用于上游困惑度，迁移至下游基准时存在显著不确定性**。

### 3.5 小结：单变量缩放的工程闭环

单变量缩放确立了「**小模型低成本筛选（数据配比/架构/优化器）$\to$ 拟合幂律并用 $\mu$P 锚定超参 $\to$ 外推大模型**」的基础方法论；但真实预训练受制于总算力天花板，下一节将转向多变量联合决策。

## 4 联合缩放：模型、数据与计算 (Joint Scaling)

单变量定律隐含「其他维度无限充裕」的假设，而现实训练必须在固定总算力预算 $C$ 下同时权衡模型规模 $N$ 与数据量 $D$——这正是联合缩放要解决的核心优化问题。

### 4.1 联合缩放定律

**模型大小 ($N$) 与数据量 ($D$) 的联合形式**

图 31 直观展示了容量与数据的耦合：小模型即便喂入海量数据，也很快撞上自身参数容量上限而趋平。

<div align="center">
  <img src="./images/9-28-参数_计算_数据的联合缩放2.png" alt="不同模型规模随训练数据量变化的联合缩放损失曲线" width="800">
  <p><em>图 31. 不同模型规模随训练数据量变化的联合缩放损失曲线</em></p>
</div>

为此，同期两项工作给出了经典的联合函数形式：

- **Rosenfeld et al. (2020)**：$\text{Error} = n^{-\alpha} + m^{-\beta} + C$，将总误差直观拆为数据瓶颈项、模型容量瓶颈项与不可约误差三部分。
- **Kaplan et al. (2020)**：$\text{Error} = [m^{-\alpha} + n^{-1}]^\beta$，聚焦可约误差并刻画容量与数据的平滑耦合。

<div align="center">
  <img src="./images/9-29-参数_计算_数据的联合缩放.png" alt="参数_计算_数据的联合缩放" width="800">
  <p><em>图 32. 参数_计算_数据的联合缩放</em></p>
</div>

图 32 验证了联合外推的工程精度：图 (a) 仅在左下角小模型/小数据区（绿点）拟合函数，图 (b)、(c) 外推至右上角大规模目标区（红点）时，ImageNet 与 WikiText-103 上的预测误差与实测值高度贴合对角线。

**算力预算与模型规模的权衡**

<div align="center">
  <img src="./images/9-30-不同算力预算下模型大小与性能的关系2.png" alt="不同固定算力预算下模型大小与测试损失的关系" width="800">
  <p><em>图 33. 不同固定算力预算下模型大小与测试损失的关系</em></p>
</div>

<div align="center">
  <img src="./images/9-30-不同算力预算下模型大小与性能的关系.png" alt="不同规模模型随训练算力增加的验证损失曲线" width="800">
  <p><em>图 34. 不同规模模型随训练算力增加的验证损失曲线</em></p>
</div>

联合权衡在固定算力下呈现清晰的 U 形结构：每档算力预算都有唯一最优模型规模（图 33）；动态轨迹上，小模型起步快但早早饱和，大模型收敛慢却在高算力区反超（图 34）。

### 4.2 Chinchilla：计算最优配比

早期 **Kaplan et al. (2020)** 得出 $N_{\text{opt}} \propto C^{0.73}$、$D_{\text{opt}} \propto C^{0.27}$，引导业界优先堆大参数量，使 GPT-3 等早期模型普遍训练不足。

**Chinchilla（Hoffmann et al., 2022）**为此并行采用三种互补方法交叉验证（以降低对单一拟合假设的依赖，图 35），彻底改写了行业共识：

<div align="center">
  <img src="./images/9-31-Kaplan-vs-Chinchilla.png" alt="Kaplan vs Chinchilla" width="800">
  <p><em>图 35. Kaplan vs Chinchilla</em></p>
</div>

**Chinchilla 三种拟合方法对比**：

| 对比维度 | Approach 1（固定模型 / 最小值包络） | Approach 2（IsoFLOP 等计算量） | Approach 3（参数化联合拟合） |
| :--- | :--- | :--- | :--- |
| **核心实验方法** | 固定模型规模，取各训练曲线**下包络线**（Minimum over runs） | 固定总 FLOPs，扫描不同 $(N, D)$ 组合找最优点 | 在 $(N, D)$ 网格上直接拟合全局联合函数 |
| **建模方式** | 非参数包络线，极少先验函数假设 | 固定算力 $C$ 下拟合 U 形 Loss 曲线最低点 | 参数化公式 $L(N, D) = E + AN^{-\alpha} + BD^{-\beta}$ |
| **缩放拟合结论** | $N_{\text{opt}}, D_{\text{opt}} \propto C^{\mathbf{0.50}}$，约 **20:1** | $N_{\text{opt}}, D_{\text{opt}} \propto C^{\mathbf{0.50}}$，约 **20:1** | 原文略有偏差；Besiroglu (2024) 修正后与前两者**一致** |
| **工程特点** | 直观鲁棒，但需大量完整衰减曲线 | **工业界最常用**（DeepSeek、Llama 3、MoE） | 便于任意外推，但对拟合实现与数据敏感 |

> **核心结论**：三种方法（经 Besiroglu et al., 2024 修正 Method 3 拟合代码错误后）一致表明，计算最优下**参数量 $N$ 与数据量 $D$ 应等比扩展**（约 **20 tokens/param**）。例如 Chinchilla-70B 仅用 70B 参数配 **1.4T** tokens，即超越训练不足的 175B GPT-3。

### 4.3 为什么 Kaplan 和 Chinchilla 差异这么大？

后续两项独立归因研究解开了两者指数悬殊（0.73 vs. 0.50）之谜（图 36、图 37），系统对比见下表：

<div align="center">
  <img src="./images/9-32-Explanation2.png" alt="解释 1：Porian et al. (2024) 论文标题" width="800">
  <p><em>图 36. 解释 1：Porian et al. (2024)《Resolving Discrepancies in Compute-Optimal Scaling of Language Models》</em></p>
</div>

<div align="center">
  <img src="./images/9-32-Method3-error.png" alt="解释 2：Pearce & Song (2024) 非嵌入参数计数与局部曲率对缩放指数的影响" width="800">
  <p><em>图 37. 解释 2：Pearce & Song (2024) 展示总参数（指数 0.51）与非嵌入参数（局部指数 0.78）如何复现 Kaplan 与 Chinchilla 的差异</em></p>
</div>

**Kaplan (2020) vs. Chinchilla (2022) 缩放律对比**：

| 对比维度 | Kaplan et al. (2020) | Chinchilla (Hoffmann et al., 2022) |
| :--- | :--- | :--- |
| **参数缩放指数** ($N_{\text{opt}} \propto C^a$) | **$a \approx 0.73$**（强偏向扩大模型） | **$a \approx 0.50$**（参数与数据等比扩展） |
| **数据缩放指数** ($D_{\text{opt}} \propto C^b$) | **$b \approx 0.27$**（数据增速显著偏慢） | **$b \approx 0.50$**（与参数量同步翻倍） |
| **最佳 Token / 参数比** | 随算力增加而**递减**（如 GPT-3 仅 **~2**） | 近似常数，约 **20:1**（如 70B 配 1.4T） |
| **参数统计口径** | 仅统计**非嵌入参数**（non-embedding） | 统计**全部参数**（含 Embedding / 输出头） |
| **差异成因（Porian et al., 2024）** | 漏算输出头 FLOPs、小模型 warmup 过长、LR/BS/$\beta_2$ 未随规模调优 | 修正三项细节后复现 **~0.50 / ~0.50**（且证实 LR 衰减非主因） |
| **差异成因（Pearce & Song, 2024）** | 非嵌入参数口径 + 小规模**局部曲率**偏移至 **~0.78** | 总参数口径下全局拟合指数约 **~0.51** |
| **工程策略倾向** | 优先堆大参数量，易造成早期模型**训练不足** | 同等算力下优先训练**更小但数据更充分**的模型 |

> **工程启示**：缩放定律的外推指数对**参数/算力统计口径**（是否含 Embedding 与输出头 FLOPs）及**小模型超参调优细节**极度敏感；做跨数量级外推前，必须保证小规模实验基线充分调优且口径自洽。

### 4.4 从训练最优到推理最优

Chinchilla 优化的是**单次训练成本**；但在真实部署中，高频**推理（Inference）成本**常远超训练开销。因此现代工业界普遍转向**过度训练（Over-training）**——投入远超 20:1 的语料充分压榨小模型潜能，以换取极致的线上推理性价比：

| 模型 | tokens / param |
| :--- | :--- |
| GPT-3 | **~2** |
| Chinchilla | **~20** |
| LLaMA 65B | **~22** |
| Llama 2 70B | **~29** |
| Mistral 7B | **~110**（第三方估计，官方未公布训练 token 数） |
| Llama 3 70B | **~215** |

这一演进清晰表明：业界愿意在预训练端多花数倍算力，换取同能力下更小、更快、更省钱的线上部署模型。

## 5 扩散模型的缩放法则

上述联合缩放与 IsoFLOP 方法大多基于自回归模型，这套范式能否跨架构泛化到非自回归模型（如扩散模型）乃至稀疏混合专家（MoE）？

[Likelihood-Based Diffusion Language Models](https://arxiv.org/pdf/2305.18619)（Gulrajani & Hashimoto, 2023）与后续 MoE 缩放研究（Abnar et al., 2025）给出了肯定答案。

两者证实：IsoFLOP 范式不仅适用于稠密自回归模型，也同样可靠地适用于扩散语言模型（图 38、图 39）与稀疏 MoE 架构。

<div align="center">
  <img src="./images/9-33-扩散模型的缩放法则1.png" alt="扩散模型的缩放法则1" width="800">
  <p><em>图 38. 扩散模型的缩放法则1</em></p>
</div>

<div align="center">
  <img src="./images/9-33-扩散模型的缩放法则2.png" alt="扩散模型与自回归模型的计算最优缩放曲线对比" width="800">
  <p><em>图 39. 扩散模型与自回归模型的计算最优缩放曲线对比</em></p>
</div>

图 38 分别给出了自回归（左）与扩散模型（右）的 IsoFLOP U 形曲线及星标最优点；将各档算力最优点相连得到图 39——虽然达到同等验证 NLL 时扩散模型所需 FLOPs 远高于自回归模型，但其计算最优前沿依然呈**平滑可预测的幂律下降**。

## 6 SCALING 的案例研究及实现细节

厘清理论规律与跨范式普适性后，最后回到最关键的工程落地命题：顶尖团队如何将缩放定律、$\mu$P 与高复用调度器组合起来，低成本完成从千万级代理模型到百亿/千亿大模型的精准外推？

### 6.1 Cerebras-GPT：$\mu$Transfer 实战

[Cerebras-GPT](https://arxiv.org/pdf/2304.03208) 严格遵循 Chinchilla 20:1 配比训练并开源了 **111M–13B** 共 7 个标准参数化（SP）模型，同时在 **111M–2.7B** 上对照开源了 **$\mu$P** 版本，完整公开了从代理搜参到跨尺度迁移的工程细节。

<div align="center">
  <img src="./images/9-34-使用mμP展现了更稳定的扩展规律.png" alt="Cerebras-GPT 与 Pythia、GPT-J、GPT-NeoX 在 The Pile 上的计算最优缩放曲线对比" width="800">
  <p><em>图 40. Cerebras-GPT（SP）与 Pythia、GPT-J、GPT-NeoX 的计算量-测试损失缩放曲线对比</em></p>
</div>

<div align="center">
  <img src="./images/9-35-使用mμP展现了更可预测的扩展规律.png" alt="使用μP展现了更可预测的扩展规律" width="800">
  <p><em>图 41. 使用μP展现了更可预测的扩展规律</em></p>
</div>

- **计算最优与可预测性**：遵循 Chinchilla 配比的 Cerebras-GPT（SP）在同等 FLOPs 下拥有比 Pythia 更优的缩放前沿（图 40）；改用 $\mu$P 后，各规模相对缩放律的损失波动大幅收窄（图 41）。
- **40M 代理模型零调参迁移**：团队对照 SP 实现了完整的 $\mu$P 规则（图 42，包括 MHA 缩放改为 $1/d_{\text{head}}$ 与隐藏层 LR/方差/输出乘子按宽度比缩放），仅在 **40M** 小模型上随机搜索三个超参（图 43）——$\eta_{\text{base}} = 6 \times 10^{-3}$、$\sigma_{\text{base}} = 0.08$、$m_{\text{emb}} = 10$——再通过 **$\mu$Transfer** 直接复用到 111M–2.7B 大模型，彻底省去大模型搜参开销。

<div align="center">
  <img src="./images/9-36-SP和mμP的详细实现细节比较.png" alt="SP和μP的详细实现细节比较" width="800">
  <p><em>图 42. SP和μP的详细实现细节比较</em></p>
</div>

<div align="center">
  <img src="./images/9-37-在小模型对三个关键超参数进行随机超参数搜索.png" alt="在小模型对三个关键超参数进行随机超参数搜索" width="800">
  <p><em>图 43. 在小模型对三个关键超参数进行随机超参数搜索</em></p>
</div>

### 6.2 MiniCPM：风洞实验与 WSD 高效缩放

面壁智能（源自清华 NLP 实验室）推出的 **MiniCPM** 凭借仅 **2B** 级参数，在发布时跨级击败一众 **7B** 开源模型（图 44）。其核心突破在于将 **$\mu$P 风洞实验** 与 **WSD 调度器** 结合，把缩放实验成本降至近线性。

<div align="center">
  <img src="./images/9-38-MiniCPM与其他SOTA模型的性能比较.png" alt="MiniCPM与其他SOTA模型的性能比较" width="800">
  <p><em>图 44. MiniCPM与其他SOTA模型的性能比较</em></p>
</div>

**$\mu$P 配置与模型风洞实验**

<div align="center">
  <img src="./images/9-39-使用muP稳定扩展.png" alt="使用muP稳定扩展" width="800">
  <p><em>图 45. 使用muP稳定扩展</em></p>
</div>

MiniCPM 的 $\mu$P 实现（图 45）搜得 `scale_emb = 12`、`scale_depth = 1.4`、`init_std = 0.1`、`lr = 0.01`，与 Cerebras-GPT（`10 / 0.08 / 6e-3`）高度接近，印证了 $\mu$P 超参的跨项目普适性。

<div align="center">
  <img src="./images/9-40-缩放曲线中的模型配置和训练配置.png" alt="缩放曲线中的模型配置和训练配置" width="800">
  <p><em>图 46. 缩放曲线中的模型配置和训练配置</em></p>
</div>

在「模型风洞实验」中，团队固定长宽比 $d_m / L$ 并等比构建 **9M–500M** 实验梯度（图 46），以最大仅 0.5B 的实验开销，拟合超参与数据缩放公式后直接外推至 **5 倍**规模的 **1.2B / 2.4B** 主模型。

**最优批次大小与学习率稳定性**

<div align="center">
  <img src="./images/9-41-三种不同规模模型使用不同批次大小进行训练的损失曲线.png" alt="三种不同规模模型使用不同批次大小进行训练的损失曲线" width="800">
  <p><em>图 47. 三种不同规模模型使用不同批次大小进行训练的损失曲线</em></p>
</div>

在 **9M、30M、170M** 模型上扫描（Batch Size, Tokens）等损失抛物线，串联各抛物线最低点（红线，图 47）并在双对数空间合并拟合（图 48），得出最优批大小随验证损失 $L$ 降低而单调增大的幂律：

$$ bs = \frac{1.21 \times 10^9}{L^{6.24}} $$

<div align="center">
  <img src="./images/9-42-连接最有批次大小.png" alt="连接最优批次大小" width="800">
  <p><em>图 48. 连接最优批次大小</em></p>
</div>

与此同时，图 49 验证了 $\mu$P 的跨规模稳定性：模型从 **0.04B** 放大 **50 倍**至 **2.1B**，最优学习率始终稳稳锚定在 **`0.01`** 附近。

<div align="center">
  <img src="./images/9-43-MiniCPM使用mμP保持了学习率的稳定性.png" alt="MiniCPM使用μP保持了学习率的稳定性" width="800">
  <p><em>图 49. MiniCPM使用μP保持了学习率的稳定性</em></p>
</div>

**WSD 调度器：将缩放实验成本降至近线性**

传统 Cosine 调度须预先绑定总步数，做 $m$ 种模型规模 × $n$ 种数据量实验需从头训练 **$O(mn)$** 次，算力代价极高。

MiniCPM 提出 **WSD（Warmup-Stable-Decay）** 调度器（图 50）：不同数据预算（如 `WSD(40N, 4N)` 与 `WSD(80N, 8N)`，$N$ 为参数量）完全共享前期**恒定稳定主干**，只需从任意检查点分叉做约 **~10%** token 的短程衰减即可充分收敛。

<div align="center">
  <img src="./images/9-44-学习率策略比较.png" alt="学习率策略比较" width="800">
  <p><em>图 50. 学习率策略比较</em></p>
</div>

<div align="center">
  <img src="./images/9-45-模型训练损失在WSD的衰减阶段突然下降.png" alt="模型训练损失在WSD的衰减阶段突然下降" width="800">
  <p><em>图 51. 模型训练损失在WSD的衰减阶段突然下降</em></p>
</div>

图 51 显示，进入仅占 ~10% token 的衰减阶段后，Loss 会**急剧跳降**至持平甚至低于完整 Cosine 调度（详尽调度器对比见第 6.3 节表格）。

**过度训练建模（Gadre et al., 2024）与 MiniCPM 联合拟合**

针对过度训练场景，Gadre 等人在 [Language models scale reliably with over-training and on downstream tasks](https://arxiv.org/abs/2403.08540) 中指出，过度训练的效率惩罚同样高度可预测（图 52）：

<div align="center">
  <img src="./images/9-46-验证集损失与计算量的关系.png" alt="验证集损失与计算量的关系" width="800">
  <p><em>图 52. 验证集损失与计算量的关系</em></p>
</div>

基于经典参数化公式（Hoffmann 原拟合 $\alpha \approx 0.34, \beta \approx 0.28$；Besiroglu 修正为 $\alpha \approx 0.35, \beta \approx 0.37$）：

$$ L(N, D) = E + AN^{-\alpha} + BD^{-\beta} $$

在 $\alpha = \beta$ 简化下，结合 $C = 6ND$ 与过度训练倍数 $M = D/N$，可改写为：

$$ L(C, M) = E + \left(aM^{\eta} + bM^{-\eta}\right) C^{-\eta} $$

其中 $\eta = \alpha / 2$，$a = A(1/6)^{-\eta}$，$b = B(1/6)^{-\eta}$。当 $M$ 增大时模型相对数据偏小，瓶颈由数据不足转向模型容量受限。

MiniCPM 同样采用 $L(N, D) = C_N N^{-\alpha} + C_D D^{-\beta} + L_0$ 在固定 $C = 6ND$ 下求极值，得到最优配比公式（此处 $\eta = \frac{\beta - \alpha}{\alpha + \beta}$）：

$$ \frac{N_{\text{opt}}}{D_{\text{opt}}} = K^2 \left(\frac{C}{6}\right)^{\eta} $$

团队并行采用**下包络法**（图 53）与**联合拟合法**（图 54）交叉验证：

<div align="center">
  <img src="./images/9-47-使用WSD在三种任务上进行扩展实验的结果.png" alt="使用 WSD 在三种任务（Code / English / Chinese Wikihow）上的扩展实验结果" width="800">
  <p><em>图 53. 使用 WSD 在三种任务（Code / English / Chinese Wikihow）上的扩展实验结果</em></p>
</div>

<div align="center">
  <img src="./images/9-48-使用WSD在三种任务上进行扩展实验的fit结果.png" alt="使用 WSD 在多任务及综合平均上的联合缩放拟合结果" width="800">
  <p><em>图 54. 使用 WSD 在多任务及综合平均上的联合缩放拟合结果</em></p>
</div>

在 $C = 10^{21}$ FLOPs 下，左下角 Ultratext 子图测得最优数据-模型比为 **95.60**，而右下角综合平均（Average）高达 **191.87（约 192 tokens/param）**——高出 Chinchilla 基准近一个数量级。

这说明「20:1 法则」并非普适常数：随着高质量数据筛选、架构演进与 WSD 充分退火的叠加，小模型可吸收的数据上限大幅提高。图 55 跨 **0.031B–2.0B** 模型的 12 组曲线进一步验证了 WSD 缩放外推的高精度。

<div align="center">
  <img src="./images/9-49-在不同模型规模和不同下游任务上使用WSD的缩放曲线.png" alt="在不同模型规模和不同下游任务上使用WSD的缩放曲线" width="800">
  <p><em>图 55. 在不同模型规模和不同下游任务上使用WSD的缩放曲线</em></p>
</div>

### 6.3 DeepSeek：免 $\mu$P 超参外推与 Multi-Step 调度

[DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954) 开源了初代 DeepSeek-V1，在同参数量下追平 LLaMA 2（图 56）。

在工程路线上，DeepSeek 走出了与前两者截然不同的务实路径：**不使用 $\mu$P**，而是直接通过大规模小模型实验拟合超参数与算力预算的幂律关系。

<div align="center">
  <img src="./images/9-50-DeepSeek与其他SOTA模型的性能比较.png" alt="DeepSeek与其他SOTA模型的性能比较" width="800">
  <p><em>图 56. DeepSeek与其他SOTA模型的性能比较</em></p>
</div>

**宽泛近最优区与超参幂律拟合**

<div align="center">
  <img src="./images/9-51-给定预算下批次大小和学习率的组合.png" alt="给定预算下批次大小和学习率的组合" width="800">
  <p><em>图 57. 给定预算下批次大小和学习率的组合</em></p>
</div>

图 57 热力图揭示了一个关键工程现象：淡黄色最浅区对应**最低泛化误差**（右图红星在 Batch Size $= 2^{20}$、LR $= 2^{-10}$ 附近），深蓝色底部超大批次误差最差；整体呈现**宽泛的近最优超参平台**。

据此，团队拟合出批大小与学习率随非嵌入算力 $C$ 的幂律（图 58：$B_{\text{opt}} \propto C^{0.3271}$，$\eta_{\text{opt}} \propto C^{-0.1250}$）。其中学习率散点虽略有聚集而非完美直线，但得益于宽泛近最优平台，仍足以支撑稳健的大规模外推。

<div align="center">
  <img src="./images/9-52-不同计算预算下最优批次大小和最优学习率的变化趋势.png" alt="不同计算预算下最优批次大小和最优学习率的变化趋势" width="800">
  <p><em>图 58. 不同计算预算下最优批次大小和最优学习率的变化趋势</em></p>
</div>

**Multi-Step 调度器与主流策略对比**

<div align="center">
  <img src="./images/9-53-不同学习率调度器对训练损失的影响.png" alt="不同学习率调度器对训练损失的影响" width="800">
  <p><em>图 59. 不同学习率调度器对训练损失的影响</em></p>
</div>

图 59 对比了 Cosine 与**多步（Multi-Step）分段常数调度器**：处理 **100B tokens** 后两者最终损失几乎一致，且多步衰减比例不敏感，因而可直接复用前 **80%** 第一阶段训练成果。三种主流调度策略的核心取舍如下表：

**主流学习率调度器对比**：

| 对比维度 | Cosine Decay（余弦退火） | WSD（MiniCPM） | Multi-Step（DeepSeek） |
| :--- | :--- | :--- | :--- |
| **调度形态** | 预热后全程平滑**余弦衰减** | **预热 $\to$ 恒定稳定 $\to$ 短衰减** | 预热后**分段常数阶梯衰减** |
| **断点续训 / 复用能力** | **差**：须预绑定总步数，续训常需重跑 | **极强**：共享稳定阶段，任意检查点分叉 | **强**：可复用前 **80%** 第一阶段成果 |
| **缩放实验效率** | 需 **$O(mn)$** 次从头完整训练 | 衰减仅占 **~10%** token，数据轴近**线性** | 阶段比例不敏感，显著降低 IsoFLOP 成本 |
| **最终损失表现** | 经典基准，收敛平滑 | 衰减阶段 Loss 急降，**持平或优于** Cosine | 100B tokens 训练后与 Cosine **基本一致** |

**IsoFLOP 外推跨越三个数量级**

<div align="center">
  <img src="./images/9-54-计算预算-模型规模和数据规模之间的Scaling-Law.png" alt="计算预算-模型规模和数据规模之间的Scaling-Law" width="800">
  <p><em>图 60. 计算预算-模型规模和数据规模之间的Scaling-Law</em></p>
</div>

为更准确计入注意力计算开销，DeepSeek 改用**单 token 非嵌入计算量 $M$（Non-Embedding FLOPs/Token，满足 $C = MD$）**表征模型规模。

借助 $10^{17}$–$3\times 10^{20}$ FLOPs 上的 IsoFLOP 曲线（图 60），团队拟合出最优模型计算规模 $M_{\text{opt}} \propto C^a$ 与数据规模 $D_{\text{opt}} \propto C^b$ 的增长路径。

<div align="center">
  <img src="./images/9-55-DeepSeek在不同训练计算预算下在验证集上的性能表现.png" alt="DeepSeek在不同训练计算预算下在验证集上的性能表现" width="800">
  <p><em>图 61. DeepSeek在不同训练计算预算下在验证集上的性能表现</em></p>
</div>

终极外推检验（图 61）令人震撼：**DeepSeek LLM 7B 与 67B**（$10^{23}$–$10^{24}$ FLOPs）的实测验证损失精准落在小规模拟合虚线上，成功跨越 **3 个数量级**完成性能预估。

### 6.4 其他模型的 Scaling Law

**LLaMA 3 (2024)**：[Llama 3](https://arxiv.org/abs/2407.21783) 依托 $6\times 10^{18}$–$10^{22}$ FLOPs 的 IsoFLOP 曲线指导旗舰配置（405B 配 15.6T tokens，约 **39:1**，图 62），并分两步完成下游预测（图 63）：先拟合「算力 $\to$ 标准化 NLL」，再映射「NLL $\to$ ARC-Challenge 准确率」，精准预测了 405B 的最终下游得分。

<div align="center">
  <img src="./images/9-56-Llama3的IsoFLOPs的Scaling-Law曲线.png" alt="Llama3的IsoFLOPs的Scaling-Law曲线" width="800">
  <p><em>图 62. Llama3的IsoFLOPs的Scaling-Law曲线</em></p>
</div>

<div align="center">
  <img src="./images/9-57-对ARC-Challenge的Scaling-law预测.png" alt="对ARC-Challenge的Scaling-law预测" width="800">
  <p><em>图 63. 对ARC-Challenge的Scaling-law预测</em></p>
</div>

**Hunyuan-Large (2024)**：将 IsoFLOP 拓展至 **MoE 混合专家**架构（图 64），围绕**激活参数量**建模计算效率前沿（外推最优激活参数 58.1B，实际采用 52B），测得计算最优时每个激活参数约匹配 **96 个训练 token**。

<div align="center">
  <img src="./images/9-58-Hunyuan混合专家模型的Scaling-Law.png" alt="Hunyuan混合专家模型的Scaling-Law" width="800">
  <p><em>图 64. Hunyuan混合专家模型的Scaling-Law</em></p>
</div>

**MiniMax-01 (2025)**：对比 Softmax、Lightning 与 Hybrid-lightning 三种注意力机制的算力缩放曲线（图 65），将**架构缩放定律**与 Chinchilla 式算力分配直接耦合，以缩放曲线而非单点基准驱动长上下文混合架构选型。

<div align="center">
  <img src="./images/9-59-MinMax-Scaling-Laws.png" alt="MiniMax-Scaling-Laws" width="800">
  <p><em>图 65. MiniMax-Scaling-Laws</em></p>
</div>

## 7 总结与测试题

### 7.1 课程总结

回扣本章主线：**如何在动用千万美元算力前用小模型可靠外推大模型？**全章给出了四层环环相扣的答案——

1. **幂律直觉**：误差随规模在双对数空间呈线性衰减，斜率受数据内在维度制约，截距由数据质量与多样性决定。
2. **单变量控制**：小模型可低成本筛选架构、优化器与数据配比，配合 **$\mu$P** 消除跨规模学习率漂移（但须警惕上游困惑度与下游指标的背离）。
3. **联合算力分配**：修正口径与实验细节后，训练最优遵循 Chinchilla **等比扩展（~20:1）**；工程部署则因推理成本普遍转向**过度训练**，且 IsoFLOP 范式已泛化至扩散模型与 MoE。
4. **工业实战落地**：三大开源标杆通过 $\mu$P/超参拟合 + 高复用调度器（WSD / Multi-Step），实现了跨越 1–3 个数量级的精准低成本外推（对比见下表）：

**三大工业界缩放实践对比**：

| 对比维度 | Cerebras-GPT | MiniCPM | DeepSeek LLM |
| :--- | :--- | :--- | :--- |
| **超参缩放路线** | **$\mu$P（$\mu$Transfer）** 跨规模零调参迁移 | **$\mu$P** + 固定长宽比（$d_m / L$） | **不使用 $\mu$P**，直接拟合 BS / LR 幂律 |
| **代理实验规模** | **40M** 搜参 $\to$ 迁至 **111M–2.7B** | **9M–500M** 风洞实验 $\to$ 迁至 **1.2B / 2.4B** | $10^{17}$–$3\times 10^{20}$ FLOPs $\to$ 外推 **7B / 67B** |
| **学习率调度** | 常规单次完整调度 | **WSD**（稳定期复用 + ~10% 短衰减） | **Multi-Step**（复用前 **80%** 训练阶段） |
| **缩放拟合方法** | 直接沿用 **Chinchilla 20:1** 法则 | WSD + **下包络法 & 联合拟合**（方法 3） | **IsoFLOP** 等计算量分析 |
| **关键实践经验** | $\mu$P 显著压低相对缩放律的损失偏差 | 最优比达 **~192 tokens/param**；$bs \propto L^{-6.24}$ | 近最优超参区间宽泛；外推 $10^3\times$ 算力精准吻合 |

此外，**LLaMA 3** 与 **Hunyuan-Large** 展示了 IsoFLOP 在下游预测与 MoE 激活参数配比上的延展，**MiniMax-01** 则示范了以缩放定律直接驱动新型注意力架构选型。

### 7.2 测试题

1. 为什么 Kaplan 和 Chinchilla 得到的 Scaling Laws 差异这么大？

## 参考资料

- [Cortes, Jackel, Solla, Vapnik, Denker (1993)](https://proceedings.neurips.cc/paper/1993/file/1aa48fc4880bb0c9b8a3bf979d3b917e-Paper.pdf) — 最早的数据 scaling law
- [Banko & Brill (2001)](https://aclanthology.org/P01-1005/) — NLP 数据 scaling
- [Kolachina et al. (2012)](https://aclanthology.org/P12-1003/) — 机器翻译的 power law
- [Hestness et al. (2017)](https://arxiv.org/abs/1712.00409) — 神经网络 scaling 的先驱
- [Kaplan et al. (2020)](https://arxiv.org/abs/2001.08361) — OpenAI Neural Scaling Laws
- [Rosenfeld et al. (2020)](https://arxiv.org/abs/1909.12673) — 联合 data-model scaling law
- [Hoffmann et al. (2022) — Chinchilla](https://arxiv.org/abs/2203.15556) — 训练最优 data-model tradeoff
- [Besiroglu et al. (2024)](https://arxiv.org/abs/2404.10102) — Chinchilla Method 3 的修正
- [McCandlish et al. (2018)](https://arxiv.org/abs/1812.06162) — Critical Batch Size
- [Bahri et al. (2021)](https://arxiv.org/abs/2102.06701) — 内在维度与 scaling law
- [Hashimoto (2021)](https://proceedings.mlr.press/v139/hashimoto21a.html) — 多数据源组成 scaling laws
- [Tay et al. (2022)](https://arxiv.org/abs/2207.10551) — 跨架构 scaling
- [Tay et al. (2022) — Scale Efficiently](https://arxiv.org/abs/2109.10686) — 上游 vs 下游的 divergence
- [Yang et al. (2022) — muP](https://arxiv.org/abs/2203.03466) — Maximal Update Parametrization
- [Muennighoff et al. (2023) — Data-Constrained LMs](https://arxiv.org/abs/2305.16264) — 数据重复
- [Gulrajani & Hashimoto (2023)](https://arxiv.org/abs/2305.18619) — Diffusion IsoFLOP
- [Abnar et al. (2025)](https://arxiv.org/abs/2501.12370) — MoE scaling laws (Apple)
- [CS336 Course Website](https://cs336.stanford.edu/)
- [卡内基·梅隆大学 - VC Dimension and Model Complexity](https://www.cs.cmu.edu/~epxing/Class/10701/slides/lecture16-VC.pdf)
- [南京大学-高级机器学习-计算学习理论](https://www.lamda.nju.edu.cn/aml22/PPT/Chap12.pdf)
- [《Learning Curves: Asymptotic Values and Rate of Convergence》](https://proceedings.neurips.cc/paper/1993/file/1aa48fc4880bb0c9b8a3bf979d3b917e-Paper.pdf)
- [《Scaling to Very Very Large Corpora for Natural Language Disambiguation》](https://aclanthology.org/P01-1005.pdf)
- [《Prediction of Learning Curves in Machine Translation》](https://aclanthology.org/P12-1003.pdf)
- [Bahri 等人 (2021) 的研究](https://arxiv.org/pdf/2102.06701)
- [OpenAI 的 Scaling Laws 原论文](https://arxiv.org/pdf/2001.08361)
- [Model Performance Scaling with Multiple Data Sources](https://proceedings.mlr.press/v139/hashimoto21a/hashimoto21a.pdf)
- [Scaling Data-Constrained Language Models](https://arxiv.org/pdf/2305.16264)
- [Scaling Laws vs Model Architectures: How does Inductive Bias Influence Scaling?](https://arxiv.org/pdf/2207.10551)
- [实验表明](https://arxiv.org/pdf/1712.00409)
- [μP (Maximal Update Parametrization)](https://arxiv.org/pdf/2203.03466)
- [表格](https://arxiv.org/pdf/2304.06875)
- [Likelihood-Based Diffusion Language Models](https://arxiv.org/pdf/2305.18619)
- [Cerebras-GPT](https://arxiv.org/pdf/2304.03208)
- [Language models scale reliably with over-training and on downstream tasks](https://arxiv.org/abs/2403.08540)
- [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954)
- [Llama 3](https://arxiv.org/abs/2407.21783)
