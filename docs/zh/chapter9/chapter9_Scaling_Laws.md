# 第 9 章 缩放定律

缩放定律（Scaling Laws）的核心价值在于它提供了一种高效、可预测的工程范式，用以指导大规模语言模型（LLM）的开发。想象一个场景：你拥有一个月内使用10万台H100 GPU的权限，目标是构建一个顶尖的开源语言模型。

面对如此庞大的资源，你需要做出一系列关键决策：

- 基础设施：搭建分布式训练框架。
- 数据：构建一个高质量的预训练数据集。
- 模型：选择架构、超参数，并决定模型规模和训练时长。

传统的深度学习范式是通过在大规模上进行大量昂贵的实验来调整超参数，这在LLM时代是不可行的。缩放定律提供了一种替代方案：在小规模上进行实验，建立性能与规模（数据、模型、计算）之间的可预测关系，然后将这些规律外推到大规模。这使得我们能够有目标的进行模型训练和优化，避免在千亿甚至万亿参数级别上进行盲目的试错。

## 1 本章学习目标

学习完本章，应该能够明白这些问题：

- 缩放定律的历史与背景，以及 LLM 的缩放行为。
- 联合缩放：模型、数据与计算 (Joint Scaling)。
- 扩散模型的缩放法则。

## 2 缩放定律的历史与背景

缩放定律并非凭空出现，它深深植根于统计学习理论和早期机器学习的实证研究。

### 2.1 理论起源：样本复杂度

理论家们早就开始研究“缩放”问题。在统计学习理论中，**样本复杂度（Sample Complexity）** 描述了要达到一定的学习效果需要多少样本。例如，VC维(Vapnik-Chervonenkis dimension) 理论给出了一个泛化误差的上界：

$$ \epsilon(\hat{h}) \le \epsilon(h^*) + \mathcal{O}\left(\sqrt{\frac{d}{m}}\right) $$

这本质上就是一个理论版的缩放定律，它预测了误差（Error）会随着样本量（m）的增加而以 $1/\sqrt{m}$ 的速率下降。但这些是**理论上的最坏情况上界**，并非实际的损失值，往往过于悲观。

如果你想要了解更多关于统计学习中关于样本复杂度的讨论，请参考：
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

这篇来自贝尔实验室并发表在 NeurIPS 1993 上的论文[《Learning Curves: Asymptotic Values and
Rate of Convergence 》](https://proceedings.neurips.cc/paper/1993/file/1aa48fc4880bb0c9b8a3bf979d3b917e-Paper.pdf)，可以说是最早的（数据）缩放定律研究。他们发现，分类器的测试误差会随着训练集大小的增加而呈现幂律衰减，并提出可以通过在小数据集上拟合学习曲线来预测模型在大数据集上的性能。这与现代缩放定律的思想如出一辙。

> 神经信息处理系统大会（英语：Conference on Neural Information Processing Systems，NeurIPS），前称NIPS，是一个机器学习和计算神经科学领域的学术会议，每年12月举行。1986年，加利福尼亚理工学院和贝尔实验室的学者提出设想。1987年首届举办。2000年前举办地均在美国丹佛，此后曾在美国、西班牙、加拿大多地举办。

<div align="center">
  <img src="./images/9-2-混淆集消歧任务上的学习曲线.png" alt="混淆集消歧任务上的学习曲线" width="800">
  <p><em>图 3. 混淆集消歧任务上的学习曲线</em></p>
</div>

Banko & Brill 这篇发表在 ACL 2001 上的经典的 NLP 论文[《Scaling to Very Very Large Corpora for Natural Language Disambiguation》](https://aclanthology.org/P01-1005.pdf)指出，在某些任务上，增加数据量带来的性能提升远超改进算法本身（**即更多的数据比更好的算法重要**）。他们绘制了对数-线性的性能曲线，并提出了一个至今仍有影响力的观点：我们应该权衡“花钱做算法研发”和“花钱做数据收集”的投入。

> Confusion Set Disambiguation（混淆集消歧） 是一种自然语言处理任务，旨在根据上下文，从一组容易混淆的单词中选出正确的那一个。
例子：
> 混淆集：{to, two, too}
> 句子：I am going ___ the store.
> 任务：模型需要根据上下文判断，这里应该填 to，而不是 two 或 too。

<div align="center">
  <img src="./images/9-3-使用不同的曲线簇对测试数据集进行曲线拟合.png" alt="使用不同的曲线簇对测试数据集进行曲线拟合" width="800">
  <p><em>图 4. 使用不同的曲线簇对测试数据集进行曲线拟合</em></p>
</div>

<div align="center">
  <img src="./images/9-3-曲线簇.png" alt="使用不同的曲线簇对测试数据集进行曲线拟合" width="800">
  <p><em>图 5. 使用不同的曲线簇对测试数据集进行曲线拟合</em></p>
</div>

Kolachina 等人发表在 ACL 2012 上的一项研究[《Prediction of Learning Curves in Machine Translation》](https://aclanthology.org/P12-1003.pdf)，它验证了 **“数据量”与“模型性能”之间存在可预测的数学关系（特别是幂律关系）** 。研究团队使用了当时主流的 Moses 统计机器翻译系统，在 30 种不同的语言对和领域组合（如英语-德语、英语-西班牙语新闻等）上进行了大规模实验。他们尝试用不同的数学公式来拟合“训练数据量 (x)”与“翻译质量 (y, BLEU分数)”之间的关系。

指数簇：$\text{Exp}_{3}$, $\text{Exp}_{4}$, $\text{ExpP}_{3}$
幂律簇：$Pow_3$, $Pow_4$
对数簇：$ILog2$

论文得出了几个关键结论：
- **幂律（Power Law）拟合效果最好**。参数的幂律函数（Pow3）通常能最准确地描述机器翻译系统的学习曲线。这意味着只要持续增加数据，模型性能就会持续提升，这否定了“性能会快速饱和”的悲观假设
- **性能是可预测的**。如果只有很少的平行语料（比如 1万句），他们的方法可以将预测误差控制在 1.5 BLEU 以内。即使完全没有平行语料，仅通过分析单语数据的特征（如形态复杂性），也能粗略预测出学习曲线的形状。

<div align="center">
  <img src="./images/9-4-神经机器翻译学习曲线.png" alt="神经机器翻译学习曲线" width="800">
  <p><em>图 6. 神经机器翻译学习曲线</em></p>
</div>

<div align="center">
  <img src="./images/9-4-幂律学习曲线示意图.png" alt="三阶段幂律学习曲线示意图" width="800">
  <p><em>图 7. 三阶段幂律学习曲线示意图（Hestness et al., 2017）</em></p>
</div>

Hestness（2017） 等人在[《Deep Learning Scaling is Predictable, Empirically》](https://arxiv.org/abs/1712.00409) 中，进行了最早的大规模神经网络缩放定律研究。他们发现，在机器翻译、语言建模、语音识别等多个任务中，模型性能都遵循一个可预测的幂律关系。他们还提出了著名的“三阶段”学习曲线：

- 小数据区 (Small Data Region)：数据太少，模型性能接近随机猜测。
- 幂律区 (Power-law Region)：性能随着数据量增加而稳定提升，在对数-对数坐标系下呈线性。
- 不可约误差区 (Irreducible Error Region)：数据量足够大，性能达到瓶颈，受限于模型容量或任务本身的固有难度。

> Tatsu 每次讲 scaling laws 都会专门提这篇论文："Hestness et al. 2017 是真正的 neural scaling 的起源，但他们没有得到应有的引用。这篇工作非常超前，他们跨多个 domain（MT、LM、Speech）建立了 scaling laws，并假设了 scaling 的形状。" 并且极具前瞻性，已经预示了“涌现”、“计算缩放”和“性能-精度权衡”等现代 LLM 领域的关键概念。

<div align="center">
  <img src="./images/9-5-Hestness（2017）提出的关键概念.png" alt="Hestness（2017）提出的关键概念" width="800">
  <p><em>图 8. Hestness（2017）提出的关键概念</em></p>
</div>

> "2017 年就已经能看到我们今天讨论的几乎所有现象。如果我们当时认真读并思考了这篇论文，可能早就看懂了这一整个时代。"

## 3 LLM 的缩放行为

当缩放数据集大小或参数时，总是假设另一个变量处于饱和程度。例如，如果正在缩放数据集大小，模型规模大小要远大于数据集大小所能使之饱和的程度。因为如果数据量远多于参数量，最终会达到饱和（渐近线），但我们试图避免接近渐近线。

OpenAI 在[《Scaling Laws for Neural Language Models》](https://arxiv.org/abs/2001.08361) 中发现，**语言模型性能与计算量 (Compute, C)、模型参数量 (Parameters, N) 和数据集大小 (Data, D) 之间都存在幂律关系**。

<div align="center">
  <img src="./images/9-6-随着模型规模、数据集规模和训练所用计算资源的增加，语言建模性能稳步提升.png" alt="随着模型规模、数据集规模和训练所用计算资源的增加，语言建模性能稳步提升" width="800">
  <p><em>图 9. 随着模型规模、数据集规模和训练所用计算资源的增加，语言建模性能稳步提升</em></p>
</div>

通常我们假设训练数据和测试数据分布是一样的。但即使训练数据和测试数据不同源（例如在 WebText2 上训练，在 Wikipedia、Books 或 Common Crawl 上测试），缩放定律依然成立。

<div align="center">
  <img src="./images/9-7-训练数据和测试数据不同源下的缩放定律.png" alt="训练数据和测试数据不同源下的缩放定律" width="800">
  <p><em>图 10. 训练数据和测试数据不同源下的缩放定律</em></p>
</div>

### 3.1 数据 vs. 性能

当我们提到数据缩放定律之类的概念时，意味着有某种简单的公式，将数据集大小(n)映射到超额误差（Excess error）。

> **超额误差**指的是你当前模型的泛化误差与理论最优模型（或贝叶斯最优模型）所能达到的最小可能泛化误差之间的差值。超额误差衡量的是你能通过更好的算法、更多数据、更优模型来“改进”的那部分误差，而不是无法通过改进模型或增加数据来消除的**不可约误差**（irreducible error）。

下图展示了误差从 Best Guess Error（最佳猜测误差）到不可约误差。

<div align="center">
  <img src="./images/9-4-幂律学习曲线示意图.png" alt="从最佳猜测误差到不可约误差的幂律学习曲线示意图" width="800">
  <p><em>图 11. 从最佳猜测误差到不可约误差的幂律学习曲线示意图</em></p>
</div>

- 在最佳猜测误差，此时模型的表现等同于“瞎猜”（比如在分类任务中，总是预测出现频率最高的那个类别）。在这个阶段，增加少量数据对性能几乎没有帮助；
- 在幂律阶段，数据量的指数级增加会带来误差的线性下降。只要在这个区域内，堆数据就能稳定地提升效果；
- 不可约误差区，无论你再加多少数据，误差也降不下去了。这通常是因为：
   - 数据本身的噪音（例如图片模糊、标注错误），这被称为贝叶斯误差（Bayes Error）。
   - 模型容量不足（模型太小，学不动了）。

我们主要关注的是从幂律区域（Power-law Region）到不可约误差区域，它能帮助我们判断当前模型是处于“缺数据”的状态（第二阶段），还是已经触碰到了“天花板”（第三阶段）。

<div align="center">
  <img src="./images/9-9-数据大小与模型误差之间的幂律关系.png" alt="数据大小与模型误差之间的幂律关系" width="800">
  <p><em>图 12. 数据大小与模型误差之间的幂律关系</em></p>
</div>

一个经验性的观察是，在x轴上绘制数据集大小，在y轴上绘制模型误差（Test Loss）。在双对数坐标系（log-log plot）上，它们呈现出线性关系。在数学上，双对数图上的直线意味着两个变量之间存在 **幂律（Power Law）** 关系。

> Log-log plot (双对数图)：一种特殊的图表，横轴和纵轴的刻度都是按 $10^1, 10^2, 10^3...$ 这样指数级排布的。这种图专门用来检测幂律关系。

横轴代表训练模型所用的数据量（token的数量），纵轴代表模型在测试集上的损失值（Loss）。Loss 越低，代表模型预测得越准，性能越好。图中的蓝点是实际实验数据，灰线是拟合的直线。

我们期望误差是单调的，用更多数据训练，误差会下降。但并不知道精确的函数形式，当我们说是幂律时，意思是在对数空间中是线性的。如果某个关系在双对数坐标下是线性的，意味着 x 轴和 y 轴之间存在幂律（Power Law，即 $y = c x^{-\alpha}$ 形式的幂函数）关系。但为什么误差会按幂律衰减？下面通过两个示例来解答。

**示例1：均值估计**

假设我们有一堆数据点 $x_1, ..., x_n$，它们服从正态分布 $N(\mu, \sigma^2)$。$\mu$ 是真实的均值（我们要猜的目标），$\sigma^2$ 是方差（数据的波动程度）。我们的**任务**是通过计算样本的平均值 $\hat{\mu} = \frac{\Sigma x_i}{n}$ 来估计真实的均值 $\mu$。

这样计算的误差是多少？

**均方误差（Mean Squared Error, MSE）** 衡量了你的估计值 $\hat{\mu}$ 和真实值 $\mu$ 之间差距的平方的期望计算公式如下：

$$\mathbb{E}[(\hat{\mu} - \mu)^2] = \frac{\sigma^2}{n}$$

我们发现误差与样本数量 $n$ 成反比。分母是 $n$，意味着**样本量 $n$ 越大，误差越小**。从幂律视角看，原误差 $\text{Error} = \frac{\sigma^2}{n} = \sigma^2 n^{-1}$，属于指数为 $-1$ 的幂函数。

对误差公式两边取对数：
$\log(Error)=-\log(n)+2\log(\sigma)$

如果你画一个坐标图，横轴是 $\log n$（数据量的对数），纵轴是 $\log(Error)$（误差的对数）。你会得到一条**直线**，其斜率是 $-1$。这解释了为什么在之前的内容（如 Kaplan 2020）中，我们在双对数坐标系下看到的是直线。

通用情况下，scaling law 的误差衰减速率为 $1/n^\alpha$（在双对数坐标系中斜率为 $-\alpha$），其中 $\alpha > 0$ 是缩放指数（决定误差随 $n$ 下降的速度）。

经典统计模型（如参数维数固定的线性回归）的误差衰减速率通常是 $1/n$（即 $\alpha=1$）。但神经网络的缩放指数通常要小得多，在不同的任务中，双对数图上的斜率在机器翻译中约为 $-0.13$，语音约为 $-0.30$，语言模型约为 $-0.095$。这些都比 $1/n$（$\alpha = 1$）的速率慢得多。为什么呢？

<div align="center">
  <img src="./images/9-10-三种不同任务的缩放指数.png" alt="三种不同任务的缩放指数" width="800">
  <p><em>图 13. 三种不同任务的缩放指数</em></p>
</div>

神经网络是非参数模型，可以拟合任意复杂函数。对于一个 $d$ 维空间中的非参数学习问题，其均方误差衰减速率随维度 $d$ 增大而变慢（如直方图估计下为 $n^{-2/(d+2)}$，见下方示例；Bahri 等人 2021 的分段线性近似理论中为 $n^{-4/d}$）。这意味着，**缩放定律的指数 $\alpha$ 反映了数据流形的“内在维度”**。指数越小，意味着任务的内在维度越高，学习难度越大。

> 这里的“非参数”不是说没有参数，而是指参数的数量不固定，或者说模型的复杂度可以随着数据量的增加而无限增长。

**示例2：2D 预测任务**

假设我们在一个二维平面（2D unit box）上均匀撒下 $n$ 个点 ($x_1...x_n$)。我们要预测目标函数 $f(x)$。真实值 $y$ 包含噪音 $N(0,1)$。

既然我们不知道 $f(x)$ 长什么样（非参数），最笨但也最有效的方法就是 **“切格子”**（直方图法）。我们将这个 2D 平面切成很多小方块，方块的边长设定为 $n^{-1/4}$。

> 为什么这样切？
这里有一个隐含的**偏差-方差权衡（Bias-Variance Tradeoff）**：
> - **方块太小**：每个方块里落入的样本太少，算出来的平均值波动很大（方差高）。
> - **方块太大**：方块里的函数变化太大，用一个平均值代表整个方块不准确（偏差高）。
>
> 因此，这里取了一个**最佳平衡点**，给出了最佳切法边长 $n^{-1/4}$。

边长是 $n^{-1/4}$，二维面积是 $(n^{-1/4})^2 = n^{-1/2} = 1/\sqrt{n}$，总面积是 1，所以方块总数是 $\sqrt{n}$ 个。

总样本 $n$ 除以方块数 $\sqrt{n}$，等于 $\sqrt{n}$。也就是说，**每个方块里平均有 $\sqrt{n}$ 个样本**。

统计学告诉我们，用 $k$ 个样本估算均值，误差（方差）与 $1/k$ 成正比。这里 $k = \sqrt{n}$。所以，**误差（Error） $\approx \frac{1}{\sqrt{n}}$**。

如果不是 2D，而是 $d$ 维空间，按照同样的偏差-方差权衡（$\text{Bias}^2 \propto h^2$，$\text{Variance} \propto \frac{1}{nh^d}$），最优方块边长为 $h \propto n^{-1/(d+2)}$。在 2D 时，均方误差是 $n^{-1/2}$；在 $d$ 维时，误差公式推广为：

$$ \text{Error} \propto n^{-2/(d+2)} $$

如果我们把上面的公式取对数（画在双对数图上），令 $y = \log(\text{Error})$，$x = \log(n)$，这就得到了直线方程：**$y = -\frac{2}{d+2}x + C$**（定性结论不变：维度 $d$ 越高，斜率绝对值越小；而在 Bahri 等人的分段线性近似理论中，数据缩放指数为 $\alpha_D \approx 4/d$，图 14 纵轴即为 $4/\alpha_D$）。

[Bahri 等人 (2021) 的研究](https://arxiv.org/pdf/2102.06701)，试图通过实验数据来证明：**Scaling Law 的斜率 $\alpha$ 确实是由数据的内在维度 $d$ 决定的。**

<div align="center">
  <img src="./images/9-11-维度与scaling laws斜率之间的关系.png" alt="维度与 scaling laws 斜率之间的关系" width="800">
  <p><em>图 14. 维度与 scaling laws 斜率之间的关系</em></p>
</div>

图中的**粉色点** (Teacher-Student)是人工合成的数据。可以看到它们完美地落在了一条直线上（黑色虚线）。这证明了在理论控制的实验中，Scaling Law 的斜率确实严格由维度决定。 **其他颜色点**(Real Datasets) 代表真实世界的图像数据集（如 CIFAR-10, MNIST）。有趣的是，它们也大致排列在直线上（虽然有些偏离，落在灰色虚线附近）。

这有力地支持了“内在维度理论”。它表明，无论是人工数据还是真实数据，**数据的内在维度越高（横轴越往右），Scaling Law 的斜率 $\alpha$ 就越小（纵轴值越大，因为是倒数），模型就越难训练。**

但是，内在维度的估计方法很不靠谱，所以这个结论并非无懈可击。对于像“猫的照片”或“莎士比亚的文字”这样的复杂数据，我们其实**无法精确计算**它的内在维度到底是多少。目前的估算算法（Estimators）往往误差很大，结果不稳定。因此，虽然图表显示出了相关性，但这可能部分归功于我们选择的估算方法凑巧吻合了理论。我们还不能 100% 确定 Scaling Law 完全只由内在维度决定。

**数据的构成（Data Composition）如何影响缩放定律？**

迄今为止的数据缩放：数据集大小与性能有何关系？
相关问题：数据集组成如何影响性能

在 [OpenAI 的 Scaling Laws 原论文](https://arxiv.org/pdf/2001.08361)中，模型只在 WebText2 上训练、在不同分布的数据集上测试，发现测试分布的变化主要只影响偏移量（即 $y=kx+b$ 中的 $b$），几乎不影响斜率——迁移到不同分布只付出近似恒定的损失代价。而训练数据的混合组成如何影响缩放定律，则由下文 Hashimoto (2021) 系统研究，这也为在小模型上进行数据配比实验提供了依据。

<div align="center">
  <img src="./images/9-12-数据组成只影响偏移量.png" alt="不同测试集分布主要只影响偏移量" width="800">
  <p><em>图 15. 不同测试集分布主要只影响偏移量</em></p>
</div>

Hashimoto 2021 在 [Model Performance Scaling with Multiple Data Sources](https://proceedings.mlr.press/v139/hashimoto21a/hashimoto21a.pdf) 论文中，系统研究了数据的构成（Data Composition）如何影响缩放定律。

<div align="center">
  <img src="./images/9-13-数据混合比例如何影响缩放定律.png" alt="数据混合比例如何影响缩放定律" width="800">
  <p><em>图 16. 数据混合比例如何影响缩放定律</em></p>
</div>

左图三条线代表三种不同的数据混合比例 $q$（例如 $q=0$ 代表全用数据源 A，$q=0.56$ 代表混合了数据源 B）。无论 $q$ 是多少，这三条线的**斜率（Slope）是一样的**。这意味着，无论你怎么混合数据，模型随着数据量增加而变强的**速率（Rate）**是不变的（即指数 $\alpha$ 不变）。虽然斜率一样，但线条的**高低位置（截距 Intercept）**不同。橙色线（$q=0.22$）明显比蓝色线（$q=0.00$）要低。这意味着在相同的数据量下，**更好的数据配比能带来更低的误差**。

右图横轴表示数据源的比例 $q$（从 0 到 1），0 代表只用数据源 A，1 代表只用数据源 B，0.5 代表各一半。当你只使用单一数据源（$q=0$ 或 $q=1$）时，误差截距最高（效果最差）。当 $q \approx 0.5$ 时，曲线达到最低点。这意味着**混合两种数据源（多样性）能显著降低模型的误差**

总结一下：
- **指数 $\alpha$（斜率）**：由模型架构或任务的内在维度决定。**单纯改变数据的混合比例，无法改变这个“学习速率”。**
- **常数 $C$（截距）**：由**数据质量和配比**决定。这张图告诉我们，通过优化数据配比（比如让数据更多样化），我们可以降低常数 $C$。

**Data repetition**

在实际训练中，数据量是有限的（Finite Data）。如果我们把同样的数据给模型看很多遍（即增加 Epochs），模型的性能还能像看新数据那样持续提升吗？

通常的 Scaling Laws 假设我们有无限的、不重复的新数据。但实际上，数据是有限的。出自[Scaling Data-Constrained Language Models](https://arxiv.org/pdf/2305.16264)论文的这张图展示了重复训练数据（多轮 Epochs）带来的收益递减效应。

<div align="center">
  <img src="./images/9-14-重复数据与新数据对模型性能的影响.png" alt="重复数据与新数据对模型性能的影响" width="800">
  <p><em>图 17. 重复数据与新数据对模型性能的影响</em></p>
</div>

左图的横轴虚线表示理想情况。假设“重复的数据”价值等同于“全新的数据”，如果这样，Loss 会一直线性下降。实线表示现实情况，可以看到这条线逐渐变平，不再下降。

4个 Epoch 以内实线和虚线几乎重合。这意味着重复数据在早期（约4次以内）的效果几乎和新数据一样好；超过4个 Epoch 后，实线开始明显偏离虚线，重复数据带来的收益迅速递减；约40个 Epoch 实线彻底变平。这意味着重复数据变得毫无价值（Worthless），此时再怎么训练，模型也学不到新东西了，甚至可能开始过拟合。

右图回答了"如果我必须重复数据，我该如何分配我的算力（模型做多大？训练多久？）"

蓝虚线代表固定的算力预算，在这条线上的任何点，花费的钱/时间是一样的。黑实线假设数据无限时的最佳配置（Chinchilla Optimal）。红实线是数据受限（必须重复数据）时的最佳配置。黄星 (标准策略)是建议训练 178B Tokens (7.1 Epochs)，用更大的模型 (8.67B 参数)。红星 (数据受限策略)建议训练 242B Tokens (9.7 Epochs)，用稍小的模型 (6.34B 参数)。

当你面临数据短缺，不得不重复使用数据时，为了达到最佳效果，你应该稍微缩小模型规模，并增加训练的轮数（Epochs）。但即便如此，你能达到的最低 Loss（2.359）也只能比标准策略（2.376）好一点点，无法改变大局。

有效数据量计算：

$$ D' = U_D + U_D R_D^* (1 - e^{\frac{-R_D}{R_D^*}}) $$

这个公式试图量化“重复数据到底值多少新数据”。$D'$ (Effective data)表示有效数据量，即模型感觉自己学到了多少知识；$U_D$ (Unique tokens)是唯一数据的数量（原始数据集大小）；$R_D$ (Repetition) 是额外重复次数，等于 $\text{Epochs} - 1$（仅训练 1 个 epoch 时 $R_D = 0$，$D' = U_D$）；$R_D^*$ 为重复数据价值衰减的特征常数（论文拟合值约 $15.4$）。公式里的第一项 $U_D$ 是基础数据量。第二项包含 $(1 - e^{-x})$ 形式，这是一个典型的**饱和函数**。

随着重复次数 $R_D$ 增加，这一项会逐渐趋向于一个常数上限。这意味着无论你重复多少次，有效数据量 $D'$ 都有一个天花板，不会无限增长。

如果要在大数据环境下进行数据选择，重复10次wiki 和 包含新的数据，哪一种会更好？下面这项来自于 CMU 的研究，本质上是**在重复使用数据与选择质量较低的新数据之间进行权衡**。

<div align="center">
  <img src="./images/9-15-大数据下的数据选择策略.png" alt="大数据下的数据选择策略" width="800">
  <p><em>图 18. 大数据下的数据选择策略</em></p>
</div>

图中将数据质量分成了不同等级的“池子”（Pools），E是最高，
D, C, A, B, F：质量依次递减。右图的绿线（Bucket E only）只用最高质量数据；蓝线（E+D）混合了次优数据；红线（E+D+C）进一步纳入普通数据（在大算力区最优）；黄线（E+D+C+A）则继续放宽并混入了质量更低的 A 桶数据。

上述研究的主要发现是数据选择策略应当随着训练规模（算力预算）的变化而变化。
- 如果你只是训练一个小模型（或做个Demo），只用最高质量的数据，哪怕数据量少点也没关系
- 如果你要训练 GPT-4 级别的超大模型，过于严格的数据过滤反而有害。你需要放宽标准，把那些“还凑合”的数据也喂给模型，因为在大规模下，新数据比数据质量更重要

---

回顾：
- 数据和误差之间存在对数-对数的线性关系
- 这种关系在不同领域和不同类型的模型中都很稳健
- 以均值估计为例，可以很好地理解理论
- 应用：数据收集/管理

---

### 3.2 模型大小/架构 vs. 性能

缩放定律同样适用于模型大小。通过在小规模上比较不同架构或超参数的缩放曲线，可以预测其在大规模下的表现。

问题：Transformer 真的比 LSTM 好吗？好多少？

训练一系列不同大小的 Transformer 和 LSTM 模型，绘制它们的性能-参数曲线。

<div align="center">
  <img src="./images/9-16-不同参数规模下Transformer 和 LSTM 性能的对比.png" alt="不同参数规模下Transformer 和 LSTM 性能的对比" width="800">
  <p><em>图 19. 不同参数规模下Transformer 和 LSTM 性能的对比</em></p>
</div>

Transformer 的曲线始终位于 LSTM 的下方；在以对数参数量为横轴的图中，这意味着达到相同的测试损失时，Transformer 所需的参数量远少于 LSTM（参数效率显著更高）。

<div align="center">
  <img src="./images/9-17-不同模型及架构的计算-性能（FLOPs vs 性能）图.png" alt="不同模型及架构的计算-性能（FLOPs vs 性能）图" width="800">
  <p><em>图 20. 不同模型及架构的计算-性能（FLOPs vs 性能）图</em></p>
</div>

在 [Scaling Laws vs Model Architectures: How does Inductive Bias Influence Scaling?](https://arxiv.org/pdf/2207.10551) 研究中，比较了标准 Transformer 与各种 Transformer 变体的负对数困惑度。

<div align="center">
  <img src="./images/9-18-Transformer 及其各种变体的计算量与性能之间的关系.png" alt="Transformer 及其各种变体的计算量与性能之间的关系" width="800">
  <p><em>图 21. Transformer 及其各种变体的计算量与性能之间的关系</em></p>
</div>

绿色点代表标准的 Transformer，红色点代表 Transformer 架构的特定变体或配置。标签（如 Mini, Small, Base, Large, XL）表示模型的大小（参数量）

在 Transformer 及其各种变体中，性能（以 Negative Log-Perplexity 衡量）与计算量（FLOPs）之间存在着强烈的正相关关系，并且这种关系在不同模型架构和不同模型大小下都普遍成立。

### 3.3 超参数 vs. 性能

**优化器选择：Adam vs SGD**

同样的方法可以用于比较优化器。[实验表明](https://arxiv.org/pdf/1712.00409)，在 RHN（Recurrent Highway Nets，循环高速网络）上，Adam 通常比 SGD 具有更好的缩放特性（即曲线更低）。

<div align="center">
  <img src="./images/9-19-优化器对比.png" alt="优化器对比" width="800">
  <p><em>图 22. 优化器对比</em></p>
</div>

**深度/宽度: layers 的数量**

一般认为，层数越深，效果会显著提升。但从[右图](https://arxiv.org/pdf/2001.08361)可以看出，从 1 层增加到 2 层会带来巨大性能提升。超过一定层数后，继续增加深度带来的收益会递减。

<div align="center">
  <img src="./images/9-20-layers数量对模型性能的影响.png" alt="layers数量对模型性能的影响" width="800">
  <p><em>图 23. layers数量对模型性能的影响</em></p>
</div>

需要注意的是，并不是所有参数得到的 scaling law 都是一样的！如果把 embedding 参数当做模型的一部分，得到的 scaling law 会非常不同（如左图）。呈现出来的不是线性关系。

> 如果把 embedding 参数也算进来，depth 的 scaling law 会变得"非常怪异"（very funky-looking）。所以他们决定排除所有 embedding 参数，只统计 non-embedding 参数。"因为你可以说服自己——embedding 只是查表，做 computation 的是其他参数。"

下图中，中间图的横坐标是宽度与深度的比值，不仅有不同大小的模型，还有不同的宽度/深度比值。在不同的横坐标，曲线的形状相似。可以看到在10~100之间表现最优。

<div align="center">
  <img src="./images/9-21-模型的宽度和深度对性能的影响.png" alt="模型的宽度和深度对性能的影响" width="800">
  <p><em>图 24. 模型的宽度和深度对性能的影响</em></p>
</div>

前馈层比例 (Feed-Forward Ratio) $d_{ff} / d_{model}$，这是 Transformer 内部 MLP 层（前馈网络）的宽度与模型隐藏层维度（Embedding size）的比例。在 $10^0$ (1) 到 $10^1$ (10) 之间，曲线几乎是平的。这意味着，这个比例设为 2、4 还是 8，对模型效果几乎没影响。只有当你把它设得特别大（比如 >10），模型参数都浪费在 MLP 上了，效果才会变差。

宽高比 (Aspect Ratio)$d_{model} / n_{layer}$，数值小代表 $d_{model}$ 小，$n_{layer}$ 大。模型是 **高瘦型**（Deep & Narrow）。数值大代表 $d_{model}$ 大，$n_{layer}$ 小，模型是**矮胖型**。你可以训练一个 **48层、1600维** 的模型，也可以训练一个 **6层、4288维** 的模型。只要总参数量一样，它们的最终 Loss 差距不到 3%。

注意力头维度$d_{model} / n_{head}$，即每个注意力头（Head）的大小。无论你把头的大小设为 64 还是 128，只要总参数量不变，对最终效果几乎没有影响。

**批量大小 (Batch Size)**

noise scale：在 batch 内随机采样时，你所预期的梯度噪声

<div align="center">
  <img src="./images/9-22-批量大小与临界值.png" alt="批量大小与临界值" width="800">
  <p><em>图 25. 批量大小与临界值</em></p>
</div>

当批量大小小于临界值时，增大批量大小能有效降低梯度噪声，训练速度近似线性提升（Perfect Scaling）。当批量大小超过临界值时，收益迅速递减（Ineffective Scaling）。

<div align="center">
  <img src="./images/9-23-临界批量大小与模型性能.png" alt="临界批量大小与模型性能" width="800">
  <p><em>图 26. 临界批量大小与模型性能</em></p>
</div>

当你尝试降低损失，也就是图形从左向右移动（横坐标是 10->6->4->3），critical batch size 会变大，相应的，整体的 batch size 就会更大。

所以，目标损失越小，可以使用的整体batch size 就越大。

<div align="center">
  <img src="./images/9-24-选择最优的批量大小.png" alt="选择最优的批量大小" width="800">
  <p><em>图 27. 选择最优的批量大小</em></p>
</div>

随着计算量和模型规模的增加，我们应该如何扩展训练规模？

- 大 batch size，步数不变
- 固定 batch size，更多步数

**学习率 (Learning Rate)**

当我们把模型做大时，学习率应该如何调整？通常如下左图所示，我们最优学习率依赖于模型规模。模型越大，最优学习率通常越小。

[μP (Maximal Update Parametrization)](https://arxiv.org/pdf/2203.03466) 这项工作（右图），通过一种特殊的参数化和初始化方案（尺度感知初始化），可以使得最优学习率在不同模型规模下保持稳定。这意味着你可以在小模型上找到最优学习率，然后直接将其用于训练万亿参数的大模型，无需重新调整。

<div align="center">
  <img src="./images/9-25-标准做法与μP的改进.png" alt="标准做法与μP的改进" width="800">
  <p><em>图 28. 标准做法与μP的改进</em></p>
</div>

下面的[表格](https://arxiv.org/pdf/2304.06875)展示了如何实现 $\mu$P。核心思想是根据模型的宽度变化比例 $r$ 来调整初始化和学习率。

<div align="center">
  <img src="./images/9-26-μP的不同实现.png" alt="μP的不同实现" width="800">
  <p><em>图 29. μP的不同实现</em></p>
</div>

假设我们要把模型 $M$ 放大到 $M'$，宽度扩大了 $r$ 倍：
*   **AdamW Learning Rate (matrix-like)**: 对于输入输出维度均随宽度缩放的**隐藏层矩阵参数**（如 QKV、输出投影及 FFN 权重矩阵），学习率需要**除以 $r$**（$l/r$）；输入嵌入层（Embedding）以及 Bias、LayerNorm 等属于 **others**，学习率保持不变（$l$）。
*   **Initialization Variance (matrix-like)**: 隐藏层矩阵参数的初始化方差同样**除以 $r$**（表记为 $\sigma/r$，即标准差除以 $\sqrt{r}$），以保证激活值量级在网络**变宽**时保持稳定；others（含 Embedding、Bias、LayerNorm）保持不变。
*   **Multiplier (output)**: 输出层（LM Head）的缩放因子需**除以 $r$**（$\tau/r$，即输出 logits 缩小为原来的 $1/r$），其余层的乘子保持不变。

总而言之，如果我们只是简单粗暴地把模型做大（Naive scale up），最佳学习率会变，导致训练困难。我们需要一种 **“感知缩放（Scaling Aware）”** 的初始化和学习率设置策略（即 $\mu$P），让超参数在不同规模的模型间保持稳定。

### 3.4 scaling 在不同的下游任务上表现不同

<div align="center">
  <img src="./images/9-27-scaling 在不同的下游任务上表现不同.png" alt="scaling 在不同的下游任务上表现不同" width="800">
  <p><em>图 30. scaling 在不同的下游任务上表现不同</em></p>
</div>

左图，横坐标是模型参数量（对数刻度），纵坐标是负对数困惑度（Negative Log-Perplexity，越高越好），二者呈现出很好的相关性。

右图，纵坐标是 superGLUE 准确率，就没有线性关系了。有的模型明显比其他模型更好。

> "这是我从上游到下游见过的最差的 correlation 之一。但这是一个非常重要的警示——scaling laws **通常只在 perplexity 侧适用**。从 perplexity 到 downstream 的 transfer 比你想象的要不确定得多。"

### 3.5 实践建议

在训练前可以有效选择优化器、模型深度、模型架构。先训练小模型，然后将结果外推，预测大模型的表现。

步骤：

- 在小模型上训练
- 建立某种扩展定律
- 设置最优超参数

## 4 联合缩放：模型、数据与计算 (Joint Scaling)

### 4.1 联合缩放定律

**模型大小 (N) 和数据量 (D)的联合缩放**

在固定的计算预算下，我们应该训练一个更大的模型，还是用更多的数据训练一个较小的模型？

为了科学地解决这个问题，我们需要一个公式，能同时把“数据量 ($n$)”和“模型大小 ($m$)”都考虑进去。这就是**联合缩放定律**。**Rosenfeld et al. (2020)** 和 **Kaplan et al. (2020)** 几乎同时提出了联合 data-model scaling law：

<div align="center">
  <img src="./images/9-28-参数_计算_数据的联合缩放2.png" alt="Joint scaling law forms" width="800">
  <p><em>图 31. Joint scaling law forms</em></p>
</div>

**Rosenfeld et al. (2020)** 提出 $Error=n^{-\alpha}+m^{-\beta} +C$，这个公式直观地把误差拆成了三部分：
- **数据带来的误差** ($n^{-\alpha}$)：数据越少，这部分误差越大。
- **模型带来的误差** ($m^{-\beta}$)：模型越小，这部分误差越大。
- **不可约误差** ($C$)：任务本身的难度底线。

这意味着，如果你的模型太小（$m$ 很小），中间那一项就会很大，无论你怎么增加数据（$n$），总误差都降不下来。

**Kaplan et al. (2020)** 提出 $Error = [m^{-\alpha} + n^{-1}]^\beta$，这是 OpenAI 提出的另一种形式，同样描述了模型大小和数据量之间的耦合关系，但考虑的是可约误差项，所以没有常数项C

下图展示的是，在绿色的小数据和小模型上训练，再扩展到红色的大数据和大模型上训练：

<div align="center">
  <img src="./images/9-29-参数_计算_数据的联合缩放.png" alt="参数_计算_数据的联合缩放" width="800">
  <p><em>图 32. 参数_计算_数据的联合缩放</em></p>
</div>

左图 (a) 展示了实验设计：横轴为数据量比例 $\log_2(n/N)$，纵轴为模型规模比例 $\log_2(m/M)$，绿色点为用于拟合缩放律的小规模训练实验，红色点为待外推的大规模目标；中图 (b) 与右图 (c) 分别在 ImageNet 和 WikiText-103 上对比了实测误差（横轴）与外推预测误差（纵轴），两者高度贴合对角线。

**Compute vs performance 上的权衡**

下面两张图（分别来自 Kaplan et al., 2020 与 Brown et al., 2020）展示了算力预算、模型大小与性能之间的权衡关系。

<div align="center">
  <img src="./images/9-30-不同算力预算下模型大小与性能的关系2.png" alt="不同固定算力预算下模型大小与测试损失的关系" width="800">
  <p><em>图 33. 不同固定算力预算下模型大小与测试损失的关系</em></p>
</div>

<div align="center">
  <img src="./images/9-30-不同算力预算下模型大小与性能的关系.png" alt="不同规模模型随训练算力增加的验证损失曲线" width="800">
  <p><em>图 34. 不同规模模型随训练算力增加的验证损失曲线</em></p>
</div>

图 33 中每一条颜色的线代表一个固定的算力预算。对于每一个固定的算力预算，都存在一个唯一的最优模型大小。如果你算力充足，就应该训练大模型；如果算力有限，训练大模型反而效果不如小模型。

图 34 中每一条颜色的线代表一个不同参数规模的模型：小模型一开始 Loss 下降很快（起步快），但很快就变平了；大模型一开始 Loss 比较高（起步慢，因为参数多、达到收敛所需步数/算力更多），但随着算力投入增加，它会反超小模型，并且 Loss 能持续下降到更低的位置。

### 4.2 Chinchilla

DeepMind 的 Chinchilla 论文 (Hoffman et al., 2022) 通过大规模实验，精确地拟合了这个联合缩放定律，并给出了一个惊人的结论：

> 对于给定的计算预算，模型大小和数据量应该按比例增加。

**Kaplan 的原始结论**：`N_opt ∝ C^{0.73}, D_opt ∝ C^{0.27}`——**tokens per param 随 compute 增加而减少**。这意味着你越有钱，越应该训**更大的模型**（相对较少的数据）。

之前的模型（如 GPT-3）普遍是“模型过大、训练不足”（Under-trained，即参数过多而训练数据过少）。Chinchilla 发现，要达到计算最优（Compute-optimal），数据量（tokens）和模型参数量的比例大约应为 20:1。

这意味着，一个 70B 的模型（Chinchilla-70B），应该用大约 $70B \times 20 = 1.4T$ tokens 来训练，其性能可以超过一个用更少数据训练的 175B 模型（GPT-3）。

<div align="center">
  <img src="./images/9-31-Kaplan-vs-Chinchilla.png" alt="Kaplan vs Chinchilla" width="800">
  <p><em>图 35. Kaplan vs Chinchilla</em></p>
</div>

> "我特别喜欢 Chinchilla 论文，因为它提供了三种不同方法来估计 data-model tradeoff——这是一种 robustify（鲁棒化）自己免于建模假设的方式。"

Chinchilla 使用了三种方法来寻找在固定计算预算（FLOPs）下，模型大小（N）和数据量（D）的最优组合：

- **最小值包络法（Minimum over runs）**：取所有训练曲线的下包络线。
- **等计算量分析法（IsoFLOPs）**：在固定FLOPs下，扫描不同 N 和 D 的组合，找到性能最优的点。
- **联合拟合法（Joint fits）**：在 N-D 网格上训练模型，直接拟合一个联合缩放函数。

这三种方法都指向了同一个结论：最优的 D 与 N 的缩放指数几乎都是 0.5，这意味着最优的 D/N 比例是常数。Chinchilla 得出的具体比例是 约 20 tokens per parameter。这意味着，**与其训练一个巨大的模型，不如用相同的计算预算训练一个更小但数据量更充足的模型，后者性能更优** 。

### 4.3 为什么 Kaplan 和 Chinchilla 差异这么大？

<div align="center">
  <img src="./images/9-32-Explanation2.png" alt="解释 1：Porian et al. (2024) 论文标题" width="800">
  <p><em>图 36. 解释 1：Porian et al. (2024)《Resolving Discrepancies in Compute-Optimal Scaling of Language Models》</em></p>
</div>

<div align="center">
  <img src="./images/9-32-Method3-error.png" alt="解释 2：Pearce & Song (2024) 非嵌入参数计数与局部曲率对缩放指数的影响" width="800">
  <p><em>图 37. 解释 2：Pearce & Song (2024) 展示总参数（指数 0.51）与非嵌入参数（局部指数 0.78）如何复现 Kaplan 与 Chinchilla 的差异</em></p>
</div>

**解释 1（Porian et al., 2024）**：差异主要来自三个实验与统计细节——未计入最后一层（输出头）的计算量、小模型上的 warmup 步数过长，以及优化器超参数（学习率、批大小、AdamW $\beta_2$）未随规模调整；修正这三点后即可得到接近 Chinchilla 的缩放指数。该研究同时明确指出，精细的学习率衰减并非造成指数差异的必要原因。

**解释 2（Pearce & Song, 2024）**：Kaplan 仅统计非嵌入参数（non-embedding params）而非总参数，加上小模型规模区间上的局部非线性曲率效应，两者叠加导致局部拟合指数从约 0.51 偏移至约 0.78（接近 Kaplan 的 0.73）。

**有趣的附注 — Chinchilla Method 3 有误**（Besiroglu et al. 2024）：

> "有人做了数据 forensic——恢复了 Chinchilla Method 3 的原始数据，重新拟合，结果和 Method 1/2 一致了。所以 Method 3 的偏离是原始论文中的一个错误。"

### 4.4 从训练最优到推理最优

Chinchilla 定律是训练最优 (Train-optimal) 的，它的目标是在固定的训练计算预算下，获得性能最好的模型。但在实际部署中，推理 (Inference) 成本占据了模型生命周期总成本的大头。一个推理成本更低的小模型，即使训练成本稍高，也可能更具经济效益。

因此，业界趋势是**“过度训练” (Over-training)** 小模型，即用远超 Chinchilla 比例的数据来训练模型，以换取更强的推理能力。

**实际 token/param 比例的历史趋势**：

| 模型 | tokens / param |
|------|---------------|
| GPT-3 | ~2 |
| Chinchilla | ~20 |
| LLaMA 65B | ~22 |
| Llama 2 70B | ~29 |
| Mistral 7B | ~110（第三方估计，官方未公布训练 token 数） |
| Llama 3 70B | ~215 |

这种趋势表明，为了降低推理时的延迟和成本，业界愿意在训练阶段投入更多的计算资源，以获得一个在给定能力下参数量更小、更高效的模型。

**IsoFLOP 方法的广泛应用**：不仅是语言模型——Diffusion（Gulrajani et al. 2023）、MoE（Abnar et al. 2025）都使用 IsoFLOP 来优化架构选择。

## 5 扩散模型的缩放法则

在此之前，Scaling Laws 主要是在自回归模型（Autoregressive Models，即像 GPT 这样的大语言模型）上被广泛研究。[Likelihood-Based Diffusion Language Models](https://arxiv.org/pdf/2305.18619) 研究了缩放定律（Scaling Laws）在扩散模型（Diffusion Models）上的验证结果,主要发现是扩散模型也遵循同样的缩放法则

<div align="center">
  <img src="./images/9-33-扩散模型的缩放法则1.png" alt="扩散模型的缩放法则1" width="800">
  <p><em>图 38. 扩散模型的缩放法则1</em></p>
</div>

<div align="center">
  <img src="./images/9-33-扩散模型的缩放法则2.png" alt="扩散模型与自回归模型的计算最优缩放曲线对比" width="800">
  <p><em>图 39. 扩散模型与自回归模型的计算最优缩放曲线对比</em></p>
</div>

Iso 前缀意味着“相等”，IsoFLOPs 是在固定总计算预算的前提下，去寻找模型大小（参数量）和训练数据量的最佳平衡点。图 38 左子图是自回归模型的 IsoFLOP 曲线，右子图是扩散模型的 IsoFLOP 曲线；图 39 把两幅图里所有的“星星”（最优配置点）连了起来，在横轴对数刻度下呈现出高度可预测的平滑下降趋势（尽管达到同等 NLL 时扩散模型所需的计算量远高于自回归模型），说明扩散语言模型同样遵循可预测的缩放定律。只要我们增加算力，我们就能精准地预测出扩散模型能达到多好的效果。

## 6 SCALING 的案例研究及实现细节

随着大语言模型进入产品化时代，业界对核心缩放策略（如数据-模型权衡、超参选择）的披露变得愈发谨慎。因此，我们只能通过少数公开、详实的研究案例来窥探其内部逻辑。本节将深入剖析三个典范：Cerebras-GPT、MiniCPM 和 DeepSeek，使读者了解现代顶尖语言模型（如 DeepSeek, MiniCPM）的开发者究竟是如何运用缩放定律来设计和优化其模型的。

### 6.1 Cerebras-GPT

[Cerebras-GPT](https://arxiv.org/pdf/2304.03208) 遵循 Chinchilla 扩展法则（每个参数对应约 20 个 token），训练并开源了从 111M 到 13B 的 7 个 GPT-3 风格标准参数化（SP）模型，同时在 111M–2.7B 规模上系统对比并开源了基于 μP (Maximal Update Parametrization) 的模型，验证了 μP 在多尺度缩放规律中的稳定性与可预测性。

- 遵循 Chinchilla 计算最优配比的 Cerebras-GPT（SP）相比未按计算最优配比训练的 Pythia 等模型，在同等训练 FLOPs 下展现出更优且平滑的扩展前沿（图 40）

<div align="center">
  <img src="./images/9-34-使用mμP展现了更稳定的扩展规律.png" alt="Cerebras-GPT 与 Pythia、GPT-J、GPT-NeoX 在 The Pile 上的计算最优缩放曲线对比" width="800">
  <p><em>图 40. Cerebras-GPT（SP）与 Pythia、GPT-J、GPT-NeoX 的计算量-测试损失缩放曲线对比</em></p>
</div>

- 使用 μP 带来 **更可预测（predictable）** 的规模化扩展

研究人员首先使用 μP 参数化方法在一个小型代理模型（40M 参数）上进行超参数搜索，然后通过 μTransfer 将这些超参数迁移到更大的 Cerebras-GPT μP 模型（111M–2.7B）上。

<div align="center">
  <img src="./images/9-35-使用mμP展现了更可预测的扩展规律.png" alt="使用μP展现了更可预测的扩展规律" width="800">
  <p><em>图 41. 使用μP展现了更可预测的扩展规律</em></p>
</div>

使用标准参数化（Standard Parameterization, SP） 和 最大更新参数化（Maximal Update Parameterization, μP） 训练的 Cerebras-GPT 模型，在不同训练 FLOPs 下相对于 Cerebras-GPT SP 拟合的 scaling law（缩放律） 的损失偏差。并且 μP 的超参数是从一个 40M 的小模型上调优后通过 μTransfer 直接迁移到上述所有规模。

文章附录也给出了 Standard Parameterization (SP) 和 μP 比较的详细实现细节：

<div align="center">
  <img src="./images/9-36-SP和mμP的详细实现细节比较.png" alt="SP和μP的详细实现细节比较" width="800">
  <p><em>图 42. SP和μP的详细实现细节比较</em></p>
</div>

展示了 Cerebras 团队如何为他们的 μP 模型找到最优的超参数。其核心思想是 “μTransfer”：即在小模型上找到一组好的超参数，然后直接将它们应用到大模型上，无需为每个大模型重新调参。

在 40M 参数的小模型上对三个关键超参数进行随机超参数搜索：

<div align="center">
  <img src="./images/9-37-在小模型对三个关键超参数进行随机超参数搜索.png" alt="在小模型对三个关键超参数进行随机超参数搜索" width="800">
  <p><em>图 43. 在小模型对三个关键超参数进行随机超参数搜索</em></p>
</div>

左图：η_base (基础学习率)
中图：σ_base (基础权重初始化标准差)
右图：m_emb (嵌入层缩放因子)

最终确定了以下三个超参数：η_base = 6e-3, σ_base = 0.08, m_emb = 10

通过在小模型上的一次性搜索，就能获得适用于大模型的超参数，极大地简化了大模型训练流程，降低了成本和复杂度。

### 6.2 MiniCPM

MiniCPM 是由面壁智能推出的系列大语言模型，这家从清华计算机系自然语言处理实验室走出来的创业公司，是国内最早研发大模型的团队之一，具有很强的实力和独特的技术路线。值得一提的是，2024 年 5 月底斯坦福学生团队发布的开源多模态模型 Llama3-V，被指“套壳”了面壁智能的 MiniCPM-Llama3-V 2.5（面壁智能于 2024 年 6 月初确认，作者随后公开道歉）后，这家清华系大模型创业公司再次受到了社会关注。当前他们的发展路线更多聚焦于端侧模型，走出了一条与众不同的路。

放在 2024 年他们推出 MiniCPM 模型时，在开源模型中也属于第一梯队，以更小的 2B 模型打败了当时的一众 7B 规模的模型。

<div align="center">
  <img src="./images/9-38-MiniCPM与其他SOTA模型的性能比较.png" alt="MiniCPM与其他SOTA模型的性能比较" width="800">
  <p><em>图 44. MiniCPM与其他SOTA模型的性能比较</em></p>
</div>

**MiniCPM 同样使用 muP 用于稳定扩展**

<div align="center">
  <img src="./images/9-39-使用muP稳定扩展.png" alt="使用muP稳定扩展" width="800">
  <p><em>图 45. 使用muP稳定扩展</em></p>
</div>

- MiniCPM 的结果：Scale_emb = 12, scale_depth = 1.4, init_std = 0.1, lr =0.01
- CerebrasGPT 的结果：Scale_emb = 10, lr=6e-3, init_base = 0.08

我们发现 MiniCPM 和 CerebrasGPT 得到了同样类型的缩放嵌入，相似的学习率（大约相差两倍左右）。总的来说，他们在超参数方面得到了相似的结果。

**MiniCPM 模型缩放策略**

MiniCPM 项目在进行“模型风洞实验”（Model Wind Tunnel Experiments）时所使用的模型缩放策略总结为以下三点：

- 使用 μP 来初始化模型参数：这确保了无论模型大小如何变化，其内部结构和超参数（尤其是学习率）都能保持稳定，从而可以公平地比较不同规模模型的性能。
- 固定长宽比 (aspect ratio)：这里的“长宽比”指的是模型架构的“深度”与“宽度”的比例。具体来说，就是保持 d_m (模型隐藏层维度) 和 L (层数) 之间的相对比例大致不变。这样做的目的是为了隔离变量，确保性能差异主要是由模型规模（参数量）的变化引起的，而不是由架构形状的根本改变导致的。
- 放大整体模型尺寸: 即通过增加 N(B)（非嵌入参数数量）、d_m、L 等参数，逐步构建从 9M 到 500M 参数的不同规模模型。

<div align="center">
  <img src="./images/9-40-缩放曲线中的模型配置和训练配置.png" alt="缩放曲线中的模型配置和训练配置" width="800">
  <p><em>图 46. 缩放曲线中的模型配置和训练配置</em></p>
</div>

这张表里最大的模型是 0.5B (500M) 参数。但最终发布的 MiniCPM 主模型（如 1.2B 和 2.4B）要大得多，大约是这个最大实验模型的 5倍。这说明，作者们先用一系列小模型（9M-500M）进行了详尽的“风洞实验”，找到了最佳的超参数和缩放规则（如 μP），然后才将这套成功的经验直接应用到了更大规模的 1.2B 和 2.4B 模型上，避免了对大模型进行昂贵且耗时的盲目调参。

他们没有为每个大模型单独做网格搜索。而是通过分析这些小模型（9M-500M）的训练数据，拟合出最优的批大小 (batch size)、学习率 (LR) 以及数据量与模型大小的比例 (token-to-size ratios)。然后，将这些通过“缩放分析”得到的经验公式，直接应用到 1.2B 和 2.4B 的大模型上。

**最优批次大小**

展示了三个不同规模的模型（9M, 30M, 170M 参数）在不同数据量和批大小组合下的训练损失情况。

<div align="center">
  <img src="./images/9-41-三种不同规模模型使用不同批次大小进行训练的损失曲线.png" alt="三种不同规模模型使用不同批次大小进行训练的损失曲线" width="800">
  <p><em>图 47. 三种不同规模模型使用不同批次大小进行训练的损失曲线</em></p>
</div>

X 轴为批大小（Batch Size，单位为每次梯度更新处理的 token 数）；Y 轴为达到对应损失已处理的总 token 数量；颜色代表验证集损失（Loss），图中每条同色 U 形曲线为一条等损失拟合抛物线，红色曲线连接了每条等损失抛物线的最低点——即达到各个目标损失时消耗 token 最少的最优批大小轨迹。

从三张子图可以看出，无论模型大小如何（9M, 30M, 170M），都存在一条清晰的红色曲线。这表明，对于任何给定的训练数据量，都存在一个最优的批大小，能使模型在该数据量下达到最佳性能。这个最优批大小会随着训练数据量的增加而增大。

然后，我们将这三条线连接起来，发现这些线在对数空间中很好地连接成线性关系，由此我们得到批次大小 bs 与 C4 损失 L 之间的以下关系：

$$ bs = \frac{1.21 \times 10^9}{L^{6.24}} $$

<div align="center">
  <img src="./images/9-42-连接最有批次大小.png" alt="连接最优批次大小" width="800">
  <p><em>图 48. 连接最优批次大小</em></p>
</div>

想要让模型达到更低的损失（即更好的性能），就需要使用更大的批大小。

**最优学习率**

根据 μP 理论，当模型规模扩大时，最优学习率应该保持稳定。这个理论在实践中成立吗？

<div align="center">
  <img src="./images/9-43-MiniCPM使用mμP保持了学习率的稳定性.png" alt="MiniCPM使用μP保持了学习率的稳定性" width="800">
  <p><em>图 49. MiniCPM使用μP保持了学习率的稳定性</em></p>
</div>

从 0.04B 扩大到 2.1B（增长了 50 倍），所有不同规模模型的“最低点”（即最优学习率）都集中在 0.01 附近。这个结果完美地验证了 μP 学习率的稳定性。

**如何高效地研究模型大小与数据量之间的缩放关系（Scaling Law）？**

要精确拟合一个缩放律，需要对每一个模型大小和每一个数据量组合都从头开始完整训练一次。如果有 m 个模型大小和 n 个数据量，那么总共需要进行 O(mn) 次完整的训练实验。这在资源上是极其昂贵的，对于大模型训练来说几乎是不可行的，那么我们该如何来避免这这种情况呢？

为了解决 Chinchilla 分析中早停（early-stopping） 的问题，他们引入了 WSD (Warmup-Stable-Decay) 学习率调度。

<div align="center">
  <img src="./images/9-44-学习率策略比较.png" alt="学习率策略比较" width="800">
  <p><em>图 50. 学习率策略比较</em></p>
</div>

WSD 由三个阶段组成：预热（Warmup）、稳定（Stable）和衰减（Decay）。图中的两条 WSD 曲线（WSD(40N, 4N) 和 WSD(80N, 8N)，其中 N 为模型参数量，如 40N 表示总训练量约 40 倍参数量的 tokens、其中衰减阶段占 4N tokens）共享了前期的稳定训练阶段。这意味着，你只需进行一次较长的稳定阶段训练（例如到 80N tokens），即可从中间任意检查点分叉出来，仅做短时间的学习率衰减（如占总 token 约 10% 的 4N 或 8N tokens），就能得到不同数据规模下充分收敛的模型，从而极大地降低了 Chinchilla 风格缩放分析的计算成本。

<div align="center">
  <img src="./images/9-45-模型训练损失在WSD的衰减阶段突然下降.png" alt="模型训练损失在WSD的衰减阶段突然下降" width="800">
  <p><em>图 51. 模型训练损失在WSD的衰减阶段突然下降</em></p>
</div>

使用 WSD 进行训练时，模型损失（Loss）随处理的 token 数量变化的真实情况。稳定阶段缓慢下降，衰减阶段模型的损失却会急剧下降，并在很短的时间内达到甚至低于传统 Cosine 的最终损失水平；衰减阶段通常只需要占总训练 token 数的 ~10% 左右（例如 WSD(80N,8N) 中，8N 是 80N 的 10%），就能实现性能的飞跃。

结合 WSD 和多尺度训练，他们采用 Chinchilla 方法1（下包络线）和方法3（联合拟合）来确定数据-模型的最优比例。他们得出了一个极高的比例（~192 tokens/param），这暗示了通过精细调优，我们可以显著超越早期的 Chinchilla 基准（20 tokens/param）。

**估算 chinchilla 曲线的其他方法**

Gadre 等人在[Language models scale reliably with over-training and on downstream tasks](https://arxiv.org/abs/2403.08540)论文里，提出基于拟合曲线的方法去估算chinchilla 曲线。

<div align="center">
  <img src="./images/9-46-验证集损失与计算量的关系.png" alt="验证集损失与计算量的关系" width="800">
  <p><em>图 52. 验证集损失与计算量的关系</em></p>
</div>

核心思想:是 “过度训练带来的‘惩罚’是稳定的”。这意味着，当模型在给定计算量下被训练到最优损失时，其性能瓶颈主要由模型大小和数据量决定，而不是由训练不充分导致。

下方给出了用于拟合缩放律的经典公式：

$$ L(N, D) = E + AN^{-\alpha} + BD^{-\beta} $$

这个公式是描述模型损失 L 与模型参数量 N 和训练数据量 D 之间关系的通用形式。

- E: 损失的一个基础常数项，代表了模型能力的理论下限或无法通过增加参数或数据消除的“不可约损失”。
- $AN^{-α}$: 代表由模型大小不足导致的损失。A 是一个拟合常数，α 是模型规模的缩放指数。当 N 增大时，这一项会减小，表明更大的模型能更好地捕捉数据中的模式。
- $BD^{-β}$: 代表由数据量不足导致的损失。B 是一个拟合常数，β 是数据量的缩放指数。当 D 增大时，这一项会减小，表明更多的数据能让模型学到更丰富的知识。

Hoffmann et al. (2022) 方法 3 拟合得到 $\alpha \approx 0.34$、$\beta \approx 0.28$（Besiroglu et al., 2024 重新拟合得到 $\alpha \approx 0.35$、$\beta \approx 0.37$，两者非常接近），意味着计算最优下模型参数 $N$ 和数据量 $D$ 应大致按相同比例增长。

在 $\alpha = \beta$ 的简化假设下，下面公式是对上述公式的一种数学变换，它将损失 L 重新表达为总计算量 C 和数据-模型比 M 的函数。这是为了更直观地分析在固定计算预算下，如何分配资源（即选择多大的模型和多少数据）才能获得最佳性能。

$$ L(C, M) = E + \left(aM^{\eta} + bM^{-\eta}\right) C^{-\eta} $$

- C: 总计算量（FLOPs），近似为 C = 6ND。
- M: 数据-模型比（Token Multiplier），定义为 M = D/N。M 越大，表示模型相对于数据越“小”（过度训练程度越高），越容易受限于模型容量瓶颈（欠拟合）而非数据不足。
- η: 新的缩放指数，定义为 η = α/2。
- a, b: 新的拟合常数，由 a = A(1/6)^{-η} 和 b = B(1/6)^{-η} 计算得出。

**Chinchilla-type 分析**

作者们采用了 Hoffmann et al. (2022) 提出的缩放律公式 L(N, D) = C_N * N^(-α) + C_D * D^(-β) + L_0 来拟合他们的实验数据。目标是在给定总计算量 C = 6ND 的前提下，找到使损失最小的最优模型大小 N_opt 和最优数据量 D_opt，并计算它们的比例 N_opt / D_opt。
给出了计算最优比例的公式 N_opt / D_opt = K² * (C/6)^η。这个公式表明，最优比例与总计算量 C 有关。

MiniCPM 团队选择了两种方法进行分析：“下包络法(lower envelope)” 和 “联合拟合法(joint fit)”。

“Lower envelope” 指的是对于每一个固定的计算量，选取所有不同规模模型中能达到的最低损失。这些最低损失点连成的曲线就是“下包络线”。下图展示了三个不同任务（Code, English Wikihow, Chinese Wikihow）下的损失随计算量变化的趋势。

<div align="center">
  <img src="./images/9-47-使用WSD在三种任务上进行扩展实验的结果.png" alt="验证集损失与计算量的关系" width="800">
  <p><em>图 53. 验证集损失与计算量的关系</em></p>
</div>

不同颜色代表不同模型。它们的运行结果表明，由于数据带来的收益递减效应相对较低。这暗示着，在当前的模型规模下，增加数据量仍然能带来显著的性能提升。

“Joint fit” 指的是将模型大小 N 和数据量 D 作为两个独立变量，同时对所有实验数据点进行一次全局拟合，以得到统一的缩放律公式。

<div align="center">
  <img src="./images/9-48-使用WSD在三种任务上进行扩展实验的fit结果.png" alt="使用WSD在三种任务上进行扩展实验的fit结果" width="800">
  <p><em>图 54. 使用WSD在三种任务上进行扩展实验的fit结果</em></p>
</div>

最重要的结果以子图4为例，D_opt / N_opt | C=10²¹ = 95.60。这意味着，在给定 10²¹ FLOPs 的计算量下，最优的数据量应该是模型大小的 95.6 倍。这个比例（约 100:1）远高于 Chinchilla 研究中提出的 20:1。

**小模型配大量数据**

在给定的计算预算下，为了达到最佳性能，模型应该被“喂”上比其自身参数量大 192 倍的数据。这个数字（192）与 Hoffmann et al. (2022) 在 Chinchilla 研究中提出的“20:1”比例形成了鲜明对比。作者强调，尽管趋势一致（即随着计算量增加，最优数据-模型比会变化），但绝对数值存在巨大差异。

这一发现是基于 WSD 调度器进行的高效实验得出的。通过在稳定阶段训练后，仅用少量衰减步骤即可评估不同数据量下的性能，从而能够以线性成本探索数据轴，最终拟合出这个高比例。像 LLaMA 3 这样的新模型也采用了更高的数据-模型比，这表明“20倍法则”只是一个经验之谈，通过更精细的优化，可以超越它。

**缩放曲线拟合效果良好**

图中包含 12 个小图，分别对应不同的模型大小（从 0.031B 到 2.0B）和不同的下游任务（Code, English (Wikihow)）。

<div align="center">
  <img src="./images/9-49-在不同模型规模和不同下游任务上使用WSD的缩放曲线.png" alt="在不同模型规模和不同下游任务上使用WSD的缩放曲线" width="800">
  <p><em>图 55. 在不同模型规模和不同下游任务上使用WSD的缩放曲线</em></p>
</div>

这证明了他们使用 WSD 调度器进行高效实验的方法是可靠的，收集到的数据具有很高的质量

### 6.3 Deepseek

作为 DeepSeek 基座模型的开篇工作[DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954)，正式开源了 DeepSeek-V1 ，似然 V1 的性能不像 V3 那么亮眼，但是在当时在同等规模上也达到了和 LLaMA 2 相当。

<div align="center">
  <img src="./images/9-50-DeepSeek与其他SOTA模型的性能比较.png" alt="DeepSeek与其他SOTA模型的性能比较" width="800">
  <p><em>图 56. DeepSeek与其他SOTA模型的性能比较</em></p>
</div>

在 Scaling strategy 上，DeepSeek 代表了另一种务实的技术路线，他们没有使用 muP，而是选择直接拟合缩放定律来指导超参选择。

<div align="center">
  <img src="./images/9-51-给定预算下批次大小和学习率的组合.png" alt="给定预算下批次大小和学习率的组合" width="800">
  <p><em>图 57. 给定预算下批次大小和学习率的组合</em></p>
</div>

本图旨在经验性地研究在给定的计算预算下，哪些批次大小和学习率的组合能够使模型达到最优或接近最优的性能。图中颜色**最浅（淡黄色）**的区域对应**最低的泛化误差**（右图红星标注了拟合的最优超参数，位于中上部 Batch Size $= 2^{20}$、LR $= 2^{-10}$ 附近），而底部颜色最深（深蓝色）的超大 Batch Size 区域泛化误差最高、性能最差。整体来看，在相当宽泛的批次大小和学习率区间内，泛化误差都能保持接近最优。

这张图展示了DeepSeek LLM在不同计算预算（Non-Embedding Training FLOPs）下，训练过程中最优批次大小（Optimal Batch Size）和最优学习率（Optimal Learning Rate）的变化趋势。

<div align="center">
  <img src="./images/9-52-不同计算预算下最优批次大小和最优学习率的变化趋势.png" alt="不同计算预算下最优批次大小和最优学习率的变化趋势" width="800">
  <p><em>图 58. 不同计算预算下最优批次大小和最优学习率的变化趋势</em></p>
</div>

(a) 批次大小缩放曲线 (b) 学习率缩放曲线。通过对大量实验数据的拟合，论文作者确定了批次大小和学习率这两个关键超参数与训练计算预算之间的幂律关系。

我们可以发现，批次大小拟合曲线很好的呈现出线性关系，但是学习率拟合曲线并非看起来是完美的线性，数据点有聚集。而在论文里将这描述为“近乎最优超参数存在一个宽泛区间”，笔者个人认为“宽泛区间”是一种现实对理想情况的一种承认和“让步”，它接受了现实中的非完美性。

<div align="center">
  <img src="./images/9-53-不同学习率调度器对训练损失的影响.png" alt="不同学习率调度器对训练损失的影响" width="800">
  <p><em>图 59. 不同学习率调度器对训练损失的影响</em></p>
</div>

图 （a）尽管两种调度器在训练过程中损失下降的趋势略有不同，但最终在处理完 1000 亿 tokens 后，它们的训练损失非常接近。这表明多步学习率调度器在模型最终性能上与余弦调度器基本保持一致。但选择多步学习率调度器的一个重要原因是它更便于进行“持续训练”（continual training），即在原有模型基础上继续训练，可以重复利用第一阶段的训练成果。同时，他们(图 b )也验证了多步调度器中不同阶段比例的选择对最终性能的影响有限。

<div align="center">
  <img src="./images/9-54-计算预算-模型规模和数据规模之间的Scaling-Law.png" alt="计算预算-模型规模和数据规模之间的Scaling-Law" width="800">
  <p><em>图 60. 计算预算-模型规模和数据规模之间的Scaling-Law</em></p>
</div>

IsoFLOP 分析 = 在相同总计算量（FLOPs）下，比较不同 (N,D) 组合的模型性能

该图展示了大型语言模型训练中的缩放定律，具体说明了计算预算 (C)、模型规模 (M) 和数据规模 (D) 之间如何相互影响，以及如何找到最优的模型和数据分配策略以最小化泛化损失。图（a）的每条虚线代表一个固定的总计算预算 (C)，从 1e17 FLOPs 到 3e20 FLOPs。每个点表示在该计算预算下，不同模型规模 (M) 所对应的 Bits-per-Byte 性能。 每条曲线都呈现出类似“U”形的趋势，表明在固定的计算预算下，存在一个最优的模型规模 (M)，使得 Bits-per-Byte 达到最低（即性能最好）。随着计算预算 (C) 的增加（从蓝色曲线到灰色曲线），曲线的最低点（最优性能点）会向右下方移动。这表明：
- 在更大的计算预算下，模型可以更大（最优 M 值更大）。
- 在更大的计算预算下，模型可以实现更低的泛化损失（最低 Bits-per-Byte 更低），意味着性能更好。

图（b）揭示了模型规模的最佳增长路径。研究发现，最优模型规模 $M_{opt}$​ 与计算预算 C 之间存在幂律关系，即 $M_{opt} \propto C^a$ ，其中 a 是模型缩放指数。这意味着随着计算资源的增加，模型应该变得更大。

图（c）揭示了数据规模的最佳增长路径。研究发现，最优数据规模 $D_{opt}$​ 与计算预算 C 之间也存在幂律关系，即 $D_{opt} \propto C^b$ ，其中 b 是数据缩放指数。这意味着随着计算资源的增加，模型训练所需的数据量也应相应增加。

<div align="center">
  <img src="./images/9-55-DeepSeek在不同训练计算预算下在验证集上的性能表现.png" alt="DeepSeek在不同训练计算预算下在验证集上的性能表现" width="800">
  <p><em>图 61. DeepSeek在不同训练计算预算下在验证集上的性能表现</em></p>
</div>

这张图展示了DeepSeek LLM模型在不同训练计算预算下，其在验证集上的性能表现，即所谓的“性能缩放曲线”。它验证了论文中提出的缩放定律能够有效预测大规模模型的性能。该图的关键在于，DeepSeek LLM 7B 和 67B 这两个大规模模型的实际性能（蓝色星形点）与通过小规模实验数据拟合出的缩放曲线（虚线）高度吻合。这表明通过小规模实验得到的缩放定律可以准确**预测**计算预算增加数百甚至上千倍后（例如 10^{20} 量级的实验可以预测 10^{23} 或 10^{24} 量级的模型）大规模模型的性能。这为研究人员和开发者在投入巨大计算资源训练大型模型之前，提供了可靠的性能预期和优化资源分配的指导。

### 6.4 其他模型的 Scaling Law

**LLaMA 3 (2024) Scaling laws**

下面的图表有力地证明了 [Llama 3](https://arxiv.org/abs/2407.21783) 团队在模型开发中运用缩放定律的成功。

<div align="center">
  <img src="./images/9-56-Llama3的IsoFLOPs的Scaling-Law曲线.png" alt="Llama3的IsoFLOPs的Scaling-Law曲线" width="800">
  <p><em>图 62. Llama3的IsoFLOPs的Scaling-Law曲线</em></p>
</div>

这张图展示了 Llama 3 团队在模型开发过程中，如何利用缩放定律（(39-1 ratio)）来指导预训练，以在不同计算预算下达到最佳模型性能。

<div align="center">
  <img src="./images/9-57-对ARC-Challenge的Scaling-law预测.png" alt="对ARC-Challenge的Scaling-law预测" width="800">
  <p><em>图 63. 对ARC-Challenge的Scaling-law预测</em></p>
</div>

这张图展示了 Llama 3 团队如何利用缩放定律（Scaling Laws）来预测其模型 Llama 3 405B 在特定下游任务（这里是 ARC Challenge 基准测试）上的表现。左图是计算量 (FLOPs) 与标准化负对数似然 (NLL) 的关系，右图是标准化负对数似然 (NLL) 与准确率 (Accuracy) 的关系。

**Hunyuan-1 (2024) large scaling laws**

<div align="center">
  <img src="./images/9-58-Hunyuan混合专家模型的Scaling-Law.png" alt="Hunyuan混合专家模型的Scaling-Law" width="800">
  <p><em>图 64. Hunyuan混合专家模型的Scaling-Law</em></p>
</div>

这张图展示了Hunyuan-Large模型在进行预训练时，关于**混合专家（MoE）**模型缩放法则的重要发现。左图是不同计算预算下的训练损失与激活参数关系，右图是激活参数与最低计算预算的缩放关系。另外，该研究指出在大型语言模型（特别是MoE模型）的预训练中，为了达到计算效率最优，理想的配置是每激活一个参数，大约需要使用96个训练 token 进行训练。

**MiniMax-01 (2025)**

<div align="center">
  <img src="./images/9-59-MinMax-Scaling-Laws.png" alt="MinMax-Scaling-Laws" width="800">
  <p><em>图 65. MinMax-Scaling-Laws</em></p>
</div>

这张图展示了在不同计算预算（以 PFLOP/s-days 为单位）下，三种不同的注意力机制（Softmax Attention, Lightning Attention, Hybrid-lightning）在模型性能（Loss）、模型规模（Number of parameters）以及训练数据量（Tokens）方面的扩展规律。

MiniMax-01 使用了自己开发的针对不同注意力机制的**架构缩放定律**，并且在确定模型规模和训练数据量以最大化计算效率和性能方面，借鉴了 Chinchilla 论文提出的计算**最优性缩放**方法论。这使得他们能够在庞大的参数规模和长上下文能力之间取得平衡，并优化训练过程，最终构建出 MiniMax-01 系列模型。

## 7 总结与测试题

### 7.1 课程总结

**CerebrasGPT**

- 使用 μP 技术使超参数在模型规模变化时保持不变
- 直接使用 Chinchilla 缩放公式

**DeepSeek**

- 假设大部分 Transformer 超参数在模型规模变化时保持不变
- 对批次大小/学习率进行缩放分析，以找出最优缩放比例
- 进行 IsoFLOP 等计算量分析，以确定模型大小。使用多步（分段常数）学习率调度器来复用前 80% 的训练阶段，降低 Chinchilla 式缩放的成本

**miniCPM**

- 使用 μP 技术使 Transformer 架构和学习率在模型规模变化时保持不变
- 使用分段线性调度器（WSD, Warmup-Stable-Decay）来获取用于 Chinchilla 方法 3（曲线拟合）的样本

**LLaMA 3 / Hunyuan**

- 只遵循等计算量原则，无其他详细缩放细节

**Minimax**

- 架构选择/决策缩放

### 7.2 测试题

1.为什么 Kaplan 和 Chinchilla 得到的 Scaling Laws 差异这么大？

## 参考资料

- [Cortes, Jackel, Solla, Vapnik, Denker (1993)](https://papers.nips.cc/paper_files/nips/1993) — 最早的数据 scaling law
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
- [《Learning Curves: Asymptotic Values and
Rate of Convergence 》](https://proceedings.neurips.cc/paper/1993/file/1aa48fc4880bb0c9b8a3bf979d3b917e-Paper.pdf)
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
