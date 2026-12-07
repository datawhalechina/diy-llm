# 第 4 章 语言模型架构和训练的技术细节

Transformer 模型由 Google 研究团队于 2017 年在 [《Attention Is All You Need》](https://arxiv.org/abs/1706.03762) 中提出。它摒弃了传统的循环（RNN）与卷积（CNN）结构，完全基于**自注意力机制**（Self-Attention），实现了序列的并行计算并有效建模长距离依赖。

## 1 本章学习目标

在进入具体分析之前，我们先明确本节的关注重点。本节将围绕大模型的语言架构和训练技术展开，主要包括：

- 了解和快速回顾原始transformer论文中transformer的架构组成，各个组件的具体细节。
- 分析学习现代transformer各个组件的变体，包含注意力、归一化、位置编码等，以及它们的优势。
- 除了各种组件之外，各个组件的超参数选择也非常重要。

完成本章学习后，你将能够：系统理解Transformer的核心组件（位置编码、多头注意力、层归一化、残差连接、前馈网络），掌握现代语言模型的架构变体（激活函数、注意力变体、位置编码、归一化方法），并了解并学会运用超参数设计原则与稳定性技巧来分析和优化大规模语言模型的训练。

## 2 快速回顾标准的Transformer架构(如果熟悉transformer架构可以跳到标题三开始)

<div align="center">
  <img src="./images/4-1-transformer.png" alt="transformer" width="800">
  <p><em>图 1. transformer</em></p>
</div>

图 1 展示了 Transformer 的基本 Block 结构：左侧为**编码器 Block**，右侧为**解码器 Block**，各自堆叠 $N$ 层即构成完整的 Transformer。

### 2.1 位置编码(Positional Encoding)：正余弦位置编码

由于自注意力机制本身无法感知 token 顺序（“我爱你”与“你爱我”会被视为相同集合），原始 Transformer 引入了无需训练的**正余弦位置编码**，通过不同频率的正弦与余弦函数为每个位置生成唯一编码向量，并与词嵌入直接相加：$X = \text{Token} + PE(pos)$。

$$
\begin{align*}
PE_{(pos,2i)} &= \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right) \\
PE_{(pos,2i+1)} &= \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
\end{align*}
$$

其中，$pos \in \{0, 1, \dots, N-1\}$ 为 token 位置索引；$i \in \{0, 1, \dots, d_{\text{model}}/2 - 1\}$ 为维度配对索引（同一对中偶数维 $2i$ 用 $\sin$、奇数维 $2i+1$ 用 $\cos$，共享相同频率基数）；$d_{\text{model}}$ 为嵌入维度（原论文为 512）；$10000$ 为可配置的基础频率。

波长由 $10000^{2i/d_{\text{model}}}$ 控制，形成多尺度编码体系：低维（小 $i$）高频，精细区分相邻位置；高维（大 $i$）低频，覆盖远距依赖。该设计**无需额外参数**、取值严格落在 $[-1, 1]$ 内且数值稳定，更重要的是**天然支持相对位置建模**：对任意固定偏移 $k$，存在仅依赖 $k$ 的分块对角旋转矩阵 $M_k$ 满足 $PE(pos+k) = M_k \cdot PE(pos)$（见 [《Attention Is All You Need》](https://arxiv.org/abs/1706.03762)），几何上即每对 $(\sin, \cos)$ 维度在二维平面上旋转相应角度，便于自注意力学习相对距离。

**提问：为什么需要位置编码?**

**答**：由于 Transformer 没有循环或卷积结构，不加位置编码和因果掩码的自注意力层对输入序列是**排列等变**（permutation equivariant）的——打乱输入 token 的顺序只会同步打乱输出顺序，而无法感知先后位置（注：解码器中的因果掩码虽会打破排列对称性并隐式引入一定位置信息，但显式位置编码仍能更高效地提供顺序信息）。

**提问：正余弦位置编码如何提供位置信息的?**

**答**：不同位置 $pos$ 在多频率 $(\sin, \cos)$ 维度上形成唯一编码模式，且固定偏移 $k$ 对应线性旋转变换 $M_k$，使模型能同时感知绝对位置与相对远近。

### 2.2 多头注意力机制

<div align="center">
  <img src="./images/4-2-MultiHeadAttention.png" alt="MultiHeadAttention" width="800">
  <p><em>图 2. MultiHeadAttention</em></p>
</div>

注意力机制本质上是对输入的**加权求和**，为关键部分分配更高权重。**多头注意力（Multi-Head Attention）**在此基础上并行执行多个注意力“头”，让模型从不同子空间同时捕捉多种语义与结构依赖。

**单头注意力的做法与局限**

对于输入序列 $X \in \mathbb{R}^{[\text{batchSize}, \text{seqLen}, d_{\text{model}}]}$，先经三组权重矩阵 $W^Q, W^K, W^V \in \mathbb{R}^{[d_{\text{model}}, d_{\text{model}}]}$ 投影得到查询（Q）、键（K）、值（V）：

$$
Q = X W^Q, \quad K = X W^K, \quad V = X W^V
$$

随后计算缩放点积注意力（此处 $d_k = d_{\text{model}}$，缩放因子 $\sqrt{d_k}$ 防止点积过大导致 softmax 梯度饱和）：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right)V
$$

单头注意力每次只能计算一种“查询-键-值”关系，难以同时兼顾语法结构、语义关联与长程依赖，因此需拆分为多个头在各自子空间中并行学习后再合并。

**多头注意力的设计思想**

多头注意力将 $d_{\text{model}}$ 维的 $Q, K, V$ 拆分为 $h$ 个独立的头，在低维子空间（$d_k = d_{\text{model}} / h$）中并行计算注意力。实证研究表明多头会涌现一定程度的“头特化”（head specialization）：[Voita et al., 2019](https://aclanthology.org/P19-1580/) 发现编码器中最重要、置信度最高的头承担一致的语言学角色；[Clark et al., 2019](https://aclanthology.org/W19-4808/) 发现 BERT 中不同头分别关注分隔符、位置偏移、整句范围，部分头高度对应句法（如直接宾语、介词宾语）与共指关系。虽然具体分工取决于数据与配置、并非每个头都有明确语言学功能，但多子空间并行分工的设计直觉已有充分实证支撑。

**多头注意力的具体计算过程**

**第一步：多头切分**（假定输入 $Q, K, V$ 已完成线性投影，形状为 $[\text{batchSize}, \text{seqLen}, d_{\text{model}}]$）。通过重塑和转置将头维度提前至 $[\text{batchSize}, h, \text{seqLen}, d_k]$，便于按头并行批处理：

```python
Q = Q.reshape(batch_size, seq_len, h, d_k)   # [bs, seq_len, h, d_k]
Q = Q.transpose(1, 2)                        # [bs, h, seq_len, d_k]
```

**第二步：并行计算每个头的注意力**。第 $i$ 个头在 $[\text{batchSize}, \text{seqLen}, d_k]$ 上独立执行缩放点积注意力，注意力分数 $Q_i K_i^T$ 形状为 $[\text{batchSize}, \text{seqLen}, \text{seqLen}]$，输出 $\text{Head}_i$ 形状为 $[\text{batchSize}, \text{seqLen}, d_k]$：

$$
\text{Head}_i = \text{Attention}(Q_i, K_i, V_i) = \text{softmax}\left(\frac{Q_i K_i^T}{\sqrt{d_k}}\right)V_i
$$

**第三步：拼接与输出投影**。将所有头沿特征维拼接恢复 $[\text{batchSize}, \text{seqLen}, d_{\text{model}}]$，再经输出投影矩阵 $W^O \in \mathbb{R}^{[d_{\text{model}}, d_{\text{model}}]}$ 线性变换（保持输出与输入同维，便于残差连接）：

$$
\text{MultiHead}(Q,K,V) = \text{Concat}(\text{Head}_1, ..., \text{Head}_h)
$$

$$
\text{Output} = \text{MultiHead}(Q,K,V) W^O
$$

**原始论文中的具体参数**

在《Attention Is All You Need》中，标准配置为：

- 模型维度 $d_{\text{model}} = 512$
- 头数 $h = 8$
- 每个头的维度 $d_k = d_v = d_{\text{model}} / h = 64$
- 缩放因子 $\sqrt{d_k} = \sqrt{64} = 8$

由于单头维度降至 $d_k = d_{\text{model}} / h$，多头注意力在与全维单头注意力相近的计算预算下，获得了更丰富的多子空间注意力模式。

**提问：为什么要多头而不是单头**

**答**：
1. **并行捕捉多样模式**：各头在低维子空间（如 $d_k=64$）独立提取特征（形象类比：分别偏重语法依赖、共指或语义相似），拼接融合后子空间多样性与表达能力更强。
2. **计算成本相近且利于并行**：各头可在 GPU 上并行计算；由于 $h \cdot d_k = d_{\text{model}}$，总计算复杂度与全维单头注意力处于同一量级（线性投影为 $O(L \cdot d_{\text{model}}^2)$，注意力计算为 $O(L^2 \cdot d_{\text{model}})$）。

**提问：为什么要除 $\sqrt{d_k}$**

**答**：按原论文 [《Attention Is All You Need》](https://arxiv.org/abs/1706.03762) 的方差分析，若 $Q, K$ 各分量独立且零均值、单位方差，则 $d_k$ 维点积 $Q \cdot K = \sum_{i=1}^{d_k} q_i k_i$ 的方差随 $d_k$ 线性放大、标准差随 $\sqrt{d_k}$ 增长：

$$
\text{Var}(Q \cdot K) = \sum_{i=1}^{d_k} \text{Var}(q_i k_i) = d_k \cdot \text{Var}(q_i k_i)
$$

除以 $\sqrt{d_k}$ 是一种**方差稳定化**操作：它将 pre-softmax logits 归一化至与维度 $d_k$ 无关的稳定尺度，避免大数值令 softmax 退化为近似 one-hot 分布而落入梯度接近零的饱和区，从而保证反向传播顺畅、训练稳定（原论文 $d_k=64$ 下亦表现稳健）。

### 2.3 层归一化（LayerNorm）与残差连接

**什么是归一化**

归一化将中间层激活按统计量缩放至零均值、单位方差的标准分布，以稳定训练并加速收敛。与跨 batch 归一化不同，**层归一化（LayerNorm）**由 [Ba, Kiros & Hinton, 2016](https://arxiv.org/abs/1607.06450) 提出，在**单个样本的所有特征维度**上独立计算统计量：

$$
\text{LayerNorm}(v) = \gamma \frac{v - \mu}{\sigma} + \beta
$$

具体分为四步：

1. **计算均值**（对单样本的所有 $d$ 个特征维）：

$$
\mu = \frac{1}{d} \sum_{i=1}^{d} v_i
$$

2. **计算标准差**（采用分母为 $d$ 的有偏方差估计，与原论文及主流实现一致；$\varepsilon$ 通常取 $10^{-6}\text{–}10^{-5}$ 以防除零）：

$$
\sigma = \sqrt{\frac{1}{d} \sum_{i=1}^{d} (v_i - \mu)^2 + \varepsilon}
$$

3. **归一化**：

$$
\hat{v} = \frac{v - \mu}{\sigma}
$$

4. **可学习仿射变换**（$\gamma$ 为缩放参数、$\beta$ 为平移参数，与输入同维）：

$$
\text{Output} = \gamma \cdot \hat{v} + \beta
$$

**什么是残差**

**残差连接**（Residual / Skip Connection）是层间的“捷径”，将子层输入 $x$ 与子层输出 $\text{Sublayer}(x)$ 直接逐元素相加（图 3）：

<div align="center">
  <img src="./images/4-3-Add&amp;Norm.png" alt="Add&amp;Norm" width="800">
  <p><em>图 3. Add&amp;Norm</em></p>
</div>

$$
Output = Input + Layer(Input)
$$

[He et al., 2016, *Deep Residual Learning for Image Recognition*](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)（ResNet）系统推广了这一设计：不强制网络直接拟合理想映射 $H(x)$，而是学习相对于输入的残差 $F(x) = H(x) - x$。若某层无需变换，只需将 $F(x)$ 学至接近零即可保留恒等映射 $Output \approx Input$，避免网络加深导致性能退化，并让浅层信息与梯度顺畅跨层传递。

**层归一化和残差连接**

原始 Transformer 采用 **Post-Norm** 顺序（**子层 → 残差 → 归一化**），与后文现代主流的 Pre-Norm（先归一化再进子层）相对：

$$\text{output} = \text{LayerNorm}\big(x + \text{Sublayer}(x)\big)$$

二者协同使 6 层（原论文）乃至 12 层（BERT-base）的深层网络得以稳定训练：

- **层归一化的作用**：抑制分布漂移，将相加后的激活重新标准化，防止梯度消失/爆炸并加速收敛。
- **残差连接的作用**：保留恒等映射能力，为梯度回传和浅层信息提供直接通路，缓解深层网络难训练问题。

### 2.4 前馈网络(Feed Forward)与激活函数

<div align="center">
  <img src="./images/4-4-FeedForward.png" alt="FeedForward" width="800">
  <p><em>图 4. FeedForward</em></p>
</div>

原始 Transformer（[Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) Section 3.3）在每层的位置前馈网络（Position-wise FFN）中使用 **ReLU** 激活函数，仅作用于第一层线性变换之后，第二层为纯线性投影（$512 \to 2048 \to \text{ReLU} \to 512$）：

$$
\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2
$$

| 参数 | 值 | 说明 |
|------|-----|------|
| **输入/输出维度** | $d_{\text{model}} = 512$ | 与模型主维度一致 |
| **中间层维度** | $d_{\text{ff}} = 2048$ | 扩展4倍后再压缩 |
| **激活函数** | $ReLU$ | 仅应用于第一层 |

**为什么用ReLU？**

相比需要计算指数或除法的 Sigmoid/Tanh，ReLU 的导数在正区间恒为 1、负区间恒为 0，前向与反向只需比较和乘法，在高频调用的深层网络中计算极为高效。

**提问：一个合格的激活函数需要什么基础特质?**

**答**：

1. **非线性**：线性变换的复合仍是线性映射，多层堆叠无法带来表达能力增益。由**通用近似定理**（[Cybenko, 1989](https://doi.org/10.1007/BF02551274) 针对连续 Sigmoidal 函数证明，[Hornik, 1991](https://doi.org/10.1016/0893-6080(91)90009-T) 推广至任意有界非常数激活函数），非线性激活是前馈网络以任意精度逼近连续函数的必要条件；ReLU 在两层线性投影间插入非线性开关，使 FFN 能学习输入的非线性组合。
2. **几乎处处可微**：支持反向传播与梯度下降；ReLU 在 $x=0$ 处不可微，实践中采用次梯度（subgradient）即可良好工作。
3. **计算简单高效**：激活函数在训练与推理中会被调用数十亿次，单次运算开销必须足够低。

## 3 Transformer的现代变体及代表模型

近年来，Command A、OLMo 2、SmolLM、Phi-4、Gemma 3、Qwen 2.5、InternLM 等稠密模型层出不穷，几乎都在原始 Transformer 上做了关键架构改进。图 5 给出了 2017 年原始 Transformer 到 2023 年代表性模型的架构对比：

<div align="center">
  <img src="./images/4-5-models.png" alt="models" width="800">
  <p><em>图 5. models</em></p>
</div>

> 注：该原始对比表中有几处已知勘误：GPT-2 与 GPT-3 实际使用**可学习绝对位置编码**（Learned Absolute），而非正弦位置编码（Sine，见下文图 16）；PaLM (540B) 实际使用**无偏置的 LayerNorm**，而非 RMSNorm。

各组件历经多轮探索后呈现出向 LLaMA 风格趋同的趋势（例如 2023 年起普遍转向 RoPE；LLaMA 作为最具影响力的开源标杆，其地位也正受到 Qwen 系列的强力挑战）。下文将依次剖析**归一化、前馈网络、激活函数、位置编码与注意力机制**的现代变体，第 4 节再系统讨论超参数设计原则。

### 3.1 归一化

<div align="center">
  <img src="./images/4-6-Per&amp;PostNorm.png" alt="Per&amp;PostNorm" width="800">
  <p><em>图 6. Per&amp;PostNorm</em></p>
</div>

**归一化位置：Post-LN 与 Pre-LN**

原始 Transformer 采用**后归一化（Post-LN，图 6 左）**，顺序为 **子层 → 残差连接 → 归一化**：

$$
X = \text{LayerNorm}(X + \text{Sublayer}(X))
$$

现代主流则将归一化移至子层之前，形成**预归一化（Pre-LN，图 6 右）**，顺序为 **归一化 → 子层 → 残差连接**：

$$
X = X + \text{Sublayer}(\text{LayerNorm}(X))
$$

<div align="center">
  <img src="./images/4-7-post&amp;perNormData.png" alt="post&amp;perNormData" width="800">
  <p><em>图 7. post&amp;perNormData</em></p>
</div>

采用 Pre-LN 后，即便省去学习率预热（Warm-up），在机器翻译与 BERT 等任务上的收敛效果也能媲美甚至优于需要精细预热的 Post-LN（图 7）。[Nguyen 和 Salazar（2019）](https://aclanthology.org/2019.iwslt-1.17/) 率先发现 Pre-LN 配合较小初始化即可稳定无预热训练，并显著抑制梯度尖峰；[Xiong et al.（2020）](https://proceedings.mlr.press/v119/xiong20b.html) 从初始化梯度尺度解释了这一现象——Post-LN 靠近输出层的期望梯度过大导致训练不稳，而 Pre-LN 显著降低对 Warm-up 的依赖。不过 [Liu et al.（2020）](https://aclanthology.org/2020.emnlp-main.463/) 证明改进初始化也能让 Post-LN 无预热训练，说明归一化位置并非影响稳定性的唯一因素。

<div align="center">
  <img src="./images/4-34-前后归一化的解释.png" alt="前后归一化的解释" width="800">
  <p><em>图 8. 前后归一化的解释</em></p>
</div>

从信号传播机制看，Pre-LN 让残差主路径保留了一条不经归一化的恒等直通通道，使反向梯度可直接跨层回传。[Takase et al.（2022）](https://arxiv.org/abs/2206.00330) 指出 Post-LN 中的 LN 是梯度消失的主因，并提出兼顾稳定性与深层训练的 B2T 连接（浅层 Post-LN 未必弱于 Pre-LN）。但 Pre-LN 并非完美无缺：[Kedia et al.（2024）](https://proceedings.mlr.press/v235/kedia24a.html) 分析发现其设定下 Pre-LN 反向梯度方差呈双曲线增长（Post-LN 则呈指数衰减），深层仍需合理初始化与残差缩放；[The Curse of Depth in Large Language Models（2025）](https://arxiv.org/abs/2502.05795) 进一步指出，随深度增加 Pre-LN 残差流的激活方差会持续膨胀、削弱深层模块的特征学习能力，从而催生了 LayerNorm Scaling 等改进。

**简化变体：RMSNorm（最受欢迎）**

LLaMA、Chinchilla、T5、Gemma 等现代模型普遍用 **RMSNorm** 取代 LayerNorm：核心改动是**去掉减均值中心化与偏置项 $\beta$，仅按均方根（RMS）进行缩放归一化**：

$$
\text{RMSNorm}(v) = \gamma \frac{v}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} v_i^2 + \varepsilon}}
$$

<div align="center">
  <img src="./images/4-35-为什么要RMSNorn.png" alt="为什么要RMSNorn" width="800">
  <p><em>图 9. 为什么要RMSNorn</em></p>
</div>

<div align="center">
  <img src="./images/4-36-各种操作的计算强度.png" alt="各种操作的计算强度" width="800">
  <p><em>图 10. 各种操作的计算强度</em></p>
</div>

改用 RMSNorm 的核心驱动力在于**算术强度**与系统协同设计（图 9、图 10）：以 LayerNorm、Softmax 为代表的统计归一化类操作合计仅占 BERT 编码器层浮点运算量的约 **0.17%**，却因频繁搬运激活值与参数而最高占用约 **25.5%** 的运行时间（小模型上占比更大）。去除对表达能力贡献有限的减均值运算与偏置项 $\beta$，降低了低算术强度访存负载，在几乎无性能损失的前提下获得“免费”的系统加速；同一原则也推动现代模型普遍移除线性层中的偏置项。

<div align="center">
  <img src="./images/4-8-RMSnorm_exp.png" alt="RMSnorm_exp" width="800">
  <p><em>图 11. RMSnorm_exp</em></p>
</div>

RMSNorm 原论文（Zhang & Sennrich, 2019）报告了 **7%–64%** 的加速收益（取决于模型与实现）且多数任务性能与 LayerNorm 相当，后续消融实验与小模型训练吞吐测试均印证了这一“提速不降质”的趋势（图 11）。

**归一化位置新趋势：双重归一化与重排后归一化**

现代 Transformer 的归一化布局已从单一的 Pre-LN 演进为多种方案并存：

- **双重归一化（Double Norm / Peri-LN）**：在注意力与 FFN 子层的输入端和输出端**均施加归一化（多为 RMSNorm，且均位于残差加法之前）**。典型代表包括 **Grok-1**（64 个块中每块包含 `pre_attn_norm`、`post_attn_norm`、`pre_moe_norm`、`post_moe_norm` 四层归一化）与 **Gemma 2**（注意力与 FFN 前后均用 RMSNorm）。[Kim et al.（2025）](https://proceedings.mlr.press/v267/kim25u.html) 系统分析了不同归一化位置对激活方差和梯度传播的影响并提出 **Peri-LN**，在最高 3.2B 参数实验中验证了其稳定性优势。
- **子层后置重排归一化（Reordered Norm）**：**OLMo 2** 走了另一条路线——仅在注意力与 FFN 的输出端、**残差相加之前**施加 RMSNorm（$h = x + \text{RMSNorm}(\text{Sublayer}(x))$），并结合 **QK-Norm** 稳定注意力数值尺度；它既不属于“双重归一化”，也不同于把归一化放在残差加法之后的经典 Post-LN（$\text{Norm}(x + \text{Sublayer}(x))$）。

无论是 Pre-LN、双重归一化还是 OLMo 2 的重排后归一化，共同的设计哲学都是 **“保持残差流的干净（Keep your residual stream clean）”**——让输入从底层直达顶层的残差连接成为无障碍恒等通道，避免归一化层对主路径反复缩放引发梯度衰减或尖峰（实践经验亦常印证：遇到稳定性瓶颈时，在子层适当增加归一化往往能在不损性能的前提下见效）。此外，控制变量研究显示，归一化位置与 QK-Norm 的组合还会显著影响模型的长上下文扩展能力。

### 3.2 前馈网络

原始 Transformer 的前馈网络带有偏置项（见 2.4 节），而现代非门控实现普遍移除偏置，简化为纯矩阵乘法：

$$
\mathrm{FFN}(x) = \max(0, xW_1)W_2
$$

移除线性层与归一化层中的偏置项（$b$）出于两点考量：工程上与 RMSNorm 一致，减少低算术强度的内存搬运与算子开销；实证上，PaLM 等大规模训练广泛观察到无偏置设计可减少梯度尖峰与数值发散、提升优化稳定性（尽管其精确理论机理仍是开放问题）。

### 3.3 激活函数

Transformer 发展历程中涌现了 ReLU、GeLU、Swish 以及多种门控线性单元（GLU、GeGLU、SwiGLU、ReGLU、LiGLU 等）。

<div align="center">
  <img src="./images/4-9-ReLU&amp;GeLU.png" alt="ReLU&amp;GeLU" width="800">
  <p><em>图 12. ReLU&amp;GeLU</em></p>
</div>

**1. ReLU 与 GeLU**

- **ReLU**：取 $\max(0, x)$，导数简单、计算最快，被原始 Transformer 及部分早期模型采用。
- **GeLU（高斯误差线性单元）**：将输入乘以标准高斯累积分布函数 $\Phi(x)$，被 GPT-1/2/3、GPT-J 等采用。与 ReLU 在原点突变不可微不同，GeLU 在原点附近平滑过渡（图 12）：

$$ \text{GeLU}(x) = x \cdot \Phi(x) $$

$$ \Phi(x) = P(X \le x) = \frac{1}{2} \left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right] $$

由于精确计算误差函数 $\text{erf}$ 开销较大，实践中通常采用多项式近似。

**2. 门控线性单元（GLU）及其主流变体**

2023 年后，将门控机制引入 FFN 并与 GeLU、Swish 等结合成为主流选择（但并非绝对必需，如后文的 Nemotron 与 Falcon）。

<div align="center">
  <img src="./images/4-10-GLU.png" alt="GLU" width="800">
  <p><em>图 13. GLU</em></p>
</div>

**GLU（门控基础形式）**通过两个独立投影矩阵 $W, V \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ 构成“内容 + 门控”双通道，用 Sigmoid $\sigma$ 输出 $(0, 1)$ 开关并与内容逐元素相乘（Hadamard 积 $\odot$），如同按每个 token 动态调节开度的智能百叶窗，实现输入依赖的稀疏激活：

$$
\text{GLU}(x) = (xW) \odot \sigma(xV)
$$

- **GeGLU（Gated GELU）**：

$$
\text{GeGLU}(x) = \text{GELU}(xW) \odot (xV)
$$

本质上仅将门控分支上的激活函数从 Sigmoid 替换为 GELU，另一分支保持线性变换（$W$ 与 $V$ 均为独立可学习矩阵，式中的符号顺序与上文等价，即经非线性激活的门控分支与线性内容分支逐元素相乘）。其梯度更稳定、性能更优，被 **T5 v1.1**、Gemma 2/3 等谷歌模型采用（原版 T5 使用 ReLU FFN）。

- **SwiGLU（Swish GLU）**：

$$
\text{SwiGLU}(x) = \text{Swish}(xW) \odot (xV)
$$

其中 $\text{Swish}(x) = x \cdot \sigma(\beta x)$（通常 $\beta=1$，$\sigma(x) = \frac{1}{1 + e^{-x}}$）。它与 GeGLU 整体效果基本相当（Shazeer 2020 表 1 中两者预训练困惑度并列最优，下游任务互有胜负）；计算上 Swish 仅需一次 sigmoid，通常不比含 $\text{erf}$ 的 GELU 更贵。虽然 GLU 比单路 ReLU FFN 多一个投影矩阵，但实践中通常将 $d_{\text{ff}}$ 缩减为原来的 $2/3$（即约 $\frac{8}{3}d_{\text{model}}$），使总参数量与计算量基本持平。SwiGLU 已被 LLaMA 系列、PaLM、OLMo 等大多数现代模型采用。

**并行层与串行层的选择**

标准 Transformer Block 为**串行**结构（先注意力、后 FFN）。GPT-J 与 PaLM 曾尝试**并行化 Block**（注意力与 FFN 独立处理同一输入后直接相加注入残差流），以通过算子融合降低延迟。但并行结构使 FFN 无法消费注意力加工后的表示，损失了“先路由、再变换”的复合表达能力；随着软硬件优化使串行效率大幅提升，2024 年后的主流模型（如 LLaMA 3、Qwen 2.5）均已回归串行设计。

**提问：门控单元有效吗？**

**答**：多项系统实验给出了正面证据：

<div align="center">
  <img src="./images/4-11-NoamShazeer.png" alt="NoamShazeer" width="800">
  <p><em>图 14. NoamShazeer</em></p>
</div>

- **Shazeer（2020）**在 [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) 中，于参数量与计算量匹配的条件下测得 GLU、GEGLU、SwiGLU、ReGLU 在 GLUE 上的平均分分别为 **84.20、84.12、84.36、84.67**，均高于 ReLU 基线的 **83.80**（注：论文指出结果存在一定波动，宜作实证参考而非统计显著性证明，图 14）。
- **Narang et al.（2021）**在 [Do Transformer Modifications Transfer Across Implementations and Applications?](https://arxiv.org/abs/2102.11972) 中，基于 T5-base 统一评估了 40 余种架构变体，发现绝大多数改动难以稳定迁移，而 GLU 变体尤为突出：预训练最终 Loss 上，GLU（1.814）、GeGLU（1.792）、ReGLU（1.803）、SwiGLU（1.789）和 LiGLU（1.798）均优于 ReLU 基线（1.838），其中 SwiGLU 与 GeGLU 在预训练、微调及监督任务上均表现稳健且无明显效率损失（图 15）。

<div align="center">
  <img src="./images/4-12-Narang_exp.png" alt="Narang_exp" width="800">
  <p><em>图 15. Narang_exp</em></p>
</div>

不过，**高性能模型并非必须使用 GLU**：除早期的 GPT-3 外，Nemotron-4 340B 采用平方 ReLU（squared ReLU），Falcon-2 11B 采用非门控的 4× MLP + GELU，同样取得了强劲表现。现有证据表明 SwiGLU/GeGLU 是稳健的默认优选，但并非唯一解。

### 3.4 位置编码

<div align="center">
  <img src="./images/4-13-posEmbedding.png" alt="posEmbedding" width="800">
  <p><em>图 16. posEmbedding</em></p>
</div>

**绝对嵌入与正弦位置编码**

绝对位置编码为每个位置分配唯一向量并与词嵌入相加（T5 等模型则采用相对位置偏置）：

$$
\text{Final Embedding} = \text{Token Embedding} + \text{Positional Embedding}
$$

2.1 节介绍的正余弦位置编码即属于无参绝对位置编码：无需训练、计算高效且理论上可计算任意位置，但因只显式提供绝对位置信号，长序列上的位置区分度与实际外推性能仍会明显衰减。

**相对嵌入：旋转位置编码（RoPE）**

**RoPE** 由苏剑林于 2021 年在《RoFormer: Enhanced Transformer with Rotary Position Embedding》中提出，GPT-J 是最早采用它的知名开源模型之一，现已成为绝大多数先进模型的标准选择。它不在输入端叠加绝对位置向量，而是在**注意力层直接对 $Q, K$ 施加与位置相关的旋转矩阵**，使注意力点积仅依赖 token 间的相对距离；基准频率 $\theta$（RoPE base）为可配置超参数，在长上下文扩展中会被显式调整。

**二维旋转与旋转矩阵的性质**

在二维空间中，向量 $\boldsymbol{v}=(x, y)$ 可视为复数 $z=x+iy$，逆时针旋转 $\theta$ 角度等价于乘以 $e^{i\theta}$，矩阵形式为左乘旋转矩阵 $R(\theta)$：

$$
R(\theta)=
\begin{bmatrix}
\cos(\theta)&-\sin(\theta)\\
\sin(\theta)&\cos(\theta)
\end{bmatrix},
\qquad
R(\theta)\cdot \boldsymbol{v}
=
\begin{pmatrix}
\cos\theta & -\sin\theta\\
\sin\theta & \cos\theta
\end{pmatrix}
\begin{pmatrix}
x\\
y
\end{pmatrix}
$$

旋转矩阵满足四条关键性质：
1. **正交性**：$R(\theta)^{-1} = R(\theta)^T = R(-\theta)$。
2. **行列式为 1**：只改变方向，不改变向量模长。
3. **周期性**：以 $2\pi$ 为周期，即 $R(\theta+2\pi k)=R(\theta)$。
4. **角度可加性**：$R(a)R(b)=R(a+b)$。

**旋转如何引入相对位置**

在注意力层中，整条序列的矩阵记作 $Q, K \in \mathbb{R}^{L \times d_k}$、$V \in \mathbb{R}^{L \times d_v}$（每行对应一个 Token）。为便于推导矩阵左乘，下面以小写列向量 $q_m, k_n \in \mathbb{R}^{d_k \times 1}$ 表示位置 $m, n$ 的单个 Token（仅作数学记号，不改变实际存储形状）。分别对其施加位置旋转：

$$
q_m'=R(m)\cdot q_m, \qquad k_n'=R(n)\cdot k_n
$$

利用旋转矩阵的正交性 $R(m)^T=R(-m)$ 与角度可加性 $R(a)R(b)=R(a+b)$，旋转后的注意力点积化简为：

$$
\begin{aligned}
q_m'^T k_n'
&=(R(m)q_m)^T(R(n)k_n)\\
&=q_m^T R(m)^T R(n)k_n\\
&=q_m^T R(-m)R(n)k_n\\
&=q_m^T R(n-m)k_n
\end{aligned}
$$

即：

$$
\boxed{q_m'^T k_n'=q_m^T R(n-m)k_n}
$$

注意力分数只出现相对位置差 $n-m$，自然将相对距离嵌入了交互计算中。

**高维扩展**

对于偶数维度 $d$，RoPE 将向量拆分为 $d/2$ 个二维子块，构造分块对角旋转矩阵对各维度对独立旋转：

$$
R(m)=
\begin{bmatrix}
R_0(m)&0&\cdots&0\\
0&R_1(m)&\cdots&0\\
\vdots&\vdots&\ddots&\vdots\\
0&0&\cdots&R_{\frac d2-1}(m)
\end{bmatrix},
\qquad
R_i(m)=
\begin{bmatrix}
\cos(m\theta_i)&-\sin(m\theta_i)\\
\sin(m\theta_i)&\cos(m\theta_i)
\end{bmatrix}
$$

其中旋转频率与正余弦编码类似，定义为 $\theta_i = 10000^{-2i/d}$（$i = 0, 1, \dots, \frac{d}{2}-1$）：小索引维度对高频旋转，对近距变化敏感；大索引维度对低频旋转，用于捕捉长距依赖。与底层相加的正余弦编码不同，RoPE 在每层注意力中直接对 $Q, K$ 做正交旋转，不引入额外位置向量即可将相对位置注入注意力分数。

**为什么大家都喜欢用RoPE**

1. **显式相对位置**：内积仅依赖相对距离 $(n-m)$，契合注意力本质。
2. **形式无界但需注意外推边界**：任意位置都能算出对应的正交旋转矩阵，但**这不等于实际可无限外推**——超出训练长度后未见位置会导致 logits 分布漂移，仍需位置插值（PI）、NTK-aware、YaRN 等扩展方法。
3. **无参高效**：零额外参数，计算开销可忽略。

**RoPE 的轻量变体：P-RoPE（Proportional RoPE）**

2026 年发布的 Gemma 4 引入了简洁的 **P-RoPE**（比例化旋转位置编码），**仅对每个注意力头前 25% 的维度施加旋转**（如 `head_dim=512` 时仅旋转前 128 维），其余维度保留为纯内容表示，减少位置信号对语义空间的干扰。同时 Gemma 4 采用“双 RoPE”配置：滑动窗口层使用标准 RoPE（$\theta=10,000$），全局注意力层使用 P-RoPE（$\theta=1,000,000$）。

### 3.5 注意力机制的变体

**KV Cache**

<div align="center">
  <img src="./images/4-14-KV_cache.png" alt="KV_cache" width="800">
  <p><em>图 17. KV_cache</em></p>
</div>

标准多头注意力（MHA）为每个头分配独立的 $Q, K, V$ 投影。自回归生成必须逐 token 串行推进，为避免每步重复计算历史 token 的键和值，系统会将其缓存在显存中，称为 **KV Cache**（图 17），它构成了长序列推理的核心显存与带宽瓶颈。

**MQA 与 GQA**

<div align="center">
  <img src="./images/4-15-MQA.png" alt="MQA" width="800">
  <p><em>图 18. MQA</em></p>
</div>

- **MQA（Multi-Query Attention，多查询注意力）**：所有头保留各自独立的 $Q$ 矩阵，但**共享同一组 $K, V$**（图 18）。键值只需计算与缓存一次，大幅削减显存占用与带宽压力，而独立查询仍允许各头关注不同特征。
- **GQA（Grouped-Query Attention，分组查询注意力）**：折中于 MHA 与 MQA 之间，将查询头划分为若干组，**每组共享一套 $K, V$**，在表达力与推理效率间取得平衡。例如 Qwen2.5-32B 配置 40 个 Q 头与 8 个 KV 头（8 组 × 5 头），KV 缓存规模降至 MHA 的约 **20%**（节省约 80%）。

**为什么 GQA 如此有效？从 KV Cache 算术强度的视角解释**

GQA 的核心价值远不止“节省显存”，更在于突破自回归解码的**算术强度（Arithmetic Intensity）瓶颈**。每生成一步都需从 KV Cache 读取全部历史键值，内存访问量剧增而计算量不变，算术强度大致比例于：

$$
\frac{1}{N/D + 1/B}
$$

其中 $N$ 为序列长度，$D$ 为模型维度，$B$ 为批大小；**$N/D$ 项**是长序列或小模型推理受限的元凶。通过多查询头共享键值，分母中的 $N/D$ 项在 MQA 中被**除以**总头数 $H$，变为 $N/(H \cdot D)$；在 GQA 中则按每组查询头数 $H/H_{kv}$ 缩小，变为 $(N \cdot H_{kv})/(H \cdot D)$——相当于用更多查询头“摊薄”同一份访存代价，从而在几乎不损质量的前提下逼近 MQA 的硬件吞吐量。

**稀疏、滑动窗口与混合交替注意力**

<div align="center">
  <img src="./images/4-16-sparse&amp;structuredAttention.png" alt="sparse&amp;structuredAttention" width="800">
  <p><em>图 19. sparse&amp;structuredAttention</em></p>
</div>

早期探索通过稀疏化控制长序列开销：OpenAI（2019）提出局部窗口结合对角跨块连接的稀疏注意力（GPT-3 即采用了类似设计，图 19）；**滑动窗口注意力**则让每层仅关注邻近区域，有效感受野等于窗口宽度乘以层数。

<div align="center">
  <img src="./images/4-17-slidingWindowsAttention.png" alt="slidingWindowsAttention" width="800">
  <p><em>图 20. slidingWindowsAttention</em></p>
</div>

2024–2025 年间，**“局部 + 全局交替”的混合范式**迅速取代单一滑动窗口成为超长上下文主流——利用局部信息逐层汇聚、全局层按需跨序列交互，在计算成本与长程建模间取得出色平衡（图 20）：

- **局部 RoPE + 全局 NoPE（3:1 交替）**：**Cohere Command R7B 与 Command A** 每 4 层采用 3 层滑动窗口（窗口 4,096，带 RoPE）+ 1 层无位置编码（NoPE）全局注意力，使 token 可在 256K 上下文上自由交互；**LLaMA 4** 的 **iRoPE** 采用 3 层分块局部注意力（带 RoPE）+ 1 层 NoPE 全局注意力。RoPE 仅作用于局部窗口、全局层不加位置编码，既控制算力又支持激进的长度外推。
- **双 RoPE 与其他局部+全局交替**：**Gemma 4 不归入 NoPE 模式**，它以 5:1 / 4:1 交替滑动窗口与全局注意力，并采用**双 RoPE**（滑动窗口用标准 RoPE，全局层用 P-RoPE）；**OLMo 3** 则每 4 层前 3 层用窗口 4,096 滑动窗口，最后 1 层用全注意力。
- **线性注意力 + 全局注意力交替**：**Qwen 3.5** 进一步将融合 Mamba2 门控衰减与 Delta 规则的 **Gated DeltaNet**（线性注意力）与标准全局注意力以约 3:1 比例交替排列。

**MLA：DeepSeek 的多头潜在注意力机制**

MLA（Multi-head Latent Attention）由 DeepSeek 提出，通过**低秩联合压缩**显著降低 KV Cache 占用，在性能优于 MHA 的同时大幅提升推理效率。

<div align="center">
  <img src="./images/4-18-MLA.png" alt="MLA" width="800">
  <p><em>图 21. MLA</em></p>
</div>

<div align="center">
  <img src="./images/4-19-compareAttentions.png" alt="compareAttentions" width="800">
  <p><em>图 22. compareAttentions</em></p>
</div>

传统 MHA 每层每 token 需缓存 $2d$ 个元素（跨 $N$ 层共 $O(N \cdot d)$），而 MQA/GQA 虽减小缓存但表达力仍逊于 MHA（图 22）。MLA 的核心突破是将所有头的 $K$ 和 $V$ **联合**下投影到一个共享的低维潜在空间（$r \ll d$），而非分别压缩，计算注意力前再上投影回各头：

$$
c^{KV} = x\,W^{DKV} \in \mathbb{R}^{L\times r}, \qquad
K = c^{KV}W^{UK} \in \mathbb{R}^{L\times (h\cdot d_h)}, \qquad
V = c^{KV}W^{UV} \in \mathbb{R}^{L\times (h\cdot d_h)}
$$

对单个 token $h_t$，推理期只需缓存联合潜在向量 $c_t^{KV}$（跨 $N$ 层缓存降至 $O(N \cdot r)$）。同时，MLA 为位置信息单独保留一条不进入 latent 的解耦 RoPE 分支 $k^R = \mathrm{RoPE}(xW^{KR})$，因为 RoPE 会破坏推理期的**矩阵吸收（Matrix Absorption）**——推理时可将 $W^{UK}$ 吸收进查询投影 $W^Q$（或 $W^{UQ}$），将 $W^{UV}$ 吸收进输出投影 $W^O$。每 token 每层仅缓存 $c^{KV}$（$r$ 维）和 $k^R$（$d_h^R$ 维），使 DeepSeek-V2 的 KV 缓存削减了约 **93.3%**（图 21 中约 93%）。

这种压缩并不会引发“反复解压再重压”的计算灾难：一方面，新 token 的 $c_t^{KV}$ 仅在生成时计算并缓存一次，不存在算完再压缩；另一方面，借助上述矩阵吸收，解码阶段无需将缓存的 $c^{KV}$ 显式还原为完整 $K, V$ 即可直接计算注意力，兼顾极低显存与高效推理。

<div align="center">
  <img src="./images/4-20-MLA_exp.png" alt="MLA_exp" width="800">
  <p><em>图 23. MLA_exp</em></p>
</div>

如图 23 所示，采用 MLA 的 DeepSeek-V2 在困难基准上以远小于 MHA 的 KV 缓存取得了更优性能；该技术后续亦被 Kimi K2 等模型采纳。

**DSA（DeepSeek Sparse Attention）稀疏注意力机制**

DSA 是 DeepSeek-V3.2-Exp 在沿用 V3.1 MLA 基础上引入的细粒度动态稀疏注意力，在几乎不损质量的前提下大幅压低长上下文成本（官方发布声明“API prices cut by 50%+”，图 24）。

<div align="center">
  <img src="./images/4-21-DSA_exp.png" alt="DSA_exp" width="800">
  <p><em>图 24. DSA_exp</em></p>
</div>

全连接注意力让每个 Query 与全部历史 token 交互，但真正关键的上下文只占少数。DSA 采取**先筛选后计算**，由双组件构成（图 25）：

<div align="center">
  <img src="./images/4-22-DSA.png" alt="DSA" width="800">
  <p><em>图 25. DSA</em></p>
</div>

1. **Lightning Indexer（闪电索引器）**：轻量级模块，采用少于主模型的索引器头数（DeepSeek-V3.2 中为 64 个查询头共享单个键向量）和 ReLU 激活，以 FP8 低精度快速扫描所有历史 token 并计算重要性代理分数。
2. **细粒度 Top-k 选择**：按索引分为每个 Query 动态挑选专属 Top-k 集合（通常 $k=2048$，与序列长度 $L$ 无关），将**主注意力（Core Attention）**复杂度从 $O(L^2)$ 降至 $O(L \cdot k)$（闪电索引器本身仍为 $O(L^2)$，但因 FP8、ReLU 与轻量头设计，常数开销极小）。

此外，DSA 具备良好可插拔性，通过轻量继续训练即可迁移到原本未含 DSA 的模型上。

**DeepSeek V4 中的 CSA 和 HCA 混合注意力架构**

**CSA（Compressed Sparse Attention，压缩稀疏注意力）**与 **HCA（Heavily Compressed Attention，重度压缩注意力）**共同构成了 DeepSeek V4 的混合交替注意力架构。

<div align="center">
  <img src="./images/4-32-Deepseekv4的评测和资源占用.png" alt="Deepseekv4的评测和资源占用" width="800">
  <p><em>图 26. Deepseekv4的评测和资源占用</em></p>
</div>

如图 26 所示，约 1.6T 参数的 DeepSeek-V4-Pro 效果追平顶尖闭源模型，而 KV Cache 与单 token 算力显著低于 DeepSeek-V3.2——除 MoE 结构优势外，核心改进正是基于 MQA 基底的 CSA/HCA 交替分工：CSA 保留精细检索能力，HCA 以极低成本维持全局长时记忆，并辅以滑动窗口捕捉局部细节。

---

**一、CSA：先压缩，后稀疏选择**

<div align="center">
  <img src="./images/4-33-CSA的结构.png" alt="CSA的结构" width="800">
  <p><em>图 27. CSA的结构</em></p>
</div>

1. **KV 缓存压缩**：以步长 $m$ 沿序列维度将 token 隐藏状态压缩为块级共享 KV 条目（Shared-KV MQA 中每个条目同时充当 K 和 V）。压缩由可学习的 **Token-Level Compressor** 对局部窗口做加权融合，相邻窗口重叠共享边界 token（窗口宽度大于步长 $m$）以防硬切分导致信息断裂；由于步长为 $m$，缓存条目数降为原来的 **$1/m$**（DeepSeek-V4 中 $m=4$）。同时保留一小组未压缩的滑动窗口 KV 以强化局部细粒度依赖。
2. **DSA 稀疏选择**：使用**闪电索引器**计算当前 Query 与所有压缩 KV 块的相关性，仅保留 Top-k 块执行核心注意力，使单步主注意力计算量从 $O(L)$ 降至 $O(k)$（V4 Flash 取 $k=512$，Pro 取 $k=1024$）。

---

**二、HCA：极致压缩的全局背景**

<div align="center">
  <img src="./images/4-33-HCA的结构.png" alt="HCA的结构" width="800">
  <p><em>图 28. HCA的结构</em></p>
</div>

HCA 只做压缩、不做稀疏选择：采用远大于 CSA 的压缩率 $m$ 将序列极度缩短，再在该超短序列上直接执行**密集注意力**，以极低且可控的计算代价覆盖十万级 token 的完整全局背景（图 28）。

## 4 超参数考量与设计原则

尽管大语言模型的超参数众多，但在成功模型中真正被频繁调整的核心设计维度只有少数几项，且业界已形成较清晰的经验法则。本节将逐一拆解 FFN 扩展比例、注意力头维度配置、宽深比、词表规模及正则化策略的选择依据。

### 4.1 前馈神经网络

对于非门控的 ReLU 类前馈网络（见 2.4 节），业内几乎一致将中间层维度 $d_{\text{ff}}$ 设为模型主维度 $d_{\text{model}}$ 的 **4 倍**：

$$
d_{ff} = 4d_{model}
$$

这一惯例并非铁律，存在两类典型例外：

**例外一：GLU 变体通常将扩展系数调整为 8/3（约 2.66）**

由于 GLU 门控分支增加了一组投影矩阵，实践中通常将 $d_{\text{ff}}$ 缩至原 4 倍的 $2/3$，以保持总参数量与计算量基本一致：

$$
d_{ff} = (8/3) d_{model}
$$

<div align="center">
  <img src="./images/4-23-d_ff&amp;d_model.png" alt="d_ff&amp;d_model" width="800">
  <p><em>图 29. d_ff&amp;d_model</em></p>
</div>

图 29 显示，**LLaMA-1**（如 7B 与 65B 均为约 2.69，即按 256 的倍数向上取整后的 8/3）、**DeepSeek 67B、Qwen 14B、Yi 34B 与 T5 v1.1** 等大多遵循 2.5–2.85 倍的设定；但也有明显偏离者，例如采用 GLU 的 **PaLM** 仍取 **4 倍**（`d_model=18,432`、`d_ff=73,728`），**Mistral 7B** 与 **LLaMA-2 70B** 均为 **3.5 倍**。

**例外二：极端宽 FFN（以 T5 为代表）**

**T5-11B** 做出了极为激进的尝试：将 $d_{\text{model}}$ 仅设为 1,024，而将 $d_{\text{ff}}$ 扩至 65,536，比例高达 **64 倍**，意在通过超宽矩阵乘法换取硬件并行度；近年 **Gemma 2 27B** 也采用了 **8 倍**系数（9B 版本仍为 4 倍）。

<div align="center">
  <img src="./images/4-24-FeedFowardRatio.png" alt="FeedFowardRatio" width="800">
  <p><em>图 30. FeedFowardRatio</em></p>
</div>

Kaplan 等人在 [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) 中的超参数消融证实（图 30），$d_{\text{ff}}/d_{\text{model}}$ 在 **1 到 10** 的宽阔区间内损失都接近最优。因此，非 GLU 默认选 **4 倍**、GLU 默认选约 **2.66 倍**是稳健基线；过宽的 FFN 虽然利于单层并行，却会以表达力为代价造成参数与算力的次优分配——这也印证于改进版 **T5 v1.1** 放弃 64 倍、回归 2.5 倍 GeGLU 后获得了更优性能。

### 4.2 注意力头和模型维度的比例

大多数模型采用“固定单头维度、按需增减头数”的扩展方式，并遵循注意力内部总维度与模型主维度处于同一量级（$(NumHeads \cdot HeadDim) / ModelDim \approx 1$）的共识：GPT-3 与 LLaMA 2 恰好为 1，LaMDA 为 2，PaLM（48 头 × 256 维 = 12,288）略低于模型维度 18,432；而 T5-11B（128 头 × 128 维 / 1,024 = 16）仍是极端例外（图 31）。

<div align="center">
  <img src="./images/4-25-NumHeadRatio.png" alt="NumHeadRatio" width="800">
  <p><em>图 31. NumHeadRatio</em></p>
</div>

[Bhojanapalli et al.（2020）](https://proceedings.mlr.press/v119/bhojanapalli20a.html) 曾提出，若头数过多导致单头维度过小，可能引发多头注意力的低秩瓶颈并削弱表达力；但实践中 1:1 比例的大多数模型均表现良好，并未遇到显著的低秩限制（图 32）。

<div align="center">
  <img src="./images/4-26-Parameters.png" alt="Parameters" width="800">
  <p><em>图 32. Parameters</em></p>
</div>

### 4.3 模型的宽深比

<div align="center">
  <img src="./images/4-27-wide&amp;deep.png" alt="wide&amp;deep" width="800">
  <p><em>图 33. wide&amp;deep</em></p>
</div>

常见经验准则是**每层约 128 个隐藏维度**（广泛见于 GPT-3 与 LLaMA 系列，图 33）。Kaplan 等人对 50M、274M 与 1.5B 三种规模的消融显示（图 34），损失最低点均落在宽深比约 **30–100** 的平缓区间内。

<div align="center">
  <img src="./images/4-28-wide&amp;deep_exp.png" alt="wide&amp;deep_exp" width="800">
  <p><em>图 34. wide&amp;deep_exp</em></p>
</div>

然而，[Tay et al.（2021）](https://arxiv.org/abs/2109.10686) 通过对比不同深宽配置的预训练与微调表现发现：预训练损失主要取决于参数规模、对深宽形态较不敏感，但下游 **SuperGLUE** 迁移性能对架构差异高度敏感，且增加深度通常比单纯加宽 FFN 更具计算效率，由此提出优先加深层数的 **DeepNarrow** 策略。这说明宽深比不存在脱离任务与计算预算的唯一最优值。

**系统并行策略对宽深比的约束**

除算法性能外，分布式并行范式也深刻制约着宽深比选择：模型**越深**越需要跨层切分的**流水线并行（Pipeline Parallelism）**，虽对网络带宽/延迟的要求略低，却会引入流水线“气泡”与复杂调度难题；模型**越宽**则更易采用**张量并行（Tensor Parallelism）**，将大矩阵乘法规整切分到多 GPU，但高度依赖高速互联网络。因此，主流大模型普遍将宽深比稳定在几十到一百左右，这是**表达能力、计算效率与系统工程复杂度**三者间的最佳折中。

### 4.4 词汇表大小

大语言模型的词表规模正呈现持续**扩大**趋势。早期单语模型的词表通常集中在 **3 万到 5 万** token（如 GPT-2 为 50,257、GPT-3 同量级、Llama 2 为 32,000），但如 [Takase et al.（2025）](https://aclanthology.org/2025.findings-acl.57/)（ACL 2025 Findings）指出，这一 30k–60k 区间更多是未经系统验证的历史惯性。随着多语言服务与表情符号等多样化输入成为常态，现代模型（如 GPT-4 约 10 万、Cohere Command 更大）已普遍迈入 **10 万到 20 万乃至更高**的主流区间。

这一趋势得到两项互补研究的支撑：
- [Tao et al.（2024）](https://arxiv.org/abs/2407.13623)（NeurIPS 2024）在 33M–3B 模型上研究词表缩放定律，指出**最优词表大小随计算预算和模型规模增长**，现有多数 LLM 的词表偏小——例如预测 Llama2-70B 的最优词表**至少应为 216K**（约为其实际 32K 的 7 倍）；仅将词表从 32K 扩至 43K，在相同 FLOPs（$2.3\times 10^{21}$）下即可将 ARC-Challenge 准确率从 29.1 提升至 32.0。
- [Takase et al.（2025）](https://aclanthology.org/2025.findings-acl.57/) 的受控实验进一步表明，**更大的词表能持续提升 LLM 性能**，甚至在持续训练中切换至更大的合适词表也优于沿用旧词表。

**提问：多语言词表是否有助于提升单一语言性能？**

**答**：取决于该语言属于高资源还是低资源语言：

- **高资源语言（如英语、中文）**：不仅难获质量增益，还可能受损。[Chang et al.（2024）](https://aclanthology.org/2024.emnlp-main.236/)（EMNLP 2024 Outstanding Paper）在超过 250 种语言上预训练上万模型后证实了**“多语言诅咒”**（curse of multilinguality）——高资源语言在多语言预训练下一致表现更差，且数据量增大后混入多语言数据会同时损害高低资源语言。因此，若目标仅限英语或中文，小词表已足以胜任。
- **低资源与非拉丁文字语言**：真正从大词表中获得系统性收益。[Petrov et al.（2023）](https://dl.acm.org/doi/abs/10.5555/3666122.3667730)（NeurIPS 2023）发现，同一段文本译为不同语言后 tokenization 长度可相差**高达 15 倍**（即便在多语言分词器上依然存在），这种“分词税”直接抬高 API 成本、拉长时延并压缩有效上下文窗口。

工程实践印证了这一点：Cohere 的多语言分词器在日语上比 OpenAI 少产生约 **1.67 倍** token；Cohere Labs 推出的 [Tiny Aya](https://proceedings.colm.cc/paper_files/paper/2026/file/dd3c889922df2112a5b1769e3c19e28e-Paper-Conference.pdf)（3.35B 参数、覆盖 70 种语言）更以 **script-aware tokenizer** 为核心，重点优化弱势书写系统的压缩率。概言之，多语言大词表的核心价值在于帮低资源语言消除“分词税”、追平推理经济性，而非提升高资源单语质量。

### 4.5 dropout和其他的正则化方法

<div align="center">
  <img src="./images/4-29-dropoutRatio.png" alt="dropoutRatio" width="800">
  <p><em>图 35. dropoutRatio</em></p>
</div>

大模型预训练通常仅遍历数据**单轮**（甚至不足一轮），传统过拟合几乎不会发生。因此，尽管早期模型广泛使用 dropout，现代前沿模型在预训练中已普遍将激活 dropout 设为 **0**（图 35；稳定性由海量数据本身、梯度裁剪及 RMSNorm/LayerNorm 的隐式正则共同支撑），但**权重衰减（Weight Decay）**却被持续保留。

<div align="center">
  <img src="./images/4-30-Andriushhenko_exp.png" alt="Andriushhenko_exp" width="800">
  <p><em>图 36. Andriushhenko_exp</em></p>
</div>

**权重衰减的真实角色：优化器动力学而非防过拟合**

在单轮预训练中，训练损失与验证损失高度一致，不同强度的权重衰减并不改变泛化差距，其真正作用是获得**更低的最终训练损失**。[D’Angelo、Andriushchenko 等人（2024）](https://arxiv.org/abs/2310.04415) 通过 GPT-2 实验揭示了这一机制：权重衰减通过约束参数范数间接调节**有效学习率（Effective Learning Rate）**，进而改变随机优化的偏差—方差权衡。前期高学习率阶段，高权重衰减虽因放大梯度噪声方差而进展较慢，但加快了优化偏差的消除；进入余弦学习率衰减的冷却阶段后，方差影响消退，前期积累的优化优势转化为隐性加速，最终收敛至更低损失（图 36）。

## 5 模型的稳定性

随着模型规模扩大与训练时长拉长，训练稳定性技巧已成为现代大模型的核心竞争力之一。

<div align="center">
  <img src="./images/4-31-OLMo2_exp.png" alt="OLMo2_exp" width="800">
  <p><em>图 37. OLMo2_exp</em></p>
</div>

图 37 来自 OLMo 2 论文：蓝色曲线尽管损失看似平滑，但伴随偶发异常尖峰，且梯度 L2 范数剧烈爆炸，极易导致训练崩溃；稳定性干预的目标就是将其转为橙色曲线形态——即便因数据集切换等因素损失略高，梯度范数始终平稳处于低位。

在 Transformer 各组件中，包含指数与除法运算的 **softmax** 最易诱发数值异常，主要集中在两处：
- **自注意力 softmax**：点积 logits（$QK^T$）过大导致注意力分布饱和、梯度消失。
- **输出层 softmax**：词表 logits 爆炸导致交叉熵损失数值失稳。

### 5.1 z—Loss技术-解决输出层的softmax

z-loss 是一种针对输出层 softmax 归一化因子的正则化技术，由 Google 在 PaLM 中正式命名，旨在约束归一化因子 $Z$ 不致过大或过小（理想状态下 $Z \approx 1$，即 $\log Z \approx 0$）：

$$
\mathcal{L}_{\text{z-loss}} = \lambda \cdot \log^2 Z
$$

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cross-entropy}} + \lambda \cdot \log^2 Z
$$

其中，$Z = \sum_{i=1}^{V} \exp(z_i)$ 为 softmax 归一化因子（partition function），$z_i$ 为未归一化 logits，$\lambda$ 为正则权重（PaLM 取 $10^{-4}$）。

后续多项工作沿用或改良了这一思路：**OLMo 2** 直接采用 PaLM 风格的 z-loss（权重 $\lambda=10^{-5}$）；**Baichuan 2** 则采用变体 **max-z loss**，令 $z=\max_i z_i$ 并约束 $\lambda \cdot \mathbb{E}[z^2]$。两者形式有别，但均通过压低输出层 logits 幅度有效提升训练稳定性。

### 5.2 解决注意力层的softmax

标准自注意力流程为：

$Q = W_q(x)$

$K = W_k(x)$

$logits = QK^T / \sqrt{d_k}$

$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right)V$

针对注意力层 softmax，主流方案是 **QK 归一化（QK-Norm）**——在查询和键投影之后、点积之前直接施加归一化，从源头压住进入 softmax 的 logits 范围：

$Q = \text{Norm}(W_q(x))$

$K = \text{Norm}(W_k(x))$

$logits = QK^T / \sqrt{d_k}$

需要注意的是，Dehghani 等人在 ViT-22B 中的原始设计正是对 $Q, K$ 投影做 LayerNorm 再点积（而非在注意力分数之后加 LayerNorm）；后续 OLMo 2、Gemma 3 等将其工程化为对 $Q, K$ 做 RMSNorm，均在几乎不损性能的前提下显著提升了稳定性。

与所有归一化层一样，**QK-Norm 在推理阶段必须保留**：它包含已学习的缩放参数，移除后模型将无法适应未归一化的激活尺度。

### 5.3 第三个方法：对输入softmax的logits进行软截断

软截断（Soft-clipping / logit-capping）在点积之后、softmax 之前利用 $\tanh$ 将无界 logits 平滑压缩至 $(-cap, +cap)$ 区间：

**标准缩放点积**（范围 $(-\infty, +\infty)$）：

$$logits = Q \cdot K^T / \sqrt{d_k}$$

**软截断**（范围 $(-cap, +cap)$）：

$$logitsClipped = cap \cdot tanh(logits / cap)$$

当 logits 远超阈值 $cap$ 时，$\tanh$ 趋近于 $\pm 1$，从而平滑地将其限制在 $\pm cap$ 以内。**Gemma 2** 是最具代表性的实践者，且对注意力层（$cap = 50$）与最终输出层（$cap = 30$）设置了不同阈值。需要注意，不应将 **OLMo 2** 并列为软截断代表——其稳定性主线为 QK-Norm 加 z-loss，软截断目前的普及度仍不及 QK-Norm。

英伟达团队（Rybakov et al., 2024）在常规学习率下训练 0.2T tokens 的对比实验（95% 置信区间 $\pm 0.1$）给出了更精细的评估：困惑度上，bf16 基线为 **11.19**，单独使用 soft cap 为 **11.24**（仅差 0.05，位于误差范围内、无统计显著差异），单独使用 QK-Norm 降至 **10.84**，两者组合（`QK_norm_cap`）为 **11.00**；学习率稳定性上限上，基线最高稳定至 **6e-3**（8e-3 发散），单独 soft cap 与单独 QK-Norm 均可稳定至 **40e-3**（60e-3 发散），而 `QK_norm_cap` 进一步稳定至 **60e-3**（80e-3 发散，较二者再提 1.5 倍）。综上，软截断单用并不显著劣化困惑度且大幅抬高可用学习率上限，QK-Norm 在困惑度上表现更优，二者联用可进一步拓展稳定学习率空间。

## 6 总结与测试题

### 6.1 课程总结

大模型的架构每时每刻都在发生变化，我们设置的许多超参数都是依据经验或大量实验来证明它确实有用的。依据最新的研究成果和前人的经验，我们可以迅速改造好一个模型，就像搭积木一样简单。

<div align="center">
  <img src="./images/4-5-models.png" alt="models" width="800">
  <p><em>图 38. 各类模型架构对比（同图 5）</em></p>
</div>

Transformer 的许多方面（架构、超参数）在大型语言模型中是相似的。

### 6.2 测试题

1. 提问：为什么需要位置编码?

2. 提问：为什么要多头而不是单头

3. 提问：为什么要除 $\sqrt{d_k}$

4. 提问：门控单元有效吗？

5. 提问：多语言词表是否有助于提升单一语言性能？

## 参考资料

- [Attention Is All You Need — Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)
- [Are Sixteen Heads Really Better than One? — Voita et al., 2019](https://aclanthology.org/P19-1580/)
- [What Does BERT Look At? An Analysis of BERT's Attention — Clark et al., 2019](https://aclanthology.org/W19-4808/)
- [Layer Normalization — Ba, Kiros & Hinton, 2016](https://arxiv.org/abs/1607.06450)
- [Deep Residual Learning for Image Recognition — He et al., 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)
- [Approximation by Superpositions of a Sigmoidal Function — Cybenko, 1989](https://doi.org/10.1007/BF02551274)
- [Approximation Capabilities of Multilayer Feedforward Networks — Hornik, 1991](https://doi.org/10.1016/0893-6080(91)90009-T)
- [On Layer Normalization in the Transformer Architecture — Xiong et al., 2020](https://proceedings.mlr.press/v119/xiong20b.html)
- [The Curse of Depth in Large Language Models — 2025](https://arxiv.org/abs/2502.05795)
- [On Layer Normalizations and Residual Connections in Transformers (B2T Connection) — Takase et al., 2022](https://arxiv.org/abs/2206.00330)
- [Transformers without Tears: Improving the Normalization of Self-Attention — Nguyen & Salazar, 2019](https://aclanthology.org/2019.iwslt-1.17/)
- [Understanding the Difficulty of Training Transformers — Liu et al., 2020](https://aclanthology.org/2020.emnlp-main.463/)
- [Transformers Get Stable: An End-to-End Signal Propagation Theory for Language Models — Kedia et al., 2024](https://proceedings.mlr.press/v235/kedia24a.html)
- [Peri-LN: Revisiting Normalization Layer in the Transformer Architecture — Kim et al., 2025](https://proceedings.mlr.press/v267/kim25u.html)
- [GLU Variants Improve Transformer — Shazeer, 2020](https://arxiv.org/abs/2002.05202)
- [Do Transformer Modifications Transfer Across Implementations and Applications? — Narang et al., 2021](https://arxiv.org/abs/2102.11972)
- [Scaling Laws for Neural Language Models — Kaplan et al., 2020](https://arxiv.org/abs/2001.08361)
- [Low-Rank Bottleneck in Multi-head Attention Models — Bhojanapalli et al., 2020](https://proceedings.mlr.press/v119/bhojanapalli20a.html)
- [Scale Efficiently: Insights from Pre-training and Fine-tuning Transformers — Tay et al., 2021](https://arxiv.org/abs/2109.10686)
- [Large Vocabulary Size Improves Large Language Models — Takase et al., 2025](https://aclanthology.org/2025.findings-acl.57/)
- [Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies — Tao et al., 2024](https://arxiv.org/abs/2407.13623)
- [When Is Multilinguality a Curse? Language Modeling for 250 High- and Low-Resource Languages — Chang et al., 2024](https://aclanthology.org/2024.emnlp-main.236/)
- [Language Model Tokenizers Introduce Unfairness Between Languages — Petrov et al., 2023](https://dl.acm.org/doi/abs/10.5555/3666122.3667730)
- [Tiny Aya: Bridging Scale and Multilingual Depth — Cohere Labs](https://proceedings.colm.cc/paper_files/paper/2026/file/dd3c889922df2112a5b1769e3c19e28e-Paper-Conference.pdf)
- [Why Do We Need Weight Decay in Modern Deep Learning? — D'Angelo et al., 2024](https://arxiv.org/abs/2310.04415)
