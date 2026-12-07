# 第 4 章 语言模型架构和训练的技术细节

Transformer 由 Google 于 2017 年在 [《Attention Is All You Need》](https://arxiv.org/abs/1706.03762) 中提出，它摒弃 RNN 与 CNN，完全基于**自注意力机制**（Self-Attention）实现序列并行计算与长距离依赖建模。

> **本章主线**：**现代 LLM 为何从原始 Transformer 演化成今天的标准配方？** 本章先确立 2017 年原始架构基线，再逐一剖析核心组件演进（**归一化**防深层梯度失控 → **无偏置 FFN / 门控激活与串行结构**提表征效率 → **RoPE** 编码相对位置 → **GQA / MLA / 混合与稀疏注意力**降 KV 开销与破 $O(L^2)$ 瓶颈），继而提炼**维度与超参数配比规律**（$d_{\text{ff}}$、头维与深宽权衡、词表与正则），最终落脚于**大规模训练稳定性机制**（z-loss / QK-Norm / Soft-clipping）。

## 1 本章学习目标

- **原始架构基线**：快速回顾 2017 年标准 Transformer 的核心组件与数学形式。
- **现代架构演进**：掌握归一化、FFN 与激活函数、位置编码及注意力机制的主流变体与取舍依据。
- **配比法则与训练稳定**：理解维度超参数设计规律，以及规模化训练中防止数值崩溃的关键技术。

## 2 快速回顾标准的Transformer架构(如果熟悉transformer架构可以跳到标题三开始)

要理解现代 LLM 做了哪些改动，必须先立住 **2017 年原始 Transformer** 这块基线：图 1 左侧为**编码器 Block**、右侧为**解码器 Block**，各堆叠 $N$ 层即构成完整模型。

<div align="center">
  <img src="./images/4-1-transformer.png" alt="transformer" width="800">
  <p><em>图 1. transformer</em></p>
</div>

### 2.1 位置编码(Positional Encoding)：正余弦位置编码

原始 Transformer 引入无需训练的**正余弦位置编码**，用多频率三角函数为每个位置生成唯一向量，并与词嵌入直接相加（$X = \text{Token} + PE(pos)$）：

$$
\begin{align*}
PE_{(pos,2i)} &= \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right) \\
PE_{(pos,2i+1)} &= \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
\end{align*}
$$

其中各符号含义如下：

- **$pos \in \{0, 1, \dots, N-1\}$**：token 在序列中的位置索引。
- **$i \in \{0, 1, \dots, d_{\text{model}}/2 - 1\}$**：维度配对索引（偶数维 $2i$ 取 $\sin$、奇数维 $2i+1$ 取 $\cos$）。
- **$d_{\text{model}}$ 与 $10000$**：模型嵌入维度（原论文为 **512**）与可配置的基础频率。

波长由 $10000^{2i/d_{\text{model}}}$ 控制，形成多尺度编码：低维（小 $i$）对应**高频**以区分相邻位置，高维（大 $i$）对应**低频**以覆盖远距依赖。该设计具备两项核心优势：

- **零额外参数且数值稳定**：完全由解析公式确定，所有分量严格落在 $[-1, 1]$ 区间内。
- **天然支持相对位置建模**：对任意固定偏移 $k$，存在仅依赖 $k$ 的分块对角旋转矩阵 $M_k$ 满足 $PE(pos+k) = M_k \cdot PE(pos)$（[《Attention Is All You Need》](https://arxiv.org/abs/1706.03762)），几何上等价于每对 $(\sin, \cos)$ 维度旋转对应角度，便于自注意力学习相对距离。

**提问：为什么需要位置编码？**

**答**：缺少循环或卷积时，不加位置编码与因果掩码的自注意力层对输入是**排列等变**（permutation equivariant）的——打乱 token 顺序（如“我爱你”与“你爱我”）只会同步打乱输出而无法感知先后。解码器因果掩码虽会打破对称性并隐式提供部分顺序线索，但显式位置编码能更高效地注入位置与相对距离信息。

### 2.2 多头注意力机制

<div align="center">
  <img src="./images/4-2-MultiHeadAttention.png" alt="MultiHeadAttention" width="800">
  <p><em>图 2. MultiHeadAttention</em></p>
</div>

**单头注意力的形式与局限**

对输入序列 $X \in \mathbb{R}^{[\text{batchSize}, \text{seqLen}, d_{\text{model}}]}$，经 $W^Q, W^K, W^V \in \mathbb{R}^{[d_{\text{model}}, d_{\text{model}}]}$ 投影得 $Q, K, V$：

$$
Q = X W^Q, \quad K = X W^K, \quad V = X W^V
$$

随后计算缩放点积注意力（此处 $d_k = d_{\text{model}}$，除以 $\sqrt{d_k}$ 防止点积过大导致 softmax 梯度饱和）：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right)V
$$

单头注意力每次只能聚焦一种“查询—键—值”关系，难以同时兼顾句法、语义与长程依赖。**多头注意力**将 $d_{\text{model}}$ 拆分为 $h$ 个低维子空间（$d_k = d_{\text{model}}/h$）并行计算再融合，实证上会涌现一定程度的**头特化（head specialization）**：

- **[Voita et al., 2019](https://aclanthology.org/P19-1580/)**：编码器中置信度最高的头往往承担一致的语言学角色。
- **[Clark et al., 2019](https://aclanthology.org/W19-4828/)**：BERT 中不同头分别关注分隔符、位置偏移、句法依存（如直接宾语、介词宾语）与共指关系。

**多头注意力的计算流程与原始参数**

1. **多头切分**：将已投影的 $Q, K, V$（$[\text{batchSize}, \text{seqLen}, d_{\text{model}}]$）重塑并转置至 $[\text{batchSize}, h, \text{seqLen}, d_k]$，便于按头并行批处理：

```python
Q = Q.reshape(batch_size, seq_len, h, d_k)   # [bs, seq_len, h, d_k]
Q = Q.transpose(1, 2)                        # [bs, h, seq_len, d_k]
```

2. **并行缩放点积**：第 $i$ 个头在 $[\text{batchSize}, \text{seqLen}, d_k]$ 上计算注意力分数 $Q_i K_i^T$（$[\text{batchSize}, \text{seqLen}, \text{seqLen}]$）与输出 $\text{Head}_i$（$[\text{batchSize}, \text{seqLen}, d_k]$）：

$$
\text{Head}_i = \text{Attention}(Q_i, K_i, V_i) = \text{softmax}\left(\frac{Q_i K_i^T}{\sqrt{d_k}}\right)V_i
$$

3. **拼接与输出投影**：沿特征维拼接各头后经 $W^O \in \mathbb{R}^{[d_{\text{model}}, d_{\text{model}}]}$ 投影，保持与输入同维以便残差连接：

$$
\text{MultiHead}(Q,K,V) = \text{Concat}(\text{Head}_1, ..., \text{Head}_h)
$$

$$
\text{Output} = \text{MultiHead}(Q,K,V) W^O
$$

原始论文标准配置为：$d_{\text{model}} = 512$、头数 $h = 8$、单头维度 $d_k = d_v = d_{\text{model}}/h = 64$、缩放因子 $\sqrt{d_k} = \sqrt{64} = 8$。

**提问：为什么要多头而不是单头？**

**答**：多头在低维子空间并行提取多样模式（语法、共指、语义等），融合后表达更丰富；同时因 $h \cdot d_k = d_{\text{model}}$ 且各头可在 GPU 上并行，总计算量与全维单头同量级（线性投影 $O(L \cdot d_{\text{model}}^2)$，注意力 $O(L^2 \cdot d_{\text{model}})$）。

**提问：为什么要除 $\sqrt{d_k}$？**

**答**：据 [《Attention Is All You Need》](https://arxiv.org/abs/1706.03762) 方差分析，若 $Q, K$ 分量独立、零均值且单位方差，则 $d_k$ 维点积 $Q \cdot K = \sum_{i=1}^{d_k} q_i k_i$ 的方差随 $d_k$ 线性放大、标准差随 $\sqrt{d_k}$ 增长：

$$
\text{Var}(Q \cdot K) = \sum_{i=1}^{d_k} \text{Var}(q_i k_i) = d_k \cdot \text{Var}(q_i k_i)
$$

除以 $\sqrt{d_k}$ 是**方差稳定化**操作，使 pre-softmax logits 尺度与 $d_k$ 无关，防止大数值把 softmax 推向近 one-hot 饱和区而导致梯度消失（原论文 $d_k=64$ 下表现稳健）。

### 2.3 层归一化（LayerNorm）与残差连接

**层归一化（LayerNorm）**

由 [Ba, Kiros & Hinton, 2016](https://arxiv.org/abs/1607.06450) 提出，它在**单个样本的全部 $d$ 个特征维**上独立标准化激活分布，以稳定训练、加速收敛：

$$
\text{LayerNorm}(v) = \gamma \frac{v - \mu}{\sigma} + \beta
$$

计算分四步完成：

1. **求均值**（跨单样本的 $d$ 个特征维）：

$$
\mu = \frac{1}{d} \sum_{i=1}^{d} v_i
$$

2. **求标准差**（分母为 $d$ 的有偏估计，$\varepsilon$ 通常取 $10^{-6}\text{–}10^{-5}$ 防除零）：

$$
\sigma = \sqrt{\frac{1}{d} \sum_{i=1}^{d} (v_i - \mu)^2 + \varepsilon}
$$

3. **标准化**：

$$
\hat{v} = \frac{v - \mu}{\sigma}
$$

4. **可学习仿射变换**（缩放 $\gamma$ 与平移 $\beta$ 与输入同维）：

$$
\text{Output} = \gamma \cdot \hat{v} + \beta
$$

**残差连接与 Post-Norm 协同**

**残差连接**（Residual / Skip Connection）为层间开辟直通“捷径”，将子层输入与输出直接相加（图 3）：

<div align="center">
  <img src="./images/4-3-Add&amp;Norm.png" alt="Add&amp;Norm" width="800">
  <p><em>图 3. Add&amp;Norm</em></p>
</div>

$$
Output = Input + Layer(Input)
$$

[He et al., 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)（ResNet）推广了这一设计。

网络不再直接拟合理想映射 $H(x)$，而是学习残差 $F(x) = H(x) - x$：若某层无需变换，只需学得 $F(x) \approx 0$ 即可保留恒等映射，缓解深层退化并畅通梯度回传。

原始 Transformer 采用 **Post-Norm**（**子层 → 残差 → 归一化**），与后文主流 Pre-Norm 相对：

$$\text{output} = \text{LayerNorm}\big(x + \text{Sublayer}(x)\big)$$

残差连接保恒等通路、LayerNorm 抑分布漂移，二者协同支撑了 6 层（原论文）至 12 层（BERT-base）网络的稳定训练。

### 2.4 前馈网络(Feed Forward)与激活函数

<div align="center">
  <img src="./images/4-4-FeedForward.png" alt="FeedForward" width="800">
  <p><em>图 4. FeedForward</em></p>
</div>

原始 Transformer（[Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) Section 3.3）的位置前馈网络（Position-wise FFN）采用两层线性变换配 **ReLU** 激活（$512 \to 2048 \to \text{ReLU} \to 512$）：

$$
\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2
$$

| 参数 | 原始配置 | 说明 |
|---|---|---|
| **输入 / 输出维度** | $d_{\text{model}} = 512$ | 与模型主维度一致 |
| **中间层维度** | $d_{\text{ff}} = 2048$ | 扩展 **4 倍**后再压缩回主维度 |
| **激活函数** | ReLU | 仅应用于第一层线性变换之后 |

**提问：为什么选 ReLU？一个合格的激活函数需要什么基础特质？**

**答**：

1. **非线性**：多层线性复合仍是线性映射。由**通用近似定理**（[Cybenko, 1989](https://doi.org/10.1007/BF02551274) 针对连续 Sigmoidal 函数证明，[Hornik, 1991](https://doi.org/10.1016/0893-6080(91)90009-T) 推广至有界非常数函数，后续亦推广至 ReLU 等无界非多项式函数），非线性是前馈网络逼近任意连续函数的必要条件。
2. **几乎处处可微**：支持反向传播；ReLU 仅在 $x=0$ 不可微，实践中取次梯度（subgradient）即可。
3. **计算简单高效**：激活函数在训练推理中被调用数十亿次；相比含指数/除法的 Sigmoid/Tanh，ReLU 正区间导数恒为 1、负区间恒为 0，仅需比较与乘法，开销极低。

## 3 Transformer的现代变体及代表模型

当模型从 6 层、512 维扩至百亿乃至万亿参数，原始配方在**深层梯度传播、表征效率、位置外推与长上下文推理开销**上接连触顶——现代架构演进正是逐一破解这些瓶颈的过程（图 5）。

<div align="center">
  <img src="./images/4-5-models.png" alt="models" width="800">
  <p><em>图 5. models</em></p>
</div>

> **勘误说明**：图 5 原始表格存在三处已知勘误：GPT-2 与 GPT-3 实际采用**可学习绝对位置编码**（Learned Absolute），而非正弦编码（Sine，见图 16）；PaLM (540B) 实际采用**无偏置 LayerNorm**，而非 RMSNorm；Gopher (280B) 与 Chinchilla 实际采用 **GELU** 激活函数，而非 ReLU。

经过多轮探索，主流稠密模型（如 LLaMA、Qwen 2.5、Gemma 3、OLMo 2、Phi-4、Command A 等）整体向 LLaMA 风格趋同（如 2023 年起普遍转向 RoPE；开源标杆地位也正由 LLaMA 与 Qwen 系列共同塑造）。

### 3.1 归一化

<div align="center">
  <img src="./images/4-6-Per&amp;PostNorm.png" alt="Pre&amp;PostNorm" width="800">
  <p><em>图 6. Pre&amp;PostNorm</em></p>
</div>

**归一化位置：Post-LN 与 Pre-LN**

原始 Transformer 采用**后归一化（Post-LN，图 6 左）**，顺序为 **子层 → 残差 → 归一化**：

$$
X = \text{LayerNorm}(X + \text{Sublayer}(X))
$$

现代主流则将归一化前移至子层输入端，形成**预归一化（Pre-LN，图 6 右）**，顺序为 **归一化 → 子层 → 残差**：

$$
X = X + \text{Sublayer}(\text{LayerNorm}(X))
$$

<div align="center">
  <img src="./images/4-7-post&amp;perNormData.png" alt="Post&amp;PreNormData" width="800">
  <p><em>图 7. Post&amp;PreNormData</em></p>
</div>

Pre-LN 即便省去学习率预热（Warm-up），在翻译与 BERT 任务上的收敛表现也常媲美或优于精细预热的 Post-LN（图 7）：

- **[Nguyen & Salazar（2019）](https://aclanthology.org/2019.iwslt-1.17/)**：发现 Pre-LN 配合较小初始化即可稳定无预热训练，显著抑制梯度尖峰。
- **[Xiong et al.（2020）](https://proceedings.mlr.press/v119/xiong20b.html)**：从初始化梯度尺度证明 Post-LN 近输出层期望梯度过大导致失稳，而 Pre-LN 大幅降低对 Warm-up 的依赖。
- **[Liu et al.（2020）](https://aclanthology.org/2020.emnlp-main.463/)**：表明改进初始化同样可让 Post-LN 无预热训练，说明归一化位置并非唯一稳定因素。

<div align="center">
  <img src="./images/4-34-前后归一化的解释.png" alt="前后归一化的解释" width="800">
  <p><em>图 8. 前后归一化的解释</em></p>
</div>

信号传播上，Pre-LN 在残差主路径留出了不经归一化的恒等直通通道，使梯度可直接跨层回传（图 8）。但极深网络下二者各有边界：

- **Post-LN 梯度衰减**：[Takase et al.（2022）](https://arxiv.org/abs/2206.00330) 指出 Post-LN 的 LN 是梯度消失主因，并提出 **B2T 连接**（浅层 Post-LN 未必弱于 Pre-LN）。
- **Pre-LN 深层方差膨胀**：[Kedia et al.（2024）](https://proceedings.mlr.press/v235/kedia24a.html) 分析显示，其设定下 Pre-LN 反向梯度方差呈**双曲线增长**（Post-LN 为**指数衰减**），极深层仍需合理初始化与残差缩放；[The Curse of Depth in Large Language Models（2025）](https://arxiv.org/abs/2502.05795) 进一步指出残差流方差膨胀会削弱深层特征学习，催生了 **LayerNorm Scaling** 等改进。

**简化变体：RMSNorm**

现代模型普遍改用 **RMSNorm**，去掉减均值与偏置 $\beta$，仅按均方根（RMS）缩放：

$$
\text{RMSNorm}(v) = \gamma \frac{v}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} v_i^2 + \varepsilon}}
$$

<div align="center">
  <img src="./images/4-35-为什么要RMSNorn.png" alt="为什么要RMSNorm" width="800">
  <p><em>图 9. 为什么要RMSNorm</em></p>
</div>

<div align="center">
  <img src="./images/4-36-各种操作的计算强度.png" alt="各种操作的计算强度" width="800">
  <p><em>图 10. 各种操作的计算强度</em></p>
</div>

这一改动源于**算术强度**与系统协同设计（图 9、图 10）：在 BERT 编码器层中，LayerNorm、Softmax 等统计归一化仅占约 **0.17%** 浮点运算量，却因频繁访存最高占去约 **25.5%** 运行时间（小模型上占比更高）。

| 对比维度 | LayerNorm | RMSNorm |
|---|---|---|
| **核心操作** | 减均值中心化 + 除标准差 + 仿射缩放/平移 | 仅按**均方根（RMS）**缩放，**移除减均值与偏置 $\beta$** |
| **可学习参数** | 缩放 $\gamma$ + 偏置 $\beta$ | 仅缩放 $\gamma$ |
| **访存与加速** | 低算术强度，高访存开销 | 降低访存负载，原论文报告 **7%–64%** 加速 |
| **质量与代表** | 原始 Transformer、GPT-2/3 | 性能与 LN 基本相当；LLaMA、Chinchilla、T5、Gemma |

<div align="center">
  <img src="./images/4-8-RMSnorm_exp.png" alt="RMSnorm_exp" width="800">
  <p><em>图 11. RMSnorm_exp</em></p>
</div>

Zhang & Sennrich（2019）及后续吞吐消融（图 11）均印证了 RMSNorm“提速不降质”的收益；同一降访存原则也推动现代模型普遍移除线性层偏置项。

**归一化布局新趋势：Peri-LN 与重排后归一化**

| 布局方案 | 数学形式 | 残差主路径 | 代表模型与特点 |
|---|---|---|---|
| **Post-LN** | $\text{Norm}(x + \text{Sublayer}(x))$ | 经归一化缩放 | 原始 Transformer、BERT；依赖 Warm-up，深层易梯度衰减 |
| **Pre-LN** | $x + \text{Sublayer}(\text{Norm}(x))$ | **干净恒等直通** | GPT-2/3、LLaMA；训练稳定，但极深层存在方差膨胀 |
| **双重归一化（Peri-LN）** | $x + \text{Norm}(\text{Sublayer}(\text{Norm}(x)))$ | **干净恒等直通** | **Grok-1、Gemma 2**；子层前后均施加 RMSNorm，残差前完成 |
| **重排后归一化（Reordered）** | $x + \text{Norm}(\text{Sublayer}(x))$ | **干净恒等直通** | **OLMo 2**（配 **QK-Norm**）；仅在子层输出端、残差前归一化 |

具体工程实现上，三项关键进展值得关注：

- **Grok-1 与 Gemma 2（Peri-LN）**：**Grok-1** 的 64 个块均在子层前后施加 RMSNorm（`pre_attn_norm`、`post_attn_norm`、`pre_moe_norm`、`post_moe_norm`），**Gemma 2** 亦采用相同布局。
- **Peri-LN 理论实证**：[Kim et al.（2025）](https://proceedings.mlr.press/v267/kim25u.html) 系统分析了归一化位置对激活方差与梯度传播的影响，并在最高 **3.2B** 参数上验证了 Peri-LN 的稳定性优势。
- **OLMo 2（重排后归一化）**：仅在子层输出端、残差相加之前做 RMSNorm（$h = x + \text{RMSNorm}(\text{Sublayer}(x))$）并配 **QK-Norm**，既不同于 Peri-LN，也不同于归一化放在残差之后的经典 Post-LN。

> **核心结论**：Pre-LN、Peri-LN 与重排后归一化共同遵循 **“保持残差流的干净（Keep your residual stream clean）”** 原则——确保残差主路径成为无障碍恒等通道；且归一化位置与 QK-Norm 的搭配会直接影响长上下文扩展稳定性。

### 3.2 前馈网络

现代非门控 FFN 普遍移除原始公式中的偏置项 $b$，简化为纯矩阵乘法：

$$
\mathrm{FFN}(x) = \max(0, xW_1)W_2
$$

无偏置设计兼顾两点：一是同 RMSNorm 一样减少低算术强度的访存与额外算子开销；二是 PaLM 等大规模实证反复观察到去偏置能抑制梯度尖峰与发散（确切理论机理仍属开放问题）。

### 3.3 激活函数

<div align="center">
  <img src="./images/4-9-ReLU&amp;GeLU.png" alt="ReLU&amp;GeLU" width="800">
  <p><em>图 12. ReLU&amp;GeLU</em></p>
</div>

**非门控激活：ReLU 与 GeLU**

区别于 ReLU 在原点不可微的折点，**GeLU（高斯误差线性单元）**将输入乘以标准高斯累积分布函数 $\Phi(x)$ 实现原点平滑过渡（图 12）；因精确计算 $\text{erf}$ 开销偏高，工程中多用多项式近似：

$$ \text{GeLU}(x) = x \cdot \Phi(x) $$

$$ \Phi(x) = P(X \le x) = \frac{1}{2} \left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right] $$

**门控线性单元（GLU）及其主流变体**

<div align="center">
  <img src="./images/4-10-GLU.png" alt="GLU" width="800">
  <p><em>图 13. GLU</em></p>
</div>

**GLU** 引入两个独立投影矩阵 $W, V \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ 构成“内容 + 门控”双通道，经 Hadamard 积 $\odot$ 实现输入依赖的动态筛选（图 13）。

**GeGLU** 与 **SwiGLU** 将 Sigmoid 门控换为更平滑的现代激活（$W, V$ 均为独立可学习矩阵，顺序等价）；其中 $\text{Swish}(x) = x \cdot \sigma(\beta x)$（通常 $\beta=1$，$\sigma(x) = \frac{1}{1 + e^{-x}}$），仅需一次 Sigmoid，计算不比含 $\text{erf}$ 的 GeLU 更贵：

$$
\text{GLU}(x) = (xW) \odot \sigma(xV)
$$

$$
\text{GeGLU}(x) = \text{GELU}(xW) \odot (xV)
$$

$$
\text{SwiGLU}(x) = \text{Swish}(xW) \odot (xV)
$$

因 GLU 多出一组投影矩阵（3 矩阵 vs 2 矩阵），实践中通常将 $d_{\text{ff}}$ 缩至原 $4d_{\text{model}}$ 的 $2/3$（约 $\frac{8}{3}d_{\text{model}}$）以保持参数量与计算量持平：

| 激活变体 | 核心公式 | FFN 矩阵数与推荐 $d_{\text{ff}}$ | 代表模型与定位 |
|---|---|---|---|
| **ReLU** | $\max(0, x)$ | **2 个矩阵**，$4\,d_{\text{model}}$ | 原始 Transformer、T5 原版；最简经典基线 |
| **GeLU** | $x \cdot \Phi(x)$ | **2 个矩阵**，$4\,d_{\text{model}}$ | GPT-1/2/3、GPT-J、Falcon-2 11B；原点平滑过渡 |
| **GLU** | $(xW) \odot \sigma(xV)$ | **3 个矩阵**，$\approx \frac{8}{3}\,d_{\text{model}}$ | 门控基础形式，Sigmoid 动态筛选通道 |
| **GeGLU** | $\text{GELU}(xW) \odot (xV)$ | **3 个矩阵**，$\approx \frac{8}{3}\,d_{\text{model}}$ | **T5 v1.1、Gemma 2/3**；与 SwiGLU 效果并列最优 |
| **SwiGLU** | $\text{Swish}(xW) \odot (xV)$ | **3 个矩阵**，$\approx \frac{8}{3}\,d_{\text{model}}$ | **LLaMA、PaLM、OLMo**；现代主流默认选择 |

**串行层与并行层的选择**

GPT-J 与 PaLM 曾采用**并行化 Block** 追求算子融合与低延迟，但行业现已普遍回流**串行**设计：

| 对比维度 | 串行层（当前主流） | 并行层（早期探索） |
|---|---|---|
| **执行方式** | 先注意力、后 FFN，依次写入残差流 | 注意力与 FFN 独立处理同一输入后相加 |
| **表达能力** | FFN 可消费注意力加工后的表示，保留**“先路由、再变换”**复合能力 | FFN 无法直接消费注意力输出，损失部分复合表达力 |
| **工程效率与代表** | 软硬件优化已显著提升效率；**LLaMA 3、Qwen 2.5** 等全面回归 | 曾靠算子融合降延迟；**GPT-J、PaLM** 采用 |

**提问：门控单元有效吗？**

**答**：两项参数量与计算量严格对齐的系统消融给出了正面证据（图 14、图 15）：

<div align="center">
  <img src="./images/4-11-NoamShazeer.png" alt="NoamShazeer" width="800">
  <p><em>图 14. NoamShazeer</em></p>
</div>

<div align="center">
  <img src="./images/4-12-Narang_exp.png" alt="Narang_exp" width="800">
  <p><em>图 15. Narang_exp</em></p>
</div>

| FFN 变体 | Shazeer (2020) GLUE 均值 | Narang et al. (2021) 预训练 Loss（越低越好） | 相对 ReLU 基线 |
|---|---|---|---|
| **ReLU（基线）** | 83.80 | 1.838 | 基线 |
| **GLU** | 84.20 | 1.814 | 稳定优于基线 |
| **ReGLU** | **84.67** | 1.803 | GLUE 均值最高 |
| **LiGLU** | — | 1.798 | 预训练 Loss 更低 |
| **GeGLU** | 84.12 | 1.792 | Shazeer 预训练困惑度与 SwiGLU 并列最优，迁移稳健 |
| **SwiGLU** | 84.36 | **1.789** | 预训练 Loss 最低，综合表现稳健 |

- **[Shazeer（2020）](https://arxiv.org/abs/2002.05202)**：匹配算力下所有 GLU 变体 GLUE 均超越 ReLU，SwiGLU 与 GeGLU 预训练困惑度并列最优（论文亦提示结果存在方差，宜作实证参考）。
- **[Narang et al.（2021）](https://arxiv.org/abs/2102.11972)**：在 T5-base 上统一评估 40 余种改动，发现多数难以跨实现迁移，唯独 **SwiGLU 与 GeGLU** 跨预训练、微调与监督任务稳定胜出且无明显效率损失。

> **核心结论**：SwiGLU/GeGLU 是稳健默认选项，但**高性能模型并非必须使用 GLU**——**Nemotron-4 340B**（squared ReLU）与 **Falcon-2 11B**（非门控 4× MLP + GELU）同样表现强劲。

### 3.4 位置编码

<div align="center">
  <img src="./images/4-13-posEmbedding.png" alt="posEmbedding" width="800">
  <p><em>图 16. posEmbedding</em></p>
</div>

**从绝对位置编码到旋转位置编码（RoPE）**

绝对位置编码将位置向量在输入端与词嵌入相加（T5 等则用相对位置偏置），但长序列上的位置区分度与外推效果衰减明显（图 16）：

$$
\text{Final Embedding} = \text{Token Embedding} + \text{Positional Embedding}
$$

**RoPE** 由苏剑林（2021，《RoFormer》）提出，GPT-J 率先在大规模开源模型中采用，现已成为现代主流。它不在输入端加位置向量，而是在**每层注意力中直接对 $Q, K$ 施加与位置相关的正交旋转**，基准频率 $\theta$（RoPE base）可在长上下文扩展时显式调整。

**二维旋转性质与相对位置推导**

二维向量 $\boldsymbol{v}=(x, y)$ 视为复数 $z=x+iy$，逆时针旋转 $\theta$ 等价于左乘旋转矩阵 $R(\theta)$：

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

$R(\theta)$ 满足四条关键性质：

1. **正交性**：$R(\theta)^{-1} = R(\theta)^T = R(-\theta)$。
2. **行列式为 1**：只改变方向，不改变向量模长。
3. **周期性**：以 $2\pi$ 为周期，即 $R(\theta+2\pi k)=R(\theta)$。
4. **角度可加性**：$R(a)R(b)=R(a+b)$。

设整条序列的投影矩阵为 $Q, K \in \mathbb{R}^{L \times d_k}$、$V \in \mathbb{R}^{L \times d_v}$。为便于矩阵左乘推导，记位置 $m, n$ 的单个 token 列向量为 $q_m, k_n \in \mathbb{R}^{d_k \times 1}$，分别施加位置旋转：

$$
q_m'=R(m)\cdot q_m, \qquad k_n'=R(n)\cdot k_n
$$

利用正交性 $R(m)^T=R(-m)$ 与角度可加性 $R(a)R(b)=R(a+b)$，注意力点积化简为：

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

点积中仅出现相对位置差 $n-m$，自然将相对距离嵌入注意力分数。

**高维扩展与轻量变体 P-RoPE**

对偶数维度 $d$，RoPE 将向量拆成 $d/2$ 个二维子块，按频率 $\theta_i = 10000^{-2i/d}$（$i = 0, 1, \dots, \frac{d}{2}-1$）构造分块对角旋转矩阵——小索引高频旋转对近距敏感，大索引低频旋转捕捉长距依赖：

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

2026 年发布的 **Gemma 4** 进一步提出 **P-RoPE（Proportional RoPE）**：在全局层中仅对每个注意力头**前 25% 的维度**施加旋转（如 `head_dim=512` 时旋转前 **128 维**），余下 75% 保留为纯语义通道以减少位置信号干扰。

同时，Gemma 4 采用“双 RoPE”配置：滑动窗口层沿用标准 RoPE（$\theta=10,000$），全局注意力层使用 P-RoPE（$\theta=1,000,000$）。

| 对比维度 | 正余弦绝对编码 | RoPE（旋转位置编码） | P-RoPE（比例化 RoPE） |
|---|---|---|---|
| **注入方式** | 输入端与词嵌入相加 | 每层对 $Q, K$ 施加正交旋转 | 每层仅对 $Q, K$ **前 25% 维度**旋转 |
| **位置关系** | 显式绝对位置 | 注意力内积仅依赖**相对距离 $n - m$** | 相对距离 + 75% 纯语义维度 |
| **参数开销** | **0 额外参数** | **0 额外参数**，开销可忽略 | **0 额外参数**，旋转运算更轻 |
| **外推与代表** | 长序列外推衰减明显；原始 Transformer | 形式无界，超训需 PI/NTK/YaRN；LLaMA、Qwen | 全局层配高 base（$\theta = 10^6$）；**Gemma 4** |

> **注意**：RoPE 形式无界**不等于可无限外推**——超出训练长度后未见位置仍会引发 logits 分布漂移，需借助位置插值（PI）、NTK-aware 或 YaRN 等扩展方法。

### 3.5 注意力机制的变体

**KV Cache、MQA 与 GQA：突破解码访存瓶颈**

<div align="center">
  <img src="./images/4-14-KV_cache.png" alt="KV_cache" width="800">
  <p><em>图 17. KV_cache</em></p>
</div>

<div align="center">
  <img src="./images/4-15-MQA.png" alt="MQA" width="800">
  <p><em>图 18. MQA</em></p>
</div>

自回归生成逐 token 推进，为避免重复计算历史键值，系统将其缓存于显存中，即 **KV Cache**（图 17）——这是长序列推理的核心显存与带宽瓶颈。

为此，业界从每头独立 KV 的 **MHA** 演化出全局共享单组 KV 的 **MQA** 与分组共享的 **GQA**（图 18，如 **Qwen2.5-32B** 配置 40 个 Q 头与 8 个 KV 头，即 8 组 × 5 头）：

| 对比维度 | MHA（多头） | GQA（分组查询） | MQA（多查询） |
|---|---|---|---|
| **KV 头数** | $H_{kv} = H$（每头独立） | $1 < H_{kv} < H$（每组共享） | $H_{kv} = 1$（全局共享 1 组） |
| **KV Cache 规模** | 基准（100%） | 降至 **$H_{kv}/H$**（如 Qwen2.5-32B 为 **20%**） | 降至 **$1/H$**（极低显存） |
| **算术强度瓶颈项** | $N / D$ | $(N \cdot H_{kv}) / (H \cdot D)$ | $N / (H \cdot D)$ |
| **综合权衡** | 表达力强，解码受访存限制 | **质量近似 MHA、吞吐逼近 MQA**（主流） | 吞吐最高，表达力略低于 MHA |

GQA 不仅省显存，更直接缓解解码期的**算术强度（Arithmetic Intensity）瓶颈**。每步生成均需读取全部历史 KV，算术强度大致比例于：

$$
\frac{1}{N/D + 1/B}
$$

其中 $N$ 为序列长度、$D$ 为模型维度、$B$ 为批大小。**$N/D$ 项**是长序列或小模型访存受限的根源；多查询头共享 KV 后，该项按组内头数 $H/H_{kv}$ 缩减（如表所示），用多个查询头“摊薄”单次访存，在几乎不损质量下逼近 MQA 吞吐。

**稀疏、滑动窗口与混合交替注意力**

<div align="center">
  <img src="./images/4-16-sparse&amp;structuredAttention.png" alt="sparse&amp;structuredAttention" width="800">
  <p><em>图 19. sparse&amp;structuredAttention</em></p>
</div>

<div align="center">
  <img src="./images/4-17-slidingWindowsAttention.png" alt="slidingWindowsAttention" width="800">
  <p><em>图 20. slidingWindowsAttention</em></p>
</div>

早期稀疏探索包括 OpenAI（2019）的局部窗口 + 对角跨块连接（GPT-3 采纳类似思路，图 19）以及有效感受野等于“窗口宽度 × 层数”的**滑动窗口注意力**。2024–2025 年间，**“局部 + 全局交替”**取代单一滑窗成为超长上下文主流（图 20）：

| 代表模型 | 局部层机制 | 全局层机制 | 交替比例与设计要点 |
|---|---|---|---|
| **Cohere Command R7B / A** | 滑动窗口（4,096）+ RoPE | 全局 **NoPE**（无位置编码） | **3:1** 交替；Command R7B 支持 **128K**、Command A 支持 **256K** |
| **LLaMA 4（iRoPE）** | 分块局部注意力 + RoPE | 全局 **NoPE** | **3:1** 交替；局部控算力、全局支持激进外推 |
| **Gemma 4** | 滑动窗口 + 标准 RoPE | 全局注意力 + **P-RoPE** | **5:1 / 4:1** 交替；采用**双 RoPE**（**不归入 NoPE 模式**） |
| **OLMo 3** | 滑动窗口（4,096） | 标准全注意力 | **3:1** 交替（每 4 层前 3 局部 + 后 1 全局） |
| **Qwen 3.5** | **Gated DeltaNet**（线性注意力） | 标准全局注意力 | 约 **3:1** 交替；融合 Mamba2 门控衰减与 Delta 规则 |

**MLA：DeepSeek 的多头潜在注意力机制**

<div align="center">
  <img src="./images/4-18-MLA.png" alt="MLA" width="800">
  <p><em>图 21. MLA</em></p>
</div>

<div align="center">
  <img src="./images/4-19-compareAttentions.png" alt="compareAttentions" width="800">
  <p><em>图 22. compareAttentions</em></p>
</div>

MHA 每层每 token 需缓存 $2d$ 个元素（跨 $N$ 层共 $O(N \cdot d)$），而 MQA/GQA 表达力弱于 MHA（图 22）。**MLA** 将所有头的 $K, V$ **联合**下投影到低维潜在空间（$r \ll d$），计算时再上投影：

$$
c^{KV} = x\,W^{DKV} \in \mathbb{R}^{L\times r}, \qquad
K = c^{KV}W^{UK} \in \mathbb{R}^{L\times (h\cdot d_h)}, \qquad
V = c^{KV}W^{UV} \in \mathbb{R}^{L\times (h\cdot d_h)}
$$

其极致省存且无额外解压开销依赖三项设计：

- **低秩联合缓存**：单 token $h_t$ 跨 $N$ 层缓存从 $O(N \cdot d)$ 降至联合潜在向量 $c_t^{KV}$ 的 $O(N \cdot r)$，生成时一次性算好缓存。
- **解耦 RoPE 分支**：保留不进入 latent 的独立位置分支 $k^R = \mathrm{RoPE}(xW^{KR})$，避免 RoPE 破坏矩阵吸收。
- **矩阵吸收（Matrix Absorption）**：推理时将 $W^{UK}$ 吸收进 $W^Q$（或 $W^{UQ}$）、$W^{UV}$ 吸收进 $W^O$，解码**无需还原完整 $K, V$**。每 token 每层仅存 $c^{KV}$（$r$ 维）与 $k^R$（$d_h^R$ 维，见图 21），使 DeepSeek-V2 相比 DeepSeek 67B 的 KV 缓存削减 **93.3%**。

<div align="center">
  <img src="./images/4-20-MLA_exp.png" alt="MLA_exp" width="800">
  <p><em>图 23. MLA_exp</em></p>
</div>

DeepSeek-V2 凭 MLA 以远低于 MHA 的缓存取得了更优基准表现（图 23），后续 Kimi K2 等模型亦采纳了该设计。

**DSA（DeepSeek Sparse Attention）动态稀疏注意力**

<div align="center">
  <img src="./images/4-21-DSA_exp.png" alt="DSA_exp" width="800">
  <p><em>图 24. DSA_exp</em></p>
</div>

<div align="center">
  <img src="./images/4-22-DSA.png" alt="DSA" width="800">
  <p><em>图 25. DSA</em></p>
</div>

DeepSeek-V3.2-Exp 在 V3.1 MLA 之上引入可插拔（轻量继续训练即可迁移）的细粒度动态稀疏机制 **DSA**，实现“API prices cut by 50%+”（图 24）。它采用**先筛选后计算**双组件（图 25）：

1. **Lightning Indexer（闪电索引器）**：轻量模块（V3.2 中 64 个查询头共享单个键向量、ReLU 激活），以 **FP8** 快速扫描历史 token 计算重要性代理分。
2. **细粒度 Top-k 选择**：为每个 Query 动态挑出专属 Top-k（通常 **$k=2048$**，与长度 $L$ 无关），将**主注意力（Core Attention）**复杂度从 $O(L^2)$ 降至 **$O(L \cdot k)$**（索引器本身虽仍为 $O(L^2)$，但因 FP8/ReLU/轻量头而常数极小）。

**DeepSeek V4 的 CSA 与 HCA 混合注意力**

<div align="center">
  <img src="./images/4-32-Deepseekv4的评测和资源占用.png" alt="Deepseekv4的评测和资源占用" width="800">
  <p><em>图 26. Deepseekv4的评测和资源占用</em></p>
</div>

约 **1.6T** 参数的 DeepSeek-V4-Pro 效果追平顶尖闭源模型，而 KV Cache 与单 token 算力大幅低于 V3.2（图 26）。除 MoE 外，核心在于基于 MQA 基底的 **CSA / HCA 交替分工**（并辅以滑窗保局部细节）：

**一、CSA（Compressed Sparse Attention）：先压缩，后稀疏选择**

<div align="center">
  <img src="./images/4-33-CSA的结构.png" alt="CSA的结构" width="800">
  <p><em>图 27. CSA的结构</em></p>
</div>

1. **KV 缓存压缩**：由可学习 **Token-Level Compressor** 以步长 $m=4$ 对重叠局部窗口（宽 $> m$ 防硬切分断裂）加权融合为块级 Shared-KV MQA 条目，使缓存条目降至 **$1/m$**，同时保留一小段未压缩滑动窗口 KV 强化局部依赖。
2. **DSA 稀疏选择**：用**闪电索引器**筛选 Top-k 压缩块执行核心注意力，将单步主注意力计算量从 $O(L)$ 降至 **$O(k)$**（V4 Flash **$k=512$**，Pro **$k=1024$**）。

**二、HCA（Heavily Compressed Attention）：重度压缩全局背景**

<div align="center">
  <img src="./images/4-33-HCA的结构.png" alt="HCA的结构" width="800">
  <p><em>图 28. HCA的结构</em></p>
</div>

HCA 只压缩、不做稀疏选择：以远大于 CSA 的压缩率 $m$ 极度缩短序列后直接执行**密集注意力**，以极低且可控的计算代价维持十万级 token 的完整全局背景（图 28）。

| 注意力演进机制 | 核心压缩 / 稀疏机制 | 缓存与核心注意力复杂度 | 代表模型与核心效果 |
|---|---|---|---|
| **MLA** | 低秩联合压缩 $c^{KV}$ + 解耦 RoPE + 矩阵吸收 | 单 token 跨 $N$ 层缓存降至 $O(N \cdot r)$ | DeepSeek-V2、Kimi K2；KV 缓存削减 **93.3%** |
| **DSA** | FP8 闪电索引器 + 细粒度 Top-k（$k=2048$） | 主注意力 $O(L^2) \to O(L \cdot k)$ | DeepSeek-V3.2-Exp；API 降价 **50%+**，可插拔 |
| **CSA** | 重叠块压缩（$m=4$）+ 滑窗 + Top-k 稀疏选择 | 缓存条目降至 **$1/m$**；单步 $O(k)$ | DeepSeek-V4（Flash $k=512$ / Pro $k=1024$）；精细检索 |
| **HCA** | 极高压缩率 $m$ + 超短序列密集注意力 | 极低可控全局密集开销 | DeepSeek-V4（与 CSA 交替）；十万级全局背景 |

> **核心结论**：现代注意力演进始终围绕两条主线——**压缩 KV Cache 提算术强度**（GQA/MQA、MLA、块压缩）与**破全连接 $O(L^2)$ 瓶颈**（局部+全局交替、DSA/CSA 动态稀疏、HCA 全局压缩）。

## 4 超参数考量与设计原则

选定核心组件后，决定模型性价比的下一步是**维度容量分配与正则配比**——如何设定 $d_{\text{ff}}$、头维、宽深比、词表规模与权重衰减，才能把算力花在刀刃上。

### 4.1 前馈神经网络

非门控 FFN 惯例取 4 倍扩展，而 GLU 变体因多一组投影矩阵，通常缩至原 4 倍的 $2/3$（约 **2.67 倍**）以保持参数量与计算量持平：

$$
d_{ff} = 4d_{model}
$$

$$
d_{ff} = (8/3) d_{model}
$$

<div align="center">
  <img src="./images/4-23-d_ff&amp;d_model.png" alt="d_ff&amp;d_model" width="800">
  <p><em>图 29. d_ff&amp;d_model</em></p>
</div>

| 配置类型 | $d_{\text{ff}} / d_{\text{model}}$ 比例 | 代表模型与工程备注 |
|---|---|---|
| **非门控标准基线** | **4×** | 原始 Transformer、GPT-3、Falcon-2 11B |
| **GLU 主流基线** | **$\frac{8}{3} \approx 2.67\times$**（2.5–2.86×） | LLaMA-1（7B/65B 约 **2.69×**，按 256 倍数取整）、DeepSeek 67B、Qwen 14B、Yi 34B、T5 v1.1（**2.5×**） |
| **GLU 偏宽配置** | **3.5× – 4×** | Mistral 7B 与 LLaMA-2 70B（**3.5×**）；Gemma 2 9B（**4×** GeGLU）；PaLM（**4×** SwiGLU，`d_model=18,432`、`d_ff=73,728`） |
| **极端宽 FFN** | **8× – 64×** | Gemma 2 27B（**8×**，GeGLU）；T5-11B（**64×**，ReLU，`1,024→65,536`，牺牲表达换单层并行） |

<div align="center">
  <img src="./images/4-24-FeedFowardRatio.png" alt="FeedForwardRatio" width="800">
  <p><em>图 30. FeedForwardRatio</em></p>
</div>

Kaplan 等人在 [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) 中证实（图 30），$d_{\text{ff}}/d_{\text{model}}$ 在 **1–10** 的宽阔区间内损失均接近最优。

但极端加宽 FFN 会以表达力为代价造成算力次优分配——改进版 **T5 v1.1** 放弃 T5-11B 的 64 倍、回归 2.5 倍 GeGLU 后反而取得了更优性能（图 29）。

### 4.2 注意力头和模型维度的比例

主流模型多采用“固定单头维度、按需增减头数”的扩展方式，遵循注意力内部总维度与主维度约 **1:1** 的经验共识，即 $(\text{NumHeads} \cdot \text{HeadDim}) / \text{ModelDim} \approx 1$（图 31）：

- **主流约 1:1**：GPT-3 与 LLaMA 2 恰好为 **1**；PaLM（48 头 × 256 维 = 12,288）略低于模型维度 18,432。
- **偏高与极端例外**：LaMDA 为 **2**；T5-11B（128 头 × 128 维 / 1,024 = **16**）属极端例外。

<div align="center">
  <img src="./images/4-25-NumHeadRatio.png" alt="NumHeadRatio" width="800">
  <p><em>图 31. NumHeadRatio</em></p>
</div>

[Bhojanapalli et al.（2020）](https://proceedings.mlr.press/v119/bhojanapalli20a.html) 曾指出单头维度过小可能诱发低秩瓶颈，但实践中 1:1 配置并未显现明显限制（图 32）。

<div align="center">
  <img src="./images/4-26-Parameters.png" alt="Parameters" width="800">
  <p><em>图 32. Parameters</em></p>
</div>

### 4.3 模型的宽深比

<div align="center">
  <img src="./images/4-27-wide&amp;deep.png" alt="wide&amp;deep" width="800">
  <p><em>图 33. wide&amp;deep</em></p>
</div>

常见经验法则是**每层约 128 个隐藏维**（广泛见于 GPT-3 与 LLaMA 系列，图 33）。Kaplan 等人对 50M、274M 与 1.5B 的消融显示损失最低点均落在宽深比 **30–100** 的平缓区间内（图 34）。

<div align="center">
  <img src="./images/4-28-wide&amp;deep_exp.png" alt="wide&amp;deep_exp" width="800">
  <p><em>图 34. wide&amp;deep_exp</em></p>
</div>

但 [Tay et al.（2021）](https://arxiv.org/abs/2109.10686) 发现：预训练损失主要受参数量主导，而下游 **SuperGLUE** 迁移对形态高度敏感；加深度往往比单纯加宽 FFN 更省算力，由此提出 **DeepNarrow** 策略。

**系统并行策略对宽深比的约束**

| 对比维度 | 更深（Deep） | 更宽（Wide） |
|---|---|---|
| **主流并行方式** | **流水线并行（Pipeline Parallelism）**（跨层切分） | **张量并行（Tensor Parallelism）**（矩阵内切分） |
| **网络带宽依赖** | 对网络带宽与延迟的要求略低 | 高度依赖多 GPU 间高速互联网络 |
| **主要系统瓶颈** | 引入流水线**“气泡”**与复杂调度难题 | 跨卡高频通信限制扩展范围 |

主流大模型将宽深比稳定在**几十到一百左右**，正是表达力、计算效率与分布式并行复杂度的三方折中。

### 4.4 词汇表大小

早期单语模型词表多集中在 **3 万–5 万**（GPT-2 为 50,257、GPT-3 同量级、Llama 2 为 32,000），但 [Takase et al.（2025）](https://aclanthology.org/2025.findings-acl.57/) 指出这更多是历史惯性。

随着多语言与多样化符号需求普及，现代模型（如 GPT-4 约 **10 万**、Cohere Command 更大）已迈向 **10 万–20 万+**，两项互补研究支撑了词表扩容：

- **[Tao et al.（2024）](https://arxiv.org/abs/2407.13623)**（NeurIPS 2024）：基于 33M–3B 模型建立词表缩放定律，指出最优词表随算力与规模增长，预测 Llama2-70B 最优词表**至少 216K**（约实际 32K 的 **7 倍**）；词表从 32K 扩至 43K，同算力（$2.3\times 10^{21}$ FLOPs）下 ARC-Challenge 准确率从 **29.1** 升至 **32.0**。
- **[Takase et al.（2025）](https://aclanthology.org/2025.findings-acl.57/)**（ACL 2025 Findings）：受控实验表明更大词表持续提质，甚至在持续训练中切换更大合适词表也优于沿用旧词表。

**提问：多语言词表是否有助于提升单一语言性能？**

**答**：高度取决于语言资源层级——多语言大词表的核心价值在于帮低资源语言消除“分词税”，而非提升高资源单语质量：

| 语言类型 | 多语言大词表影响 | 工程取舍建议 |
|---|---|---|
| **高资源语言（英、中）** | 难获质量增益，易受**“多语言诅咒”**拖累 | 单语目标使用小词表即可 |
| **低资源与非拉丁文字** | 消除最高 **15 倍**的**“分词税”** | 大词表可降 API 成本、减时延、扩上下文 |

- **“多语言诅咒”**：[Chang et al.（2024）](https://aclanthology.org/2024.emnlp-main.236/)（EMNLP 2024 Outstanding Paper）在超 250 种语言上预训练上万模型证实，高资源语言在多语言预训练下一致变差，大数据量下混入多语言甚至同时损害高低资源语言。
- **“分词税”与工程实践**：[Petrov et al.（2023）](https://dl.acm.org/doi/abs/10.5555/3666122.3667730)（NeurIPS 2023）显示同义文本跨语言 token 长度可差**高达 15 倍**；例如日语文本上 OpenAI 分词器产生的 token 数约为 Cohere 多语言分词器的 **1.67 倍**（后者少约 40%）；Cohere Labs 的 [Tiny Aya](https://proceedings.colm.cc/paper_files/paper/2026/file/dd3c889922df2112a5b1769e3c19e28e-Paper-Conference.pdf)（3.35B、70 种语言）即以 **script-aware tokenizer** 重点优化弱势文字压缩率。

### 4.5 dropout和其他的正则化方法

<div align="center">
  <img src="./images/4-29-dropoutRatio.png" alt="dropoutRatio" width="800">
  <p><em>图 35. dropoutRatio</em></p>
</div>

大模型预训练多仅遍历数据**单轮**（甚至不足一轮），传统过拟合罕见，因此前沿模型普遍将激活 dropout 设为 **0**（图 35，靠海量数据、梯度裁剪与归一化提供隐式正则），却持续保留**权重衰减（Weight Decay）**。

<div align="center">
  <img src="./images/4-30-Andriushhenko_exp.png" alt="Andriushchenko_exp" width="800">
  <p><em>图 36. Andriushchenko_exp</em></p>
</div>

**权重衰减的真实角色：优化器动力学而非防过拟合**

单轮预训练下训练与验证损失几乎重合，权重衰减并非缩小泛化差距，而是压低**最终训练损失**。[D’Angelo、Andriushchenko 等人（2024）](https://arxiv.org/abs/2310.04415) 的 GPT-2 实验揭示了两阶段机制（图 36）：

- **前期高学习率阶段**：通过约束参数范数调节**有效学习率（Effective Learning Rate）**，虽因放大梯度噪声方差使前期进展偏慢，却加速了优化偏差的消除。
- **后期余弦冷却阶段**：学习率衰减后噪声影响消退，前期优势转化为隐性加速，最终收敛至更低损失。

## 5 模型的稳定性

即便架构组件与超参数配比均已就位，超大规模长程训练仍常被突发的数值爆炸打断——核心隐患集中于含指数与除法运算的**输出层与注意力层 Softmax**。

<div align="center">
  <img src="./images/4-31-OLMo2_exp.png" alt="OLMo2_exp" width="800">
  <p><em>图 37. OLMo2_exp</em></p>
</div>

如图 37（OLMo 2）所示，蓝色曲线虽损失看似平滑，但伴随偶发尖峰与梯度 L2 范数剧烈爆炸，随时可能崩溃；稳定化干预旨在将其转为橙色曲线——梯度范数始终平稳居低。

针对两处高危 Softmax（输出层词表 logits 爆炸、注意力层 $QK^T$ 点积饱和），业界发展出三种代表手段。

### 5.1 z-loss 技术：解决输出层的 Softmax

**z-loss** 源于 Google 的 Mesh-TensorFlow 代码库并在 ST-MoE 与 PaLM 中推广，通过惩罚输出层 Softmax 归一化因子 $Z = \sum_{i=1}^{V} \exp(z_i)$ 迫使 $Z \approx 1$（即 $\log Z \approx 0$）：

$$
\mathcal{L}_{\text{z-loss}} = \lambda \cdot \log^2 Z
$$

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cross-entropy}} + \lambda \cdot \log^2 Z
$$

其中 $z_i$ 为未归一化 logits，$\lambda$ 为正则权重（PaLM 取 **$10^{-4}$**）。后续工作沿用或改良了这一思路：

- **OLMo 2**：沿用 PaLM 风格 z-loss，权重取 $\lambda = 10^{-5}$。
- **Baichuan 2**：采用变体 **max-z loss**，令 $z = \max_i z_i$ 并约束 $\lambda \cdot \mathbb{E}[z^2]$（权重 $2\times 10^{-4}$）。

### 5.2 解决注意力层的softmax

标准自注意力流程为：

$$
\begin{aligned}
Q &= W_q(x), \qquad K = W_k(x), \qquad \text{logits} = \frac{QK^T}{\sqrt{d_k}} \\
\text{Attention}(Q, K, V) &= \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right)V
\end{aligned}
$$

主流方案 **QK-Norm** 在 $Q, K$ 投影后、点积前直接归一化，从源头锁住进入 Softmax 的 logits 尺度：

$$
Q = \text{Norm}(W_q(x)), \qquad K = \text{Norm}(W_k(x)), \qquad \text{logits} = \frac{QK^T}{\sqrt{d_k}}
$$

Dehghani 等人在 ViT-22B 中原始设计即是对 $Q, K$ 施加 LayerNorm 再点积（而非在注意力分数后加 Norm）；后续 OLMo 2、Gemma 3 工程化为 RMSNorm，几乎无损性能却大幅提升稳定性。

> **注意**：**QK-Norm 在推理阶段必须保留**——它包含已学习的缩放参数，移除会破坏模型对激活尺度的适配。

### 5.3 第三个方法：对输入softmax的logits进行软截断

**软截断（Soft-clipping / logit-capping）**在点积后、Softmax 前用 $\tanh$ 将无界 logits 平滑压缩至 $(-cap, +cap)$：

- **标准缩放点积**（范围 $(-\infty, +\infty)$）：

$$
\text{logits} = \frac{Q \cdot K^T}{\sqrt{d_k}}
$$

- **软截断**（范围 $(-cap, +cap)$）：

$$
\text{logitsClipped} = \text{cap} \cdot \tanh\left(\frac{\text{logits}}{\text{cap}}\right)
$$

**Gemma 2** 是代表实践者（注意力层 **$cap = 50$**、输出层 **$cap = 30$**）；注意 **OLMo 2** 的稳定主线是 QK-Norm 加 z-loss 而非软截断，软截断目前普及度仍不及 QK-Norm。

| 稳定化技术 | 作用位置 | 核心机制 | 代表模型与工程备注 |
|---|---|---|---|
| **z-loss / max-z loss** | 输出层 Softmax | 惩罚 $\lambda \log^2 Z$ 或 $\lambda \mathbb{E}[(\max_i z_i)^2]$，约束 $Z \approx 1$ | PaLM（$10^{-4}$）、OLMo 2（$10^{-5}$）、Baichuan 2（max-z，$2\times 10^{-4}$） |
| **QK-Norm** | 注意力点积前 | 对 $Q, K$ 投影施加 LayerNorm / RMSNorm | ViT-22B、OLMo 2、Gemma 3；**推理期必须保留** |
| **软截断（Soft-clipping）** | 点积后 / 输出层 Softmax 前 | $\text{cap} \cdot \tanh(\text{logits} / \text{cap})$ 压缩至 $(-cap, +cap)$ | **Gemma 2**（注意力 $50$，输出层 $30$）；普及度不及 QK-Norm |

**实验对比：QK-Norm 与软截断的权衡**

NVIDIA 团队（Rybakov et al., 2024）训练 **0.2T tokens**（困惑度 95% CI $\pm 0.1$）给出了精细受控对比：

| 稳定性配置 | 困惑度（95% CI $\pm 0.1$） | 稳定学习率上限（发散点） |
|---|---|---|
| **bf16 基线** | 11.19 | **6e-3**（8e-3 发散） |
| **单独 Soft Cap** | 11.24（差 0.05，误差内无统计显著差异） | **40e-3**（60e-3 发散） |
| **单独 QK-Norm** | **10.84**（最优） | **40e-3**（60e-3 发散） |
| **QK-Norm + Soft Cap（`QK_norm_cap`）** | 11.00 | **60e-3**（80e-3 发散，较二者再提 **1.5 倍**） |

可见，单独软截断无损困惑度且显著抬升学习率上限，单独 QK-Norm 困惑度最优，而二者联用可将稳定学习率进一步拓展至 **60e-3**。

## 6 总结与测试题

### 6.1 课程总结

回望本章主线，现代 LLM 对 2017 年原始 Transformer 的改造是一条清晰的“架构—配比—稳定”闭环：

1. **核心组件演进**：以 **Pre-LN / Peri-LN / 重排后归一化 + RMSNorm** 守住干净残差流与访存效率；以 **无偏置 FFN + SwiGLU/GeGLU + 串行 Block** 强化表征能力；以 **RoPE / P-RoPE** 将相对位置嵌入注意力内积；以 **GQA / 局部+全局交替 / MLA / DSA·CSA·HCA** 攻克 KV Cache 与 $O(L^2)$ 瓶颈。
2. **维度与正则配比**：遵循 $d_{\text{ff}} \approx 4\times$（非 GLU）或 $\frac{8}{3}\times$（GLU）、头总维 $\approx d_{\text{model}}$、宽深比数十至百、词表随规模与多语言扩容、预训练去 Dropout 而保留权重衰减优化动力学的经验法则。
3. **大规模训练稳定**：以 **z-loss / max-z loss、QK-Norm 与 Soft-clipping** 锁住输出层与注意力层 Softmax 数值边界，共同构成了今天主流大模型的标准配方（图 38）。

<div align="center">
  <img src="./images/4-5-models.png" alt="models" width="800">
  <p><em>图 38. 各类模型架构对比（同图 5）</em></p>
</div>

### 6.2 测试题

1. 提问：为什么需要位置编码？

2. 提问：为什么要多头而不是单头？

3. 提问：为什么要除 $\sqrt{d_k}$？

4. 提问：门控单元有效吗？

5. 提问：多语言词表是否有助于提升单一语言性能？

## 参考资料

- [Attention Is All You Need — Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)
- [Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned — Voita et al., 2019](https://aclanthology.org/P19-1580/)
- [What Does BERT Look At? An Analysis of BERT's Attention — Clark et al., 2019](https://aclanthology.org/W19-4828/)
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
