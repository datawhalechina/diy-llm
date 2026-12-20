# 第 5 章 混合专家模型

自 2017 年《Attention Is All You Need》提出以来，Transformer 逐渐成为现代大语言模型的核心机制。但随着参数规模与上下文窗口持续扩展，原始 Transformer 架构在计算复杂度、显存开销和模型容量上的瓶颈日益突出。为此，近年研究主要围绕两条路线展开：

- **扩展上下文处理能力**：在有限资源下高效处理更长序列。代表工作包括：[FlashAttention 优化 Attention Kernel 提升 GPU 利用率、PagedAttention 改进 KV Cache 内存管理](https://datawhalechina.github.io/diy-llm/chapter6/chapter6_%E7%AC%AC%E5%85%AD%E7%AB%A0GPU%E5%92%8CGPU%E7%9B%B8%E5%85%B3%E7%9A%84%E4%BC%98%E5%8C%96.html)、MLA压缩 Key-Value 表示降低缓存开销以及 Hybrid Attention 兼顾计算效率与建模能力。其共同目标是降低长上下文带来的计算与存储代价，同时缓解性能退化。
- **扩展模型容量**。稀疏混合专家模型（Mixture of Experts，MoE）为每个 token 选择少量专家。在专家大小和激活数量固定时，增加专家总数可以扩大模型容量，而每个 token 的专家计算量基本不变。

这两条路线可以用两个问题来区分。注意力机制决定一个 token 能从哪些位置读取信息，MoE 路由器则决定由哪些前馈网络处理这个 token。我们先看长上下文中的注意力计算，再动手实现两种路由方式，并把 MoE 接入一个小型语言模型。

## 1 本章学习目标

读完本章之后，应该能回答这些问题：

- 混合注意力和稀疏注意力分别减少了哪些计算？它们还需要保存哪些历史信息？
- 给定同一张路由得分表，词元选择和专家选择的分配结果有什么不同？
- 增加专家数量时，为什么每个 token 的计算量可以基本不变？负载不均和跨设备通信又会带来哪些开销？

## 2 Attention的改进方法

<div align="center">
  <img src="./images/5-1-注意力处理时间与上下文长度.png" alt="Attention处理时间与上下文长度的关系" width="800">
  <p><em>图 1. Attention处理时间与上下文长度的关系</em></p>
</div>

随着处理的上下文长度增加，标准Attention 机制面临多重瓶颈：

- 对长度为 $n$、隐藏维度为 $d$ 的序列，标准全注意力计算所有位置对的代价为 $O(n^2d)$。朴素实现还会为每个头保存 $n \times n$ 的分数矩阵。[FlashAttention](https://arxiv.org/abs/2205.14135) 可以分块计算，避免在显存中存放完整矩阵。自回归解码时，每层保存的 KV Cache 则随已处理的序列长度线性增长。
- 即使上下文能放进显存，模型也可能难以从大量干扰信息中找回远处的细节。超出训练长度后，位置编码的外推效果也会影响表现。

为缓解上述问题，研究者们从注意力机制本身出发，提出了多种结构变体与高效近似方法。

### 2.1 Hybrid Attention

以一个注意力头为例，设查询、键和值的维度均为 $d_h$，则该头的输出为

$$
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_h}}\right)V .
$$

计算 $QK^\top$ 和对 $V$ 加权求和，各需 $O(n^2d_h)$ 次运算。所有头的维度之和为 $d$，所以**核心注意力**的计算量为 $O(n^2d)$。若前馈层宽度与 $d$ 成正比，计入线性投影和前馈网络后，整层的计算量为 $O(n^2d+nd^2)$。

[线性注意力](https://arxiv.org/abs/2006.16236)可以把历史信息累积到一个固定大小的状态中。下面以不带归一化的因果点积为例，$q_t,k_t,v_t$ 均为列向量，初始状态 $S_0=0$。

$$
S_t=S_{t-1}+k_t v_t^\top,\qquad
o_t=S_t^\top q_t=\sum_{i=1}^{t} v_i(k_i^\top q_t).
$$

最右侧的求和揭示了递推的作用。处理新 token 时，可以先更新 $S_t$，再用 $q_t$ 读取它，无需重新遍历全部历史。这里省略了 Softmax，因此结果与标准 Softmax 注意力一般不同。

每个头的状态是 $d_h \times d_h$ 的矩阵，单步更新和读取均需 $O(d_h^2)$ 次运算。处理整段序列时，所有头合计为 $O(ndd_h)$，对序列长度 $n$ 呈线性增长。解码时，这部分状态占用的空间与历史长度无关。

既然线性注意力机制在推理效率上优势明显，为什么部分的 LLM 仍然以标准 Attention 为主呢？主要原因有两点：

- **训练效率**。标准注意力有成熟的并行实现。线性注意力也可以分块并行，实际吞吐量取决于序列长度、头维度和硬件实现。
- **信息检索**。标准注意力能够直接访问可见位置的键和值。线性注意力把历史压缩进固定大小的状态，当许多相似的键对应不同的值时，检索具体细节会更困难。

简而言之，标准 Attention 表达能力强，线性注意力机制推理效率高。一个自然的想法是——能否将两者结合，在保持足够语义理解能力的同时大幅提升推理效率？事实上，已有研究沿着这个方向展开了探索，即 Hybrid Attention：在模型的部分层使用标准 Attention 以保留全局精确交互能力，在其余层使用线性注意力机制以降低整体计算和显存开销。

---

**开源模型中的混合注意力机制**

**1.Nemotron 3 Super**

混合架构可以在不同层使用不同的序列建模方法。下面两个例子分别用状态空间模型和线性注意力来处理长序列。

<div align="center">
  <img src="./images/5-2-混合注意力模型架构.png" alt="Nemotron 3 Super (120B-A12B)" width="800">
  <p><em>图 2. Nemotron 3 Super (120B-A12B)</em></p>
</div>

[Nemotron 3 Super](https://arxiv.org/abs/2604.12374) 将 Mamba-2 状态空间层与自注意力层穿插使用。Mamba-2 递推更新状态，自注意力层则保留对上下文中各个可见位置的直接访问。

**2.KDA**

Kimi Linear 使用的 Kimi Delta Attention（KDA）在线性注意力的递推中引入了逐维衰减。

<div align="center">
  <img src="./images/5-3-KDA架构.png" alt="KDA" width="800">
  <p><em>图 3. KDA</em></p>
</div>

对应的原理表示为：

$$S_t=(I-\beta_t k_t k_t^\top)\operatorname{Diag}(\alpha_t)S_{t-1}+\beta_t k_t v_t^\top,\qquad o_t=S_t^\top q_t.$$

<div align="center">
  <img src="./images/5-4-KDA公式原理.png" alt="KDA的公式原理可视化" width="800">
  <p><em>图 4. KDA的公式原理可视化</em></p>
</div>

在 Gated DeltaNet 中，同一头的状态各行共享一个衰减系数。KDA 把这个标量换成向量 $\alpha_t$，通过对角矩阵分别控制各行保留多少历史信息。$\beta_t$ 控制本次写入的更新幅度。

[Kimi Linear 的消融实验](https://arxiv.org/abs/2510.26692)中，每 3 层 KDA 搭配 1 层全注意力（MLA）取得了较好的平衡。由于仍有全注意力层，混合模型的 KV Cache 依然会随上下文变长而增长。

---

### 2.2 DeepSeek Sparse Attention

[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) 的稀疏注意力（DSA）把计算分成两步。轻量级索引器先为每个查询筛选候选位置，主注意力再在这些位置上计算注意力权重。

<div align="center">
  <img src="./images/5-5-DeepSeek稀疏注意力.png" alt="DSA" width="800">
  <p><em>图 5. DSA</em></p>
</div>

对于位置 $t$ 的查询，索引器给每个可见位置 $j\le t$ 打分。把得分最高的至多 $k$ 个位置记为 $\mathcal C_t$。以单头为例，主注意力计算为

$$
\mathcal C_t=\operatorname{TopKIndices}_{j\le t}(s_{t,j},\min(k,t)),\qquad
o_t^\top=\operatorname{softmax}\left(\frac{q_t^\top K_{\mathcal C_t}^\top}{\sqrt{d_h}}\right)V_{\mathcal C_t}.
$$

这里 $K_{\mathcal C_t}$ 和 $V_{\mathcal C_t}$ 按行存放候选位置的键和值。固定头数和维度时，整段序列的**主注意力**计算从 $O(n^2)$ 降到 $O(nk)$。索引器仍要给所有可见位置对打分，这部分复杂度为 $O(n^2)$，但每对位置的计算成本低得多。

DeepSeek-V3.2 在已有模型上分两个阶段引入 DSA。

1. **稠密预热**。冻结主模型，保留全注意力。对每个查询，将各注意力头的权重相加并归一化，得到教师分布 $p_t$。索引器将自己的打分归一化为分布，用下式训练。

   $$
   \mathcal L_I(t)=D_{\mathrm{KL}}\bigl(p_t\,\|\,\operatorname{softmax}(s_{t,1:t})\bigr).
   $$

2. **稀疏训练**。启用 Top‑K 筛选，只在候选集合 $\mathcal C_t$ 上对齐主注意力和索引器的分布。此时两者都更新，但优化信号分开。主模型使用语言建模损失，索引器使用对齐损失。索引器的输入从主模型的计算图中分离，对齐损失的梯度不会传回主模型。

除了对 Attention 模块进行优化之外，近年来研究者也开始关注 Transformer 中另一核心组件——FFN的改进。相比于 Attention 负责建模 token 之间的交互关系，FFN主要承担特征变换和知识存储的作用，其参数量通常占据 Transformer 的较大比例。

近年来，越来越多的大语言模型采用了 MoE 架构，通过将原本的稠密 MLP 替换为稀疏激活的专家网络，在保持计算成本基本不变的情况下显著扩大模型参数规模。接下来，我们将分析 MoE 的基本原理、核心组成以及其在一些 LLM 中的应用。

## 3 MoE原理分析

MoE是一种稀疏激活架构，其基本思想是将 Transformer 中原本的单一FFN 替换为多个并行的专家网络（Experts），并引入一个路由器来决定每个输入 token 应该由哪些专家进行处理。在一次前向传播过程中，每个 token 通常只会激活少量专家（如 Top-1 或 Top-2），其余专家保持不参与计算。因此，虽然整个模型拥有庞大的参数规模，但每次计算仅激活其中一小部分参数，从而实现了模型容量大、计算开销相对较低的特点。

> **值得注意的是**——多数研究表明，MoE架构在参数规模较大、数据和计算资源充足时优势最为明显；在小规模或资源受限的环境下，其表现可能不如对应的稠密（Dense）模型，具体效果还取决于任务类型、数据量以及实现细节。

**概念直观理解：**

`MoE模型`就像一个拥有大量书籍的图书馆（专家集合）,当一个读者（输入数据）来访时，他并不需要翻遍所有书架，而是根据自己感兴趣的主题由图书管理员（路由机制）指引，只去相关书架寻找书籍区域（稀疏激活）。这样一来，读者仍然可以访问图书馆中所有书籍的知识（模型的巨大参数容量），同时查找过程却快速高效。

---

### 3.1 路由机制与负载均衡

把一个批次中的 $N$ 个有效 token 排成矩阵 $X$，每行对应一个 token。路由器为它们和 $E$ 个专家计算一张 $N\times E$ 的得分表。下面两个例子都先沿专家维度做 Softmax，再进行选择。

$$
P=\operatorname{softmax}_{\text{专家}}(X W_g+b),\qquad
y_t=\sum_{e\in\mathcal T_t}P_{t,e}\,E_e(x_t).
$$

其中，$E_e$ 是第 $e$ 个专家，$\mathcal T_t$ 是实际处理位置 $t$ 的专家集合。两个例子都直接使用选中位置的原始概率作为权重，选中权重之和可能小于 1。也有实现会对入选权重重新归一化。

- **词元选择（Token Choice，TC）**沿每一行选出得分最高的 $k$ 个专家。每个 token 发出 $k$ 次请求，各专家收到的请求数可以不同。
- **[专家选择（Expert Choice，EC）](https://arxiv.org/abs/2202.09368)** 沿每一列选出得分最高的 $k$ 个 token。每个专家的名额相同，一个 token 可能被多个专家选中，也可能一次都没被选中。

<div align="center">
  <img src="./images/5-6-词元选择路由.png" alt="词元选择模式" width="800">
  <p><em>图 6. 词元选择模式</em></p>
</div>

图 6 中，输入 $x$ 被分配给专家 2 和专家 $n-1$，两个输出分别乘以门控权重后相加。下面先定义专家网络，再把同一专家收到的 token 放在一起计算。

**简易MoE的 $Top-k$ 词元选择模式实现步骤**

第一步：定义专家网络

<details>
<summary>展开查看专家前馈网络代码（18 行）</summary>

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ffn = nn.Sequential(
            # 维度升高
            nn.Linear(dim, dim * 4),
            # 非线性激活，提高表达能力
            nn.ReLU(),
            # 还原到初始维度
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        return self.ffn(x)  # 前向传播
```

</details>

每个专家都用两层线性变换和一个 ReLU 处理输入。各专家的网络结构相同，参数彼此独立。

第二步：定义TC MoE网络

<details>
<summary>展开查看词元选择路由代码（26 行）</summary>

```python
class TC_MoE(nn.Module):
    def __init__(self, dim, num_experts, k):
        super().__init__()
        # 设置专家数量
        self.num_experts = num_experts
        # 设置每个token选用的专家数量
        self.k = k
        # 路由器：将输入映射到专家特征空间
        self.router = nn.Linear(dim, num_experts)
        # 创建专家模块列表（每个专家是独立的）
        self.experts = nn.ModuleList([Expert(dim) for _ in range(num_experts)])

    def forward(self, x):
        # x 的每一行是一个有效 token，gate_scores 的每一列对应一个专家。
        gate_scores = F.softmax(self.router(x), dim=-1)
        topk_scores, topk_idx = gate_scores.topk(self.k, dim=-1)  # [N, k]

        # 每行对应一个 token，只计算实际分配给专家的输入。
        out = torch.zeros_like(x)
        for e_id, expert in enumerate(self.experts):
            rows, slots = torch.where(topk_idx == e_id)
            if rows.numel() == 0:
                continue
            weights = topk_scores[rows, slots].unsqueeze(1)
            out.index_add_(0, rows, expert(x[rows]) * weights)
        return out
```

</details>

[运行示例 Top-K TC](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter5/Top-K%20TC.py) 使用 10 个专家，令 `k=2`，输入两句话。

> “MoE是很强大的机制！”和“专家混合模型非常高效。”

两句话分别占 27 和 33 个 UTF‑8 字节，补齐后形状为 `[2, 33]`。排除 6 个填充位置后，共有 60 个有效 token。每个 token 选择 2 个专家，所以**各专家的负载之和为 120**。随机初始化会改变每个专家的具体负载，但不会改变这个总数。

<div align="center">
  <img src="./images/5-7-专家选择路由.png" alt="专家选择模式" width="800">
  <p><em>图 7. 专家选择模式</em></p>
</div>

图 7 中，两位专家各选了 4 个 token，其中“We”和“Like”同时被选中，“In”和“The”都未被选中。把得分表转置后，仍然可以用 `topk` 沿最后一维完成选择。

**简易MoE的 $Top-k$ 专家选择模式实现步骤**

第一步：定义专家网络

<details>
<summary>展开查看专家选择示例中的前馈网络代码（14 行）</summary>

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim*4),
            nn.ReLU(),
            nn.Linear(dim*4, dim)
        )
    def forward(self, x):
        return self.ffn(x)
```

</details>

第二步：定义EC MoE网络

<details>
<summary>展开查看专家选择路由代码（24 行）</summary>

```python
class EC_MoE(nn.Module):
    def __init__(self, dim, num_experts, k):
        super().__init__()
        # 专家的总数量
        self.num_experts = num_experts
        # 每个专家最多选多少个token
        self.k = k
        # 用于给每个token输出E个专家得分的路由器
        self.router = nn.Linear(dim, num_experts)
        self.experts = nn.ModuleList([Expert(dim) for _ in range(num_experts)])

    def forward(self, x):
        # 按专家维度归一化，再转置为 [E, N]。
        gate_scores = F.softmax(self.router(x), dim=-1)
        scores_T = gate_scores.transpose(0, 1)
        topk_scores, topk_idx = scores_T.topk(min(self.k, x.size(0)), dim=-1)

        # 每行对应一个专家，直接取出选中的 token 和可反传的权重。
        out = torch.zeros_like(x)
        for e_id, expert in enumerate(self.experts):
            rows = topk_idx[e_id]
            weights = topk_scores[e_id].unsqueeze(1)
            out.index_add_(0, rows, expert(x[rows]) * weights)
        return out
```

</details>

[运行示例 Top-K EC](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter5/Top-K%20EC.py) 使用相同的两句话和 10 个专家。这里 `k=2` 表示每个专家选 2 个 token，所以**各专家的负载之和为 20**。即使所有专家挑中的位置都不重复，也至少有 40 个有效位置没有被选中。

**怎样公平比较 TC 和 EC？**

两段代码的 `k` 含义不同。若要让 EC 在这个例子中也分配 120 次，每个专家就要选 $120/10=12$ 个位置。即使总计算量接近，两者的分配方式仍有差别。

- TC 固定了每个 token 请求的专家数，热门专家可能过载。设置容量上限后，一些请求可能被拒绝。
- EC 固定了每个专家的处理量，无法保证覆盖所有 token。在带残差连接的 Transformer 中，未选中的位置仍会沿残差路径传递。整段序列一起做 EC 时，后面的 token 可能改变前面位置的入选结果，因此不能直接用于严格因果的自回归解码。

下表列出了一些缓解负载不均或减少路由偏差影响的方法。

| 策略名 | 核心思路 | 说明 |
| ------ | -------- | ----------- |
| [辅助负载均衡损失](https://arxiv.org/abs/2101.03961) | 结合各专家收到的 token 比例和平均路由概率计算辅助损失 | Switch Transformer 用它鼓励路由器分散负载。 |
| [专家容量与溢出处理](https://arxiv.org/abs/2101.03961) | 限制每个专家接收的分配次数，溢出时跳过该分支或改派其他专家 | 容量限制约束了最大负载，无法保证其他专家都能分到足够的 token。 |
| [无辅助损失的负载均衡](https://arxiv.org/abs/2408.15664) | 根据近期负载调整各专家的路由偏置，降低过载专家的入选概率 | 偏置用于选择专家，聚合输出时仍使用原始亲和分数计算权重。 |
| [改善路由器、相似度保持路由](https://arxiv.org/abs/2506.14038) | 设计路由器，使相似语义的token → 相似分配专家、在专家间分布均匀；减少重复路由和专家负载偏移 | 提升收敛速度和负载均衡效果。|
| [改进专家结构、路由机制](https://arxiv.org/abs/2511.10971) | 通过改变专家参数化例如用正交基、basis或用更稳定、可解释的路由评分而非简单linear logits，提升路由稳定性以及专家利用率 | 最新工作不仅减轻传统路由不稳定和专家闲置，还自然实现更均匀专家负载。 |
| [共享专家与路由专家](https://arxiv.org/abs/2401.06066) | 每个 token 都经过共享专家，再由路由专家处理有差异的特征 | 共享专家有助于减少知识冗余，路由专家之间仍可能负载不均。 |

在一些相关的MoE研究中，复杂智能路由器（如Top‑K可学习路由）并非绝对必要，还存在`哈希（Hash）路由`等非学习式方法：

- **Hash 原理**。用固定的哈希函数将 token 映射到专家，可以省去训练路由器的开销。若高频 token 集中到少数专家，负载仍可能不均。
- **Hash的局限**：尽管Hash路由在语义灵活性和精细化专家分工上通常不如可学习路由，但在若干基准测试和工程场景中，仍能展现出相当的竞争力。

<div align="center">
  <img src="./images/5-8-局部敏感哈希路由.png" alt="哈希路由" width="800">
  <p><em>图 8. 哈希路由</em></p>
</div>

以局部敏感哈希（LSH）为例，相近的向量有更大的概率落入同一桶。一种做法是沿随机方向 $a_i$ 投影，加入偏移 $b_i$ 后，按桶宽 $\epsilon$ 量化。

$$
h_i(x) = \left\lfloor \frac{a_i^\top x + b_i}{\epsilon} \right\rfloor
$$

$i$ 表示投影方向的编号，整数 $h_i(x)$ 才是该方向上的桶编号。桶宽 $\epsilon$ 决定量化步长，不能直接限制桶里有多少 token。

下面的示例采用另一种做法。对每次随机投影只保留正负号，把这些比特组成整数，再对专家数取余。投影向量固定，但输入嵌入更新后，路由结果仍可能改变。

> 这里用哈希直接选择专家。[LSH-MoE 论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/61674667d642ae52f6bb281bea90ee29-Paper-Conference.pdf) 则用 LSH 聚类和压缩待传输的激活值，以减少专家并行中的通信量。

**基于LSH路由机制的简易MoE实现**：

<details>
<summary>展开查看 LSH 路由完整可运行代码（106 行）</summary>

```python
import torch
import torch.nn as nn
# 简单字符级 tokenizer
class CharTokenizer:
    def __init__(self):
        self.vocab = {}
        self.inv_vocab = {}
    def build_vocab(self, texts):
        chars = set("".join(texts))
        self.vocab = {c:i for i,c in enumerate(sorted(chars))}
        self.inv_vocab = {i:c for c,i in self.vocab.items()}
    def encode(self, text):
        return [self.vocab[c] for c in text]
    def decode(self, ids):
        return "".join([self.inv_vocab[i] for i in ids])

# Expert FFN
class Expert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim*4),
            nn.ReLU(),
            nn.Linear(dim*4, dim)
        )
    def forward(self, x):
        return self.ffn(x)

# LSH Router
class LSHRouter(nn.Module):
    def __init__(self, d_model, num_experts, n_hashes=8):
        super().__init__()
        self.num_experts = num_experts
        self.n_hashes = n_hashes
        self.register_buffer(
            "random_vectors",
            torch.randn(n_hashes, d_model)
        )
    def forward(self, x):
        projections = x @ self.random_vectors.T
        signs = (projections > 0).long()
        hashes = signs @ (1 << torch.arange(self.n_hashes, device=x.device))
        expert_ids = hashes % self.num_experts
        return hashes, expert_ids

# LSH-MoE
class LSH_MoE_Text(nn.Module):
    def __init__(self, dim, num_experts, n_hashes=8, vocab_size=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)  # embedding 层
        self.dim = dim
        self.num_experts = num_experts
        self.router = LSHRouter(dim, num_experts, n_hashes)
        self.experts = nn.ModuleList([Expert(dim) for _ in range(num_experts)])

    def forward(self, token_lists, verbose=True):
        """
        token_lists: list of LongTensor，每条tensor是一条文本token ID
        """
        lengths = [t.size(0) for t in token_lists]
        total_tokens = sum(lengths)
        x_flat = torch.cat(token_lists, dim=0)  # [total_tokens]
        x_flat = self.embedding(x_flat)         # [total_tokens, D]

        hashes, expert_ids = self.router(x_flat)
        out_flat = torch.zeros_like(x_flat)

        expert_load = torch.zeros(self.num_experts, dtype=torch.long, device=x_flat.device)
        for e_id, expert in enumerate(self.experts):
            rows = torch.where(expert_ids == e_id)[0]
            expert_load[e_id] = rows.numel()
            if rows.numel() > 0:
                out_flat[rows] = expert(x_flat[rows])

        # 拆回原句子
        outputs = []
        start = 0
        for l in lengths:
            outputs.append(out_flat[start:start+l])
            start += l
        if verbose:
            print("\n========== LSH-MoE Token 哈希映射 ==========")
            start = 0
            for idx, l in enumerate(lengths):
                for j in range(l):
                    token_idx = start + j
                    print(f"Sentence {idx}, Char {j}: Hash={hashes[token_idx].item()} -> Expert {expert_ids[token_idx].item()}")
                start += l
            print("\n========== LSH-MoE 专家负载统计 ==========")
            for e in range(self.num_experts):
                print(f"Expert {e}: {expert_load[e].item()} tokens")
            print("------------------------------------------------\n")

        return outputs

# 测试
if __name__ == "__main__":
    sentences = ["你好世界", "今天天气很好"]
    tokenizer = CharTokenizer()
    tokenizer.build_vocab(sentences)
    token_lists = [torch.tensor(tokenizer.encode(s), dtype=torch.long) for s in sentences]
    dim, num_experts = 16, 5    # 每个 token 的 embedding 维度，专家数量
    moe_text = LSH_MoE_Text(dim=dim, num_experts=num_experts, vocab_size=len(tokenizer.vocab))
    outputs = moe_text(token_lists)
    for i, out in enumerate(outputs):
        print(f"Sentence {i} 输出shape: {out.shape}")
```

</details>

示例按字符切分“你好世界”和“今天天气很好”。10 个字符各分配给 1 个专家，5 个专家的负载之和为 10。两句话的输出形状分别是 `[4, 16]` 和 `[6, 16]`。

**MoE路由机制对比**

| 路由方式 | 核心思路 | 是否可学习 | 优点 | 缺点 | 典型用途 |
|---------|----------|------------|-------|--------|-----------|
| **词元选择（TC）** | 每个 token 选专家 | 是 | 可控制每个 token 请求的专家数 | 可能出现专家过载 | Switch Transformer、DeepSeekMoE |
| **专家选择（EC）** | 每个专家选 token | 是 | 可控制每个专家的负载 | 部分位置可能未被选中 | Expert Choice |
| **哈希路由** | 按 token ID 或向量的哈希值选择专家 | 哈希函数固定 | 无需训练选取专家的函数 | 负载取决于哈希映射和输入分布 | [Hash Layers](https://arxiv.org/abs/2106.04426) |

尽管MoE结构早在较早时期就已提出，但其在大规模语言模型中的广泛应用主要发生在2021年之后（如Switch Transformer、GLaM等工作）。近年来，模型（如DeepSeek-R1）进一步展示了MoE在高性能推理任务中的潜力，但其核心挑战仍主要体现在训练稳定性与优化效率方面：

- **在模型浅层阶段**，token表示处于快速演化过程中，输入分布呈现出显著的非平稳性（即语义结构尚未稳定形成）。这使得基于表示学习的路由器面临高噪声输入，从而导致专家分配决策具有较高方差，并增加了训练收敛难度。
- **MoE中常见的负载不均衡问题**，会导致不同专家接收到的训练样本数量显著不均，进而使部分专家得到充分训练，而另一部分专家由于缺乏激活而处于欠训练状态，甚至出现“死亡专家”现象。

**Top‑K 路由怎样训练？** `topk` 返回得分和索引。离散索引本身不可导，但选中的得分参与加权求和，梯度可以沿权重传回路由器。若先把得分转成 Python 数值再重建张量，这条梯度路径就断了。另一个容易忽略的细节是，若对 Top‑1 唯一入选的分数再做一次 Softmax，权重会恒为 1，主任务损失也就无法通过这个权重训练路由器。

---

### 3.2 MoE变体

在混合专家模型MoE里，每个专家就像一位“老师”，负责处理输入的一部分（token）。然而在实际训练中，有两个常见问题会阻碍专家真正形成“专业领域”：

1. **知识混合**：分配给某个专家的token可能多样化即涵盖多种不同类型的知识。就像一位老师被要求同时教数学、历史和美术，他很难在自己的课堂上把每门课都讲得透彻。
2. **知识重复**：不同专家处理的token可能存在重叠的知识需求。结果就像几位老师都在准备相同的教材，每个人都在重复劳动，无法凸显各自的“专业特长”，也导致专家之间缺乏明确的“专业分工”。

下面比较两种改进 MoE 的思路。DeepSpeed-MoE 关注参数效率和跨设备通信，Switch Transformer 则通过简化路由来扩展模型规模。

1. **[DeepSpeed-MoE](https://arxiv.org/abs/2201.05596)**

- **参数效率**。PR-MoE 让固定的 MLP 与按路由选出的专家一起处理输入，在浅层使用较少的专家，深层使用较多的专家。
- **蒸馏压缩加速推理**。MoS 用较浅的学生模型学习教师模型，前期加入蒸馏损失，后期只优化语言建模损失。论文报告的最高 3.7 倍压缩是 PR-MoE 和 MoS 相对常规 MoE 的合计效果。
- **并行与通信**。
    - 根据各层的专家数量，组合使用专家并行、专家切片、数据并行和张量切片。
    - 分层 All-to-All 先在节点内交换数据，再在节点之间交换。设共有 $p$ 块 GPU，每个节点有 $G$ 块 GPU，论文中的通信跳数从 $O(p)$ 降到 $O(G+p/G)$。这种做法会增加总传输量，在通信延迟占主导的小批次中更有优势。

2. **[Switch Transformer](https://arxiv.org/abs/2101.03961)** 用 Top‑1 路由降低每个 token 的专家计算和通信开销，并在训练时加入辅助损失来鼓励负载均衡。

- **路由器计算**：路由器对token的表示 $x$ 计算logits，通常对logits做softmax可以得到每个专家的概率分布 $p_i(x)$ 。
- **实际路由决策**。令 $i^*=\arg\max_i p_i(x)$。当专家还有容量时，MoE 分支输出 $p_{i^*}(x)E_{i^*}(x)$。这个概率既影响前向输出，也为路由器提供梯度。
- **超容量处理**：若某专家被指派的token超过其容量，超出部分**不会执行该专家的FFN**即被“丢弃”，这些token仅通过残差传递到下一层；**因此超额token不会为该专家产生梯度**。
- **训练稳定性**。路由器内部使用 FP32 计算，再将结果转回低精度参与通信。论文还采用了更小的参数初始化尺度。

后续的 [ST-MoE](https://arxiv.org/abs/2202.08906) 引入了 **router z-loss**。设 $z_{t,e}$ 是路由器对位置 $t$ 和专家 $e$ 输出的 logit，这项损失约束每个位置的对数归一化因子，帮助稳定低精度训练。

$$
\mathcal L_z=\frac{1}{N}\sum_{t=1}^{N}\left(\log\sum_{e=1}^{E}\exp(z_{t,e})\right)^2.
$$

<div align="center">
  <img src="./images/5-9-混合专家模型变体.png" alt="Switch Transformer" width="800">
  <p><em>图 9. Switch Transformer</em></p>
</div>

图 9 中，自注意力先把可见位置的信息汇入每个 token 的隐藏状态，随后路由器根据这个状态选择前馈网络。这样，同一个词出现在不同语境中时，就有可能被分配给不同的专家。在因果语言模型里，“可见位置”只包括当前位置及其之前的位置。

---

### 3.3 混合专家与稠密模型

比较稠密模型和 MoE 时，要区分**总参数量**与**每个 token 激活的参数量**。固定专家宽度和 Top‑K 中的 $k$，增加专家数主要增加权重存储开销。若把专家分布到多块 GPU 上，系统还需要把 token 发往相应设备，再把结果传回。路由开销、通信和负载不均都会影响实际速度。

<div align="center">
  <img src="./images/5-10-混合专家与稠密模型.png" alt="混合专家 vs 稠密模型" width="800">
  <p><em>图 10. 混合专家 vs 稠密模型</em></p>
</div>
图 10 中，上排的横轴为训练 token 数，下排为实际训练时间。在这组实验中，MoE 达到相同的 HellaSwag 分数约需稠密模型三分之一的训练 token 和一半的时间。计算量的节省并不会等比例转化为实际加速。

在MoE研究中，常见两条实践路径：

- **稠密→稀疏升级**：把已训练好的稠密模型upcycling为MoE，以复用先前的训练成果与权重；
- **从零训练MoE**：从随机或专门初始化开始训练MoE，使专家与路由器从头共同演化。

实证结果显示，这两条路径在不同设置下表现差异显著。比如：

- [OLMoE](https://arxiv.org/abs/2409.02060) 的实验中，从零训练的 MoE 在约 600B 个 token 后开始超过由稠密模型改造的 MoE。作者估算，追平时花费的算力约为原稠密模型训练预算的 25%。
- [Sparse Upcycling](https://arxiv.org/abs/2212.05055) 的部分实验中，改造模型的优势可持续到原稠密模型训练预算的约 120%。两项研究的模型架构、路由方式和训练设置都不同，单凭这组对比无法把差距归因于某一个因素。

实践中，如果已有训练好的稠密模型而追加训练预算有限，可以先评估复用权重的收益。若有足够的训练预算，也值得比较从零训练的路线。

## 4 MoE的应用

MoE并不是仅用于**Transformer**的技术，而是一种可广泛嵌入各种神经网络结构的通用“条件计算框架”。它的核心思想是让不同专家处理不同类型的数据或子任务，因此在Transformer之外也被大量应用：

- 在**CNN**中作为动态卷积提升视觉建模的多样性；
- 在**语音识别**中让不同专家专注于不同音素或噪声条件；
- 在**推荐系统**解决多任务排序问题；
- 在**强化学习** 中分解为多策略、多技能专家；
- 在**多模态模型**中实现跨模态专家协作。

正因MoE的结构独立性与分工能力，它成为大模型扩展参数规模、提升表示能力和降低计算成本的重要基础模块。接下来介绍的是MoE在LLM的应用。

---

### 4.1 MoE与LLM

在LLM中，MoE通常通过引入一个路由器以及将Transformer中的单个前馈网络板块替换或扩展为由多个独立专家组成的稀疏子网络。每个token在前向与反向传播中仅激活少量专家，使模型能够在不显著增加每次计算量的前提下大幅提升参数容量与表示能力。

### 4.2 简易MoE+LLM实现

**第一步：构建字节级分词器**

下面的代码可以按顺序运行。分词器先将字符串转成 UTF‑8 字节序列，再在两端加上序列开始和结束标记。

<details>
<summary>展开查看字节级分词器代码（30 行）</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ByteTokenizer:
    def __init__(self):
        self.vocab_size = 259
        self.bos = 256 # 序列开始，告诉LLM一个独立的文本片段或输入样本从这里开始。
        self.eos = 257 # 序列结束，告诉LLM一个文本片段到这里结束。
        self.pad = 258 # 填充，在模型训练或推理时，通常需要将多条长短不一的文本组成一个批次。
        # <pad>会被添加到较短序列的末尾使批次中所有序列长度一致，便于高效的矩阵运算。

    def encode(self, text, add_bos=True, add_eos=True):
        ids = list(text.encode("utf-8", errors="surrogatepass"))
        if add_bos:
            ids = [self.bos] + ids
        if add_eos:
            ids = ids + [self.eos]
        return ids

    def batch_encode(self, texts, pad_to=None):
        encs = [self.encode(t) for t in texts]
        lengths = torch.tensor([len(x) for x in encs])
        longest = max(map(len, encs))
        maxlen = longest if pad_to is None else pad_to
        if maxlen < longest:
            raise ValueError("pad_to 不能小于批次中最长的编码长度")
        arr = [x + [self.pad] * (maxlen - len(x)) for x in encs]
        return torch.tensor(arr), lengths
```

</details>

词表包括 256 个字节值，以及 `<bos>`、`<eos>`、`<pad>` 三个特殊标记，共 259 项。英文字母 `A` 占 1 个 UTF‑8 字节，汉字“中”占 3 个。加上首尾标记后，两条序列的有效长度分别为 3 和 5。

<details>
<summary>展开查看批量编码与填充掩码示例（6 行）</summary>

```python
tokenizer = ByteTokenizer()
token_ids, lengths = tokenizer.batch_encode(["A", "中"])
mask = token_ids != tokenizer.pad
print(token_ids.shape)  # torch.Size([2, 5])
print(lengths.tolist())  # [3, 5]
print(mask[0].tolist())  # [True, True, True, False, False]
```

</details>

`batch_encode` 在短序列右侧补齐 `<pad>`，并返回填充前的长度。后续注意力层用 `mask` 屏蔽填充位置，MoE 层也用它排除填充，避免浪费专家容量。

**第二步：构建自注意力层**

预测下一个 token 时，位置 $t$ 如果能看到 $t+1$，就会提前读到答案。这里用下三角因果掩码限制可见范围，再与填充掩码合并。

<details>
<summary>展开查看因果自注意力代码（40 行）</summary>

```python
class SimpleSelfAttention(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()
        # 检查模型的隐藏层维度d_model能否被头数量nhead整除
        assert d_model % nhead == 0
        self.nhead = nhead           # 多头注意力机制的头数量
        self.d_k = d_model // nhead  # 每一个头分配到的维度
        # 投影层将输入x投影到Q、K、V三个张量，总输出维度为3 * d_model。
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)
    def forward(self, x, mask=None):
        B, T, D = x.shape # 输入张量的信息
        # 线性投影 Q, K, V
        qkv = self.qkv(x)  # 对输入[B, T, D]进行投影，得到形状为[B, T, 3*D]的融合张量
        q, k, v = qkv.chunk(3, dim=-1) # 沿最后一个维度均切分成Q, K, V，形状均为[B, T, D]

        # 多头拆分借助view()，Q, K, V改变[B, T, D]->[B, T, nhead, d_k]
        # transpose转置，Q, K, V改变[B, T, nhead, d_k]->[B, nhead, T, d_k]
        q = q.view(B, T, self.nhead, self.d_k).transpose(1, 2) # 先拆分再转置
        k = k.view(B, T, self.nhead, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.nhead, self.d_k).transpose(1, 2)

        # 计算Q和K的内积相似度，形状为[B, nhead, T, T]
        # 除以 √d_k 尺度缩放防止内积结果过大，导致归一化处理以后梯度消失
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 位置 t 只能看到自己和过去的非填充位置。
        allowed = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        if mask is not None:
            allowed = allowed & mask[:, None, None, :].bool()
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        # 兼容完全被屏蔽的行，避免对全为负无穷的行做 Softmax。
        attn = F.softmax(scores, dim=-1).masked_fill(~allowed, 0.0)
        # 注意力加权，权重attn乘以Value，得到加权求和的输出[B, nhead, T, d_k]。
        out = torch.matmul(attn, v)

        # 先转置恢复 [B, T, nhead, d_k]，
        # 然后用contiguous().view() 将所有头的输出拼接回原始的D维度[B, T, D]。
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out(out)
```

</details>

**第三步：构建MoE层**

`d_model` 是每个 token 的特征维度，`d_ff` 是专家内部的隐藏维度。将 $B$ 条补齐到长度 $T$ 的序列展平后，最多有 $B T$ 个位置。记有效 token 数为 $N$、专家数为 $E$，每个 token 请求 $k$ 个专家。

<details>
<summary>展开查看支持 Top‑1 和 Top‑2 的 MoE 层代码（69 行）</summary>

```python
class MoELayer(nn.Module):
    def __init__(self, d_model, d_ff, n_experts=4, k=1, capacity_factor=1.25, noisy_gating=True):
        super().__init__()
        assert k in (1, 2) and k <= n_experts
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.k = k
        self.capacity_factor = capacity_factor
        self.noisy_gating = noisy_gating

        # 门控网络：负责计算每个token与n_experts个专家的匹配得分（Logits）。
        self.w_gating = nn.Linear(d_model, n_experts, bias=False)
        if noisy_gating:
            # 噪声网络：引入噪声有助于在训练时平均分配token到不同的专家，缓解负载不均衡问题。
            self.w_noise = nn.Linear(d_model, n_experts, bias=False)

        # 专家网络，每个专家是一个独立的FFN
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(), # 使用GELU激活函数
                nn.Linear(d_ff, d_model)
            ) for _ in range(n_experts)
        ])

    def _noisy_logits(self, x):
        """
            x: 有效 token 的输入向量，形状为 [N, D]。
            返回每个 token 对各专家的 logits，形状为 [N, E]。
        """
        logits = self.w_gating(x)

        # 在训练模式且开启noisy_gating时引入随机噪声
        if self.noisy_gating and self.training:
            # 使用sigmoid将w_noise的输出映射到[0, 1]，作为噪声的标准差
            noise_std = torch.sigmoid(self.w_noise(x))

            # 加上正态分布噪声这增强了随机性，有助于训练时的负载均衡
            logits = logits + torch.randn_like(logits) * noise_std
        return logits

    def forward(self, x, mask=None):
        B, T, D = x.shape
        # 只对有效 token 路由，保留它们在原始批次中的位置。
        x_flat = x.reshape(B * T, D)
        if mask is None:
            valid = torch.arange(B * T, device=x.device)
        else:
            valid = torch.where(mask.reshape(-1).bool())[0]
        N = valid.numel()
        logits = self._noisy_logits(x_flat[valid])
        scores = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = scores.topk(self.k, dim=-1)  # [N, k]

        # 训练时共有 N * k 次分配，推理时保留全部选中的分支。
        capacity = math.ceil(self.capacity_factor * N * self.k / self.n_experts)
        out_flat = torch.zeros_like(x_flat)
        for e, expert in enumerate(self.experts):
            rows, slots = torch.where(topk_idx == e)
            if self.training:
                rows, slots = rows[:capacity], slots[:capacity]
            if rows.numel() == 0:
                continue
            idx = valid[rows]
            # 直接索引概率张量，保留从损失到门控网络的梯度。
            weights = topk_vals[rows, slots].unsqueeze(1)
            out_flat.index_add_(0, idx, expert(x_flat[idx]) * weights)
        return out_flat.view(B, T, D)
```

</details>

这个实现用两种方法缓解训练时的负载不均。

1. 噪声门控

   - 原理：在路由器的logits中引入由数据依赖的标准差 $\sigma = \text{Sigmoid}(W_{\text{noise}}x)$ 调节的**正态分布随机噪声**。
   - 作用：在训练过程中，这种噪声会轻微扰动Top-K的选择结果，鼓励路由器为输入token选择不同的专家组合，从而**增强专家的多样性**和**减轻路由器的确定性**，帮助分散负载。

2. 容量限制

   - 本例按所有分配的平均负载乘以容量系数，再向上取整。每个专家的容量为 $C=\left\lceil \text{capacity\_factor}\cdot Nk/E \right\rceil$。例如，40 个有效 token 各选 2 个专家，有 4 个专家，容量系数为 1.25，则每个专家有 $\lceil 1.25\times 40\times 2/4\rceil=25$ 个名额。
   - 训练时按输入顺序保留每个专家的前 $C$ 次分配。超出容量的分支不再计算，其他已接收分支和残差连接仍然生效。推理时，本例关闭门控噪声和容量截断，避免同一输入的结果随批次中其他样本而变化。

**第四步：构建完整的 Transformer 板块**

支持在传统 FFN 和 MoE 之间切换，一个 Transformer Block 含有两个子层依次为：自注意力层、FFN 或 MoE，结构可以参考图 Switch Transformer。

<details>
<summary>展开查看 Transformer 模块代码（46 行）</summary>

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, d_ff, use_moe=False, moe_params=None, dropout=0.1):

        super().__init__()
        # 第一子层：多头自注意力机制
        self.attn = SimpleSelfAttention(d_model, nhead)

        # Layer Normalization层：LN1位于注意力层之前
        self.ln1 = nn.LayerNorm(d_model)
        # Layer Normalization层：LN2位于FFN、MoE层之前
        self.ln2 = nn.LayerNorm(d_model)

        # Dropout层
        self.dropout = nn.Dropout(dropout)
        self.use_moe = use_moe

        # 第二子层：根据use_moe决定使用FFN还是MoE
        if use_moe:
            assert moe_params is not None
            # 稀疏MoE层
            self.moe = MoELayer(**moe_params)
        else:
            # 传统的前馈网络(FFN)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff), # 扩展维度
                nn.GELU(),                # 激活函数
                nn.Linear(d_ff, d_model)  # 还原维度
            )

    def forward(self, x, mask=None):
        # Transformer Block的前向传播
        # 第一子层：自注意力模块
        # 1. Layer Norm (LN1) -> 2. Attention -> 3. Dropout -> 4. 残差连接 (+)
        attn_out = self.attn(self.ln1(x), mask=mask)
        x = x + self.dropout(attn_out)

        # 第二子层：FFN、MoE模块
        if self.use_moe:
            # MoE路径：Layer Norm -> MoE -> Dropout -> 残差连接
            moe_out = self.moe(self.ln2(x), mask=mask)
            x = x + self.dropout(moe_out)
        else:
            # FFN路径：Layer Norm -> FFN -> Dropout -> 残差连接
            ffn_out = self.ffn(self.ln2(x))
            x = x + self.dropout(ffn_out)
        return x
```

</details>

**第五步：组装小型 MoE 语言模型**

词嵌入和位置嵌入相加后，依次经过多个 Transformer 模块。`use_moe_layer_index` 指定用 MoE 替代稠密 FFN 的层号，编号从 0 开始。

<details>
<summary>展开查看小型 MoE 语言模型代码（55 行）</summary>

```python
# mini LLM+MoE模型
class MiniMoELLModel(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4, n_layers=4, d_ff=1024,
                 use_moe_layer_index=None, moe_params=None):
        """
        use_moe_layer_index: 哪些层使用MoE，例如[1,3]
        moe_params: MoE参数字典，会自动注入 d_model和d_ff
        """
        super().__init__()
        self.vocab_size = vocab_size      # 词表大小，包含特殊标记
        self.d_model = d_model            # Token Embedding 维度

        # Token+位置编码
        self.tok_emb = nn.Embedding(vocab_size, d_model) # Token嵌入层
        self.pos_emb = nn.Embedding(4096, d_model)        # 可学习的位置编码，最大上下文窗口长度限制为4096

        # Transformer层
        self.layers = nn.ModuleList()
        # 判断是否使用MoE
        if use_moe_layer_index is None:
            use_moe_layer_index = set() # 默认使用标准FFN
        else:
            use_moe_layer_index = set(use_moe_layer_index)
        # 配置MoE相关参数
        if moe_params is not None:
            moe_params = moe_params.copy()        # 复制参数，注入LLM的d_model和d_ff
            moe_params.setdefault("d_model", d_model)
            moe_params.setdefault("d_ff", d_ff)

        for i in range(n_layers):
            use_moe = (i in use_moe_layer_index)  # 确定当前层是否使用MoE模块
            self.layers.append(
                TransformerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    d_ff=d_ff,
                    use_moe=use_moe,
                    moe_params=moe_params
                )
            )

        # LayerNorm+输出层，共享embedding权重
        self.ln_f = nn.LayerNorm(d_model) # 最终Layer Normalization
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False) # 语言模型头，logits投影
        self.lm_head.weight = self.tok_emb.weight   # 权重共享

    def forward(self, idx, mask=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0) # 生成位置索引 [1, T]
        x = self.tok_emb(idx) + self.pos_emb(pos)      # 输入嵌入=Token Embedding + Position Embedding，[B, T, D]
        for blk in self.layers:
            x = blk(x, mask=mask)   # 经过Transformer块，包含Attention和FFN、MoE
        x = self.ln_f(x)            # 最终的层归一化
        logits = self.lm_head(x)    # 投影到词汇表维度，得到logits[B, T, vocab_size]
        return logits  # 返回Logits，用于损失计算或Softmax后的概率预测
```

</details>

输出层前的 LayerNorm 对每个位置的隐藏向量沿特征维度做归一化，有助于稳定送入 `lm_head` 的数值尺度。输出形状为 `[B, T, 259]`，位置 $t$ 的 logits 用来预测位置 $t+1$ 的 token。

[完整可运行代码 Mini LLM+MoE](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter5/Mini%20LLM%2BMoE.py) 演示了如何错开输入与目标，并在计算交叉熵、困惑度和准确率时忽略填充目标。示例模型只做了随机初始化，打印的指标用于检查计算流程。

---

## 5 DeepSeek的创新

### 5.1 从 DeepSeekMoE 到 DeepSeek-V3

[DeepSeekMoE](https://arxiv.org/abs/2401.06066) 通过细粒度专家分割和共享专家隔离，减少单个专家需要掌握的知识种类，以及不同专家重复学习的通用知识。DeepSeek-V3 沿用了这两种设计。

<div align="center">
  <img src="./images/5-11-DeepSeek专家细粒度拆分.png" alt="DeepSeekMoE结构示意图" width="800">
  <p><em>图 11. DeepSeekMoE结构示意图</em></p>
</div>

- **细粒度专家分割**。把每个专家的 FFN 中间维度缩为原来的 $1/m$，将 $N$ 个专家拆成 $mN$ 个。每个 token 从激活 $K$ 个大专家改为激活 $mK$ 个小专家，专家部分的总参数量和每个 token 的激活参数量均大致不变。
- **共享专家隔离**。从 $mN$ 个小专家中划出 $K_s$ 个共享专家，让它们处理所有 token。每个 token 再从剩余专家中选择 $mK-K_s$ 个，保持激活的专家总数不变。

例如，原本从 16 个专家中选 2 个，有 $\binom{16}{2}=120$ 种组合。把每个专家拆成 4 个小专家后，若暂不设共享专家，从 64 个中选 8 个就有 $\binom{64}{8}=4{,}426{,}165{,}368$ 种组合。若固定其中 2 个为共享专家，每次只需从剩余 62 个中选 6 个。

<div align="center">
  <img src="./images/5-12-共享专家比例实验.png" alt="总参数和激活参数的数量相同的对比实验" width="800">
  <p><em>图 12. 总参数和激活参数的数量相同的对比实验</em></p>
</div>

图 12 中，蓝色和黄色柱子对比了是否划出一个共享专家。黄色、绿色和橙色柱子都保留一个共享专家，把专家总数从 16 增加到 32、64，同时缩小每个专家的宽度。各组的总参数量和激活参数量相同，细分专家后，TriviaQA 和 NaturalQuestions 上的提升尤其明显。

[论文第 4.4 节](https://arxiv.org/pdf/2401.06066#page=12) 还单独比较了共享专家的比例。固定 64 个专家、每次激活 8 个时，选用 1、2、4 个共享专家的 Pile 验证损失依次为 1.808、1.806、1.811。2 个共享专家配 6 个激活的路由专家（1∶3）在这组实验中略好，三者差距很小。

**负载均衡**。早期 DeepSeekMoE 提出了专家级和设备级平衡损失，后者用于采用专家并行的配置。[DeepSeek-V3](https://arxiv.org/abs/2412.19437) 主要根据各专家近期的负载动态调整路由偏置。过载专家的偏置调低，负载过轻的专家则调高。偏置只影响哪些专家入选，聚合输出的权重仍由原始亲和分数计算。为防止单条序列内的负载严重失衡，V3 还保留了权重很小的序列级辅助损失。

**通信精度**。DeepSeek-V3 在向专家分发数据（dispatch）时用 FP8 传输激活值，并对反向传播中相应的激活梯度作类似处理。前向和反向的合并通信（combine）都保留 BF16 精度。

---

### 5.2 DeepSeek V4的改进

DeepSeek-V4 将浅层的稠密 FFN 换成了 Hash MoE。以 [DeepSeek-V4-Pro 的配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json) 为例，前 3 层按输入 token ID 的预设哈希映射选择专家。与第 3 节对嵌入向量做随机投影的例子相比，这里的专家选择只取决于 token ID。

[DeepSeek-V4 技术报告](https://arxiv.org/abs/2606.19348) 记录了训练万亿参数 MoE 时反复出现的损失尖峰。研究团队观察到，尖峰与 MoE 层中的异常值相伴出现，路由机制可能进一步放大异常。团队采用了两项措施。

- **前瞻路由**。在第 $t-\Delta t$ 步提前读取第 $t$ 步的数据，用当时的网络参数计算并缓存专家索引。到第 $t$ 步时，模型沿用这些索引，用当前参数计算特征。报告中的系统在检测到尖峰后短暂回滚并启用这种方式，稳定运行一段时间后再恢复常规训练。启用期间的额外耗时约为 20%，按需启用后对总训练时间的影响很小。
- **SwiGLU 钳制**。把线性分支的取值限制在 $[-10,10]$，并把门控分支的上限设为 10，以抑制异常值。

## 6 MoE与深度学习

**基础层级特征抽取与传统分工**

在卷积神经网络中，低层卷积核常对边缘和纹理敏感，高层则逐步组合出更复杂的特征。不同卷积核可以学到不同的分工，但常规稠密卷积对每个输入都会计算全部输出通道。

**混合专家的动态与稀疏分工**

与传统卷积核的固定分工不同，**混合专家**模型引入了**条件路由**例如**Top-k 门控机制**，在前向计算时**只动态激活少数专家模块**。每个专家可以专注处理特定类型的输入或特征模式，从而在**显著提升模型容量**的同时，保持**FLOPs可控**。换句话说，MoE的分工是**输入驱动、动态且稀疏的**，而传统卷积核的分工是算子并行且**固定**的。

**工程挑战**

从宏观角度来看，生物大脑在处理信息时也表现出**局部或模块化激活**：视觉、语言、运动等脑区“各司其职”。这与MoE的**专家专精化+条件激活**直观相似，二者都体现了**模块化与选择性计算**的优势，*然而，这只是概念性的类比工程实现与生物机制并非完全对应*。在实际MoE系统中，还需考虑问题：**专家负载均衡**、**路由器稳定性**以及**分布式通信开销**等实际挑战。

**超大规模MoE上的优化思路和方法**

在超大规模的**MoE推理模型**上，研究者展示了通过**LoRA + 强化学习**进行高效微调的可行性，这里的LoRA是在模型的dense层和专家层加上低秩适配器，使得微调时只更新少量参数，而**RL**用于优化模型的行为策略。

Mind Lab 团队以 Kimi-K2 为基座，结合混合并行和 LoRA 分片进行强化学习。[团队报告](https://www.globenewswire.com/news-release/2025/12/08/3201309/0/en/Macaron-AI-s-Mind-Lab-Sets-New-Benchmark-with-Trillion-Parameter-RL-at-10-Cost-Now-Integrated-Into-NVIDIA-Megatron.html)显示，在该实验配置下，所需 GPU 数量约为常规全参数强化学习方案的 10%。这个比例描述的是设备数量，不能直接换算为总训练费用。

[团队的技术报告](https://hosted-files.sched.co/pytorchconferenceeu2026/9f/1T_RL_PTC_EU26_Songlin.pdf) 区分了两个容易混淆的问题。

1. **采样策略和训练策略不一致**。生成训练样本时的 token 概率可能与训练时重新计算的概率不同。重要性采样用两者的概率比调整更新权重，截断可以限制极端权重的影响。
2. **路由路径不一致**。很小的数值差异就可能改变 Top‑K 排名。路由回放在生成样本时记录选中的专家，训练时复用这些选择。专家过载则需要用第 3 节介绍的负载均衡方法处理。

## 7 总结与测试题

### 7.1 课程总结

混合注意力通过替换部分全注意力层减少长序列的计算，稀疏注意力通过筛选位置减少主注意力的计算。稀疏 MoE 则把选择放在前馈网络上。分析一个 MoE 配置时，可以先算每个 token 激活多少参数，再看各专家实际接收多少次分配，以及这些分配需要多少跨设备通信。

### 7.2 测试题

1. 目前 标准Attention 的改进以及其对应的原理是什么？

2. 改进MoE中负载不均衡、训练不稳定的方法有哪些？

3. MoE相较于Dense模型的区别是什么，两种架构运用场景是什么？

4. 某个批次有 60 个有效 token 和 10 个专家。若 TC 使用 Top‑2，EC 每个专家应选多少个位置，才能让两种路由的分配总数相同？此时 EC 能保证每个位置都被选中吗？

## 参考资料

- [Mind Lab 在万亿参数模型上的强化学习实践](https://hosted-files.sched.co/pytorchconferenceeu2026/9f/1T_RL_PTC_EU26_Songlin.pdf)
- [DeepSeek-MoE](https://arxiv.org/pdf/2401.06066)
- [DeepSeek-V3](https://arxiv.org/pdf/2412.19437)
- [DeepSeek-V3.2 技术报告](https://arxiv.org/abs/2512.02556)
- [DeepSeek-V4 技术报告](https://arxiv.org/abs/2606.19348)
- [Switch Transformers](https://arxiv.org/abs/2101.03961)
- [ST-MoE](https://arxiv.org/abs/2202.08906)
- [Kimi研究的KDA架构](https://arxiv.org/pdf/2510.26692v2)
- [Nemotron 3 Super 120B A12B](https://arxiv.org/abs/2604.12374)
- [Kimi团队基于KDA实现的Kimi linear 48B A3B model](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/main/modeling_kimi.py)
- [FlashAttention 优化 Attention Kernel 提升 GPU 利用率、PagedAttention 改进 KV Cache 内存管理](https://datawhalechina.github.io/diy-llm/chapter6/chapter6_%E7%AC%AC%E5%85%AD%E7%AB%A0GPU%E5%92%8CGPU%E7%9B%B8%E5%85%B3%E7%9A%84%E4%BC%98%E5%8C%96.html)
- [Top-K TC](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter5/Top-K%20TC.py)
- [Top-K EC](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter5/Top-K%20EC.py)
- [专家选择路由](https://arxiv.org/abs/2202.09368)
- [无辅助损失的负载均衡](https://arxiv.org/abs/2408.15664)
- [改善路由器、相似度保持路由](https://arxiv.org/abs/2506.14038)
- [改进专家结构、路由机制](https://arxiv.org/abs/2511.10971)
- [LSH](https://proceedings.neurips.cc/paper_files/paper/2024/file/61674667d642ae52f6bb281bea90ee29-Paper-Conference.pdf)
- [Mini LLM+MoE](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter5/Mini%20LLM%2BMoE.py)
- [DeepSeek-V4-Pro 模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)
