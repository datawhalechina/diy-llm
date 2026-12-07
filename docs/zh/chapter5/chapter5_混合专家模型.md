# 第 5 章 注意力的改进方案

随着参数规模与上下文窗口持续扩展，原始 Transformer 在计算复杂度、显存开销与模型容量上的瓶颈日益突出。近年架构改进主要围绕两条路线展开：

- **扩展上下文处理能力**：通过 [FlashAttention 优化 Attention Kernel 提升 GPU 利用率、PagedAttention 改进 KV Cache 内存管理](https://datawhalechina.github.io/diy-llm/chapter6/chapter6_%E7%AC%AC%E5%85%AD%E7%AB%A0GPU%E5%92%8CGPU%E7%9B%B8%E5%85%B3%E7%9A%84%E4%BC%98%E5%8C%96.html)、MLA 压缩 KV 缓存以及 Hybrid Attention 等方法，降低长序列的计算与存储代价并缓解性能退化。
- **扩展模型容量**：借助 MoE 动态激活少量专家，以近乎恒定的 FLOPs 大幅扩展参数规模。

在 Agent、长上下文推理与复杂 Tool Use 等场景驱动下，上述两条路线持续演进，也催生了 Harness、外部记忆等新方向。本章系统剖析注意力变体（Attention Alternatives）与 MoE 的核心原理、计算/显存权衡及工程实践。

## 1 本章学习目标

读完本章之后，应该能回答这些问题：

- 在LLM架构层面，有哪些具体技术（如注意力机制变体、位置编码改进、KV Cache优化 等）可用于扩展上下文窗口长度？
- 解释 MoE 的基本概念与运行机制包括门控网络、稀疏激活等关键环节，并阐述该架构主要解决了大模型训练和推理中的哪些瓶颈问题（例如计算成本、模型扩展性等）?
- 为什么 MoE 架构能在实际应用中有效提升模型性能，其高效性背后的根本原因是什么？

## 2 Attention的改进方法

<div align="center">
  <img src="./images/5-1-注意力处理时间与上下文长度.png" alt="Attention处理时间与上下文长度的关系" width="800">
  <p><em>图 1. Attention处理时间与上下文长度的关系</em></p>
</div>

随着上下文变长，标准 Attention 面临两大瓶颈：

- **计算与显存开销**：注意力分数计算复杂度随序列长度呈二次增长（$O(n^{2}d)$），同时 KV Cache 随长度**线性**累积，共同加剧显存压力并拖慢推理；
- **长程建模退化**：注意力分数在长距离上易分散，叠加位置编码外推漂移，使长文本建模能力随深度与长度衰减。

### 2.1 Hybrid Attention

设隐藏维度为 $d$、序列长度为 $n$，单个 Transformer 层中仅核心 Attention $\text{Softmax}\left(\dfrac{QK^\top}{\sqrt{d}}\right)V$ 的时间复杂度为：

$$O(n^{2}d + n^{2} + n^{2}d) = O(n^{2}d)$$

计入 Q/K/V/O 线性投影与 MLP 的 $O(nd^2)$ 开销后，单层总复杂度为 $O(n^2 d + n d^2)$；当 $n \gg d$ 时由 $O(n^2 d)$ 主导。相比之下，线性复杂度序列建模机制（如线性注意力、Mamba 等状态空间模型）将历史信息压缩至固定大小的矩阵隐藏状态中递推：

$$S_{t}=S_{t-1}+k_tv_{t}^{\top}, \quad o_t=S_{t}^{\top}q_t$$

其中 $S_{t-1} \in \mathbb{R}^{d_k \times d_v}$ 为截至 $t-1$ 时刻的矩阵隐藏状态，$o_t$ 为经查询向量 $q_t$ 读出的输出。单步更新与读出开销均与位置 $t$ 无关，处理长度为 $n$ 的序列总时间复杂度为：

$$O(nd^2)$$

（在多头情形下为 $O(n d d_h)$，对序列长度 $n$ 呈线性增长。）

推理阶段，标准 Attention 需逐层累积 KV Cache（显存随 $n$ **线性增长**），而线性注意力仅维护**固定大小**的隐藏状态（显存为**常数级**）。尽管如此，主流 LLM 仍难以完全放弃标准 Attention，原因有二：

- **训练效率**：标准 Attention 依赖矩阵乘法高度并行、硬件利用率高；线性注意力即使结合并行扫描，在现有硬件上的训练吞吐仍有差距。
- **表达能力**：标准 Attention 支持任意两 token 的精确全局交互；线性注意力将历史压入定长状态会损失细粒度信息，在长程事实检索、复杂推理等精确回忆任务上较弱。

**Hybrid Attention** 将二者折中：部分层保留标准 Attention 以保障全局精确交互，其余层采用线性注意力以压低整体计算与显存开销。

---

**开源模型中的混合注意力机制**

**1.Nemotron 3 Super**

继早期 Jamba、MiniMax-01（及后续 MiniMax-M1）之后，近期 Nemotron 3 Super、Kimi K3 等开源模型重新将 Hybrid Attention 引入核心架构。

<div align="center">
  <img src="./images/5-2-混合注意力模型架构.png" alt="Nemotron 3 Super (120B-A12B)" width="800">
  <p><em>图 2. Nemotron 3 Super (120B-A12B)</em></p>
</div>

Nemotron 3 Super 交替堆叠 Mamba 与标准 Attention 层：Mamba 以线性复杂度高效建模长距离依赖，标准 Attention 补齐全局精确交互短板，兼顾推理效率与语义建模能力。

**2.KDA**

不同于直接组合现有模块，Kimi 团队在 Gated DeltaNet（GDN）基础上提出了 **KDA**，通过逐通道衰减门 $\mathrm{Diag}(\alpha_{t})$ 细粒度控制历史记忆并增强位置感知。

<div align="center">
  <img src="./images/5-3-KDA架构.png" alt="KDA" width="800">
  <p><em>图 3. KDA</em></p>
</div>

对应的原理表示为：

$$S_t=(I - \beta_t k_t k_{t}^{\top})\mathrm{Diag}(\alpha_{t})S_{t-1}+\beta_t k_t v_{t}^{\top}, \quad o_t = S_t^{\top} q_t$$

<div align="center">
  <img src="./images/5-4-KDA公式原理.png" alt="KDA的公式原理可视化" width="800">
  <p><em>图 4. KDA的公式原理可视化</em></p>
</div>

- **GDN 的局限**：同一注意力头内的所有通道共享同一个随输入动态计算的标量遗忘门 $\alpha_t$，粒度偏粗。
- **KDA 的改进**：将其扩展为逐通道向量门控 $\mathrm{Diag}(\alpha_t)$（同时配合随输入变化的更新门 $\beta_t$），使各维度按输入自适应控制历史遗忘与保留速率，类似 RoPE 以不同维度的旋转频率刻画多时间尺度位置关系。

在 Kimi Linear 架构中，实验表明**线性注意力与标准 Softmax Attention 约 3:1 的混合比例**在性能与效率间平衡最佳，但最优配比受模型规模、结构、训练策略与硬件影响，仍需按场景实测确定。

---

### 2.2 DeepSeek Sparse Attention

与 Hybrid Attention 替换部分注意力层不同，DeepSeek 在标准 Attention 前引入了轻量级索引器：它为每个 Query 预测少量最相关的 Key Token，主模型仅对这些候选执行完整 Attention。

由此，**主模型核心注意力**复杂度从 $O(n^2)$ 降至 $O(n \cdot k)$（$k \ll n$）。虽然索引器本身仍为 $O(n^2)$，但计算常数远低于原稠密注意力，长上下文整体开销显著下降。

<div align="center">
  <img src="./images/5-5-DeepSeek稀疏注意力.png" alt="DSA" width="800">
  <p><em>图 5. DSA</em></p>
</div>

具体流程分三步：首先由轻量级索引函数 $f(\cdot)$ 计算相关性分数：

$$
S = f(Q, K)
$$

再选取前 $k$ 个最相关候选 token 构成集合 $\mathcal{C}$：

$$
\mathcal{C} = \text{TopK}(S, k)
$$

最后仅在候选集合 $\mathcal{C}$ 上执行标准 Scaled Dot-Product Attention：

$$
\text{Attention}(Q, K_{\mathcal{C}}, V_{\mathcal{C}}) = \text{Softmax}\left(\frac{QK_{\mathcal{C}}^{T}}{\sqrt{d}}\right) V_{\mathcal{C}}
$$

在训练策略上，DeepSeek-V3.2 中的 DSA 从已完成 128K 上下文扩展的 DeepSeek-V3.1-Terminus 基础检查点出发，采用两阶段继续预训练（均在 128K 序列长度下进行）：

**① 第一阶段：Dense Warm-up（稠密预热）**

保持主模型稠密注意力并冻结除索引器外的全部参数，仅训练轻量级索引器（约 **1,000 步、2.1B tokens**）。

以主模型标准 Attention 各头分数求和并经 L1 归一化的目标分布 $p_{t,:}$ 作为教师信号，用 **KL 散度**对齐索引器得分分布 $\mathrm{Softmax}(I_{t,:})$（$I_{t,:}$ 为原始相关性分数）：

$$
\mathcal{L}^{I} = \sum_t D_{\mathrm{KL}}\!\left(p_{t,:} \,\Big\|\, \mathrm{Softmax}(I_{t,:})\right)
$$

**② 第二阶段：Sparse Training（稀疏训练）**

索引器初步对齐后，启用细粒度 Top-$k$ 选择（每 Query 选 **$k = 2048$** 个 Key，构成选中集合 $\mathcal{S}_t$），解除主模型参数冻结继续训练（约 **15,000 步、943.7B tokens**）。

此阶段将索引器输入从计算图中断开（`detach`），使**索引器与主模型解耦优化**：索引器仅由 $\mathcal{S}_t$ 上的 KL 散度损失更新，主模型仅由语言建模损失更新，索引器梯度不回传至主模型。

> **核心结论**：分阶段预热并解耦优化可避免随机初始化的索引器在早期误筛候选 token、破坏主模型注意力分布，从而显著降低训练难度并提升稳定性。

**注意力改进方案横向对比**

| 机制 | 核心注意力复杂度 | 推理 KV / 状态显存 | 核心权衡与代表模型 |
| :--- | :--- | :--- | :--- |
| **标准 Attention** | **$O(n^2 d)$** | 随 $n$ **线性增长**（KV Cache） | 全局精确交互、训练并行度高；长序列算力与显存开销大 |
| **线性注意力 / SSM** | **$O(n d^2)$**（多头 $O(n d d_h)$） | **常数级**（固定状态矩阵） | 长程高效、显存恒定；精确回忆与检索偏弱（Mamba、GDN、KDA） |
| **Hybrid Attention** | 线性与局部 $O(n^2 d)$ 混配 | **大幅缩减**（仅部分层存 KV） | 如 **3:1** 混配兼顾效率与精度；最优配比需实测（Nemotron 3、Kimi Linear） |
| **DSA 稀疏注意力** | 主注意力 **$O(n \cdot k)$**（$k \ll n$） | 按 Top-$k$ 稀疏读取标准 KV | 轻量索引器筛选 Top-$k$（**$k=2048$**）；需两阶段预热与解耦训练（DeepSeek-V3.2） |

除 Attention 外，承担主要特征变换与知识存储、且占据大部分参数量的 FFN 则是 Transformer 另一大优化焦点——将稠密 FFN 稀疏化，便引出了下文剖析的 MoE 架构。

## 3 MoE原理分析

MoE（混合专家模型）将 Transformer 中单一的稠密 FFN 替换为多个并行专家网络（Experts），并由路由器为每个 token 仅激活少量专家（如 Top-1 或 Top-2）。

由此，模型在单次前向仅消耗少量激活参数的前提下，仍拥有庞大的总参数容量——正如读者（token）在图书管理员（路由器）指引下直奔特定书架（稀疏激活），既能调用整座图书馆的知识储备，又无需翻遍全部书架。

> **注意**：MoE 在参数规模较大、数据与算力充足时优势最显著；在小规模或资源受限场景下，表现可能不如同计算量的稠密（Dense）模型。

---

### 3.1 路由机制与负载均衡

路由（门控）机制负责在每次前向中为输入挑选少量专家。主流方案为基于可学习门控得分的 **Top-K 路由**，衍生出 **TC（Token Choice）** 与 **EC（Expert Choice）** 两种策略，通常需配合负载均衡机制使用。

*注：早期也有研究尝试用强化学习优化离散路由，但因梯度方差大、训练不稳定与开销高，在大规模 MoE 中已较少采用。*

设共有 $N$ 个专家、输入为 $x$、门控函数为 $G(\cdot)$、第 $i$ 个专家输出为 $E_i(\cdot)$，TC 与 EC 的通用门控输出为：

$$
y = \sum_{i \in \mathcal{T}} G_i(x) E_i(x)
$$

稀疏索引集合 $\mathcal{T}$ 的构建包含两个阶段：

- **打分与概率映射**：通过可学习线性投影层 $W_g$ 计算路由 logits $h(x) = x \cdot W_g$，沿专家维度做 Softmax 归一化得亲和度矩阵 $S = \mathrm{Softmax}(X W_g)$（注：TC 模式下若 $k \ge 2$，也可先保留 Top-$k$ logits 再做 Softmax；但 $k=1$ 时必须先对全部 $N$ 个专家做 Softmax，否则单元素 Softmax 恒为 1 会导致路由器梯度为零）。
- **稀疏化选择**：
  - **TC 模式（行维度）**：每个 token 在专家维度仅保留得分最高的 $k$ 个专家，未被选中的 $N-k$ 个专家权重置零且不参与计算；
  - **EC 模式（列维度）**：每个专家在 token 维度从转置矩阵 $S^\top$ 中选取 Top-$C$ 个 token，因此单个 token 可能被 $0$ 个、$1$ 个或多个专家处理。

*Tips：可学习路由能否奏效，关键不在于具体形式（TC/EC），而在于输入表示是否已具备足够可分的语义结构，从而支撑稳定且有意义的专家分工。*

<div align="center">
  <img src="./images/5-6-词元选择路由.png" alt="词元选择模式" width="800">
  <p><em>图 6. 词元选择模式</em></p>
</div>

TC 模式下，$W_g$ 相当于各专家的“特长档案”，token 据此挑选最匹配的 Top-$k$ 专家。

**简易 MoE 的 Top-$k$ 词元选择（TC）核心实现**

每个专家 `Expert` 是一个标准两层 FFN（`Linear(dim, dim*4) -> ReLU -> Linear(dim*4, dim)`）；TC 路由器的核心在于沿专家维度取 Top-$k$ 并对未选中 token 做前后双向掩码（避免线性层 `bias` 污染）：

```python
# TC_MoE.forward 核心路由与分派逻辑
gate_scores = F.softmax(self.router(x), dim=-1)          # [B, E]
topk_scores, topk_idx = gate_scores.topk(self.k, dim=-1) # [B, k]
out = torch.zeros_like(x)

for i in range(self.k):
    expert_ids, expert_weight = topk_idx[:, i], topk_scores[:, i]
    expert_output = torch.zeros_like(x)
    for e_id, expert in enumerate(self.experts):
        mask = (expert_ids == e_id).float().unsqueeze(1)
        if mask.sum() == 0:
            continue
        # 输出再乘 mask，消除线性层 bias 对未选中 token 的污染
        expert_output += expert(x * mask) * mask
    out += expert_output * expert_weight.unsqueeze(1)
```

<details>
<summary>展开查看完整可运行代码：Expert 与 TC_MoE（约 71 行）</summary>

```python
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
    def forward(self, x, tokens=None, verbose=False):
        # 获取批量大小和特征维度
        B, D = x.shape
        # 计算每个专家对每个token的分数，使用softmax得到概率分布
        gate_scores = F.softmax(self.router(x), dim=-1)  # gate_scores: [B, E]

        # token选取分数最高的k个专家及其分数
        # topk_scores: [B, k]（对应被选中的专家概率值）
        # topk_idx:    [B, k]（对应被选中的专家索引）
        topk_scores, topk_idx = gate_scores.topk(self.k, dim=-1)
 
        # 初始化输出张量与输入同形状
        out = torch.zeros_like(x)

        # 每个token对应的每一个top-k位置单独处理（同一个token可能被不同专家处理）
        for i in range(self.k):
            # B表示处理的token总数
            # expert_ids表示每个token在第i个Top-K选择的专家编号，形状：[B]
            expert_ids = topk_idx[:, i]
            # expert_weight表示第每个token在第i个Top-K选择上专家所占的权重，形状：[B]
            expert_weight = topk_scores[:, i]

            # 用于累加当前第i个选择位置上所有专家的输出
            expert_output = torch.zeros_like(x)

            # 遍历所有专家，让对应专家处理被分配给它的token
            # e_id表示对应Top-K专家处理的token索引值
            for e_id, expert in enumerate(self.experts):
                # 创建掩码当token在第i个选择位置的专家索引等于当前专家e_id时为1，否则为0
                # mask形状为[B, 1]，用于在计算专家网络前把不属于该专家的token置0
                mask = (expert_ids == e_id).float().unsqueeze(1)

                # mask.sum()表示属于该专家的token数量；若为0表示该专家在本轮没有任务
                if mask.sum() == 0:
                    continue

                # 只把属于该专家的token送入该专家的前馈网络，并对输出再乘mask消除线性层bias对未选中token的污染
                expert_output += expert(x * mask) * mask

            # 将第i个选择位置上专家的输出按对应权重加权并累加到最终out
            # expert_weight.unsqueeze(1)变为[B, 1]以便广播乘到[B, D]
            out += expert_output * expert_weight.unsqueeze(1)

        # out：每个token在Top-K专家上的加权聚合的向量表示
        return out
```

</details>

**以上展示的是Top-K TC混合专家的关键板块，运行的代码在[Top-K TC](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Top-K%20TC.py)。**

TC_MoE(dim=32, num_experts=10, k=2)，输入文本：
> "MoE是很强大的机制！", "专家混合模型非常高效。"

输出：
> 每条样本补齐至 33 字节，共得到 2×33 = 66 个字节级 token；在 $k=2$ 下专家负载统计从 0 到 9 号专家处理 token 次数依次为 [13, 13, 16, 14, 9, 6, 20, 19, 18, 4]（合计 132 = 66×2）

<div align="center">
  <img src="./images/5-7-专家选择路由.png" alt="专家选择模式" width="800">
  <p><em>图 7. 专家选择模式</em></p>
</div>

EC 模式下，$W_g$ 充当“语义导航器”，各专家依据 $S^\top$ 主动挑选最契合自身能力范围的 Top-$k$ token。

**简易 MoE 的 Top-$k$ 专家选择（EC）核心实现**

复用前文的 `Expert` 模块；与 TC 不同，EC 将打分矩阵转置为 `[num_experts, B_total]`，由每个专家沿 token 维度取 Top-$k$，并通过可微 `scatter` 保留路由器梯度：

```python
# EC_MoE.forward 核心路由与可微 scatter 分派逻辑
gate_scores = F.softmax(self.router(x), dim=-1)                      # [B_total, E]
scores_T = gate_scores.transpose(0, 1)                               # [E, B_total]：转置为“专家视角”
topk_scores, topk_idx = scores_T.topk(min(self.k, B_total), dim=-1)  # [E, k]

# 用可微 scatter 构造分派权重 [B_total, E]，保留路由器反向传播梯度
dispatch_weights = (
    x.new_zeros((self.num_experts, B_total))
    .scatter(1, topk_idx, topk_scores)
    .transpose(0, 1)
)
out = torch.zeros_like(x)
for e_id, expert in enumerate(self.experts):
    mask = (dispatch_weights[:, e_id] > 0).float().unsqueeze(1)
    if mask.sum() > 0:
        out += expert(x * mask) * dispatch_weights[:, e_id].unsqueeze(1)
```

<details>
<summary>展开查看完整可运行代码：Expert 与 EC_MoE（约 71 行）</summary>

```python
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
    def forward(self, x, tokens=None, verbose=False):
        # 获取输入token的数量B_total和维度D
        # B_total表示所有token的总数（批次 × token数）
        B_total, D = x.shape

        # 路由器计算每个token、每个专家的匹配得分输出维度：[B_total, num_experts]
        # softmax确保所有专家得分加起来为1
        gate_scores = F.softmax(self.router(x), dim=-1)

        # EC模式： “专家挑token”
        # 转置后变成[num_experts, B_total]
        # scores_T[e][t] = 第e个专家对第t个token的评分
        scores_T = gate_scores.transpose(0, 1)

        # 每个专家从所有token中挑选top-k个最相关的token
        # topk_idx: 每个专家选中Top-K token的索引
        # topk_scores: 对应的路由得分
        # 维度：[num_experts, k]
        topk_scores, topk_idx = scores_T.topk(min(self.k, B_total), dim=-1)

        # 使用可微的 scatter 构造 dispatch_weights：[B_total, num_experts]（保留计算图以支持路由器反向传播）
        dispatch_weights = (
            x.new_zeros((self.num_experts, B_total))
            .scatter(1, topk_idx, topk_scores)
            .transpose(0, 1)
        )

        # 初始化输出out，与输入x大小相同
        out = torch.zeros_like(x)

        # 对每个专家进行前向计算
        for e_id, expert in enumerate(self.experts):

            # mask: 这个专家是否选择了该token
            # mask[t] == 1 → token t被这个专家选中
            # 维度：[B_total, 1]
            mask = (dispatch_weights[:, e_id] > 0).float().unsqueeze(1)

            # 如果专家没有选择任何token，则跳过计算
            if mask.sum() == 0:
                continue

            # 确保每个专家只处理其选中的Top-K token
            # mask会把不属于该专家的token设置为0，不同专家可能会处理相同的token
            expert_out = expert(x * mask)

            # 将专家输出按其权重加回到最终输出中
            # dispatch_weights[:, e_id]是每一组Top-K token对这个专家的权重
            out += expert_out * dispatch_weights[:, e_id].unsqueeze(1)
        return out
```

</details>

**以上展示的是Top-K EC混合专家的关键板块，运行的代码在[Top-K EC](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Top-K%20EC.py)。**

EC_MoE(dim=32, num_experts=10, k=2)，输入文本：
> "MoE是很强大的机制！", "专家混合模型非常高效。"

输出：
> 每条样本补齐至 33 字节，共得到 2×33 = 66 个字节级 token；专家负载统计从 0 到 9 号专家处理 token 总数均为 2，但是有部分 token 一次都没有被处理过，比如：['混'，'合'，'模'，'型'...]

**TC vs EC 权衡**（对照运行 [Top-K TC](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Top-K%20TC.py) 与 [Top-K EC](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Top-K%20EC.py) 的输出）：

- **TC（“学生找导师”）**：每个 token 均被分配专家，语义完整性高；但易引发**负载不均衡**，热门专家过载、冷门专家长期闲置，导致模型“偏科”。
- **EC（“导师挑学生”）**：每个专家处理固定配额的 token，天然**负载均衡**；但部分 token 可能完全未被选中（被丢弃），带来语义缺失与推理失真风险。

> **核心结论**：TC 与 EC 代表了稀疏路由在**语义完整性 vs 负载均衡**间的根本权衡——TC 保语义但易负载倾斜，EC 保均衡但会丢 token。

研究社区围绕这一权衡发展出多种负载均衡与路由改进策略：

| 策略 | 核心机制 | 特点与代表实践 |
| :--- | :--- | :--- |
| **[辅助负载均衡](https://yangyutu.github.io/llm_book.github.io/docs/chapter_LLM_arch/LLM_moe_sparse_architectures.html)** | 在总损失中加入正则项，约束各专家的 token 占比与路由概率趋于均匀 | **最经典方案**（Switch Transformer 等）；权重过大易干扰主任务 |
| **[容量控制 + Overflow](https://mljourney.com/mixture-of-experts-moe-routing-algorithms-for-sparse-llms)** | 通过 `capacity_factor` 设单专家上限，超额 token 走残差直通或备用路径 | 稳定单步计算延迟，防单点过载；容量过紧会引发 token 丢弃 |
| **[无辅助损失动态偏置](https://www.emergentmind.com/papers/2408.15664)** | 按历史负载动态调整各专家的路由偏置项，**不引入额外辅助梯度** | 路由更稳定、**不破坏主任务优化目标**（DeepSeek-V3 采用） |
| **[相似度保持路由](https://arxiv.org/abs/2506.14038)** | 约束语义相近的 token 路由至相近专家，同时保持全局均匀分布 | 减少重复路由与负载偏移，加速收敛 |
| **[正交/稳定路由参数化](https://arxiv.org/abs/2511.10971)** | 用正交基等更稳定的评分方式替代简单线性 logits | 缓解路由震荡与“死亡专家”，自然提升利用率 |
| **[共享 + 路由专家池](https://arxiv.org/pdf/2401.06066)** | 固定部分始终激活的**共享专家**处理通用知识，其余专家按路由专精 | 兜底语义覆盖、减少冗余（DeepSeekMoE 核心设计） |

除可学习路由外，还有无需训练的**哈希（Hash）路由**：通过固定哈希函数将 token 映射到专家，天然负载均衡、开销极低；虽在精细语义分工上不及可学习路由，但在不少基准与工程场景下仍具竞争力。

<div align="center">
  <img src="./images/5-8-局部敏感哈希路由.png" alt="哈希路由" width="800">
  <p><em>图 8. 哈希路由</em></p>
</div>

无学习式哈希路由的代表工作包括 [Hash Layers（Roller et al., 2021）](https://arxiv.org/abs/2106.04426)。若希望在免训练的同时保留局部相似性，可借助经典 $p$-stable 局部敏感哈希（LSH）构建固定的复合哈希组 $H(x) = (h_1(x), \dots, h_D(x))$。

其中第 $i$ 个函数将 token 嵌入 $x \in \mathbb{R}^d$ 沿随机向量 $a_i \in \mathbb{R}^d$ 投影并加上随机偏置 $b_i \in [0, \epsilon)$，再按桶宽度 $\epsilon$（量化步长，桶越宽则同桶聚集越多向量）映射为整数桶索引：

$$
h_i(x) = \left\lfloor \frac{a_i^\top x + b_i}{\epsilon} \right\rfloor, \quad i = 1, \dots, D
$$

其中 $D$ 为随机投影方向数量。该方法不经梯度更新哈希参数，但路由结果随训练演化的 $x$ 动态变化，以概率方式兼顾负载均衡与弱语义局部性（相似 token 更易落入同桶）。

> **区分提示**：
> - 上式为**随机投影 + 标量量化** LSH，下文示例代码则采用**随机超平面符号哈希**（取投影正负号编码为比特串），二者同属 LSH 家族但实现不同，请勿将公式参数与代码逐行对应。
> - NeurIPS 2024 的 [LSH-MoE](https://proceedings.neurips.cc/paper_files/paper/2024/file/61674667d642ae52f6bb281bea90ee29-Paper-Conference.pdf) 则是另一思路：保留可学习路由器，并利用交叉多面体 LSH 对 token 聚类压缩以降低 All-to-All 通信开销。

**基于 LSH 路由机制的简易 MoE 实现**

核心路由器 `LSHRouter` 将固定随机超平面注册为 `buffer`（免梯度更新），通过符号位编码为整数哈希桶再对专家数取模：

```python
class LSHRouter(nn.Module):
    def __init__(self, d_model, num_experts, n_hashes=8):
        super().__init__()
        self.num_experts = num_experts
        self.n_hashes = n_hashes
        # 固定随机超平面（buffer 不参与梯度更新）
        self.register_buffer("random_vectors", torch.randn(n_hashes, d_model))

    def forward(self, x):
        projections = x @ self.random_vectors.T
        signs = (projections > 0).long()
        hashes = signs @ (1 << torch.arange(self.n_hashes, device=x.device))
        expert_ids = hashes % self.num_experts
        return hashes, expert_ids
```

<details>
<summary>展开查看完整可运行代码：LSH-MoE 端到端脚本（约 107 行）</summary>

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
            mask = (expert_ids == e_id).float().unsqueeze(1)
            n_tokens = int(mask.sum().item())
            expert_load[e_id] = n_tokens
            if n_tokens > 0:
                out_flat += expert(x_flat * mask) * mask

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

输入
> dim, num_experts = 16, 5

输出
> 每个句子的token哈希映射以及LSH_MoE专家负载统计。

*输出结果会随着 embedding 层动态变化。*

**MoE 主流路由机制对比**

| 路由机制 | 分配方式与可学习性 | 核心优势 | 主要短板与典型场景 |
| :--- | :--- | :--- | :--- |
| **Token-Choice（TC）** | Token 选 Top-$k$ 专家（**可学习**） | **语义覆盖完整**、默认不丢 token，适配自回归生成 | 易**负载倾斜**，需配合辅助损失/偏置；主流 LLM（Switch、DeepSeekMoE、Mixtral、Qwen 等） |
| **Expert-Choice（EC）** | 专家选 Top-$C$ token（**可学习**） | **天然负载均衡**、计算填充率高 | 部分 token 可能**不被任何专家选中**，自回归推理受限；Encoder 等场景较友好 |
| **Hash / LSH 路由** | 固定哈希映射（**免训练**） | **零路由训练开销**、天然均衡、通信成本低 | 语义分工能力弱；轻量 MoE 或浅层替代（如 **DeepSeek-V4 前 3 层**） |

尽管 MoE 在 2021 年后（如 Switch Transformer、GLaM 直至 DeepSeek-R1）在大语言模型中广泛应用，但**训练稳定性与优化效率**仍是核心挑战：

- **浅层表示非平稳**：模型浅层 token 表示在训练早期快速演化、语义未定型，导致路由器输入噪声大、分配方差高。
- **负载不均衡**：部分专家过载而其余专家长期欠训练，甚至退化为“死亡专家”。
- **条件路由引发的优化非平稳性**：Top-K 离散决策引入高梯度方差，且路由器持续更新而专家仅在被选中时才接收梯度；随路由决策变化，每步实际优化的子目标与梯度路径不断漂移，呈现出显著的路径依赖与优化不一致性。

---

### 3.2 MoE变体

传统 MoE 训练中常见两大瓶颈阻碍专家形成明确分工：

1. **知识混合**：单个专家收到跨领域的多样化 token（如同同一位老师兼教数理史美），难以在任一领域学深学透；
2. **知识重复**：不同专家处理重叠知识（如同多位老师重复备同一套教材），导致参数冗余、特长模糊。

后文第 5 节的 DeepSeekMoE 正是通过细粒度专家分割与共享专家隔离针对性解决这两类问题；在此之前，先介绍两类经典 MoE 变体——侧重系统与参数效率的 **DeepSpeed-MoE**，以及侧重简化路由与训练稳定性的 **Switch Transformer**：

**1. DeepSpeed-MoE**：涵盖模型结构、蒸馏压缩与系统通信的全栈设计，使稀疏模型在训练成本与推理延迟上均优于同等质量的稠密模型：

- **结构优化（PR-MoE）**：以固定 MLP 配合“专家残差纠错”减少参数与通信，并采用“金字塔式”分布将更多专家集中在深层，提升参数效率。
- **分阶段蒸馏（MoS）**：用更浅的学生模型压缩 PR-MoE——前期借助蒸馏稳定学习教师分布，后期关闭蒸馏、仅优化语言模型损失以防欠拟合；可将模型尺寸再缩小 3.7 倍，推理速度快于质量相当的稠密模型。
- **并行与通信优化**：针对各层专家数不一致，灵活组合专家并行、专家切片、数据并行与张量切片，支撑上百 GPU 稳定扩展；借助张量切片将 All-to-All 复杂度由 $O(p)$ 降至 $O(p/L)$，配合分层 All-to-All（先节点内高速通信、再跨节点交换）并将稀疏重排改写为显式数据布局转换，使关键内核延迟下降 6 倍以上。

**2. Switch Transformer**：以极简 Top-1 稀疏路由替代稠密 FFN，结合辅助负载均衡损失与多项数值稳定技巧降低计算与通信开销：

- **Top-1 路由与可微门控**：路由器对 token 表示 $x$ 计算 logits 并经 Softmax 得概率分布 $p_i(x)$，仅将 token 分派给得分最高的单个专家；同时以 $p_i(x)$ 直接加权该专家输出（$y = p_i(x)E_i(x)$，见图 9），既保证 Top-1 路由器可微并能从主任务损失接收梯度，又较 Top-$k$ 大幅简化实现并减少计算与跨设备通信。
- **超容量处理**：专家被指派的 token 超过容量上限时，超出部分跳过该专家 FFN、仅经残差传至下一层，且不向该专家产生梯度。
- **选择性精度（Selective Precision）**：模型主体与通信使用 `bfloat16`，仅在路由器内部临时转为 `float32` 计算 Softmax 与分派张量，结束时转回 `bfloat16`，在不增加通信量的前提下显著提高路由数值稳定性。*（注：常与之一并提及的 **Router Z-loss** $\mathcal{L}_z = \frac{1}{B}\sum_{i=1}^B(\log\sum_{j=1}^N e^{x_j^{(i)}})^2$ 实由同一团队后续的 **ST-MoE**（Zoph et al., 2022）提出，用于惩罚路由 logits 幅度以进一步稳训。）*
- **较小初始化**：从均值 0 的截断正态分布采样并缩小线性层/FFN 初始化尺度，降低训练初期梯度方差与早期不稳定性。

<div align="center">
  <img src="./images/5-9-混合专家模型变体.png" alt="Switch Transformer" width="800">
  <p><em>图 9. Switch Transformer</em></p>
</div>

Switch Transformer 沿用 **Self-Attention → FFN/MoE** 的子层顺序：Self-Attention 先建立全局上下文依赖并生成情境化表示，随后的 MoE 路由器才能据此将 token 精准分配至匹配专家。

若颠倒顺序，先用非线性专家变换缺乏上下文的原始表示，反而会破坏向量空间的几何关系，削弱后续注意力的依赖建模。

> **小结**：DeepSpeed-MoE 侧重专家分布、蒸馏与通信效率，Switch Transformer 侧重路由简化与数值稳定性，共同奠定了现代 MoE“**分级精度与通信优化** + **动态约束与稳训设计**”的两条工程主线。

---

### 3.3 混合专家与稠密模型

除稀疏激活带来的容量与计算解耦外，MoE 相互独立的专家结构天然契合**专家并行（Expert Parallelism）**：各专家可分布在不同设备上，路由器只需将 token 路由至目标设备独立计算，使其易于在多机多卡环境下突破规模瓶颈。

<div align="center">
  <img src="./images/5-10-混合专家与稠密模型.png" alt="混合专家 vs 稠密模型" width="800">
  <p><em>图 10. 混合专家 vs 稠密模型</em></p>
</div>

**Dense 模型 vs MoE 模型核心对比**

| 对比维度 | 稠密模型（Dense） | 混合专家模型（MoE） |
| :--- | :--- | :--- |
| **参数与计算** | 总参数 = 激活参数，扩容即线性增算力 | **总参数与激活参数解耦**，近恒定 FLOPs 扩容量 |
| **显存占用** | 仅驻留当前规模权重，显存效率高 | 需驻留**全部专家权重**，静态显存开销大 |
| **训练稳定性** | 优化路径平滑，调参相对简单 | 易受**负载倾斜、路由非平稳**与通信开销制约 |
| **分布式扩展** | 以 TP / PP / DP 为主 | 天然适配**专家并行（EP）**，适合多机多卡超大规模扩展 |
| **适用场景** | 小规模、显存或数据受限场景 | **大规模预训练**、高吞吐推理与大容量需求场景 |

在图示实验设置下，MoE 往往较同计算量稠密模型收敛更快、效果更优（具体结论依赖数据规模、训练配方与评测任务）。构建 MoE 主要有两条路径：**稠密→稀疏升级（Upcycling）**（复用已有稠密权重）与**从零训练**，二者优劣在不同设置下差异显著：

- **OLMoE（TC 路由，Decoder）**：从零训练约 **500–600B tokens**（约原稠密模型 **25%** 预算）即追平并超越 upcycled 模型；原因在于旧稠密权重对专家专业化形成阻力（“遗忘与重学困难”），且随机初始化的路由器往往在学习率衰减后才趋于稳定（“学得太晚”）。
- **Komatsuzaki 等人（EC 路由，Encoder-Decoder 范式）**：从零训练需原稠密模型约 **120%** 预算才能赶上 upcycled 模型。25% 与 120% 的分歧主要源于路由策略（TC vs EC 的专家分化速度差异）与模型范式（Decoder vs Encoder 的训练目标与信息流不同）。
- **工程实践**：在有限算力下 Upcycling 仍具实用价值，例如 **Qwen1.5-MoE** 通过改造既有稠密模型，以更少激活参数匹配了更大稠密模型的性能。

> **核心结论**：预算充足时**从零训练**更利于专家彻底分化；算力受限且已有强稠密基座时，**Upcycling** 是高性价比的实用路线。

## 4 MoE的应用

MoE 本质上是通用的“条件计算框架”，并不局限于 Transformer：在 **CNN**（动态卷积）、**语音识别**（按音素/噪声分工）、**推荐系统**（多任务排序）、**强化学习**（多策略/多技能分解）及**多模态模型**（跨模态协作）中均有广泛应用。

---

### 4.1 MoE与LLM

在 LLM 中，MoE 通常以**按层替换**的方式嵌入 Transformer：将全部或部分层的 FFN 替换为稀疏专家子网络，并与自注意力、残差连接及 LayerNorm 配合构成完整的语言模型。下面通过一个极简可运行实现，拆解 MoE 与自回归 LLM 的核心拼接细节。

### 4.2 简易MoE+LLM实现

**第一步：构建字节级分词器**

词表大小 `259 = 256 + 3`：0–255 对应全部单字节值（无损编码任意 UTF-8 文本），256–258 分别作为 `<bos>`、`<eos>` 与 `<pad>` 控制符。下面展示核心编码逻辑（完整版含批处理对齐 `batch_encode`）：

```python
class ByteTokenizer:
    def __init__(self):
        self.vocab_size = 259          # 0–255 单字节 + 3 个控制符
        self.bos, self.eos, self.pad = 256, 257, 258

    def encode(self, text, add_bos=True, add_eos=True):
        ids = list(text.encode('utf-8', errors='surrogatepass'))
        if add_bos: ids = [self.bos] + ids
        if add_eos: ids = ids + [self.eos]
        return ids
```

<details>
<summary>展开查看完整可运行代码：ByteTokenizer（约 36 行）</summary>

```python
class ByteTokenizer:
    def __init__(self):
        self.vocab_size = 259
        self.bos = 256 # 序列开始，告诉LLM一个独立的文本片段或输入样本从这里开始。
        self.eos = 257 # 序列结束，告诉LLM一个文本片段到这里结束。
        self.pad = 258 # 填充，在模型训练或推理时，通常需要将多条长短不一的文本组成一个批次。
        # <pad>会被添加到较短序列的末尾使批次中所有序列长度一致，便于高效的矩阵运算。

    def encode(self, text, add_bos=True, add_eos=True):
        # 把输入文本信息进行utf-8字符集编码，得到字节序列b
        # 每个字节值0-255对应一个Token ID
        b = text.encode('utf-8', errors='surrogatepass')
        ids = list(b)   # 将UTF-8字节序列转换为Token ID列表
        if add_bos:
            # 标记文本开头，添加<bos> Token ID
            ids = [self.bos] + ids 
        if add_eos:
            # 标记文本结束，添加<eos> Token ID
            ids = ids + [self.eos] 
        return ids # 返回最终处理完成的Token ID序列

    def batch_encode(self, texts, pad_to=None):
        # pad_to 用于规定批处理中每条 Token ID 序列的目标长度（强制对齐）
        encs = [self.encode(t) for t in texts] 
        # 如果未指定pad_to，则使用当前批次中最长序列的长度；否则使用 pad_to 规定的长度
        maxlen = max(len(x) for x in encs) if pad_to is None else pad_to
        pad = self.pad

        # 将所有序列填充到maxlen长度，填充方式是在每条序列末尾添加[pad]，强制对齐形成规则的张量
        arr = [x + [pad] * (maxlen - len(x)) for x in encs] 
        
        # 记录原始序列的真实长度，这条信息将用于Attention，避免模型关注到[pad] Token
        lengths = torch.LongTensor([len(x) for x in encs])  

        # 经过填充对齐Token ID张量输入给模型，原始序列的真实长度张量用于Attention
        return torch.LongTensor(arr), lengths
```

</details>

*注：单个字符按 UTF-8 可编码为 1 个或多个字节；`batch_encode` 返回对齐后的张量与 `lengths` 以配合后续掩码。*

**第二步：构建自注意力层**

多头自注意力在缩放点积得分上同时施加**下三角因果掩码**（防止泄露未来 token）与 **Padding 掩码**（屏蔽 `<pad>` 列）：

```python
# SimpleSelfAttention.forward 核心多头因果注意力与掩码逻辑
q, k, v = self.qkv(x).chunk(3, dim=-1)
q = q.view(B, T, self.nhead, self.d_k).transpose(1, 2)  # [B, nhead, T, d_k]
k = k.view(B, T, self.nhead, self.d_k).transpose(1, 2)
v = v.view(B, T, self.nhead, self.d_k).transpose(1, 2)

scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
causal_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), -1e9)
if mask is not None:
    scores = scores.masked_fill(~mask.bool().unsqueeze(1).unsqueeze(2), -1e9)

attn = F.softmax(scores, dim=-1)
out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
return self.out(out)
```

<details>
<summary>展开查看完整可运行代码：SimpleSelfAttention（约 45 行）</summary>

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
        
        # 下三角因果掩码：保证自回归语言模型中位置 t 只能关注 <= t 的历史 token，避免泄露未来信息
        causal_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), -1e9)

        # Padding Mask 掩码操作
        if mask is not None:
            # mask 通常为 [B, T]，有效位置为 True/1，<pad> 为 False/0
            pad_mask = ~mask.bool().unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(pad_mask, -1e9)  # 对 <pad> 列进行掩码操作

        # Softmax归一化：将得分转换为注意力权重，极小负数的位置权重趋近于0（完成屏蔽）。
        attn = F.softmax(scores, dim=-1) 
        # 注意力加权，权重attn乘以Value，得到加权求和的输出[B, nhead, T, d_k]。
        out = torch.matmul(attn, v)

        # 先转置恢复 [B, T, nhead, d_k]，
        # 然后用contiguous().view() 将所有头的输出拼接回原始的D维度[B, T, D]。
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out(out)
```

</details>

**第三步：构建MoE层**

核心超参包括 `d_model`、`d_ff`、`n_experts`、`k` 与 `capacity_factor`。前向先过滤 `<pad>` 仅保留有效 token，再通过**噪声门控 + 容量截断**完成稀疏分派（下示 Top-1 核心路径，完整代码另含 Top-2 可微实现）：

```python
# MoELayer 核心机制：噪声门控 + 容量截断路由（Top-1 路径示意）
logits = self.w_gating(x_active)
if self.noisy_gating and self.training:
    logits = logits + torch.randn_like(logits) * torch.sigmoid(self.w_noise(x_active))
scores = F.softmax(logits, dim=-1)  # [N_active, E]

# 单专家容量上限（Top-k 时总分配为 N_active * k，需按比例乘 k）
capacity = max(1, math.ceil(self.capacity_factor * N_active * self.k / self.n_experts))

top1 = torch.argmax(scores, dim=-1)
combine_weights = torch.gather(scores, 1, top1.unsqueeze(1)).squeeze(1)
for e in range(self.n_experts):
    idx = torch.nonzero(top1 == e, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        continue
    idx = idx[:capacity]  # 超过容量则丢弃多余 token
    y = self.experts[e](x_active[idx])
    active_out = active_out.index_add(0, idx, y * combine_weights[idx].unsqueeze(1))
```

<details>
<summary>展开查看完整可运行代码：MoELayer（含 Padding 过滤与 Top-1/Top-2，约 105 行）</summary>

```python
class MoELayer(nn.Module):
    def __init__(self, d_model, d_ff, n_experts=4, k=1, capacity_factor=1.25, noisy_gating=True):
        super().__init__()
        assert k in (1,2) # 确保K激活专家数是1或2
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
            x : 展平后的输入token向量，形状为[N, D] (N=B*T)。
            Tensor: 带噪声的专家logits，形状为[N, E]。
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
        N = B * T
        x_flat = x.view(N, D)  # [B, T, D] -> [N, D]
        out_flat = torch.zeros_like(x_flat)

        # 若传入 padding mask，仅对有效 token 执行路由与容量统计，避免 <pad> 占用专家容量
        if mask is not None:
            valid_idx = torch.nonzero(mask.reshape(-1).bool(), as_tuple=False).squeeze(-1)
            if valid_idx.numel() == 0:
                return out_flat.view(B, T, D)
            x_active = x_flat[valid_idx]
        else:
            valid_idx = None
            x_active = x_flat

        N_active = x_active.size(0)
        logits = self._noisy_logits(x_active)
        scores = F.softmax(logits, dim=-1)  # 归一化的专家选择权重，[N_active, E]
        # 计算每个专家的最大容量：Top-k 时总分配次数为 N_active * k，需按比例乘以 self.k
        capacity = max(1, math.ceil(self.capacity_factor * N_active * self.k / self.n_experts))

        active_out = torch.zeros_like(x_active)
        if self.k == 1:
            top1 = torch.argmax(scores, dim=-1)  # 每个有效 token 选出的 Top-1 专家索引，[N_active]
            # 提取每个 token 选中的 Top-1 专家得分作为组合权重，得到 [N_active]
            combine_weights = torch.gather(scores, 1, top1.unsqueeze(1)).squeeze(1)

            for e in range(self.n_experts):
                idx = torch.nonzero(top1 == e, as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    continue
                if idx.numel() > capacity:
                    idx = idx[:capacity]  # 超过容量则丢弃多余 token
                y = self.experts[e](x_active[idx])
                active_out = active_out.index_add(0, idx, y * combine_weights[idx].unsqueeze(1))
        else:
            # Top-2 简化实现（直接索引 topk_vals 以保留计算图，保证路由器可微）
            topk_vals, topk_idx = torch.topk(scores, k=2, dim=-1)  # [N_active, 2]
            expert_buckets = [[] for _ in range(self.n_experts)]
            for i in range(N_active):
                for j in range(2):
                    e = int(topk_idx[i, j].item())
                    expert_buckets[e].append((i, j))  # 记录 (token索引, topk槽位)

            for e in range(self.n_experts):
                bucket = expert_buckets[e]
                if len(bucket) == 0:
                    continue
                if len(bucket) > capacity:
                    bucket = bucket[:capacity]  # 每个专家丢弃超过容量的分配

                idxs = torch.tensor([i for i, _ in bucket], device=x.device, dtype=torch.long)
                slots = torch.tensor([j for _, j in bucket], device=x.device, dtype=torch.long)
                weights = topk_vals[idxs, slots]  # 保留计算图与反向传播梯度
                y = self.experts[e](x_active[idxs])
                active_out = active_out.index_add(0, idxs, y * weights.unsqueeze(1))

        if valid_idx is not None:
            out_flat = out_flat.index_add(0, valid_idx, active_out)
        else:
            out_flat = active_out
        return out_flat.view(B, T, D)
```

</details>

上述 `MoELayer` 结合了两种负载均衡手段：

1. **噪声门控**：训练时向路由 logits 添加标准差为 $\sigma = \text{Sigmoid}(W_{\text{noise}}x)$ 的正态随机噪声，轻微扰动 Top-$k$ 选择以增强专家多样性、分散负载。
2. **容量限制**：设单专家最大容量 $C_{\text{expert}} = \lceil (\frac{N \cdot k}{E}) \times \text{capacity\_factor} \rceil$（Top-$k$ 时每个 token 产生 $k$ 次分配，故容量按 $k$ 等比例放大）；超额分配会被丢弃以稳定计算耗时，但过多丢弃会造成语义缺失、拖慢收敛。

**第四步：构建完整的 Transformer 板块**

每个 Block 采用 Pre-LN 结构串联自注意力与 FFN/MoE 两个子层（对应图 9），按 `use_moe` 灵活切换：

```python
# TransformerBlock.forward：Pre-LN 残差结构 + 按层切换 MoE / FFN
def forward(self, x, mask=None):
    # 子层 1：LayerNorm -> Self-Attention -> Dropout -> 残差连接
    x = x + self.dropout(self.attn(self.ln1(x), mask=mask))

    # 子层 2：按 use_moe 选择稀疏 MoE 或稠密 FFN
    if self.use_moe:
        x = x + self.dropout(self.moe(self.ln2(x), mask=mask))
    else:
        x = x + self.dropout(self.ffn(self.ln2(x)))
    return x
```

<details>
<summary>展开查看完整可运行代码：TransformerBlock（约 46 行）</summary>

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

**第五步：简易LLM＋MOE模型**

主模型通过 `use_moe_layer_index` 按层索引选择性嵌入 MoE，并在输出端与词嵌入共享权重：

```python
# MiniMoELLModel 核心装配与前向流程
for i in range(n_layers):
    self.layers.append(
        TransformerBlock(
            d_model=d_model, nhead=nhead, d_ff=d_ff,
            use_moe=(i in use_moe_layer_index), moe_params=moe_params,
        )
    )
self.lm_head.weight = self.tok_emb.weight  # Embedding 与输出头权重共享

def forward(self, idx, mask=None):
    pos = torch.arange(idx.size(1), device=idx.device).unsqueeze(0)
    x = self.tok_emb(idx) + self.pos_emb(pos)
    for blk in self.layers:
        x = blk(x, mask=mask)
    return self.lm_head(self.ln_f(x))  # Pre-LN 末端归一化后投影至词表
```

<details>
<summary>展开查看完整可运行代码：MiniMoELLModel（约 55 行）</summary>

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
        self.vocab_size = vocab_size      # 词汇表大小，不用考虑特殊token的预测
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

        # LayNorm+输出层，共享embedding权重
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

*整体结构：`Token/Pos Embedding → Transformer Layers（含因果自注意力与 MoE/FFN） → LayerNorm → lm_head`；自回归注意力必须施加下三角因果掩码，防止预测下一 token 时泄露未来信息。*

> **为何在 `lm_head` 前加最终 LayerNorm？**
>
> Pre-LN 残差主干经多层累加后激活尺度易漂移；在投影到词表前对每个 token 的 `d_model` 维特征做层归一化，可统一数值分布、稳定训练（支持更大学习率），并帮助 `lm_head` 更准确地映射为 logits。

**以上是MoE在mini LLM应用的关键模块代码展示，完整可运行代码在[Mini LLM+MoE](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Mini%20LLM%2BMoE.py)**

---

## 5 DeepSeek的创新

### 5.1 DeepSeek V3的创新关键点

DeepSeekMoE 针对传统 MoE 的**知识混合**与**知识重复**问题，通过两项架构创新追求极致的专家专业化：

<div align="center">
  <img src="./images/5-11-DeepSeek专家细粒度拆分.png" alt="DeepSeekMoE结构示意图" width="800">
  <p><em>图 11. DeepSeekMoE结构示意图</em></p>
</div>

- **细粒度专家分割与恒定激活**：保持总专家参数量不变，将每个专家缩小为原规模的 $1/m$（如 0.25 倍），总专家数从 $N$ 扩至 $mN$，同时将每次激活数从 $K$ 扩至 $mK$，在**激活参数量与计算量大致不变**的前提下令组合空间呈指数级扩张。例如 $N=16$、激活 Top-2 仅有 $C_{16}^{2}=120$ 种组合；每专家拆为 4 份（共 64 专家、激活 8 个）后，组合数跃升至 $C_{64}^{8}=4,426,165,368$，极大增强路由器按需组建“专家联盟”的灵活性。
- **共享专家隔离**：在路由专家外设置 $K_s$ 个始终激活的共享专家以捕获通用知识，减少路由专家间的知识冗余并提升专业化分工。

<div align="center">
  <img src="./images/5-12-共享专家比例实验.png" alt="DeepSeekMoE 细粒度专家分割与共享专家隔离消融实验（总参数与激活参数相同）" width="800">
  <p><em>图 12. DeepSeekMoE 细粒度专家分割与共享专家隔离消融实验（总参数与激活参数相同）</em></p>
</div>

在总参数量与激活参数量恒定的消融实验（图 12）中，引入共享专家并进一步细分路由专家可持续提升多项基准性能；但切分越细，通信开销与路由稳定性挑战越大，需结合硬件与计算预算综合权衡。

此外，[论文](https://arxiv.org/pdf/2401.06066)在 2B 规模（64 个专家）下对比了共享专家数量对 Pile 验证集损失的影响：1、2、4 个共享专家对应的损失分别为 **1.808、1.806、1.811**，**1:3 比例（2 个共享 + 6 个激活路由专家）**略占优势，并在更大规模模型中得以沿用。

- **负载均衡演进**：DeepSeekMoE 早期采用专家级平衡损失 $L_{\text{ExpBal}}$（防止路由坍塌）与设备级平衡损失 $L_{\text{DevBal}}$（如 DeepSeekMoE 145B 与 DeepSeek-V2，用于平衡跨设备负载）；DeepSeek-V3 则取消专家级/设备级辅助损失，改用**无辅助损失（Auxiliary-Loss-Free）的动态偏置项**调节路由，并辅以极小权重的序列级平衡损失与节点受限路由。

**负载均衡方案演进：辅助损失 vs 无辅助损失动态偏置**

| 对比维度 | 传统辅助损失（Aux-Loss） | 无辅助损失动态偏置（DeepSeek-V3） |
| :--- | :--- | :--- |
| **调节机制** | 总损失中加入平衡正则项（如 $L_{\text{ExpBal}}$、$L_{\text{DevBal}}$） | 在路由打分上叠加**动态偏置项 $b_i$**（仅用于 Top-$k$ 选择，不进入加权输出） |
| **梯度影响** | 引入额外平衡梯度，易与语言建模主损失**目标冲突** | **无额外辅助梯度**，不干扰主任务优化方向 |
| **超参权衡** | 权重过大损害模型质量，过小则引发路由坍塌 | 按历史负载步进增减偏置，辅以**极小权重序列级平衡损失**防单序列极端失衡 |

> **混合精度跨节点通信（DeepSeek-V3）**：前向 dispatch 前将 MoE 上投影前的激活量化为 FP8 传输，反向时对 MoE 下投影前的激活梯度采用类似处理；而前向与反向的 **combine（合并回收专家输出）通信**保留 BF16 格式，以保证关键环节训练精度。简言之：**dispatch 通信用 FP8（省带宽），combine 通信保留 BF16（保精度）**。

---

### 5.2 DeepSeek V4的改进

DeepSeekMoE、DeepSeek-V3 等模型通常在前几层保留 Dense FFN（DeepSeekMoE 曾指出首层负载均衡收敛特别慢）。

[DeepSeek-V4 则将前 3 层 Dense FFN 替换为按 token ID 哈希路由的 Hash MoE 层](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)，在浅层引入稀疏性的同时规避了可学习路由收敛慢的问题。

*注：DeepSeek-V4 技术报告未给出该替换的具体动机分析。*

针对万亿参数 MoE 训练中的反复损失尖峰（DeepSeek 观察到尖峰始终与 MoE 层异常值相关，且路由机制本身会加剧异常值），DeepSeek-V4 引入了两项超越简单回滚的稳训策略：

- **前瞻路由**：解耦路由与主干的同步更新——利用 $\Delta t$ 步之前（步骤 $t - \Delta t$）的历史模型参数前向预计算并缓存步骤 $t$ 的专家分配；配合异步自动检测机制，仅在触发损失尖峰时回滚启用，稳定运行后再切回标准训练。经与计算及专家并行通信的流水线编排，激活期间额外耗时被控制在约 **20%**，叠加按需触发后整体开销近乎可忽略，且消除了损失尖峰而不损害最终性能。
- **SwiGLU 钳制**：将 `SwiGLU 的线性分量`钳制在 `[-10, 10]`、将`门控分量`上限钳制为 `10`，直接抑制激活异常值。

> 上述稳训方法已在工程中得到有效验证，但尚未形成完整理论基础，留待社区进一步研究。

**经典 MoE 代表架构演进对比**

| 代表架构 | 路由与专家结构 | 负载均衡 / 稳训方案 | 核心定位与特色 |
| :--- | :--- | :--- | :--- |
| **GShard** | **Top-2 TC** 路由，隔层替换 FFN | 辅助均衡损失 + 专家容量限制 | 早期大规模多语言稀疏 Transformer 扩展范式 |
| **Switch Transformer** | 简化为 **Top-1 TC** 可微门控 | 辅助均衡损失 + **选择性 FP32 路由** + 较小初始化 | 极简路由与数值稳训，降低通信与计算开销 |
| **DeepSpeed-MoE** | **PR-MoE 金字塔分布** + 固定 MLP 残差 | MoS 分阶段蒸馏 + 分层 All-to-All | 全栈系统与推理效率优化（压缩最高 **3.7×**） |
| **Mixtral 8×7B** | 每层 **8 选 2** 稀疏 FFN | 标准辅助均衡损失 | 总参 **46.7B** / 激活 **12.9B**，开源高效 MoE 标杆 |
| **DeepSeekMoE / V3** | **细粒度专家分割 + 共享专家隔离** | V3 改用**无辅助损失动态偏置** + FP8 Dispatch / BF16 Combine | 解决知识混合与重复，兼顾高专业化与训练效率 |
| **DeepSeek-V4** | **前 3 层 Hash MoE** 替代 Dense FFN | **前瞻路由** + **SwiGLU 钳制**（线性 `[-10, 10]`、门控上限 `10`） | 浅层规避路由慢收敛，抑制万亿参数损失尖峰 |

## 6 MoE与深度学习

**从固定分工到稀疏动态分工**

传统深度网络（如 CNN）通过不同卷积核逐层并行提取从边缘纹理到高层语义的层次特征，属于**隐式且固定**的分工；MoE 则借助条件路由实现**输入驱动、动态且稀疏**的模块化分工。

这在概念上与生物大脑按功能区局部激活的模块化机制直观相似，但工程实现并非一一对应——实际 MoE 系统仍需直面**专家负载均衡、路由器稳定性与分布式通信开销**等挑战。

**超大规模 MoE 的 RL 微调实践**

在超大规模 MoE 推理模型上，Mind Lab（Macaron AI）基于 `Kimi-K2`（总参数约 **1.04T**、激活约 **32.6B**）结合**混合并行与 LoRA 分片**（在 Dense 层与专家层挂载低秩适配器），以约全参数 RL **10%** 的 GPU 成本实现了稳定训练。

> **核心结论**：`大基座模型 + 小规模 LoRA` 的 RL 往往优于`小模型的全参数 RL`——该阶段 RL 受限于基座模型的**先验能力**，更强的基座能产出高质量训练轨迹，从而显著提升 RL 学习效率。

超大规模 MoE 做 RL 面临四大瓶颈：**路由不均衡**、**跨节点通信压力**、**多维并行布局复杂**（TP/PP/EP/SP）以及**训练-推理不一致**。对此，Mind Lab 团队（基于 Kimi-K2）采用了三项工程优化：

1. **混合并行设计**：合理编排多维并行切分，减少通信开销；
2. **截断重要性采样修正与路由回放（Routing Replay）**：重要性采样用于校正 rollout 推理引擎与训练后端之间的策略分布不一致（off-policy 偏移），路由回放在训练时重放 rollout 阶段的专家选择，避免路由路径分歧进一步放大策略偏移；
3. **自适应并行调度器**：根据实时 GPU 利用率、内存与步长时间动态调整 tensor、pipeline、专家与 sequence 并行策略。

> 上述结论基于 Kimi-K2 与特定任务，具有工程环境依赖，在其他模型或任务中需复现验证。

## 7 总结与测试题

### 7.1 课程总结

- **注意力与稀疏架构**：梳理了标准 Attention 的改进路径（Hybrid Attention、KDA、DSA）以及 MoE 的核心原理、主流路由机制（TC、EC、Hash/LSH）与负载均衡策略。
- **大规模稳训与前沿探索**：结合前沿实践，剖析了如何从**架构设计**（细粒度与共享专家、DeepSeek-V4 浅层 Hash MoE 与 SwiGLU 钳制）和**训练策略**（无辅助损失动态偏置、前瞻路由）两方面提升 MoE 训练稳定性；此外，Kimi K3、Nemotron 3 等模型正进一步探索 LatentMoE 等前沿方向。

### 7.2 测试题

1. 目前 标准Attention 的改进以及其对应的原理是什么？

2. 改进MoE中负载不均衡、训练不稳定的方法有哪些？

3. MoE相较于Dense模型的区别是什么，两种架构运用场景是什么？

4. 路由器的训练通常面临不可微分的优化难题和早期不稳定性，尤其容易导致专家负载不均衡。这种不均衡不仅影响训练效率，也阻碍每个专家形成稳定且专精的功能。那么，如何稳定路由器训练使其能够更好地区分各个专家的“特长”，成为`MoE`架构研究中的关键问题，也是提升模型性能和资源利用率的重要方向吗？

## 参考资料

- [减少计算消耗的万亿参数MoE调优](https://macaron.im/mindlab/research/building-trillion-parameter-reasoning-rl-with-10-gpus)
- [DeepSeek-MoE](https://arxiv.org/pdf/2401.06066)
- [DeepSeek-V3](https://arxiv.org/pdf/2412.19437)
- [Kimi研究的KDA架构](https://arxiv.org/pdf/2510.26692v2)
- [Nemotron 3 Super 120B A12B](https://arxiv.org/abs/2604.12374)
- [Kimi团队基于KDA实现的Kimi linear 48B A3B model](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/main/modeling_kimi.py)
- [FlashAttention 优化 Attention Kernel 提升 GPU 利用率、PagedAttention 改进 KV Cache 内存管理](https://datawhalechina.github.io/diy-llm/chapter6/chapter6_%E7%AC%AC%E5%85%AD%E7%AB%A0GPU%E5%92%8CGPU%E7%9B%B8%E5%85%B3%E7%9A%84%E4%BC%98%E5%8C%96.html)
- [Top-K TC](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Top-K%20TC.py)
- [Top-K EC](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Top-K%20EC.py)
- [辅助负载均衡](https://yangyutu.github.io/llm_book.github.io/docs/chapter_LLM_arch/LLM_moe_sparse_architectures.html)
- [容量控制 + expert capacity + overflow机制](https://mljourney.com/mixture-of-experts-moe-routing-algorithms-for-sparse-llms)
- [动态、无辅助损失的负载均衡](https://www.emergentmind.com/papers/2408.15664)
- [改善路由器、相似度保持路由](https://arxiv.org/abs/2506.14038)
- [改进专家结构、路由机制](https://arxiv.org/abs/2511.10971)
- [Hash Layers for Large Sparse Models (Roller et al., 2021)](https://arxiv.org/abs/2106.04426)
- [LSH-MoE: Communication-efficient MoE Training via LSH (Nie et al., 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/61674667d642ae52f6bb281bea90ee29-Paper-Conference.pdf)
- [Mini LLM+MoE](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Mini%20LLM%2BMoE.py)
- [DeepSeek V4则直接在浅层引入了3层Hash MoE（非学习路由）替代以往Dense层](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)
