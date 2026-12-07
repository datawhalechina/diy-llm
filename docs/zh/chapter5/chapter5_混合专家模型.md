# 第 5 章 混合专家模型（MoE）与注意力改进

随着模型规模与上下文窗口持续扩张，原始 Transformer 在长序列算力/访存与稠密参数计算量上的瓶颈日益突出。近年架构演进围绕**计算稀疏化**的两条主线展开：

- **注意力稀疏与线性化（扩展上下文）**：通过 [FlashAttention 优化 Attention Kernel 提升 GPU 利用率、PagedAttention 改进 KV Cache 内存管理](https://datawhalechina.github.io/diy-llm/chapter6/chapter6_%E7%AC%AC%E5%85%AD%E7%AB%A0GPU%E5%92%8CGPU%E7%9B%B8%E5%85%B3%E7%9A%84%E4%BC%98%E5%8C%96.html)、MLA 压缩 KV 缓存、Hybrid Attention 与稀疏注意力，压低长序列的计算与访存代价。
- **FFN 稀疏化（扩展模型容量）**：借助混合专家模型（MoE）按 token 动态激活少量专家，以近乎恒定的 FLOPs 将参数规模扩大一个数量级。

在 Agent、长上下文推理与复杂 Tool Use 场景驱动下，模型既需要超长窗口的高效交互，又需要超大参数容量承载跨领域知识，两条稀疏化路线正加速融合。

> **本章主线**：围绕「**如何在不线性增加计算量的前提下，把模型参数规模做大一个数量级？**」展开——先看第一条稀疏路线**注意力线性化与稀疏化**（Hybrid Attention、KDA、DSA，第 2 节）如何化解长上下文算力/访存瓶颈；再切入核心路线 **FFN 稀疏化（MoE）**，依次拆解稀疏激活直觉与**路由机制权衡**（Token-Choice / Expert-Choice / Hash，第 3.1 节）、经典变体与 **Dense vs MoE / Upcycling**（第 3.2–3.3 节），随后**从零手写可运行的 MoE-LLM** 完成端到端验证（第 4 节），最后深入工业级**工程落地难题**——细粒度+共享专家、负载均衡从辅助损失到无辅助损失动态偏置、万亿参数稳训与大规模 RL 实践（第 5–6 节）。

## 1 本章学习目标

读完本章后，应能清晰回答以下问题：

- 注意力变体（Hybrid Attention、KDA、DSA）分别如何降低长上下文的计算与显存开销，各自的核心权衡是什么？
- MoE 如何借助门控路由与稀疏激活解耦总参数量与计算量？TC、EC 与 Hash 路由分别面临什么权衡？
- 大规模 MoE 落地的核心瓶颈（负载倾斜、知识混合与重复、训练不稳定、Upcycling 与 RL 微调）有哪些主流解法，如何从零搭建极简 MoE-LLM？

## 2 Attention的改进方法

突破稠密 Transformer 瓶颈的第一条稀疏化路线聚焦于 Attention：随着序列长度 $n$ 增长，标准注意力的 $O(n^2 d)$ 计算开销与随长度线性累积的 KV Cache 率先成为长上下文的算力与访存瓶颈，且长距离下注意力分散与位置外推漂移会加剧建模退化（图 1）。

<div align="center">
  <img src="./images/5-1-注意力处理时间与上下文长度.png" alt="Attention处理时间与上下文长度的关系" width="800">
  <p><em>图 1. Attention处理时间与上下文长度的关系</em></p>
</div>

### 2.1 Hybrid Attention

设隐藏维度为 $d$、序列长度为 $n$，单个 Transformer 层中核心 Attention $\text{Softmax}\!\left(\dfrac{QK^\top}{\sqrt{d}}\right)V$ 的时间复杂度为：

$$O(n^{2}d + n^{2} + n^{2}d) = O(n^{2}d)$$

计入 Q/K/V/O 投影与 FFN 的 $O(nd^2)$ 后，单层总复杂度为 $O(n^2 d + n d^2)$，在 $n \gg d$ 时由 $O(n^2 d)$ 主导。相对地，线性注意力或状态空间模型（如 Mamba）将历史信息压缩至定长状态矩阵 $S_t \in \mathbb{R}^{d_k \times d_v}$ 递推：

$$S_{t}=S_{t-1}+k_tv_{t}^{\top}, \quad o_t=S_{t}^{\top}q_t$$

由于单步更新与读出与位置 $t$ 无关，整段序列复杂度降至 $O(nd^2)$（多头情形为 $O(n d d_h)$），推理显存从随 $n$ 线性增长的 KV Cache 降至常数级。

尽管如此，主流 LLM 仍未完全舍弃标准 Attention：一方面标准 Attention 依赖密集矩阵乘法、训练并行度高；另一方面定长状态会压缩丢失细粒度历史，在长程精确检索与复杂推理上弱于全局交互。**Hybrid Attention** 将二者混配，以少数全注意力层保精确回忆、多数线性层控算力与显存。

---

**开源模型中的混合注意力机制**

**1. Nemotron 3 Super**

继 Jamba、MiniMax-01/M1 后，Nemotron 3 Super、Kimi K3 等模型进一步将 Hybrid Attention 推向主流。

<div align="center">
  <img src="./images/5-2-混合注意力模型架构.png" alt="Nemotron 3 Super (120B-A12B)" width="800">
  <p><em>图 2. Nemotron 3 Super (120B-A12B)</em></p>
</div>

Nemotron 3 Super（总参 120B、激活 12B）交替堆叠 Mamba-2、标准 Attention 与 MoE 层，以线性层承载长序列吞吐，以稀疏分布的全注意力层补齐全局精确交互。

**2. KDA（Kimi Delta Attention）**

不同于直接混搭既有模块，Kimi 团队在 Gated DeltaNet（GDN）基础上提出 **KDA**，其状态更新形式为：

<div align="center">
  <img src="./images/5-3-KDA架构.png" alt="KDA" width="800">
  <p><em>图 3. KDA</em></p>
</div>

$$S_t=(I - \beta_t k_t k_{t}^{\top})\mathrm{Diag}(\alpha_{t})S_{t-1}+\beta_t k_t v_{t}^{\top}, \quad o_t = S_t^{\top} q_t$$

<div align="center">
  <img src="./images/5-4-KDA公式原理.png" alt="KDA的公式原理可视化" width="800">
  <p><em>图 4. KDA的公式原理可视化</em></p>
</div>

GDN 中同一注意力头共享标量遗忘门 $\alpha_t$，粒度偏粗；KDA 将其细化为逐通道对角衰减门 $\mathrm{Diag}(\alpha_t)$（配合动态更新门 $\beta_t$），使各维度按输入自适应控制遗忘速率，类似 RoPE 以多频旋转刻画多时间尺度位置依赖。

在 Kimi Linear 架构中，实验表明**线性层与全局全注意力层约 3:1** 的配比在性能与效率间平衡最佳（具体配比仍受模型规模、训练策略与硬件条件影响）。

---

### 2.2 DeepSeek Sparse Attention

与替换整层的 Hybrid Attention 不同，DeepSeek-V3.2 的 **DSA** 保留标准注意力形式，仅在其前端加入轻量级索引器，为每个查询 $q_t$ 筛选出最相关的 Top-$k$ 个 Key 集合 $\mathcal{S}_t$ 后再做完整 Attention：

$$I_{t,:} = f(q_t, K), \quad \mathcal{S}_t = \mathrm{TopK}(I_{t,:}, k), \quad \mathrm{Attention}(q_t, K_{\mathcal{S}_t}, V_{\mathcal{S}_t}) = \mathrm{Softmax}\!\left(\frac{q_t K_{\mathcal{S}_t}^{\top}}{\sqrt{d}}\right) V_{\mathcal{S}_t}$$

主模型核心注意力复杂度由此从 $O(n^2 d)$ 降至 $O(n k d)$（$k \ll n$；按 token 对数计即 $O(n^2) \to O(n k)$）。尽管索引器本身仍需 $O(n^2)$ 次打分，但其低精度与极小计算常数使长上下文整体开销显著下降。

<div align="center">
  <img src="./images/5-5-DeepSeek稀疏注意力.png" alt="DSA" width="800">
  <p><em>图 5. DSA</em></p>
</div>

训练上，DSA 从 128K 的 DeepSeek-V3.1-Terminus 检查点出发，采用两阶段继续预训练（128K 上下文）：

**阶段一：Dense Warm-up（稠密预热）**

保持主模型稠密注意力并冻结主干，仅训练索引器约 **1,000 步（2.1B tokens）**；以主模型各头注意力求和并经 L1 归一化的目标分布 $p_{t,:}$ 为教师，用 KL 散度对齐索引器分布：

$$\mathcal{L}^{I} = \sum_t D_{\mathrm{KL}}\!\left(p_{t,:} \,\Big\|\, \mathrm{Softmax}(I_{t,:})\right)$$

**阶段二：Sparse Training（稀疏训练）**

索引器初步对齐后，启用细粒度 Top-$k$ 选择（每 Query 选 **$k = 2048$** 个 Key 构成 $\mathcal{S}_t$），解冻主模型继续训练约 **15,000 步（943.7B tokens）**。

此阶段将索引器输入从计算图中断开（`detach`）以实现**解耦优化**：索引器仅由 $\mathcal{S}_t$ 上的 KL 散度更新，主模型仅由语言建模损失更新，避免早期误筛破坏主干注意力分布。

**注意力改进方案横向对比**

| 机制 | 核心注意力复杂度 | 推理 KV / 状态显存 | 核心权衡与代表模型 |
| :--- | :--- | :--- | :--- |
| **标准 Attention** | **$O(n^2 d)$** | 随 $n$ **线性增长**（KV Cache） | 全局精确交互、训练并行度高；长序列算力与显存开销大 |
| **线性注意力 / SSM** | **$O(n d^2)$**（多头 $O(n d d_h)$） | **常数级**（固定状态矩阵） | 长程高效、显存恒定；精确回忆与检索偏弱（Mamba、GDN、KDA） |
| **Hybrid Attention** | 线性与少数全局全注意力 $O(n^2 d)$ 混配 | **大幅缩减**（仅全注意力层存 KV） | 如 **3:1** 混配兼顾效率与精度；最优配比需实测（Nemotron 3、Kimi Linear） |
| **DSA 稀疏注意力** | 主注意力 **$O(n k d)$**（$k \ll n$） | 仍随 $n$ **线性存储**，按 Top-$k$ 稀疏读取（DeepSeek-V3.2 结合 MLA 压缩 KV） | 轻量索引器筛选 Top-$k$（**$k=2048$**）；需两阶段预热与解耦训练（DeepSeek-V3.2） |

缓解 Attention 的长序列开销后，参数占比最高、承担知识存储的稠密 FFN 成为扩容的核心瓶颈——将单一 FFN 稀疏化为条件激活的专家网络，便切入本章核心的 **MoE 架构**。

## 3 MoE原理分析

为在不线性增加单步计算量的前提下把模型参数规模推升一个数量级，MoE（混合专家模型）将 Transformer 中单一稠密 FFN 替换为多个并行专家，并由路由器为每个 token 仅激活少量专家（如 Top-1 或 Top-2）。

就像读者（token）在管理员（路由器）指引下直奔特定书架，模型单次前向仅付出少量**激活参数**的 FLOPs，却能调用庞大的**总参数**知识库（注：MoE 在大规模、数据与算力充足时优势显著，小规模或显存受限时未必优于同算力稠密模型）。

---

### 3.1 路由机制与负载均衡

路由器决定每个 token 激活哪些专家。工业界主流为基于可学习门控得分的 **Top-K 路由**，衍生出 **TC（Token Choice）** 与 **EC（Expert Choice）** 两种范式（早期强化学习离散路由因梯度方差大、开销高已少用）。

设共有 $N$ 个专家、输入为 $x$、门控权重为 $G_i(x)$、第 $i$ 个专家为 $E_i(\cdot)$，稀疏输出可统一写作：

$$y = \sum_{i \in \mathcal{T}} G_i(x) E_i(x)$$

路由分两步构建稀疏集合 $\mathcal{T}$：

- **打分与归一化**：经线性投影 $W_g$ 得路由 logits $h(x) = x W_g$，沿专家维度做 Softmax 得亲和度矩阵 $S = \mathrm{Softmax}(X W_g)$（注：TC 在 $k \ge 2$ 时也可先取 Top-$k$ 再 Softmax，但 $k=1$ 必须先对全部 $N$ 个专家做 Softmax，否则单元素 Softmax 恒为 1 会导致路由器梯度为零）。
- **稀疏选择**：**TC（行维度）**由每个 token 选得分最高的 $k$ 个专家；**EC（列维度）**则由每个专家从转置矩阵 $S^\top$ 中选取 Top-$C$ 个 token，因此单个 token 可能被 0 个、1 个或多个专家处理。

*注：可学习路由能否稳定奏效，关键在于输入表示已具备足够可分的语义结构，以支撑有意义的专家分工。*

<div align="center">
  <img src="./images/5-6-词元选择路由.png" alt="词元选择模式" width="800">
  <p><em>图 6. 词元选择模式</em></p>
</div>

**简易 MoE 的 Top-$k$ 词元选择（TC）核心实现**

每个 `Expert` 为标准两层 FFN；TC 路由器沿专家维度取 Top-$k$，并对专家输入与输出双向乘以 `mask`，以消除线性层 `bias` 对未选中 token 的污染：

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
            # expert_weight表示每个token在第i个Top-K选择上专家所占的权重，形状：[B]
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

**完整运行脚本见 [Top-K TC](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter5/Top-K%20TC.py)。**

以 `TC_MoE(dim=32, num_experts=10, k=2)` 编码 `"MoE是很强大的机制！"` 与 `"专家混合模型非常高效。"`，每条样本补齐至 33 字节，共 2×33 = 66 个字节级 token。

示例输出中 0–9 号专家处理次数依次为 `[13, 13, 16, 14, 9, 6, 20, 19, 18, 4]`（合计 132 = 66×2），可见各专家负载已出现明显倾斜。

<div align="center">
  <img src="./images/5-7-专家选择路由.png" alt="专家选择模式" width="800">
  <p><em>图 7. 专家选择模式</em></p>
</div>

**简易 MoE 的专家选择（EC）核心实现**

复用 `Expert`；与 TC 相反，EC 将打分矩阵转置为 `[num_experts, B_total]`，各专家沿 token 维度取 Top-$C$（代码中参数记为 `k`），并用可微 `scatter` 保留路由器梯度：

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

**完整运行脚本见 [Top-K EC](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter5/Top-K%20EC.py)。**

对同样 66 个字节 token 运行 `EC_MoE(dim=32, num_experts=10, k=2)`，0–9 号专家负载均为 2，但大量 token 一次未被选中（如 `'混', '合', '模', '型'` 对应字节）。

对照两段输出即可看清稀疏路由的根本权衡：**TC 保语义完整但易负载倾斜，EC 天然负载均衡但可能丢弃 token**。针对 TC 负载不均问题，社区发展出多类均衡与稳训策略：

| 策略 | 核心机制 | 特点与代表实践 |
| :--- | :--- | :--- |
| **[辅助负载均衡](https://yangyutu.github.io/llm_book.github.io/docs/chapter_LLM_arch/LLM_moe_sparse_architectures.html)** | 在总损失中加入正则项，约束各专家的 token 占比与路由概率趋于均匀 | **最经典方案**（Switch Transformer 等）；权重过大易干扰主任务 |
| **[容量控制 + Overflow](https://mljourney.com/mixture-of-experts-moe-routing-algorithms-for-sparse-llms)** | 通过 `capacity_factor` 设单专家上限，超额 token 走残差直通或备用路径 | 稳定单步计算延迟，防单点过载；容量过紧会引发 token 丢弃 |
| **[无辅助损失动态偏置](https://www.emergentmind.com/papers/2408.15664)** | 按历史负载动态调整各专家的路由偏置项，**不引入额外辅助梯度** | 路由更稳定、**不破坏主任务优化目标**（DeepSeek-V3 采用） |
| **[相似度保持路由](https://arxiv.org/abs/2506.14038)** | 约束语义相近的 token 路由至相近专家，同时保持全局均匀分布 | 减少重复路由与负载偏移，加速收敛 |
| **[正交/稳定路由参数化](https://arxiv.org/abs/2511.10971)** | 用正交基等更稳定的评分方式替代简单线性 logits | 缓解路由震荡与“死亡专家”，自然提升利用率 |
| **[共享 + 路由专家池](https://arxiv.org/pdf/2401.06066)** | 固定部分始终激活的**共享专家**处理通用知识，其余专家按路由专精 | 兜底语义覆盖、减少冗余（DeepSeekMoE 核心设计） |

除可学习路由外，**哈希（Hash）路由**（代表作 [Hash Layers（Roller et al., 2021）](https://arxiv.org/abs/2106.04426)）通过固定函数将 token 映射到专家，零路由训练开销且天然均衡。

<div align="center">
  <img src="./images/5-8-局部敏感哈希路由.png" alt="哈希路由" width="800">
  <p><em>图 8. 哈希路由</em></p>
</div>

若想免训练又保留局部相似性，可用 $p$-stable 局部敏感哈希（LSH）构建 $D$ 组固定随机投影（$a_i \in \mathbb{R}^d$、偏置 $b_i \in [0, \epsilon)$、桶宽 $\epsilon$）：

$$h_i(x) = \left\lfloor \frac{a_i^\top x + b_i}{\epsilon} \right\rfloor, \quad i = 1, \dots, D$$

哈希参数本身不经梯度更新，但路由结果随训练演化的嵌入 $x$ 动态变化，以概率方式兼顾负载均衡与弱语义局部性（相似 token 更易落入同桶）。

> **区分提示**：
> - 上式为**随机投影 + 标量量化** LSH，下文示例代码则采用更轻量的**随机超平面符号哈希**（取投影正负号编码为比特串），同属 LSH 家族但实现不同；
> - NeurIPS 2024 的 [LSH-MoE](https://proceedings.neurips.cc/paper_files/paper/2024/file/61674667d642ae52f6bb281bea90ee29-Paper-Conference.pdf) 则是另一思路：保留可学习路由器，用交叉多面体 LSH 聚类压缩 token 以降低 All-to-All 通信开销。

**基于 LSH 路由机制的简易 MoE 实现**

`LSHRouter` 将固定随机超平面注册为 `buffer`（免梯度），经符号位编码为整数桶再对专家数取模：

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
        hashes = (signs << torch.arange(self.n_hashes, device=x.device)).sum(dim=-1)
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
        hashes = (signs << torch.arange(self.n_hashes, device=x.device)).sum(dim=-1)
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

*示例以 `dim=16, num_experts=5` 打印字符哈希桶与专家负载，具体映射会随 embedding 训练演化。*

**MoE 主流路由机制对比**

| 路由机制 | 分配方式与可学习性 | 核心优势 | 主要短板与典型场景 |
| :--- | :--- | :--- | :--- |
| **Token-Choice（TC）** | Token 选 Top-$k$ 专家（**可学习**） | **语义覆盖完整**、默认不丢 token，适配自回归生成 | 易**负载倾斜**，需配合辅助损失/偏置；主流 LLM（Switch、DeepSeekMoE、Mixtral、Qwen 等） |
| **Expert-Choice（EC）** | 专家选 Top-$C$ token（**可学习**） | **天然负载均衡**、计算填充率高 | 部分 token 可能**不被任何专家选中**，自回归推理受限；Encoder 等场景较友好 |
| **Hash / LSH 路由** | 固定哈希映射（**免训练**） | **零路由训练开销**、天然均衡、通信成本低 | 语义分工能力弱；轻量 MoE 或浅层替代（如 **DeepSeek-V4 前 3 层**） |

尽管稀疏路由大幅扩展了模型容量，大规模 MoE 训练稳定性仍面临三大共性难题：

- **浅层表示非平稳**：浅层 token 表示在训练早期快速演化、语义未定型，导致路由器输入噪声大、分配方差高；
- **负载倾斜与死亡专家**：热门专家过载而冷门专家长期欠训练，最终退化为闲置的“死亡专家”；
- **条件路由的优化非平稳性**：Top-$K$ 离散决策引入高梯度方差，且路由路径随训练持续漂移，造成各步优化子目标与梯度流不断变化。

---

### 3.2 MoE变体

传统 MoE 在专家分工上常受两大结构性瓶颈制约：**知识混合**（单专家被迫消化跨领域异构 token，难以专精）与**知识重复**（多专家反复学习相同通用知识，参数冗余）。

第 5 节的 DeepSeekMoE 将从架构上根治这两类问题；在此之前，先看奠定现代工程基线的两类经典变体：

**1. DeepSpeed-MoE（系统与参数效率）**

- **PR-MoE 与 MoS 蒸馏**：以固定 MLP 配合专家残差纠错，并将更多专家集中在深层（金字塔分布）；随后经分阶段知识蒸馏（前期对齐教师分布、后期仅优语言建模损失防欠拟合），二者结合可将模型体积最高缩减 **3.7 倍**，推理速度反超同质量稠密模型。
- **并行与通信优化**：灵活组合专家并行、张量切片与数据并行，将 All-to-All 延迟复杂度由 $O(p)$ 降至 $O(p/L)$（$p$ 为 GPU 总数、$L$ 为张量切片并行度）；配合分层 All-to-All 与显式布局转换，使关键内核延迟下降 6 倍以上。

**2. Switch Transformer（极简路由与数值稳训）**

- **Top-1 可微门控与辅助损失**：每个 token 仅分派至得分最高的单个专家，并以全专家 Softmax 概率 $p_i(x)$ 加权输出（$y = p_i(x)E_i(x)$，图 9），既保路由器可微又大幅减少跨设备通信；配合经典辅助均衡损失约束负载均匀（$f_i$ 为专家 $i$ 分配到的 token 占比，$P_i$ 为平均路由概率，完全均衡（$f_i = P_i = 1/N$）时取值为 $\alpha$；在 $P_i$ 与 $f_i$ 同序或一致的理想条件下于均匀分布处取最小值 $\alpha$）：

  $$\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i \cdot P_i$$

- **容量溢流与稳训技巧**：单专家超容量 token 跳过专家计算、经残差直通下一层（仅保留残差梯度，不经专家支路反传）；主体采用 `bfloat16`、仅路由内部临时升至 `float32`（**选择性精度**），并缩小初始化尺度以压低早期梯度方差。*（注：常并提的 **Router Z-loss** $\mathcal{L}_z = \frac{1}{B}\sum_{i=1}^B(\log\sum_{j=1}^N e^{z_j^{(i)}})^2$ 由同一团队后续的 **ST-MoE**（Zoph et al., 2022）提出，其中 $z_j^{(i)}$ 为第 $i$ 个 token 对第 $j$ 个专家的路由 logit，用于惩罚 logits 幅度。）*

<div align="center">
  <img src="./images/5-9-混合专家模型变体.png" alt="Switch Transformer" width="800">
  <p><em>图 9. Switch Transformer</em></p>
</div>

架构顺序上，Switch Transformer 坚持 **Self-Attention → FFN/MoE**：自注意力必须先建立全局上下文并输出情境化表示，路由器才能精准分配专家；若颠倒顺序，非线性专家变换会先扭曲原始几何空间，反而削弱后续注意力建模。

---

### 3.3 混合专家与稠密模型

除算力与容量解耦外，各专家彼此独立的结构也天然适配多机多卡的**专家并行（EP）**；图 10 与下表归纳了 Dense 与 MoE 的核心取舍。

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

图示条件下 MoE 常比同算力稠密模型收敛更快。落地时存在**稠密→稀疏升级（Upcycling）**与**从零训练**两条路径，其临界点高度依赖路由与架构范式：

- **OLMoE（TC 路由，Decoder）**：从零训练约 **500–600B tokens**（约原稠密模型预训练预算的 **25%**）即反超 upcycled 模型——旧稠密权重对专家分化形成阻力，且新路由常在学习率衰减后才收敛。
- **Komatsuzaki 等人（EC 路由，Encoder-Decoder）**：从零训练需原稠密预算的约 **120%** 才追平 upcycled 模型；与 25% 的差异源于路由机制与编码/解码信息流不同。
- **工程权衡**：预算充足时从零训练更利于彻底专业化；算力受限且已有强稠密基座时，Upcycling 依然高性价比（如 **Qwen1.5-MoE** 以更少激活参数匹配了更大稠密模型）。

## 4 MoE的应用

明确了路由权衡与稠密/稀疏取舍后，本节先简要定位 MoE 的适用边界，再分五步从零手写一个可运行的极简 MoE-LLM，将掩码、噪声门控、容量截断与权重共享落到代码。

### 4.1 MoE与LLM

作为通用的条件计算框架，MoE 不仅用于 CNN、语音识别、推荐系统、RL 与多模态，在 LLM 中更以**按层替换 FFN** 的方式无缝嵌入 Transformer 主干，与因果自注意力、残差连接及 LayerNorm 协同工作。

### 4.2 简易MoE+LLM实现

**第一步：构建字节级分词器**

词表大小 `259 = 256 + 3`：0–255 对应单字节（单个中文字符按 UTF-8 占多个字节），256–258 为 `<bos>`、`<eos>`、`<pad>`。下面展示核心编码逻辑（完整版含批处理对齐 `batch_encode` 并返回 `lengths`）：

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

        # 将所有序列截断/填充到maxlen长度，强制对齐形成规则张量
        arr = [x[:maxlen] + [pad] * max(0, maxlen - len(x)) for x in encs]

        # 记录截断后序列的真实长度，用于Attention屏蔽[pad] Token
        lengths = torch.LongTensor([min(len(x), maxlen) for x in encs])

        # 经过填充对齐Token ID张量输入给模型，原始序列的真实长度张量用于Attention
        return torch.LongTensor(arr), lengths
```

</details>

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

上述 `MoELayer` 结合了两种轻量均衡机制：

- **噪声门控**：训练期向路由 logits 叠加标准差 $\sigma = \mathrm{Sigmoid}(W_{\text{noise}}x)$ 的正态随机噪声（经典 Shazeer 2017 用 Softplus，此处 Sigmoid 将标准差限定在 $(0, 1)$），通过轻微扰动 Top-$k$ 分散专家负载；
- **容量截断**：设单专家上限 $C_{\text{expert}} = \lceil \frac{N \cdot k}{E} \times \text{capacity\_factor} \rceil$（Top-$k$ 产生 $N \cdot k$ 次分配，故容量按 $k$ 放大），超额 token 丢弃以稳定计算耗时，但过度截断会损伤语义完整性。

**第四步：构建完整的 Transformer 板块**

每个 Block 沿用图 9 的 `Self-Attention → FFN/MoE` 子层顺序，并改用更利稳训的 **Pre-LN** 残差结构（区别于图 9 示意的 Post-LN），按 `use_moe` 灵活切换：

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

**第五步：组装简易 MoE-LLM 模型**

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
        self.vocab_size = vocab_size      # 词汇表大小（含特殊 token）
        self.d_model = d_model            # Token Embedding 维度

        # Token+位置编码（采用 std=0.02 常规缩放初始化，避免权重共享时初始 logits 过大导致 softmax 下溢）
        self.tok_emb = nn.Embedding(vocab_size, d_model) # Token嵌入层
        self.pos_emb = nn.Embedding(4096, d_model)        # 可学习的位置编码，最大上下文窗口长度限制为4096
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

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

        # LayerNorm + 输出层，共享 embedding 权重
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

> **为何在 `lm_head` 前加最终 LayerNorm？** Pre-LN 残差主干经多层累加后激活尺度易漂移；末端归一化统一各 token 的特征分布，既能支持更大学习率，也有助于 `lm_head` 稳定映射至词表 logits。

**完整可运行脚本见 [Mini LLM+MoE](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter5/Mini%20LLM%2BMoE.py)。**

---

## 5 DeepSeek的创新

手写 `MiniMoELLModel` 跑通了最小闭环，但扩展到百亿至万亿参数后，传统 MoE 仍卡在**知识混合与重复**、**辅助损失干扰主任务**及**超大规模训练失稳**三道工程难关——DeepSeek 系列正是围绕这三大痛点完成了架构与稳训演进。

### 5.1 DeepSeek V3的创新关键点

DeepSeekMoE 通过两项结构创新化解知识混合与知识重复，追求极致的专家专业化：

<div align="center">
  <img src="./images/5-11-DeepSeek专家细粒度拆分.png" alt="DeepSeekMoE结构示意图" width="800">
  <p><em>图 11. DeepSeekMoE结构示意图</em></p>
</div>

- **细粒度专家分割**：保持总参数不变，将单专家缩小至 $1/m$、专家总数扩至 $mN$、单次激活扩至 $mK$，在激活算力基本不变下令组合空间指数级扩张（如 $N=16$ 选 2 仅 $C_{16}^{2}=120$ 种；拆 4 份后 64 选 8 跃升至 $C_{64}^{8}=4,426,165,368$ 种）。
- **共享专家隔离**：常驻 $K_s$ 个始终激活的共享专家承接通用知识，减少路由专家间的参数冗余。

<div align="center">
  <img src="./images/5-12-共享专家比例实验.png" alt="DeepSeekMoE 细粒度专家分割与共享专家隔离消融实验（总参数与激活参数相同）" width="800">
  <p><em>图 12. DeepSeekMoE 细粒度专家分割与共享专家隔离消融实验（总参数与激活参数相同）</em></p>
</div>

恒定总参/激活参数的消融实验（图 12）表明，引入共享专家与更细粒度切分能持续提升多项基准性能；但切分越细，跨设备通信与路由稳训开销越大，需按硬件预算权衡。

在 [DeepSeekMoE 论文](https://arxiv.org/pdf/2401.06066)的 2B 规模（64 专家）对比中，1 / 2 / 4 个共享专家的 Pile 验证损失依次为 **1.808 / 1.806 / 1.811**，**1:3（2 共享 + 6 激活路由）**略优并在 16B/145B 模型中沿用。

**负载均衡演进**：从早期的专家级/设备级辅助损失（$L_{\text{ExpBal}}$、$L_{\text{DevBal}}$），DeepSeek-V3 演进为**无辅助损失动态偏置**——在 Sigmoid 亲和度 $s_{i,t}$ 上叠加偏置 $b_i$ 仅用于 Top-$K$ 选择，输出加权仍取无偏 $s_{i,t}$ 并按所选专家归一化（$g_{i,t} = g'_{i,t} / \sum_j g'_{j,t}$），每步过载减 $\gamma$、欠载加 $\gamma$，仅辅以极小权重序列级平衡损失与节点受限路由：

$$g'_{i,t} = \begin{cases} s_{i,t}, & s_{i,t} + b_i \in \mathrm{TopK}(\{s_{j,t} + b_j\}, K) \\ 0, & \text{其他} \end{cases}, \quad b_i \leftarrow b_i \mp \gamma$$

**辅助损失 vs 无辅助损失动态偏置对比**

| 对比维度 | 传统辅助损失（Aux-Loss） | 无辅助损失动态偏置（DeepSeek-V3） |
| :--- | :--- | :--- |
| **调节机制** | 总损失中加入平衡正则项（如 $L_{\text{ExpBal}}$、$L_{\text{DevBal}}$） | 路由打分叠加**动态偏置 $b_i$**（仅用于 Top-$K$ 选择，不进入加权输出） |
| **梯度影响** | 引入额外平衡梯度，易与语言建模主损失**目标冲突** | **无额外辅助梯度**，不干扰主任务优化方向 |
| **超参权衡** | 权重过大损质量、过小引发路由坍塌 | 按负载步进更新 $b_i \leftarrow b_i \mp \gamma$，辅以**极小权重序列级平衡损失** |

> **混合精度跨节点通信（DeepSeek-V3）**：前向 **dispatch**（MoE 上投影前激活）与反向 **dispatch**（MoE 下投影前激活梯度）均量化为 **FP8** 传输以省带宽；前向 **combine**（合并回收专家输出）与反向 **combine**（合并回收专家输入梯度）则保留 **BF16** 以守住关键精度。

---

### 5.2 DeepSeek V4的改进

DeepSeekMoE、DeepSeek-V3 等模型惯例在前几层保留 Dense FFN，以规避浅层可学习路由负载均衡收敛极慢的问题。

[DeepSeek-V4 则直接将前 3 层替换为按 token ID 映射的 Hash MoE](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)，在浅层引入稀疏性的同时彻底绕开路由慢收敛。

*注：DeepSeek-V4 技术报告未公开该替换的具体动机分析。*

针对万亿参数 MoE 训练中由异常值与路由放大引发的反复损失尖峰，DeepSeek-V4 提出两项超越简单回滚的稳训策略*（工程有效，尚待完善理论基础）*：

- **前瞻路由**：用滞后参数（步骤 $t - \Delta t$）前向预计算并缓存步骤 $t$ 的专家分配，解耦路由与主干更新；仅在异步检测到损失尖峰时回滚启用、稳态后切回标准训练。经计算/通信流水线重叠，启用期额外耗时约 **20%**，按需触发使整体开销近乎可忽略。
- **SwiGLU 钳制**：将 SwiGLU 线性分量钳制在 `[-10, 10]`、门控分量上限钳制为 `10`，直接截断激活异常值。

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

走完预训练架构与稳训闭环，MoE 在更广义的模块化表示分工与后训练强化学习（RL）中同样带来新范式与新挑战。

**从固定分工到稀疏动态分工**：传统网络（如 CNN 卷积核）属于**隐式、固定**的层次分工，而 MoE 实现了**输入驱动、稀疏动态**的模块化计算——概念上呼应人脑分区激活，但工程上仍须直面负载均衡、路由稳定与通信成本约束。

**超大规模 MoE 的 RL 微调实践**：Mind Lab（Macaron AI）基于 `Kimi-K2`（总参约 **1.04T**、激活约 **32.6B**），在 Dense 与专家层挂载分片 LoRA 并协同混合并行，仅用全参数 RL 约 **10%** 的 GPU 成本完成稳定训练*（结论具环境依赖，迁移需复现验证）*。

> **核心洞见**：`大基座 + LoRA` 的 RL 常优于 `小模型全参数 RL`——强基座的先验能力可产出更高质量的采样轨迹，从而显著放大 RL 样本效率。

针对超大规模 MoE 做 RL 时的路由不均、跨节点通信、多维并行（TP/PP/EP/SP）复杂及训练-推理偏移四大瓶颈，该团队落地的核心解法包括：

- **混合并行与自适应调度器**：按实时 GPU 利用率、显存与步长动态编排 TP/PP/EP/SP 切分，压低通信等待；
- **截断重要性采样 + 路由回放（Routing Replay）**：前者校正 rollout 推理引擎与训练后端的策略分布偏移，后者在训练期重放 rollout 专家选择，防止路由路径分歧放大 off-policy 误差。

## 7 总结与测试题

### 7.1 课程总结

- **两条稀疏主线与核心直觉**：面对长上下文与参数扩容瓶颈，先借 Hybrid Attention、KDA 与 DSA 压缩 Attention 复杂度与 KV 显存，再以 MoE 稀疏化 FFN，在不线性增算的前提下将参数容量推升一个数量级。
- **路由权衡与代码闭环**：对比了 TC（保语义/易倾斜）、EC（天然均衡/易丢 token）与 Hash/LSH（免训练/低开销）三类路由及 Upcycling 取舍，并从零搭建 `MiniMoELLModel` 验证因果掩码、噪声门控与容量截断。
- **工程演进与前沿探索**：串联了从 Switch/DeepSpeed-MoE 到 DeepSeekMoE/V3（细粒度+共享专家、无辅助损失动态偏置、FP8 Dispatch/BF16 Combine）、DeepSeek-V4（浅层 Hash MoE、前瞻路由、SwiGLU 钳制）及 Kimi-K2 低成本 RL 的完整工程演进；此外，Kimi K3、Nemotron 3 等正进一步探索 LatentMoE 等前沿方向。

### 7.2 测试题

1. 标准 Attention 的主要改进路线（Hybrid Attention、KDA、DSA）各自的核心原理与算力/显存权衡是什么？

2. 缓解 MoE 负载不均衡与训练不稳定的代表性方法有哪些？对比辅助损失与无辅助损失动态偏置的差异。

3. MoE 与 Dense 模型在计算、显存、分布式扩展及适用场景上有何本质区别？何时适合采用 Upcycling？

4. 为什么 MoE 路由器在训练早期容易不稳定并导致负载倾斜？结合选择性精度、Router Z-loss、前瞻路由与浅层 Hash MoE，总结稳定路由器训练的核心思路。

## 参考资料

- [减少计算消耗的万亿参数MoE调优](https://macaron.im/mindlab/research/building-trillion-parameter-reasoning-rl-with-10-gpus)
- [DeepSeek-MoE](https://arxiv.org/pdf/2401.06066)
- [DeepSeek-V3](https://arxiv.org/pdf/2412.19437)
- [Kimi研究的KDA架构](https://arxiv.org/pdf/2510.26692v2)
- [Nemotron 3 Super 120B A12B](https://arxiv.org/abs/2604.12374)
- [Kimi团队基于KDA实现的Kimi linear 48B A3B model](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/main/modeling_kimi.py)
- [FlashAttention 优化 Attention Kernel 提升 GPU 利用率、PagedAttention 改进 KV Cache 内存管理](https://datawhalechina.github.io/diy-llm/chapter6/chapter6_%E7%AC%AC%E5%85%AD%E7%AB%A0GPU%E5%92%8CGPU%E7%9B%B8%E5%85%B3%E7%9A%84%E4%BC%98%E5%8C%96.html)
- [Top-K TC](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter5/Top-K%20TC.py)
- [Top-K EC](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter5/Top-K%20EC.py)
- [辅助负载均衡](https://yangyutu.github.io/llm_book.github.io/docs/chapter_LLM_arch/LLM_moe_sparse_architectures.html)
- [容量控制 + expert capacity + overflow机制](https://mljourney.com/mixture-of-experts-moe-routing-algorithms-for-sparse-llms)
- [动态、无辅助损失的负载均衡](https://www.emergentmind.com/papers/2408.15664)
- [改善路由器、相似度保持路由](https://arxiv.org/abs/2506.14038)
- [改进专家结构、路由机制](https://arxiv.org/abs/2511.10971)
- [Hash Layers for Large Sparse Models (Roller et al., 2021)](https://arxiv.org/abs/2106.04426)
- [LSH-MoE: Communication-efficient MoE Training via LSH (Nie et al., 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/61674667d642ae52f6bb281bea90ee29-Paper-Conference.pdf)
- [Mini LLM+MoE](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter5/Mini%20LLM%2BMoE.py)
- [DeepSeek V4则直接在浅层引入了3层Hash MoE（非学习路由）替代以往Dense层](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)
