# 第 10 章 推理

`Inference`（推理）是大语言模型将训练阶段习得的知识转化为实际能力的唯一环节。无论是智能问答、代码补全，还是 Claude Code、Codex、WorkBuddy 等新一代 Agent 开发工具，底层能力都建立在持续的 LLM 推理之上。

<div align="center">
  <img src="./images/10-1-Inference工作示意图.png" alt="Inference工作示意图" width="800">
  <p><em>图 1. Inference工作示意图</em></p>
</div>

在 Agent 场景中，单个复杂任务往往需要多轮规划、调用工具、执行代码与反思修正，推理延迟会逐轮累积。因此，现代 LLM 的竞争已不仅是“回答得是否正确”，更是“回答得是否足够快、足够经济”。

> **本章主线**：围绕「大模型推理为何慢且贵，如何从数学瓶颈到算法/系统全面突破显存带宽墙？」展开——先厘清**推理指标与双阶段本质**（算力受限的 Prefill vs 显存带宽受限的 Decode）→ 用 **KV Cache 与算术强度量化分析**精准定位瓶颈，导出 GQA/MQA 与 Continuous Batching 的收益上限 → 再沿**架构与输入级减负**（线性/混合注意力、SSM、扩散 LM 与提示词/视觉压缩）压缩计算与访存总量 → 最终落到**解码并行加速前沿**（无损推测解码 → 有损推测级联 → DeepSeek-V3 / Gemma 4 多词元预测 MTP）。

## 1 本章学习目标

围绕上述主线，读完本章后应能够完整回答以下五个核心问题：

- **性能指标**：TTFT、ITL/TPOT、E2E Latency 与 Throughput 分别衡量什么？为什么高吞吐不能简单等同于低延迟？
- **训练 vs 推理**：二者在输入来源、并行方式、显存构成和硬件瓶颈上有何本质差异？为何训练可全序列并行，而自回归推理必须逐 token 生成？
- **双阶段与算术强度**：KV Cache 如何避免重复计算又成为长上下文负担？如何用 FLOPs、HBM 访存量与算术强度判断 compute-bound 与 memory-bound，并推导 GQA/MQA 与 Continuous Batching 的收益上限？
- **架构与输入减负**：提示词/视觉压缩、线性混合注意力、SSM 与扩散语言模型分别针对哪类瓶颈，作出了什么精度或一致性取舍？
- **并行解码前沿**：推测解码、推测级联以及 DeepSeek-V3 / Gemma 4 的 MTP 如何在并行度、分布无损性与延迟–吞吐权衡上突破逐 token 串行壁垒？

## 2 推理与训练

要看清大模型推理为何慢且贵，必须先对比训练与推理在计算范式与硬件瓶颈上的根本分野——训练塑造能力且受限于算力，推理交付能力却受限于显存容量与带宽。

### 2.1 推理与训练的差异

训练与推理的单步预测在数学形式上完全一致，都是基于前文估计词表上的条件概率分布：

$$
P(\text{token}_i \mid \text{token}_1, \text{token}_2, \dots, \text{token}_{i-1})
$$

二者的本质分歧不在概率公式本身，而在于**$\text{token}_i$ 前文的来源（真实标签 vs 模型自生成）**、**时间维度能否并行**以及**主导硬件瓶颈**：

| 对比维度 | 训练阶段（Teacher-Forcing） | 推理阶段（自回归生成） |
| :--- | :--- | :--- |
| **$\text{token}_i$ 前文来源** | 来自已知真实标签（ground-truth）序列，输出仅用于算交叉熵损失，不喂回输入 | 来自模型先前自生成的 token 序列，每步预测结果必须喂回作为下一步输入 |
| **时间维度并行性** | 借助因果掩码将整段序列合并为大矩阵乘，一次前向并行计算所有位置 | 受自回归依赖限制必须逐 token 顺序生成（但单步内部矩阵运算仍在 GPU 并行） |
| **显存主要构成** | 模型参数 + 梯度 + 优化器状态 + 反向传播所需的中间激活 | 固定模型参数 + 随上下文长度线性膨胀的 **KV Cache** |
| **主导硬件瓶颈** | **算力（FLOPs）** 与多卡跨设备/同一设备内通信量 | **显存容量与 HBM 访存带宽** |

可以把自回归推理想象成写作文：每写一个新字都要回头翻阅前面所有写好的内容（每层缓存的 Key 与 Value）。随着上下文变长，这本“参考笔记”越来越厚，每次翻阅耗时飙升，GPU 算力反而在等待显存搬运中大量闲置。

> **为什么训练采用 Teacher-Forcing 而非喂回自生成 token？** 一方面，真实前文提供稳定明确的监督信号，避免早期预测偏差在隐藏状态中不断累积；另一方面，离散采样操作不可微，会破坏基于最大似然的逐位置损失计算与整段序列的并行前向/反向传播。

在自回归 [Transformer](https://www.bilibili.com/video/BV1TZ421j7Ke/?spm_id_from=333.1387.search.video_card.click&vd_source=17b9d3dcea2f2934b89c09ac53cc1d64) 架构下，两种前向计算流的差异如下：

```text
训练阶段（全序列并行，使用 ground-truth 前文）
输入：  x1        x2           x3              x4
      ┌─────┐   ┌────────┐   ┌───────────┐   ┌──────────────┐
前向：│f(x1)│   │f(x1,x2)│   │f(x1,x2,x3)│   │f(x1,x2,x3,x4)│  ← 一次前向并行计算
      └──┬──┘   └───┬────┘   └─────┬─────┘   └──────┬───────┘
输出：   y1         y2             y3               y4          (仅算 loss，不喂回输入)

推理阶段（自回归生成，逐 token 依赖模型生成的前文）
Step 1: y1 = f(x1)
Step 2: y2 = f(x1, y1)            ← 必须等待 Step 1 完成
Step 3: y3 = f(x1, y1, y2)        ← 必须等待 Step 2 完成
Step 4: y4 = f(x1, y1, y2, y3)    ← 必须等待 Step 3 完成
```

- **训练阶段**：借助因果掩码，所有位置 $y_i$ 可在一次前向中并行算出，条件为真实前文 $x_1 \dots x_i$（用于预测下一词 $x_{i+1}$），输出仅用于计算损失与反向传播。
- **推理阶段**：**时间维度严格串行，单步计算维度依然并行**——模型必须等上一步产出的 $y_{i-1}$ 喂回输入后才能推算下一步，但单步内部的注意力投影与 FFN 仍由 GPU 矩阵单元并行加速。

### 2.2 训练与推理的联系

尽管二者受不同瓶颈约束，却在模型生命周期中紧密咬合、互为因果：

- **训练塑造推理表现**：预训练数据、损失函数、SFT 与对齐策略的每一项选择，最终都体现在推理阶段的回答准确性、稳定性与一致性上。
- **推理反哺训练闭环**：离线评测、指令遵循验证乃至强化学习采样都离不开推理生成响应，并据此计算奖励或损失来驱动参数更新，推理贯穿训练全周期。
- **训练期架构锁定推理上限**：注意力形态（MHA/GQA/MLA）、参数规模、MoE 专家布局与 KV 压缩机制直接决定部署后的资源占用；同时，模型是否推理友好（如能否适配 FlashAttention、长上下文扩展与并行加速策略）必须在训练前预留结构空间，无法在推理阶段临时补救。

> **注**：FlashAttention 仍计算精确的全局注意力，只是把大型注意力矩阵切分为可在高速片上缓存处理的小块，以分块融合显著削减 HBM 读写，从而同时加速训练与推理。

## 3 推理原理分析

厘清了“训练受限于算力、推理受限于显存与带宽”的定性差异后，下面从核心服务指标出发，沿 Prefill/Decode 数据流与算术强度公式，对推理瓶颈展开定量剖析。

训练是一次性投入，推理则是持续发生的边际成本——OpenAI 每日生成逾 1000 亿词，Cursor 每日产出数十亿行被采纳代码，**推理已成为大模型算力支出的绝对主力**。评估推理性能需关注以下四个互补指标：

**推理核心指标速查表**

| 指标 | 定义与计算 | 主导阶段 | 核心优化方向 |
| :--- | :--- | :--- | :--- |
| **TTFT**（Time To First Token） | 从发出请求到看到第一个输出 token 的耗时 | 请求排队 + **Prefill** | 降低排队延迟、前缀缓存（Prefix Cache）、FlashAttention、提示词压缩 |
| **ITL / TPOT**（Inter-Token Latency / Time Per Output Token） | 首 token 之后相邻输出 token 的平均间隔 | **Decode** | 降低 HBM 访存开销（GQA/MQA、量化）、推测解码、MTP |
| **E2E Latency**（端到端延迟） | 从请求到达到完整响应结束的总耗时，近似 $\text{TTFT} + (N_{\text{out}} - 1) \times \text{ITL}$ | **Prefill + Decode** | 综合缩短首字响应并加快逐 token 生成速度 |
| **Throughput**（系统吞吐量） | 系统单位时间内处理或生成的总 token 数（tokens/s） | **多请求并发服务** | Continuous Batching、显存高效管理（PagedAttention）、并行扩展 |

> **核心提示**：**高吞吐量并不等于低延迟**。系统总体吞吐量可以很高（每秒产出大量 token），但单条请求仍可能因上下文过长、排队等待或分得带宽有限而响应缓慢；吞吐量衡量系统整体效率，延迟则直接决定单用户交互体验。

### 3.1 Transformer

<div align="center">
  <img src="./images/10-2-Transformer推理过程.png" alt="Transformer推理过程" width="800">
  <p><em>图 2. Transformer推理过程</em></p>
</div>

在[自回归 Transformer](https://jax-ml.github.io/scaling-book/inference/) 推理中，核心优化思想是对已处理上下文避免重复前向计算，因此一次请求被划分为**预填充（Prefill）**与**逐步生成（Decode）**两个阶段：

<div align="center">
  <img src="./images/10-3-自回归Transformer推理.png" alt="自回归Transformer推理" width="800">
  <p><em>图 3. 自回归Transformer推理</em></p>
</div>

- **预填充（Prefill）阶段**：一次性并行处理用户输入的全部 prompt token，在每层、每个注意力头计算出对应的 Key 与 Value（$K, V$）存入 **KV Cache**，并用末尾位置产出首个预测 token。
- **生成（Decode）阶段**：每步仅将上一步生成的新 token 映射为 embedding，逐层计算其 $(Q_t, K_t, V_t)$ 并先将 $(K_t, V_t)$ 追加至本层 KV Cache，随后与包含自身在内的完整缓存 $K = K_{1:t}, V = V_{1:t}$ 计算缩放点积注意力：

$$
\text{Attention}(Q_t, K, V) = \text{softmax}\left(\frac{Q_t K^{\top}}{\sqrt{d_h}}\right)V
$$

注意力上下文向量经输出投影 $W_O$、残差连接与 FFN 逐层传递，最终经 LM Head 线性投影为词表维度的未归一化分数 **logits**，经 softmax 归一化并采样得到下一个 token，循环直至生成终止符或达到最大长度。

> **KV Cache 显存占用**：总字节数 $= 2 \times B \times L \times S \times H_{\text{kv}} \times d_h \times \text{单元素字节数}$（乘 2 对应 $K, V$ 两份；标准 MHA 下 $H_{\text{kv}} \cdot d_h = D$，GQA/MQA 下 $H_{\text{kv}} < H$，缓存体积同比缩小）。以 Llama-3 70B（$L=80, H_{\text{kv}}=8, d_h=128$，bf16 占 2 字节）为例，每新增 1 个 token 需存 $320\text{ KiB}$ KV Cache；单条 32K 上下文请求即占 $10\text{ GiB}$ 显存——若退回标准 MHA（$H_{\text{kv}}=64$），单请求缓存将暴涨至 $80\text{ GiB}$。

**为何 KV Cache 专属于因果自回归架构？** 自回归模式下，历史 token 的表示不会被未来 token 修改，其 $(K, V)$ 可永久安全复用；而以下两类架构与因果 KV Cache 存在本质差异：

- **双向注意力架构（如 BERT、掩码语言模型）**：任一位置变动都会改变全局 token 表示与 $QK^\top$ 权重，序列一经改动即需全量重算 $(K, V)$，无法复用因果 KV Cache。
- **全序列扩散模型（Diffusion Models）**：注意力在单次前向中对全部空间位置并行计算，且通常在每个去噪步重新计算；即便复用静态条件编码器的 KV，也不同于自回归中随序列持续增长的动态 KV Cache。

正因如此，GPT、LLaMA、DeepSeek 等主流生成模型普遍采用 decoder-only 自回归架构：双向注意力虽利于全局语义理解，但生成时需反复全序列重算、交互延迟极高；自回归架构虽牺牲了即时回改能力，却以 KV Cache 复用换来了高效流式生成与优异的训练扩展性。

这一因果不变性还直接催生了**前缀缓存（Prefix Cache）**：在多轮对话或共享长系统提示词的场景中，相同前缀只需在首次 Prefill 计算一次 $(K, V)$，后续请求直接命中复用，即可省去大量重复预填充并显著压低 TTFT。

---

**LLM 自回归推理简易代码实现（核心逻辑）**

下面摘取 Prefill 写入与 Decode 增量追加 KV Cache 的核心循环：

```python
# 1. Prefill：一次性将全部前缀写入 KV Cache，并用末尾 token 的 q 计算首个预测
X_prefill = E[ids]
K_cache, V_cache = X_prefill.copy(), X_prefill.copy()   # 简化假设: Q = K = V = embedding
att_weights = softmax((K_cache @ X_prefill[-1]) / np.sqrt(d_model))
logits = (X_prefill[-1] + 0.2 * (att_weights @ V_cache)) @ W_lm
ids.append(int(np.argmax(softmax(logits))))

# 2. Decode：每步仅计算新 token 的 Q/K/V，先追加至缓存再与完整历史缓存做注意力
for step in range(1, max_new_tokens):
    if id2token[ids[-1]] == "<EOS>":
        break
    x = E[ids[-1]]
    K_cache, V_cache = np.vstack([K_cache, x]), np.vstack([V_cache, x])
    att_weights = softmax((K_cache @ x) / np.sqrt(d_model))
    logits = (x + 0.2 * (att_weights @ V_cache)) @ W_lm
    ids.append(int(np.argmax(softmax(logits))))
```

运行输出：
```text
输入前缀: ['I', 'love']
[Prefill] KV Cache 长度=2 → 预测: deep (p=0.90)
  Attention 权重: [0.01 0.99]
[Decode 第 1 步] KV Cache 长度=3 → 预测: learning (p=0.89)
  Attention 权重: [0.01 0.15 0.85]
[Decode 第 2 步] KV Cache 长度=4 → 预测: <EOS> (p=0.88)
  Attention 权重: [0.1  0.13 0.04 0.74]

最终生成序列: I love deep learning <EOS>
```

<details>
<summary>展开查看完整可运行代码（81 行）</summary>

```python
import numpy as np

# 词表
vocab = ["I", "love", "deep", "learning", "<EOS>"]
token2id = {w: i for i, w in enumerate(vocab)}
id2token = {i: w for i, w in enumerate(vocab)}
vocab_size = len(vocab)

# embedding 维度
d_model = 8
np.random.seed(42)
E = np.random.randn(vocab_size, d_model)

# 为便于演示，手工构造词表转移目标并用伪逆生成玩具输出头 W_lm（非真实训练权重）
toy_targets = np.array([
    [0.0, 3.0, 0.0, 0.0, 0.0],   # I -> love
    [0.0, 0.0, 3.0, 0.0, 0.0],   # love -> deep
    [0.0, 0.0, 0.0, 3.0, 0.0],   # deep -> learning
    [0.0, 0.0, 0.0, 0.0, 3.0],   # learning -> <EOS>
    [0.0, 0.0, 0.0, 0.0, 0.0],   # <EOS> -> stop
])
W_lm = np.linalg.pinv(E) @ toy_targets

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

# Prefill + Decode（KV Cache 演示）
def generate_kv_readable(prefix, max_new_tokens=10):
    print(f"输入前缀: {prefix}")
    ids = [token2id[w] for w in prefix]

    # 1. Prefill 阶段：一次性将全部前缀 token 写入 KV Cache
    X_prefill = E[ids]           # 形状: (len(prefix), d_model)
    K_cache = X_prefill.copy()   # 简化假设: Q = K = V = embedding
    V_cache = X_prefill.copy()

    # 使用前缀最后一个 token 的 Q 对完整前缀 KV Cache 做注意力计算
    x_last = X_prefill[-1]
    q = x_last
    att_scores = (K_cache @ q) / np.sqrt(d_model)
    att_weights = softmax(att_scores)
    context = att_weights @ V_cache

    # 残差融合注意力上下文后，经演示用 LM Head 输出词表 logits
    logits = (x_last + 0.2 * context) @ W_lm
    probs = softmax(logits)
    next_id = int(np.argmax(probs))
    next_token = id2token[next_id]
    print(f"[Prefill] KV Cache 长度={len(K_cache)} → 预测: {next_token} (p={probs[next_id]:.2f})")
    print(f"  Attention 权重: {np.round(att_weights, 2)}")
    ids.append(next_id)

    # 2. Decode 阶段：每步仅计算新 token 的 Q/K/V，先追加至缓存再算注意力
    for step in range(1, max_new_tokens):
        if id2token[ids[-1]] == "<EOS>":
            break
        x = E[ids[-1]]
        q = k = v = x

        # 先将当前 token 的 (k, v) 追加到 KV Cache
        K_cache = np.vstack([K_cache, k])
        V_cache = np.vstack([V_cache, v])

        # 再用当前 q 与包含自身在内的完整 KV Cache 计算注意力
        att_scores = (K_cache @ q) / np.sqrt(d_model)
        att_weights = softmax(att_scores)
        context = att_weights @ V_cache

        logits = (x + 0.2 * context) @ W_lm
        probs = softmax(logits)
        next_id = int(np.argmax(probs))
        next_token = id2token[next_id]
        print(f"[Decode 第 {step} 步] KV Cache 长度={len(K_cache)} → 预测: {next_token} (p={probs[next_id]:.2f})")
        print(f"  Attention 权重: {np.round(att_weights, 2)}")
        ids.append(next_id)

    print("\n最终生成序列:", " ".join(id2token[i] for i in ids))

# 测试多 token 前缀
generate_kv_readable(["I", "love"])
```

</details>

> 说明：该玩具示例用手工构造的 `W_lm` 与贪心解码（`argmax`）演示 Prefill 一次性写入前缀 KV、Decode 逐 token 追加缓存并与历史 KV 计算注意力的完整数据流；真实模型则通过大规模训练学习多层投影与输出头权重。

面对长上下文下 KV Cache 的显存与带宽压力，业界在注意力结构上主要沿两条路线演进：

- **KV 压缩与稀疏变体**：通过减少 KV 头数、低秩投影或稀疏窗口压低缓存规模，例如 [MQA、GQA、MLA、稀疏注意力与 DSA](https://github.com/xuhu0115/CS336-Chinese-co-construction/blob/main/docs/chapter4/chapter4_%E7%AC%AC%E5%9B%9B%E7%AB%A0%E8%AF%AD%E8%A8%80%E6%A8%A1%E5%9E%8B%E6%9E%B6%E6%9E%84%E5%92%8C%E8%AE%AD%E7%BB%83%E7%9A%84%E6%8A%80%E6%9C%AF%E7%BB%86%E8%8A%82.md)。
- **线性与全局混合注意力**：例如 **MiniMax-01** 每 7 层线性注意力（Lightning Attention）插入 1 层全局 Softmax 注意力（共 80 层），以及第 5 章介绍的 **Kimi Linear 的 KDA**。

<div align="center">
  <img src="./images/10-4-MINMAX混合注意力机制.png" alt="MiniMax-01 混合注意力机制" width="800">
  <p><em>图 4. MiniMax-01 混合注意力机制</em></p>
</div>

**线性注意力**借助核映射 $\phi(\cdot)$ 将点积 Softmax 线性化，利用矩阵结合律递归维护定长状态矩阵 $S = \sum \phi(K)^\top V$，摆脱膨胀的 KV Cache。以单头特征维度 $d$ 计：

- **标准 Softmax 注意力（带 KV Cache）**：单步解码复杂度随序列长度 $n$ 增长为 $O(nd)$，整段累计 $O(n^2 d)$。
- **线性注意力（递归更新状态）**：单步计算恒为与长度无关的 $O(d^2)$，整段累计 $O(n d^2)$。

<div align="center">
  <img src="./images/10-5-推理时间对比.png" alt="推理时间对比" width="800">
  <p><em>图 5. 推理时间对比</em></p>
</div>

不过，自回归生成绝不能直接右乘全局 $\phi(Q)(\sum \phi(K)^\top V)$，否则前序位置会混入未来信息；推理时必须通过**前缀逐步累加**增量更新状态 $S$ 与归一化项 $Z$ 来严守因果律（训练与 Prefill 期则可借助分块并行形式如 Lightning Attention 兼顾硬件吞吐）。

此外，纯线性注意力把变长历史压缩进固定大小的状态矩阵，在长上下文精确检索与回忆任务上易出现退化。因此，LLaMA 3、Qwen2.5、DeepSeek-V3 等主流开源模型仍未全面改用纯线性注意力，而是倾向探索**线性 + 全局的混合架构**。

<div align="center">
  <img src="./images/10-6-全局注意力机制 vs 线性注意力机制.png" alt="全局注意力机制 vs 线性注意力机制" width="800">
  <p><em>图 6. 全局注意力机制 vs 线性注意力机制</em></p>
</div>

**线性注意力机制的因果前缀累加对比（核心逻辑）**

```python
# ❌ 错误方式（非因果）：一次性右乘全局 K^T V，导致前序位置混入未来 token 信息
KV_all = phi(K).T @ V
Denominator = phi(Q) @ phi(K).sum(axis=0, keepdims=True).T
Y_wrong = (phi(Q) @ KV_all) / Denominator

# ✅ 正确方式（因果前缀累加）：逐步增量更新固定大小状态 S 与 Z，严格屏蔽未来
S, Z, Y_correct = np.zeros((d, d)), np.zeros((d, 1)), []
for i in range(L):
    ki, vi, qi = phi(K[i:i+1]).T, V[i:i+1].T, phi(Q[i:i+1]).T
    S += ki @ vi.T              # 仅累加当前及之前的 K^T V
    Z += ki                     # 仅累加当前及之前的归一化项
    Y_correct.append(((qi.T @ S) / (qi.T @ Z)).flatten())
Y_correct = np.array(Y_correct)
```

运行输出（线性注意力机制的影响）：
```text
错误方式 (包含未来信息)：
[[0.443 0.308]
 [0.418 0.324]
 [0.423 0.321]
 [0.461 0.297]
 [0.427 0.318]]

正确方式 (只用前缀)：
[[0.612 0.139]
 [0.435 0.265]
 [0.449 0.336]
 [0.44  0.337]
 [0.427 0.318]]

差异 (错误未添加累加 - 正确添加累加)：
       I -> [-0.169  0.169]  (L2=0.239)
    love -> [-0.017  0.059]  (L2=0.061)
    deep -> [-0.026 -0.016]  (L2=0.030)
learning -> [ 0.021 -0.04 ]  (L2=0.046)
   <EOS> -> [0. 0.]  (L2=0.000)
```

<details>
<summary>展开查看完整可运行代码（65 行）</summary>

```python
import numpy as np

# ---- 配置 ----
tokens = ["I", "love", "deep", "learning", "<EOS>"]
L = len(tokens)    # 序列长度 5
d = 2              # 特征维度
np.random.seed(42) # 设置随机种子以保证结果可复现

# 随机生成 Q, K, V 矩阵，形状都是 (L, d)
Q = np.random.rand(L, d)
K = np.random.rand(L, d)
V = np.random.rand(L, d)

# 核映射 φ(x)，这里用 ReLU 激活函数作为核函数的近似。
# 在线性注意力中，使用核函数来近似 softmax
# 目的是将标准注意力的二次复杂度 O(L^2 * d) 降低为关于序列长度线性的 O(L * d^2)
def phi(x):
    # ReLU
    return np.maximum(x, 0)

# ---- 错误方式：右乘 K^T V (包含未来信息、非因果计算) ----
# phi(K)是形状(L, d)的矩阵，phi(K).T是形状(d, L)的矩阵，V是形状(L, d)的矩阵
KV_all = (phi(K).T @ V)

# 计算输出 Y
# 分子：phi(Q) (L, d) 乘以 KV_all (d, d) 得到 (L, d)，这是未经归一化的 Attention 结果。
Numerator = phi(Q) @ KV_all

# 计算全局归一化因子 Z
# 这里的归一化因子 Z 也是全局计算的，没有考虑因果性。
Denominator = phi(Q) @ phi(K).sum(axis=0, keepdims=True).T

# Y_wrong：最终结果 (L, d)，每一行 Y_wrong[i] 都受到了整个序列 K 和 V 的影响
Y_wrong = Numerator / Denominator
print("错误方式 (包含未来信息)：")
print(np.round(Y_wrong, 3))

# ---- 正确方式：前缀累加器 (只用前缀、因果计算) ----
# 这种方式是自回归模型在推理时应采用的线性注意力计算方法。
S = np.zeros((d, d))
Z = np.zeros((d, 1))
Y_correct = []

# 遍历序列中的每一个位置 i
for i in range(L):
    # 取出当前位置 i 的 K, V, Q 向量，并应用核映射，形状均为 (d, 1)
    ki, vi, qi = phi(K[i:i+1]).T, V[i:i+1].T, phi(Q[i:i+1]).T

    # 增量更新 S 和 Z：仅包含当前及之前的前缀信息，确保不会看到未来内容
    S += ki @ vi.T
    Z += ki

    # 计算当前位置 i 的输出 y_i，形状为 (1, d)
    y_i = (qi.T @ S) / (qi.T @ Z)
    Y_correct.append(y_i.flatten())

Y_correct = np.array(Y_correct)
print("\n正确方式 (只用前缀)：")
print(np.round(Y_correct, 3))

# ---- 对比差异 ----
diff = Y_wrong - Y_correct
print("\n差异 (错误未添加累加 - 正确添加累加)：")
for tok, row in zip(tokens, diff):
    print(f"{tok:>8s} -> {np.round(row, 3)}  (L2={np.linalg.norm(row):.3f})")
```

</details>

对比结果直观量化了“偷看未来”带来的编码偏差：

- **前 $L-1$ 个位置（`I`、`love`、`deep`、`learning`）**：因混入未来 token 信息，均与因果前缀累加存在非零偏差；由于不同未来项的贡献可部分抵消，中间位置偏差不一定单调递减（如 `learning` 的 `0.046` 大于 `deep` 的 `0.030`）。
- **末尾 token `<EOS>`**：不存在任何未来 token，两种方式输出完全一致，差异严格为零（`[0. 0.]`）。

---

### 3.2 分析算术强度

前文说明了数据为何会被缓存或搬运，而**算术强度（Arithmetic Intensity, AI）**进一步用数学指标量化 `kernel` 的计算密集程度，直接判定瓶颈究竟是 compute-bound 还是 memory-bound：

$$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes Transferred}}$$

- **FLOPs**：浮点运算总量，矩阵乘中的一次乘加操作计为 `2 FLOPs`；
- **Bytes Transferred**：kernel 执行时与 **HBM** 之间读取和写回的总字节数（下文统一按 **bf16，每元素 2 字节** 计）。

按 Roofline 模型，硬件存在一个决定瓶颈切换的**算力带宽比（拐点）**——例如 NVIDIA H100 SXM 的 BF16 稠密峰值算力约 $989\text{ TFLOPS}$、HBM3 带宽约 $3.35\text{ TB/s}$，拐点约 $295\text{ FLOPs/Byte}$。

当 kernel 的算术强度低于该拐点时受限于显存带宽（memory-bound），高于该拐点时则受限于计算能力（compute-bound）。

单次矩阵乘 kernel 的片上数据流动与复用路径可抽象如下：

```text
HBM → L2 Cache → L1 Cache / Shared Memory → Registers → Tensor Core
      ↑                                                    ↓
      └────── L2/L1/Shared Memory/Registers 中的数据复用 ────┘
输出：Registers → L1/L2 → HBM
```

实际片上复用取决于 tiling、算子融合与缓存命中率；为统一建模，下文以 **HBM 读写总量** 作为主要访存口径（FlashAttention 等融合算子正是通过省去中间张量的 HBM 读写来拉高 AI）。

**符号定义**

- **$B$**：批大小（batch size），单次并发处理的序列数；
- **$D$**：隐藏层维度（token embedding 维度）；
- **$T$**：当前前向处理的 token 数（Prefill 阶段为输入 prompt 长度，Decode 阶段为 $1$）；
- **$S$**：上下文总长度（Prefill 阶段 $S = T$；Decode 阶段为 KV Cache 中已累积的全部上下文长度）；
- **$F$**：FFN 中间维度（标准 FFN 通常为 $4D$，SwiGLU 常约 $\frac{8}{3}D$）；
- **$H, H_{\text{kv}}$**：Q 的注意力头数与 KV 头数（MHA 时 $H_{\text{kv}} = H$，GQA/MQA 时 $H_{\text{kv}} < H$）。

下面将 Transformer 单层拆分为 **MLP** 与 **Attention** 两部分逐项推导。

**① MLP 部分**

输入张量 $(B, T, D)$ 通常先展平为 $(BT, D)$ 再执行 GEMM。

- **a. SwiGLU 及门控 GLU 变体（3 个权重矩阵）**：$\text{SwiGLU}(x) = \text{Swish}(xW_{\text{gate}}) \odot (xW_{\text{up}})$，$\text{MLP}(x) = \text{SwiGLU}(x) \cdot W_{\text{down}}$，权重为 $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{D \times F}$ 与 $W_{\text{down}} \in \mathbb{R}^{F \times D}$。所有门控 GLU 变体均含 3 次矩阵乘，算力与访存口径相同。假设门控与上投影算子融合为一步、下投影为第二步，则中间激活 $BTF$ 在两步 GEMM 间写回与再读取各一次，加上输入/输出 $2BTD$ 与 3 个权重 $3DF$：

$$\text{FLOPs}_{\text{SwiGLU}} = 3 \times 2BTDF = 6BDFT$$

$$\text{Bytes Transferred}_{\text{SwiGLU}} = 2(2BTD + 3DF + 2BTF) = 4BDT + 6DF + 4BFT$$

$$\text{AI}_{\text{SwiGLU}} = \frac{6BDFT}{4BDT + 6DF + 4BFT} = \frac{BT}{\frac{2}{3}\frac{BT}{F} + 1 + \frac{2}{3}\frac{BT}{D}}$$

- **b. 标准 FFN（无门控，2 个权重矩阵）**：$\text{FFN}(x) = \text{ReLU}(xW_1) \cdot W_2$ 包含 2 次矩阵乘；沿用同样的两步 GEMM 访存口径（中间激活 $BTF$ 写回与再读取各一次，共 $2BTF$）：

$$\text{FLOPs}_{\text{FFN}} = 2 \times 2BDFT = 4BDFT$$

$$\text{Bytes Transferred}_{\text{FFN}} = 2(2BTD + 2DF + 2BTF) = 4BDT + 4DF + 4BFT$$

$$\text{AI}_{\text{FFN}} = \frac{4BDFT}{4BDT + 4DF + 4BFT} = \frac{BDFT}{BDT + DF + BFT}$$

- **MLP 极限结论**：将 $\text{AI}_{\text{SwiGLU}}$ 分子分母同除以 $6DF$ 即见规律——当 $D, F \gg BT$ 时，权重读取主导，二者均有 $\text{AI}_{\text{MLP}} \approx BT$；当 $BT \gg D, F$ 时，激活读写主导，算术强度饱和于 $\Theta(D)$ 常数上限（SwiGLU 为 $\frac{3DF}{2(D+F)}$，标准 FFN 为 $\frac{DF}{D+F}$）。

从数据复用看，Prefill 中 $BT$ 较大，权重 tile 可在大量 token 上充分复用；而 Decode 中每次仅有 1 个新 token，矩阵变窄，权重读取的固定成本难以摊薄。明确这一点后，下面转向结构更复杂的 **Attention**。

**② Attention 部分**

Attention 由**线性投影**（Q/K/V 与 $W_O$）和**核心注意力**（$QK^\top$ 与 $\text{Attn}\times V$）组成，记 $D_{\text{kv}} = (H_{\text{kv}}/H)\cdot D$。

**1. 线性投影部分**（假设 QKV 投影融合读取输入 $x$ 一次，核心注意力后再读取 $O_{\text{attn}}$ 并写回最终输出）：

- **a. MHA（$H_{\text{kv}} = H$，4 个 $D \times D$ 矩阵）**：需读输入 $x$（$BTD$）、读 4 个权重（$4D^2$）、写回 $Q,K,V$（$3BTD$），核心注意力后再读 $O_{\text{attn}}$（$BTD$）并写回输出（$BTD$）：

$$\text{FLOPs}_{\text{proj, MHA}} = 4 \times 2BTD^2 = 8BTD^2$$

$$\text{Bytes Transferred}_{\text{proj, MHA}} = 2(BTD + 3BTD + BTD + BTD + 4D^2) = 12BDT + 8D^2$$

$$\text{AI}_{\text{proj, MHA}} = \frac{8BTD^2}{12BDT + 8D^2} = \frac{2BTD}{3BT + 2D}$$

- **b. GQA/MQA（$H_{\text{kv}} < H$）**：$W_K, W_V$ 缩为 $D \times D_{\text{kv}}$，QKV 写回量缩为 $BTD + 2BTD_{\text{kv}}$，权重总量为 $2D^2 + 2DD_{\text{kv}}$，加上其余 $3BTD$ 激活读写：

$$\text{FLOPs}_{\text{proj, GQA}} = 2 \times 2BTD^2 + 2 \times 2BTD \cdot D_{\text{kv}} = 4BTD(D + D_{\text{kv}})$$

$$\text{Bytes Transferred}_{\text{proj, GQA}} = 2(4BTD + 2BTD_{\text{kv}} + 2D^2 + 2DD_{\text{kv}}) = 8BDT + 4BD_{\text{kv}}T + 4D(D + D_{\text{kv}})$$

$$\text{AI}_{\text{proj, GQA}} = \frac{4BTD(D + D_{\text{kv}})}{8BDT + 4BD_{\text{kv}}T + 4D(D + D_{\text{kv}})} = \frac{BTD(D + D_{\text{kv}})}{BT(2D + D_{\text{kv}}) + D(D + D_{\text{kv}})}$$

- **极限与收益**：$D_{\text{kv}} = D$ 时 GQA 公式精确退化为 MHA；$D \gg BT$ 时二者均近似 $BT$；$BT \gg D$ 时分别饱和于 $\frac{2}{3}D$ 与 $\frac{D(D+D_{\text{kv}})}{2D+D_{\text{kv}}}$。K/V 权重缩小不仅削减了权重读写与线性投影 FLOPs（如 $H_{\text{kv}}/H = 1/8$ 时总投影 FLOPs 减少 $43.75\%$），更核心的收益在于把 KV Cache 显存与带宽压低至 MHA 的 $H_{\text{kv}}/H$。

**2. 核心注意力部分**（$Q \in (B, H, T, d_h)$，$K, V \in (B, H_{\text{kv}}, S, d_h)$，$d_h = D/H$；假设采用 FlashAttention 类融合算子，不将 $T \times S$ 注意力分数矩阵写回 HBM）：

- **a. MHA**：两步核心矩阵乘的形状变换与浮点运算量分别为：
  - $QK^\top$：$(B, H, T, d_h) \times (B, H, d_h, S) \to (B, H, T, S)$，耗 $2BHTSd_h = 2BTSD$；
  - $\text{Attn}\times V$：$(B, H, T, S) \times (B, H, S, d_h) \to (B, H, T, d_h)$，耗 $2BHTSd_h = 2BTSD$。
  HBM 访存为读 $Q$（$BTD$）、读 $K,V$ Cache（$2BSD$）并写回输出（$BTD$）：

$$\text{FLOPs}_{\text{core, MHA}} = 4BTSD, \quad \text{Bytes Transferred}_{\text{core, MHA}} = 4BDT + 4BDS$$

$$\text{AI}_{\text{core, MHA}} = \frac{4BTSD}{4BDT + 4BDS} = \frac{TS}{T + S}$$

可见核心注意力的算术强度与隐藏维度 $D$ 无关，仅由序列长度决定。

- **b. GQA/MQA**：因 $Q$ 仍有 $H$ 个头，总 FLOPs 不变，仅 KV Cache 读取量缩为 $4BSD_{\text{kv}}$，直接抬高核心注意力的算术强度：

$$\text{Bytes Transferred}_{\text{core, GQA}} = 4BDT + 4BSD_{\text{kv}}, \quad \text{AI}_{\text{core, GQA}} = \frac{4BTSD}{4BDT + 4BSD_{\text{kv}}} = \frac{TS}{T + S \cdot (D_{\text{kv}}/D)}$$

合并线性投影与核心注意力（以 MHA 为例），整体注意力算术强度为：

$$\text{FLOPs}_{\text{Attention}} = 8BTD^2 + 4BTSD, \quad \text{Bytes}_{\text{Attention}} = 16BDT + 8D^2 + 4BDS$$

$$\text{AI}_{\text{Attention}} = \frac{8BTD^2 + 4BTSD}{16BDT + 8D^2 + 4BDS}$$

**③ 代入 Prefill（$T=S$）与 Decode（$T=1$）：锁定双阶段硬件瓶颈**

两阶段的关键区别在于 $(T, S)$ 取值——Prefill 中 Q/K/V 来自同一输入，故 $T = S$；Decode 中每步仅处理 1 个新 token，故 $T = 1$：

- **Prefill 阶段（$T = S$）**：$BS \ll D, F$ 时，MLP 与线性投影 AI 均近似 $BS$；$BS \gg D, F$ 时饱和于 $\Theta(D)$ 上限。核心注意力代入 $T = S$ 得 $\text{AI}_{\text{core, MHA}} = \frac{S}{2}$、$\text{AI}_{\text{core, GQA}} = \frac{S}{1 + H_{\text{kv}}/H}$（若利用因果掩码跳过上三角，FLOPs 与 AI 均减半）。只要 $BS$ 足够大，算术强度远超 GPU 算力带宽比，整体属 **compute-bound**。
- **Decode 阶段（$T = 1$，$D, F \gg B$）**：MLP 与线性投影 AI 均退化为 $\approx B$（$B=1$ 时仅为 $1$），增大 batch size 可直接摊薄权重读取（Continuous Batching 的数学动机）。核心注意力代入 $T = 1$ 得 MHA 下 $\frac{S}{S+1} \approx 1$，GQA 下 $\frac{S}{1 + S(H_{\text{kv}}/H)} \approx \frac{H}{H_{\text{kv}}}$（如 Llama-3 70B 中 $64/8 = 8$）——虽较 MHA 提升 $8\times$，但仍远低于现代 GPU 通常 $> 100$ FLOPs/Byte 的算力带宽比，依然牢牢受制于 **memory-bound**。

**Prefill vs Decode 算术强度与瓶颈对比表**

| 对比维度 | Prefill 阶段 | Decode 阶段（逐 token） |
| :--- | :--- | :--- |
| **输入 $T$ 与上下文 $S$** | $T = S$（整段 Prompt 一次并行处理） | $T = 1$，$S$ 为 KV Cache 中已累积上下文总长度 |
| **MLP / 线性投影 AI**（$\text{AI}_{\text{MLP}}, \text{AI}_{\text{proj}}$） | $BS \ll D, F$ 时 $\approx BS$；$BS \gg D, F$ 时饱和于 $\Theta(D)$ | $D, F \gg B$ 时 $\approx B$（$B=1$ 时仅为 $1$） |
| **核心注意力 AI（MHA vs GQA）** | MHA: $\frac{S}{2}$；GQA: $\frac{S}{1 + H_{\text{kv}}/H}$（因果掩码减半） | MHA: $\approx 1$；GQA: $\approx \frac{H}{H_{\text{kv}}}$（与 $B$ 无关） |
| **主导硬件瓶颈** | **Compute-bound**（受 GPU 峰值算力限制） | **Memory-bound**（受 HBM 访存带宽限制） |
| **典型优化方向** | FlashAttention、算子融合、提示词压缩 | Continuous Batching、GQA/MQA、INT8/INT4 量化、模型并行 |

上述公式直接指明了突破 Decode 带宽墙的四类数学杠杆：增大 $B$ 抬升投影/MLP 的 AI；GQA/MQA 将核心注意力 AI 放大 $H/H_{\text{kv}}$ 倍；INT8/INT4 量化把每元素字节系数由 $2$ 压至 $1$ 或 $0.5$，直接成倍拉高整体 AI；张量并行则通过多卡聚合总 HBM 带宽。

**④ 增大 Batch Size 的收益与边界**

可以把 GPU 推理想象成一辆大客车：模型权重是沉重车身，输入请求是乘客。$B=1$ 时每趟行程都要拖动几十 GB 权重却只拉 1 人，极不划算；动态合批一次拉满 $B$ 位乘客，即可摊薄权重读取成本、将 MLP 与线性投影的 AI 抬升至 $B$，大幅拉高系统吞吐量。

```text
多条请求队列 ──▶ 动态合批（摊薄权重读取，提升总体吞吐 ↑）
                     │
                     ▼
           ┌───────────────────────────┐
           │        GPU 计算单元        │
           │  Step 1: token_1          │ ──追加──▶ KV Cache: [K1, V1]
           │  Step 2: token_2 (等 T1)  │ ──追加──▶ KV Cache: [K1..2, V1..2]
           │  Step t: token_t (等 Tt-1)│ ◀─全量读取─ KV Cache: [K1..t, V1..t]
           └───────────────────────────┘
                     │
                     ▼
       单条请求延迟受限于「串行生成 + 全量历史 KV 访存负担」↑
```

然而，“拼车效应”存在两重硬边界：

- **串行生成与长度膨胀**：自回归逐词生成像“成语接龙”，无法跨步并行；随序列拉长，KV Cache 线性扩大，单步全量回读耗时随之升高。
- **权重可共享，KV 不可共享**：不同请求的 KV Cache 彼此独立、无法跨请求复用，导致 Decode 核心注意力的算术强度始终受限于约 $H/H_{\text{kv}}$（MHA 约 1，GQA 为组大小）且与 $B$ 无关。

> **核心结论**：增大批量 $B$ 能摊薄模型权重的 HBM 读取开销、提升 MLP 与线性投影的算术强度与系统总吞吐；但当序列很长、KV Cache 流量反超权重流量后，解码层整体算术强度会被拉向 $H/H_{\text{kv}}$，GPU 计算单元仍频繁空等显存搬运——合批只能让“大客车拉更多乘客”，却无法突破显存带宽墙、降低单请求生成延迟。

### 3.3 延迟 vs 吞吐量

内核级算术强度刻画了硬件拐点，而服务级调度策略则决定了系统如何在单用户交互流畅度（低延迟）与系统资源利用率（高吞吐）之间落子。

需要注意的是，批次大小并非吞吐或延迟的唯一变量——大批次若触发显存碎片或长短请求互等，反而会拖垮有效吞吐；实际表现由 GPU 利用率、请求长度分布、KV Cache 显存管理（如 PagedAttention）与调度粒度共同决定：

**批处理演进对比表**

| 批处理方式 | 调度粒度 | 核心机制 | 主要优势与局限 |
| :--- | :--- | :--- | :--- |
| **静态 Batching**（Static Batching） | 固定批次级 | 预先凑齐固定数量的请求一起执行，待批内最长请求结束后再释放槽位 | 实现简单，但短请求完成后需空等并填充 padding，GPU 算力浪费严重 |
| **动态 Batching**（Request-level Dynamic Batching） | 请求级 | 按时间窗口动态收集到达请求组批，避免死等凑满固定批大小 | 降低排队空等，但批次内仍需等待最长请求全部生成完毕才释放槽位 |
| **连续 Batching**（Iteration-level Continuous Batching） | **单步解码迭代级** | 每完成一步 token 迭代，立即移出已结束请求并在下一迭代补入新请求 | 消除长短请求互相拖累，大幅提升 GPU 利用率与在线服务吞吐量 |

迭代级调度的核心执行流程如下：

```text
迭代 k  : [请求1(生成T3), 请求2(生成T2→结束)] -> GPU 并行计算
迭代 k+1: [请求1(生成T4), 请求3(新插入/T1)]  -> 无需等待请求1结束即可补入新请求
```

而在显存管理层面，现代推理引擎（如 vLLM）常将连续批处理与 **PagedAttention** 联用：借鉴操作系统虚拟内存分页思想，将每条请求的 KV Cache 切分为固定大小的块按需分配，消除按最大长度预留连续显存带来的碎片浪费，从而把可并发的有效批大小 $B$ 推向显存上限。

结合 KV Cache 管理与系统调度，在线推理工程始终围绕三组核心权衡展开：

| 目标 | 权衡点 | 说明 |
| :--- | :--- | :--- |
| **延迟 vs 吞吐量** | 批次大小 | 增大 batch size 可摊薄权重读取、推高吞吐，但单请求排队与解码延迟可能上升 |
| **效率 vs 精度** | 优化技术选择 | 量化、KV 压缩等手段必须守住**自回归因果性**与**语义准确性** |
| **显存 vs 性能** | KV Cache 占用 | 缓存随序列长度线性增长，直接制约最大并发批次与长上下文上限 |

### 3.4 提示词压缩

批处理优化了多请求并发效率，而输入 prompt 的长度则直接决定 Prefill 计算量、初始 KV Cache 体积及后续每步 Decode 的历史访存开销。冗长或无关的上下文还会稀释注意力分配，业界由此发展出三类**输入级压缩**路径：

**1. 硬提示压缩**

通过缩短长度或简化表述保留离散自然语言提示，无需改动主模型权重，主要包含两类做法：

<div align="center">
  <img src="./images/10-7-硬提示词压缩.png" alt="硬提示词压缩" width="800">
  <p><em>图 7. 硬提示词压缩</em></p>
</div>

- **筛选关键内容**：借助句子编码器或文本嵌入按查询相关性排序，剔除低相关句子或 token；也可通过强化学习训练动态 token 控制器，按查询难度自适应调节 prompt 长度以兼顾质量与效率。
- **改写与摘要**：将冗长指令重写为语义等价的紧凑表达，或借助动态注意力与文档摘要策略从长文档中提炼核心上下文，再拼接回简化提示词。

**2. 软提示压缩**

软提示摆脱离散词表束缚，将长文本编码为少量连续 embedding 向量直接注入 Transformer 输入前缀或注意力层，常见两类路线：

<div align="center">
  <img src="./images/10-8-软提示词压缩.png" alt="软提示词压缩" width="800">
  <p><em>图 8. 软提示词压缩</em></p>
</div>

- **冻结主 LLM 参数**：仅优化输入表示或外接压缩编码器/投影器，在不改动主干权重的前提下压短上下文。
- **基于要点词元（Gist / Summary Tokens）**：将上下文压缩为紧凑可复用的要点词元，通常需联合微调主 LLM 以实现高效集成。

软提示虽可突破自然语言表达上限取得极高压缩比，但也存在三项工程代价：

- **额外编码开销**：生成连续压缩向量本身需运行编码器前向（若压缩结果可跨请求复用，开销可被摊薄）；
- **可解释性弱**：连续向量不对应可读自然语言，难以直观调试；
- **泛化敏感**：对训练分布之外的任务或 prompt 风格变化较为敏感。

> **注意区分**：硬/软提示压缩旨在**缩短**送入主 LLM 的有效序列长度；而参数高效微调中的 **PEFT Prompt Tuning** 是在原文前额外拼接可学习前缀以适配任务，会**增加而非缩短**序列长度。

**3. 视觉层面提示词压缩**

<div align="center">
  <img src="./images/10-9-DeepSeek-OCR结构.png" alt="DeepSeek-OCR结构" width="800">
  <p><em>图 9. DeepSeek-OCR结构</em></p>
</div>

以 **DeepSeek-OCR** 为代表，该路线分三步完成高倍压缩：

- **Step 1 文本 → 图像**：将原始长文本 prompt 渲染为文字图像或特殊视觉编码图；
- **Step 2 视觉编码与压缩**：通过视觉编码器（DeepEncoder 串联 SAM ViTDet、16× 卷积压缩器与 CLIP ViT）将图像直接压缩编码为极少量视觉 token；
- **Step 3 语言解码器读取**：把大幅缩短后的视觉 token 序列送入语言模型解码器处理，从源头削减自回归计算的序列长度压力。

**提示词压缩方案对比表**

| 方案类型 | 输入表示形式 | 序列长度变化 | 核心优势与局限 |
| :--- | :--- | :--- | :--- |
| **硬提示词压缩** | 筛选或改写后的离散 token 序列 | 显著缩短 | 保留自然语言可读性与通用性，无需改动主模型；压缩比受离散表达上限限制 |
| **软提示词压缩** | 少量连续压缩向量（embedding） | 显著缩短 | 突破离散表达限制、压缩比高（部分可冻结主 LLM）；需额外编码开销，可解释性与跨分布泛化较弱 |
| **视觉压缩（如 DeepSeek-OCR）** | 文本渲染图像 → 少量视觉 token | 显著缩短 | 借助视觉编码器高倍压缩超长文本；依赖视觉编码链路与图像读取精度 |
| **对照：PEFT Prompt Tuning** | 原文本 + 额外可学习前缀向量 | **增加而非缩短** | 参数高效微调（任务适配）方法，并非缩短上下文的推理压缩方案 |

## 4 相关研究

前文的优化大多停留在标准自回归 Transformer 范式之内；要进一步突破“KV Cache 线性膨胀”与“逐 token 严格串行”两大枷锁，必须从底层序列架构与生成范式本身寻找出路。

本节沿三条路线推进：**状态空间模型（SSM）**以定长连续状态替代显式 KV Cache；**扩散语言模型**打破 token 级自回归约束以换取块内并行；**推测解码与推测级联**则保留目标模型自回归语义，通过大小模型协作摊薄大模型的串行解码成本。

### 4.1 状态空间模型

<div align="center">
  <img src="./images/10-10-状态空间模型.png" alt="状态空间模型" width="800">
  <p><em>图 10. 状态空间模型</em></p>
</div>

状态空间模型（SSM）可视为传统 RNN 思想的现代扩展：它以固定维度的连续隐状态递归更新来建模长程依赖，从而彻底摆脱随长度线性增长的显式 KV Cache；同时在训练期可借助卷积或并行扫描实现整段序列并行，兼顾长序列训练效率与推理期恒定显存开销。

然而，早期循环与状态空间架构在处理极长序列时仍易遭遇长期信息衰减或梯度不稳定问题。为突破这一限制，学界发展出代表性改进架构：

- **Mamba**：引入选择性机制，令状态参数 $(\Delta, B, C)$ 随当前输入动态变化，实现对历史信息的选择性记忆与遗忘，并结合硬件感知的并行扫描（parallel scan）算法兼顾高效训练。
- **S5**：在 S4 基础上，将多个独立的单输入单输出（SISO）SSM 整合为单个多输入多输出（MIMO）SSM，并改用时域并行扫描替代全局卷积核计算整段序列。
- **传统门控 RNN（如 LSTM）**：并非 SSM 的直接变体，而是借助输入/遗忘/输出门控缓解长期依赖衰减。

SSM 革新了“如何保存历史”；下一步则是革新“如何并行生成”。

### 4.2 扩散模型

<div align="center">
  <img src="./images/10-11-扩散模型.png" alt="扩散模型" width="800">
  <p><em>图 11. 扩散模型</em></p>
</div>

如 3.1 节所述，全序列扩散语言模型无法直接复用自回归因果 KV Cache，但它能在单次前向中并行更新多个位置的 token，显著提升单次权重加载的算术强度。因此，它在**小批量、显存带宽受限**场景具备低延迟潜力；但在大批量、算力已饱和场景下，多步迭代去噪与双向注意力的额外计算会削弱其速度优势。

由于自然语言具有强因果逻辑，把扩散模型引入 LLM 仍面临三大核心挑战：

- **上下文一致性不足**：解码时会优先提交高置信度 token，将“因为”“所以”“但是”等高熵逻辑连接词推迟到后期，诱发**置信度捷径**（局部合理但违背全局长程约束）与**先答后推理**（推理链未展开就提前锁定答案，后续沦为事后合理化）。
- **离散 token 对齐偏差**：由连续噪声或分数映射回离散词表分布容易引入额外偏差，需谨慎处理分布匹配。
- **KV Cache 调度开销**：全序列双向去噪难以复用缓存，需结合分块设计或合理的 proposal–verify 流程，否则仍会承受高延迟与显存压力。

**LLaDA 2.0：将扩散语言模型推向千亿体量的演进路径**

**1. 掩码去噪语言模型（MDLM）与缩放律探索**

MDLM 将文本生成转化为迭代恢复随机掩码词元的过程。从零训练的 8B 密集模型 **LLaDA** 验证了追平同规模 AR 模型的能力，**LLaDA-MoE** 首次将混合专家架构引入 MDLM，在效率与能力上均优于密集模型，证实了 MDLM 与 MoE 的可扩展兼容性。

由于 MDLM 与 AR 在训练动态上存在本质差异、无法直接照搬 AR 超参数，**Quokka** 与 **OpenMoE2** 进一步系统研究了去噪范式的缩放律与稀疏训练策略，为大规模扩散语言模型奠定了方法论基础。

**2. 利用预训练 AR 模型初始化迁移**

为降低从零训练成本并继承 AR 模型的知识容量，研究者探索将预训练 AR 权重平滑迁移为扩散模型：

- **DiffuLLaMA（DiffusionLLaMA）**：采用**注意力掩码退火策略**，逐步把因果注意力过渡为双向注意力。
- **Dream-7B**：基于 Qwen2.5-7B 做 AR 权重移位初始化，并结合 **CART（上下文自适应词元级噪声重调度）** 损失重加权平衡学习动态。
- **RND1**：初始化阶段即直接切换为双向注意力，并在训练时限制密集层参数更新以防止灾难性遗忘。

**3. 块扩散语言模型（BDLM）与现有局限**

BDLM 融合了两派优势：**块内**采用双向扩散并行恢复掩码词元，**块间**保持因果自回归推进，既支持可变长度生成，又能在推理期复用**块级 KV Cache**（如 AR 初始化的 **SDAR**）。这里的“块”指文本序列位置上严格连续的一段 token：

```text
token索引值:   1    2    3    4    5    6    7    8    9    10   11
               │    │    │    │    │    │    │    │    │    │   │
片段:          x1   x2   x3   x4   x5   x6   x7   x8   x9  x10  x11
              └───────条件输入不参与扩散───────┘   └──── block ────┘
```
*同一个 block 内的 token 并行生成与修正，块与块之间按因果顺序依赖。*

早期基于 AR 初始化的方案多停留在 7B–30B 规模，面临超大规模可扩展性未充分验证、块扩散训练步骤多且计算效率低等瓶颈。

**4. LLaDA 2.0 的三阶段 WSD 持续预训练范式**

LLaDA 2.0 并非从零训起，而是通过 **Warmup–Stable–Decay（WSD）三阶段持续预训练** 将预训练 AR 模型平滑转化为千亿级 BDLM，之后再进行 SFT 与 DPO 对齐优化（见图 12）：

<div align="center">
  <img src="./images/10-12-LLDaA2.0训练过程图示.png" alt="LLaDA 2.0训练过程图示" width="800">
  <p><em>图 12. LLaDA 2.0训练过程图示</em></p>
</div>

1. **Step 1 渐进式块大小预热（Warmup）**：从接近单 token 的极小块起步并逐步扩大块尺寸，引导模型从严格因果自回归平滑适应“块内双向（$M_{\text{BD}}$）+ 块间因果（$M_{\text{BC}}/M_{\text{OBC}}$）”的联合去噪模式——既避免大块初期优化震荡，又赋予模型块内“边思考边修正”的一致性建模能力。同时引入**文档级注意力掩码（Document-level Attention Mask）**，将双向注意力严格隔离在同一文档边界内（见图 12 右侧），防止拼接训练序列产生跨文档虚假依赖。
2. **Step 2 全序列 MDLM 稳定训练（Stable）**：块大小扩至全序列长度 4096 后切入标准 MDLM 模式，不再需要像 BDLM 那样同时拼接带噪序列 $x_t$ 与干净序列 $x_0$（输入长度从 $2L$ 降为 $L$，见图 12 中间 `Doc-level Full Attention Mask`），显著压低注意力计算开销，以便在海量精选语料上充分夯实全局扩散表征。
3. **Step 3 块大小衰减（Decay）**：将块大小从 4096 逐步衰减至紧凑尺寸（如 32），平滑过渡回 BDLM 模式（见图 12 左下角），在保留长程因果依赖的同时恢复推理期的块级 KV Cache 复用与高吞吐生成。

> **MDLM vs BDLM 一句话区分**：二者均属离散掩码扩散范式；MDLM 把整段序列视作单个全局双向块，每步重算全序列故难以复用因果 KV Cache；BDLM 则在每个块完成去噪后冻结其 token 状态，后续块仅单向依赖前置块，由此满足 3.1 节的因果不变性，恢复推理期的块级 KV Cache 复用。

**5. LLaDA 2.0 成果**

千亿总参规模的 **LLaDA2.0-flash** 综合平均分达 **73.18**，与顶尖 AR 模型 Qwen3-30B-A3B-Instruct-2507（**73.60**）不相上下；尤其在复杂生成、编码能力、智能体调用与高阶数学等强结构化任务上优于同类 AR 模型，显示扩散架构不仅能与 AR 兼容迁移，更有望成为极具潜力的新一代推理范式。

**序列建模范式对比表**

| 建模范式 | 历史状态与 KV Cache | 解码复杂度与并行性 | 核心优势与主要取舍 |
| :--- | :--- | :--- | :--- |
| **标准 Softmax Attention（自回归）** | 显式 KV Cache，随序列长度 $n$ 线性增长 | 单步 $O(nd)$、累计 $O(n^2 d)$；严格逐 token 串行 | 长程精确检索与因果一致性强；长上下文显存容量与 HBM 带宽压力大 |
| **线性注意力（Linear Attention / 混合架构）** | 固定大小递归状态矩阵（$d \times d$） | 单步常数 $O(d^2)$、累计 $O(n d^2)$；前缀累加保因果 | 长序列计算高效、无膨胀 KV；纯线性状态易出现长程精确检索退化，常与 Softmax 混合（如 MiniMax-01） |
| **状态空间模型（SSM / Mamba / S5）** | 连续隐状态递归更新，无需显式 KV Cache | 训练可用并行扫描，推理单步常数级状态更新 | 长序列吞吐高、显存恒定；极长序列需应对长期信息衰减（Mamba 以选择性机制缓解） |
| **扩散语言模型（MDLM / BDLM）** | MDLM 难复用因果 KV；BDLM 支持块级 KV Cache 复用 | 单次前向并行恢复多个 token，小批量算术强度更高 | 打破逐 token 串行瓶颈；需应对置信度捷径、先答后推理与离散对齐挑战 |

### 4.3 推测解码

扩散模型通过改变生成范式换取并行，却伴随因果一致性和离散对齐代价。如果既想**完全保留目标大模型的自回归分布**，又想减少大模型逐 token 串行调用的次数，最自然的思路便是**大小模型协作**。

<div align="center">
  <img src="./images/10-13-大模型与小模型协作.png" alt="大模型与小模型协作" width="800">
  <p><em>图 13. 大模型与小模型协作</em></p>
</div>

大小模型协作包含两条基础路径，以及融合二者优势的混合范式：

- **推测解码（Speculative Decoding，严格无损）**：轻量草稿模型 $q$ 先自回归起草 $\gamma$ 个候选 token，目标大模型 $p$ 对整段候选序列做一次并行前向计算得到各位置目标分布 $p$。随后执行**修正拒绝采样**：逐位以概率 $\min\left(1, \frac{p(x_i)}{q(x_i)}\right)$ 接受草稿（贪心模式下退化为 argmax 一致）；若某位置被拒绝，则保留此前前缀、丢弃后续草稿，并从归一化残差分布 $\mathrm{norm}(\max(0, p - q))$ 补采 1 个替代 token 后交回小模型继续起草（若 $\gamma$ 个全接受，还可额外从 $p$ 采出第 $\gamma+1$ 个 token）。这一机制把草稿模型高估的概率质量按比例拒绝，再严格回补给 $p(x) > q(x)$ 的低估词元，从而在数学上保证输出分布与单独运行大模型**完全一致**，但验证严苛时拒绝率较高。
- **级联解码（Cascade Decoding，可控有损）**：小模型每步前向后，依据采样前预测分布的不确定性（如最大概率或熵）决定直接输出还是交由大模型重算。它以可控质量波动换取更少的大模型调用次数，但逐 token 串行路由决策拖累了端到端延迟收益。

<div align="center">
  <img src="./images/10-14-[推测解码](httpsresearch.googleblogspeculative-cascades-a-h.png" alt="推测级联与推测解码对比示意" width="800">
  <p><em>图 14. 推测级联与推测解码对比示意（来源：Google Research 博客）</em></p>
</div>

*说明：上方静态首帧仅展示结构对比框架；完整动画演示见 [Google Research 博客](https://research.google/blog/speculative-cascades-a-hybrid-approach-for-smarter-faster-llm-inference)（原文以 GSM8K 算术题“玛丽共有 30 只羊，每天从其中一半取 1 公斤牛奶、从另一半取 2 公斤牛奶，每天共收集多少牛奶？”为例，草稿 token 以黄色高亮、已验证 token 以红色高亮，展示推测级联在给出正确答案的同时明显提速）。*

<div align="center">
  <img src="./images/10-15-不同数据集中的Gemma 2B与Gemma 27B使用的质量与拒绝率曲线图（ gamma=1 ）.png" alt="不同数据集中的Gemma 2B与Gemma 27B使用的质量与拒绝率曲线图（采样温度 T=1）" width="800">
  <p><em>图 15. 不同数据集中的Gemma 2B与Gemma 27B使用的质量与拒绝率曲线图（采样温度 T=1）</em></p>
</div>

图 15 显示在采样温度 $T=1$ 下，基于 token 级特征的延迟规则（`SpecDecode [Token]`）在同等拒绝率时质量最优（即同等质量下拒绝率更低）。

基于此，Google 团队融合上述两派提出了**推测级联（Speculative Cascades）**：既保留“小模型自回归起草 $\gamma$ 个候选 token + 大模型一次并行打分”以消除传统级联的串行等待，又将无损拒绝条件放宽为可调的逐 token 延迟规则（deferral rule），以可控质量波动换取更高的单次大模型产出。

> **核心区别**：相比标准推测解码，推测级联以可控有损规则放宽接受门槛、抬高加速比；相比传统级联解码，它把逐词串行路由升级为 $\gamma$ 个候选词并行打分，彻底消除了串行切换延迟。

以提问 **“Datawhale 成立的时间是什么时候？”** 为例，推测级联的执行流程如下：

1. **小模型起草**：快速自回归草拟候选片段 `[Datawhale, 成立, 时间, 于, …]`；
2. **大模型并行打分**：大模型一次并行前向算出各位置的目标概率分布；
3. **逐 token 延迟判定**：按延迟规则逐位检验——达标则接受并继续检查下一位（全接受则额外产出 1 个 token）；首个不可靠位置改由大模型输出替代词并丢弃其后草稿；
4. **迭代循环**：交回小模型从该位置继续起草下一段候选，通过调节延迟阈值灵活权衡质量与加速比。

<div align="center">
  <img src="./images/10-16-大模型与小模型协作效果.png" alt="大模型与小模型协作效果" width="800">
  <p><em>图 16. 大模型与小模型协作效果</em></p>
</div>

从图 16 可见，在 GSM8K（Accuracy）与 CNN/Daily Mail 摘要（ROUGE-L）任务上，推测级联变体（蓝/橙曲线）较标准推测解码（绿星）实现了更优的质量–延迟帕累托前沿，在保持相近甚至略高质量的前提下进一步提高了每次大模型调用的平均产出 token 数。

目前 `Speculative Decoding` 已被 vLLM、SGLang、TensorRT-LLM 等主流推理引擎广泛支持，学界与工业界亦持续演进出 DSpark、JetSpec 等新变体。

> **量化直觉：为何小模型单 token 生成远快于大模型？**
>
> 每生成 1 个 token 都必须完整穿过全部 Transformer 层并搬运权重与 KV Cache。以一个 25 层、隐藏维度 $d=128$、16 头（单头维度 $d_h=8$）、FP8（1 Byte）的简化模型为例，仅 25 层各 1 份隐藏状态向量的总规模即达：
>
> $$\text{Activation} = 25 \times 128 \times 1 = 3200\text{ Bytes}\;(3.2\text{ KB})$$
>
> 实际访存还叠加每层权重与 KV Cache，随模型规模同步扩大。再看单层计算量（标准 MHA + $4d$ FFN，对应 3.2 节 $B=1, T=1, S=n$）：注意力 4 个投影耗 $8d^2$，FFN 耗 $16d^2$，对 $n$ 个缓存 token 的核心注意力耗 $4nd$：
>
> $$\text{Per Layer FLOPs} \approx 24d^2 + 4nd, \quad \text{Total FLOPs} \approx 25 \times (24 \times 128^2 + 4 \times n \times 128)$$
>
> 随着层数与隐藏维度增大，单 token 的计算量与 HBM 访存量同步攀升——这正是“廉价小模型连续起草、昂贵大模型批量验证”能够大幅提速的根本依据。

## 5 MTP + 推测解码

推测解码的加速上限取决于草稿模型能否连续吐出高接受率的候选序列；由此进一步追问：能否从训练目标或模型结构原生引入**多词元预测（MTP, Multi-Token Prediction）**，直接赋能多步并行起草与验证？

先厘清边界：**MTP 是预测目标或辅助结构设计，推测解码是推理阶段的起草–验证算法**。MTP 并不会自动将一次前向变成多个已验证输出，却能大幅改善多步条件表示与草稿命中率。

### 5.1 DeepSeek MTP

与传统并行 MTP（多个独立输出头共享同一隐状态 $h_t$ 各自预测未来词）不同，DeepSeek-V3 采用**按时间顺序递进的级联式 MTP**。

传统并行多头在给定 $h_t$ 后条件独立地预测 $x_{t+1}, x_{t+2}, \dots$，难以刻画未来相邻词元之间的强语义耦合；而 DeepSeek-V3 逐深度喂入上一预测词的嵌入，在多步预测中严格维系了完整因果链：

> **实现细节（DeepSeek-V3 Eq. 21）**：第 $k$ 层预测深度拼接上一深度隐表示 $h_i^{k-1}$ 与错位离散 token 嵌入 $\text{Emb}(t_{i+k})$，经 RMSNorm 与线性投影 $M_k$ 后送入单个轻量 Transformer 块（见图 17）：
>
> $$h'^k_i = M_k[\text{RMSNorm}(h_i^{k-1});\, \text{RMSNorm}(\text{Emb}(t_{i+k}))]$$
>
> 训练时 $t_{i+k}$ 取真实标签序列，推理用作推测草稿时取上一深度预测词；每步仅经过一个轻量 MTP 模块，无需重跑整个主干网络。

```text
DeepSeek Sequential MTP                          | Traditional Parallel MTP
h_t (Main Model) → predict x_{t+1}               | same hidden representation h_t
 ↓ concat Emb(x_{t+1}) → MTP Module 1            |   ├── Head 1: predict x_{t+1} (independent)
h^1_t → predict x_{t+2}                          |   ├── Head 2: predict x_{t+2} (independent)
 ↓ concat Emb(x_{t+2}) → MTP Module 2            |   ├── Head 3: predict x_{t+3} (independent)
h^2_t → predict x_{t+3}                          |   └── ...
...                                              |
```

<div align="center">
  <img src="./images/10-17-DeepSeek MTP.png" alt="DeepSeek MTP" width="800">
  <p><em>图 17. DeepSeek MTP</em></p>
</div>

> DeepSeek-V3 技术报告原文指出：*Our principle of maintaining the causal chain of predictions is similar to that of EAGLE, but its primary objective is speculative decoding, whereas we utilize MTP to improve training.*

换言之，DeepSeek-V3 的 MTP 首要定位是**训练目标设计**——它不直接加速训练，而是迫使模型提前规划多步语义演化，同时在推理期天然可复用为无损推测解码的高质量草稿头。

### 5.2 Gemma4 MTP

<div align="center">
  <img src="./images/10-18-Gemma 4推理加速的设计.png" alt="Gemma 4推理加速的设计" width="800">
  <p><em>图 18. Gemma 4推理加速的设计</em></p>
</div>

2026 年 5 月，Google 在 Gemma 4 推理系统中正式引入融合 **MTP 与推测解码** 的原生推理加速方案。

如果说 DeepSeek-V3 侧重通过训练期多步预测夯实主干表征，Gemma 4 则直接围绕**推理加速**构建轻量级共享状态草稿系统；二者共同打破了传统单步 next-token prediction 的局限，转向基于中间状态的多步连续条件预测。

<div align="center">
  <img src="./images/10-19-草案模型协作示意图.png" alt="草案模型协作示意图" width="800">
  <p><em>图 19. 草案模型协作示意图</em></p>
</div>

推理时，轻量 draft model 以 target model 提供的上下文状态（如共享的 KV Cache 或部分中间激活）为条件自主起草多个未来 token，再交由 target model 做一次并行前向验证。

target model 按修正拒绝采样（贪心模式下为 argmax 一致）无损接受最长有效前缀，并在首个被拒绝位置利用本次前向结果补采一个替代 token（全接受则额外产出 1 个 token），随后交回草稿模型继续起草。

结合 4.3 节的单层推导，带 KV Cache 的 Transformer（层数 $N_{\text{layers}}$、维度 $d$、上下文长度 $n$）生成单 token 的计算复杂度为：

$$O\big(N_{\text{layers}}(d^2 + nd)\big)$$

上下文较短时由投影与 FFN 的 $O(N_{\text{layers}}\cdot d^2)$ 主导，大模型自身逐词 rollout 成本远高于轻量草稿模型，这正是 Gemma 4 结合 MTP 与推测解码实现显著提速的根因。

<div align="center">
  <img src="./images/10-20-draft model优化处理.png" alt="轻量 Draft Model 中大词表 LM Head 矩阵乘法的计算瓶颈" width="800">
  <p><em>图 20. 轻量 Draft Model 中大词表 LM Head 矩阵乘法的计算瓶颈</em></p>
</div>

此外，当词表高达 **262,144** 个 token 时，边缘端小模型由于主干层数与隐藏维度大幅收缩，末尾完整的 $d \times 262{,}144$ LM Head 矩阵乘与 softmax 反而成为新的算力与显存带宽瓶颈（见图 20）。

针对这一问题，Gemma 4 在 **E2B 与 E4B 两款边缘端小模型**的草稿模型中额外引入了**词表聚类 + 候选筛选**的高效 LM Head 优化：

- 离线将 262,144 个词表 embedding 聚类为多个词表簇，并为每个簇提取代表性质心向量；
- 推理时先将草稿模型输出的**隐藏状态（hidden state）**与规模小得多的簇质心矩阵相乘，计算各簇候选得分；
- 仅在得分最高的少量候选簇内，对对应子词表 embedding 执行精确矩阵乘与 softmax 输出最终 logits，大幅削减完整词表投影开销。

**加速解码方法对比表**

| 方法 | 作用阶段与核心机制 | 输出分布一致性 | 核心权衡与工程特点 |
| :--- | :--- | :--- | :--- |
| **标准推测解码**（Speculative Decoding） | 推理阶段：小模型起草 $\gamma$ 个 token + 大模型并行验证与修正拒绝采样 | **严格无损**（与大模型一致） | 接受率受草稿与目标分布匹配度限制，拒绝率高时加速比受限 |
| **级联解码**（Cascade Decoding） | 推理阶段：小模型基于预测不确定性阈值决定直接输出或路由给大模型 | 有损（可控质量波动） | 减少大模型调用频次，但逐 token 串行决策与切换限制延迟收益 |
| **推测级联**（Speculative Cascades） | 推理阶段：小模型起草 $\gamma$ 个 token + 大模型并行打分 + 逐 token 延迟规则 | 有损（可控质量波动） | 消除传统级联的串行等待，获得更优的质量–延迟帕累托前沿 |
| **DeepSeek-V3 MTP** | **训练目标设计**：级联轻量 MTP 模块按时间序递进预测未来多 token | 训练期增强表征；推理配合验证可无损 | 不直接加速训练，但显著提升多步语义一致性，为推理多步草稿奠基 |
| **Gemma 4 MTP + 推测解码** | **推理加速系统**：共享上下文状态的轻量草稿模型起草 + 大模型并行验证 | 无损（修正拒绝采样 / argmax 一致） | 面向推理加速；E2B/E4B 额外结合词表聚类筛选缓解大词表 LM Head 瓶颈 |

## 6 总结与测试题

### 6.1 课程总结

回扣本章主线——「大模型推理为何慢且贵，如何从数学瓶颈到算法/系统全面突破显存带宽墙？」——整章的知识体系可浓缩为一条递进的工程因果链：

$$
\text{推理指标与双阶段本质}
\rightarrow
\text{KV Cache 与算术强度定位带宽墙}
\rightarrow
\text{合批调度与输入压缩减负}
\rightarrow
\text{线性/SSM/扩散架构革新}
\rightarrow
\text{推测解码与 MTP 并行提速}
$$

- **建立按阶段定位瓶颈的思维**：先区分 compute-bound 的 Prefill 与 memory-bound 的 Decode，再用算术强度看清 Continuous Batching 能把 MLP/投影 AI 拉升至 $B$、却无法打破长序列下核心注意力锁死在 $H/H_{\text{kv}}$ 的显存带宽墙。
- **所有提速方案皆伴随代价**：更大 batch 可能推高单请求等待，缓存与提示压缩存在精度边界，线性注意力、SSM 与扩散模型在恒定状态/并行度与精确检索/因果一致性之间折中，推测解码与 MTP 则需权衡草稿维护与验证开销。卓越的推理系统，始终是在质量、延迟、吞吐、显存与成本之间求取场景最优解。

### 6.2 测试题

1. 训练和推理的核心差异与内在联系分别是什么？
2. 如何推导并计算算术强度（AI）？这一指标如何解释 Prefill 与 Decode 截然不同的硬件瓶颈？
3. 常见的推理加速方法（GQA/MQA、Continuous Batching、提示词压缩、推测解码、MTP）分别作用于哪类瓶颈，核心原理是什么？
4. 扩散语言模型（DLM）具有非自回归并行生成优势，却容易牺牲因果连贯性；块扩散（BDLM）与 LLaDA 2.0 是如何兼顾并行效率、上下文一致性和 KV Cache 复用的？
5. 在长上下文推理中，标准自注意力存在 $O(n^2)$ 复杂度与 KV Cache 线性膨胀；线性/混合注意力与 SSM 如何在压低显存的同时缓解长程信息衰减？
6. 自回归生成具有严格单向依赖，一旦中途生成错误 token 便难以回溯修正；是否存在结构或范式改进，使模型发现局部错误后仅修改必要前文而无需从头重算？

## 参考资料

- [长上下文语言建模综述](https://arxiv.org/abs/2503.17407)
- [LLaDA 2.0率先将扩散语言模型做到千亿体量](https://github.com/inclusionAI/LLaDA2.0/blob/main/tech_report.pdf)
- [大小模型协作](https://arxiv.org/pdf/2405.19261)
- [DeepSeek V3技术报告](https://arxiv.org/abs/2412.19437)
- [Gemma 4推理加速](https://x.com/googlegemma/status/2051694045869879749)
- [vLLM](https://github.com/vllm-project/vllm)
- [SGLang](https://docs.sglang.io/)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/overview.html)
- [2608.05687](https://arxiv.org/html/2608.05687)
- [2605.29123v1](https://arxiv.org/html/2605.29123v1)
- [speculators](https://github.com/vllm-project/speculators)
- [Transformer](https://www.bilibili.com/video/BV1TZ421j7Ke/?spm_id_from=333.1387.search.video_card.click&vd_source=17b9d3dcea2f2934b89c09ac53cc1d64)
- [自回归Transformer](https://jax-ml.github.io/scaling-book/inference/)
- [Transformer变体比如MQA、GQA、MLA、稀疏注意力机制、DSA等](https://github.com/xuhu0115/CS336-Chinese-co-construction/blob/main/docs/chapter4/chapter4_%E7%AC%AC%E5%9B%9B%E7%AB%A0%E8%AF%AD%E8%A8%80%E6%A8%A1%E5%9E%8B%E6%9E%B6%E6%9E%84%E5%92%8C%E8%AE%AD%E7%BB%83%E7%9A%84%E6%8A%80%E6%9C%AF%E7%BB%86%E8%8A%82.md)
- [Speculative Cascades: A Hybrid Approach for Smarter, Faster LLM Inference (Google Research Blog)](https://research.google/blog/speculative-cascades-a-hybrid-approach-for-smarter-faster-llm-inference)
- [Fast Inference from Transformers via Speculative Decoding (Leviathan et al., 2023)](https://arxiv.org/abs/2211.17192)
- [Accelerating Large Language Model Decoding with Speculative Sampling (Chen et al., 2023)](https://arxiv.org/abs/2302.01318)
- [DSpark (arXiv:2607.05147)](https://arxiv.org/abs/2607.05147)
- [JetSpec (arXiv:2606.18394)](https://arxiv.org/abs/2606.18394)
