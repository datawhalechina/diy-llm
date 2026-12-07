# 第 10 章 推理

`Inference`是大型语言模型真正发挥价值的核心环节，也是训练阶段所学习知识转化为实际能力的唯一途径。无论是智能问答、文本生成、代码补全，还是搜索、翻译等应用场景，模型都需要通过推理过程完成对输入信息的理解、计算与输出。

<div align="center">
  <img src="./images/10-1-Inference工作示意图.png" alt="Inference工作示意图" width="800">
  <p><em>图 1. Inference工作示意图</em></p>
</div>

随着 Agent 的快速发展，以 Claude Code、Codex、WorkBuddy 等为代表的新一代 AI 开发工具，其核心能力几乎都建立在 LLM 推理之上。虽然这些工具可以接入不同的大模型 API，但**实际使用体验存在明显差异**：更强的模型往往具备更高的任务完成率、更稳定的推理过程以及更好的代码生成质量。

然而，在 Agent 场景下，仅靠高质量输出还不够。一个复杂任务往往需要多轮规划、调用工具、执行代码与反思修正，推理延迟会被不断累积，因此响应速度、吞吐能力与推理成本同样成为决定开发效率和用户体验的关键因素。

> **核心判断**：现代 LLM 的竞争已不仅体现在“回答得是否正确”，更体现在“回答得是否足够快、足够经济”。

那么，影响 LLM 推理的瓶颈会来自哪里？业界又采用了哪些技术来提升推理速度、降低推理成本？在分析这些优化方法之前，我们首先需要建立评价推理性能的基本指标，理解什么样的模型才算"推理得快"，以及影响推理效率的关键因素有哪些。接下来，我们将围绕这些问题，对 LLM 推理优化技术进行系统分析。

## 1 本章学习目标

读完本章后，应能够围绕下面几个问题给出完整回答：

- 如何评价一个 LLM 的推理性能，其中TTFT、首 token 之后的 token 间延迟和 Throughput 分别衡量什么，它们之间为什么不能简单地相互替代？
- 训练阶段与推理阶段在输入来源、并行方式、显存占用和性能瓶颈上有什么差异？为什么训练可以并行处理整段序列，而自回归推理通常必须逐 token 生成？
- 为什么推理要区分 Prefill 和 Decode？KV Cache 解决了什么重复计算问题，又为什么会成为长上下文 Decode 的显存和带宽负担？
- 如何用 FLOPs、HBM 数据传输量和算术强度判断一个推理阶段更可能是 compute-bound 还是 memory-bound？为什么增大 batch size（如 Continuous Batching）、采用 GQA/MQA 以及压缩输入或降低访存字节数能够改善推理效率？
- 当前推理优化技术分别改变了哪一类瓶颈？SSM、扩散模型、推测解码以及 MTP 在并行性、上下文一致性、KV Cache、延迟和吞吐量之间作出了什么取舍？


## 2 推理与训练

训练与推理虽各自受不同瓶颈约束，却并非独立阶段；训练塑造能力，推理呈现能力，而推理的需求又反过来影响训练设计。二者共同构成了构建大规模语言模型的完整系统循环。

### 2.1 推理与训练的差异

在LLM中，训练与推理都涉及模型的前向计算，但它们的目标、计算模式和资源瓶颈存在本质差异。对于`自回归推理`或`并行化训练`，假设需要生成第 $i$ 个token，则模型在该位置的条件概率可以统一写为：

$$
P(\text{token}_i \mid \text{token}_1, \text{token}_2, \dots, \text{token}_{i-1})
$$

> 训练与推理在单步预测的数学形式上相同 —— 都是对词表做概率分布估计并从中选择，但**差别在于 $token_i$ 前文的来源（真实vs生成）以及是否把预测结果作为后续输入和是否能并行化**。

**训练与推理的预测下一个词的依据对比**

| 阶段     | 下一步预测 $token_i$ 的输入来源                                                             |
| ------ | ---------------------------------------------------------------------- |
| **训练** | 来自真实标签（ground-truth）及其之前的输入序列，模型可利用完整序列并行计算，同时通过因果掩码保证每个位置只访问前面token。 |
| **推理** | 来自模型先前预测生成的token及其之前的文本，每步预测依赖前一步输出必须逐步生成（auto-regressive）。           |

**1.训练阶段**

训练阶段的主要目标是 **优化模型参数**，训练需要执行完整的前向与反向传播，保留中间激活用于梯度计算，并在多 GPU 间同步梯度。因此训练过程高度依赖算力，瓶颈主要来自：

- 大规模矩阵乘法的**FLOPs**；
- 多张显卡并行运行涉及的**跨设备、统一设备内通信量**；
- 激活、梯度和优化器状态带来的**额外内存占用**。

> 训练阶段的显存占用主要由四部分组成：激活、梯度、优化器状态以及模型参数。

训练阶段的自回归 [Transformer](https://www.bilibili.com/video/BV1TZ421j7Ke/?spm_id_from=333.1387.search.video_card.click&vd_source=17b9d3dcea2f2934b89c09ac53cc1d64) 依赖完整序列与因果掩码：

- **因果约束**：每个位置只能访问前面的真实标签 token，无法看到未来 token。
- **时间维度高度并行**：由于整段序列已知，模型可将其视作大批次，通过一次或少量大矩阵乘法**并行计算所有位置的前向表示**，同时保留中间激活用于反向传播与参数更新——这正是 Transformer 在大规模训练中高效利用 GPU 的关键。

**2.推理阶段**

推理阶段的目标**使用固定参数生成输出序列**。推理通常采用**自回归生成方式**，生成每个`token`时，模型需要参考之前预测生成的所有token的信息，也就是每一层的Key、Value（KV cache）。

可以把LLM的推理过程想象成在写作文：每写一个字都要回头看前面已经写好的内容。随着上下文长度增加，这些“参考资料”（KV cache）也越来越多，占用的显存越来越大，而且每次访问都需要时间，就像翻阅厚厚笔记本一样慢。因此，**推理的速度并不主要受算力限制，而是受显存容量和内存带宽的制约**。

**总的来说就是：训练的瓶颈在算力，而推理的瓶颈在显存与带宽**。

> 为什么在自回归LLM的训练阶段，模型预测下一个token时通常以真实标签的前序tokens作为输入即`teacher-forcing`，而不是以模型先前预测的token作为输入？
>
> 在训练阶段，使用teacher-forcing有两个主要原因：一方面，它提供稳定且明确的监督信号，便于模型快速收敛；另一方面，它允许对整段序列进行并行计算，从而大幅提高训练效率。如果在训练中将模型先前预测的token作为下一步输入，则可能导致隐藏状态中累积预测偏差。此外，由于采样（预测生成的token）操作是非微分的，会破坏标准的基于最大似然的逐位置损失计算和反向传播，从而增加训练难度。

**举例：训练 vs 推理并行对比图**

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

- **训练阶段**：借助因果掩码，所有位置 $y_i$ 可在一次前向中并行计算，条件为真实前文 $x_1 \dots x_{i-1}$，预测输出仅用于计算交叉熵损失，不会喂回下一步输入。
- **推理阶段**：每一步必须等待上一步完成，位置 $i$ 的前文来自模型自己已生成的 token，预测结果 $y_i$ 会作为下一步输入不断扩展序列。

在 LLM 推理阶段，每次生成一个 token 都依赖此前已生成的全部 token，因此在**时间维度**上具有严格顺序性，无法一次性并行输出多个 token。不过，这并不意味着推理内部无法并行：每步计算新的 KV、注意力权重与前馈网络时，本质仍是大型矩阵运算，完全可以在 GPU 上高度并行加速。

> **核心结论**：推理阶段在**时间维度上是顺序的**（受自回归约束），在**计算维度上是并行的**（依托 GPU 矩阵运算加速）；训练可以并行处理整段序列，推理只能逐 token 顺序生成，但单步内部依然高度并行。

到这里，我们已经回答了第二个基础问题的一半：训练和推理都执行前向计算，但训练利用已知的完整序列进行时间维度上的并行计算，并为反向传播保存大量中间状态；推理则使用模型自己生成的前文，受到严格的自回归依赖。接下来还需要进一步说明：这种顺序生成在 Transformer 中具体如何实现，以及 KV Cache 为什么能够缓解重复计算、却又带来新的内存压力。

### 2.2 训练与推理的联系

尽管训练与推理在操作机制、性能瓶颈和优化方向上存在明显差异，但二者在整个模型生命周期中紧密关联：

- **训练的根本目的在于优化推理行为**。
  无论采用监督学习、预训练、监督微调还是对齐方法，其结果最终体现在推理阶段的生成质量、稳定性和一致性上。推理是模型面向用户呈现所有能力的方式，因此训练过程的每一项设计——数据选择、损失函数、正则化方法等方法最终都影响推理表现。

- **推理本身是训练过程不可或缺的一部分**。
  模型验证、能力评估、指令遵循测试等都依赖推理过程。在训练中，模型必须通过推理生成响应，再利用这些响应计算奖励或者损失并更新参数。因此，从系统角度来看推理并非仅出现在部署环节，而是贯穿训练的整个迭代周期。

- **训练中对模型结构的设计决定推理的可优化性**。
  推理阶段受限于显存、KV缓存大小、延迟要求、带宽等多方面瓶颈，因此模型在训练阶段的结构设计必须为推理的可执行性和性能提供保障。

    - **结构设计影响推理的资源占用**。
    例如Transformer的结构、注意力复杂度、参数规模、MoE的专家布局、是否有KV压缩等，都会在推理时决定显存占用与延迟表现。设计不当的结构可能在训练时表现良好，但在推理时根本无法高效运行。

    - **结构设计影响推理的可优化空间**。
    是否能够使用FlashAttention、长上下文机制、推理加速策略等，都依赖模型结构在训练阶段是否为这些优化留下空间，一个推理友好的结构设计能在部署阶段获得更高吞吐、更低延迟和更强的扩展性。这些设计往往必须在训练前便已确定，而无法在推理阶段临时补救。因此，推动模型推理效率的提升，需要在训练阶段就纳入系统性的结构设计考虑。

> FlashAttention依然是全局注意力机制，但将原本需要一次性计算和存储的大型注意力矩阵拆分为多个可在高速片上缓存中处理的小块，通过分块计算显著减少显存读写量，从而降低内存访问开销并显著提升推理与训练效率。

## 3 推理原理分析

因此，训练阶段决定模型学到了什么，推理阶段决定这些能力能否以可接受的速度和成本交付给用户。下面进入推理原理分析：先明确性能指标，再沿着一次请求的 Prefill 和 Decode 流程，定位计算、显存和带宽分别在哪里成为瓶颈。

训练是一次性的成本，而推理会被不断重复执行。随着大模型真正落地到各类应用场景，推理的规模正在急速扩大——Sam Altman 曾公开提到，OpenAI 每天生成超过 1000 亿个词；像 Cursor 这样的 AI 开发工具，每天也会产出数十亿行被用户采纳的代码。这说明**推理已经成为大模型成本中的主力，而非训练**。

为了更清晰地刻画推理效率，通常从以下四个核心指标来衡量：

**推理核心指标速查表**

| 指标 | 定义与计算 | 主导阶段 | 核心优化方向 |
| :--- | :--- | :--- | :--- |
| **TTFT**（Time To First Token） | 从发出请求到看到第一个输出 token 的耗时 | 请求排队 + **Prefill** | 降低排队延迟、前缀缓存（Prefix Cache）、FlashAttention、提示词压缩 |
| **ITL / TPOT**（Inter-Token Latency / Time Per Output Token） | 首 token 之后相邻输出 token 的平均间隔 | **Decode** | 降低 HBM 访存开销（GQA/MQA、量化）、推测解码、MTP |
| **E2E Latency**（端到端延迟） | 从请求到达到完整响应结束的总耗时，近似 $\text{TTFT} + (N_{\text{out}} - 1) \times \text{ITL}$ | **Prefill + Decode** | 综合缩短首字响应并加快逐 token 生成速度 |
| **Throughput**（系统吞吐量） | 系统单位时间内处理或生成的总 token 数（tokens/s） | **多请求并发服务** | Continuous Batching、显存高效管理（PagedAttention）、并行扩展 |

> **核心提示**：**高吞吐量并不等于低延迟**。大规模推理系统的总体吞吐量可以很高（每秒产出大量 token），但单条对话的响应仍可能很慢（例如上下文过长、分得算力较少或在队列中等待）。`吞吐量`衡量系统整体效率，而`延迟`直接决定单个用户的交互等待体验。

接下来先从 Transformer 的一次自回归推理开始，说明请求如何经历 Prefill 和 Decode、KV Cache 在哪里产生并被复用；然后再把这些过程转换为 FLOPs、HBM 数据传输量和算术强度，解释不同阶段为什么会呈现不同的性能瓶颈。最后，我们再讨论如何通过调度、输入的提示词压缩和模型结构改造，针对这些瓶颈进行优化。

### 3.1 Transformer

<div align="center">
  <img src="./images/10-2-Transformer推理过程.png" alt="Transformer推理过程" width="800">
  <p><em>图 2. Transformer推理过程</em></p>
</div>

在[自回归Transformer](https://jax-ml.github.io/scaling-book/inference/)的LLM推理中，一个核心优化点在于对已经存在的上下文，不需要每生成一个token就重新做完整前向计算。为此，推理通常分为两个阶段：**预填充**和**逐步生成**。

<div align="center">
  <img src="./images/10-3-自回归Transformer推理.png" alt="自回归Transformer推理" width="800">
  <p><em>图 3. 自回归Transformer推理</em></p>
</div>

- **预填充（Prefill）阶段**：模型一次性并行处理用户输入的全部 prompt token，并在每层、每个注意力头中计算出对应的 Key 与 Value（$K, V$），存入 **KV Cache**。
  - 缓存的价值在于避免重复计算：后续每生成一步，模型只需计算当前新 token 的 $(Q_t, K_t, V_t)$ 并追加进本层缓存，再让 $Q_t$ 与包含自身在内的完整缓存 $(K_{1:t}, V_{1:t})$ 做点积与加权求和，无需反复重算历史 token 的投影。

- **生成（Decode）阶段**：模型将上一步生成的新 token 映射为 embedding，逐层计算 $(Q_t, K_t, V_t)$ 并先将 $(K_t, V_t)$ 追加到本层 KV Cache 中，随后与完整缓存 $K = K_{1:t}, V = V_{1:t}$ 执行：

$$
\text{Attention}(Q_t, K, V) = \text{softmax}\left(\frac{Q_t K^{\top}}{\sqrt{d_k}}\right)V
$$

注意力输出（上下文隐状态向量）再经输出投影 $W_O$、残差连接与 FFN 传入下一层。

经过全部 Transformer 层与最终 LM Head 线性投影后，模型输出维度等于词表大小的未归一化分数 **logits**；经 softmax 归一化得到词表概率分布，采样生成下一个 token，如此循环直到生成终止符或达到最大长度。

> KV Cache 会占用显存，其总字节数等于 `2 × 批大小(B) × 层数(L) × 序列长度(S) × KV头数(H_kv) × 单头维度(d_h) × 单元素字节数`（乘 2 是因为 Key 和 Value 各存一份；标准 MHA 下 $H_{\text{kv}} \cdot d_h = D$ 恰好等于隐藏层维度，GQA/MQA 下 $H_{\text{kv}} < H$，缓存规模更小）。

需要注意——**KV Cache 适用于自回归推理模式**，因为过去的 token 一旦计算完成就不会被未来 token 改变，其 $(K, V)$ 可以安全复用。相比之下，以下两类场景与因果 KV Cache 存在本质区别：

- **双向注意力与频繁编辑的上下文（如 BERT、Encoder-only、掩码语言模型、文本编辑器）**：任一 token 的变动都会影响其他 token 的表示与 $QK^\top$ 权重及应加权的 $V$。因此已缓存的 $(K, V)$ 无法保持有效，序列一旦改动就必须重算全部 $(K, V)$，**不适合使用 KV Cache**。
- **扩散模型（Diffusion Models）**：注意力模块同样会计算 Key、Value，但它们是在单次前向中对所有空间位置并行生成的，且通常在每个`扩散步骤`（diffusion step）重新计算，不会随生成步数逐步累积。即使引入外部文本条件并在多个扩散步之间复用条件编码器的 KV，也仅针对静态条件表示，**并不等同于自回归模型中随序列长度持续增长并占用显存的 KV Cache**。

> 为什么当前大多数生成型模型如GPT系列、LLaMA系列、DeepSeek系列等采用自回归注意力架构，而不是像BERT那样的双向注意力?
>
> 1. 高效逐步生成：自回归模型按顺序预测下一个token，可用KV Cache前面计算的Key、Value，避免重复计算，实现流式生成和在线交互的高效推理。
> 2. 全局一致性 vs 计算开销：双向attention能访问前后上下文，提高理解和连贯性，但生成时需要多次全序列attention、迭代更新，计算和内存开销大，交互延迟高。
> 3. 工程折中与扩展性：自回归架构训练易扩展，虽然牺牲了即时全局修改能力，但在大规模部署中是最实用的折中方案。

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

> 说明：该玩具示例用手工构造的 `W_lm` 和确定性贪心解码（`argmax`）演示 Prefill 一次性写入前缀 KV、Decode 逐 token 追加缓存并与历史 KV 计算注意力的完整数据流；真实 LLM 则通过大规模训练学习多层注意力投影矩阵与 LM Head 权重。

目前主流大语言模型推理体系仍以 decoder-only 自回归 Transformer 为主，依靠 KV Cache 复用历史 $(K, V)$ 避免重复计算。随着上下文拉长，KV Cache 带来的显存与带宽开销日益突出，业界主要沿两条路线演进：

- **KV 压缩与稀疏注意力变体**：通过减少 KV 头数、低秩压缩或稀疏注意力范围来降低缓存负担，例如 [Transformer 变体（MQA、GQA、MLA、稀疏注意力机制、DSA 等）](https://github.com/xuhu0115/CS336-Chinese-co-construction/blob/main/docs/chapter4/chapter4_%E7%AC%AC%E5%9B%9B%E7%AB%A0%E8%AF%AD%E8%A8%80%E6%A8%A1%E5%9E%8B%E6%9E%B6%E6%9E%84%E5%92%8C%E8%AE%AD%E7%BB%83%E7%9A%84%E6%8A%80%E6%9C%AF%E7%BB%86%E8%8A%82.md)。
- **混合注意力架构（MiniMax-01）**：以结构化方式融合线性注意力（Lightning Attention）与全局 Softmax 注意力——每 7 个线性注意力模块后插入 1 个全局 Softmax 注意力模块，共 80 层，显著加速长上下文推理。

**MiniMax-01 的线性注意力机制 + Softmax 注意力机制**

<div align="center">
  <img src="./images/10-4-MINMAX混合注意力机制.png" alt="MiniMax-01 混合注意力机制" width="800">
  <p><em>图 4. MiniMax-01 混合注意力机制</em></p>
</div>

线性注意力机制通过将传统的点积Softmax注意力线性化，实现了在序列处理中的高效计算。在训练阶段，其复杂度为 $O(n d^2)$ ，并且在推理阶段可以通过递归更新累积项 $\sum K^\top V$ 来高效生成序列，这相比传统Softmax注意力在推理阶段仍然需要 $O(n^2 d)$ 的计算，显得尤为高效。

<div align="center">
  <img src="./images/10-5-推理时间对比.png" alt="推理时间对比" width="800">
  <p><em>图 5. 推理时间对比</em></p>
</div>

在自回归生成场景中，模型生成每个词时**只能看到前面已生成的词**，不能“偷看”未来。如果直接使用全局形式 $\phi(Q) (\sum K^\top V)$，相当于把整句话所有词的信息一次性混合，导致当前词**意外泄露未来信息**，违反自回归因果规则。

为此，推理计算时必须采用**前缀逐步累加**：每生成一个词，就将当前词的 $(K, V)$ 累加进状态矩阵，下一步只使用已经累加过的前缀信息，确保每个词的输出严格仅依赖历史前文。

> 逐步累加**无法像全句并行那样一次性算完所有词**，必须按顺序生成；但相比标准 Softmax 注意力，线性注意力在长序列自回归推理中优势显著：
> - **标准 Softmax 注意力（带 KV Cache）**：每步解码计算量随序列长度 $n$ 线性增长 $O(nd)$（整段累计 $O(n^2 d)$）。
> - **线性注意力（递归更新状态）**：每步计算量保持为与序列长度无关的常数 $O(d^2)$（整段累计 $O(n d^2)$）。

此外，纯线性注意力将变长历史压缩进固定大小的状态矩阵中，容易在长上下文精确检索与回忆任务上出现性能退化。

因此，尽管线性注意力自 2020 年（Katharopoulos et al.）系统提出以来不断演进，主流开源大语言模型（LLaMA 3、Qwen2.5、DeepSeek-V3、Mistral 等）仍未将其作为自回归生成的默认方案，而是更多探索**线性与全局注意力的混合架构**。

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

这段代码量化了自回归 LLM 推理中“偷看未来”造成的编码偏差，以及**前缀累加**如何严格维护因果性：

- **前 $L-1$ 个位置（`I`、`love`、`deep`、`learning`）**：因混入未来 token 信息，均与因果前缀累加结果存在非零偏差；由于不同未来项的加权贡献可能部分抵消，中间位置的偏差幅度不一定严格单调递减（例如 `learning` 的 L2 偏差 `0.046` 大于 `deep` 的 `0.030`）。
- **最后一个 token `<EOS>`**：不存在任何未来 token，两种方式的输出恒完全一致，差异严格为零（`[0. 0.]`）。

`前缀累加`是线性注意力用于自回归任务的核心技术：它通过增量更新在保持 $O(L d^2)$ 复杂度的同时严格保证因果性，防止未来信息泄露。

因果掩码阻止模型看到未来，自回归预测迫使模型根据前文推断下一个 token，注意力机制则从前文抓取关键线索——三者协同使模型能够高效且准确地学习语言规律。

目前线性注意力机制的使用，还有最近 Kimi K3 的 KDA 等，在前面的章节提到过了。

---

前面的 Transformer 机制说明了“数据为什么会被重复计算或重复搬运”，而算术强度进一步回答“这些计算相对于 HBM 数据搬运是否足够多”。因此，下面不再只描述 KV Cache 和矩阵乘法的形状，而是统一用 FLOPs/Byte 估计不同 `kernel` 的计算密集程度。

### 3.2 分析算术强度

**符号定义**

- **B**：批大小batch size，一次处理的文本序列数量（推理通常 B=1）；
- **D**：token embedding 维度，即隐藏层维度；
- **T**：下一次输出的 next token 数量。其中 Prefill 阶段为输入处理序列长度，而 Decode 阶段为 1；
- **S**：已经生成的 token 数量（用于生成 next tokens 输入的上下文）；
- **F**：前馈网络中的中间维度（通常约为 D 的四倍）；
- **H**：注意力头数（Q 的头数）；
- **$H_{kv}$** ：KV 的头数，MHA 时 $H_{kv}$ = H；GQA/MQA 时 $H_{kv}$ < H.

**算术强度(Arithmetic Intensity)**

算术强度（AI）是衡量 `Kernel级别` 的计算任务计算密集程度的核心指标，用于预测任务的性能瓶颈是 compute-bound 还是 memory-bound

$$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes Transferred}}$$

- FLOPs：**浮点运算次数**，即矩阵乘法中加法、乘法等操作的总量，一次加法、乘法操作算是`1 FLOPs`。而一次矩阵运算中同时包含乘加操作，算作为`2 FLOPs`；
- Bytes Transferred：**数据传输量**，即**Kernel**执行该任务时需要从**HBM读取和写入的数据总量**（字节）。

后续算术强度分析均假设数据类型为 **bf16（每元素占 2 字节）**，并分别拆解 Transformer 单层的 **MLP** 与 **Attention** 两部分。

无论是 MLP 还是 Attention，算术强度分析本质上都围绕数据移动展开：从 HBM 加载输入与权重，经片上存储进行数据复用与计算，完成后再将输出结果写回 HBM。

> 对于 FlashAttention 等优化方法，由于其*通过 tiling、片上缓存以及算子融合减少了中间张量的 HBM 读写次数*，从而降低了数据传输量，因为 FLOPs 几乎没有变化，因此提高了Arithmetic Intensity。

为了统一接下来的分析，后续默认每个完整 `kernel` 均包含最终输出写回 HBM 的过程。Transformer 每个组成部分的**数据流动过程可以抽象**为：

```text
HBM → L2 Cache → L1 Cache / Shared Memory → Registers → Tensor Core
      ↑                                                    ↓
      └────── L2/L1/Shared Memory/Registers 中的数据复用 ────┘
输出：Registers → L1/L2 → HBM
```

上述箭头抽象了单个矩阵乘法 kernel 的数据路径：Tensor Core 通常从 Registers 中取数，累加结果也先保存在 Registers，最终再经缓存层级写回 HBM。

L2、Shared Memory 与 Registers 中的复用取决于具体 tiling、算子融合与缓存命中情况，不能简单理解为所有权重都完整驻留 L2。后续公式统一把 HBM 读写作为主要数据传输量，实际算子融合程度不同时 HBM 流量也会变化。

① **MLP 部分**的核心操作是矩阵乘法。输入 $x$ 的形状为 $(B, T, D)$ ，通常先将前两维展平为 $N=BT$ ，再计算形如 $XW$ 的 GEMM。计算时需要从 HBM 读取输入和权重矩阵，完成计算后将结果写回 HBM：

**a. SwiGLU 激活 3 个权重矩阵**

$$\text{SwiGLU}(x) = \text{Swish}(xW_{\text{gate}}) \odot (xW_{\text{up}}), \quad \text{MLP}(x) = \text{SwiGLU}(x) \cdot W_{\text{down}}$$

其中三个权重矩阵形状分别为 $W_{\text{gate}} \in \mathbb{R}^{D \times F}$、$W_{\text{up}} \in \mathbb{R}^{D \times F}$、$W_{\text{down}} \in \mathbb{R}^{F \times D}$。

计算共包含 3 次矩阵乘法，形状为 $(B, T, D) \times (D, F)$ 或 $(B, T, F) \times (F, D)$：

$$\text{FLOPs} = 3 \times 2BTDF = 6BDFT$$

**数据传输**——读取输入 $x$（形状 $BTD$ ）+ 读取 3 个权重矩阵（形状均为 $DF$ ） + 中间结果和最终结果写回（两个中间结果 $BTF$ 逐元素相乘后产生 $BTF$ ，最终输出 $BTD$ ）。只计算与 HBM 相关的矩阵乘法部分的输入输出：

$$\text{Bytes Transferred} = 2(BTD + 3DF + 2BTF + BTD) = 4BDT + 6DF + 4BFT$$

*注：每项乘以 2 是因为 bf16 占 2 byte。其中 $BTD$ 出现两次分别对应读取输入和写回最终输出，$2BTF$ 对应 gate 和 up 两个中间结果写回，逐元素相乘使用*。

$$\text{AI}_{\text{SwiGLU}} = \frac{6BDFT}{4BDT + 6DF + 4BFT}$$

**b.其他 GLU 变体之类的激活函数(也有门控)**

所有 GLU 类激活函数的结构都是 $\text{GLU}(x) = \sigma(xW_{\text{gate}}) \odot (xW_{\text{up}})$ ，再接 $W_{\text{down}}$ 下投影。因此同样有 3 个权重矩阵、3 次矩阵乘法，FLOPs 与 SwiGLU 相同，Bytes Transferred 也相同。

**c.标准 FFN 的激活函数(无门控，2 个权重矩阵)**

计算原理为 $\text{FFN}(x) = \text{ReLU}(xW_1) \cdot W_2$ ，这个过程中只有 2 次矩阵乘法，2个矩阵：

$$\text{FLOPs} = 2 \times 2BDFT = 4BDFT$$

$$\text{Bytes Transferred} = 2(BTD + 2DF + BTF + BTD) = 4BDT + 4DF + 2BFT$$

$$\text{AI}_{\text{FFN}} = \frac{4BDFT}{4BDT + 4DF + 2BFT}$$

**MLP 算术强度的简化**

以 SwiGLU 为例，将分子分母同除以 $6DF$：

$$\text{AI}_{\text{SwiGLU}} = \frac{3BDFT}{2BDT + 3DF + 2BFT} = \frac{BT}{\frac{2}{3}\frac{BT}{F} + 1 + \frac{2}{3}\frac{BT}{D}}$$

当 $D \gg BT$ 且 $F \gg BT$ 时，分母中权重项 $3DF$ 远大于激活读写项 $2BFT + 2BDT$，近似有：

$$\text{AI}_{\text{MLP}} \approx \frac{3BDFT}{3DF} = BT$$

当 $BT \gg D, F$ 时，则由激活读写主导，算术强度不再随 $BT$ 增长，而是饱和于常数上限 $\frac{3DF}{2(D + F)}$。

标准 FFN 同理：当 $D \gg BT$ 且 $F \gg BT$ 时 $\text{AI}_{\text{FFN}} \approx 4BDFT / 4DF = BT$；当 $BT \gg D, F$ 时饱和于 $\frac{2DF}{2D + F}$。

> **结论**——当模型维度（$D, F$）远大于单次处理的 token 总数 $BT$ 时，MLP 部分的算术强度近似为 $BT$；当 $BT$ 远大于模型维度时，算术强度饱和于 $\Theta(D)$ 量级的常数上限。

---

MLP 的主要数据复用来自输入 token 在多个输出通道上的复用，以及权重 tile 在多个 token 上的复用。因此 Prefill 中 $BT$ 较大时容易获得较高算术强度；而 Decode 中每次仅有一个新 token，矩阵形状变窄，权重读写的固定成本难以摊薄。

明确这一点后，下面转向 **Attention**：它除了 Q/K/V 与输出线性投影外，还需处理随上下文长度 $S$ 增长的核心注意力。

② **Attention 部分**包含两类计算：**线性投影**（Q/K/V 与输出投影）以及**核心注意力**（$QK^T$ 分数计算 + $\text{Attn} \times V$ 加权求和），以下分别按 MHA 与 GQA/MQA 两种架构展开。

**线性投影部分：**

**a.MHA 标准多头注意力  ， $H_{kv}$ = H**

投影矩阵 $W_Q, W_K, W_V, W_{out}$ 均为 $D \times D$ ，共 4 个：

$$\text{FLOPs}_{\text{proj, MHA}} = 4 \times 2BTD^2 = 8BTD^2$$

核心注意力位于 QKV 投影与输出投影 $W_{out}$ 之间，因此线性投影需完成：读输入 $x$（$BTD$，假设 QKV 融合读一次）、读 4 个权重矩阵（$4D^2$）、写回 $Q, K, V$（$3BTD$），并在核心注意力后读取 $O_{\text{attn}}$（$BTD$）与写回最终输出（$BTD$）：

$$\text{Bytes Transferred}_{\text{proj, MHA}} = 2(BTD + 3BTD + BTD + BTD + 4D^2) = 12BDT + 8D^2$$

$$\text{AI}_{\text{proj, MHA}} = \frac{8BTD^2}{12BDT + 8D^2} = \frac{2BTD}{3BT + 2D}$$

当 $D \gg BT$ 时， $\text{AI}_{\text{proj, MHA}} \approx BT$ ；当 $BT \gg D$ 时， $\text{AI}_{\text{proj, MHA}} \approx \frac{2}{3}D$ 。

**b.GQA/MQA 组查询， $H_{kv}$ < H**

K、V的投影矩阵变为 $D \times D_{\text{kv}}$ ，其中 $D_{\text{kv}} = (H_{\text{kv}} / H) \cdot D$ ，Q 和 O 的投影仍为 $D \times D$ 。

$$\text{FLOPs}_{\text{proj, GQA}} = 2 \times 2BTD^2 + 2 \times 2BTD \cdot D_{\text{kv}} = 4BTD(D + D_{\text{kv}})$$

相应地，QKV 投影写回的数据量为 $BTD + 2BTD_{\text{kv}}$，权重总量为 $2D^2 + 2DD_{\text{kv}}$，加上读输入 $x$、读 $O_{\text{attn}}$ 与写回最终输出共 $3BTD$：

$$\text{Bytes Transferred}_{\text{proj, GQA}} = 2(4BTD + 2BTD_{\text{kv}} + 2D^2 + 2DD_{\text{kv}}) = 8BDT + 4BD_{\text{kv}}T + 4D(D + D_{\text{kv}})$$

$$\text{AI}_{\text{proj, GQA}} = \frac{4BTD(D + D_{\text{kv}})}{8BDT + 4BD_{\text{kv}}T + 4D(D + D_{\text{kv}})} = \frac{BTD(D + D_{\text{kv}})}{BT(2D + D_{\text{kv}}) + D(D + D_{\text{kv}})}$$

- **极限区间与退化关系**：当 $D_{\text{kv}} = D$ 时该式精确退化为 MHA 结果；当 $D \gg BT$ 时同样有 $\text{AI}_{\text{proj, GQA}} \approx BT$；当 $BT \gg D$ 时饱和于 $\frac{D(D + D_{\text{kv}})}{2D + D_{\text{kv}}}$。
- **计算与带宽收益**：K/V 权重参数量减少，既降低了从 HBM 读取权重的数据量，也减少了 K/V 线性投影的 FLOPs（如 $H_{\text{kv}}/H = 1/8$ 时线性投影总 FLOPs 减少 $43.75\%$）；不过 GQA 最核心的推理收益仍是把 KV Cache 显存占用与带宽消耗缩小为 MHA 的 $H_{\text{kv}}/H$。

**核心注意力部分：**

输入—— $Q$ 形状 $(B, H, T, d_h)$ ， $K$ 形状 $(B, H_{\text{kv}}, S, d_h)$  ， $V$ 形状 $(B, H_{\text{kv}}, S, d_h)$  ，其中 $d_h = D/H$ 。

**a.MHA 对核心注意力的影响**：

- $Q K^T$ ：$(B, H, T, d_h) \times (B, H, d_h, S) \to (B, H, T, S)$ ，$\text{FLOPs} = 2BHTSd_h = 2BTSD$ ；
- $\text{Attn} \times V$ ：$(B, H, T, S) \times (B, H, S, d_h) \to (B, H, T, d_h)$ ， $\text{FLOPs} = 2BHTSd_h = 2BTSD$ .

$$\text{FLOPs}_{\text{core，MHA}} = 4BTSD$$

数据传输（从 HBM 读 Q/K/V，写回输出）：

$$\text{Bytes Transferred}_{\text{core}} = 2(BTD + BSD + BSD + BTD) = 4BDT + 4BDS$$

读取 Q（ $BTD$ ）+ 读取 K cache（ $BSD$ ）+ 读取 V cache（ $BSD$ ）+ 写回输出（ $BTD$ ）。

$$\text{AI}_{\text{core，MHA}} = \frac{4BTSD}{4BDT + 4BDS} = \frac{TS}{T + S}$$

*注：核心注意力部分的算术强度与 $D$ 无关，仅取决于序列长度*。

**b.GQA/MQA 对核心注意力的影响**：

GQA 下 KV cache 大小缩小为 $(B, H_{\text{kv}}, S, d_h)$ ，**FLOPs 不变因为 Q 仍有 H 个头**，但 Bytes Transferred 中读取 KV cache 的部分缩小：

$$\text{Bytes Transferred}_{\text{core, GQA}} = 2(BTD + 2B \cdot H_{\text{kv}} \cdot S \cdot d_h + BTD) = 4BDT + 4B S D_{\text{kv}}$$

$$\text{AI}_{\text{core, GQA}} = \frac{4BTSD}{4BDT + 4BSD_{\text{kv}}} = \frac{TS}{T + S \cdot (D_{\text{kv}}/D)}$$

GQA 通过减少 KV cache 的传输量，提高了核心注意力部分的算术强度，使 Decode 阶段更容易接近 compute-bound。

**Attention 算术强度的简化**

将线性投影和核心注意力合并（以 MHA 为例）：

$$\text{FLOPs} = 8BTD^2 + 4BTSD$$

$$\text{Bytes Transferred} = (12BDT + 8D^2) + (4BDT + 4BDS) = 16BDT + 8D^2 + 4BDS$$

$$\text{AI}_{\text{Attention}}=\frac{8BTD^2 + 4BTSD}{16BDT + 8D^2 + 4BDS}$$

---

前面的公式给出了单个 `kernel` 的近似值，但实际推理还取决于请求处在哪个阶段。Prefill 一次处理一段已知输入，Decode 则每次只处理新生成的 token，即二者的 $T$、$S$、矩阵形状和数据复用方式不同，因此必须分开讨论——

对于 Prefill、Decode 阶段，Attention 算术强度简化结果不一样，而**Prefill 与 Decode 阶段**的关键区别在于 $T$ 和 $S$ 的取值：

| 阶段                |    T 的含义           |  S 的含义|
| ------------------- | --------------------------- |------------------------ |
| **Prefill**     |输入Prompt的长度           |等于T(self-attention,Q/K/V来自于统一输入)|
| **Decode** | 每次生成的 token 数量|已生成的全部上下文长度|

**Prefill 阶段（$T = S$）**

- **MLP 与 Attention 线性投影部分**：
  - 当总 token 数远小于模型维度（$BS \ll D, F$）时，权重读取占主导，二者算术强度均近似为 $\text{AI}_{\text{MLP}} \approx \text{AI}_{\text{proj}} \approx BT = BS$；
  - 当长上下文或大批量使 $BS \gg D, F$ 时，激活读写占主导，算术强度饱和于 $\Theta(D)$ 量级的常数上限（SwiGLU 为 $\frac{3DF}{2(D+F)}$，MHA 投影为 $\frac{2}{3}D$，GQA 投影为 $\frac{D(D+D_{\text{kv}})}{2D+D_{\text{kv}}}$）。
- **Attention 核心部分**：代入 $T = S$，MHA 下 $\text{AI}_{\text{core, MHA}} = \frac{S}{2}$；GQA/MQA 下 $\text{AI}_{\text{core, GQA}} = \frac{S}{1 + H_{\text{kv}}/H}$（若采用因果掩码跳过上三角计算，上述核心注意力的 FLOPs 与算术强度均减半）。

对于较长序列 $S$ 或较大 $BS$，无论是处于 $\approx BS$ 区间还是饱和于 $\Theta(D)$ 上限，算术强度都远高于 GPU 算力带宽比，MLP 与 Attention 均属于 compute-bound。

> **Prefill 阶段结论**：只要单次处理的 token 总数 $BS$ 足够大（batch size 较大或输入序列较长），主要瓶颈为 **compute-bound**，Prefill 吞吐量主要受 GPU 算力限制。

**Decode 阶段（$T = 1$，逐 token 生成）**

当 $D \gg B, F \gg B$（因 $T=1$，满足 $D \gg BT, F \gg BT$）时：

- **MLP 与 Attention 线性投影部分**：MHA 与 GQA 下均有 $\text{AI}_{\text{MLP}} \approx \text{AI}_{\text{proj}} \approx B$。当 $B = 1$ 时算术强度仅为 $1$，远低于 GPU 算力带宽比，属 memory-bound；增大 batch size 可直接提升这部分算术强度（Continuous Batching 的核心动机）。
- **Attention 核心部分**：代入 $T = 1$：
  - **MHA**：$\text{AI}_{\text{core, MHA}} = \frac{S}{S + 1} \approx 1 \quad (S \gg 1)$；
  - **GQA / MQA**：$\text{AI}_{\text{core, GQA}} = \frac{S}{1 + S \cdot (H_{\text{kv}}/H)} \approx \frac{H}{H_{\text{kv}}} \quad (S \gg H/H_{\text{kv}})$（例如 Llama-3 70B 中 $H/H_{\text{kv}} = 64/8 = 8$）。虽较 MHA 提升 $H/H_{\text{kv}}$ 倍，但仍远低于现代 GPU 算力带宽比（通常 $> 100$ FLOPs/Byte），依然是 **memory-bound**。

> **Decode 阶段结论**：在典型推理场景（$B=1$ 或较小）下，主要瓶颈为 **memory-bound**，性能受限于 HBM 带宽——模型每步都要搬运全部权重参数与 KV Cache，却只做极少量计算。

**Prefill vs Decode 算术强度与瓶颈对比表**

| 对比维度 | Prefill 阶段 | Decode 阶段（逐 token） |
| :--- | :--- | :--- |
| **输入长度 $T$ 与上下文 $S$** | $T = S$（整段 Prompt 一次并行处理） | $T = 1$，$S$ 为已生成的全部上下文长度 |
| **MLP / 线性投影 AI**（$\text{AI}_{\text{MLP}}, \text{AI}_{\text{proj}}$） | $BS \ll D$ 时 $\approx BS$；$BS \gg D$ 时饱和于 $\Theta(D)$ | $D \gg B$ 时 $\approx B$（$B=1$ 时仅为 $1$） |
| **核心注意力 AI（MHA vs GQA）** | MHA: $\frac{S}{2}$；GQA: $\frac{S}{1 + H_{\text{kv}}/H}$（因果掩码减半） | MHA: $\approx 1$；GQA: $\approx \frac{H}{H_{\text{kv}}}$（与 $B$ 无关） |
| **主导硬件瓶颈** | **Compute-bound**（受 GPU 峰值算力限制） | **Memory-bound**（受 HBM 访存带宽限制） |
| **典型优化方向** | FlashAttention、算子融合、提示词压缩 | Continuous Batching、GQA/MQA、INT8/INT4 量化、模型并行 |

这也是为什么推理优化的核心方向包括：
- **增大 batch size（Continuous Batching）**：提高 MLP 和线性投影的算术强度；
- **GQA/MQA**：减少 KV Cache 读取量，提高核心注意力的算术强度；
- **量化（INT8/INT4）**：减少权重和 KV Cache 的访存字节数；
- **模型并行**：聚合多卡 HBM 总带宽。

---

*一个值得深入思考的问题是：为什么增大 batch size 往往能够提升算术强度，从而提高 LLM 的计算吞吐量，但这种收益是否存在上限，其边界又由什么因素决定*？可以从以下 3 个角度进行分析：

① **算力饱和与“拼车效应”**

增大批次大小 $B$ 是让 GPU 从“空闲”转向“饱和”的关键手段。可以把 GPU 推理想象成一辆大客车：模型权重是沉重的车身，输入请求是乘客。

如果每次只拉 1 位乘客（$B=1$），每趟行程都要拖动几十 GB 的车身，极不划算；一次拉满 $B$ 位乘客即可摊薄固定访存成本，充分利用矩阵并行度与算术强度，大幅提高系统整体吞吐量。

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

- **吞吐 vs 延迟分化**：动态合批能提升系统总体吞吐，但单条请求的延迟仍受 KV Cache 访存带宽限制；
- **长度膨胀效应**：随序列长度增长，KV Cache 线性扩大，单步读取耗时随之升高；
- **原地增量追加**：每生成一个新 token，直接将新的键值对追加到原有 KV Cache 末尾，无需重建整份缓存。

② **串行诅咒与记忆负担**

然而，LLM 的自回归特性决定了它无法像训练阶段那样并行生成 token。无论批次多大，生成过程都像“成语接龙”：必须先确定上一个字，才能决定下一个字。

更棘手的是，每生成一个新 token 都必须访问此前全部已生成 token 的键值对（KV Cache）。随着序列变长，这个“记忆库”不断膨胀，使每步原本轻量的计算演变为频繁搬运历史信息的重负，直接推高单条请求延迟。

③ **内存墙与速度瓶颈**

这就引出了推理的终极瓶颈——**内存墙**。解码阶段 GPU 计算单元常常空闲等待 HBM 将庞大的 KV Cache 搬运过来，实际计算耗时反而很短。

动态合批只是让“大客车一次拉更多乘客”以提升吞吐，并不能让车速本身变快；对单个用户而言，GPU 算力再强，只要显存读取速度跟不上，单请求生成延迟就无法降低。

*解码阶段会依据模型输出的词汇表概率分布，选取一个 token 作为生成结果（如取最大概率、按分布采样等），并将其作为下一步输入继续生成。*

> **核心结论**：增大批量 $B$ 能摊薄模型权重的 HBM 读取开销、提升 MLP 与线性投影的算术强度与系统总体吞吐；但不同请求的 KV Cache 彼此独立、无法跨请求共享，核心注意力的算术强度始终受限于约 $H/H_{\text{kv}}$（MHA 约 1，GQA 为组大小）且与 $B$ 无关。当序列很长、KV Cache 流量超过权重流量后，解码层整体算术强度会被拉向 $H/H_{\text{kv}}$，单请求延迟仍受显存带宽制约。

算术强度分析解释了“为什么不同阶段受不同硬件资源限制”，但我们感受到的模型性能还要通过 TTFT、ITL/E2E Latency 和 Throughput 来描述；同时，调度策略会把单请求的 Decode 组织成系统级批处理。因此，下面把内核级瓶颈和服务级指标连接起来。

### 3.3 延迟 vs 吞吐量

在分析算术强度之后，还需要理解其在实际 LLM 自回归生成推理场景中的性能影响。其中，Latency与 Throughput 是衡量 LLM 推理性能的两个核心指标。

**核心性能指标**

| 指标                   |  优化目标                         |
| ------------------- | --------------------------- |
| **延迟**     | 降低，以提升用户交互**流畅度**            |
| **吞吐量** | 提高，以提升系统整体**处理能力**和**资源利用率** |

值得注意的是，追求极致延迟通常针对单请求优化；而追求极致吞吐量通常倾向于增加批次，但批次大小并非吞吐量或延迟的唯一决定因素——大批次不一定带来高吞吐量，小批次也不必然意味着低延迟，实际效果还取决于`GPU`利用率、请求`长度分布`、`KV Cache效率`以及`调度策略`等多重因素。

**批量处理**

KV Cache 虽大幅消除了历史 token 的重复计算，却将额外开销转移到了显存容量与 HBM 带宽上，使得小批次 Decode 阶段 GPU 计算核心利用率偏低；因此需要借助批量处理摊薄权重访存开销，进一步提升系统吞吐量。

**批处理演进对比表**

| 批处理方式 | 调度粒度 | 核心机制 | 主要优势与局限 |
| :--- | :--- | :--- | :--- |
| **静态 Batching**（Static Batching） | 固定批次级 | 预先凑齐固定数量的请求一起执行，待批内最长请求结束后再释放槽位 | 实现简单，但短请求完成后需空等并填充 padding，GPU 算力浪费严重 |
| **动态 Batching**（Request-level Dynamic Batching） | 请求级 | 按时间窗口动态收集到达请求组批，避免死等凑满固定批大小 | 降低排队空等，但批次内仍需等待最长请求全部生成完毕才释放槽位 |
| **连续 Batching**（Iteration-level Continuous Batching） | **单步解码迭代级** | 每完成一步 token 迭代，立即移出已结束请求并在下一迭代补入新请求 | 消除长短请求互相拖累，大幅提升 GPU 利用率与在线服务吞吐量 |

迭代级调度的核心流程如下：

```text
迭代 k  : [请求1(生成T3), 请求2(生成T2→结束)] -> GPU 并行计算
迭代 k+1: [请求1(生成T4), 请求3(新插入/T1)]  -> 无需等待请求1结束即可补入新请求
```

**增益**：显著提高整体吞吐量，尤其适合在线服务与请求输出长度差异悬殊的场景。

**权衡**

| 目标            | 权衡点         | 说明                                      |
| ------------ | ---------- | -------------------------------------- |
| **延迟 vs 吞吐量** | 批次大小        | 增加batch size → 吞吐量提高，但单请求延迟可能增加        |
| **效率 vs 精度**  | 优化技术选择      | KV Cache或量化等优化必须保持**自回归因果性**和**语义准确性** |
| **显存 vs 性能**  | KV Cache占用 | 随序列长度线性增长，限制最大序列长度或批次大小                 |

**总结**：

1.  KV Cache 能以额外显存和带宽开销换取更低的重复计算成本，但是当其规模过大时内存压力会抵消其收益，反而降低生成速度。
2. 批量处理提升整体吞吐量。
3. 结合两者可在高吞吐量和低延迟之间实现工程平衡。
4. 工程优化必须考虑显存、序列长度、请求长度分布等实际因素。

其中，批处理主要改善生成阶段的资源利用率，而输入 prompt 的长度决定了 Prefill 工作量、初始 KV Cache 大小以及后续每一步需要读取的历史长度。由此，提示词压缩成为另一条直接作用于输入规模和 KV Cache 的优化路径。

### 3.4 提示词压缩

在自回归 LLM 中，用户输入的`提示词（prompt）`并非“免费”：模型需先分词、映射为嵌入，并在每层计算与缓存全部前缀 $(K, V)$ 供后续复用。过长或过于详尽的 prompt 不仅会挤占大量显存，还会增加后续每步生成的注意力计算与访存量，拉长推理延迟。

此外，冗余或无关的信息还可能“稀释”模型的注意力分配，使输出质量不升反降。为在尽量缩短 prompt 的同时保留关键信息，常见的提示压缩策略可分为三类：

**1. 硬提示压缩**

硬提示压缩旨在通过`缩短长度`或`降低复杂度`来简化自然语言提示，同时仍能有效引导模型生成期望的响应。常用方法包括两类：

<div align="center">
  <img src="./images/10-7-硬提示词压缩.png" alt="硬提示词压缩" width="800">
  <p><em>图 7. 硬提示词压缩</em></p>
</div>

- 选择`prompt`中的关键内容：
    - **基于句子、token相关性筛选**，利用句子编码器或文本嵌入，将prompt的句子或token与查询内容进行匹配，按相关性排序，剔除低相关性部分；对于大型LLM，可根据模型容量限制适当减少token数量，保留语义最相关的token。
    - **动态控制token数量**，可以通过强化学习训练一个token控制器，根据查询难度动态调整prompt长度，以兼顾效率与输出质量。

- 改写与压缩提示：
    - **简洁化表达**，将冗长提示压缩为更短、清晰的表述，同时遵守生成长度限制，保持原句子语义不变；
    - **保留核心上下文**，通过动态注意力或文档摘要策略，从大量文档中提取最重要的内容，融合到简化后的prompt中。

**2. 软提示压缩**

软提示词摆脱了对离散token的依赖，通过学习一组连续向量来替代或补充自然语言提示。在`训练`阶段，这些向量作为可学习参数，通过反向传播引导模型产生期望输出；在`推理`阶段，这些向量可直接作为Transformer输入的前缀或以特定方式注入注意力机制，无需映射回离散token，直接以embedding的形式参与计算，常见的软提示词策略可分为两类：

<div align="center">
  <img src="./images/10-8-软提示词压缩.png" alt="软提示词压缩" width="800">
  <p><em>图 8. 软提示词压缩</em></p>
</div>

- 固定LLM参数的方法：通过`优化输入`表示，在**保持原始LLM参数冻结的同时**，提供了多样化的提示压缩策略，这些方法显著提升了计算效率与内存利用率，使得LLM能更高效地应用于广泛的任务场景。
- 基于要点词元的方法：通过`将上下文转化为紧凑且可复用的词元`，**提供了一种强大的输入长度缩减框架**,这类方法带来了显著的效率提升，但通常需要更新LLM的参数，以实现有效的压缩与集成。

软提示压缩的优点在于能够突破离散自然语言表达的限制，实现更高的压缩比（如将数百至上千个 token 压缩为少量连续记忆向量）；部分方法（如外接编码器或投影器）还可在冻结主 LLM 权重的前提下部署。然而，需要注意的是：

- **额外编码开销**：压缩后的软提示虽能显著缩短主 LLM 需处理的序列长度并减小 KV Cache，但生成这些连续压缩向量本身通常需要额外的编码器前向计算（若压缩后的上下文可跨请求复用，该开销可被摊薄）；
- **可解释性**：软提示是连续向量，向量本身不对应任何可读的词语或语义概念。每个向量存在于高维空间中，不同维度的组合共同作用于模型行为，因此可解释性较低且不直观；
- **泛化能力**：软提示压缩模块通常是针对特定任务或训练数据学习的，压缩与还原效果对训练分布之外的情况较敏感，泛化能力通常不如显式的自然语言提示，对`prompt`风格变化尤其敏感。

> 从推理机制上看，硬提示词压缩与软提示词压缩的共同目标都是**缩短**送入主 LLM 的有效序列长度：前者输出更短的离散 token 序列，后者输出数量远少于原文的连续压缩向量直接注入模型输入表示中（需注意与参数高效微调中的 Prompt Tuning 区分——Prompt Tuning 是在原输入前额外拼接可学习前缀以适配任务，会增加而非缩短序列长度）。

**3. 在视觉层面进行prompt压缩**

<div align="center">
  <img src="./images/10-9-DeepSeek-OCR结构.png" alt="DeepSeek-OCR结构" width="800">
  <p><em>图 9. DeepSeek-OCR结构</em></p>
</div>

在视觉层面进行prompt压缩可以分为三个步骤：

**Step1 文本 → 图像**：将原始文本prompt转化为一张图片，可以是文字渲染图或经过特殊视觉编码的图像表示；

**Step2 视觉编码与读取**：通过视觉编码器（如 DeepSeek-OCR 中的 DeepEncoder，串联 SAM ViTDet、16× 卷积压缩器与 CLIP ViT 图像编码器）将渲染图像直接压缩编码为少量视觉 token，再交由语言模型解码器读取处理；

**Step3 压缩效果**：视觉编码将长文本压缩为固定维度的图像表示，从而减少`序列长度`或`token数量`对自回归模型的计算压力。

**提示词压缩方案对比表**

| 方案类型 | 输入表示形式 | 序列长度变化 | 核心优势与局限 |
| :--- | :--- | :--- | :--- |
| **硬提示词压缩** | 筛选或改写后的离散 token 序列 | 显著缩短 | 保留自然语言可读性与通用性，无需改动主模型；压缩比受离散表达上限限制 |
| **软提示词压缩** | 少量连续压缩向量（embedding） | 显著缩短 | 突破离散表达限制、压缩比高（部分可冻结主 LLM）；需额外编码开销，可解释性与跨分布泛化较弱 |
| **视觉压缩（如 DeepSeek-OCR）** | 文本渲染图像 → 少量视觉 token | 显著缩短 | 借助视觉编码器高倍压缩超长文本；依赖视觉编码链路与图像读取精度 |
| **对照：PEFT Prompt Tuning** | 原文本 + 额外可学习前缀向量 | **增加而非缩短** | 参数高效微调（任务适配）方法，并非缩短上下文的推理压缩方案 |

## 4 相关研究

前面的讨论主要围绕标准自回归 Transformer 展开：通过 KV Cache 减少重复计算，通过 GQA/MQA、算子融合、批处理和提示词压缩降低数据搬运或调度成本。但这些方法大多仍保留“逐 token 生成”的基本范式。接下来转向模型结构和生成范式本身，观察能否从记忆形式、并行方式或大小模型协作等层面改变瓶颈。

本节按三条思路展开：状态空间模型用连续状态替代显式的长 KV Cache；扩散模型 token 级自回归约束，以换取块内并行；草稿模型与推测解码则保留目标模型的自回归语义，通过“小模型起草、大模型验证”摊薄大模型的串行解码成本。它们都在追求更快推理，但所承担的质量、训练成本和系统复杂度并不相同。

### 4.1 状态空间模型

<div align="center">
  <img src="./images/10-10-状态空间模型.png" alt="状态空间模型" width="800">
  <p><em>图 10. 状态空间模型</em></p>
</div>

状态空间模型（SSM）可视为对传统 `RNN` 的扩展，在信号处理与长序列建模中表现出色，近年也被广泛引入自然语言上下文建模。

与自回归 Transformer 依赖显式 KV Cache 不同，SSM 通过隐状态的连续更新与训练学得的权重矩阵建模长程依赖。在长序列处理上，SSM 的计算复杂度低于标准自回归 Transformer，推理速度通常更快。

然而，部分SSM实现仍可能在处理极长序列时面临长期依赖保持的挑战。具体而言，在训练过程中，隐藏状态的反向传播可能出现梯度消失或爆炸，导致长期信息衰减从而在某些文本生成或理解任务中影响模型的整体性能。为了改善SSM在长期依赖建模中的能力，出现了一些改进的状态空间模型与循环序列架构，例如：

- Mamba：让 SSM 的参数（$\Delta, B, C$）随当前输入动态变化（选择性机制），实现对历史信息的选择性记忆与遗忘，并结合硬件感知的并行扫描算法高效计算。
- 其他基于RNN的方法（如LSTM）：不是SSM的直接变体，其通过门控机制解决长期依赖问题。
- S5：在S4的基础上，将多个独立的单输入单输出（SISO）SSM 替换为单个多输入多输出（MIMO）SSM，并改用时域并行扫描（parallel scan）替代全局卷积核来高效计算整段序列。

SSM 的核心变化是“如何保存历史”：它把历史信息压缩到递归更新的状态中，从而没有了显式 KV Cache 的依赖，但它仍然需要处理序列状态（通过存储的隐藏中间状态）。下面进一步改变“如何生成”：扩散模型尝试在位置维度或块内并行恢复多个 token，以减少严格逐 token 解码带来的串行等待。

### 4.2 扩散模型

<div align="center">
  <img src="./images/10-11-扩散模型.png" alt="扩散模型" width="800">
  <p><em>图 11. 扩散模型</em></p>
</div>

如 3.1 节所述，全序列扩散语言模型无法像自回归模型那样直接复用逐 token 累积的因果 KV Cache；不过，扩散模型在单次前向中可并行更新多个位置的 token，提高了每次加载权重时的算术强度。

因此，在**小批量、显存带宽受限**的解码场景下，扩散模型具备降低单请求延迟的潜力；但在大批量、算力已趋饱和的场景下，多步迭代去噪与双向注意力带来的额外计算量会削弱其速度优势。

然而，扩散模型天然擅长空间维度建模，而自然语言本质上是存在严格因果依赖的时间序列，因此扩散模型在生成长文本或强逻辑内容（如代码）时容易出现逻辑或语法错误。

研究发现，扩散语言模型解码时会优先提交**高置信度 token**，而将高熵的**低置信度 token**——尤其是“因为”“所以”“但是”等逻辑连接词——系统性推迟到后期生成，从而引发两类问题：

- **置信度捷径**：单个 token 在局部上下文中看起来高度合理，但由于其真正的长程依赖尚未被解决，组合起来就会出现逻辑错误，即模型"看到局部正确的捷径"就过早提交了却忽略全局约束。

- **先答后推理**：模型倾向于在推理链尚未展开时就提交最终答案，导致后续生成的推理过程很容易变为对已有答案的事后合理化，而非真正的逻辑推导，推理链与结论之间出现因果倒置。

换句话说，扩散模型在完成推理的速度上有优势，但在保证上下文一致性和因果逻辑方面可能不如自回归模型。因此，想要把扩散模型运用于LLM中需要面临的挑战：

1. **上下文一致性不足**

   - 扩散模型本质上是非自回归（NAR）并行生成，难以严格保证长序列的因果依赖与全局语义连贯性。
   - 对于LLM任务，尤其是长文本生成或复杂推理，单纯并行生成的token容易出现逻辑或语义不一致。

2. **离散token对齐问题**

   - 传统扩散模型依赖预测噪声或score，再映射回离散token，这会在token分布空间引入额外偏差。
   - 若直接将扩散生成序列作为LLM输入，需要处理token对齐和概率分布匹配问题。

3. **推理效率与 KV Cache 调度** 尽管扩散模型并行生成可降低逐token前向计算，但在与自回归模型结合时，需要设计合理的proposal‑verify流程，保证KV Cache调用次数显著减少，否则仍可能产生高延迟或显存压力。

**LLaDA 2.0率先将扩散语言模型做到千亿体量发展过程**

**1.掩码去噪语言模型（MDLMs）背景**

掩码去噪语言模型提供了一种新的文本生成思路。与AR模型不同，MDLM将文本生成视为一个**迭代去噪的过程**：在每次前向传播中，部分词元会被随机掩码，模型的任务是根据未被掩码的上下文恢复原始词元。

这种范式转变推动研究者探索**从零训练 MDLM** 的潜力：

- **密集 MDLM（`LLaDA`）**：完全从零训练的 8B 规模 MDLM 在能力上已可与同规模自回归模型媲美。
- **MoE 扩展（`LLaDA-MoE`）**：首次将混合专家架构引入 MDLM，在效率与能力上均优于密集模型，验证了 **MDLM 与先进 MoE 架构的兼容性和可扩展性**。

需要注意的是，由于`MDLM`与`AR`模型在训练动态上存在根本差异，AR模型常用的训练策略和超参数往往不适用于MDLM。为此，一些研究工作如 Quakka和OpenMoE2专门研究了MDLM的缩放特性和训练策略，为新兴的去噪生成范式提供了系统性指导。

**2.利用自回归模型初始化去噪模型**

考虑到AR模型具备强大的知识容量和优秀性能，近期研究尝试**用预训练AR模型初始化MDLM或DLM**，以降低训练成本并缩小性能差距，例如：

- **DiffuLLaMA（DiffusionLLaMA）**：在从预训练 AR 模型适配转换过程中采用**注意力掩码退火策略**，逐步将因果注意力过渡为双向注意力。
- **Dream-7B**：采用基于 Qwen2.5-7B 的 AR 权重移位初始化，并结合 **CART（上下文自适应词元级噪声重调度）** 损失重加权方案，平衡词元级学习动态。

- **RND1**

  - 在初始化阶段就将AR模型的因果注意力直接转换为双向注意力。
  - 为保留原AR模型的知识密集能力，训练时限制了密集层参数更新，防止灾难性遗忘。

**3.块扩散语言模型（BDLMs）**

块扩散语言模型提出了一种**混合生成范式**，将扩散建模与自回归建模结合起来：

- **块内部**：通过扩散过程恢复被掩码的词元。
- **块之间**：以自回归方式顺序生成。
- 优点：

  - 支持可变长度文本生成。
  - 可以复用KV-cache，提高推理效率。

基于AR模型初始化的BDLM，例如**SDAR**在不同块大小和优化策略下，能够达到与AR基础模型相当的性能。

**块（Block）的定义说明**

> LLM中引入的扩散模型，所谓的“块”指的是在文本序列的位置维度上严格连续的一段token，其划分目的是在保持语言因果结构的前提下引入并行去噪。这一概念不同于Transformer中基于语义相似性、结构信息或计算效率所进行的分块。

**扩散块的划分示意**

```
token索引值:   1    2    3    4    5    6    7    8    9    10   11
               │    │    │    │    │    │    │    │    │    │   │
片段:          x1   x2   x3   x4   x5   x6   x7   x8   x9  x10  x11
              └───────条件输入不参与扩散───────┘   └──── block ────┘
```
*同一个block中的token会被并行处理即同时生成、修改。*

**4.现有局限**

虽然这些方法在中小规模（7B~30B）上表现良好，但仍存在几个挑战：

- **可扩展性有限**，基于AR初始化的扩散模型在超大规模上训练的可行性尚未充分验证。
- **训练效率低**，块扩散训练步骤多，限制了在大规模语料上训练超大模型的效率。

**5.LLaDA2.0训练范式**

研究不是从零开始训练扩散模型，而是采用在AR模型训练过程采用扩散风格输入数据，也就是AR迁移学习转换为扩散模型，这一范式转换有3个阶段：(1) 从AR到全序列掩码扩散模型的持续预训练；(2) 块扩散预训练，实现从标记级到块级扩散建模的过渡；(3) 后续进行有监督微调、直接偏好优化，以实现对齐并进行任务专项优化。

<div align="center">
  <img src="./images/10-12-LLDaA2.0训练过程图示.png" alt="LLaDA 2.0训练过程图示" width="800">
  <p><em>图 12. LLaDA 2.0训练过程图示</em></p>
</div>

**Step 1：渐进式块大小预热**

渐进式块大小预热阶段的核心思想，是**通过逐步增大生成块的大小，引导模型逐渐适应更大范围的并行去噪与上下文建模能力**。

在训练初期，模型以**接近自回归**的方式工作为每个block的大小较小在极端情况下等价于单个token，模型主要学习在严格因果约束也就是遵循时间序列情况下进行稳定预测。随着训练推进block大小逐步增大，模型开始在**块内并行预测多token**，同时仍保持**块间的自回归顺序**，这一过程可以理解为：

- **块内感受域逐步扩大**  随着block大小的增加，模型需要在**同一个block内联合建模多个连续位置的token**。这些token在训练时通常处于被噪声扰动、被mask的状态，模型通过一次前向传播block内的多个位置进行**并行预测与一致性建模**，而不再局限于单一token的逐步生成；
- **注意力结构逐步转变**  训练早期，模型主要遵循**严格的token级自回归因果注意力**，随着 block扩大模型在**block内允许使用非因果（双向）注意力或去噪式建模**，以充分利用块内上下文信息进行联合恢复。同时，**block与block之间仍然保持自回归的因果顺序**，从而在保证长程依赖建模稳定性的以及训练模型有*边思考边修正*的能力。

通过这种渐进式训练策略，模型无需在早期就直接面对大规模并行去噪的困难任务，而是**平滑地从自回归建模过渡到扩散、去噪风格的表征学习**。这有助于：

- 稳定训练过程，避免大`block`带来的优化不稳定；
- 逐步提升模型对**长上下文、复杂掩码模式以及块内联合一致性**的建模能力；
- 使AR初始化的模型权重更自然地适配后续的扩散模型生成范式。

> 由于拼接在同一条训练序列中的不同文档在语义上互不相关，直接计算全局注意力会产生跨文档的虚假依赖与语义混淆，从而影响双向注意力训练的稳定性。为此引入文档级注意力掩码（Document-level Attention Mask），将自注意力严格限制在各自文档边界之内（见图 12 右侧）；而在**同一文档内部**，BDLM 仍保持块内双向（$M_{\text{BD}}$）、块间因果（$M_{\text{BC}} / M_{\text{OBC}}$）的块扩散注意力模式。

**Step2：对第一阶段得到的模型进行稳定训练**

Warmup 阶段结束、块大小增至全序列长度 4096 并切换至全序列 MDLM 模式后，训练不再像块扩散（BDLM）那样需要同时拼接带噪序列 $x_t$ 与干净序列 $x_0$（输入长度 $2L$）。

此时模型仅需处理长度为 $L$ 的带噪序列（见图 12 中间 `Doc-level Full Attention Mask`），显著降低了注意力计算开销，使数据在 MDLM 范式下得以更高效处理。

随着模型适应该模式，稳定训练阶段的重点转向在经过筛选的大规模语料库上进行广泛训练，**以进一步提升第一阶段模型的扩散表征能力**。在此阶段，每个输入序列作为单个块进行处理，块大小固定为4096，使块内注意力覆盖整个序列（同时仍遵循文档边界隔离），并等效于经典的MDLM设置。

**Step 3：块大小衰减（从全序列 MDLM 过渡回紧凑 BDLM）**

前两阶段的大规模 `MDLM` 稳定训练完成后，模型已充分掌握全局去噪与长上下文建模能力。接下来，将块大小从 4096 逐步衰减至更小值（如 32），平滑过渡回紧凑的块扩散（`BDLM`）模式。

该模式下，每个块内部保持双向并行去噪，块与块之间保持完整因果注意力（每个块可关注同文档内所有前置块，见图 12 左下角），既保留长程上下文依赖，又支持推理期的块级 KV Cache 复用与更高生成效率。

> MDLM 与 BDLM 均属离散掩码扩散范式：MDLM 将整段序列视为单个全局双向去噪块，推理时难以复用因果 KV Cache；BDLM 则采用“块内双向去噪 + 块间因果自回归”的混合注意力，既保留同文档跨块的长程因果依赖，又兼顾块内并行与推理期 KV Cache 复用。

**LLaDA2.0成果**
在更大模型LLaDA2.0-flash中，这一潜力尤为明显。该模型平均得分达73.18，与Qwen3-30B-A3B-Instruct-2507（73.60）等顶尖AR模型不相上下。更重要的是，LLaDA2.0-flash在`复杂生成任务`、`编码能力`、`智能体能力`以及高级数学等方面均优于同类AR模型，**显示出扩散架构的潜在优势**。

值得注意的是，`LLaDA2.0`系列展示了基于扩散的语言模型的巨大潜力。它们不仅可以作为AR的可扩展替代方案，而且还能与AR兼容。虽然在一些通用测试上，它们与传统模型的差距正在快速缩小，但在代码生成和工具使用等复杂、结构化、智能体任务中，扩散模型已经表现出更强的能力。这意味着，未来在语言生成领域中扩散模型有望成为一个非常有前景的研究方向。

**序列建模范式对比表**

| 建模范式 | 历史状态与 KV Cache | 解码复杂度与并行性 | 核心优势与主要取舍 |
| :--- | :--- | :--- | :--- |
| **标准 Softmax Attention（自回归）** | 显式 KV Cache，随序列长度 $n$ 线性增长 | 单步 $O(nd)$、累计 $O(n^2 d)$；严格逐 token 串行 | 长程精确检索与因果一致性强；长上下文显存容量与 HBM 带宽压力大 |
| **线性注意力（Linear Attention / 混合架构）** | 固定大小递归状态矩阵（$d \times d$） | 单步常数 $O(d^2)$、累计 $O(n d^2)$；前缀累加保因果 | 长序列计算高效、无膨胀 KV；纯线性状态易出现长程精确检索退化，常与 Softmax 混合（如 MiniMax-01） |
| **状态空间模型（SSM / Mamba / S5）** | 连续隐状态递归更新，无需显式 KV Cache | 训练可用并行扫描，推理单步常数级状态更新 | 长序列吞吐高、显存恒定；极长序列需应对长期信息衰减（Mamba 以选择性机制缓解） |
| **扩散语言模型（MDLM / BDLM）** | MDLM 难复用因果 KV；BDLM 支持块级 KV Cache 复用 | 单次前向并行恢复多个 token，小批量算术强度更高 | 打破逐 token 串行瓶颈；需应对置信度捷径、先答后推理与离散对齐挑战 |

扩散和块扩散说明了一种更激进的方向：通过放松 token 级因果顺序换取并行效率，但也带来离散 token 对齐、上下文一致性和 KV Cache 调度等问题。如果希望保留目标模型的自回归分布，又尽量减少目标模型逐 token 的调用次数，就自然想到推测解码。

### 4.3 推测解码

<div align="center">
  <img src="./images/10-13-大模型与小模型协作.png" alt="大模型与小模型协作" width="800">
  <p><em>图 13. 大模型与小模型协作</em></p>
</div>

大型语言模型在完成一些文本任务时以牺牲推理`延迟`为代价取得显著效果，因此有大小模型协作完成任务的思路解决在尽可能保持能力的前提下，减少延迟问题。关于大小模型协作有两个策略，它们虽然都在解决同一个问题，但是有着本质的不同：

- **推测解码（Speculative Decoding）**：
  - **起草与并行验证**：小模型（draft model，$q$）以自回归方式一次起草 $\gamma$ 个候选 token，大模型（target model，$p$）对整段候选序列做一次并行前向计算得到各位置目标分布 $p$。
  - **修正拒绝采样与无损保证**：逐位以概率 $\min\left(1, \frac{p(x_i)}{q(x_i)}\right)$ 接受草稿 token（贪心解码下退化为与大模型 argmax 一致即接受）；一旦某位置被拒绝，则保留此前前缀、丢弃后续草稿，并由大模型从归一化残差分布 $\mathrm{norm}(\max(0, p - q))$ 补采**一个**替代 token 后交回小模型继续起草（若全部 $\gamma$ 个均接受，还可额外从 $p$ 采出第 $\gamma+1$ 个 token）。数学上严格保证输出分布与单独运行大模型**完全一致（无损）**。
- **级联解码（Cascade Decoding）**：
  - **不确定性路由**：小模型对当前生成步执行一次前向计算，并基于预测分布（采样前）的不确定性（如最大概率或熵）决定由小模型直接输出还是交由大模型重新生成。
  - **迭代执行**：若置信度达标则采纳小模型结果，否则回退给大模型重新计算，如此循环直至完成整段生成。

> 一句话总结：推测解码通过“并行验证 + 修正拒绝采样”在严格无损的前提下减少大模型的串行解码步数；级联解码通过“基于 token 分布不确定性的延迟/路由规则”以可控质量波动换取更少的大模型调用频率。

<div align="center">
  <img src="./images/10-14-[推测解码](httpsresearch.googleblogspeculative-cascades-a-h.png" alt="推测级联与推测解码对比示意" width="800">
  <p><em>图 14. 推测级联与推测解码对比示意（来源：Google Research 博客）</em></p>
</div>

*动画演示：对GSM8K数据集中一道算术题（玛丽一共有30只羊。她每天从其中一半那里取1公斤牛奶，另一半从另一半那里取2公斤牛奶，那么她每天收集多少牛奶？）的推测级联和推测解码方法进行比较。草稿token以黄色显示，已验证token以红色显示。推测级联方法得出了正确答案，且速度比推测解码更快。*

Google 团队在对比推测解码与级联解码两种策略时指出：标准推测解码严格保证输出分布与大模型完全一致（无损），但验证条件严格、拒绝率较高；级联解码则通过路由（延迟）规则允许一定的质量波动，以换取更少的大模型调用次数，但传统级联需要串行决策与切换调用，在延迟上的优化幅度通常不及并行验证。

<div align="center">
  <img src="./images/10-15-不同数据集中的Gemma 2B与Gemma 27B使用的质量与拒绝率曲线图（ gamma=1 ）.png" alt="不同数据集中的Gemma 2B与Gemma 27B使用的质量与拒绝率曲线图（采样温度 T=1）" width="800">
  <p><em>图 15. 不同数据集中的Gemma 2B与Gemma 27B使用的质量与拒绝率曲线图（采样温度 T=1）</em></p>
</div>

图 15 对比了采样温度 $T=1$ 下不同延迟/接受规则在不同拒绝率时的任务质量表现：基于 token 级特征的延迟规则（`SpecDecode [Token]`）在同等拒绝率下质量更优（即同等质量下拒绝率更低）。

基于此，Google 团队结合推测解码与级联解码提出了**推测级联（Speculative Cascades）**：给定大小模型对 $(q, p)$，先由小模型 $q$ 自回归起草 $\gamma$ 个候选 token，再由大模型 $p$ 并行打分，并按可调延迟规则（deferral rule）**逐 token** 决定接受或回退。

若某位置触发延迟（拒绝），则接受此前前缀并在该位置由大模型给出替代 token，丢弃其后草稿后交回小模型继续起草。与无损推测解码不同，它允许可控的质量波动，以换取更高的单次大模型调用产出（更优的质量–延迟帕累托前沿）。

*推测级联中的草稿片段指小模型在一次自回归起草阶段连续生成的长度为 $\gamma$ 的候选 token 序列。*

> 推测级联和传统 token 级联解码的核心区别在于：前者借助小模型一次起草 $\gamma$ 个候选 token 并由大模型并行打分来执行逐 token 延迟判定，从而消除传统级联的串行等待。

**举例说明推测级联的使用**
假设问题为：**“Datawhale 成立的时间是什么时候？”**

1. **小模型草拟起步** 小模型快速起草一段候选 token 序列，例如：`[Datawhale, 成立, 时间, 于, …]`。
2. **大模型并行打分** 大模型对该段候选序列做一次并行前向计算，得到每个位置的大模型概率分布。
3. **逐 token 延迟规则判定**

   - **接受**：若该位置按延迟规则判定小模型草稿可接受 → 保留该 token 并继续检查下一位置（若全部接受，还可额外由大模型产出下一个 token）。
   - **延迟（拒绝）**：若在某位置判定小模型预测不可靠 → 仅在该位置改由大模型输出替代 token，丢弃其后草稿，随后交回小模型从该位置继续起草下一段候选序列。

4. **迭代生成**
该过程不断循环，直到生成完整答案，通过调节延迟阈值在生成质量与加速比之间取得灵活平衡。

> **优势说明**：这种“小模型起草 + 大模型并行打分 + 逐 token 延迟回退”的方法非常灵活，延迟规则可针对不同场景定制，在可控质量变化的前提下进一步提升平均每次大模型调用生成的 token 数。

<div align="center">
  <img src="./images/10-16-大模型与小模型协作效果.png" alt="大模型与小模型协作效果" width="800">
  <p><em>图 16. 大模型与小模型协作效果</em></p>
</div>

*图 16 中推测级联变体（蓝色和橙色）在数学推理和总结任务中，相较于标准推测解码（绿色星）实现了更好的质量与延迟权衡*

从图 16 可以看出，在 GSM8K（纵轴为答案准确率 Accuracy）和 CNN/Daily Mail 摘要（纵轴为 ROUGE-L）两项任务上，相比标准推测解码（绿色星），推测级联变体（蓝色与橙色曲线）可以在保持相近甚至略高任务质量的前提下，提高每次调用大模型生成的平均 token 数，实现更灵活的质量–延迟权衡。

> `Speculative Decoding` 已被 vLLM、SGLang、TensorRT-LLM 等主流 LLM 推理框架广泛支持，同时学术与工业界也在持续提出新的推测解码方法（例如 DSpark、JetSpec 等）。
>
> **思考：为什么相同推理场景下，小模型生成单个 token 通常比大模型更快、成本更低？** 这可以从单 token 的**计算量与内存访问开销**来分析：
>
> 模型每生成一个 token，都需依次经过全部 Transformer Layer 完成前向计算。以一个简化模型为例：假设共有 **25 个 Transformer Layer**、隐藏维度 **128**、**16 个 Head**（单 Head 维度 **8**），数据类型为 **FP8（1 Byte）**。仅考虑每层隐藏状态的读写，Activation 内存开销约为：
>
> $$\text{Activation} = 25 \times 128 \times 1=3200\text{ Bytes}(3.2 KB)$$
>
> 实际推理中，每层还需读取 Attention、MLP 等模块的大量权重并访问 KV Cache，真实访存量远高于上述 Activation，且会随模型规模同步扩大。
>
> **从计算量来看**：对于采用标准 MHA 与 $4d$ 中间维度标准 FFN 的单层 Transformer，生成一个新 token 的计算量包括注意力 4 个线性投影（$8d^2$）、FFN 变换（$16d^2$）以及对 $n$ 个缓存 token 的核心注意力（$QK^\top$ 与 $\text{Attn}\cdot V$ 合计 $4nd$，与 3.2 节 $4BTSD$ 在 $B=1, T=1, S=n$ 时一致）：
>
> $$\text{Per Layer FLOPs} \approx 24d^2+4nd $$
>
> 其中 $d$ 为隐藏维度，$n$ 为当前上下文长度。该 25 层模型生成一个 token 的总计算量近似为：
>
> $$\text{Total FLOPs} \approx 25\times(24\times128^2+4\times n\times128)$$
>
> 由此可见（实际值会因 FFN/SwiGLU、MLA 等结构而异），哪怕只生成一个 token，也要完整穿过所有层并反复搬运权重与 KV Cache；参数规模越大，单 token 计算量与访存量同步攀升，推理延迟随之增加——这正是大模型生成通常慢于小模型的核心原因。

## 5 MTP + 推测解码

前面介绍的推测解码能否获得明显加速，取决于草稿模型能否连续提出较长且容易被目标模型接受的 token block。由此可以进一步追问：能否在训练阶段就让模型学习未来多个 token 的连续条件依赖，为推理阶段的多 token drafting 提供更好的表示基础？MTP（Multi-Token Prediction）正是围绕这一问题展开的。

需要先区分两个概念：MTP 是训练阶段的预测目标或结构设计，推测解码是推理阶段的 proposal–verify 算法；MTP 可以为推测解码提供帮助，但并不等于推测解码本身，也不会自动把一次前向变成多个已经被目标模型验证的 token。

### 5.1 DeepSeek MTP

**MTP vs no MTP效果对比：**

DeepSeek-V3的MTP并不是**使用多个独立输出头基于同一个backbone hidden representation并行预测未来token**，而是采用**按时间顺序预测深度递进的级联式结构**——后续预测深度会基于前一阶段演化得到的预测表示（stage representation）继续进行条件化建模。

> **实现细节（DeepSeek-V3 Eq. 21）**：每步递进会结合上一预测深度的隐表示 $h_i^{k-1}$ 与错位离散 token 的嵌入 $\text{Emb}(t_{i+k})$，经 RMSNorm 拼接与线性投影后送入单个轻量 Transformer 块（见图 17）：
>
> $$h'^k_i = M_k[\text{RMSNorm}(h_i^{k-1});\, \text{RMSNorm}(\text{Emb}(t_{i+k}))]$$
>
> 训练时 $t_{i+k}$ 来自真实标签序列，推理用作推测草稿时则来自上一深度预测的离散 token；它与主模型完整自回归 rollout 的区别在于每步只需经过一个轻量 MTP 模块，无需重跑整个主干网络。

**DeepSeek MTP vs Traditional Parallel MTP：**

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

> DeepSeek V3 报告原文：*Our principle of maintaining the causal chain of predictions is similar to that of EAGLE, but its primary objective is speculative decoding , whereas we utilize MTP to improve training.*

**DeepSeek V3 MTP本身属于`训练目标设计`，而推测解码属于`推理阶段的加速算法`。前者并不直接加速模型训练，而是能够为后续多token推测解码提供更适合的representation学习基础。**

### 5.2 Gemma4 MTP

<div align="center">
  <img src="./images/10-18-Gemma 4推理加速的设计.png" alt="Gemma 4推理加速的设计" width="800">
  <p><em>图 18. Gemma 4推理加速的设计</em></p>
</div>

2026 年 5 月，谷歌在Gemma 4的推理系统中引入了基于draft model与推测解码的多token drafting结构，用于提升LLM推理速度。虽然Gemma 4与DeepSeek V3都涉及对未来多个token的预测，*但两者的目标与实现方式并不完全相同*：

- DeepSeek V3 MTP属于**训练阶段的多步预测目标**，其核心目的是**增强模型对未来语义演化与多步生成一致性的建模能力**；
- Gemma 4则是在**推理阶段**将`多token预测`与`推测解码`结合，用于减少target model逐token自回归解码（decoding）带来的推理开销。

两者的共同点在于——都不再局限于传统单步next-token prediction的单步条件预测目标，而是尝试**基于已有上下文的中间状态对未来多个token进行连续条件化预测**。

<div align="center">
  <img src="./images/10-19-草案模型协作示意图.png" alt="草案模型协作示意图" width="800">
  <p><em>图 19. 草案模型协作示意图</em></p>
</div>

在 Gemma 4 中，draft model 以 target model 提供的上下文状态（如共享的 KV Cache 或部分中间激活）为条件，自主预测未来多个 token，再交由 target model 对这段“草稿”序列做一次并行验证。

验证时，target model 按修正拒绝采样规则（贪心模式下为 argmax 一致）接受最长有效前缀，并在首个被拒绝位置利用本次并行前向的结果补采一个替代 token（若全部接受则额外生成一个 token），随后交回 draft model 继续起草下一组候选 token。

考虑KV Cache情况，Transformer（层数为 $N_{layers}$ ）生成单token的主要计算开销通常仍近似与模型层数与hidden dimension（ $d$ ）成正相关，其复杂度可近似写为：

$$O(N_{layers}\cdot d^2)$$

因此，不直接让target model自身完成多个token rollout，是因为大参数模型逐token生成的计算成本较高。对于具有更多层数与更大隐藏层维度的target model，其单token推理成本通常远高于参数较小的draft model。结合`推测解码 + MTP` ，Gemma 4能够显著提升LLM的整体推理速度。

除了刚才提到的改进以外，当词表规模较大（如 262,144 个 token）时，轻量 draft model 最后的完整 LM Head 矩阵乘法与 softmax 会成为显著的计算与内存带宽瓶颈（见图 20）。

<div align="center">
  <img src="./images/10-20-draft model优化处理.png" alt="轻量 Draft Model 中大词表 LM Head 矩阵乘法的计算瓶颈" width="800">
  <p><em>图 20. 轻量 Draft Model 中大词表 LM Head 矩阵乘法的计算瓶颈</em></p>
</div>

针对这一瓶颈，Gemma 4 在 **E2B 与 E4B 两款边缘端小模型**的草稿模型中额外引入了基于词表聚类与候选筛选的高效 LM Head 优化，其核心思想包括：

- 预先将大规模词表（262,144 个 token）的 embedding 通过聚类划分为多个词表簇，并为每个簇提取代表性的质心向量；
- 推理时先用草稿模型输出的**隐藏状态（hidden state）**与规模小得多的簇质心矩阵相乘，计算各词表簇的候选得分；
- 仅在得分最高的少量候选簇内，将隐藏状态与对应子词表 embedding 执行精确的矩阵乘法与 softmax 得到最终 token logits，从而大幅削减完整词表投影带来的计算与带宽开销。

因此，Gemma 4 的推理加速以 speculative decoding、轻量 draft model 与上下文状态共享为核心；对于 E2B/E4B 等边缘端小模型，还进一步结合了基于词表聚类与候选筛选的高效 LM Head 优化。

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

本章围绕一个核心问题展开：在模型能力基本确定之后，为什么同一个 LLM 在不同硬件、不同请求规模和不同生成阶段会表现出不同的速度与成本，又应当如何针对瓶颈进行优化？答案可以概括为一条链路：

$$
\text{训练得到能力}
\rightarrow
\text{自回归推理呈现能力}
\rightarrow
\text{Prefill/Decode 产生不同数据流}
\rightarrow
\text{算术强度决定硬件瓶颈}
\rightarrow
\text{调度、缓存、压缩和结构改造进行优化}
$$

本章最重要的不是记住某一种“万能加速方法”，而是建立**按阶段定位瓶颈**的思维习惯：先区分 Prefill 与 Decode，再判断瓶颈源自计算量、HBM 流量、KV Cache、请求调度还是自回归串行依赖，最后对症选择优化方案。

所有加速方法都伴随代价——更大的 batch 可能增加单请求等待，缓存压缩可能损失信息，非自回归生成可能削弱因果一致性，草稿模型会引入额外模型与验证流程；真正高效的推理系统必须在质量、延迟、吞吐、显存与成本之间做出整体权衡。

### 6.2 测试题

1.训练和推理的联系是什么？

2.如何得到算术强度，以及这个指标可以有什么作用？

3.常见的加速推理方法有哪些，对应核心原理是什么？

4.扩散模型（DMs）应用于LLM推理时，展现出非自回归（NAR）的并行生成优势，有效降低了推理延迟和KV Cache显存占用。然而，NAR特性牺牲了序列的上下文强依赖性，有什么办法能将扩散模型的并行效率与自回归模型的上下文连贯性相结合？

5.在长上下文推理中，Transformer的自注意力具有 $O(n^2)$ 复杂度，并且KV Cache随上下文长度线性膨胀。为了降低推理显存占用并缓解长序列“遗忘”问题，是否存在更高效的方法在减少KV储存成本的同时维持甚至提升模型的长程依赖建模能力？

6.自回归生成是一种严格的逐步依赖机制，一旦模型在某个步骤生成错误token，就会把错误传递到后续所有步骤，当前模型只能“继续生成”，无法“回溯修正”。是否存在结构性改进，使模型能够在发现局部错误后，只修改必要的前文token并重新继续生成，而无需从头开始？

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
