# Chapter 16: MiniMax-M4 Deep Dive — Scaling Model Intelligence Under Compute Constraints

> This chapter is based on the technical report [*MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*](https://arxiv.org/abs/2612.11484) (MiniMax, 2026; official repo [MiniMax-AI/MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4) / [Technical Report PDF](https://raw.githubusercontent.com/MiniMax-AI/MiniMax-M4/main/docs/MiniMax_M4_Technical_Report.pdf) / [Official Blog](https://www.minimax.io/blog/m4)). Connecting back to earlier *Diy-LLM* chapters on architecture, Mixture of Experts, inference optimization, and reinforcement learning, it breaks down the algorithms and systems engineering behind this 78-page report.

What stood out most to me after reading the 78-page MiniMax-M4 report was not the 2.74T parameter count, but a very practical engineering constraint: **frontier compute is finite, high-bandwidth memory on accelerators is tight, and long-horizon agent contexts keep growing. Under these physical limits, how do you co-design model architecture, underlying systems, and post-training algorithms to turn every unit of compute into higher model intelligence?**

Let's start with a set of measured results that illustrate the payoff of this co-design. MiniMax-M4 is an open-weight, natively multimodal **MoE (Mixture-of-Experts)** model with **2.74T** total parameters. For each token, it activates only a small subset of experts, yielding **66B** active parameters, and supports context windows up to **1M** tokens.

When deployed on **Huawei Ascend 950DT** accelerators and compared against contemporaneous open-weight models running on flagship **NVIDIA GB200 / GB300** systems, the hardware gap on paper is stark. Relative to NVIDIA GB300, the Ascend 950DT provides half the **HBM (High Bandwidth Memory)** capacity (144 GB vs. 288 GB, determining how much model weight and context fit on a single chip), half the HBM bandwidth (4 TB/s vs. 8 TB/s, determining how fast weights and cache are read each step), **0.20×** the **FP8 (8-bit floating point)** peak compute (1 PF vs. 5 PF, where PF denotes PFLOPS, or quadrillion floating-point operations per second), and **0.13×** the **FP4 (4-bit floating point)** peak compute (2 PF vs. 15 PF).

Yet in real serving benchmarks, the 2.74T M4 running on Ascend 950DT reached **1,589 tokens/s/chip** in aggregate throughput at **100 tokens/s/user** decode speed. Both metrics are straightforward:
- **`tokens/s/chip` (per-chip throughput)**: `chip` refers to a single AI accelerator. When serving dozens or hundreds of concurrent requests, one chip generates 1,589 tokens per second in total, which directly governs serving cost.
- **`tokens/s/user` (per-user decode speed)**: the token streaming rate experienced by each user. At 100 tokens/s, generation is far faster than human reading speed, which governs interactive responsiveness.

Despite trailing by several multiples on raw hardware specs, M4 on Ascend 950DT matched or surpassed smaller open-weight models running on NVIDIA GB300 (such as the 1.6T DeepSeek-V4-Pro and 0.75T GLM-5.3), and outperformed all NVIDIA GB200 baselines.

<div align="center">
  <img src="./images/16-m4-01-overview-perf-serving.png" alt="MiniMax-M4 core agentic benchmark performance and Ascend 950DT serving efficiency" width="820">
  <p><em>Figure 1. MiniMax-M4 performance across six core agentic benchmarks (left), and serving efficiency on Huawei Ascend 950DT compared against peer open-weight models on NVIDIA GB200/GB300 (right). Source: MiniMax-M4 Technical Report, Figure 1.</em></p>
</div>

This outcome does not come from a single trick. It treats model architecture, accelerator kernels, memory and SSD storage, cluster scheduling, and reinforcement learning algorithms as one coupled system. Below, we unpack the report across seven sections: core constraints, model architecture, training and inference infrastructure, pre-training and mid-training, post-training paradigm, evaluation and real-world validation, and limitations and takeaways. For readers newer to LLM infrastructure and RL, each section introduces the intuition and background concepts before diving into equations.

---

## 1. Learning Objectives and Core Takeaways

### 1.1 Two Physical Walls of the Long-Horizon Agent Era

Why do earlier LLM designs struggle in long-horizon agentic workloads? The report highlights two mutually reinforcing bottlenecks in its introduction:

1. **The HBM Capacity Wall**: During inference, on-chip HBM must hold two things at once: **model weights** and the **KV Cache (Key-Value Cache)** for all active requests. You can think of the KV Cache as a scratchpad in memory that stores past key and value vectors so the model does not recompute attention over all prior tokens on every step. In agent tasks involving dozens or hundreds of tool calls, each request's KV Cache grows steadily; meanwhile, the 2.74T model weights already consume a large share of memory. The limited room left for KV Cache drastically reduces concurrency per chip, raising online serving costs and slowing down RL rollout collection.
2. **The RL Compute and Interference Wall**: Reaching frontier performance across coding, research, finance, computer use, and chip design demands massive long-horizon environment interaction and RL compute. Mixing dozens of domains with vastly different horizon lengths, tool protocols, and reward shapes into a single training run causes conflicting optimization signals, while long rollouts drive down cluster utilization.

### 1.2 Learning Objectives

Organized around these constraints, this chapter examines seven core questions:

1. **Hardware-aware sparse attention**: Why does computing fewer tokens in long contexts not automatically mean running faster? How are MSA2's head ratio, head dimension, block size, and lookahead depth derived from hardware characteristics?
2. **Low-precision training and optimizer stability**: Why does M4 drop inverse rotation for Values under BF16/FP8 precision? Why do shallow and deep layers suffer from under-scaled Muon updates, and how does a custom 10-step Newton–Schulz schedule fix it?
3. **Training and inference infrastructure**: How can a million-token KV Cache be offloaded to **SSD (Solid-State Drive)** without adding decode latency? When kernels saturate chip compute and hit the **Power Wall**, why can optimizing upstream kernel energy speed up downstream kernels?
4. **Native multimodality and modality-separated routing**: How are images and videos compressed in a unified vision framework and interleaved with text? Why do visual tokens create load hotspots in MoE layers, and how is this prevented?
5. **Transitioning from 24K to 1M**: How do you pre-train with sparse attention from scratch, then smoothly extend context to 1M tokens and five controllable reasoning effort levels via three-stage mid-training?
6. **Scale-out-then-Scale-in post-training**: How do you automatically synthesize cheat-resistant RL tasks? Why train 28 domain-specialized RL experts in parallel and merge them via multi-teacher on-policy distillation?
7. **3T-scale post-training systems**: When a 2.74T model meets million-token contexts, 40+ expert scoring models, and dozens of external agent harnesses, how do predictive scheduling, delta hot-switching, and prefix-tree training keep the cluster busy?

### 1.3 Executive Summary

Before diving into details, here are the five core pillars of MiniMax-M4:

- **Breaking the memory wall**: Shared-KV fine-grained sparse attention (MSA2) shrinks per-token KV cache footprint to 1/4 of the original MSA. Combined with 2-layer lookahead block selection and 4 KiB page-aligned asynchronous SSD caching (MFlashKV), M4 exceeds HBM capacity without hurting decode latency.
- **Breaking the compute and power walls**: Training eliminates synchronization stalls via sparse context parallelism, asynchronous hot-expert replication, and three-level vision load balancing. Inference separates attention and FFN for high throughput with power-aware kernel tuning, and uses persistent megakernels with a dedicated indexer chip for ultra-low latency.
- **Post-training methodology**: Using a **Scale-out-then-Scale-in** strategy, M4 trains 28 domain-specialized experts in parallel to push vertical ceilings, then merges them into one general model via multi-teacher on-policy distillation. Mid-training and RL post-training consume only **20%** and **21%** of pre-training compute respectively, with zero loss spikes and non-saturating scaling curves.
- **Low-level details that matter**: Stability at 2.74T relies on several subtle choices: tuning AdamW's $\varepsilon$ to damp LM Head residual drift, jointly penalizing reasoning length and turn count, lowering Muon momentum $\beta$ during distillation, and expanding distillation horizons in stages.
- **Balanced assessment**: M4 ranks first among open-weight models on 27 of 30 standard benchmarks and completes an end-to-end sparse attention accelerator design on commercial EDA tools and FPGAs. At the same time, the report candidly notes remaining gaps versus top proprietary models on deep software engineering, sluggish daily desktop interaction speed, and minor merge losses across experts.

<div align="center">
  <img src="./images/16-m4-02-rl-scaling-overview.png" alt="MiniMax-M4 Scale-out-then-Scale-in post-training overview and RL scaling curve" width="820">
  <p><em>Figure 2. MiniMax-M4's model–system–hardware co-design foundation alongside the Scale-out-then-Scale-in post-training pipeline (28 domain experts merged via MOPD) and RL scaling curve. Source: MiniMax-M4 Technical Report, Figure 2.</em></p>
</div>

---

## 2. Hardware-Aware Model Architecture: MSA2, Native Multimodality, and Muon

Before examining each component, the table below summarizes MiniMax-M4's core specifications (from Sections 2 and 4.2 of the report):

| Component | MiniMax-M4 Specification | Key Design Rationale |
| :--- | :--- | :--- |
| Total / Active Params | 2.74T / 66B (~2.4% active) | Highly sparse MoE controls per-token compute and memory traffic |
| Layers & Hidden Size | 68 layers (4 dense + 64 MoE), $d_{\text{model}}=7168$ | Early dense layers stabilize low-level features; sparse layers scale capacity |
| Attention Mechanism | **MSA2** across all 68 layers (lookahead disabled on layers 0–1) | Replaces earlier hybrid linear attention for uniform long-context support |
| Main Attention Branch | **MQA (Multi-Query Attention)**: $H_q=128$, $H_{kv}=1$, $d_h=256$; Key 256-dim, Value 192-dim | 128 query heads share 1 KV vector; rotary-free Values boost arithmetic intensity |
| Sparse Block Selection | Block size $B_k=16$, $k=128$ blocks per query (fixed 2,048 tokens) | 8× finer than MSA; each FP8 KV block equals one 4 KiB SSD page |
| Index Branch | $H_I=16$ index query heads, $H_{IK}=1$ key head, $d_I=128$ (RoPE on 64 dims); 4× key compression; lookahead $m=2$ | No `exp` during inference scoring; 2-layer lookahead hides comm and SSD reads |
| MoE Feed-Forward | 384 routed experts (Top-4 active) + 1 shared expert, $d_{\text{ff}}=5120$ | Modality-separated load balancing for text vs. visual tokens |
| Vision Encoder | MiniMax **ViT (Vision Transformer)** (ViT-H, 32 layers, ~631M params, 3D RoPE) + 2-stage **MLP** projector | Dynamic resolution aligned to 28 px; 4× image and 8× video-pair compression |
| QAT | 1D block-scaled FP4 for routed experts; FP8 for attention & shared experts; FP4 for indexer Q/K | Active from 1M mid-training through SFT and RL to align train/serve precision |
| Draft Model | Single-layer **MTP (Multi-Token Prediction)** in pre-training; 5-layer dense **DSpark** from 1M onward | Gradients detached from backbone; used solely for speculative decoding |

<div align="center">
  <img src="./images/16-m4-03-m4-architecture.png" alt="MiniMax-M4 overall architecture" width="780">
  <p><em>Figure 3. Overall architecture of MiniMax-M4. Text embeddings and MiniMax ViT features enter stacked MSA2 and MoE layers. For layer n ≥ 2, the Main Branch runs sparse attention on x<sub>n</sub> while the lookahead Index Branch reads the post-attention residual stream x'<sub>n−2</sub>; MoE applies separated routing to text and visual tokens. Source: MiniMax-M4 Technical Report, Figure 3.</em></p>
</div>

### 2.1 From Hybrid Attention to MSA2: Hardware-Co-Designed Long Context

> **Background: MHA, MQA, and Sparse Attention**
> In standard **MHA (Multi-Head Attention)**, every query head has its own dedicated key head and value head, which makes KV Cache grow quickly with context length. **MQA (Multi-Query Attention)** lets all query heads share a single Key and Value head, reducing KV Cache by $1/H_q$.
> Shrinking per-token KV size alone is not enough, however. At 1M context length, comparing each new token against all 1M historical tokens still incurs $O(N^2)$ compute. **Sparse attention** addresses this by running a lightweight scorer to pick the top few thousand most relevant tokens, then computing exact attention only over that small subset.

Readers of earlier chapters ([Chapter 10](../chapter10/chapter10_Inference.md) and [Chapter 4](../chapter4/chapter4_Architecture_and_Training_Details.md)) will recall two major paradigms for long-context attention: hybrid linear + softmax attention (as in MiniMax-01), and DeepSeek's **MLA (Multi-Head Latent Attention)** paired with **DSA/CSA (DeepSeek Sparse Attention / Compressed Sparse Attention)**. Figures 4 and 5 provide a quick visual comparison before we examine MSA2.

<div align="center">
  <img src="./images/16-m4-ref-minimax-hybrid.png" alt="MiniMax-01 hybrid linear and softmax attention" width="760">
  <p><em>Figure 4. Historical context: hybrid Lightning Attention and standard Softmax Attention from MiniMax-01 (adapted from Chapter 10). By MiniMax-M4, the team moved to uniform block-sparse attention (MSA2) across all layers.</em></p>
</div>

<div align="center">
  <img src="../chapter4/images/4-33-CSA-structure.png" alt="DeepSeek-V4 Compressed Sparse Attention (CSA) structure" width="760">
  <p><em>Figure 5. Architectural comparison: DeepSeek-V4's Compressed Sparse Attention (CSA) (from Chapter 4). MSA2 also compresses index keys, but takes a different hardware co-design path on Value positional encoding, block granularity, and cross-layer lookahead.</em></p>
</div>

Prior to M4, MiniMax introduced the original **MSA (MiniMax Sparse Attention)** ([arXiv:2606.13392](https://arxiv.org/abs/2606.13392), repo [MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA)). As shown in Figure 6, MSA builds on **GQA (Grouped-Query Attention)** with a two-branch layout: a lightweight **Index Branch** partitions causal history into fixed blocks ($B_k=128$) and uses exponent-free max-pooled scoring to pick the Top-$k$ blocks ($k=16$, totaling 2,048 tokens) independently for each GQA group; the **Main Branch** then computes exact block-sparse attention solely over the selected blocks, cutting per-token attention FLOPs by 28.4× at 1M context.

<div align="center">
  <img src="./images/16-m4-ref-msa1-overview.png" alt="Original MiniMax Sparse Attention (MSA) architecture overview" width="800">
  <p><em>Figure 6. Overview of the original MSA two-branch architecture. The Index Branch (left) selects Top-k KV blocks independently per GQA group, and the Main Branch runs exact sparse attention over those blocks. Source: Lai et al., MiniMax Sparse Attention (arXiv:2606.13392), Figure 1.</em></p>
</div>

In MiniMax-M4, all 68 layers upgrade to **MSA2 (MiniMax Sparse Attention 2)**. It retains the two-branch paradigm ("Index Branch selects blocks, Main Branch computes exact attention") while introducing four major improvements to break KV memory, kernel arithmetic intensity, and long-context indexing bottlenecks (Figure 7).

<div align="center">
  <img src="./images/16-m4-ref-msa2-architecture.png" alt="MSA2 two-branch architecture with 2-layer lookahead" width="800">
  <p><em>Figure 7. Overview of MSA2. Left: 2-layer lookahead, where layer n's Index Branch reads the post-attention residual stream X'<sub>n−2</sub>. Middle: Softmax-pooled 4× key compression and max-based block scoring. Right: exact block-sparse attention with shared-KV MQA. Source: <a href="https://github.com/MiniMax-AI/MSA">MiniMax-AI/MSA</a> (docs/msa2-architecture.png).</em></p>
</div>

#### Improvement 1: Shared-KV MQA and Rotary-Free Values

In the original MSA paper's experimental setup, attention uses GQA with $H_q = 64$ query heads, $H_{kv} = 4$ KV heads, and head dimension $d_h = 128$, storing **separate** Key and Value vectors per KV head. Each token therefore caches:

$$
H_{kv} \times 2 \times d_h = 4 \times 2 \times 128 = 1{,}024\ \text{scalars per layer}
$$

MSA2 switches the Main Branch to a highly concentrated MQA design where $H_q = 128$ query heads share **1** KV head ($H_{kv}=1$) with $d_h = 256$. Key and Value are no longer stored separately; each token caches **one** shared vector $c_j \in \mathbb{R}^{256}$ per layer:

$$
H_{kv} \times 1 \times d_h = 1 \times 1 \times 256 = 256\ \text{scalars per layer}
$$

Comparing the two, $256 / 1{,}024 = 1/4$: per-token KV cache memory drops to **1/4** of the original MSA.

Sharing a single cached vector between Keys and Values introduces a positional-encoding conflict. Modern LLMs apply **RoPE (Rotary Position Embedding)**, multiplying a position-dependent rotation matrix $R_j$ into a subspace of the Key ($d_R = 64$ dims in M4). In the query–key dot product $q_i^\top k_j$, the rotations combine cleanly into a relative offset $(j - i)$. Values, however, carry semantic content: reusing the rotated $k_j$ directly as Value contaminates the weighted output with absolute positional information.

DeepSeek-V4 (Section 2.3.3, *Partial Rotary Positional Embedding*) resolves this with **VO-RoPE (Value-Output RoPE)**: Value reuses the rotated $k_j$, and after the attention weighted sum produces output $o_i$, an inverse rotation $R_{-i}$ is applied to the 64 rotary output dimensions to cancel $R_j$ back into the relative offset $R_{j-i}$.

MiniMax uncovered a subtle low-precision flaw with that cancellation: **exact cancellation holds only in infinite precision**. Under **BF16 (Brain Floating Point 16)** or FP8, intermediate representations stored between the two rotations undergo rounding. When an outlier channel sits inside a rotary pair, inverse rotation cannot recover the original magnitude, leaving irreversible rounding error. Near self-attended positions ($j=i$), trailing-token Value gradients suffer severe relative error.

M4's fix is direct: since those 64 dimensions are rotated, **Value simply omits them**. Splitting the shared vector $c_j$ into a 64-dim rotary subspace $c_j^R$ and a 192-dim non-rotary subspace $c_j^N$ (Figure 8):

$$
c_j = [c_j^R;\ c_j^N], \qquad k_j = [R_j c_j^R;\ c_j^N] \in \mathbb{R}^{256}, \qquad v_j = c_j^N \in \mathbb{R}^{192}
$$

Keys retain the full 256 dimensions, while Values read only the rotary-free 192 dimensions. This eliminates the inverse rotation and low-precision rounding error at zero extra KV cache cost.

<div align="center">
  <img src="./images/16-m4-ref-vorope-vs-rotaryfree.png" alt="Comparison between DeepSeek-V4 VO-RoPE and MiniMax-M4 rotary-free values" width="840">
  <p><em>Figure 8. Positional encoding under shared KV: (a) DeepSeek-V4's VO-RoPE applies an inverse rotation R<sub>−i</sub> at the output to cancel absolute position, which suffers irreversible rounding errors under BF16/FP8 with outlier channels; (b) MiniMax-M4's MSA2 restricts Values to the 192 non-rotary dimensions, removing inverse rotation altogether. Based on DeepSeek-V4 (Sec 2.3.3) and MiniMax-M4 (Sec 2.1).</em></p>
</div>

#### Improvement 2: Decoupling Block Size from Compute Density ($B_k=16, k=128$)

Original MSA needed large blocks ($B_k=128$, $k=16$, 2,048 tokens total) to saturate GPU matrix units. Bundling 128 tokens together, however, wastes budget when relevant details are scattered thinly across a long document.

With Shared-KV MQA, 128 query heads are already stacked along the row dimension of the matrix multiplication. **Hardware compute density is now guaranteed by $G=128$ rather than KV block length $B_k$.** MSA2 therefore shrinks blocks 8× to **$B_k=16$ and selects $k=128$ blocks**, keeping the total budget at 2,048 tokens while sharply improving retrieval granularity.

Two hardware constraints stop MSA2 from going all the way down to token-level selection ($B_k=1$):
1. **Top-K candidate count and index width**: At 1M ($2^{20}$) tokens, $B_k=1$ requires sorting over a million candidates. With $B_k=16$, there are $2^{20}/16 = 65{,}536 = 2^{16}$ candidate blocks, so every block ID fits neatly in a 16-bit unsigned integer.
2. **Storage page alignment**: $16\ \text{tokens} \times 256\ \text{dims} \times 1\ \text{Byte (FP8)} = 4{,}096\ \text{Bytes} = 4\ \text{KiB}$, matching the standard physical page size of modern SSDs. This becomes crucial for SSD offloading in Section 3.3.

Given the selected block set $\mathcal{A}_i$, the Main Branch computes exact softmax attention over $\mathcal{S}_i = \{j : j \le i,\ j \in \bigcup_{b \in \mathcal{A}_i} \mathcal{B}_b\}$:

$$
o_{h,i} = \sum_{j \in \mathcal{S}_i} \operatorname{softmax}_{j \in \mathcal{S}_i}\!\left(\frac{\langle q_{h,i}, k_j \rangle}{\sqrt{d_h}}\right) v_j
$$

#### Improvement 3: 4× Compressed Multi-Head Indexer (Exponent-Free Inference)

Because all 128 main query heads share one selected block set $\mathcal{A}_i$, the Index Branch uses $H_I=16$ index query heads and 1 index key head with dimension $d_I=128$ (RoPE on the first 64 dims):

$$
[q^I_{1,i}; \dots; q^I_{H_I,i}] = \operatorname{RoPENorm}(W^{IQ} x_i^I), \qquad k_j^I = \operatorname{RoPENorm}(W^{IK} x_j^I)
$$

Even with tiny parameters, full-context scoring scales quadratically at 1M tokens. MSA2 therefore compresses every window $W$ of 4 consecutive index keys (within document boundaries) into a single representative key via attention pooling with a learned per-layer query vector $\hat{q} \in \mathbb{R}^{d_I}$:

$$
\bar{k}^I_W = \sum_{j \in W} w_j k_j^I, \qquad w_j = \frac{\exp(\hat{q}^\top k_j^I / \sqrt{d_I})}{\sum_{t \in W} \exp(\hat{q}^\top k_t^I / \sqrt{d_I})}
$$

This cuts both **index scoring compute and index key cache by 4×** (each 16-token block holds only 4 compressed index keys, while the Main Branch still reads uncompressed KV). Block $b$'s score takes the maximum dot product across all 16 index heads and 4 compressed windows:

$$
\operatorname{score}(i, b) = \max_{h \le H_I}\ \max_{W \subseteq \mathcal{B}_b} \frac{\langle q^I_{h,i}, \bar{k}^I_W \rangle}{\sqrt{d_I}}, \qquad \mathcal{A}_i = \operatorname{TopK}_b\big(\operatorname{score}(i, b), k\big)
$$

Two practical details stand out. First, the **sink block** (first block of the sequence) and the **local block** containing the current query are always pinned into $\mathcal{A}_i$, preventing accuracy drops from losing Attention Sink tokens. Second, inference scoring uses only matrix multiplies and max reductions, with **zero `exp` evaluations**, avoiding nonlinear unit bottlenecks. During training, the Index Branch is detached from the backbone and optimized via a **KL (Kullback–Leibler) divergence** loss that aligns each index head with the averaged attention distribution of its assigned group of $H_q / H_I = 8$ main query heads.

#### Improvement 4: 2-Layer Indexer Lookahead

Waiting for layer $n$'s input $x_n$ before running index scoring, Top-K sorting, and KV prefetching puts all of that work on the critical path. MSA2 instead **shifts the Index Branch input of layer $n$ ($n \ge 2$) back by 2 layers ($m=2$)**, tapping the residual stream $x'_{n-2}$ between the attention block and MoE block of layer $n-2$:

$$
x_n^I = \begin{cases}
\operatorname{RMSNorm}_n(x'_{n-2}), & n \ge 2 \\
\operatorname{RMSNorm}_n(x_n), & n < 2
\end{cases}
$$

Layer $n$ keeps its own indexer weights ($W^{IQ}, W^{IK}, \hat{q}$) and still feeds $x_n$ into the Main Branch. Only the block-selection decision starts early, opening a scheduling window of **two MoE blocks and one attention block** to overlap indexing, communication, and asynchronous SSD prefetching.

Below is simplified PyTorch-style pseudocode tracing the tensor shapes through a single MSA2 layer:

```python
# Simplified MSA2 single-layer forward pass (batch dim, RoPE details, causal mask omitted)
# Core dims: H_q=128, H_kv=1, d_h=256 (d_R=64, d_N=192), H_I=16, d_I=128, B_k=16, k=128
def msa2_layer_forward(x_n, x_prime_prev2, layer_idx, kv_cache, idx_cache):
    # 1. Lookahead input: layers 0-1 use x_n; layers n>=2 use pre-MoE residual x'_{n-2}
    x_idx_in = rms_norm_n(x_prime_prev2 if layer_idx >= 2 else x_n)

    # 2. Index Branch: projection + 4x pooled compression + exp-free max scoring
    q_I = rope_norm(W_IQ(x_idx_in))                    # [N, 16, 128]
    k_I = rope_norm(W_IK(x_idx_in))                    # [N, 1, 128]
    k_I_comp = attention_pool_4x(k_I, q_hat)           # [N/4, 128], 4x smaller cache
    idx_cache.append(k_I_comp)

    # Each 16-token block holds 4 compressed keys; max over 16 heads and 4 windows (no exp)
    scores = matmul(q_I, idx_cache.T) / (128 ** 0.5)   # [N, 16, num_blocks, 4]
    block_scores = scores.amax(dim=(1, 3))             # [N, num_blocks]
    selected_blocks = topk_with_sink_and_local(block_scores, k=128)  # [N, 128]

    # 3. Main Branch: Shared-KV MQA + Rotary-Free Value
    q = rope_norm(W_Q(rms_norm_n(x_n)))                # [N, 128, 256]
    c = W_KV(rms_norm_n(x_n))                          # [N, 256] single shared vector
    kv_cache.append(c)                                 # 4 KiB per 16-token block in FP8

    # 4. Exact attention over 128*16 = 2048 tokens; V takes only the 192 non-rotary dims
    c_sel = gather_blocks(kv_cache, selected_blocks)   # [N, 2048, 256]
    k_sel = concat([apply_rope_pos(c_sel[..., :64]), c_sel[..., 64:]]) # [N, 2048, 256]
    v_sel = c_sel[..., 64:]                            # [N, 2048, 192], no inverse RoPE
    out = sparse_exact_softmax_attn(q, k_sel, v_sel)   # [N, 128, 192]
    return W_O(out.flatten(-2))
```

> **Engineering Reference**
> The pseudocode above only illustrates tensor shapes and dataflow. For production GPU kernel details, see the official repository [MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA) (`main` hosts SM100 CUDA/CuTe-DSL kernels for the original MSA, such as `fmha_sm100`) and the community-maintained MSA2 kernel branch [`nv_dev`](https://github.com/MiniMax-AI/MSA/tree/nv_dev#msa-v2).

### 2.2 Native Multimodal Architecture: Unified Spatiotemporal Processing

> **Background: How Does a Language Model "See" Images and Videos?**
> A language model only reads a flat sequence of vectors (tokens). To process visual inputs, a **ViT (Vision Transformer)** encoder divides each image into $14 \times 14$ pixel squares (called **patches**), flattens each patch, and projects it into a vector (a visual token). After the ViT extracts visual features, those tokens are interleaved directly with text tokens in the same sequence for the language backbone.

MiniMax-M4 is jointly trained on text, images, and videos from the start of pre-training, rather than attaching a vision adapter to a text-only LLM later as a **VLM (Vision-Language Model)**.

Designing this vision pathway solves three practical problems:
1. **Excessive sequence length**: Encoding every $14 \times 14$ patch of a high-resolution image produces thousands of tokens; multiplying by frame count in video quickly fills the context window.
2. **Variable resolution and aspect ratio**: Squashing a tall image into a square loses detail, while padding small images to a fixed box wastes compute.
3. **Divergent image vs. video modalities**: Images are 2D static frames while videos add a temporal axis; maintaining separate encoders duplicates parameters and limits feature sharing.

M4 uses a single unified pipeline that converts both images and videos into compressed visual tokens interleaved with text (Figure 9).

<div align="center">
  <img src="./images/16-m4-04-vision-pathway.png" alt="MiniMax-M4 native multimodal vision pathway with 3D RoPE" width="800">
  <p><em>Figure 9. Vision pathway of MiniMax-M4: dynamic resolution aligned to 28 px, 2×14×14 spatiotemporal patch embedding, 32-layer 3D-RoPE ViT, and two-stage 2×2 spatial merge projector. Source: MiniMax-M4 Technical Report, Figure 4.</em></p>
</div>

Following the dataflow, the pipeline consists of four steps:

1. **Dynamic resolution aligned to 28 pixels**: Each image or sampled video frame is resized to preserve its aspect ratio within a data-source-specific pixel budget, with height and width aligned to multiples of **28 pixels**. Choosing 28 matches the $14 \times 14$ patch size multiplied by the $2 \times 2$ output merge window ($14 \times 2 = 28$), ensuring clean tiling with no partial edge patches.
2. **Input-side 2× temporal compression**: Adjacent frames within a video segment are paired (repeating the final frame if the count is odd), while a static image is paired with a copy of itself. At each $14 \times 14$ spatial position, the two frames' RGB pixels form a $2 \times 14 \times 14$ volume ($2 \times 14 \times 14 \times 3 = 1{,}176$ values), flattened and projected via a bias-free linear layer (equivalent to a 3D convolution with kernel size and stride $2 \times 14 \times 14$). Each frame pair becomes one "compressed frame," making images and videos identical to subsequent layers.
3. **631M-parameter ViT with 3D RoPE**:
   - **Backbone**: Follows ViT-H dimensions (32 layers, ~631M parameters) with **Pre-LayerNorm**, **GELU (Gaussian Error Linear Unit)** **FFN (Feed-Forward Network)** layers, and biased linear projections. Learned absolute positional embeddings and the `[CLS]` token are removed because all spatial details are passed onward to the language model.
   - **Segment-wise bidirectional attention and varlen packing**: Unlike text, visual tokens attend bidirectionally within each segment. Each image forms one segment; videos are split into segments of at most $F_{\max}=4$ compressed frames (up to 8 raw sampled frames), with no attention across segments or between vision and text. **Variable-length attention** packs samples of differing resolutions and frame counts end-to-end with boundary masks, avoiding padding waste.
   - **3D RoPE**: Every patch has coordinates $(t, h, w)$ (compressed frame index, row, column). Within each 80-dimensional ViT attention head, **26 rotary dimensions are allocated to each axis** ($t$, $h$, $w$), leaving 2 dimensions unrotated. All three axes share frequencies $\theta_j = 10000^{-2j/26}\ (j=0,\dots,12)$. Because rotations are computed directly from coordinates, arbitrary resolutions and aspect ratios work without position interpolation. The index $t$ resets to 0 at every segment boundary, while cross-segment order comes from token placement in the LLM sequence.
4. **Output-side two-stage 2×2 spatial compression**: Encoder outputs are reordered as $(t, h_{\text{blk}}, w_{\text{blk}}, h_m, w_m)$ so that the 4 neighboring patches inside each $2 \times 2$ window sit contiguously. A first GELU **MLP (Multi-Layer Perceptron)** projects each patch feature $h_i$ to the LLM hidden width; concatenating the 4 projected vectors and passing them through a second GELU MLP produces the final visual token $e_m$:

$$
z_i = \operatorname{MLP}_{\text{proj}}(h_i), \qquad e_m = \operatorname{MLP}_{\text{merge}}\!\big([z_{4m},\, z_{4m+1},\, z_{4m+2},\, z_{4m+3}]\big)
$$

A concrete example makes the compression ratio clear:
- **A $560 \times 560$ image**: At $14 \times 14$ patches, it starts with $(560/14) \times (560/14) = 40 \times 40 = \mathbf{1{,}600}$ tokens. After $2 \times 2$ spatial merging, only $(560/28) \times (560/28) = 20 \times 20 = \mathbf{400}$ tokens remain (**4× reduction**).
- **An 8-frame $560 \times 560$ video**: At $14 \times 14$ patches per frame, it starts with $8 \times 1{,}600 = \mathbf{12{,}800}$ tokens. Pairing frames into 4 compressed frames and applying $2 \times 2$ merging leaves $4 \times 400 = \mathbf{1{,}600}$ tokens (**8× reduction**).

The fused vectors fill visual placeholder positions delimited by image-boundary special tokens. No textual video timestamps are inserted during pre-training; the language backbone applies its standard 1D RoPE across the full interleaved sequence.

### 2.3 Muon Optimizer Adaptations: Semantic Boundaries and 10-Step Newton–Schulz

> **Background: Why Do Frontier LLMs Use Muon Alongside AdamW?**
> AdamW adapts learning rates element-by-element, ignoring the 2D matrix geometry of neural network weights. **Muon** operates on each 2D weight matrix's momentum as a whole, using **Newton–Schulz iterations** to approximate the matrix sign function $\operatorname{msign}(X)$, which pulls all nonzero singular values toward 1 (orthogonalization). This keeps updates from concentrating in a few dominant directions and often improves sample efficiency.

MiniMax-M4 uses Muon throughout training, introducing four adaptations for stability at 2.74T multimodal scale:

1. **Matching AdamW update magnitude**: Each orthogonalized $m \times n$ update is scaled by $0.2\sqrt{\max(m, n)}$ so its **RMS (Root Mean Square)** magnitude matches AdamW's ~`0.2`, simplifying hyperparameter tuning. Per-head **QK-Norm** normalizes queries and keys before attention dot products to prevent logit spikes.
2. **Heterogeneous parameter groups**: Muon updates 2D matrix parameters in the LLM backbone, while embeddings, **LM Head**, non-matrix parameters, and the **entire ViT** remain on AdamW. Because the ViT is initialized from an AdamW-pretrained checkpoint, switching it to Muon during joint pre-training degrades downstream vision quality.
3. **Orthogonalizing along semantic matrix boundaries**: Fused implementations pack multiple logical matrices together (e.g., QKV projections, SwiGLU gate+up `fc1`). Orthogonalizing them jointly mixes singular values across distinct heads or branches. M4 splits QKV by head, `fc1` into gate and up, MTP fusion into embedding and hidden projections, and MSA2 index queries by head, orthogonalizing and scaling each block using its true dimensions before reassembly.
4. **10-step Newton–Schulz schedule for small singular values**: Under **TF32 (TensorFloat-32)**, even 10 iterations of Polar Express left update RMS far below 0.2 in certain early and late layers because their momentum matrices contained normalized singular values as small as $10^{-5}$. M4 optimized a custom 10-step quintic polynomial schedule (Appendix C, Table 3 of the paper):

$$
X_k = a_k X_{k-1} + b_k (X_{k-1} X_{k-1}^\top) X_{k-1} + c_k (X_{k-1} X_{k-1}^\top)^2 X_{k-1}, \qquad k=1,\dots,10
$$

As shown in Figure 10, this schedule maps singular values down to $10^{-5}$ close to 1 while retaining comparable precision near 1, bringing actual update RMS across all Muon parameters back to 0.2.

<div align="center">
  <img src="./images/16-m4-05-muon-ns-schedule.png" alt="Comparison of MiniMax-M4 custom 10-step Newton-Schulz singular value mapping" width="780">
  <p><em>Figure 10. Singular-value mapping comparison of M4's custom 10-step Newton–Schulz schedule versus Polar Express and DeepSeek-V4's hybrid schedule. Left: M4 amplifies singular values down to 10<sup>−5</sup> close to 1. Right: TF32 accuracy near 1 matches the baselines. Source: MiniMax-M4 Technical Report, Figure 5.</em></p>
</div>

### 2.4 Three Critical Architectural Details: Modality-Separated Routing, QAT, and Draft Models

Section 2.4 of the paper is short, yet covers three decisions that directly govern stability and serving efficiency at 2.74T scale.

#### 1) Modality-Separated MoE Load Balancing

In natively multimodal MoE models, visual tokens from the same image (such as sky or background patches) are often highly similar. Under standard **Token-Choice** routing, they pile onto a handful of experts, creating severe hotspots that stall multi-chip synchronization.

[Chapter 5](../chapter5/chapter5_Mixture_of_Experts.md) introduced **Expert-Choice** routing, where each expert selects its top-$c$ tokens, guaranteeing balanced load. Expert-Choice cannot be applied to autoregressive text because looking across the full sequence violates causality.

<div align="center">
  <img src="./images/16-m4-ref-expert-choice.png" alt="Expert-Choice routing diagram" width="720">
  <p><em>Figure 11. Concept reference: Expert-Choice routing (adapted from Chapter 5). M4 restricts this mechanism to contiguous visual token blocks, removing visual hotspots without causal leakage.</em></p>
</div>

M4 therefore separates routing by modality:
- **Text tokens (Token-Choice + stateful bias)**: Following auxiliary-loss-free balancing, a dynamic per-expert bias $b_e$ is added only during expert selection, while gating weights normalize over the unbiased affinity $s_{i,e} = \sigma(\ell_{i,e})$:

$$
\mathcal{E}_i = \operatorname{TopK}_e(s_{i,e} + b_e,\ k), \qquad g_{i,e} = \gamma \frac{s_{i,e}}{\sum_{e' \in \mathcal{E}_i} s_{i,e'}}
$$

  Bias updates use a **bounded signed imbalance counter**: consecutive imbalances in the same direction scale up the update step (capped to prevent overshoot), while sign reversals trigger a corrective update and reset the counter.
- **Visual tokens (Block-wise Expert-Choice)**: Each maximal contiguous run of visual tokens forms a bidirectional block $\mathcal{B}$. Within $\mathcal{B}$, every expert independently selects its top-$c_{\mathcal{B}}$ tokens and weights are normalized per token:

$$
c_{\mathcal{B}} = \min\!\left(\left\lceil \frac{k|\mathcal{B}|}{E} \right\rceil,\ |\mathcal{B}|\right), \qquad \mathcal{S}_e = \operatorname{TopK}_{i \in \mathcal{B}}(s_{i,e},\ c_{\mathcal{B}}), \qquad g_{i,e}^{\text{EC}} = \gamma \frac{s_{i,e}}{\sum_{e': i \in \mathcal{S}_{e'}} s_{i,e'}}
$$

  To prevent visual tokens from skewing text routing, **only text tokens contribute to load statistics for updating $b_e$ and auxiliary balancing losses**.

#### 2) Mixed-Precision QAT from 1M Mid-Training Through RL

> **Background: PTQ vs. QAT**
> **PTQ (Post-Training Quantization)** trains in high precision (e.g., BF16) and compresses weights/activations to FP8 or FP4 only before deployment, risking accuracy loss. **QAT (Quantization-Aware Training)** simulates low-precision quantization during the forward pass so the model adapts to rounding errors and matches serving precision across training, RL rollouts, and deployment.

M4 enables QAT continuously from **1M mid-training** through **SFT (Supervised Fine-Tuning)**, RL rollouts, and serving:
- **Routed MoE linear layers**: Use **1D block-scaled FP4**. Because QAT adapts weights directly, M4 **omits random Hadamard transforms** used by many FP4 schemes and fuses per-token scaling with FP4 packing into one kernel.
- **Non-routed linear layers (attention projections, shared experts)**: Use **FP8**. All backward linear layers run BF16 **GEMM (General Matrix Multiplication)** using dequantized forward operands for consistency with the quantized forward pass.
- **Sparse attention and indexer**: Main attention stores `q, k, v` in unscaled **FP8 E4M3**. Indexer queries and keys undergo block-scaled **FP4 quantization**, then dequantize to BF16 for score computation so sparse selection trains under indexer quantization noise. Backward Value gradients reconstruct probabilities $P$ from recomputed scores, saved **log-sum-exp** statistics, and replayed scaling statistics, matching forward FP8 rounding (inspired by Attn-QAT).

#### 3) Draft Model Switch and Temperature-Free YaRN

> **Background: Speculative Decoding and Draft Models**
> Autoregressive decoding emits one token at a time. **Speculative decoding** pairs the 2.74T target model with a lightweight **draft model** that guesses 4–6 future tokens quickly, which the target model verifies in **one parallel forward pass**. Accepted tokens are emitted together while keeping the output distribution mathematically identical to the target model.

- **Switching from MTP to a 5-layer DSpark draft model**: Pre-training uses a single-layer MTP module (analogous to DeepSeek MTP in [Chapter 10](../chapter10/chapter10_Inference.md)) to accelerate backbone convergence. Starting at 1M mid-training, M4 replaces it with a **5-layer dense DSpark draft model** through all post-training stages. Following DeepSeek-V4.1-Flash, **DSpark gradients are not backpropagated into the main model**, preventing draft objectives from perturbing backbone representations.

<div align="center">
  <img src="./images/16-m4-ref-deepseek-mtp.png" alt="Multi-Token Prediction (MTP) reference diagram" width="700">
  <p><em>Figure 12. Concept reference: Multi-Token Prediction (MTP) structure (adapted from Chapter 10). M4 uses a single-layer MTP during pre-training, then switches to a gradient-detached 5-layer dense DSpark draft model for 1M mid-training and post-training.</em></p>
</div>

- **YaRN without attention temperature scaling**: Text and visual tokens share unified 1D positions in the LLM backbone, extended via **YaRN (Yet another RoPE extensioN)** with the same rescaled frequencies for both Main and Index branches. Standard full attention requires YaRN temperature scaling as more tokens enter the softmax; M4 **omits temperature scaling** because MSA2 always attends to a fixed budget of 2,048 tokens regardless of sequence length.

---

## 3. Infrastructure and Systems Co-Design: From Roofline to Power Walls

Section 3 answers the central systems question of the report: why do many sparse attention methods save 90% of FLOPs on paper yet fail to speed up real hardware, and how does M4's infrastructure push a 2.74T model toward physical hardware limits?

### 3.1 Hardware Efficiency Analysis of MSA2: Four Core Trade-Offs

> **Background: Arithmetic Intensity, MMA, SFU, and Atomic Adds**
> Kernel performance is commonly analyzed with the **Roofline model** ([Chapter 6](../chapter6/chapter6_GPU_and_Optimization.md)). **Arithmetic intensity** measures floating-point operations per byte moved from HBM (FLOPs/Byte): low values leave cores waiting on memory (**memory-bound**), while high values saturate compute (**compute-bound**).
> Inside an accelerator, **MMA (Matrix Multiply-Accumulate)** units (e.g., Tensor Cores) excel at large tiles and pad undersized dimensions wastefully; **SFU (Special Function Units)** execute nonlinear ops like `exp()` at far lower throughput than MMA; **global atomic adds** serialize concurrent gradient updates to the same memory address and cost far more than regular reads/writes.

As the paper emphasizes, **selecting fewer tokens does not automatically make sparse attention faster**. Poor KV reuse lowers arithmetic intensity, and tiny blocks underutilize MMA tiles. MSA2's four parameters are derived directly from hardware costs:

1. **Why $G = H_q / H_{kv} = 128$?**
   For sequence length $N$, $k$ blocks per query, and block size $B_k$, the two forward GEMMs execute $F_{\text{MMA}} = 2 H_q N k B_k (d_k + d_v)$ FLOPs with memory traffic $\text{IO} = H_q N (s_Q + s_O) + H_{kv} N k B_k s_{\text{KV}}$. When reading selected KV dominates:

   $$
   \frac{F_{\text{MMA}}}{\text{IO}} \approx \frac{2 G (d_k + d_v)}{s_{\text{KV}}}
   $$

   Arithmetic intensity grows **linearly with $G$**. Packing 128 query heads sharing one KV head along the row dimension fills hardware MMA tiles with no padding and boosts intensity by over an order of magnitude relative to original MSA.

2. **Why $d_h = 256$?**
   As noted in FlashAttention-4, MMA throughput has scaled faster than SFU `exp()` throughput, shifting low-precision attention bottlenecks toward softmax. With $N_{\exp} = H_q N k B_k$ exponentials, matrix FLOPs per exponential equal:

   $$
   \frac{F_{\text{MMA}}}{N_{\exp}} = 2(d_k + d_v)
   $$

   Larger $d_h$ amortizes softmax cost, but backward passes hold operands, intermediates, and gradient accumulators concurrently in on-chip **SRAM (Static Random-Access Memory)** and registers. Choosing $d_h = 256$ ($d_k=256, d_v=192$) balances lower SFU overhead against keeping large backward compute tiles.

3. **Why Shared KV Accelerates Backward Passes**
   Sparse backward passes can partition work **Q-outer / KV-inner** (reusing $Q, dO$ and accumulating $dQ$ on chip while using global atomics for $dK, dV$) or **KV-outer / Q-inner** (reusing $K, V$ on chip while reloading $Q, dO$ and accumulating $dQ$ globally). With $T = k B_k$ selected tokens, the ratio of inner-loop reads is:

   $$
   \frac{\text{IO}_{KV\text{-outer}}^{\text{read } Q, dO}}{\text{IO}_{Q\text{-outer}}^{\text{read } K, V}} = \frac{G}{B_k} = \frac{128}{16} = 8
   $$

   At $G=128, B_k=16$, KV-outer reloads **8×** more $Q, dO$ and struggles to fill MMA tiles, so **Q-outer** is mandatory. Its drawback is **FP32** global atomic traffic:

   $$
   \text{IO}_{\text{atomic}}^{\text{separate}} = 8 H_{kv} N T (d_k + d_v)
   $$

   That is **4×** larger than the inner-loop $K, V$ read traffic. Because Key and Value share one tensor, MSA2 **fuses $dK$ and $dV$ contributions on chip before issuing a single atomic add** to the shared buffer, lowering atomic traffic to $\text{IO}_{\text{atomic}}^{\text{shared}} = 8 H_{kv} N T d_k$ (~43% less atomic contention).

4. **$B_k = 16$ and 32-bit Packed Top-K**
   Beyond matching 4 KiB SSD pages, the 65,536 candidate blocks at 1M context let MSA2 pack each order-preserving **FP16** block score with its 16-bit block ID into a single **32-bit integer key**, enabling native 32-bit comparisons and subgroup reductions for fast Top-K.

Figure 13 compares core sparse attention kernel throughput (MSA = 1×) across QSA, GLM DSA, DeepSeek-V4-Pro CSA, MSA, and MSA2 in each model's native head configuration. MSA2 leads across all four regimes: **3.98× BF16 forward, 1.54× BF16 backward, 4.48× FP8 prefill, and 8.00× FP8 decode**.

<div align="center">
  <img src="./images/16-m4-06-sparse-attn-tflops.png" alt="Relative sparse attention kernel TFLOP/s throughput comparison" width="780">
  <p><em>Figure 13. Relative sparse attention kernel TFLOP/s throughput for QSA, GLM DSA, DeepSeek-V4-Pro CSA, MSA, and MSA2 (MSA = 1×). Source: MiniMax-M4 Technical Report, Figure 6.</em></p>
</div>

### 3.2 Training Infrastructure: Multi-Dimensional Load Balancing and Auto-Diagnosis

> **Background: Parallelism Schemes and Efficiency Metrics**
> Training a 2.74T model spans thousands of accelerators ([Chapter 8](../chapter8/chapter8_Distributed_Training.md)):
> - **DP (Data Parallelism)**: replicates weights across ranks, each processing different samples.
> - **PP / VPP (Pipeline / Virtual Pipeline Parallelism)**: partitions the 68 layers across stages; **1F1B (One Forward One Backward)** interleaves forward and backward micro-batches to shrink memory and pipeline bubbles.
> - **TP (Tensor Parallelism)**: shards individual layer matrices across chips.
> - **EP (Expert Parallelism)**: distributes the 384 MoE experts across chips; `Dispatch` sends tokens to target experts and `Combine` returns results.
> - **CP (Context Parallelism)**: splits a 1M-token sequence along sequence length across ranks.
>
> Two metrics summarize cluster efficiency: **MFU (Model FLOPs Utilization)** measures the fraction of peak hardware FLOPs achieved while running, and **ETTR (Effective Training Time Ratio)** measures the fraction of wall-clock time spent making training progress after subtracting faults, restarts, and checkpoint reloads.

In synchronous training, any slow rank stalls the entire cluster at barriers. M4 removes stragglers across four layers:

#### 1) Decoupled ViT–LLM Scheduling and Reworked UltraEP

ViT is replicated on all ranks and decoupled from the LLM backbone: each step runs the global batch's visual forward pass first, enters the LLM **Interleaved Combined-1F1B** pipeline (with EP and CP), and finishes with ViT activation recomputation and backward overlapped against LLM `all-gather` and gradient reduction.

For memory, M4 uses **selective activation recomputation only, with no CPU activation offloading**, because host–device transfers would contend with **RDMA (Remote Direct Memory Access)** MoE `Dispatch`/`Combine` traffic. Ephemeral MoE buffers (e.g., `FC1` outputs, EP communication buffers) are freed immediately after last use.

To tame MoE hotspots, M4 reworks **UltraEP** (per-microbatch, per-layer dynamic hot-expert replication) alongside **DeepEP**:
- **Asynchronous weight sync**: `Dispatch` moves tokens, not weights. Replica weight synchronization overlaps with the paired attention forward pass using lightweight point-to-point `release/acquire` memory ordering, waiting only before expert GEMMs begin.
- **Low-compute DMA gradient reduction**: Replica gradient reduction overlaps with compute-heavy attention backward passes by offloading transfers to dedicated **DMA (Direct Memory Access)** copy engines and async bulk copies, keeping compute units free and dropping cross-rank sync barriers before buffer clears.

<div align="center">
  <img src="./images/16-m4-07-training-scheduler.png" alt="Interleaved Combined-1F1B scheduler and UltraEP overlap" width="800">
  <p><em>Figure 14. M4 training scheduler: (a) decoupled ViT and Interleaved Combined-1F1B pipeline (PP=4, VPP=2, 8 micro-batches); (b) fine-grained overlap of compute, DeepEP, and UltraEP copy-engine streams within one F&B block. Source: MiniMax-M4 Technical Report, Figure 7.</em></p>
</div>

#### 2) Three-Level Cascaded ViT Load Balancing

Because image resolutions and video lengths vary wildly, M4 cascades three toggleable balancing levels (Figure 15):
- **Level 1 (DP-level)**: Exchanges lightweight metadata before reading pixel data, reassigning full samples across DP replicas by estimated ViT cost with step-rotating tie-breaking so heavy samples do not always land on Rank 0.
- **Level 2 (Image-level)**: Models quadratic attention cost ($\text{Cost} \approx p + \alpha p^2$) and uses a min-heap **LPT (Longest Processing Time First)** scheduler to migrate individual images off overloaded ranks.
- **Level 3 (Token-level adaptive ViT-CP)**: Maintains virtual CP groups and **dynamically activates ViT-CP only when $\max / \text{mean} > 1.5$**, splitting oversized images or long videos along the token axis and scaling replica weight gradients by CP degree on backward.

<div align="center">
  <img src="./images/16-m4-08-vit-load-balancing.png" alt="Three-level cascaded ViT load balancing" width="800">
  <p><em>Figure 15. Three-level cascaded vision load balancing illustrated with an oversized single image: DP sample reordering, image-level min-heap LPT migration, and on-demand token-level ViT-CP. Source: MiniMax-M4 Technical Report, Figure 8.</em></p>
</div>

#### 3) MagiSparse Context Parallelism and KL Backward Prefetch

Built on MagiAttention, **MagiSparse** provides padding-free balanced sharding for the "indexer–sparse attention–KL" pattern and overlaps independent stages of MSA2's two branches (Figure 16): forward overlaps index-key exchange with main projections, and main KV exchange with index scoring + Top-K; backward mirrors this overlap.

With core-attention recomputation enabled, the indexer's KL backward depends only on forward tensors and saved statistics rather than downstream attention gradients. **KL Backward Prefetch** pulls it ahead of MoE `Dispatch` backward so $K/KV$ exchange overlaps with MLP forward, and attention recomputation + KL backward overlap with MoE `Dispatch` backward communication.

<div align="center">
  <img src="./images/16-m4-09-msa2-cp-overlap.png" alt="MagiSparse two-branch compute-communication overlap" width="780">
  <p><em>Figure 16. Two-branch compute–communication overlap for MSA2 forward and backward passes in MagiSparse context parallelism. Source: MiniMax-M4 Technical Report, Figure 9.</em></p>
</div>

#### 4) Fault-Time Decomposition, MGraph, and Automated Diagnosis

At multi-thousand-chip scale, collective timeouts, **ECC (Error-Correcting Code)** errors, and NaNs from **SDC (Silent Data Corruption)** occur routinely. Lost time per incident decomposes as:

$$
T_{\text{lost}} = T_{\text{detect}} + T_{\text{diagnose}} + T_{\text{restart}} + T_{\text{reload}}
$$

- **Cutting $T_{\text{detect}} + T_{\text{diagnose}}$**: Three-layer telemetry (hardware health, middleware checkers/`py-spy`/PyTorch Flight Recorder, and clock-aligned per-operator timings) feeds an LLM diagnostic agent equipped with **MGraph**. MGraph maps traces onto a cluster-wide execution dependency graph and runs critical-path analysis with **what-if replay** (replacing a suspect rank's duration with a healthy baseline) to pinpoint the true root-cause straggler.
- **Cutting $T_{\text{restart}} + T_{\text{reload}}$**: Precompiled C++ extensions, shared caches of compiled **Triton** kernels and autotuning configs, per-node data-index fetching, and **JIT (Just-In-Time)**/collective warmup slash cold-start time. Async checkpointing pauses training briefly to copy state into pinned `/dev/shm` host memory before flushing to disk, doubling as a fast node-local checkpoint tier.

### 3.3 Inference Framework: Five Optimizations for Heterogeneous Accelerators

The 1,589 tokens/s/chip and 100 tokens/s/user results on Ascend 950DT rest on five complementary inference optimizations.

> **Background: Prefill vs. Decode**
> LLM inference has two distinct phases ([Chapter 10](../chapter10/chapter10_Inference.md)):
> 1. **Prefill**: processes the entire prompt (e.g., 100K tokens) in parallel to build the initial KV Cache. Large GEMMs make it **compute-bound**; key metric is Time to First Token (TTFT).
> 2. **Decode**: generates one token per step autoregressively, reading model weights and selected KV Cache repeatedly. It is **memory-bound**; key metrics are per-user speed and aggregate throughput.

#### 1) Three Optimizations on Domestic Supernodes (Zhenwu M890 and Ascend 950DT)

- **Speculative online Softmax (~10% MSA2 speedup)**: Standard online Softmax updates the running max $m$ and rescales the accumulator for every KV block. Because indexer-selected blocks arrive **sorted by descending index score**, the first block almost always contains the true maximum. Exploiting the fact that online Softmax is invariant to the exact choice of reference $m$ (provided numerator and denominator share it), the kernel **assumes $m$ stays unchanged** and skips per-block reductions and rescaling, falling back only if violated (~10% speedup, zero accuracy loss).
- **Disaggregated 2-layer lookahead indexer (~10% lower latency, <2% throughput cost)**: On supernodes with ultra-fast interconnects, communication windows are too short to hide indexing work. Offloading the indexer to a small dedicated chip group running in parallel trims ~10% latency at under 2% throughput overhead.
- **TP GEMM compute–communication fusion (~8% additional latency drop)**: In small-batch decode, QK and O projections are bandwidth-bound. Fusing RMSNorm, RoPE, FP8 quantization, and KV writes into the QK GEMM (and fusing O GEMM with **Reduce-Scatter**) eliminates redundant HBM round-trips.

#### 2) MFlashKV: Zero-Latency-Loss SSD Offloading via 4 KiB Alignment

> **Background: Why Can't Standard Models Put KV Cache on SSD?**
> SSDs are orders of magnitude larger and cheaper than HBM, but far slower. Fetching missing KV blocks on demand stalls compute; worse, SSDs read in **4 KiB** physical pages, so scattered small reads cause severe **read amplification**.

**MFlashKV** resolves both bottlenecks via model–storage co-design (Figure 17):
- **Hot/cold tiering**: Full historical KV resides on local or remote SSDs; HBM keeps only active **compressed indexes**, pinned sink/local blocks, and hot KV blocks.
- **2-layer lookahead planning and zero read amplification**: Once layer $n-2$'s indexer emits layer $n$'s block IDs, the planner deduplicates across queries, checks HBM hits, and reserves slots only for missing cold blocks. Because each 16-token FP8 KV block is exactly **4 KiB**, every SSD read aligns 1:1 with an HBM slot with zero read amplification.
- **GPU-driven dual-kernel async I/O**: To avoid per-request **CPU** overhead, a **Submission Kernel** issues batched async SSD reads and exits immediately (no busy polling kernel), while a **Completion Kernel** verifies readiness right before layer $n$ attention runs. SSD latency is hidden behind two layers of compute.

<div align="center">
  <img src="./images/16-m4-10-mflashkv-timeline.png" alt="MFlashKV lookahead and async SSD prefetch timeline" width="780">
  <p><em>Figure 17. MFlashKV timeline: layer n−2 selects blocks for layer n, and separate Submission/Completion kernels hide async SSD reads under intervening layers with no persistent polling kernel. Source: MiniMax-M4 Technical Report, Figure 11.</em></p>
</div>

#### 3) Attention–FFN Disaggregation (AFD) and Why EP16 Wins

On non-supernode clusters targeting high decode throughput, colocating attention and MoE creates an asymmetry: attention favors smaller batches due to latency and memory, whereas 384-choose-4 MoE needs large token batches to amortize reading expert weights.

For a single SwiGLU routed expert ($h=7168$, $f=5120$, FP4 weight + metadata $\beta_4$ bytes/element, activation traffic $c = \beta_4 h + 2\beta_4 f + 2h$ bytes/token), arithmetic intensity follows:

$$
I_{\text{FFN}}(n_e) = \frac{6 h f n_e}{3 \beta_4 h f + c n_e} = \frac{I_{\max}\, n_e}{n_e + n_{1/2}}, \qquad n_{1/2} = \frac{3\beta_4 h f}{c}
$$

When $n_e \ll n_{1/2}$, latency is dominated by weight reads, so batching more tokens adds almost no delay. **AFD (Attention–FFN Disaggregation)** splits chips into an Attention pool ($R_A$ chips) and an FFN pool ($g$ groups of width **EP16**, $R_F = 16g$ chips), pipelining micro-batches so $n_e^{\text{AFD}} \approx b R_A / (12g)$ tokens reach each expert:
1. **Cross-microbatch fused shared expert**: Shared experts stay on Attention chips, and outputs across multiple micro-batches fuse into one large GEMM while remote routed experts run.
2. **Saturated small-batch MSA2 and INT8 Combine**: Quantizing `Combine` activations to **INT8** halves return communication volume vs. 16-bit.
3. **Two-level load balancing**: Balances A/F pool sizes coarsely and adjusts micro-batch counts/sizes dynamically inside the flat FFN memory region.
4. **Why EP16 rather than EP8 or EP32?** As shown in Figure 18, EP8 doubles per-chip expert weights and slows **TPS (Tokens Per Second)**; EP32 hits the **INT8 Combine communication ceiling before FFN reaches its compute roofline** (all three curves intersect at one normalized bottleneck in Figure 18b). EP32 yields no extra effective batch capacity while forcing Attention into smaller, less efficient micro-batches.

<div align="center">
  <img src="./images/16-m4-11-afd-ep-crossover.png" alt="AFD EP8/16/32 FFN vs INT8 Combine crossover analysis" width="760">
  <p><em>Figure 18. Analytical FFN vs. INT8 Combine cost across EP8, EP16, and EP32. Normalized per expert (right), all three hit the same communication wall before the FFN compute roofline, explaining why EP32 cannot increase effective tokens per expert. Source: MiniMax-M4 Technical Report, Figure 12.</em></p>
</div>

#### 4) Power-Aware Programming Under the Power Wall

> **Background: What Is the Power Wall?**
> Every AI chip has a thermal design power (TDP) cap. Once memory stalls and communication bubbles are eliminated, sustained full utilization hits TDP before theoretical peak FLOPs, triggering automatic hardware **clock throttling**.

Under the power wall, optimizing each kernel in isolation breaks down because **chip clock frequency is a shared global state**. During long prefill, power-hungry QKV and Output projections force the chip into lower clocks from layer 0, slowing downstream MSA2 and MoE kernels that are not themselves over budget.

In a controlled ablation, replacing projection kernels with **same-latency dummy kernels running below the power cap** sped up unmodified downstream MSA2 and MoE kernels by **~10%**, proving the existence of a cross-operator **power externality**.

Because dynamic power scales as $P_{\text{dyn}} \propto f_{\text{clk}}^{\kappa}$ ($\kappa > 2$), energy per operation scales as $E_{\text{op}} \propto f_{\text{clk}}^{\kappa - 1}$. The team distilled three engineering rules:
- **Accept hardware throttling rather than manually limiting utilization**: Throttling active units or serializing pipelines blows up local kernel latency by **60%–150%**, causing net regressions.
- **Minimize energy per op $E_{\text{op}}$ to buy downstream frequency**: Re-tiling and optimizing layout/reuse for the Attention Output projection alone reduced **multi-layer prefill latency by nearly 6%, with over half the gain coming from untouched downstream kernels**.
- **Pipeline power budgeting and ABBA benchmarking**: Trim concurrent compute when communication sits on the critical path, and evaluate candidate kernels end-to-end in **ABBA order** (A, B, B, A) while logging actual clock frequencies to cancel thermal/frequency drift.

#### 5) Fast MegaEngine: Persistent Megakernel Chains for Ultra-Low Latency

For interactive agents and RL long tails requiring minimal single-request ($B=1$) latency, M4 introduces **Fast MegaEngine**:
- **136 persistent megakernels**: Under TP=8, each layer splits into just **2 persistent kernels** per chip (Attention and MoE; 136 total, plus 1 on the indexer chip). Producer warps stream weights and KV asynchronously while consumer warps drive GEMMs.
- **No collective library, no host sync**: Eliminates **NCCL / HCCL** and global grid barriers. Cross-chip **All-Reduce** runs in-kernel by writing **16-byte epoch-tagged records** into peer-mapped arenas, read with a single atomic load. Early-launch dependency chains replay the full decode step as two pre-captured graphs with zero CPU sync.
- **Rank 0 as dedicated lookahead indexer**: Leveraging 2-layer lookahead, Rank 0 holds all 68 layers' indexer weights and compressed index caches while the other 7 chips shard the 128 main query heads (Figure 19). While layer $n$ runs, Rank 0 reads $x'_{n-1}$ from a three-slot residual ring, writes layer $n+1$ compressed keys, runs exact **Top-128** on idle MoE workgroups, and pushes block IDs to peer arenas so layer $n+1$ producers prefetch exact KV rows overlapping with norms and projections.

<div align="center">
  <img src="./images/16-m4-12-persistent-kernel-chain.png" alt="Fast MegaEngine persistent megakernel chain timeline" width="800">
  <p><em>Figure 19. Fast MegaEngine B=1 decode timeline. During layer n, Rank 0 computes layer n+1 index scores and Top-K and pushes block IDs to peer shared arenas for prefetching; TP All-Reduce (AR) runs directly in-kernel. Source: MiniMax-M4 Technical Report, Figure 13.</em></p>
</div>

---

## 4. From 24K to 1M: Pre-Training and Three-Stage Mid-Training

Built on the architecture and training stack above, MiniMax-M4's pre-training and mid-training recipe smoothly extends context length and bridges into multi-turn agentic distributions.

### 4.1 Pre-Training: Native Multimodality and Sparse Attention from Scratch

Many sparse long-context models pre-train densely and retrofit sparsity later, which can destabilize capabilities at the switch point. M4 **enables full-layer MSA2 sparse attention from step zero at 24K sequence length**, adapting representations natively to sparse retrieval.

- **Multimodal data construction**: Pre-training mixes web documents, books, academic papers, PDFs, code, videos, and dedicated vision corpora. Text pipelines add image-aware processing (heuristic filtering, deduplication, image–text relevance, and quality scoring). Dedicated visual data includes alt-text, captions, visual grounding, **OCR (Optical Character Recognition)**, video understanding, **GUI (Graphical User Interface)** interaction, and visual coding, interleaved with text and code from step one.
- **Two-stage ViT initialization**: The ViT is first pre-trained with **CoCa (Contrastive Captioners)** (joint contrastive + captioning objectives with increasing resolution), then further trained inside a VLM while replacing absolute positional embeddings with **3D RoPE**. When assembling M4, **only the ViT weights are transferred; the projector starts from scratch**. During joint training, the **ViT learning rate is set to 1/10 of the LLM backbone rate** to protect pretrained visual features from large early gradients.
- **Optimization settings**: Uses **Zero-centered RMSNorm** (scale initialized at 0 and applied as $1+\gamma$ so weight decay pulls toward 1 instead of 0), applies weight decay to QK-Norm parameters, and uses a **WSD (Warmup–Stable–Decay)** learning-rate schedule with peak LR $2 \times 10^{-5}$ and weight decay `0.1`.

### 4.2 Three-Stage Mid-Training: Extending to 1M and Agentic Distributions

Mid-training uses roughly **20%** of pre-training compute to achieve two goals: extending context from 24K to **1M tokens**, and transitioning from static continuation to multi-turn tool-using agents across five controllable reasoning effort levels.

Trajectory curation combines filtering, exact/fuzzy deduplication, benchmark decontamination, refinement, and diversity control. Pragmatically, **trajectories with localized flaws are not discarded whole**: low-quality segments are rewritten or erroneous turns are masked out from loss. Data construction spans four axes:
1. **Long-context understanding**: Iterative agent loops synthesize multi-document retrieval, aggregation, and multi-hop reasoning tasks.
2. **Six executable vertical environments**: Sandboxes parameterized across tasks, filesystems, and operating systems collect trajectories for Coding, Cowork, **CUA (Computer-Use Agents)**, Design, **RSI (Recursive Self-Improvement)**, and Cybersecurity.
3. **Hundreds-of-turns trajectories built with domain experts**: High-fidelity environments co-built with domain practitioners produce long expert trajectories as strong exploration priors for RL.
4. **Multi-harness and five-effort generalization**: Joint training across dozens of external agent harnesses (**Claude Code, Codex, OpenCode, Pi, WorkBuddy**, etc.) plus **MiniMax Code** avoids overfitting one tool format, while explicitly conditioning on `low`, `medium`, `high`, `xhigh`, and `max` reasoning effort levels.

The table below summarizes the full progression. Note two crucial details: **each stage sets YaRN scaling directly relative to the original 24K pre-training length (never compounded), and optimizer states are re-initialized at the start of every stage.**

| Stage | Context | Data Mixture & Sampling | LR & Key Changes | Objective |
| :--- | :--- | :--- | :--- | :--- |
| **Pre-Training** | 24K | Web / books / code / video / interleaved & dedicated vision | WSD (peak $2\times 10^{-5}$, wd 0.1); ViT LR 1/10; 1-layer MTP | Native multimodal + full-layer MSA2 sparse base |
| **Mid-Training Stage 1** | 192K | High share of natural long text + large-scale agent trajectories | **Linear decay** after warmup; rebalanced length buckets | Establish long-context modeling & basic tool use |
| **Mid-Training Stage 2** | 1M | Same natural/trajectory ratio, rebalanced for 1M | **Constant LR** matching end of Stage 1; enable mixed QAT; swap MTP for 5-layer **DSpark** | Master 1M context & full agentic structure |
| **Mid-Training Stage 3 (SFT)** | 1M | Trajectory-heavy **ChatML** SFT data | Keep Stage 2 YaRN; short warmup + **Cosine Decay** | Robust cold-start policy for large-scale RL |

---

## 5. Post-Training Paradigm: Scale-Out-Then-Scale-In RL

Section 6 occupies nearly a third of the original report, tackling three central questions for scaling RL on a 2.74T model: how to synthesize verifiable tasks at scale, how to avoid cross-domain interference, and how to run million-token multi-turn rollouts efficiently on a cluster.

> **Background: Five Key Terms for Agentic RL and On-Policy Distillation**
> If you are newer to LLM reinforcement learning, keep these five terms handy (for foundational derivations, see [Chapter 14](../chapter14/chapter14_RLVR.md)):
> - **Rollout (trajectory sampling)**: Letting the current policy interact with real sandboxes or tools over multiple turns to generate a full solution trace (trajectory).
> - **Verifier & Reward Hacking**: RL scores trajectories automatically via tests or assertions. If a verifier has loopholes (e.g., leaking answers via Git history or letting the model edit test files), the model learns shortcuts for full marks.
> - **Agent Harness**: The software wrapper around an LLM that formats prompts, parses tool calls, executes commands, and manages context compression (e.g., Claude Code, Codex, OpenCode).
> - **On-Policy, Off-Policy, and Staleness**:
>   - **On-Policy**: Trajectories used for updates are sampled from the **current** policy ($\pi_\theta$).
>   - **Off-Policy**: Trajectories come from a **different or older** policy ($\pi_{\text{roll}} \neq \pi_\theta$), such as offline demonstrations, teacher traces, or stale async rollouts.
>   - **Staleness**: In async RL clusters, model weights may advance several steps before a long trajectory finishes; this common form of off-policy drift is corrected via **Importance Sampling** ratios $r_t = \pi_\theta / \pi_{\text{roll}}$.
> - **On-Policy Distillation**: Instead of offline training on teacher-generated answers, the student rolls out its own trajectories and the teacher scores every student-visited token via the **log-probability gap**, correcting errors directly on states the student actually reaches.

MiniMax-M4 post-training couples three pillars: **MSynth** (automated task synthesis), **28-track domain-expert RL + MOPD** (multi-teacher on-policy distillation), and **Forge + AFlow** (post-training infrastructure). All post-training RL consumes just **21%** of pre-training compute, with non-saturating gains.

### 5.1 MSynth and Mill: Cheat-Resistant Automated RL Task Synthesis

In large-scale RL, the ceiling is often set not by loss formulas, but by the continuous supply of clean, diverse, cheat-resistant verifiable tasks.

**MSynth** standardizes Coding, Cowork, Computer Use, and Cybersecurity into **Harbor triples `(Query, World, Verifier)`**: a natural, leak-free `Query`; an isolated, reproducible `World` (container image, workspace snapshot, desktop VM, or multi-service network); and an executable `Verifier` strictly hidden during rollouts.

<div align="center">
  <img src="./images/16-m4-13-msynth-overview.png" alt="Overview of the MSynth automated RL task synthesis system" width="820">
  <p><em>Figure 20. Overview of MSynth: standardized Harbor triples across four domains (left), wide-coverage standard pipeline plus three feedback-driven targeted pipelines (center), and the unified Mill refinement loop closing the data–model flywheel (right). Source: MiniMax-M4 Technical Report, Figure 14.</em></p>
</div>

MSynth scales without human bottlenecks through one wide pipeline, three targeted pipelines, and one automated refinement loop:

1. **Standard pipeline (broad coverage)**: In coding, it samples merged **PRs (Pull Requests)** evenly across curated multilingual GitHub repos. Base images **randomize workspace paths** to prevent memorization; each PR splits into a reference patch and candidate tests; an environment agent installs dependencies and strips flaky tests across repeated sandboxes, classifying deterministic **F2P (Fail-to-Pass)**, **M2P (Missing-to-Pass)**, and **P2P (Pass-to-Pass)** signals; a spec agent writes a leak-free prompt matching test coverage; finally, **future Git history is scrubbed** and **dual-container isolated grading** blocks test tampering.
2. **Three targeted pipelines (closing gaps)**:
   - **Weak-category synthesis**: Diagnoses weak task types or languages and mines matching historical repos/PRs.
   - **Sanitized online failure mining**: Abstracts recurring failures from third-party harnesses into text seeds, runs repo-fit checks on public repos to construct full Harbor tasks (with alternatives and traps), and performs **target-model trigger calibration** (discarding un-reproducible seeds rather than inflating difficulty artificially).
   - **Workspace snapshot replay**: Restores pre-failure authorized internal snapshots (scrubbing sensitive/leaky files) to preserve complex local dependencies and build configs.
   - *Practical caveat*: Training on narrow targeted batches alone causes distribution drift and general coding regression, so refined targeted tasks are always mixed into the broad standard pool.
3. **Mill: Four-stage context-isolated refinement loop**
   Automated tasks still risk **FN (False Negatives)** (valid solutions rejected by vague specs or brittle assertions) and **FP (False Positives)** (wrong or cheating solutions passed by weak tests).

   **Mill** locks `instruction.md` and `environment/`, allowing edits only to `tests/`, `alternatives/` (valid alternate solutions), and `traps/` (single-requirement violations). Three context-isolated agents (Author, Solver, Reviewer) and two deterministic modules execute four stages (Figure 21):
   - **Stage 1 (Requirement-driven authoring)**: The Author works **blind to reference patch and original tests** first to decompose requirements and write an alternate solution, then opens the tests to craft behavioral assertions, restore regressions, and build one trap per requirement.
   - **Stage 2 (Mechanical hard gate)**: Harbor verifies that the reference solution passes twice (`=1`), no-op fails (`=0`), **every trap fails (suppressing FP)**, and **every alternative passes (suppressing FN)**.
   - **Stage 3 (Blind trajectory audit)**: Blind Solvers attempt the task, and a blind Reviewer inspects traces against a structured defect/cheat checklist (unsolvable specs, future Git history, build leftovers, network access, test tampering), labeling each attempt `correct`, `FN`, or `FP`.
   - **Stage 4 (Rule-based routing)**: A state machine routes tasks within finite rounds to `clean`, `usable` (fallback kept while continuing refinement), `disputed` (sent back to Author with mismatch logs), or `unsolvable` (discarded).

<div align="center">
  <img src="./images/16-m4-14-mill-refinement.png" alt="Mill four-stage automated task verification and refinement loop" width="820">
  <p><em>Figure 21. Mill refinement workflow: locking prompt and base image, running blind Author alternatives/traps → mechanical gates → blind Solver/Reviewer audits → deterministic state-machine routing to systematically reduce FN and FP rates. Source: MiniMax-M4 Technical Report, Figure 15.</em></p>
</div>

### 5.2 28-Track Parallel Domain RL (Scale-Out): Stability and Efficiency Control

Mixing tasks with wildly different horizons, tool protocols, and reward structures into one policy causes heavy gradient interference. M4 instead fans out from a single SFT checkpoint into **28 specialized RL tracks** (covering 7+ core domains), each customized with its own environment, harness, and reward:

| Domain | Experts | Representative Specializations |
| :--- | :---: | :--- |
| **Coding** | 9 | Issue fixing, repo generation, migration, code quality, **ML**, **GPU/CUDA** kernels, systems/algo optimization, performance engineering, agent behavior alignment |
| **Terminal Use & Agent** | 6 | Complex Shell/Linux ops, enterprise automation, knowledge-work artifacts, deep research, business simulation |
| **Computer Use** | 4 | GUI grounding, general desktop use, office apps, creative software |
| **Design & Artifacts** | 2 | 3D & code-to-video; games, **SVG (Scalable Vector Graphics)**, and web dev |
| **Science** | 2 | Math and scientific problem solving; cross-disciplinary expert knowledge |
| **Cybersecurity** | 1 | Auditing, patching, reverse engineering, threat hunting, Web3 security, cryptanalysis |
| **Finance** | 2 | Equity research, financial modeling/valuation, M&A diligence, tax/audit compliance, quant risk |
| **Other Professional** | 2 | Legal & consulting; **IC (Integrated Circuit)** engineering |
| **Total** | **28** | **7+ core domains; horizontally extensible to hundreds of tracks** |

The base RL algorithm is MiniMax's **CISPO (Clipped Importance Sampling Policy Optimization)**. Unlike **PPO** or **GRPO** ([Chapter 14](../chapter14/chapter14_RLVR.md)), which clip the entire surrogate objective bilaterally, CISPO applies a one-sided upper clip and stop-gradient (`sg`) solely to the importance ratio $r_{i,t}(\theta) = \pi_\theta(y_{i,t}\mid x, y_{i,<t}) / \pi_{\text{roll}}(y_{i,t}\mid x, y_{i,<t})$, normalizing uniformly over total group tokens:

$$
J_{\text{CISPO}}(\theta) = \mathbb{E}_{x,\{y_i\}_{i=1}^G \sim \pi_{\text{roll}}}\!\left[\frac{1}{\sum_{i=1}^G |y_i|} \sum_{i=1}^G \sum_{t=1}^{|y_i|} \operatorname{sg}\!\Big(\min\big(r_{i,t}(\theta),\, c\big)\Big)\, A_{i,t}\, \log \pi_\theta(y_{i,t}\mid x, y_{i,<t})\right]
$$

RL runs in **FP4** to align with serving precision. The report highlights two critical stability details at 3T scale:

#### 1) Damping LM Head Residual Drift with AdamW $\varepsilon$ and Fixing FP4 Lost Updates

Writing the gradient of $-A_t \log \pi_\theta(y_t \mid x, y_{<t})$ with respect to row $k$ of the LM Head:

$$
g_{t,k} = -A_t\big(\mathbb{1}[y_t = k] - \pi_\theta(k \mid x, y_{<t})\big)\, h_t
$$

For unsampled tokens ($k \ne y_t$, the vast majority of the vocabulary), the gradient is nonzero: $A_t \pi_\theta(k \mid x, y_{<t}) h_t$. With default AdamW $\varepsilon = 10^{-8}$, adaptive scaling amplifies these tiny **softmax residuals** into steady parameter drift across the LM Head, embeddings, and norms. M4 places **$\varepsilon$ above the residual gradient scale and below the true learning-signal scale**, suppressing noise when $\sqrt{\hat{v}_k} \ll \varepsilon$ while preserving adaptive steps when $\sqrt{\hat{v}_k} \gg \varepsilon$.

Separately, in **FP4 RL**, small updates to FP32 master weights can round to zero when synced back to FP4, stalling early training. Two domain-selective mitigations are used: initializing directly from high-precision SFT master weights, or applying **stochastic rounding** during FP4 synchronization.

#### 2) Joint Length + Turn-Count Quantile Penalty with Rank Preservation

Using an effort-decayed coefficient $k(b) = k_0 \exp(-(b - b_{\min})/\tau)$ on reasoning length alone produced an unintended shortcut: **the model cut each turn short and made up for it with more tool-call turns**, fragmenting trajectories.

M4 therefore penalizes **both total reasoning tokens $\ell_{b,j}$ and turn count $n_{b,j}$**, subtracting group lower quantiles $q_{x,b}^\ell, q_{x,b}^n$ so heavy-tailed trajectories do not all saturate at the cap $C_{\max}$:

$$
r_{b,j}^{\text{eff}} = -\min\!\left(C_{\max},\; k(b)\left(\frac{[\ell_{b,j} - q_{x,b}^\ell]_+}{L_{\text{norm}}} + \gamma \frac{[n_{b,j} - q_{x,b}^n]_+}{N_{\text{norm}}}\right)\right)
$$

For binary task rewards, enforcing **$C_{\max} < 1$** guarantees that efficiency penalties never rank an incorrect short rollout above a correct long rollout:

$$
\min_{(b,j):\, R_{b,j}=1} \tilde{R}_{b,j} \;>\; \max_{(b',j'):\, R_{b',j'}=0} \tilde{R}_{b',j'}
$$

As shown in Figure 22, adding turn penalty makes **each turn more complete (longer per turn), drops total turns sharply, and cuts overall trajectory tokens by ~20%**, improving both pass rate and token cost across all five effort tiers on DeepSWE v1.1.

<div align="center">
  <img src="./images/16-m4-15-joint-penalty-pareto.png" alt="Ablation of length-only vs joint length and turn penalty" width="800">
  <p><em>Figure 22. Length-only penalty (blue) vs. joint length + turn penalty (orange): (a–d) higher training reward, far fewer turns, more complete single turns, and ~20% fewer total tokens; (e–f) Pareto dominance across all five effort tiers on mini-SWE-agent and OpenCode. Source: MiniMax-M4 Technical Report, Figure 16.</em></p>
</div>

Across long multi-stage runs (Figure 23), penalties are turned off early to maximize capability ceilings and introduced mid-to-late to control cost, while mixing harnesses prevents protocol overfitting.

<div align="center">
  <img src="./images/16-m4-25-rl-training-curves.png" alt="Multi-stage RL training curves across four representative benchmarks" width="800">
  <p><em>Figure 23. Multi-stage RL curves for DeepSWE v1.1, ProgramBench, AutomationBench, and OSWorld v2.1 (solid: score; dashed: output length). Output length stabilizes or drops after penalties turn on while scores keep climbing. Source: MiniMax-M4 Technical Report, Figure 17.</em></p>
</div>

### 5.3 Multi-Teacher On-Policy Distillation (MOPD, Scale-In)

After training 28 specialists, **MOPD (Multi-Teacher On-Policy Distillation)** consolidates them back into one general model. **The student rolls out trajectories on-policy; each domain's frozen expert runs only batched prefill (no sandbox, no full-vocab logits transfer) to compute the token-level log-probability gap:**

$$
\Delta_t^{(d)} = \log \pi_{E_d}(y_t \mid x, y_{<t}) - \log \pi_{\text{roll}}(y_t \mid x, y_{<t}), \qquad A_t^{(d)} = \operatorname{clip}\!\big(\Delta_t^{(d)},\, -c_A^-,\, c_A^+\big)
$$

This clipped advantage (unnormalized, uncentered, no outcome reward mixed in) plugs straight into the CISPO objective:

$$
\mathcal{L}_{\text{MOPD}}(\theta) = -\mathbb{E}_{x,\{y_i\}\sim\pi_{\text{roll}}}\!\left[\frac{1}{\sum_{i=1}^G |y_i|} \sum_{i=1}^G \sum_{t=1}^{|y_i|} \operatorname{sg}\!\Big(\min\big(r_{i,t}(\theta),\, c\big)\Big)\, A_{i,t}^{(d)}\, \log \pi_\theta(y_{i,t}\mid x, y_{i,<t})\right]
$$

```python
# Core MOPD training step (reuses the same RL infrastructure)
for batch_prompts, domain_ids in dataloader:
    # 1. Student rolls out on-policy (truncated to current_horizon in early stages)
    trajs, logp_roll = student_rollout(batch_prompts, max_horizon=current_horizon)

    # 2. Route to frozen domain expert; batched prefill only (no sandbox, no full logits)
    logp_expert = [
        expert_pool.score_prefill(expert_id=d, trajectory=traj)
        for traj, d in zip(trajs, domain_ids)
    ]

    # 3. Token-level log-probability gap with asymmetric clipping (no norm/centering)
    adv_distill = clamp(logp_expert - logp_roll, min=-c_neg, max=c_pos)

    # 4. Optimize with CISPO objective (Muon momentum beta=0.80)
    logp_theta = student_model.forward_logp(trajs)
    ratio = exp(logp_theta - logp_roll)
    loss = -(stop_grad(min(ratio, c_clip)) * adv_distill * logp_theta).sum() / total_tokens
    loss.backward()
    muon_adamw_step(muon_beta=0.80)
```

Two optimization insights make MOPD work cleanly at 2.74T scale:

#### 1) Lowering Muon Momentum $\beta$ from 0.95 to 0.80

The pre-training default $\beta = 0.95$ caused severe **early overshoot** in MOPD, plateauing at `-0.060` log-prob gap instead of `-0.048`. Decomposing the gradient as $g_s = \mu_s^{\text{signal}} + \mu_s^{\text{bias}} + \xi_s$: in distillation, many matrix directions carry little real task signal, so long smoothing windows ($\beta = 0.95$) average out zero-mean noise $\xi_s$ while exposing weak persistent biases $\mu_s^{\text{bias}}$ that orthogonalization amplifies into **coherent parameter drift**. Theoretical prediction gives a 100-step noise-displacement ratio of `0.466×` when dropping $\beta$ from 0.95 to 0.80, matching the `0.464×` measured across all 64 MoE routers.

Because Muon's Nesterov update is $u_s = (1-\beta^2) g_s + \beta^2 m_{s-1}$, at $\beta = 0.80$ the current step already holds **36% linear weight and 74% variance energy**, eliminating overshoot without needing $\beta = 0.50$ (Figure 24).

<div align="center">
  <img src="./images/16-m4-16-muon-beta-mopd.png" alt="MOPD mean expert-student log-probability gap under different Muon beta values" width="660">
  <p><em>Figure 24. Mean expert–student log-probability gap in MOPD across Muon momentum β values: β=0.95 overshoots and plateaus poorly, β=0.80 recovers rapidly to the optimum, and β=0.50 offers no extra gain. Source: MiniMax-M4 Technical Report, Figure 18.</em></p>
</div>

#### 2) Staged Horizon Expansion: >2.5× Compute Savings

Distilling full long-horizon trajectories from step zero causes **OOD (Out-of-Distribution) context drift**: tiny early student errors snowball in the second half of a trajectory, pushing states outside the expert's distribution where expert log-probs become systematically biased and dilute clean prefix gradients.

By distilling **short prefixes first** and expanding the horizon only after convergence (Figure 25), **prefix training closes >80% of the gap using just 10%–15% of the full-horizon GPU-hours, and staged expansion matches or beats single-domain experts at ~40% total budget** — whereas full-horizon training spends **>2.5×** the compute and still trails on DeepSWE v1.1 and ProgramBench.

<div align="center">
  <img src="./images/16-m4-17-staged-horizon-mopd.png" alt="Staged Horizon Expansion vs full-horizon MOPD GPU-hours efficiency" width="800">
  <p><em>Figure 25. Compute efficiency of Staged Horizon Expansion vs. full-horizon MOPD on three benchmarks: staged expansion reaches or exceeds experts in ~40% of the budget, while full-horizon training lags even after 2.5×+ compute. Source: MiniMax-M4 Technical Report, Figure 19.</em></p>
</div>

### 5.4 Forge and AFlow: Post-Training Infrastructure at 2.74T

Running million-token multi-turn rollouts, 40+ expert scorers, and dozens of black-box agent harnesses simultaneously exceeds traditional synchronous RL stacks. MiniMax built **Forge** paired with the non-intrusive agent layer **AFlow** (Figure 26).

<div align="center">
  <img src="./images/16-m4-18-forge-architecture.png" alt="Overall architecture of Forge post-training infrastructure" width="820">
  <p><em>Figure 26. Overall Forge architecture: shared colocated compute pool (EPD disaggregation, in-place P/D hot-switching, Fast MegaEngine straggler lane), time-multiplexed OPD expert pool, Checkpoint Service memory plane, and non-intrusive AFlow layer. Source: MiniMax-M4 Technical Report, Figure 20.</em></p>
</div>

Five core engineering mechanisms stand out:

#### 1) Predictive Rollout Scheduling and 5–10s In-Place P/D Hot-Switching

Unlike open-world serving, **RL rollout is a closed-loop, observable system**: concurrency limits, active turns, running tools (`pytest`, `grep`), and context lengths are all known. AFlow maintains a **Global Session Table** and a **Unified Trajectory Predictor** reporting every **5 seconds** when tools will return and how many tokens/turns remain. Forge's RL Scheduler pre-triggers **5–10 s in-place P/D hot-switches** (re-mapping physical memory inside pre-captured virtual address spaces while preserving in-flight prefixes) and routes the longest Top-$K$ stragglers early to low-latency **Fast MegaEngine** nodes (Figure 27).

Measured gains: **+51% and +13% effective rollout throughput** over fixed P/D splits and reactive switching respectively, and **−37% P90 / −68% P99 off-policy staleness** via semi-async straggler draining.

<div align="center">
  <img src="./images/16-m4-19-predictive-scheduling.png" alt="Predictive rollout scheduling with AFlow and Forge RL Scheduler" width="800">
  <p><em>Figure 27. Predictive rollout scheduling between AFlow and Forge RL Scheduler: forecasting tool-return waves and remaining generation length drives proactive P/D hot-switching and early Top-K straggler routing. Source: MiniMax-M4 Technical Report, Figure 22.</em></p>
</div>

#### 2) Checkpoint Service and 1%–10% Delta-Based Expert Hot-Switching

Loading 40+ 2.74T experts from a shared filesystem incurs >100 s stalls. **Checkpoint Service** stages weights in a distributed **DRAM**/SSD pool and pulls shards over RDMA in **<10 seconds**.

Further, **Delta-Based Expert Hot-Switching** stores only compressed weight deltas relative to the shared base model (**1%–10%** of full checkpoint size), decompressing on chip. Normal mode switches to the longest waiting queue; when **Windowed FIFO** hits head-of-line blocking, preemptive switching prioritizes the blocking expert immediately (Figure 28).

<div align="center">
  <img src="./images/16-m4-26-expert-hot-switching.png" alt="MOPD delta-based expert hot-switching normal vs blocking mode" width="800">
  <p><em>Figure 28. MOPD delta-based expert hot-switching: (a) max-queue scheduling in normal mode; (b) preemptive switching under Windowed FIFO head-of-line blocking. Source: MiniMax-M4 Technical Report, Figure 24.</em></p>
</div>

#### 3) Four Bidirectional Rollout–Training Co-Optimizations

1. **Tree-MSA (prefix-sharing trees + primary-path-first packing)**: Merges multi-turn calls from the same trajectory along MSA2 block boundaries into a prefix tree, enforcing tree masks in both Main and Index branches to remain **mathematically identical** to independent samples while eliminating prefix recomputation. **Primary-path-first packing** (Figure 29b) keeps the longest spine intact in row 1 to minimize deep prefix duplication across rows.

<div align="center">
  <img src="./images/16-m4-20-tree-msa-packing.png" alt="Tree-MSA prefix-tree attention and primary-path-first packing" width="800">
  <p><em>Figure 29. Tree-MSA: (a) merging multi-turn calls into a prefix tree with tree attention; (b) primary-path-first packing reduces cross-row deep prefix duplication compared with insertion-order packing. Source: MiniMax-M4 Technical Report, Figure 25.</em></p>
</div>

2. **Rollout-driven bidirectional EPLB (Expert Parallelism Load Balancing)**: Because training consumes the exact batch just rolled out, rollout records real per-token routing stats to drive (a) cross-node **expert shuffle** before training, (b) intra-node **ephemeral-buffer expert duplication** during training (zero extra persistent memory), and (c) static replica placement for the next rollout step (Figure 30). Gains vs. no-EPLB: **+15% training efficiency, +18% decode throughput, +6% small-EP prefill throughput**.

<div align="center">
  <img src="./images/16-m4-21-rollout-eplb.png" alt="Rollout-driven bidirectional EPLB for training and inference" width="800">
  <p><em>Figure 30. Rollout-driven bidirectional EPLB: real routing counts from rollout n−1 drive training cross-node shuffle, ephemeral intra-node duplication, and static replica placement for rollout n. Source: MiniMax-M4 Technical Report, Figure 26.</em></p>
</div>

3. **Online DSpark co-training with RAR (Rollout Anchor Replay)**: A frozen draft model's **EAL (Expected Acceptance Length)** drops from 4.42 to 4.23 within 50 RL steps. Strikingly, **uniform online co-training performs no better than frozen** (Figure 31) because drafts fail mainly at **high-entropy anchor tokens** where the target rejects them. **RAR** logs and samples those actual anchor positions directly, holding EAL steady at **4.4–4.6**.

<div align="center">
  <img src="./images/16-m4-22-dspark-rar.png" alt="DSpark expected acceptance length with Rollout Anchor Replay" width="680">
  <p><em>Figure 31. DSpark Expected Acceptance Length (EAL) during coding RL: frozen drafts and uniform co-training both decay steadily, while RAR holds EAL at 4.4–4.6. Source: MiniMax-M4 Technical Report, Figure 27.</em></p>
</div>

4. **Shared Vision Encoder (EPD disaggregation)**: Under **EPD (Encode–Prefill–Decode)** disaggregation with a frozen ViT and bit-exact preprocessing, visual embeddings computed once during rollout are cached globally and reused by Prefill and Trainer, lifting multimodal RL end-to-end throughput by **+4.6%**.

#### 4) Tiered Online Fault Tolerance and Non-Intrusive AFlow Execution

- **~7-second in-place restart**: Async per-step snapshots cap lost progress at 1 step; a local daemon retains HBM weight handles by reference so a crashed inference process reclaims them in **~7 seconds** without losing sandboxes or prefixes. Confirmed hardware failures hot-swap from a Standby Pool.
- **Zero-modification external harness integration**: A unified OpenAI/Anthropic-compatible **API** gateway intercepts calls from Claude Code, Codex, and OpenCode, recording tokens, behavior logprobs, and classifying main vs. compression/auxiliary calls for selective gradient masking.

---

## 6. Benchmarks and Real-World Validation

### 6.1 Head-to-Head Across 30 Standard Benchmarks

Under default sampling (`temperature=1.0`, `top-p=0.95`, `Max` reasoning effort), MiniMax-M4 ranks **first among open-weight models on 27 of 30 benchmarks**. The table below summarizes key metrics from Table 2 of the report (**bold** = overall best; <u>underlined</u> = open-weight best):

| Domain / Benchmark | **MiniMax-M4** (Open) | Kimi K3.1 Pro (Open) | DeepSeek-V4.1-Flash (Open) | GLM-5.3 (Open) | Claude Fable 5.2 (Closed) | Claude Opus 5.5 (Closed) | GPT-6.2 Sol (Closed) | Gemini 4 Neon (Closed) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Agentic Coding** | | | | | | | | |
| FrontierCode-AA 2.0 | <u>33.0</u> | 25.5 | 28.2 | 21.6 | **48.8** | 46.9 | 44.4 | 44.4 |
| Terminal Bench 4.1 | 56.6 | **<u>68.2</u>** | 32.3 | 40.9 | 61.6 | 59.1 | 60.1 | 65.2 |
| SWE-Marathon v1.2 | <u>44.0</u> | 39.2 | 29.2 | 32.9 | **73.3** | 72.5 | 69.2 | 58.3 |
| ProgramBench | <u>40.0</u> | 31.5 | 29.1 | 19.0 | 63.5 | **65.0** | — | — |
| Code Arena (WebDev) | <u>1725.0</u> | 1682.0 | 1661.0 | 1623.0 | **1819.0** | 1818.0 | 1752.0 | 1759.0 |
| DesignArena (HTML) | <u>1440.0</u> | 1402.0 | 1361.0 | 1335.0 | 1460.0 | 1445.0 | **1466.0** | 1437.0 |
| **Research & Systems** | | | | | | | | |
| FrontierCS 2 (FCI) | <u>46.6</u> | 32.0 | 26.1 | 34.0 | — | 53.0 | 52.5 | **56.3** |
| Terminal Bench Science | <u>42.9</u> | 38.1 | 12.9 | 8.1 | **74.6** | 58.7 | 68.0 | 70.5 |
| Posttrain Bench v1.2 | <u>38.2</u> | 36.5 | 30.5 | 34.5 | **44.6** | 43.8 | — | 40.6 |
| RSI-Infra Bench | <u>22.5</u> | 10.0 | 14.2 | 13.8 | — | 40.0 | 22.2 | **43.2** |
| **General Agent** | | | | | | | | |
| Agent Arena | <u>1194.0</u> | 1146.0 | 1104.0 | 1098.0 | **1433.0** | 1350.0 | 1217.0 | 1313.0 |
| OSWorld v2.1 | <u>80.0</u> | 79.6 | 69.3 | — | **89.3** | 81.8 | — | — |
| **Chip Engineering** | | | | | | | | |
| Analog Design Bench | <u>88.7</u> | 88.0 | 77.3 | 32.7 | 96.0 | 97.3 | **100.0** | 98.7 |
| Razavi-Bench | <u>94.3</u> | 84.8 | 77.3 | — | 95.8 | **97.7** | 92.7 | 97.5 |
| **Finance & Business** | | | | | | | | |
| Finance Agent v2 | <u>66.7</u> | 61.5 | 62.9 | 65.0 | **69.5** | 67.9 | 58.9 | 68.6 |
| Frontier Finance | <u>64.1</u> | 56.8 | 57.4 | — | — | 57.2 | 47.0 | **66.6** |
| YC-Bench (Net Worth, USD) | <u>2.9M</u> | 2.4M | 1.7M | 1.6M | **3.5M** | 2.9M | 1.4M | 3.4M |

Three clear takeaways emerge:
- **Open-weight leadership**: M4 leads strongly on ProgramBench (+8.5 over runner-up open model), FrontierCS 2 (+12.6), RSI-Infra Bench (+8.3), and all 7 finance benchmarks, approaching or matching closed-source peers on **HTML** design, OSWorld v2.1, Razavi-Bench, Frontier Finance, and YC-Bench.
- **Remaining gaps**: Trails Kimi K3.1 Pro on Terminal Bench 4.1 (56.6 vs. 68.2), and lags top proprietary models on very long-horizon software engineering (e.g., SWE-Marathon v1.2: 44.0 vs. Claude Fable 5.2's 73.3; internal Code++: 50.3 vs. Claude Opus 5.5's 86.5).
- **Monotonic five-tier effort scaling**: Moving from `low` to `max` (Figure 32) monotonically increases both score and tokens: Code++ **+18.3** (1.5× tokens), OSWorld v2.1 **+10.6** (1.9× tokens), Frontier Finance **+7.4** (5.7× tokens).

<div align="center">
  <img src="./images/16-m4-23-effort-scaling.png" alt="Monotonic score and token scaling across five reasoning effort levels" width="800">
  <p><em>Figure 32. Performance and token length across five effort tiers (low to max) on Code++, OSWorld v2.1, and Frontier Finance. Source: MiniMax-M4 Technical Report, Figure 28.</em></p>
</div>

### 6.2 Real-World Engineering Case Studies

Section 6.6 validates M4 across five grounded, open-ended tasks:

1. **Code-as-interface 3D, games, and video**: Built an engineering-accurate stone arch and interactive 200-hook Jacquard loom in Blender; a container-port **FPS (First-Person Shooter)** *Grey Tide* matching standard 20/40-ft dimensions; and a Mont Blanc ski simulator from IGN LiDAR + Copernicus elevation data with **0.30 m median absolute elevation error** across 2,002 waypoints (Figure 33E); plus a 75 s seven-style Marina Bay flythrough from OpenStreetMap data.

<div align="center">
  <img src="./images/16-m4-24-realworld-game-ski.png" alt="Grey Tide port FPS and Mont Blanc ski simulator elevation verification" width="780">
  <p><em>Figure 33. Code-driven real-world grounding: (A–B) container-port FPS; (C–D) Mont Blanc ski simulator built from survey data; (E) exported elevation across 2,002 waypoints vs. IGN LiDAR ground truth (0.30 m median error). Source: MiniMax-M4 Technical Report, Figure 30.</em></p>
</div>

2. **Automated cryptanalysis and formal disproofs** (internal cybersecurity checkpoint; non-deployed/reduced-round/competition targets, responsibly disclosed at [MiniMax-AI/Research](https://github.com/MiniMax-AI/Research)): Forged CAESAR winner COLM0 in 2 encryption queries; extracted full private keys for all 6 SBCVOLE parameter sets in 0.06 s; pushed NSA ARADI key recovery from 5 to 8 rounds; shrank LOCKER's linear system from **42 PB to 58 MB** (breaking all 9 sets in 2 s); solved 94 Track-2 TII McEliece instances (55 previously unbroken, **6,180×–43,400×** faster); and formally disproved two open Tokareva bent-function conjectures in Lean 4.
3. **Production open-source vulnerability auditing**: Across 556 manually verified vulnerabilities (358 previously undisclosed) in 10 real repos (`rdesktop`, `proftpd`, `net-snmp`, `httpd`, `7zip`, `grafana`, `roundcubemail`, `django`, `rails`, `spring-ai`), M4 achieved **48.2% Pass@1** ($F_2 = 52.4\%$) and **70.9% Pass@3** inside standard Claude Code with minimal prompts.
4. **Institutional finance (Finance-Last-Exam)**: Turned a noisy 116-file, 7,877-page data room into a zero-error 3-statement **LBO (Leveraged Buyout)** model (**3,846 live formulas, 957 cross-sheet links**) in 2 hours; processed 621K commercial auto-insurance rows into a 25-sheet, 20,815-formula actuarial pack within **0.05%** earned-premium reconciliation error.
5. **Commercial EDA chip design and FPGA deployment**:
   - Analog: Migrated 200 open-source analog topologies to verified schematics via Empyrean PyAether + ALPS.
   - Digital: Starting **from the MSA paper and hardware spec**, M4 authored **RTL (Register-Transfer Level)** and testbenches, drove 7 Empyrean commercial **EDA (Electronic Design Automation)** tools (including **DRC/LVS**), and reached million-gate physical implementation on **ASAP7 7nm PDK**.
   - Silicon verification: Closed timing at **100 MHz** on **AMD Alveo V80** and **VeriTiger-QV19P** **FPGAs**, passing **49.2M bit-exact test vectors** at **136 μs** per 32K sparse attention layer, and co-ran the 33.1B MiniMax-H3 audio-video model (FPGA sparse attention + GPU backbone) to generate a synchronized 960×544, 5.17 s clip.

---

## 7. Limitations, Transferable Takeaways, and Further Reading

Section 7 candidly enumerates four limitations:

1. **Base scale and data attribution gaps**: Pre-training/mid-training scale and domain coverage still have room to grow, and fine-grained causal ablation of individual data-cleaning steps remains incomplete.
2. **Deep coding gap, effort calibration, and artifact consistency**: Still trails top proprietary models on deep software engineering; occasionally mismatches effort to task difficulty or reports constraints satisfied when small artifact details were missed.
3. **Benchmark scores vs. smooth everyday desktop UX**: Multi-turn screenshot perception adds latency compared with human interaction, and desktop agents still contend for mouse/keyboard focus on OSes like Windows.
4. **Multi-teacher merge trade-offs and physical generation limits**: Experts can conflict in behavior and verbosity during MOPD, so the merged model does not always retain every specialist's peak score and token efficiency; code-driven 3D/video still lags production quality on organic motion and complex multi-body physics.

### Four Transferable Takeaways

Even without a 2.74T model or thousands of accelerators, four ideas transfer directly to smaller projects:

- **Avoid theoretically invertible but numerically fragile low-precision ops**: Dropping VO-RoPE inverse rotation in favor of rotary-free 192-dim Values eliminated BF16/FP8 outlier rounding errors cleanly.
- **Derive model hyperparameters from hardware granularity**: $B_k=16$ aligns to 4 KiB SSD pages, $G=128$ lifts Roofline arithmetic intensity, and $d_h=256$ amortizes SFU exponentials.
- **Try split-track RL + staged-horizon distillation**: Even with 3–5 domains, separate RL tracks avoid interference, while joint length+turn quantile penalties and prefix-first distillation save substantial compute.
- **Share state across pipeline stages**: Whether optimizing upstream kernel energy for downstream clock headroom, predictive P/D switching from RL session tables, or rollout-driven bidirectional EPLB, cross-stage state sharing often beats isolated micro-tuning.

### References and Further Reading

- **Primary paper & official resources**:
  - MiniMax (2026). [*MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*](https://arxiv.org/abs/2612.11484) (arXiv:2612.11484 / [HTML](https://arxiv.org/html/2612.11484v1))
  - Official GitHub repo & PDF: [MiniMax-AI/MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4) / [MiniMax_M4_Technical_Report.pdf](https://raw.githubusercontent.com/MiniMax-AI/MiniMax-M4/main/docs/MiniMax_M4_Technical_Report.pdf)
  - Official blog: [MiniMax M4: The Intelligence Frontier Under Compute Constraints](https://www.minimax.io/blog/m4)
  - Security & research verification repo: [MiniMax-AI/Research](https://github.com/MiniMax-AI/Research)
- **Related *Diy-LLM* chapters**:
  - [Chapter 4: Architecture and Training Details](../chapter4/chapter4_Architecture_and_Training_Details.md)
  - [Chapter 5: Mixture of Experts](../chapter5/chapter5_Mixture_of_Experts.md)
  - [Chapter 6: GPUs and Optimization](../chapter6/chapter6_GPU_and_Optimization.md)
  - [Chapter 8: Distributed Training](../chapter8/chapter8_Distributed_Training.md)
  - [Chapter 10: Inference](../chapter10/chapter10_Inference.md)
  - [Chapter 14: Reinforcement Learning with Verifiable Rewards](../chapter14/chapter14_RLVR.md)
- **Related frontier papers**:
  - Lai et al. (2026a): [*MiniMax Sparse Attention*](https://arxiv.org/abs/2606.13392) (repo: [MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA))
  - DeepSeek-AI (2026a): *DeepSeek-V4 Technical Report* (CSA/HCA sparse attention and VO-RoPE)
  - Jordan et al. (2024) / Amsel et al. (2026): *Muon* and *The Polar Express*
  - Agarwal et al. (2024): *On-Policy Distillation of Language Models* (ICLR 2024)
  - Zadouri et al. (2026): *FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*
  - Tao & Huang (2025): *MagiAttention* / Zhao et al. (2025): *DeepEP*
