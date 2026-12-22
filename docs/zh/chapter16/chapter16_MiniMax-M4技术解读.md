# 第 16 章 MiniMax-M4 深度解读：在算力约束下扩展模型智能

> 本文基于技术报告 [*MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*](https://arxiv.org/abs/2612.11484)（MiniMax，2026；官方仓库 [MiniMax-AI/MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4) / [技术报告 PDF](https://raw.githubusercontent.com/MiniMax-AI/MiniMax-M4/main/docs/MiniMax_M4_Technical_Report.pdf) / [官方博客](https://www.minimax.io/blog/m4)）撰写，结合《Diy-LLM》前序章节的架构、混合专家模型、推理优化与强化学习内容，系统拆解这篇 78 页报告背后的算法设计与系统工程实践。

读完 MiniMax-M4 这份 78 页的技术报告，给我留下最深刻印象的并不是 2.74T（2.74 万亿）这个参数规模，而是一个非常现实的工程约束：**顶尖算力并非无限，不同芯片的高带宽显存容量普遍吃紧，而长程智能体（Agent）的上下文又在持续拉长。在这些物理边界下，如何通过模型架构、底层系统与后训练算法的协同设计，把每一单位算力转化为更高的模型智能？**

先看一组直接体现这种协同设计价值的实测数据。MiniMax-M4 是一个开源权重、原生多模态的 **MoE（Mixture-of-Experts，混合专家）** 大模型，总参数量 **2.74T**，但在处理每个词元（token）时仅唤醒一小部分专家子网络，实际激活参数量只有 **66B（660 亿）**，并支持最高 **1M（100 万）token** 的上下文窗口。

当团队把 M4 部署在国产 AI 加速芯片 **华为昇腾 Ascend 950DT** 上，并与运行在英伟达旗舰 AI 算力芯片 **NVIDIA GB200 / GB300**上的同期开源模型对比时，两组硬件的纸面规格差距相当悬殊。相比 NVIDIA GB300，昇腾 950DT 的 **HBM（High Bandwidth Memory，高带宽显存）** 容量只有一半（144 GB 对比 288 GB，容量决定单卡能装多少权重与上下文），HBM 带宽只有一半（4 TB/s 对比 8 TB/s，带宽决定每步读取权重和缓存的速度），**FP8（8 比特浮点数）** 峰值算力仅为 0.20×（1 PF 对比 5 PF，PF 即 PFLOPS，每秒千万亿次浮点运算），**FP4（4 比特浮点数）** 峰值算力更是只有 0.13×（2 PF 对比 15 PF）。

但在实际推理服务中，2.74T 的 M4 在昇腾 950DT 上达到了 **1,589 tokens/s/chip** 的单芯片总吞吐量，以及 **100 tokens/s/user** 的单用户输出速度。这里的两个推理指标含义很直观：
- **`tokens/s/chip`（单芯片吞吐量）**：`chip` 指**单颗 AI 加速芯片**（即单张芯片/单卡）。在同时服务几十上百个并发用户请求时，单颗芯片每秒总共能生成 1,589 个 token，它直接决定部署成本。
- **`tokens/s/user`（单用户生成速度）**：单个用户端实际感受到的实时吐字速度，每秒 100 个 token 已经远超人类阅读速度，它决定交互体验。

在纸面硬件参数落后数倍的前提下，M4 在昇腾 950DT 上的推理效率反而追平甚至超过了跑在 NVIDIA GB300 上的不少参数更小的开源模型（例如 1.6T 的 DeepSeek-V4-Pro、0.75T 的 GLM-5.3），也全面超过了 NVIDIA GB200 上的同期基线。

<div align="center">
  <img src="./images/16-m4-01-overview-perf-serving.png" alt="MiniMax-M4 核心 Agentic 评测成绩与 Ascend 950DT 推理效率对比" width="820">
  <p><em>图 1. MiniMax-M4 在六项核心智能体基准上的表现（左），以及在华为昇腾 Ascend 950DT 上与英伟达 GB200/GB300 同期开源模型的推理效率对比（右）。来源：MiniMax-M4 Technical Report, Figure 1。</em></p>
</div>

这一结果并非来自单一技巧，而是把模型结构、GPU/加速卡算子、显存与硬盘存储、集群调度和强化学习算法当作一个整体来设计。下文按“核心矛盾 → 架构设计 → 训练与推理基础设施 → 预训练与中期训练 → 后训练范式 → 评测与真实案例 → 局限与启发”七个部分展开拆解。对于刚接触大模型基础设施（LLM Infra）和强化学习算法的读者，每一节在引入底层公式前都会先补充直觉和前置概念。

---

## 1. 本章学习目标与核心结论

### 1.1 长程智能体时代的两堵物理墙

为什么过去的模型设计放到今天的长程智能体场景里会越来越吃力？论文在引言里点出了两个相互放大的瓶颈：

1. **HBM 显存容量墙**：大模型推理时，芯片上的 HBM 高带宽显存必须同时存放两类数据，分别是**模型权重**和所有活跃请求的 **KV Cache（Key-Value Cache，键值缓存）**。你可以把 KV Cache 理解为模型在对话过程中记在显存里的“上下文草稿纸”，用来避免每生成一个新词都重算前面所有历史词的注意力。在需要连续调用工具数十甚至上百轮的 Agent 任务中，每条请求的 KV Cache 会越滚越大；与此同时，2.74T 模型的权重本身已经占据大量显存，留给 KV Cache 的空间极其有限，导致单卡能同时处理的请求数（并发度）骤降。这不仅拉高线上服务成本，还直接拖慢强化学习阶段的数据采样（Rollout）速度。
2. **强化学习（RL，Reinforcement Learning）算力与干扰墙**：想让模型在编程、科研、金融、桌面操作、芯片设计等专业领域都达到前沿水平，需要海量的长程环境交互和 RL 训练。如果把几十种长度、工具协议和奖励形态差异巨大的任务混在一起同时训练，不同领域的优化方向会彼此拉扯，而且每次采样都耗时极长，集群利用率极低。

### 1.2 本章学习目标

围绕上述矛盾，本章将依次拆解七个核心问题：

1. **硬件感知的稀疏注意力**：为什么在长上下文里“少算一些 token”并不自动等于“跑得更快”？MiniMax Sparse Attention 2（MSA2）的头数比例、头维度、块大小和前瞻层数，分别是如何从芯片硬件特性反推出来的？
2. **低精度训练与优化器稳定**：为什么 M4 在 BF16/FP8 低精度下放弃了价值向量（Value）的逆旋转？Muon 优化器在浅层和深层为何会出现更新幅度不足，又是怎样通过定制 10 步迭代系数修复的？
3. **训练与推理基础设施**：如何把百万 token 的历史 KV Cache 卸载到 **SSD（Solid-State Drive，固态硬盘）** 而不拖慢推理延迟？当芯片算力跑满撞上**功耗墙（Power Wall）**时，为什么优化上游算子的能耗反而能让下游算子提速？
4. **原生多模态与模态分离路由**：图像和视频如何在同一套视觉框架下压缩并与文本统一建模？为什么视觉词元进入混合专家层容易制造热点，如何解决？
5. **从 24K 到 1M 的训练过渡**：如何从零开始用稀疏注意力完成预训练，再通过三阶段中期训练平滑过渡到百万上下文与五档可控推理强度？
6. **“先横向展开、再纵向收敛”的后训练范式**：如何全自动构造防作弊的 RL 任务？为什么先并行训练 28 个领域专家，再用多教师在策略蒸馏合并为一个模型？
7. **3T 级后训练底座工程**：当 2.74T 模型遇上百万上下文、40 多个专家打分模型和几十种外部 Agent 工具框架时，预测式调度、增量权重热切换与前缀树训练是如何提升集群利用率的？

### 1.3 全文核心结论速览

在正式开始之前，我想先帮助读者建立一个全局视角，将 M4 的技术方案总结为以下五点：

- **显存墙解法**：通过共享键值的细粒度稀疏注意力（MSA2）把单 token 的 KV 缓存体积缩减为初代 MSA 的 1/4，并结合“提前 2 层选块”与 4 KiB 硬盘页对齐的异步 SSD 缓存系统（MFlashKV），在不影响解码延迟的前提下突破 HBM 容量上限。
- **算力与功耗墙解法**：训练端通过稀疏上下文并行、异步热专家复制和三层视觉负载均衡消除多卡同步等待；推理端在追求高吞吐时分离注意力与前馈网络并引入功耗感知编程，在追求极致低延迟时用持久化合并核与专卡索引压缩单请求延迟。
- **后训练方法论**：采用 **Scale-out-then-Scale-in（先展开再收敛）** 策略，先并行训练 28 个领域专家推高各垂直领域上限，再用多教师在策略蒸馏合成为单一通用模型。整个中期训练和 RL 后训练分别只消耗了预训练算力的 **20%** 和 **21%**，全程无损失尖峰（loss spike），且能力随算力投入持续上升、尚未饱和。
- **决定成败的底层细节**：真正支撑 3T 级模型稳定训练的，是一批容易被忽略的数学与系统细节，包括用 AdamW 的稳定常数 $\varepsilon$ 抑制输出层残差漂移、联合惩罚思考长度与交互轮次、蒸馏阶段下调 Muon 动量系数，以及先蒸馏前缀再逐步拉长视野。
- **客观定位**：M4 在 30 项标准评测中的 27 项取得开源第一，并在真实商业芯片设计工具链中完成了稀疏注意力硬件加速器的设计与实地验证；但报告也诚实指出，其在深度软件工程上与顶级闭源模型仍有差距，日常桌面代理交互速度和多教师合并折损仍有待改进。

<div align="center">
  <img src="./images/16-m4-02-rl-scaling-overview.png" alt="MiniMax-M4 后训练 Scale-out-then-Scale-in 全景与 RL 扩展曲线" width="820">
  <p><em>图 2. MiniMax-M4 的模型–系统–硬件协同底座，以及“先展开 28 个领域专家、再蒸馏合并、持续扩展 RL 算力”的后训练全景。来源：MiniMax-M4 Technical Report, Figure 2。</em></p>
</div>

---

## 2. 面向硬件约束的模型架构：MSA2、原生多模态与 Muon

在进入具体模块前，先用一张配置表给出 MiniMax-M4 的核心参数规格（数据源自报告 Section 2 与 Section 4.2）：

| 架构维度 | MiniMax-M4 规格 | 核心设计考量 |
| :--- | :--- | :--- |
| 总参数 / 激活参数 | 2.74T / 66B（激活率约 2.4%） | 高稀疏度混合专家结构，控制单 token 计算与访存 |
| 层数与隐藏维度 | 68 层（前 4 层稠密 + 后 64 层 MoE），隐藏维度 $d_{\text{model}}=7168$ | 前 4 层稠密层稳定底层特征，后续层以高稀疏扩展容量 |
| 注意力机制 | 全 68 层统一采用 **MSA2**（前 2 层不启用前瞻索引） | 替代早期混合线性注意力方案，全层支持高效长上下文 |
| 注意力主分支 | **MQA（Multi-Query Attention，多查询注意力）**：查询头 $H_q=128$，键值头 $H_{kv}=1$，头维度 $d_h=256$；Key 256 维，Value 192 维 | 128 个查询头共享 1 份 KV 向量，Value 免逆旋转，大幅提升计算强度 |
| 稀疏块选择 | 块大小 $B_k=16$，每个查询选 $k=128$ 块（恒定 2,048 tokens） | 粒度较初代 MSA 细 8 倍；单块 FP8 KV 恰好等于 4 KiB SSD 页大小 |
| 索引分支 | 索引查询头 $H_I=16$，索引键头 $H_{IK}=1$，维度 $d_I=128$（前 64 维加位置编码）；4× 键压缩；前瞻距离 $m=2$ | 推理打分无指数运算；提前 2 层选块用于掩盖通信和 SSD 读盘 |
| MoE 前馈层 | 384 个路由专家（Top-4 激活）+ 1 个共享专家，每专家中间维度 $d_{\text{ff}}=5120$ | 文本与视觉采用分离的负载均衡路由策略 |
| 视觉编码器 | MiniMax **ViT（Vision Transformer，视觉 Transformer）**（ViT-H 规格，32 层，约 6.31 亿参数，3D RoPE）+ 两阶段 **MLP（Multi-Layer Perceptron，多层感知机）** 投影 | 动态分辨率对齐 28 像素；图像压缩 4×、视频帧对压缩 8× |
| 量化感知训练（QAT） | 路由专家用 1D 块缩放 FP4；注意力与共享专家用 FP8；索引 Q/K 用 FP4 | 从 1M 中期训练贯穿 SFT 与 RL，消除训练与部署的精度差异 |
| 草稿模型（Draft Model） | 预训练用单层 **MTP（Multi-Token Prediction，多词元预测）**，1M 及后训练换为 5 层稠密 **DSpark** | 梯度不回传主模型，只用于推理和 RL 采样时的投机解码加速 |

<div align="center">
  <img src="./images/16-m4-03-m4-architecture.png" alt="MiniMax-M4 整体架构" width="780">
  <p><em>图 3. MiniMax-M4 整体架构。文本嵌入与 MiniMax ViT 视觉特征进入堆叠的 MSA2 与 MoE 层；从第 2 层开始，主分支对当前隐藏态 x<sub>n</sub> 执行稀疏注意力，前瞻索引分支读取第 n−2 层注意力后的残差流 x'<sub>n−2</sub>；MoE 对文本和视觉采用分离路由策略。来源：MiniMax-M4 Technical Report, Figure 3。</em></p>
</div>

### 2.1 从混合注意力到 MSA2：长上下文注意力的硬件协同演进

> **背景知识补充：MHA、MQA 与稀疏注意力**
> 在标准 **MHA（Multi-Head Attention，多头注意力）** 中，每个查询头（Query Head）都配有一对专属的键头（Key Head）和值头（Value Head），上下文拉长后 KV Cache 占用巨大。**MQA（Multi-Query Attention，多查询注意力）** 让所有查询头共享同一份 Key 和 Value，显存直接缩小为原来的 $1/H_q$。
> 但仅仅缩小单个 token 的 KV 体积还不够，因为处理 100 万长度的上下文时，每个新 token 如果还要和前面 100 万个历史 token 逐一算点积，计算量仍是 $O(N^2)$。**稀疏注意力（Sparse Attention）** 的核心想法是：先用一个极轻量的打分器从 100 万个历史 token 中挑出最相关的几千个，再只对这几千个 token 做精确注意力计算。

如果读者还记得本书[第 10 章](../chapter10/chapter10_推理.md)和[第 4 章](../chapter4/chapter4_第四章语言模型架构和训练的技术细节.md)，当时梳理了长上下文注意力的两条代表路线：一条是 MiniMax-01 等早期模型采用的“线性注意力 + 标准注意力交替混合”，另一条是 DeepSeek 系列演进出的 **MLA（Multi-Head Latent Attention，多头潜在注意力）** 与 **DSA/CSA（DeepSeek Sparse Attention / Compressed Sparse Attention，稀疏/压缩稀疏注意力）**。先通过前序章节的两张架构图回顾这两条脉络，再看 M4 的 MSA2 做了哪些关键升级。

<div align="center">
  <img src="../chapter10/images/10-4-MINMAX混合注意力机制.png" alt="MiniMax 早期混合注意力机制参考" width="760">
  <p><em>图 4. 历史演进对照：MiniMax-01 时期采用的线性注意力（Lightning Attention）与标准 Softmax 注意力混合架构（引自本书第 10 章）。到 MiniMax-M4 时，团队改为全层统一的细粒度块稀疏注意力 MSA2。</em></p>
</div>

<div align="center">
  <img src="../chapter4/images/4-33-CSA的结构.png" alt="DeepSeek-V4 压缩稀疏注意力 CSA 结构参考" width="760">
  <p><em>图 5. 横向架构对照：DeepSeek-V4 的压缩稀疏注意力（CSA）结构（引自本书第 4 章）。M4 的 MSA2 同样采用了索引键压缩，但在价值向量的位置编码处理、块粒度选择和跨层前瞻上走出了另一条硬件协同路线。</em></p>
</div>

在 MiniMax-M4 之前，MiniMax 已经推出了初代稀疏注意力方案 **MSA（MiniMax Sparse Attention）**（原论文 [*MiniMax Sparse Attention*](https://arxiv.org/abs/2606.13392)，开源内核仓库 [MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA)）。如图 6 所示，初代 MSA 构建在 **GQA（Grouped-Query Attention，分组查询注意力）** 之上，采用双分支结构：左侧轻量的 **Index Branch（索引分支）** 把完整因果历史切分为固定长度的块（$B_k=128$），通过无指数运算的最大池化打分为每个 GQA 查询组独立选出 Top-$k$ 个相关块（$k=16$，总计 2,048 个 token）；右侧的 **Main Branch（主分支）** 则只在选出的块上执行精确的块稀疏注意力。这种设计已经能在 1M 上下文下把单 token 注意力计算量降低 28.4 倍。

<div align="center">
  <img src="./images/16-m4-ref-msa1-overview.png" alt="初代 MiniMax Sparse Attention (MSA) 架构总览图" width="800">
  <p><em>图 6. 初代 MSA（MiniMax Sparse Attention）双分支架构总览。索引分支（左）为每个 GQA 查询组独立选出 Top-k 个 KV 块，主分支仅在选中块上执行精确稀疏注意力。来源：Lai et al., MiniMax Sparse Attention (arXiv:2606.13392), Figure 1。</em></p>
</div>

到了 MiniMax-M4，全部 68 层进一步升级为 **MSA2（MiniMax Sparse Attention 2）**。它保留了初代 MSA“索引分支选块 + 主分支精确注意”的双分支结构，但为了同时突破 KV 显存占用、硬件算子计算强度和长上下文索引延迟这三道瓶颈，做了四项关键改进（图 7）。

<div align="center">
  <img src="./images/16-m4-ref-msa2-architecture.png" alt="MSA2 双分支与 2 层前瞻架构总览图" width="800">
  <p><em>图 7. MSA2（MiniMax Sparse Attention 2）架构总览。左侧展示 2 层前瞻机制（第 n 层索引分支读取第 n−2 层注意力后的残差流 X'<sub>n−2</sub>），中间为 Softmax 池化 4× 键压缩与最大池化块打分，右侧为基于 Shared-KV MQA 的精确块稀疏注意力。来源：<a href="https://github.com/MiniMax-AI/MSA">MiniMax-AI/MSA</a> (docs/msa2-architecture.png)。</em></p>
</div>

#### 改进一：Shared-KV MQA 与“无旋转 Value”（Rotary-Free Values）

以初代 MSA 论文的实验配置为例，它采用 GQA 设计，有 $H_q = 64$ 个查询头、$H_{kv} = 4$ 个键值头，头维度 $d_h = 128$，而且每个键值头需要**分别**保存 Key 和 Value 两份向量。因此，每个 token 在每一层要缓存：

$$
H_{kv} \times 2 \times d_h = 4 \times 2 \times 128 = 1{,}024\ \text{个标量}
$$

MSA2 主分支则改为高度集中的 MQA 设计，让 $H_q = 128$ 个查询头共享 **1 个**键值头（$H_{kv}=1$），头维度升至 $d_h = 256$。同时 Key 和 Value **不再分开存两份**，而是每个 token 在每一层只缓存**一份**共享向量 $c_j \in \mathbb{R}^{256}$：

$$
H_{kv} \times 1 \times d_h = 1 \times 1 \times 256 = 256\ \text{个标量}
$$

两相对比，$256 / 1{,}024 = 1/4$，单 token 的 KV 缓存显存直接缩减为初代 MSA 的 **1/4**。

但 Key 和 Value 共用同一个缓存向量会遇到一个棘手的位置编码问题。目前主流大模型使用 **RoPE（Rotary Position Embedding，旋转位置编码）**，它会把位置 $j$ 对应的旋转矩阵 $R_j$ 乘在 Key 的部分维度上（M4 中取前 $d_R=64$ 维）。在计算查询与键的点积相似度 $q_i^\top k_j$ 时，两个旋转矩阵相乘会自然化简为相对位置差 $(j-i)$；但 Value 携带的是词的语义内容，如果直接复用带绝对旋转角 $R_j$ 的 $k_j$ 充当 Value 并加权求和，不同位置词的语义向量朝向就会错乱，把绝对位置信息污染进注意力输出。

DeepSeek-V4（原论文 Section 2.3.3 *Partial Rotary Positional Embedding*）针对这个问题采用了 **VO-RoPE（Value-Output RoPE）** 策略，让 Value 直接复用旋转后的 $k_j$，等核心注意力加权求和输出 $o_i$ 后，再对输出中带旋转的 64 维乘一次位置为 $-i$ 的逆旋转矩阵 $R_{-i}$，在数学上把 $R_j$ 抵消回相对位置 $R_{j-i}$。

然而 MiniMax 团队在低精度训练与推理中发现了一个严重的数值缺陷：**正逆旋转的精确抵消只在无限精度算术下成立**。在 **BF16（Brain Floating Point 16，16 位脑浮点）** 或 FP8 精度下，两次旋转之间的中间表示需要经历存储和舍入；一旦某个旋转通道对里存在数值很大的离群通道（outlier channel），逆旋转就无法还原原始数值，留下不可逆的舍入误差。尤其是在自注意位置（$j=i$）附近，序列尾部 token 的 Value 梯度会产生显著的相对误差。

M4 的解决方案非常直接，既然那 64 维施加了位置旋转，**Value 就直接省略这 64 维**。把共享向量 $c_j$ 拆分为 64 维旋转子空间 $c_j^R$ 和 192 维非旋转子空间 $c_j^N$（两种方案的机制对照见图 8）：

$$
c_j = [c_j^R;\ c_j^N], \qquad k_j = [R_j c_j^R;\ c_j^N] \in \mathbb{R}^{256}, \qquad v_j = c_j^N \in \mathbb{R}^{192}
$$

Key 依然保留完整的 256 维，Value 只取天然不含位置旋转的后 192 维。这样完全省去了逆旋转操作与低精度舍入误差，同时没有增加一字节的 KV 显存占用。

<div align="center">
  <img src="./images/16-m4-ref-vorope-vs-rotaryfree.png" alt="DeepSeek-V4 VO-RoPE 与 MiniMax-M4 MSA2 无旋转 Value 原理对比示意图" width="840">
  <p><em>图 8. 共享 KV 下的位置编码处理对比：(a) DeepSeek-V4 的 VO-RoPE 在输出端乘逆旋转 R<sub>−i</sub> 抵消绝对位置，在 BF16/FP8 低精度下易受离群通道舍入误差影响；(b) MiniMax-M4 MSA2 直接将 Value 截断至 192 维非旋转子空间，彻底免去逆旋转。基于 DeepSeek-V4 (Sec 2.3.3) 与 MiniMax-M4 (Sec 2.1) 原理绘制。</em></p>
</div>

#### 改进二：解耦块大小与计算密度（$B_k=16, k=128$）

在初代 MSA 中，受限于 GPU 矩阵乘法的计算效率，块大小必须设得较大（$B_k=128$，选 $k=16$ 块，总预算 2,048 tokens）。但 128 个 token 捆绑在一起选择，检索分散在长文各处的细节时浪费明显。

在 MSA2 中，由于 Shared-KV MQA 已经把 128 个查询头堆叠到了矩阵乘的行维度，**硬件计算密度改由查询头数 $G=128$ 保障，不再依赖 KV 块长度 $B_k$**。因此 MSA2 把块大小缩小 8 倍到 **$B_k=16$、选 $k=128$ 块**（总注意力预算保持恒定的 2,048 tokens），检索精度显著提高。

至于为什么不进一步缩小到逐 token 选择（$B_k=1$），主要受两个硬件因素限制：
1. **Top-K 候选数量与索引位宽**：在 1M（$2^{20}$）上下文长度下，$B_k=1$ 意味着要对上百万个候选做排序；采用 $B_k=16$ 后，候选块数量恰好是 $2^{20}/16 = 65,536 = 2^{16}$，每个块编号刚好放进 16 比特无符号整数。
2. **存储页对齐**：$16\ \text{tokens} \times 256\ \text{dims} \times 1\ \text{Byte (FP8)} = 4,096\ \text{Bytes} = 4\ \text{KiB}$，与常见固态硬盘（SSD）的单个 4 KiB 物理页完全一致。这一点在 3.3 节的 SSD 卸载设计中起到关键作用。

选出块集合 $\mathcal{A}_i$ 后，主分支在选中 token 集合 $\mathcal{S}_i = \{j : j \le i,\ j \in \bigcup_{b \in \mathcal{A}_i} \mathcal{B}_b\}$ 上计算标准精确 softmax 注意力：

$$
o_{h,i} = \sum_{j \in \mathcal{S}_i} \operatorname{softmax}_{j \in \mathcal{S}_i}\!\left(\frac{\langle q_{h,i}, k_j \rangle}{\sqrt{d_h}}\right) v_j
$$

#### 改进三：4× 压缩的多头索引器（推理无指数运算）

因为 128 个主查询头共用同一组选中块 $\mathcal{A}_i$，为了覆盖不同查询头的检索需求，索引分支配置了 $H_I=16$ 个索引查询头和 1 个索引键头，头维度 $d_I=128$（前 64 维施加 RoPE）：

$$
[q^I_{1,i}; \dots; q^I_{H_I,i}] = \operatorname{RoPENorm}(W^{IQ} x_i^I), \qquad k_j^I = \operatorname{RoPENorm}(W^{IK} x_j^I)
$$

即便索引器参数量很小，1M 上下文的全序列打分复杂度依然随长度平方增长。MSA2 为此引入了键序列压缩，在文档边界内将每 4 个连续索引键组成一个窗口 $W$，由每层一个可学习向量 $\hat{q} \in \mathbb{R}^{d_I}$ 做加权池化，压缩成 1 个代表键：

$$
\bar{k}^I_W = \sum_{j \in W} w_j k_j^I, \qquad w_j = \frac{\exp(\hat{q}^\top k_j^I / \sqrt{d_I})}{\sum_{t \in W} \exp(\hat{q}^\top k_t^I / \sqrt{d_I})}
$$

这一压缩让**索引器的打分计算量和索引键缓存同步减少 4 倍**（每个 16-token 块只需存 4 个压缩索引键，而主分支仍访问未压缩的完整 KV）。候选块 $b$ 的最终得分取 16 个索引头和 4 个压缩窗口点积的最大值：

$$
\operatorname{score}(i, b) = \max_{h \le H_I}\ \max_{W \subseteq \mathcal{B}_b} \frac{\langle q^I_{h,i}, \bar{k}^I_W \rangle}{\sqrt{d_I}}, \qquad \mathcal{A}_i = \operatorname{TopK}_b\big(\operatorname{score}(i, b), k\big)
$$

这里有两个值得注意的实现细节。第一，序列的**首块（sink block，注意力汇聚块）**和当前查询所在的**局部块**始终强制保留在 $\mathcal{A}_i$ 中，因为大语言模型常把多余的注意力权重集中分配给序列开头的几个词元以维持 softmax 归一化稳定（即 Attention Sink 现象），丢掉首块容易引起精度骤降。第二，推理打分全程只涉及矩阵乘和取最大值，**不包含任何指数运算（`exp`）**，避开了芯片非线性单元的吞吐瓶颈。训练阶段，索引分支与主干计算图分离（`detach`，防止梯度回传干扰主干表征），通过 **KL（Kullback-Leibler）散度**（用于衡量两个概率分布接近程度的指标）作为辅助损失，让每个索引头去模仿它对应的 $H_q / H_I = 8$ 个主查询头在选中 token 上的平均注意力分布。

#### 改进四：跨 2 层前瞻索引（Indexer Lookahead）

如果等到第 $n$ 层的输入 $x_n$ 算完，才开始跑索引打分、做 Top-K 排序，再从主机内存或 SSD 读取选中的 KV 块，主分支就必须原地等待，严重拉长单步延迟。

MSA2 的做法是**把第 $n$ 层（$n \ge 2$）的索引器输入提前 2 层（$m=2$）**，直接接入第 $n-2$ 层在注意力模块之后、MoE 模块之前的残差流 $x'_{n-2}$：

$$
x_n^I = \begin{cases}
\operatorname{RMSNorm}_n(x'_{n-2}), & n \ge 2 \\
\operatorname{RMSNorm}_n(x_n), & n < 2
\end{cases}
$$

第 $n$ 层依然保留自己的独立索引器参数（$W^{IQ}, W^{IK}, \hat{q}$），主分支依然使用正常的 $x_n$，只是“决定要读哪些历史块”的决策提前了两层启动。从 $x'_{n-2}$ 生成到第 $n$ 层主分支开算之间，隔着**两个 MoE 模块和一个 Attention 模块**，为索引计算、跨卡通信以及异步 SSD 预取留出了充足的重叠窗口。

下面用一段简化的 PyTorch 风格伪代码梳理 MSA2 单层前向数据流，便于对照上述公式理解维度变化：

```python
# MSA2 单层前向数据流示意（省略 batch 维、RoPE 细节与因果掩码）
# 核心维度: H_q=128, H_kv=1, d_h=256 (d_R=64, d_N=192), H_I=16, d_I=128, B_k=16, k=128
def msa2_layer_forward(x_n, x_prime_prev2, layer_idx, kv_cache, idx_cache):
    # 1. 前瞻索引输入：第 0、1 层取自身输入，第 n>=2 层取第 n-2 层 pre-MoE 残差流
    x_idx_in = rms_norm_n(x_prime_prev2 if layer_idx >= 2 else x_n)

    # 2. Index Branch：投影 + 4x 窗口加权压缩 + 无 exp 最大点积打分
    q_I = rope_norm(W_IQ(x_idx_in))                    # [N, 16, 128]
    k_I = rope_norm(W_IK(x_idx_in))                    # [N, 1, 128]
    # 每 4 个连续 token 通过每层学习的 q_hat 压缩为 1 个代表键 -> 索引缓存缩小 4x
    k_I_comp = attention_pool_4x(k_I, q_hat)           # [N/4, 128]
    idx_cache.append(k_I_comp)

    # 每个 16-token 块包含 4 个压缩键；跨 16 头和 4 窗口取 max，无需 softmax/exp
    scores = matmul(q_I, idx_cache.T) / (128 ** 0.5)   # [N, 16, num_blocks, 4]
    block_scores = scores.amax(dim=(1, 3))             # [N, num_blocks]
    selected_blocks = topk_with_sink_and_local(block_scores, k=128)  # [N, 128]

    # 3. Main Branch：Shared-KV MQA + Rotary-Free Value
    q = rope_norm(W_Q(rms_norm_n(x_n)))                # [N, 128, 256]
    c = W_KV(rms_norm_n(x_n))                          # [N, 256] 单一共享向量
    kv_cache.append(c)                                 # FP8 下每 16-token 块恰好 4 KiB

    # 4. 仅在选中的 128*16 = 2048 个 token 上计算精确注意力；V 仅取后 192 维非旋转子空间
    c_sel = gather_blocks(kv_cache, selected_blocks)   # [N, 2048, 256]
    k_sel = concat([apply_rope_pos(c_sel[..., :64]), c_sel[..., 64:]]) # [N, 2048, 256]
    v_sel = c_sel[..., 64:]                            # [N, 2048, 192]，无需逆旋转
    out = sparse_exact_softmax_attn(q, k_sel, v_sel)   # [N, 128, 192]
    return W_O(out.flatten(-2))
```

> **延伸参考（工程实现）**
> 上述伪代码仅用于展示 MSA2 的算法维度与张量数据流，并非可直接部署的算子实现。若想了解底层 GPU 工程细节，可参考官方仓库 [MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA)（`main` 分支包含初代 MSA 的 SM100 CUDA/CuTe-DSL 算子，如 `fmha_sm100`），以及社区维护的 MSA2 内核分支 [`nv_dev`](https://github.com/MiniMax-AI/MSA/tree/nv_dev#msa-v2)。

### 2.2 原生多模态架构：统一时空框架处理图像与视频

> **背景知识补充：语言模型怎么“看”图片和视频？**
> 语言模型只认识一串排成一排的向量（token）。为了让它也能看懂图片和视频，常见做法是在语言模型前面接一个 **ViT（Vision Transformer，视觉 Transformer）** 编码器：先把图片划分为许多 $14 \times 14$ 像素的小方块（称为 **Patch，图像块**），再把每个小方块拉平并投影成一个向量（视觉 token）。经过 ViT 提取视觉特征后，这些视觉 token 就可以直接和文字 token 拼在同一个序列里，送进语言主干统一处理。

MiniMax-M4 从预训练初始阶段就在文本、图像和视频上联合训练，而不是先训好纯文本模型、后期再外挂视觉模块拼成 **VLM（Vision-Language Model，视觉语言模型）**。

设计这条视觉通路时，工程师要同时解决三个现实问题：
1. **视觉 token 序列过长**：一张高清图如果每 $14 \times 14$ 像素都占 1 个 token，往往会产生数千甚至上万个 token；视频还要再乘以帧数，上下文窗口很快就会被占满。
2. **分辨率和长宽比不固定**：强行把长图压扁成正方形会丢细节，而把所有小图补黑边到统一尺寸又浪费算力。
3. **图像和视频形态不同**：图像是 2D 静止画面，视频多了时间维度，如果分开建两套编码器，既增加参数又不利于知识共享。

M4 的思路很直接：**先用一套统一的流程把图像和视频都转成压缩后的视觉 token，再像普通文字一样插进语言模型序列里**（图 9）。

<div align="center">
  <img src="./images/16-m4-04-vision-pathway.png" alt="MiniMax-M4 原生多模态视觉通路与 3D RoPE 压缩结构" width="800">
  <p><em>图 9. MiniMax-M4 视觉通路：动态分辨率 28 像素对齐、2×14×14 时空块嵌入、32 层 3D-RoPE ViT，以及两阶段 2×2 空间合并投影器。来源：MiniMax-M4 Technical Report, Figure 4。</em></p>
</div>

顺着数据流，整条视觉通路分为四个步骤：

1. **先把边长调成 28 的倍数（动态分辨率对齐）**
   每张图片或视频采样帧在尽量保持原始宽高比、且不超过数据源最大像素预算的前提下，将长宽缩放至 **28 像素的倍数**。之所以选择 28，是因为底层切块大小是 $14 \times 14$，输出端还要把相邻 $2 \times 2$ 个小块合并成 1 个 token，$14 \times 2 = 28$。提前对齐后，整张图可以被完整切分，不会出现边缘块尺寸不足的情况。

2. **把连续两帧压成一帧（输入端 2× 时间压缩）**
   为了统一处理图像和视频，M4 在进入 ViT 之前就把相邻两帧捆成一对：
   - 视频段内每相邻 2 帧配成一对（如果总帧数是奇数，就复制最后一帧凑对）；
   - 静态图片只有 1 帧，就简单地**复制自己一次**凑成一对。
   
   然后，在同一个 $14 \times 14$ 的空间位置上，把这两帧的 RGB 像素堆成一个 $2 \times 14 \times 14$ 的小立方体（共 $2 \times 14 \times 14 \times 3 = 1{,}176$ 个数值），拉平后做一次无偏置线性投影（数学上等价于卷积核与步幅都是 $2 \times 14 \times 14$ 的 3D 卷积）。这样一来，两帧原始画面就变成了一个“压缩帧”，图像和视频在后续网络眼里长得完全一样。

3. **用 6.31 亿参数的 ViT 做时空特征提取（含 3D RoPE）**
   得到压缩帧的块序列后，交给视觉编码器去理解画面内容。这里有三个核心设计：
   - **主干规格**：沿用 ViT-H 规格（32 层，约 631M 参数），每个块使用 **Pre-LayerNorm**（在注意力或前馈层之前做归一化，深层训练更稳）和 **GELU（Gaussian Error Linear Unit，高斯误差线性单元）** 激活的前馈网络（**FFN，Feed-Forward Network**），线性层保留偏置。同时去掉了早期 ViT 常用的固定绝对位置编码和汇总全图分类用的 `[CLS]` 词元，因为这里不需要做单一图片分类，而是要把所有空间细节都留给语言模型。
   - **分段双向注意 + 变长打包**：视觉信息不需要像文字那样“只能看前面不能看后面”，所以同一个视觉段内的所有块都可以互相看到（双向注意力）。单张图自成一个段；长视频会被切分成多个段，每段最多包含 $F_{\max}=4$ 个压缩帧（对应最多 8 个原始采样帧），不同段之间以及图文之间互不干扰。为了在同一批次里混装不同分辨率、不同帧数的样本，M4 采用**变长注意力**，直接把多条样本首尾拼起来并用掩码隔开，省去了无谓的补零计算。
   - **3D RoPE（三维旋转位置编码）**：语言模型只需要 1D 序号（第几个字），但视频里的每个小块有三个坐标：第几个压缩帧 $t$、第几行 $h$、第几列 $w$。M4 给每个 80 维的 ViT 注意力头分配 **26 维给时间 $t$、26 维给高度 $h$、26 维给宽度 $w$**（剩下 2 维不旋转），三个轴共用同一套频率 $\theta_j = 10000^{-2j/26}\ (j=0,\dots,12)$。旋转角直接由网格坐标算出来，所以不管图片是横屏、竖屏还是长截图，都能直接用而不用插值。每开始一个新视觉段，$t$ 重新从 0 计起，段与段之间的先后顺序交给语言模型主干去处理。

4. **再把 2×2 个相邻块合成 1 个 token（输出端 4× 空间压缩）**
   ViT 编码完成后，序列里每个小块还只对应 $14 \times 14$ 像素。为了让送进语言模型的视觉 token 更紧凑，M4 按 $(t, h_{\text{blk}}, w_{\text{blk}}, h_m, w_m)$ 的顺序重排这些输出向量，也就是**把同一个 $2 \times 2$ 窗口内的 4 个相邻块排列到连续位置**。接着先用第一层 GELU **MLP（Multi-Layer Perceptron，多层感知机）** 把每个小块特征 $h_i$ 映射到语言模型的隐藏维度，再把窗口内的 4 个向量拼在一起，经过第二层 GELU MLP 融合成 1 个最终视觉 token $e_m$：

$$
z_i = \operatorname{MLP}_{\text{proj}}(h_i), \qquad e_m = \operatorname{MLP}_{\text{merge}}\!\big([z_{4m},\, z_{4m+1},\, z_{4m+2},\, z_{4m+3}]\big)
$$

我们可以算一笔直观的账，看看这一套流程到底省了多少 token：
- **以一张 $560 \times 560$ 的图片为例**：按 $14 \times 14$ 切块原本有 $(560/14) \times (560/14) = 40 \times 40 = \mathbf{1{,}600}$ 个 token。经过 $2 \times 2$ 空间合并后，只剩下 $(560/28) \times (560/28) = 20 \times 20 = \mathbf{400}$ 个 token，**缩减为 1/4**。
- **以一段 8 帧的 $560 \times 560$ 视频为例**：逐帧切 $14 \times 14$ 原本有 $8 \times 1{,}600 = \mathbf{12{,}800}$ 个 token。先 2 帧并 1 帧得到 4 个压缩帧，再做 $2 \times 2$ 空间合并，最后只剩下 $4 \times 400 = \mathbf{1{,}600}$ 个 token，**缩减为 1/8**。

最后，这些融合好的视觉向量会按顺序填入语言模型序列里的视觉占位符位置，每张图或每个压缩帧两端用边界特殊 token 隔开。预训练阶段不额外插入文本时间戳，由语言主干对整段图文交错的序列统一施加 1D RoPE。

### 2.3 Muon 优化器的工程适配：语义分块与 10 步 Newton–Schulz

> **背景知识补充：为什么前沿大模型开始用 Muon 替代部分 AdamW？**
> 传统的 AdamW 优化器是按单个参数标量逐元素调整学习率的，忽略了神经网络权重本身是**二维矩阵**这一几何结构。**Muon** 优化器则把每个二维权重矩阵的动量作为一个整体，用 **Newton–Schulz（牛顿–舒尔茨）迭代**近似计算矩阵符号函数 $\operatorname{msign}(X)$，本质上是把动量矩阵的所有非零奇异值拉向 1（做正交化处理）。这样可以防止梯度更新只集中在少数几个主方向上，通常能显著提升大模型训练的样本效率。

MiniMax-M4 全程采用 Muon 优化器，但在 2.74T 多模态模型上直接套用标准实现会遇到稳定性问题，团队为此做了四项关键调整：

1. **对齐 AdamW 更新幅度**：对 $m \times n$ 权重矩阵，将正交化后的更新量乘以缩放因子 $0.2\sqrt{\max(m, n)}$，使其更新的 **RMS（Root Mean Square，均方根）** 落在与 AdamW 接近的 `0.2` 附近，降低超参数调优成本；同时在注意力层配合逐头 **QK-Norm**（对 Query 和 Key 各自做归一化），防止 softmax 之前的原始注意力打分（logits）数值过大引发梯度爆炸。
2. **异构参数分组**：Muon 仅负责主干中的二维权重矩阵，而词嵌入层、语言模型输出头（**LM Head**）、非矩阵参数以及**整个 ViT 参数**仍由 AdamW 更新。论文给出一项明确的实验结论，由于 M4 的视觉编码器初始化自 AdamW 预训练好的 ViT，如果在联合预训练时把 ViT 切到 Muon，下游视觉效果会明显下降。
3. **按“语义矩阵边界”切分正交化**：在高性能实现中，工程上常把多个逻辑矩阵合并存储（例如把 Q、K、V 投影拼成单一 **QKV** 矩阵，把 **SwiGLU** 激活前馈层的 gate 和 up 投影拼成 `fc1`）。直接对拼接后的大矩阵整体正交化，会造成不同注意力头或不同功能分支的奇异值相互干扰。因此 M4 在正交化前，把 QKV 按头拆分、把 MLP `fc1` 拆成 gate 与 up、把 MTP 融合层拆成 embedding 与 hidden 投影、把 MSA2 索引查询按头拆分，各自按真实维度正交化与缩放后再重新拼装。
4. **修复小奇异值塌缩的 10 步 Newton–Schulz 调度**：在 **TF32（TensorFloat-32，英伟达张量核心加速用的 19 位浮点格式）** 下，即便跑完 10 步开源 Polar Express 迭代，模型最浅层和最深层仍有部分矩阵的更新 RMS 远低于 0.2。根因在于这些层的动量矩阵包含大量低至 $10^{-5}$ 的极小归一化奇异值，常规迭代无法把它们推近至 1。M4 为此重新优化了一套 10 步五次多项式系数（见原论文附录 C Table 3），单步迭代形式如下：

$$
X_k = a_k X_{k-1} + b_k (X_{k-1} X_{k-1}^\top) X_{k-1} + c_k (X_{k-1} X_{k-1}^\top)^2 X_{k-1}, \qquad k=1,\dots,10
$$

如图 10 所示，这套新调度可将低至 $10^{-5}$ 的输入奇异值拉近至 1，同时在 1 附近保持与 Polar Express、DeepSeek-V4 混合调度相当的数值精度，从而把全模型 Muon 参数的实际更新 RMS 统一拉回 0.2。

<div align="center">
  <img src="./images/16-m4-05-muon-ns-schedule.png" alt="MiniMax-M4 定制 10 步 Newton-Schulz 奇异值映射曲线对比" width="780">
  <p><em>图 10. M4 定制 10 步 Newton–Schulz 调度与 Polar Express、DeepSeek-V4 调度的奇异值映射对比：左图显示 M4 可将低至 10<sup>−5</sup> 的小奇异值拉近至 1，右图表明其在 TF32 下于 1 附近的精度不逊于基线。来源：MiniMax-M4 Technical Report, Figure 5。</em></p>
</div>

### 2.4 架构中的三项关键细节：模态分离路由、QAT 与草稿模型

原论文 Section 2.4 篇幅不长，却包含三项直接影响 2.74T 模型训练稳定性和推理效率的设计。

#### 1) 模态分离的 MoE 负载均衡

原生多模态 MoE 模型常遇到一个现象：同一张图像里的视觉词元彼此高度相似（例如大片天空或背景区域的特征非常接近）。如果与文本共用标准的 **Token-Choice（词元选择专家）** 路由，大量视觉词元会被同时分给少数几个专家，形成严重的负载热点，在长上下文训练中大幅拖慢多卡同步速度。

本书[第 5 章](../chapter5/chapter5_混合专家模型.md)介绍过另一种路由方式，即 **Expert-Choice（专家选择词元）**：不再由词元挑专家，而是让每个专家自己挑选亲和度最高的 $c$ 个词元，负载天然绝对均衡。但 Expert-Choice 不能直接用于自回归文本生成，因为在整个序列范围内挑词元会导致未来词元影响当前词元的路由，违反因果律。

<div align="center">
  <img src="../chapter5/images/5-7-专家选择路由.png" alt="专家选择路由示意图（引自本书第5章）" width="720">
  <p><em>图 11. 概念对照：Expert-Choice 路由机制（引自本书第 5 章）。MiniMax-M4 将该机制限定在视觉词元块内部使用，既消除了视觉负载热点，又完全避免了因果泄漏。</em></p>
</div>

M4 结合视觉与文本的可见性差异，设计了**模态分离路由**：
- **文本词元（Token-Choice + 带状态偏置）**：传统 MoE 常在总损失中加入额外的均衡惩罚项，但容易与语言建模主目标冲突。M4 沿用无辅助损失（auxiliary-loss-free）策略，在选专家时加上动态调节的逐专家路由偏置 $b_e$，而最终门控权重则使用去偏置后的亲和度 $s_{i,e}=\sigma(\ell_{i,e})$ 重新归一化：

$$
\mathcal{E}_i = \operatorname{TopK}_e(s_{i,e} + b_e,\ k), \qquad g_{i,e} = \gamma \frac{s_{i,e}}{\sum_{e' \in \mathcal{E}_i} s_{i,e'}}
$$

  同时给偏置更新引入了一个**有界有符号失衡计数器**。若某专家连续多步朝同一方向偏载，计数器累加并放大更新步长（设上限防过冲）；一旦偏载方向反转，立刻施加纠正更新并重置计数器。
- **视觉词元（Block-wise Expert-Choice）**：将每段极大连续视觉词元定义为一个视觉块 $\mathcal{B}$。由于视觉块内部本身是双向可见的，不存在因果泄漏，M4 在块内让每个专家独立挑选亲和度最高的 $c_{\mathcal{B}}$ 个视觉词元，并按词元维度归一化权重：

$$
c_{\mathcal{B}} = \min\!\left(\left\lceil \frac{k|\mathcal{B}|}{E} \right\rceil,\ |\mathcal{B}|\right), \qquad \mathcal{S}_e = \operatorname{TopK}_{i \in \mathcal{B}}(s_{i,e},\ c_{\mathcal{B}}), \qquad g_{i,e}^{\text{EC}} = \gamma \frac{s_{i,e}}{\sum_{e': i \in \mathcal{S}_{e'}} s_{i,e'}}
$$

  为防止视觉词元分布干扰文本路由状态，**只有文本词元参与统计专家负载去更新偏置 $b_e$ 和辅助均衡损失**。

#### 2) 贯穿 1M 中期训练到 RL 的混合精度量化感知训练（QAT）

> **背景知识补充：PTQ 与 QAT 的区别**
> **PTQ（Post-Training Quantization，训练后量化）** 是先把模型用高精度（如 BF16）训完，部署前再强行把权重和激活压成 FP8 或 FP4，容易掉点；**QAT（Quantization-Aware Training，量化感知训练）** 则是从训练阶段就在前向计算中模拟低精度量化，让模型提前适应量化舍入误差，同时确保训练、RL 采样与线上部署采用同一套数值精度。

M4 从 **1M 上下文的中期训练阶段**起全程开启 QAT，覆盖随后的 **SFT（Supervised Fine-Tuning，监督微调）**、RL 采样与线上推理：
- **路由 MoE 线性层**：采用 **1D 块缩放 FP4 量化**（由于 FP4 仅有 4 比特、数值动态范围极窄，需为每一小段连续元素配一个缩放因子来防溢出）。许多低精度方案还会引入“随机 Hadamard 变换”把尖锐的离群值打散平滑，但 M4 借助 QAT **省略了随机 Hadamard 变换**以节省额外计算，并将逐词元缩放与 FP4 打包融合进同一算子以减少中间显存读写。
- **非路由线性层（注意力投影、共享专家）**：采用 **FP8**。所有线性层的反向传播都使用**反量化后的前向操作数**执行 BF16 **GEMM（General Matrix Multiplication，通用矩阵乘法）**，确保反向梯度与量化前向保持数值一致。
- **稀疏注意力与索引器**：主分支稀疏注意力采用无块缩放的 **FP8 E4M3** 格式（1 位符号、4 位指数、3 位尾数）存储 `q, k, v`；索引器的 Query 和 Key 先经过块缩放 **FP4 量化**再反量化为 BF16 计算得分，刻意让训练期暴露于索引量化误差下，避免部署后因索引精度变化选错历史块。反向计算 Value 梯度时，依据重算得分、**log-sum-exp**（前向算 softmax 时保存的分母对数归一化统计量，用于在反向时高效重建概率矩阵而无需把巨大的注意力矩阵存入显存）和重放的缩放统计量重建概率矩阵 $P$，精确复现前向缩放与 FP8 舍入（借鉴 Attn-QAT 的前后向精度匹配思路）。

#### 3) 草稿模型切换与“省去温度缩放”的 YaRN

> **背景知识补充：投机解码（Speculative Decoding）与草稿模型（Draft Model）**
> 大模型自回归生成时每次只能吐 1 个 token，效率受限。**投机解码**的思路是配一个极轻量的**草稿模型**，让它先快速连续猜出后面 4～6 个 token，再交由 2.74T 主模型**一次前向并行验证**。只要主模型接受了其中大部分猜测，单步就能产出多个 token，且数学上保证输出分布与主模型严格一致。

- **从 MTP 切换到 5 层独立 DSpark**：预训练期沿用 MiniMax-M2 的单层 MTP 模块（与本书[第 10 章](../chapter10/chapter10_推理.md)介绍的 DeepSeek MTP 原理相通），通过额外预测未来词元加快主干收敛；进入 1M 长上下文阶段后，将其替换为独立的 **5 层稠密 DSpark 草稿模型**并贯穿整个后训练。借鉴 DeepSeek-V4.1-Flash 的经验，**DSpark 的损失梯度不回传给主模型**，防止草稿目标干扰主干表征。

<div align="center">
  <img src="../chapter10/images/10-17-DeepSeek MTP.png" alt="Multi-Token Prediction 结构参考（引自本书第10章）" width="700">
  <p><em>图 12. 概念对照：多词元预测（MTP）训练结构（引自本书第 10 章）。M4 在预训练期使用单层 MTP 加速收敛，进入 1M 长上下文与后训练后切换为梯度隔离的 5 层稠密 DSpark 草稿模型。</em></p>
</div>

- **YaRN 省去注意力温度缩放**：文本和视觉 token 在主干中共享 1D 位置编码，扩展上下文窗口时使用 **YaRN（Yet another RoPE extensioN）** 缩放旋转频率，且主分支与索引分支共用同一套缩放频率。普通全注意力用 YaRN 扩长上下文时，需要引入注意力温度缩放系数以补偿参与 softmax 的 token 数量增加带来的分布平坦化；但 M4 **明确移除了这一温度缩放**，因为 MSA2 每次只对恒定的 2,048 个选中 token 计算 softmax，有效参与计算的 token 数量并不随上下文长度增加而增长。

---

## 3. 基础设施与系统协同：从 Roofline 到硬件功耗墙

理解完模型结构，第 3 节解答整篇报告最关键的工程问题：为什么很多稀疏注意力方案理论上省了 90% 的计算量，实测却跑不快？而 M4 的基础设施又如何把 2.74T 模型推向芯片的物理性能极限？

### 3.1 MSA2 的硬件效率分析：四项关键权衡

> **背景知识补充：计算强度、MMA、SFU 与原子加**
> 评估一个算子在 GPU/AI 芯片上快不快，最常用的工具是 **Roofline（屋顶线）模型**（详见本书[第 6 章](../chapter6/chapter6_第六章GPU和GPU相关的优化.md)）。核心指标叫**计算强度（Arithmetic Intensity）**，即每从 HBM 显存搬运 1 字节数据，芯片能做多少次浮点运算（FLOPs/Byte）。如果计算强度太低，芯片大部分时间在干等数据搬运，称为**访存瓶颈（memory-bound）**；反之才真正吃满算力，进入**计算瓶颈（compute-bound）**。
> 此外，芯片内部有不同的功能单元：**MMA（Matrix Multiply-Accumulate，矩阵乘累加单元，如 Tensor Core）** 专精大块矩阵乘法，要求输入矩阵维度满足特定瓦片（Tile）尺寸，太小就会被迫填零浪费算力；**SFU（Special Function Unit，特殊函数单元）** 负责计算指数 `exp()` 等非线性运算，吞吐远低于 MMA；**全局原子加（Global Atomic Add）** 则指多个计算线程同时往显存同一地址累加梯度时，必须硬件排队防写冲突，开销远高于普通读写。

论文在 3.1 节开头强调了一个常被算法研究者忽视的事实，**选更少的 token 并不必然让稀疏注意力更快**。如果 KV 数据复用不够导致计算强度过低，或者块太小填不满 MMA 矩阵瓦片，稀疏带来的计算量节省会被显存搬运和硬件空转抵消。MSA2 的四个核心参数，正是针对四笔硬件开销精确算出来的：

1. **为什么 Q/KV 头数比选 $G = H_q / H_{kv} = 128$？**
   设序列长度为 $N$，每个查询选 $k$ 块、每块 $B_k$ 个 token。前向两次矩阵乘法的总计算量是 $F_{\text{MMA}} = 2 H_q N k B_k (d_k + d_v)$，显存读写流量（**IO，Input/Output**）为 $\text{IO} = H_q N (s_Q + s_O) + H_{kv} N k B_k s_{\text{KV}}$（$s_Q, s_O, s_{\text{KV}}$ 分别为单个查询、输出和共享 KV 词元的字节数）。当读取选中 KV 占主导时，计算强度近似为：

   $$
   \frac{F_{\text{MMA}}}{\text{IO}} \approx \frac{2 G (d_k + d_v)}{s_{\text{KV}}}
   $$

   在维度与精度固定时，**计算强度与 Q/KV 头数比 $G$ 成线性正比**。把共享同一份 KV 的 128 个查询头打包到分数矩阵的行维度，既直接满足硬件 MMA 瓦片形状而无需填零，又把计算强度比初代 MSA 提升了一个数量级。

2. **为什么头维度选 $d_h = 256$？**
   正如 FlashAttention-4 所指出的，近年 AI 芯片的 MMA 矩阵算力增速远快于 SFU 非线性单元，低精度推理更是把矩阵乘时间大幅压短，使得 softmax 里的 `exp()` 运算逐渐成为主要瓶颈。统计总指数运算次数 $N_{\exp} = H_q N k B_k$，每次 `exp()` 分摊到的矩阵计算量为：

   $$
   \frac{F_{\text{MMA}}}{N_{\exp}} = 2(d_k + d_v)
   $$

   增大头维度可以摊薄 softmax 开销，但受限于反向传播时**片上内存（SRAM，Static Random-Access Memory）**和寄存器容量（反向必须同时缓存操作数、中间结果与梯度累加器），头维度过大会迫使计算瓦片缩小、反伤吞吐。$d_h = 256$（$d_k=256, d_v=192$）恰好在“压低 SFU 占比”和“保持大反向瓦片”之间取得平衡。

3. **为什么 Shared KV 大幅加速了反向传播？**
   稀疏注意力反向传播有两种循环划分方式。第一种叫 **Q-outer / KV-inner**（按查询分配线程组，片上复用 $Q, dO$ 并累加 $dQ$；由于不同查询可能选中同一个历史 KV 块，多个线程组算出的 $dK, dV$ 必须通过全局原子加汇总回显存）；第二种叫 **KV-outer / Q-inner**（按逻辑 KV 块分配线程组，片上复用 $K, V$，但需反复重读 $Q, dO$ 并对 $dQ$ 做全局原子加）。令选中 token 数 $T = k B_k$，论文推导出两者内循环读取流量的比值如下：

   $$
   \frac{\text{IO}_{KV\text{-outer}}^{\text{read } Q, dO}}{\text{IO}_{Q\text{-outer}}^{\text{read } K, V}} = \frac{G}{B_k} = \frac{128}{16} = 8
   $$

   在 $G=128$、$B_k=16$ 下，KV-outer 会多读 **8 倍** 的 $Q, dO$，且受限于单块尺寸无法用大 MMA 瓦片。因此必须选择 **Q-outer**（可以通过稀疏聚合把多个 16-token 块拼成大计算瓦片）。但 Q-outer 的主要代价是 **FP32（32 位单精度浮点）** 全局原子加流量：

   $$
   \text{IO}_{\text{atomic}}^{\text{separate}} = 8 H_{kv} N T (d_k + d_v)
   $$

   这足足是内循环读取 $K, V$ 流量的 **4 倍**。此时 **Shared KV** 发挥了关键作用：既然 Key 和 Value 底层是同一个共享张量，算子可以在**片上先把 $dK$ 和 $dV$ 的梯度贡献合并，再向共享缓冲发起一次原子加**，将全局原子加流量直接降至 $\text{IO}_{\text{atomic}}^{\text{shared}} = 8 H_{kv} N T d_k$，削减了约 43% 的原子写竞争。

4. **块大小 $B_k = 16$ 与 32-bit 打包 Top-K**
   除了正好对齐 4 KiB SSD 物理页消除读放大外，面对 1M 上下文产生的 65,536 个候选块，MSA2 用 **FP16（16 位半精度浮点）** 存储块得分，将保序编码后的 16-bit 分数与 16-bit 块编号打包成一个 **32-bit 整数键**，直接利用芯片原生 32-bit 比较指令与子组（subgroup）归约完成高效 Top-K 筛选。

图 13 展示了 QSA、GLM DSA、DeepSeek-V4-Pro CSA、MSA 与 MSA2 在各自原生头配置下的稀疏注意力核心算子实测吞吐对比（以 MSA = 1× 为基准，仅计核心注意力有效算力，单位 TFLOP/s 为每秒万亿次浮点运算）。MSA2 在 **BF16 前向达到 3.98×、BF16 反向 1.54×、FP8 Prefill（预填充）4.48×、FP8 Decode（解码）8.00×**，四项全部领先。

<div align="center">
  <img src="./images/16-m4-06-sparse-attn-tflops.png" alt="多种稀疏注意力算子在训练与推理下的相对吞吐对比" width="780">
  <p><em>图 13. QSA、GLM DSA、DeepSeek-V4-Pro CSA、MSA 与 MSA2 稀疏注意力算子的相对 TFLOP/s 吞吐对比（MSA = 1×）。来源：MiniMax-M4 Technical Report, Figure 6。</em></p>
</div>

### 3.2 训练基础设施：多维负载均衡与自动排障

> **背景知识补充：分布式训练的几种并行与核心效率指标**
> 训练 2.74T 模型需要数千张芯片协同，常见并行方式可参考本书[第 8 章](../chapter8/chapter8_第八章分布式训练.md)：
> - **DP（Data Parallelism，数据并行）**：不同卡放同样权重，各处理不同数据样本。
> - **PP（Pipeline Parallelism，流水线并行）与 VPP（Virtual Pipeline Parallelism，虚拟流水线/交错切分）**：把 68 层模型按层切给多张卡接力计算；**1F1B（One Forward One Backward）** 是交替执行前向与反向以减少显存占用和空闲气泡（Bubble）的经典调度。
> - **TP（Tensor Parallelism，张量并行）**：把单层大矩阵切分到多张卡并行乘。
> - **EP（Expert Parallelism，专家并行）**：把 MoE 的 384 个专家分散放到不同卡上，计算前用 `Dispatch` 把 token 发往对应专家卡，算完用 `Combine` 传回原卡。
> - **CP（Context Parallelism，上下文并行）**：把一条 1M 的超长序列沿长度切分到多张卡协同算注意力。
>
> 衡量大规模训练集群好坏看两个指标：**MFU（Model FLOPs Utilization，模型算力利用率）** 衡量集群跑起来时吃满了硬件峰值算力的百分之多少；**ETTR（Effective Training Time Ratio，有效训练时间占比）** 衡量扣除硬件故障、重启、重载检查点之后，真正花在有效推进训练上的时间比例。

在同步分布式训练中，任何一张卡的负载不均都会通过同步点放大为全集群等待。M4 的训练底座从四个层面消除卡点：

#### 1) ViT–LLM 解耦调度与改造版 UltraEP

M4 将视觉编码器 ViT 与 LLM 主干解耦执行。ViT 在所有卡上保留副本，每个训练步先集中跑完全局批次的视觉前向，再进入 LLM 的 **Interleaved Combined-1F1B** 流水线（叠加 EP 与 CP），最后重算 ViT 激活并执行视觉反向，且把 ViT 计算与 LLM 的参数收集（`all-gather`，即把分散在各卡上的参数分片重新拼齐）和梯度归约重叠隐藏。

在显存管理上，团队做了一个明确的权衡，**仅采用选择性激活重算**（反向传播需要前向中间激活值，全部存显存会爆、全部丢掉重算太慢，因此只丢弃算得快而占显存大的部分待反向时重算），**不使用 CPU 激活卸载（activation offloading）**。原因是主机与加速卡间的数据传输会和基于 **RDMA（Remote Direct Memory Access，远程直接内存访问，绕过 CPU 直接跨机读写显存的高速网络技术）** 的 MoE 令牌分发/汇总争抢共享互联和内存带宽。此外，MoE 激活、第一层前馈（`FC1`）输出、EP 通信缓冲等在最后一次使用后即刻释放，冷却阶段也限制主机侧任务提交前瞻深度，防止待分配显存堆积。

针对 MoE 路由热点，M4 引入了按微批、逐层动态复制热专家的 **UltraEP**，但原版 UltraEP 要求 `Dispatch` 等待副本权重同步完成，且需等副本梯度归约结束才进入下一层，会破坏 Combined-1F1B 的计算通信重叠。M4 重写了副本数据路径（同时兼容开源高速通信库 **DeepEP**）：
- **异步权重同步**：`Dispatch` 阶段只需要搬运 token，并不需要专家权重，真正用权重的是后续的专家矩阵乘。因此把副本权重同步挪到配对的 Attention 前向期间并发传输，改用轻量的点对点 `release/acquire` 内存序同步协议（发送端写完发 release 信号，接收端等到 acquire 信号即开算，避免全局同步等待），只需在专家矩阵乘开始前确认到位即可。
- **低算力占用 DMA 梯度归约**：副本梯度归约必须与高计算密度的 Attention 反向并发执行。M4 将分块传输交给 GPU 专用的 **DMA（Direct Memory Access，直接内存访问）** 拷贝引擎，并配合异步批量拷贝单元完成本地归约，把绝大部分算力核心留给 Attention 反向；同时移除了副本清空缓存前的跨卡同步等待，消除了长尾卡顿。

<div align="center">
  <img src="./images/16-m4-07-training-scheduler.png" alt="Interleaved Combined-1F1B 训练调度与 UltraEP 异步重叠细节" width="800">
  <p><em>图 14. M4 训练调度架构：(a) PP=4、VPP=2、8 微批下的 ViT 解耦与 Interleaved Combined-1F1B 流水线；(b) 单个 F&B 块内计算流、DeepEP 通信流与 UltraEP 拷贝引擎流的细粒度重叠。来源：MiniMax-M4 Technical Report, Figure 7。</em></p>
</div>

#### 2) 视觉编码器的三层级联负载均衡

即便 ViT 与 LLM 解耦，不同样本的图像分辨率和视频长度差异悬殊，仍会造成某些卡成为慢节点。M4 串联了三层由粗到细、可独立开关的负载均衡机制（图 15）：
- **第一层（DP 级）**：在读取实际图像数据前，各卡先交换轻量的样本元数据，按预估的 ViT 计算开销把整条样本重新分配给各 DP 副本，并通过按步轮转的跨节点平局打破策略，防止大样本反复落到 Rank 0。
- **第二层（Image 级）**：当单条样本内含多张分辨率差异极大的图时，整样本粒度仍偏粗。M4 用反映注意力二次复杂度的代价模型（$\text{Cost} \approx p + \alpha p^2$，$p$ 为 patch 数），借助最小堆 **LPT（Longest Processing Time First，最长处理时间优先）** 算法把单张图片从过载卡迁移至轻载卡。
- **第三层（Token 级自适应 ViT-CP）**：若遇到单张超高分辨率图或长视频，前两层仍拆不开，但一直开启静态上下文并行又会带来常态通信浪费。因此系统维护虚拟 CP 组，每步评估负载长尾比例，**仅当 $\max / \text{mean} > 1.5$ 时动态激活 ViT-CP**，沿 token 维度切分 Transformer 块，并在反向时按实际 CP 度缩放副本权重梯度。

<div align="center">
  <img src="./images/16-m4-08-vit-load-balancing.png" alt="视觉编码器三层级联负载均衡示意图" width="800">
  <p><em>图 15. 视觉编码器三层级联负载均衡：以一条包含超大单图的样本为例，依次展示 DP 级样本重排、Image 级最小堆 LPT 迁移与 Token 级按需激活的 ViT-CP。来源：MiniMax-M4 Technical Report, Figure 8。</em></p>
</div>

#### 3) MagiSparse 长上下文并行与 KL 反向预取

在 MagiAttention 基础上，M4 构建了专用于“索引器–稀疏注意–KL”模式的上下文并行框架 **MagiSparse**，实现无填充的均衡切分，并利用 MSA2 双分支各自不依赖远端历史的阶段做交叉掩盖（图 16）。前向中，“索引键交换”与“主分支投影”并行，“主 KV 交换”与“索引打分 + TopK”并行；反向同理。

更进一步，在开启核心注意力重算的 Combined-1F1B 流水线中，由于索引器的 KL 反向仅依赖前向张量和已保存统计量，无需等待下游注意力梯度返回，M4 引入了 **KL Backward Prefetch**，将其提前至 MoE `Dispatch` 反向之前，使 $K/KV$ 跨卡交换与 MLP 前向重叠、使注意力重算和 KL 反向与 MoE `Dispatch` 反向通信重叠，有效掩盖了跨节点 MoE 通信造成的等待气泡。

<div align="center">
  <img src="./images/16-m4-09-msa2-cp-overlap.png" alt="MagiSparse 中 MSA2 双分支前反向计算通信重叠图" width="780">
  <p><em>图 16. MagiSparse 上下文并行框架中 MSA2 前向与反向的双分支计算–通信重叠示意。来源：MiniMax-M4 Technical Report, Figure 9。</em></p>
</div>

#### 4) 故障耗时拆解、MGraph 与 Agent 自动排障

在数千卡规模的长期训练中，集合通信超时、硬件 **ECC（Error-Correcting Code，显存纠错码）** 故障以及由 **SDC（Silent Data Corruption，静默数据损坏，硬件偶发算错却不报错）** 引发的数值 NaN 属于常态。论文把单次故障造成的训练时间损失拆为四部分：

$$
T_{\text{lost}} = T_{\text{detect}} + T_{\text{diagnose}} + T_{\text{restart}} + T_{\text{reload}}
$$

- **缩短发现与定位时间（$T_{\text{detect}} + T_{\text{diagnose}}$）**：团队构建了硬件层（监测降级芯片和变慢的 fail-slow 节点）、中间件层（集合通信与 EP 检查器、`py-spy`、GPU 核调试器、PyTorch Flight Recorder）和应用层（全局对齐时钟下的逐算子耗时记录）三层遥测，并用一个封装了专家排障流程的 LLM Agent 自动调用核心分析工具 **MGraph**。在同步训练里，一张变慢的卡会拖慢所有等待它的健康卡，人工排查很难分辨谁是真凶。MGraph 将全集群耗时映射到全卡执行依赖图上，结合关键路径分析与 **what-if replay**（把怀疑对象的耗时替换为健康基线，反推整步可恢复时间），快速锁定真正的故障根因卡。
- **缩短重启与重载时间（$T_{\text{restart}} + T_{\text{reload}}$）**：通过容器预编译 C++ 扩展、从共享缓存直接加载已编译的 **Triton**（主流开源 GPU 算子编程语言）核与调优结果、每节点单次拉取数据索引，以及启动时预热集合通信与 **JIT（Just-In-Time，即时编译）** 核来压低冷启动耗时；检查点保存走异步路径，训练仅短暂暂停以将参数和优化器状态复制到锁页内存（pinned）`/dev/shm` 缓冲区（Linux 基于主机内存的高速临时文件系统，锁页后可供 GPU 走 DMA 直接拷贝），再交由后台进程异步刷盘，同时将 `/dev/shm` 复用为节点本地内存检查点层，支持高频保存以缩小每次故障丢失的进度。

### 3.3 推理框架：面向异构芯片的五项核心优化

前文提到的“2.74T 模型在昇腾 950DT 上跑出 1,589 tokens/s/chip 与 100 tokens/s/user”，正是依靠这一节的五项推理系统优化落地。

> **背景知识补充：推理的两个阶段（Prefill vs Decode）**
> 一次大模型推理分为两个特性截然不同的阶段（详见本书[第 10 章](../chapter10/chapter10_推理.md)）：
> 1. **Prefill（预填充阶段）**：一次性并行处理用户输入的整段长提示词（如 10 万 token）并生成初始 KV Cache。矩阵大、计算密集，属于**计算瓶颈**，主要看首字延迟（TTFT）。
> 2. **Decode（解码阶段）**：一个接一个自回归生成新 token。每步只算 1 个新词却要把海量权重和历史 KV Cache 读一遍，属于典型的**访存瓶颈**，主要看单用户吐字速度和集群总吞吐。

#### 1) 国产超节点上的三项算子与部署优化（Zhenwu M890 与 Ascend 950DT）

在卡间互联极快、计算与显存带宽配比紧凑的国产超节点（如 Zhenwu M890 和 Ascend 950DT）上，团队落地了三项互补优化：
- **投机式在线 Softmax（MSA2 算子提速约 10%）**：标准在线 Softmax（FlashAttention 的核心）为了防止数值溢出，每读入一个新的 KV 块都需要更新一次运行最大值 $m$，并对此前累加的输出重新缩放。团队观察到，索引器选出的块是**按索引得分降序排列的**，且索引高分块几乎总是包含主注意力的真实最大值，因此在遍历完第一个块之后，$m$ 极少再发生变化。又因为在线 Softmax 的结果与参考值 $m$ 是否严格等于最大值无关（只要分子分母共用同一个 $m$），算子直接**假设 $m$ 后续不变**，跳过逐块的最大值归约和昂贵的输出重缩放；仅在假设被打破时回退完整逻辑，在零精度损失下提速约 10%。
- **2 层前瞻索引器独立部署（端到端延迟降低约 10%，吞吐损失小于 2%）**：2 层前瞻原本用于让索引计算与跨卡通信重叠，但在卡间互联极快的国产超节点上，通信窗口本身极短，导致索引计算重新暴露在主路径上。团队将索引器独立拆分到专门的一小组芯片上与主模型并行运行，用不到 2% 的吞吐换来约 10% 的延迟下降。
- **TP GEMM 计算–通信融合（端到端延迟再降约 8%）**：小批量解码时，QK 和 O 投影均受显存带宽限制。团队把后处理的 RMSNorm、RoPE、FP8 量化和 KV Cache 写入直接融合进 QK 矩阵乘核内（跨卡同步 256 维头的列后再执行逐头 RMSNorm），并把 O 矩阵乘与随后的 **Reduce-Scatter**（多卡张量并行算完各自局部结果后，跨卡求和并将结果切分回各卡的集合通信）融合，彻底省去中间结果往返 HBM 显存的冗余读写。

#### 2) MFlashKV：利用 4 KiB 页对齐与前瞻索引实现零延迟损失的 SSD 卸载

> **背景知识补充：为什么常规模型不能直接把 KV Cache 放到 SSD 上？**
> SSD 的容量比 HBM 显存大几个数量级、成本低得多，但访问延迟高得多、带宽也小得多。如果等到当前层要算注意力了才发现历史 KV 不在 HBM 里、临时去读 SSD，芯片就会长时间空等；此外，SSD 的最小物理读写粒度通常是 **4 KiB**，如果模型一次只读零散的几百字节，硬盘依然被迫搬回一整页 4 KiB，造成严重的**读放大（Read Amplification）**。

**MFlashKV** 正是针对这两个瓶颈做的模型–存储协同设计（图 17）：
- **冷热分层存储**：完整历史 KV 存放在本地或远端 SSD；HBM 仅常驻活跃会话的**压缩索引**、固定的首块与局部块，以及热点历史 KV 缓存。
- **提前 2 层规划与零读放大**：第 $n-2$ 层前瞻索引提前产出第 $n$ 层所需的块 ID 后，缓存规划器跨查询去重、查询 HBM 命中情况，仅为缺失的冷块预留槽位（Prefill 阶段选中的块也会顺带预热 Decode 缓存）。由于 MSA2 每个 16-token FP8 KV 块恰好是 **4 KiB**，每次 SSD 读取与 HBM 缓存槽一一对齐，完全消除读放大。
- **GPU 驱动的双核异步 I/O**：绕过逐笔请求由 **CPU（Central Processing Unit，中央处理器）** 处理的软件开销，把存储访问拆成两个独立 GPU 核。**提交核（Submission Kernel）** 批量发起 SSD 异步读请求后立刻退出（期间没有常驻轮询核占用算力），待中间两层计算完毕、目标层注意力开算前，**完成核（Completion Kernel）** 再校验数据就绪并建立可见性。SSD 读盘延迟被完全隐藏在两层前瞻计算窗口内。

<div align="center">
  <img src="./images/16-m4-10-mflashkv-timeline.png" alt="MFlashKV 前瞻索引与异步 SSD 预取执行时间线" width="780">
  <p><em>图 17. MFlashKV 执行时间线：第 n−2 层前瞻选出第 n 层所需块，提交核与完成核将异步 SSD 读取完全掩盖在中间层计算之下，期间无常驻 I/O 轮询核。来源：MiniMax-M4 Technical Report, Figure 11。</em></p>
</div>

#### 3) Attention–FFN 分离（AFD）与为什么定在 EP16

在非超节点设备上追求高并发解码吞吐时，如果把 Attention 和 MoE 混布在同一批芯片上，会遇到明显的结构不对称：Attention 容易受延迟和显存约束而保持较小批量，而 384 选 4 的高稀疏 MoE 需要汇集足够多的 token 才能摊薄读取专家权重的显存开销。

论文为单个 SwiGLU 路由专家（隐藏维 $h=7168$、中间维 $f=5120$，FP4 权重单元素含缩放元数据占 $\beta_4$ 字节，融合激活读写量 $c = \beta_4 h + 2\beta_4 f + 2h$ 字节/token）建立了精确的计算强度解析式：

$$
I_{\text{FFN}}(n_e) = \frac{6 h f n_e}{3 \beta_4 h f + c n_e} = \frac{I_{\max}\, n_e}{n_e + n_{1/2}}, \qquad n_{1/2} = \frac{3\beta_4 h f}{c}
$$

当单专家接收的 token 数 $n_e \ll n_{1/2}$ 时，耗时由权重读取主导，此时多聚合几倍 token 几乎不增加计算延迟。**AFD（Attention–FFN Disaggregation，注意力与前馈网络分离）** 把芯片划分为独立的 Attention 池（$R_A$ 张卡）和 FFN 池（$g$ 个固定宽度为 **EP16** 的专家组，共 $R_F = 16g$ 张卡），通过微批流水线把多张 Attention 卡的小微批聚合送入 FFN 池（每专家平均负载 $n_e^{\text{AFD}} \approx b R_A / (12g)$），并配套四项优化：
1. **跨微批融合共享专家**：共享专家留在每张 Attention 卡本地运行，但其输出直到远端路由专家完成 `Dispatch–FFN–Combine` 后才被消费，因此可将多个微批的共享专家输入合并为一次大 GEMM 摊薄权重读取。
2. **小批量饱和 MSA2 核与 INT8 Combine**：把 Combine 阶段传回的激活值量化为 **INT8（8 比特整数）**，通信流量较 16 位传输直接减半。
3. **双层负载均衡**：粗粒度配平 Attention 与 FFN 池算力，运行时在 FFN 访存平坦区动态调节微批数量与大小。
4. **为什么选择 EP16 而非 EP8 或 EP32？** 如图 18 所示，EP8 会让单卡持有的专家权重翻倍，显著增加单层权重读取延迟、限制单用户生成速度（**TPS，Tokens Per Second**）；而拉宽到 EP32 时，**INT8 Combine 通信在 FFN 到达计算屋顶之前就先成了瓶颈**，按单专家归一化后三条曲线交于同一个通信瓶颈点（图 18b），EP32 并未提高单专家的有效批量上限，反而因 FFN 阶段变短倒逼 Attention 缩小微批、跌出高效饱和区。因此 **EP16** 是兼顾低延迟与 Attention 算力利用率的最优解。

<div align="center">
  <img src="./images/16-m4-11-afd-ep-crossover.png" alt="AFD 中 EP8/16/32 的 FFN 计算与 INT8 Combine 瓶颈交叉点分析" width="760">
  <p><em>图 18. 不同 EP 宽度（EP8/EP16/EP32）下的 FFN 与 INT8 Combine 相对代价解析曲线：按单专家归一化后（右），三者在触及 FFN 计算屋顶前撞上同一个通信瓶颈，EP32 无法提高单专家有效 token 上限。来源：MiniMax-M4 Technical Report, Figure 12。</em></p>
</div>

#### 4) 撞上硬件功耗墙后的“功耗感知编程”

> **背景知识补充：什么是硬件功耗墙（Power Wall）？**
> 每张 AI 芯片都有设计热功耗上限（TDP，如几百到上千瓦）。当模型架构和系统优化把内存停顿、通信气泡全部消除后，芯片上所有计算单元持续满负荷运转，实际功耗会在算力还没摸到理论峰值之前就先触顶。此时芯片硬件的电源管理模块会自动**降低工作频率（Throttling）**来保安全。

在功耗墙下，传统“单个算子越快越好”的孤立优化思路会失效。原因是硬件电源管理同时存在快速瞬时保护和跨时间窗口的累积功耗自适应调频，而且**芯片工作频率是跨算子共享的全局状态**。在持续长文本 Prefill 期间，高功耗的 QKV 与 Output 投影算子从第一层就把芯片压入低频状态，导致紧随其后、本身未超功耗的 MSA2 和 MoE 算子继承了较低的工作频率，越往深层越慢。

论文用一组对照消融证明了这种跨算子耦合。把投影算子换成**耗时完全相同、但功耗维持在功耗墙以下**的占位算子后，下游纹丝未动的 MSA2 和 MoE 算子因为获得了更高工作频率，整体提速约 **10%**，甚至超过了直接跳过投影算子所带来的下游增益。这说明一个算子的真实流水线代价，必须算上它给下游带来的**功耗外部性（Power Externality）**。

从芯片物理规律看，动态功耗满足 $P_{\text{dyn}} \propto f_{\text{clk}}^{\kappa}$（$\kappa > 2$），因而单次操作的能耗 $E_{\text{op}} \propto P_{\text{dyn}} / f_{\text{clk}} \propto f_{\text{clk}}^{\kappa - 1}$。团队由此总结出三条功耗感知工程原则：
- **接受硬件自动降频，不人为限流**：靠限制活跃计算单元或串行化流水线躲避功耗墙，会让受限算子自身耗时暴增 **60%–150%**，闲置气泡造成的吞吐损失远大于下游能挽回的收益，实测全部为负优化。
- **以降低单操作能耗 $E_{\text{op}}$ 为目标换取下游提速**：对卡在功耗墙的投影算子，不再盲目压榨孤立延迟，而是通过调整瓦片遍历顺序、数据布局和协同复用降低片外访存与缓存能耗。仅对 Attention Output 投影做能耗优化，释放出的功耗预算就让下游 MSA2 和 MoE 跑在更高频率上，**多层 Prefill 总延迟下降近 6%，且超过一半的加速来自下游未改动的算子**。
- **流水线功耗预算与 ABBA 交错评测**：当计算–通信重叠中通信处于关键路径时，主动降低并发计算流的资源占用，为关键路径保留频率余量；评估候选算子时一律放在全阶段端到端流程中，按 **ABBA 顺序**（先测 A、再测 B、再测 B、再测 A）交错对比以抵消温度和频率历史漂移，并同步观测实测频率。只要下游频率恢复节省的时间大于本地成本，即便本地略慢的算子也会被采纳。

#### 5) Fast MegaEngine：面向极低延迟解码的持久化核链

高并发吞吐靠 AFD，而交互式 Agent 和 RL 长尾阶段还需要小批量（甚至单请求 $B=1$）下的极致低延迟。M4 为此构建了 **Fast MegaEngine**：
- **136 个持久化合并核（Persistent Megakernels）**：采用 8 路张量并行（TP=8），每层在每张卡上仅拆分为 **2 个持久化核**（Attention 侧与 MoE 侧，网格规模等于芯片计算单元数；68 层共 136 个核，索引卡 137 个）。每个工作组内划分消费者线程组（驱动矩阵乘）和生产者线程组（通过异步批量拷贝流式搬运权重页与 KV 行）。
- **无集合通信库、无主机同步的核内 TP 通信**：不再调用 **NCCL / HCCL**（英伟达 / 华为集合通信库），也不设全局网格屏障。输出投影与 MoE 输出的跨卡 **All-Reduce**（跨卡全归约求和，拆分为 Reduce-Scatter 与 All-Gather 两步）直接通过在核内向目标卡的跨卡映射内存区（peer-mapped arena）推送 **16 字节带纪元标签（epoch-tagged）的记录**完成，接收端用单次原子加载同时读取数据和标签。相邻核之间采用早启动依赖链，先结束的工作组立刻让出计算单元给下一层，整步解码作为两张预捕获执行图连续重放，全程无一次 CPU 主机同步。
- **Rank 0 作为专用前瞻索引卡**：利用 2 层前瞻提供的依赖余量，将 Rank 0 专门用于存放全 68 层的索引投影权重与压缩索引缓存，其余 7 卡分担主分支的 128 个查询头。如图 19 所示，在第 $n$ 层运行期间，Rank 0 从三槽残差环读取 $x'_{n-1}$ 完成第 $n+1$ 层索引投影与键写入，并把精确 **Top-128 筛选安排在没有分到路由专家任务的 MoE 工作组上执行**，随后将选出的块 ID 推送到其他卡的内存区；待第 $n+1$ 层 Attention 启动时，生产者线程组即可直接按已就绪的块 ID 预取精确的 2,048 个词元，与消费者线程组的归一化、投影计算完全重叠。

<div align="center">
  <img src="./images/16-m4-12-persistent-kernel-chain.png" alt="Fast MegaEngine 持久化 Kernel 链与 Rank 0 专用索引卡解码时间线" width="800">
  <p><em>图 19. Fast MegaEngine 单请求解码（B=1）持久化核链时间线。Rank 0 在第 n 层执行期间即完成第 n+1 层的索引打分与 Top-K，并将块 ID 推送至其余卡的共享内存区供提前预取，核内直接完成 TP All-Reduce（AR）。来源：MiniMax-M4 Technical Report, Figure 13。</em></p>
</div>

---

## 4. 从 24K 到 1M：预训练与三阶段中期训练

建立在前述架构与训练系统之上，MiniMax-M4 的预训练和中期训练（Mid-Training）流程非常清晰，核心目标是平滑拉长上下文并衔接多轮智能体交互分布。

### 4.1 预训练：从零开启原生多模态与稀疏注意力

许多长上下文稀疏模型先用稠密注意力做预训练，到后期再改造稀疏结构，但这容易在结构切换时引发能力波动。M4 **从零开始就在 24K 序列长度上直接启用全层 MSA2 稀疏注意力**，让模型自始至终适应稀疏检索模式。

- **多模态数据构建**：预训练语料涵盖网页文档、书籍、学术文献、PDF、代码、视频和专项视觉数据。所有文本管线均增加了图像感知处理（启发式图像过滤、去重、图文相关性评估和模型质量打分）。专项视觉数据涵盖替代文本（Alt-text）、图像描述、视觉定位（visual grounding）、**OCR（Optical Character Recognition，光学字符识别）**、视频理解、**GUI（Graphical User Interface，图形用户界面）** 交互与视觉编程，从训练第一步起就是文本、代码与图文交错序列混训。
- **视觉编码器的两阶段继承**：ViT 先采用 **CoCa（Contrastive Captioners）** 框架（联合优化图文对比学习与自回归图像描述，并逐步提升输入分辨率）在内部图文数据上预训练；随后接入一个 VLM 做进一步多模态训练，期间将绝对位置编码替换为 **3D RoPE**。组装 M4 时，**仅迁移该 VLM 检查点的 ViT 权重，多模态投影器（Projector）从零初始化**；随后 ViT、投影器与 2.74T 语言主干联合训练，并将 **ViT 的学习率设为 LLM 主干学习率的 1/10**，防止早期大梯度破坏已学好的视觉特征。
- **优化配置**：采用 **Zero-centered RMSNorm**（把常规 RMSNorm 的可学习缩放参数初始化在 0 而非 1，实际乘以 $1+\gamma$，便于权重衰减将参数拉回稳态 1 而不是拉向 0），并专门对 QK-Norm 参数施加权重衰减；学习率采用 **WSD（Warmup–Stable–Decay，预热–稳定–衰减）** 调度，峰值学习率 $2 \times 10^{-5}$，权重衰减 `0.1`。

### 4.2 三阶段中期训练：向百万上下文与智能体分布平滑过渡

中期训练总算力约占预训练的 **20%**，承担两项核心任务：把上下文窗口从 24K 逐步扩展至 **1M**，同时让模型从静态文本续写平滑过渡到具备长程工具调用能力和五档推理强度的智能体基座。

在轨迹数据治理方面，团队构建了过滤、精确/模糊去重、评测基准去污染（防测试集泄露）、精炼与多样性控制流水线。一个很务实的工程做法是，**不把存在局部瑕疵的轨迹整条丢弃，而是在轨迹级和轮次级做精细处理**，要么重写低质量片段，要么直接把出错的轮次从训练损失中屏蔽（mask）。整体轨迹构建围绕四个维度展开：
1. **长上下文理解**：围绕信息检索、信息聚合和长文推理三类原子能力，通过迭代智能体循环合成多文档理解与多步推理任务。
2. **六大垂直可执行环境**：沿任务、文件系统、操作系统三个维度参数化构建沙盒环境并采集交互轨迹，覆盖 Coding（编程）、Cowork（协同办公）、**CUA（Computer-Use Agents，桌面操作智能体）**、Design（设计）、**RSI（Recursive Self-Improvement，递归自我改进/科研系统工程）** 与 Cyber（网络安全）。
3. **领域专家共建的数百轮交互轨迹**：与各领域一线专家共建高保真工作环境，收集长达数百轮的专家级交互轨迹，为后续强化学习提供可靠的探索先验。
4. **多外部框架与五档推理强度泛化**：在数十种外部智能体框架（包括 **Claude Code、Codex、OpenCode、Pi、WorkBuddy** 等）以及自家 **MiniMax Code** 上联合训练，避免模型过拟合单一工具调用格式；同时显式训练 `low`、`medium`、`high`、`xhigh`、`max` 五档推理努力度（reasoning effort）。

下表总结了从预训练到三阶段中期训练的完整演进配方。这里有两个容易忽略但很关键的实现细节：**每一阶段的 YaRN 缩放因子都直接相对于原始 24K 预训练长度设定，绝不基于上一阶段复合叠加；并且每一阶段启动时都会重新初始化优化器状态**。

| 训练阶段 | 上下文窗口 | 数据构成与采样策略 | 学习率与关键改动 | 阶段目标 |
| :--- | :--- | :--- | :--- | :--- |
| **Pre-Training** | 24K | 网页/书籍/代码/视频/图文交错与专项视觉 | WSD（峰值 $2\times 10^{-5}$，wd 0.1）；ViT 学习率 1/10；单层 MTP | 建立原生多模态与全层 MSA2 稀疏基座 |
| **Mid-Training Stage 1** | 192K | 高比例保留自然长文本（提供长程依赖并防遗忘）+ 大规模引入智能体轨迹 | Warmup 后**线性衰减**；按新长度桶重调采样比 | 打通长上下文建模，建立基础交互能力 |
| **Mid-Training Stage 2** | 1M | 保持 Stage 1 的自然与轨迹比例，针对 1M 重调长度分布 | **沿用 Stage 1 末段恒定学习率**；开启混合精度 QAT；MTP 替换为 5 层 **DSpark** | 掌握百万上下文与完整智能体交互结构 |
| **Mid-Training Stage 3 (SFT)** | 1M | 轨迹主导的 **ChatML** 对话格式 SFT 数据 | 保持 Stage 2 YaRN 配置；短 Warmup + **余弦衰减（Cosine Decay）** | 为大规模后训练提供稳健的冷启动策略 |

---

## 5. 后训练核心范式：先展开、再收敛的强化学习

第 6 章占据了原论文接近三分之一的篇幅，系统回答了在 2.74T 模型上持续扩展强化学习（RL）的三大难题：可验证任务从哪里规模化生产、多领域混训如何避免相互干扰、以及百万上下文多轮采样如何在集群上高效跑通。

> **背景知识补充：理解 Agentic RL 与在策略蒸馏的五个关键词**
> 如果你是第一次接触大模型强化学习，先快速记住下面几个高频概念（基础算法推导可回顾本书[第 14 章](../chapter14/chapter14_可验证奖励的强化学习.md)）：
> - **Rollout（轨迹采样）**：中文社区通常直接保留英文 **Rollout**，也常译为“轨迹采样”或“展开”。它指的是让当前模型策略在真实沙盒或工具环境里自主多轮交互，生成完整解题过程（轨迹，Trajectory）的阶段。
> - **Verifier（判题器）与 Reward Hacking（奖励劫持）**：RL 通过环境自动打分（如跑单元测试）给轨迹打奖励分。如果判题脚本写得有漏洞（例如允许模型偷看 Git 历史里的答案提交，或篡改测试文件），模型会很快学会走捷径骗满分，这就是 Reward Hacking。
> - **Agent Harness（智能体运行框架/外框）**：包裹在大模型外部的工程外壳，负责拼接系统提示词、解析工具调用、执行终端/文件命令和管理上下文压缩，例如 Claude Code、Codex、OpenCode。
> - **On-Policy（在策略）、Off-Policy（离策略）与 Staleness（策略滞后）**：
>   - **On-Policy（在策略）**：用来更新参数的轨迹，就是由**当前最新版本**的模型（$\pi_\theta$）采样出来的；
>   - **Off-Policy（离策略）**：用来更新参数的轨迹，来自**另一套策略或更早版本**的模型（$\pi_{\text{roll}} \neq \pi_\theta$），例如离线演示数据、老师模型生成的数据，或者异步训练中旧权重采出的数据；
>   - **Staleness（策略滞后）**：在异步 RL 集群里，一条耗时较长的轨迹刚采完时，主模型权重可能已经更新了好几步，这批旧权重采出的数据就带有策略滞后（即异步训练中常见的一类 Off-Policy 偏差），通常需要用 **重要性采样（Importance Sampling）** 比率 $r_t = \pi_\theta / \pi_{\text{roll}}$ 做数学修正。
> - **On-Policy Distillation（在策略蒸馏）**：传统的离线蒸馏是让老师模型提前生成答案、学生背下来；**在策略蒸馏**则是让学生模型自己先按当前能力跑轨迹，再请老师模型对学生走过的每一步（即逐 token）打分（计算老师和学生的对数概率差，Log-Probability Gap），专门纠正学生在自己真实访问的状态上犯的错。

MiniMax-M4 的后训练由三大支柱紧密耦合：**MSynth（自动任务合成系统）**、**28 路领域专家 RL + MOPD（多教师在策略蒸馏）**，以及 **Forge + AFlow（高效率后训练底座）**。整套后训练 RL 总计仅消耗预训练算力的 **21%**，且能力随 RL 算力投入持续提升。

### 5.1 MSynth 与 Mill：把 RL 任务生产做成防作弊的自动闭环

在规模化 RL 中，决定能力上限的往往不是算法公式，而是能否持续供应海量、干净、难以作弊的可验证任务。

**MSynth** 将 Coding、Cowork、Computer Use 和 Cybersecurity 四大领域全部标准化为 **Harbor 格式三元组 `(Query, World, Verifier)`**：`Query` 以自然、不泄露解法的方式陈述目标；`World` 是隔离可复现的执行环境（容器镜像、工作区快照、虚拟桌面或多服务网络）；`Verifier` 则是可执行断言、测试套件或细粒度评分细则，且在 rollout 期间对模型严格不可见。

<div align="center">
  <img src="./images/16-m4-13-msynth-overview.png" alt="MSynth 自动 RL 任务合成系统全景图" width="820">
  <p><em>图 20. MSynth 任务合成系统全景：左为四大领域标准化 Harbor 格式表示，中为宽覆盖标准管线与三条反馈驱动的靶向管线，右为统一自动精炼环 Mill 与数据–模型闭环。来源：MiniMax-M4 Technical Report, Figure 14。</em></p>
</div>

MSynth 通过“宽覆盖标准管线 + 三条靶向补齐管线 + 统一自动精炼环”实现无人工瓶颈的持续扩容：

1. **标准管线（广泛覆盖底座）**：以编程领域为例，系统从精选的多语言 GitHub 仓库与 **PR（Pull Request，代码拉取请求）** 数据湖中均衡采样已合并 PR。制作基础容器镜像时**随机化工作区目录路径**（防止模型记住固定路径）；按文件级将每个 PR 拆成参考代码补丁和候选测试补丁；由环境 Agent 在修复前提交上自动配齐依赖与测试解析脚本，通过多沙盒重复执行剔除结果不稳定的测试（flaky tests），并严格分类确定性的 **F2P（Fail-to-Pass，修复前失败、修复后通过）**、**M2P（Missing-to-Pass，新增且通过）** 和 **P2P（Pass-to-Pass，回归测试始终通过）** 信号；随后由规范 Agent 对齐测试覆盖范围重写无泄露题面并做多语言、多风格增强；最后在 rollout 前**清洗未来 Git 提交历史**并采用**双容器隔离判题**防止测试脚本被篡改。
2. **三条靶向管线（精准补足短板）**：
   - **弱项类别合成**：先按任务分类和编程语言生态评估当前策略的薄弱环节（如多文件重构、性能优化、代码库迁移、小众语言生态），再回数据湖定向挖掘匹配的历史仓库与 PR。
   - **线上脱敏失败模式挖掘**：外部用户在第三方框架中产生的失败轨迹缺少容器快照，系统先将反复出现的错误抽象为文本模式种子，在预建公开仓库湖中执行仓库适配检查（repo-fit check），确认存在真实代码触发点后构造完整 Harbor 任务（包含替代解与复现错误的陷阱），再经过**目标模型触发校准**。如果反复采样仍无法复现该错误就直接丢弃，绝不人为生硬拔高难度。
   - **工作区快照回放**：针对合规授权的内部反馈，直接把出错前的真实工作区快照恢复为 Harbor 初始容器（清洗敏感与泄露文件），原样保留仅靠轨迹日志无法重建的复杂本地依赖和构建配置。
   - *实践注意点*：论文提醒，**如果只用窄范围的靶向批次单独训练，会造成分布漂移并导致通用编码能力退化**。因此经精炼的靶向任务必须混入宽标准任务池联合训练。

3. **Mill：上下文严格隔离的四阶段自动精炼环**
   上游自动产出的候选任务仍可能存在两类错误：**FN（False Negative，假阴性）**，即合法解法因题面含糊、环境不稳定或断言过于死板而被误判失败；**FP（False Positive，假阳性）**，即错误或投机取巧的解法因测试太弱、答案泄露或存在作弊漏洞而被误判通过。

   **Mill** 锁定上游的题面 `instruction.md` 和基础镜像 `environment/` 不允许改动（保持真实性），仅允许修订判题脚本 `tests/` 以及附带的验证样例（合法替代解 `alternatives/` 与单需求陷阱 `traps/`），由三个上下文完全隔离的 Agent（Author、Solver、Reviewer）与两个固定规则模块运行四阶段闭环（图 21）：
   - **阶段 1（需求驱动编写）**：Author **先在看不到参考补丁和原测试的盲态下**，仅阅读题面与原始仓库，拆解显式和隐式需求并独立实现一个替代解；之后才打开原测试和参考补丁，整理行为断言、恢复回归测试，并为每条需求构建“仅违背该需求”的陷阱交付物。
   - **阶段 2（无 Agent 机械门禁）**：由 Harbor 判题器自动执行四项硬校验，包括参考解连续运行 2 次均通过（`=1`）、空操作必失败（`No-op=0`）、**每个陷阱必失败（压低 FP）**，以及**每个替代解必通过（压低 FN）**。任何一项不符即退回 Author 现场修复。
   - **阶段 3（盲测轨迹审计）**：派多个看不到测试的 Solver 独立解题，再由同样看不到陷阱、替代解和 Author 报告的 Reviewer 逐条回放审计，对照结构化缺陷与作弊清单（不可解题面、未来 Git 历史、构建残留、联网、篡改测试等），将每次尝试评定为 `correct`、`FN` 或 `FP`。
   - **阶段 4（规则状态机路由）**：固定规则控制器在有限轮次内将任务路由至 `clean`（直接入池）、`usable`（保存为备选版本并继续尝试迭代至 clean）、`disputed`（开新沙盒附带误判记录交由 Author 重修）或 `unsolvable`（直接淘汰）；持续无解的任务最终也会被过滤出训练池。

<div align="center">
  <img src="./images/16-m4-14-mill-refinement.png" alt="Mill 四阶段自动任务验证与精炼闭环流程" width="820">
  <p><em>图 21. Mill 精炼环详细工作流：锁定题面与基础镜像，通过 Author 盲写替代解与陷阱 → 机械硬门禁 → Solver 盲测与 Reviewer 审计 → 规则状态机路由，系统性压缩假阴性与假阳性。来源：MiniMax-M4 Technical Report, Figure 15。</em></p>
</div>

这一套流程把软件工程中的“需求评审、变异测试和红队审计”完全自动化，确保进入 RL 训练池的奖励信号干净可靠。

### 5.2 28 路领域专家并行 RL（Scale-Out）：稳定性与推理效率控制

如果把交互轮数、工具协议和奖励形态差异极大的所有任务混在单一策略里同时做 RL，不同领域的梯度会严重互相干扰。M4 采取横向展开策略：从同一个 SFT 冷启动检查点出发，在多集群上并行训练 **28 个领域专家 RL 轨道**（表 1，覆盖 7+ 个核心领域），每个轨道都可以独立定制环境、框架和奖励设计。

| 领域 | 专家数量 | 代表性专项方向 |
| :--- | :---: | :--- |
| **Coding（编程）** | 9 | Issue 修复、仓库生成、代码迁移、代码质量、**ML（Machine Learning，机器学习）**、**GPU/CUDA** 核优化、算法与系统优化、底层性能工程、智能体行为对齐 |
| **Terminal Use & Agent（终端与通用代理）** | 6 | 复杂 Shell 与 Linux 运维、企业工作流自动化、专业知识交付物、深度研究、商业仿真 |
| **Computer Use（桌面操作）** | 4 | GUI 定位、通用电脑操作、办公软件、创意软件 |
| **Design & Artifacts（设计与产物）** | 2 | 3D 生成与代码生视频；游戏开发、**SVG（Scalable Vector Graphics，可缩放矢量图形）** 与 Web 开发 |
| **Science（科学）** | 2 | 数学与科学问题求解；跨学科专家知识 |
| **Cybersecurity（网络安全）** | 1 | 代码审计、漏洞修复、逆向工程、威胁狩猎、Web3 安全、密码分析 |
| **Finance（金融）** | 2 | 股票研究、财务建模与估值、并购尽调、财税审计合规、量化风控 |
| **其他专业领域** | 2 | 法律与咨询；**IC（Integrated Circuit，集成电路）** 电路工程 |
| **总计** | **28** | **覆盖 7+ 核心领域，可按需横向扩展至数百轨道** |

基础 RL 算法采用 MiniMax 提出的 **CISPO（Clipped Importance Sampling Policy Optimization，截断重要性采样策略优化）**。与本书[第 14 章](../chapter14/chapter14_可验证奖励的强化学习.md)介绍的 **PPO（Proximal Policy Optimization）** 和 **GRPO（Group Relative Policy Optimization）** 对整个目标项做双边截断不同，CISPO 仅对重要性采样比率 $r_{i,t}(\theta) = \pi_\theta(y_{i,t}\mid x, y_{i,<t}) / \pi_{\text{roll}}(y_{i,t}\mid x, y_{i,<t})$ 施加单边上界截断与停止梯度（`sg`，即只将该系数作为标量权重乘在梯度上、不对它自身求导），并按整组轨迹总 token 数做等权归一化：

$$
J_{\text{CISPO}}(\theta) = \mathbb{E}_{x,\{y_i\}_{i=1}^G \sim \pi_{\text{roll}}}\!\left[\frac{1}{\sum_{i=1}^G |y_i|} \sum_{i=1}^G \sum_{t=1}^{|y_i|} \operatorname{sg}\!\Big(\min\big(r_{i,t}(\theta),\, c\big)\Big)\, A_{i,t}\, \log \pi_\theta(y_{i,t}\mid x, y_{i,<t})\right]
$$

为了与线上推理精度对齐并加速采样，RL 训练在 **FP4 精度**下运行。在 3T 规模落地时，报告重点拆解了两项极易影响成败的算法细节：

#### 1) 用 AdamW 的 $\varepsilon$ 阻尼 LM Head 残差漂移，以及 FP4 更新丢失修复

M4 的 RL 同样由 Muon 更新主干二维矩阵，由 AdamW 更新词嵌入、归一化层和输出头（LM Head）。写出单 token 策略梯度损失 $-A_t \log \pi_\theta(y_t \mid x, y_{<t})$ 对 LM Head 第 $k$ 行权重 $w_k$ 的梯度：

$$
g_{t,k} = -A_t\big(\mathbb{1}[y_t = k] - \pi_\theta(k \mid x, y_{<t})\big)\, h_t
$$

观察未被采样到的词（$k \ne y_t$，占词表绝大部分）：它们的梯度并非 0，而是 $A_t \pi_\theta(k \mid x, y_{<t}) h_t$。对单个低概率词而言，这一 **softmax 残差**非常小，但它遍布整个词表。如果 AdamW 的分母稳定常数 $\varepsilon$ 设得过小（例如默认值 $10^{-8}$），自适应步长 $\hat{m}_k / (\sqrt{\hat{v}_k} + \varepsilon)$ 会把这些极小的残差梯度强行放大成不可忽略的更新量，持续累积导致 LM Head、词嵌入和归一化层发生参数漂移。

M4 的处理方式非常简洁：**将 $\varepsilon$ 设定在“残差梯度尺度之上、有效学习信号梯度尺度之下”**。当 $\sqrt{\hat{v}_k} \ll \varepsilon$ 时，分母由 $\varepsilon$ 主导，直接压制微小残差更新；当 $\sqrt{\hat{v}_k} \gg \varepsilon$ 时，则正常保留自适应缩放。

另外，在 **FP4 RL** 中，FP32 主权重（master weights）上产生的小幅更新在同步量化回 FP4 时容易被直接舍入归零，导致早期训练停滞。团队给出了两种按领域实测启用的对策：**直接从高精度 SFT 主权重初始化**，或在同步到 FP4 参数时启用**随机舍入（stochastic rounding）**（按小数部分概率向上或向下取整，保证期望无偏）。

#### 2) 联合“推理长度 + 交互轮次”分位数惩罚与正负序保持

为了练出可控的五档推理努力度，M4 先参考 DeepSeek-V4.1-Flash 引入了随努力度标量 $b$ 指数衰减的惩罚系数 $k(b) = k_0 \exp(-(b - b_{\min})/\tau)$。但实验很快发现一个反直觉的副作用：**如果只惩罚思考 token 长度，模型会学会“每轮草草结束思考，但靠增加工具调用和反复试错的轮数来弥补”**，结果执行变得高度碎片化、泛化更差。

因此 M4 将效率惩罚扩展为**推理 token 总数 $\ell_{b,j}$ 与交互轮数 $n_{b,j}$ 的联合惩罚**，并加入两项严谨设计：
- **减去组内下分位数基线（解决长尾饱和）**：智能体轨迹长度呈重尾分布。如果采用绝对长度惩罚，超长轨迹全部触顶上限 $C_{\max}$、拿到相同的最大扣分，导致尾部丧失梯度信号、压不动极端长轨迹。改为减去同组 $\mathcal{G}_{x,b}$ 的经验下分位数 $q_{x,b}^\ell, q_{x,b}^n$ 后，即可重新拉开尾部差异：

$$
r_{b,j}^{\text{eff}} = -\min\!\left(C_{\max},\; k(b)\left(\frac{[\ell_{b,j} - q_{x,b}^\ell]_+}{L_{\text{norm}}} + \gamma \frac{[n_{b,j} - q_{x,b}^n]_+}{N_{\text{norm}}}\right)\right)
$$

- **严格保持正负样本排序**：效率优化绝不能让“短但做错”的样本得分超过“长但做对”的样本。对塑形奖励 $\tilde{R}_{b,j} = R_{b,j} + r_{b,j}^{\text{eff}}$，在二值任务奖励下只需约束 **$C_{\max} < 1$**，就能在数学上确保如下序关系成立：

$$
\min_{(b,j):\, R_{b,j}=1} \tilde{R}_{b,j} \;>\; \max_{(b',j'):\, R_{b',j'}=0} \tilde{R}_{b',j'}
$$

效率惩罚只在正样本内部和负样本内部微调排序，绝不颠倒对错。

如图 22 所示，加入轮次惩罚后，**模型每一轮的推理与实现变得更完整（单轮 token 反而增加），但交互总轮数大幅下降，最终整条轨迹总 token 减少约 20%**；在 DeepSWE v1.1 的两个外部编程框架上，五个努力度档位全部实现更高通过率与更少输出 token。

<div align="center">
  <img src="./images/16-m4-15-joint-penalty-pareto.png" alt="联合推理长度与轮次惩罚的训练曲线及 DeepSWE 帕累托前沿对比" width="800">
  <p><em>图 22. 单纯长度惩罚（蓝）与联合长度+轮次惩罚（橙）消融对比：(a)–(d) 联合惩罚取得更高训练奖励、交互轮数骤降、单轮输出更完整且总 token 减少约 20%；(e)–(f) 在 mini-SWE-agent 与 OpenCode 上五个努力度档位全面实现更准且更省。来源：MiniMax-M4 Technical Report, Figure 16。</em></p>
</div>

在多阶段长期训练中（图 23），团队采用“前期不加长度/轮次惩罚以全力拉升能力上限，中后期逐步引入惩罚控制成本”的节奏；同时混用多套外部 Agent 框架防止协议过拟合，对内核加速任务严格要求先通过正确性校验再给加速比奖励，对无需有状态沙盒且支持中间评分的超长程任务，还支持将中途状态存回提示词池、留待后续迭代续跑。

<div align="center">
  <img src="./images/16-m4-25-rl-training-curves.png" alt="四大代表性领域 RL 持续扩展曲线与输出长度控制" width="800">
  <p><em>图 23. DeepSWE v1.1、ProgramBench、AutomationBench 与 OSWorld v2.1 的多阶段 RL 训练曲线（实线为得分，虚线为输出长度）：中后期引入长度与轮次惩罚后，输出长度受控或回落，而得分继续攀升。来源：MiniMax-M4 Technical Report, Figure 17。</em></p>
</div>

### 5.3 多教师在策略蒸馏（MOPD，Scale-In）：无损合并 28 位领域专家

28 个领域专家训练完成后，团队采用 **MOPD（Multi-Teacher On-Policy Distillation，多教师在策略蒸馏）** 将所有专长整合回单一通用模型。

其机制非常简洁且易于扩展。**学生模型按当前策略在真实环境中采样轨迹，对应领域的冻结专家模型无需运行环境，也无需输出完整的全词表概率分布，仅通过批量 Prefill 对学生采样出的同一批 token 计算对数概率差**：

$$
\Delta_t^{(d)} = \log \pi_{E_d}(y_t \mid x, y_{<t}) - \log \pi_{\text{roll}}(y_t \mid x, y_{<t}), \qquad A_t^{(d)} = \operatorname{clip}\!\big(\Delta_t^{(d)},\, -c_A^-,\, c_A^+\big)
$$

随后直接将该截断后的稠密 token 级蒸馏优势 $A_t^{(d)}$（不做归一化、不居中、不混入结果奖励）代入 CISPO 目标进行优化：

$$
\mathcal{L}_{\text{MOPD}}(\theta) = -\mathbb{E}_{x,\{y_i\}\sim\pi_{\text{roll}}}\!\left[\frac{1}{\sum_{i=1}^G |y_i|} \sum_{i=1}^G \sum_{t=1}^{|y_i|} \operatorname{sg}\!\Big(\min\big(r_{i,t}(\theta),\, c\big)\Big)\, A_{i,t}^{(d)}\, \log \pi_\theta(y_{i,t}\mid x, y_{i,<t})\right]
$$

以下 20 行伪代码直观展示了 MOPD 的单步循环，以及为何它能无缝复用同一套 RL 基础设施：

```python
# MOPD（多教师在策略蒸馏）核心单步流程示意
for batch_prompts, domain_ids in dataloader:
    # 1. 学生模型在沙盒/外部框架中 on-policy 采样轨迹，并记录行为 logprob
    #    (在前缀阶段，按当前 horizon 截断轨迹长度)
    trajs, logp_roll = student_rollout(batch_prompts, max_horizon=current_horizon)

    # 2. 按领域 ID 路由至对应冻结专家，仅执行 batched prefill 给采样 token 打分
    #    专家无需操作沙盒，也无需传输全词表 logits
    logp_expert = []
    for traj, d in zip(trajs, domain_ids):
        logp_expert.append(expert_pool.score_prefill(expert_id=d, trajectory=traj))

    # 3. 计算 token 级 log-probability gap 并做非对称截断（不归一化、不居中）
    delta = logp_expert - logp_roll
    adv_distill = clamp(delta, min=-c_neg, max=c_pos)

    # 4. 直接复用 CISPO 目标更新学生模型（Muon 动量系数 beta=0.80）
    logp_theta = student_model.forward_logp(trajs)
    ratio = exp(logp_theta - logp_roll)
    loss = -(stop_grad(min(ratio, c_clip)) * adv_distill * logp_theta).sum() / total_tokens
    loss.backward()
    muon_adamw_step(muon_beta=0.80)
```

在 2.74T 模型和 28 个异构专家上运行 MOPD 时，团队解决了两个非常关键的优化难题：

#### 1) 为什么 MOPD 必须将 Muon 动量系数 $\beta$ 从 0.95 降至 0.80？

预训练中常用的默认 Muon 动量 $\beta = 0.95$ 拿到 MOPD 里，会出现明显的**早期过冲**并停在较差平台（平均对数概率差停在 `-0.060`，远逊于 `-0.048`）。

论文给出了透彻的数学解释。将某权重矩阵在第 $s$ 步的随机梯度分解为三部分：

$$
g_s = \mu_s^{\text{signal}} + \mu_s^{\text{bias}} + \xi_s
$$

其中 $\mu_s^{\text{signal}}$ 是随策略移动的真实学习信号，$\mu_s^{\text{bias}}$ 是微弱但持续存在的算子或工程系统偏差，$\xi_s$ 是零均值采样噪声。与离线 SFT 不同，在策略蒸馏中大量矩阵和奇异方向本身并不携带有效任务信号，理想情况下应维持在 SFT 初始值附近；但 Muon 通过 Newton–Schulz 强行把动量矩阵的活跃奇异值归一到 1（固定了每步更新总幅度）：
- 在 $\beta = 0.95$ 下，过长的平滑窗口把各向同性噪声 $\xi_s$ 压得过低，导致原本被噪声掩盖的微弱系统偏差 $\mu_s^{\text{bias}}$ 凸显出来，并被正交化放大为**相干参数漂移**；同时相邻步之间的随机游走高度相关，难以互相抵消。理论推算把 $\beta$ 从 0.95 降至 0.80 后，100 步纯噪声位移比应为 `0.466×`，而团队在 MOPD 全 64 层路由器（Router）上实测的位移比恰好是 `0.464×`，理论与实测高度吻合。
- 此外，异步采样本身带有延迟，大动量惯性一旦把学生推入劣质轨迹区域，专家只能对这些走偏的状态打分，很难把学生拉回正轨。
- 至于为何降到 `0.80` 即可、继续降到 `0.50` 没有额外收益，查看 Muon 的 Nesterov 前瞻展开式就能明白：

$$
u_s = (1-\beta) g_s + \beta m_s = (1-\beta^2) g_s + \beta^2 m_{s-1}
$$

当前步梯度 $g_s$ 的实际线性权重是 $1-\beta^2$ 而非 $1-\beta$。在 $\beta=0.80$ 时，当前步已经占到 **36% 的线性权重和 74% 的方差能量**，足以消除过冲与漂移，同时保留基础的方差平滑作用。

<div align="center">
  <img src="./images/16-m4-16-muon-beta-mopd.png" alt="MOPD 中不同 Muon 动量 beta 下的专家-学生 logprob gap 对比" width="660">
  <p><em>图 24. 不同 Muon 动量系数 β 下 MOPD 的平均专家–学生 log-probability gap 演化：β=0.95 出现严重早期过冲并陷入较差平台，降至 β=0.80 迅速恢复并收敛至最优，继续降至 0.50 无额外增益。来源：MiniMax-M4 Technical Report, Figure 18。</em></p>
</div>

#### 2) 分阶段视野扩展（Staged Horizon Expansion）：省 2.5× 以上算力且上限更高

在长程任务上做 MOPD，直观想法往往是一开始就用完整轨迹训练。但 M4 采用**分阶段视野扩展**：先在截断后的轨迹前缀上进行学生采样与专家打分，待前缀阶段收敛后，再按各领域需求逐步放开最大长度。

这种做法既大幅省算力，又显著提高了最终精度，核心原因在于避免 **OOD（Out-of-Distribution，分布外）上下文漂移**：
- 在轨迹前半段，学生访问的状态与专家自身会访问的状态非常接近，专家给出的对数概率准确、校准良好，学完前缀就能拿回大部分能力；
- 但在长程轨迹的后半段，学生前期积累的细微偏差不断放大，后续上下文对专家来说已变成 **OOD 分布外状态**。此时专家打分不再是零均值噪声，而是系统性偏差。如果一开始就做全长训练，在逐 token 平均的损失下，大量冗长的偏移尾部会稀释前期干净梯度，导致学生过早停滞。
- 先把前缀对齐后，学生进入后半段时依然贴近专家分布，此时再扩展视野补学收尾验证等长程动作，收敛速度极快。

图 25 的对比数据极具说服力：在 DeepSWE v1.1、ProgramBench 和 AutomationBench 上，**前缀阶段仅用约 10%–15% 的全长预算（GPU-hours）就闭合了 80% 以上的差距；随后扩展视野累计只花约 40% 的预算就追平甚至略超单域专家**。相比之下，从头全长训练耗费超过 **2.5× 的算力**，在 DeepSWE v1.1 和 ProgramBench 上仍未能追上专家线。

<div align="center">
  <img src="./images/16-m4-17-staged-horizon-mopd.png" alt="分阶段视野扩展与全长 MOPD 的 GPU-hours 效率对比" width="800">
  <p><em>图 25. 分阶段视野扩展（Staged Horizon Expansion）与全长 MOPD 在三个基准上的算力效率对比：前者以约 40% 预算逼近或反超专家上限，全长训练耗费 2.5× 以上算力仍明显落后。来源：MiniMax-M4 Technical Report, Figure 19。</em></p>
</div>

在多领域配比调控上，MOPD 采用自适应多阶段工作流。由于环境失败、截断过滤和轨迹长度差异，**采样频率并不等同于有效训练 token 占比**。系统持续监控基准分、对数概率差、轨迹留存率与实际 token 份额，结合专家域内增益、OOD 泛化、token 效率和学生吸收难度四项信号动态调整权重；且因为专家仅参与前向打分，新训练出的更强专家可以在阶段切换时直接替换或接入，无需推倒重来。

### 5.4 Forge 与 AFlow：支撑 2.74T 百万上下文后训练的工程底座

要在 2.74T 模型上同时驱动百万上下文多轮采样、40 多个专家打分模型以及数十种外部黑盒智能体框架，传统同步 RL 架构根本无法胜任。MiniMax 升级了后训练系统 **Forge**，并配套打造了零侵入智能体执行层 **AFlow**（图 26）。

<div align="center">
  <img src="./images/16-m4-18-forge-architecture.png" alt="Forge 后训练基础设施总体架构图" width="820">
  <p><em>图 26. Forge 总体架构：共享混布计算池（EPD 分离、P/D 原地热切换与 Fast MegaEngine 长尾快车道）、OPD 分时复用专家池、Checkpoint Service 统一存储内存平面，以及零侵入的 AFlow 执行层。来源：MiniMax-M4 Technical Report, Figure 20。</em></p>
</div>

下面拆解 Forge 中最具工程价值的五项核心机制：

#### 1) 闭环系统中的“预测式 Rollout 调度”与 5–10 秒原地 P/D 热切换

在一次 RL 迭代内，推理负载形态会发生剧烈切换：迭代伊始，新策略权重令旧 KV Cache 全部失效，全池节点必须切为 Prefill 批量重灌上下文（reprefill）；稳态多轮交互中，最优的 **P/D（Prefill/Decode，预填充/解码）** 节点比例随工具返回波次不断变化；到迭代末期，只剩少数长尾轨迹，集群并发变稀疏。

与面向未知外部流量的线上服务不同，Forge 抓住了 RL 采样的本质特征，**RL Rollout 是一个全局可控、状态透明的闭环系统**。总并发上限、每条会话所处轮次、正在执行的工具（如 `pytest` 或 `grep`）以及上下文长度全在框架掌控之中。

因此，AFlow 在执行侧维护一张 **Global Session Table（全局会话表）**，搭配基于模型的 **Unified Trajectory Predictor（统一轨迹预测器）**，每 **5 秒**向 Forge 上报两类预测：（1）当前工具调用预计多久返回、将产生多少新 token 送入 Prefill；（2）每条活跃会话预计还剩多少轮、还要生成多少 token。Forge 的 RL Scheduler 基于预测负载曲线、HBM 容量限制与切换成本模型，提前在持续波峰到达前触发 **5–10 秒原地 P/D 热切换**（两种角色的运行状态、执行图与元数据在启动时已预捕获在预留虚拟地址空间，切换时仅按需映射物理显存，几乎零额外开销，中断中的请求保留已生成前缀无缝续跑），而短暂尖峰则交由队列吸收避免频繁震荡；同时将预测最长的 Top-$K$ 长尾轨迹提早分流至低延迟 **Fast MegaEngine** 节点。

实测显示，**相比固定 P/D 比例与滞后响应式切换，预测式调度将有效 Rollout 吞吐（单位时间完成轨迹数）分别提升 51% 和 13%**。当凑满一个训练批次后，主力节点切为 Trainer 启动参数更新，剩余长尾携带 KV 状态直接迁入 Fast MegaEngine 快车道（在 **OPD，On-Policy Distillation** 模式下直接复用负载较轻的 Expert 节点）与训练半异步重叠，将 **P90 和 P99（第 90 / 第 99 百分位）的离策略滞后分别降低 37% 和 68%**。

<div align="center">
  <img src="./images/16-m4-19-predictive-scheduling.png" alt="AFlow 与 Forge RL Scheduler 协同预测式 Rollout 调度架构" width="800">
  <p><em>图 27. AFlow 与 Forge RL Scheduler 协同预测式调度：通过全局会话表与统一轨迹预测器预报工具返回波次和剩余生成长度，驱动提前 P/D 热切换与 Top-K 长尾早分流。来源：MiniMax-M4 Technical Report, Figure 22。</em></p>
</div>

#### 2) Checkpoint Service 与“1%–10% 增量专家热切换”

单次 MOPD 实验可能同时需要 **40 多个** 2.74T 垂直领域专家为学生打分。由于各领域请求量高度不均，每个专家独占一组机器会造成大片算力闲置；但如果多专家分时复用同一组节点，每次从共享文件系统重读 3T 权重会带来超过 **100 秒** 的 I/O 停顿。

**Checkpoint Service** 统一管理共享文件系统、分布式 **DRAM（Dynamic Random-Access Memory，主机动态随机存取内存）**/SSD 存储池与加速卡显存之间的权重转换与流转，预先将专家权重加载进内存池，切换时通过 RDMA 直接高速拉取切片，把 3T 模型的切换时间压缩到 **10 秒以内**。

更进一步，团队提出了 **Delta-Based Expert Hot-Switching（基于增量的专家热切换）**。既然所有领域专家都微调自同一个基座模型，彼此权重差异很小，系统预先计算并压缩这些权重增量存入内存池，体积仅为完整检查点的 **1%–10%**。切换时只需通过 RDMA 传输压缩增量并在芯片上就地解压，使内存池能够常驻更多待命专家。调度器分为两种模式（图 28），常规模式下优先切换至积压队列最长的专家；一旦 **Windowed FIFO（滑动窗口先进先出，限制异步 RL 仅在最老一条未完成样本之后的固定窗口内接纳新任务以防策略滞后）** 队头的未打分样本卡住了下一批训练，调度器会立即进入阻塞模式抢占切权重清堵。

<div align="center">
  <img src="./images/16-m4-26-expert-hot-switching.png" alt="MOPD 增量专家热切换的正常模式与队头阻塞抢占模式" width="800">
  <p><em>图 28. MOPD 增量专家热切换：(a) 正常模式下按最大队列调度并行加载分片；(b) Windowed FIFO 队头阻塞时触发抢占式切换，优先放行阻塞训练批次的样本。来源：MiniMax-M4 Technical Report, Figure 24。</em></p>
</div>

#### 3) 四项双向 Rollout–Training 协同优化

由于训练消费的正是刚采样完成的轨迹，Forge 围绕这一闭环设计了四项双向协同优化：

1. **Tree-MSA（前缀共享树训练与主路径优先打包）**：智能体在执行上下文压缩、历史改写或子代理调用时，同一轨迹的多次模型调用会共享很长的共同前缀。如果展开成独立线性样本，十万级上下文的前缀会被重复计算很多遍。**Tree-MSA** 沿 MSA2 块边界把同轨迹调用合并成前缀树，并用树掩码同时约束主分支与索引分支（确保兄弟分支上的不可见块永不被选到），前向后再按位置映射拆回计算逐调用损失，在**数学上与独立样本完全等价**的前提下消除了前缀重算。当树的总长度超过单行容量 $M$ 需要分拆时，采用**主路径优先打包**（图 29b），即优先把最长主干及其深层分叉放入第一行，仅把靠近根部的浅分叉拆出，大幅减少跨行深前缀复制，并在次级行留出连续空间容纳其他轨迹树。

<div align="center">
  <img src="./images/16-m4-20-tree-msa-packing.png" alt="Tree-MSA 前缀共享树训练与主路径优先容量感知打包示意" width="800">
  <p><em>图 29. Tree-MSA：(a) 将同一轨迹的多轮调用合并为前缀树并施加树注意力，消除共享前缀重算；(b) 主路径优先打包相比插入顺序打包显著减少跨行深前缀复制。来源：MiniMax-M4 Technical Report, Figure 25。</em></p>
</div>

2. **Rollout 驱动的双向 EPLB（Expert Parallelism Load Balancing，专家并行负载均衡）**：预训练做 MoE 均衡只能根据历史步去猜测未来负载，而 RL 训练处理的正是刚刚 Rollout 结束的那批轨迹。因此推理引擎在采样时同步记录逐 token 路由统计并回传，同步指导以下三件事（图 30）：
   - **步前跨节点 Expert Shuffle**：依据聚合计数，将过载节点上扎堆的热专家连同其优化器状态一起与轻载节点上的冷专家对调；
   - **步内逐层节点内 Expert Duplication**：把当前层的热专家权重经高带宽节点内互联流式拷入同节点空闲卡的**逐层临时缓冲区**，分担该专家的 token 批量并在反向归约梯度，用完立刻释放给下一层复用，**不增加任何常驻参数或优化器显存**；
   - **步 $n$ Rollout 静态布局更新**：向下一轮 Rollout 同步权重时，直接按上一轮统计刷新跨节点常驻专家和冗余副本槽位。
   相比无 EPLB 基线，该联合设计使**训练效率提升约 15%，Rollout Decode 吞吐提升 18%，小 EP 下 Prefill 吞吐提升 6%**。

<div align="center">
  <img src="./images/16-m4-21-rollout-eplb.png" alt="Rollout 驱动的训练与推理双向专家负载均衡（EPLB）" width="800">
  <p><em>图 30. Rollout 驱动的双向 EPLB：利用步 n−1 Rollout 的真实路由统计，同时指导训练侧的跨节点 Shuffle 与节点内临时缓冲复制，以及步 n Rollout 的静态副本布局。来源：MiniMax-M4 Technical Report, Figure 26。</em></p>
</div>

3. **在线 DSpark 联合训练与 RAR（Rollout Anchor Replay，采样锚点重放）**：随着 RL 持续更新策略，如果草稿模型保持冻结，其分布很快落后于主模型，衡量投机解码效率的 **EAL（Expected Acceptance Length，期望接受长度，即平均每步主模型验证接受的 token 数，含奖励 token）** 在 50 步内便从 4.42 跌至 4.23。但实验揭示了一个关键事实，**仅做均匀采样的在线联合训练几乎无效，曲线贴着冻结基线同步下滑**（图 31）。原因在于，真实采样中草稿模型最常在主策略**高熵（不确定性高）**的 token 位置被拒绝，而这些被拒位置正是下一段投机起草的真实起点（anchor）；均匀采样把大量监督预算浪费在了原本接受率就极高的低熵位置。引入 **RAR** 后，系统直接记录真实采样中触发的锚点位置并定向抽样监督，在相同训练预算下让 EAL 稳定维持在 **4.4–4.6**。

<div align="center">
  <img src="./images/16-m4-22-dspark-rar.png" alt="DSpark 联合训练配合 Rollout Anchor Replay 的期望接受长度演化" width="680">
  <p><em>图 31. 编程 RL 过程中 DSpark 期望接受长度（EAL）对比：冻结草稿与无 RAR 的均匀联合训练均明显衰减，启用 RAR 后稳定保持在 4.4–4.6 区间。来源：MiniMax-M4 Technical Report, Figure 27。</em></p>
</div>

4. **共享 Vision Encoder（EPD 分离）**：基于 **EPD（Encode–Prefill–Decode，编码–预填充–解码）** 三级分离，RL 期间 ViT 与投影器保持冻结，且图像前处理在推理与训练间做到逐比特对齐。专用视觉编码节点在 Rollout 期间算出的视觉嵌入直接写入全局存储池，供多轮 Prefill 与 Trainer 直接复用（未命中时将其作为流水线 Stage 0 前置远端阶段经 RDMA 流水预取），多模态 RL 端到端吞吐再提升 **4.6%**。

#### 4) 分级在线容错与 AFlow 零侵入执行层

- **约 7 秒原地拉起的在线容错**：每步异步持久化模型与优化器快照（落盘后主机内存即刻回收到 KV Cache 池），将单次故障进度损失封顶在 1 步；同步权重后，推理引擎将 HBM 权重句柄按引用交给本地常驻守护进程托管，若推理进程异常崩溃，新实例只需 **约 7 秒** 即可直接认领原 HBM 权重恢复服务，AFlow 沙盒与在途请求前缀均不丢失。若确认硬件故障，则从平时充当低优先级 Rollout 与存储贡献者的备用节点池（Standby Pool）中直接热替换节点，避免整作业重启。
- **AFlow 零侵入接入黑盒外部框架**：为让 Claude Code、Codex、OpenCode 等外部框架零改动接入 RL 并杜绝训推差异，Forge 在模型调用边界架设兼容 OpenAI 与 Anthropic **API（Application Programming Interface，应用程序编程接口）** 的统一推理网关，透明记录 token、行为 logprob 与轨迹元数据，并自动将单条轨迹内的异构请求归类为主对话、上下文压缩与辅助调用，以选择性屏蔽策略梯度。上层 AFlow 按声明式任务表示（原生兼容 Harbor/Uni-Agent）、模块化 Agent/Service 抽象与分布式多工作流运行时三层解耦。

---

## 6. 评测表现与真实场景验证

评估前沿大模型需要保持两个维度：既在公开基准上客观对账优势与差距，也在真实无脚本的开放工程任务中检验交付可靠性。

### 6.1 30 项标准基准横向对比

在默认采样配置（温度 `1.0`、`top-p=0.95`、`Max` 推理努力度）下，MiniMax-M4 在报告测试的 30 项基准中有 **27 项位居对比开源模型第一**。下表从原论文 Table 2 精选五大能力域的核心基准进行横向汇总（粗体为全场最高，下划线为开源权重最高）：

| 能力域 / 基准 | **MiniMax-M4**（开源） | Kimi K3.1 Pro（开源） | DeepSeek-V4.1-Flash（开源） | GLM-5.3（开源） | Claude Fable 5.2（闭源） | Claude Opus 5.5（闭源） | GPT-6.2 Sol（闭源） | Gemini 4 Neon（闭源） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Agentic Coding（智能体编程）** | | | | | | | | |
| FrontierCode-AA 2.0 | <u>33.0</u> | 25.5 | 28.2 | 21.6 | **48.8** | 46.9 | 44.4 | 44.4 |
| Terminal Bench 4.1 | 56.6 | **<u>68.2</u>** | 32.3 | 40.9 | 61.6 | 59.1 | 60.1 | 65.2 |
| SWE-Marathon v1.2 | <u>44.0</u> | 39.2 | 29.2 | 32.9 | **73.3** | 72.5 | 69.2 | 58.3 |
| ProgramBench | <u>40.0</u> | 31.5 | 29.1 | 19.0 | 63.5 | **65.0** | — | — |
| Code Arena (WebDev) | <u>1725.0</u> | 1682.0 | 1661.0 | 1623.0 | **1819.0** | 1818.0 | 1752.0 | 1759.0 |
| DesignArena (HTML) | <u>1440.0</u> | 1402.0 | 1361.0 | 1335.0 | 1460.0 | 1445.0 | **1466.0** | 1437.0 |
| **Research & Systems（科研与系统）** | | | | | | | | |
| FrontierCS 2 (FCI) | <u>46.6</u> | 32.0 | 26.1 | 34.0 | — | 53.0 | 52.5 | **56.3** |
| Terminal Bench Science | <u>42.9</u> | 38.1 | 12.9 | 8.1 | **74.6** | 58.7 | 68.0 | 70.5 |
| Posttrain Bench v1.2 | <u>38.2</u> | 36.5 | 30.5 | 34.5 | **44.6** | 43.8 | — | 40.6 |
| RSI-Infra Bench | <u>22.5</u> | 10.0 | 14.2 | 13.8 | — | 40.0 | 22.2 | **43.2** |
| **General Agent（通用代理）** | | | | | | | | |
| Agent Arena | <u>1194.0</u> | 1146.0 | 1104.0 | 1098.0 | **1433.0** | 1350.0 | 1217.0 | 1313.0 |
| OSWorld v2.1 | <u>80.0</u> | 79.6 | 69.3 | — | **89.3** | 81.8 | — | — |
| **Chip Engineering（芯片工程）** | | | | | | | | |
| Analog Design Bench | <u>88.7</u> | 88.0 | 77.3 | 32.7 | 96.0 | 97.3 | **100.0** | 98.7 |
| Razavi-Bench | <u>94.3</u> | 84.8 | 77.3 | — | 95.8 | **97.7** | 92.7 | 97.5 |
| **Finance & Business（金融与商业）** | | | | | | | | |
| Finance Agent v2 | <u>66.7</u> | 61.5 | 62.9 | 65.0 | **69.5** | 67.9 | 58.9 | 68.6 |
| Frontier Finance | <u>64.1</u> | 56.8 | 57.4 | — | — | 57.2 | 47.0 | **66.6** |
| YC-Bench (净资产, USD 美元) | <u>2.9M</u> | 2.4M | 1.7M | 1.6M | **3.5M** | 2.9M | 1.4M | 3.4M |

对照表中的数据可以得到三个客观结论：
- **开源阵营整体领先**：在从零重建程序的 ProgramBench（领先次佳开源 +8.5 分）、前沿计算机科研 FrontierCS 2（领先 +12.6 分）、AI 基础设施工程 RSI-Infra Bench（领先 +8.3 分）和金融全部 7 项基准中优势明显；在 **HTML（HyperText Markup Language）** 前端设计、OSWorld v2.1、模拟电路 Razavi-Bench、Frontier Finance 与 YC-Bench 上已经接近甚至局部超过部分前沿闭源模型。
- **差距依然清晰可见**：在 Terminal Bench 4.1（56.6）上落后于 Kimi K3.1 Pro（68.2）；而在超长程复杂软件工程基准上（例如 SWE-Marathon v1.2 的 44.0 对比 Claude Fable 5.2 的 73.3，以及内部 Code++ 的 50.3 对比 Claude Opus 5.5 的 86.5），开源权重模型与最顶尖闭源模型之间仍存在显著代差。
- **五档推理努力度单调可控**：如图 32 所示，从 `low` 提升至 `max`，三个基准的得分与输出 token 均严格单调递增。Code++ 提升 **+18.3 分**（耗费 1.5× token），OSWorld v2.1 提升 **+10.6 分**（1.9× token），Frontier Finance 提升 **+7.4 分**（5.7× token）。不同任务的算力边际收益差异明显，显式档位控制有助于按需权衡延迟与准确率。

<div align="center">
  <img src="./images/16-m4-23-effort-scaling.png" alt="MiniMax-M4 五档推理努力度的得分与输出长度单调扩展曲线" width="800">
  <p><em>图 32. 从 low 到 max 五档推理努力度在 Code++、OSWorld v2.1 与 Frontier Finance 上的表现：得分与输出长度均严格单调递增，且不同领域的边际 token 成本存在明显差异。来源：MiniMax-M4 Technical Report, Figure 28。</em></p>
</div>

### 6.2 真实世界复杂工程验证

原论文 Section 6.6 展示了五类基于真实物理参照或工业级工具链的端到端测试：

1. **以代码为统一接口的复合设计任务（3D / 游戏 / 代码生视频）**：
   - 3D 建模：在 Blender 中按施工手册尺寸精确建出 5 m 跨度、0.38 m 拱顶石的石拱门施工动画，并构建由 80 张穿孔卡驱动 200 根提花钩的浏览器交互式提花机模型；
   - 游戏开发：构建按真实 20 英尺/40 英尺集装箱标准尺寸匹配网格与碰撞箱的港口 **FPS（First-Person Shooter，第一人称射击游戏）** *Grey Tide*；以及基于法国国家地理研究院（IGN）激光雷达与欧洲 Copernicus 高程数据制作的勃朗峰滑雪模拟器，沿 Vallée Blanche 路线导出的 2,002 个路径点与 4 m 原始测绘高程比对，**中位绝对误差仅为 0.30 米**（图 33E）；
   - 代码生视频：依据 OpenStreetMap 地理数据重建新加坡滨海湾 75 秒七种渲染风格的连续飞行动画，并用单一物理仿真同时驱动 Blender 三轴转向架弹簧动画与画面同步叠加的位移曲线。

<div align="center">
  <img src="./images/16-m4-24-realworld-game-ski.png" alt="Grey Tide 港口 FPS 与勃朗峰滑雪模拟器真实海拔残差验证" width="780">
  <p><em>图 33. 代码驱动的真实物理参照验证：(A–B) 集装箱港区 FPS；(C–D) 基于真实测绘数据的勃朗峰滑雪模拟器；(E) 2,002 个路径点导出高程与 IGN 激光雷达原始高程高度吻合（中位误差 0.30 m）。来源：MiniMax-M4 Technical Report, Figure 30。</em></p>
</div>

2. **自动化密码分析与形式化数学证伪**（使用内部网络安全版检查点，所有目标均为非现行标准方案、减轮变体或公开竞赛挑战，且已完成负责任披露并开源验证脚本至 [MiniMax-AI/Research](https://github.com/MiniMax-AI/Research)）：
   - 在同行评审方案中，仅用 2 次加密查询构造 CAESAR 竞赛优胜方案 COLM0 的伪造攻击；在 0.06 秒内从单条签名提取后量子签名方案 SBCVOLE 全部 6 组参数的完整私钥；将美国国家安全局（NSA）分组密码 ARADI 的单核实用密钥恢复从 5 轮推进到 8 轮；
   - 在历届 NIST 候选方案中，先修复后量子加密方案 LOCKER 参考代码里的内存损坏漏洞，再将攻击线性方程组从 **42 PB（拍字节）压缩至 58 MB（兆字节）**，2 秒内攻破全部 9 组参数；在 TII McEliece 竞赛 Track-2 攻破 94 个实例（含 55 个此前未破实例），速度较先前纪录快 **6,180×–43,400×**；并证伪了 Tokareva 关于布尔 bent 函数的两个公开猜想，在定理证明器 Lean 4 中完成形式化验证。
3. **生产级开源仓库漏洞审计与风险收敛**：团队在 `rdesktop`、`proftpd`、`net-snmp`、`httpd`、`7zip`、`grafana`、`roundcubemail`、`django`、`rails`、`spring-ai` 共 10 个跨六种语言的生产仓库上建立 556 个经人工确认的真实漏洞基准（含 358 个此前未公开漏洞）。在标准 Claude Code 框架中仅给极简无引导提示，M4 单次运行（Pass@1）自主定位并修补 **48.2%**（召回率加权两倍的 $F_2 = 52.4\%$），三次独立运行（Pass@3）达到 **70.9%**。
4. **机构级真实金融交付（Finance-Last-Exam）**：在包含版本冲突与噪声的 116 文件 7,877 页原始数据室上，2 小时内自主完成 158 次模型调用，交付含 1,078 行、**3,846 条活公式（957 条跨表链接）且零公式错误**的三表 **LBO（Leveraged Buyout，杠杆收购）** 模型与假设备忘录；在 62.1 万行加拿大商业车险混杂账本上，耗时约 3 小时产出含 25 张工作表、20,815 条活公式的精算定价委员会材料包，自动剔除 24.4 万条诱饵行与 4.9 万条重复分期保费，最终已赚保费核对误差控制在 **0.05%** 以内。
5. **商业 EDA 芯片设计与 FPGA 上板闭环**：
   - 模拟芯片侧：通过华大九天 PyAether 接口直接操作原生电路数据库并联动 ALPS 仿真器，批量将 200 个开源模拟电路拓扑迁移为可自动验证的原理图；
   - 数字芯片侧：**直接从自家 MSA 论文与硬件架构规范出发**，M4 自主编写 **RTL（Register-Transfer Level，寄存器传输级硬件描述代码）** 与验证测试平台，逐比特核对黄金参考模型，查阅商业 **EDA（Electronic Design Automation，电子设计自动化）** 工具手册编写全流程脚本，驱动华大九天 7 款商业数字 EDA 工具（覆盖仿真、综合、布局布线、形式验证、静态时序分析、寄生参数提取与 **DRC/LVS** 物理版图设计规则/电路一致性检查），在 **ASAP7 7nm PDK（Process Design Kit，工艺设计套件）** 上完成百万门级物理实现；
   - 硬件实测闭环：团队将该设计烧录至 **AMD Alveo V80** 与 **VeriTiger-QV19P** 两款 **FPGA（Field-Programmable Gate Array，现场可编程门阵列）** 硬件平台，在 **100 MHz** 主频下闭合时序，逐比特通过 **4,920 万条测试向量**，执行单层 32K 上下文稀疏注意力仅耗时 **136 μs**；进一步将该 FPGA 与 GPU 部署在同一服务器，由 FPGA 跑稀疏注意力层、GPU 跑其余层，端到端运行 33.1B 参数开源音视频生成模型 MiniMax-H3，实测生成一段 960×544、5.17 秒带同步立体声的视频，验证了“基础模型设计专用硬件、硬件反哺基础模型在线推理”的工程闭环。

---

## 7. 局限性、可迁移启发与延伸阅读

技术报告 Section 7 对当前版本的短板做了比较坦诚的盘点，这些局限同样值得正在学习或研发大模型的读者对照思考：

1. **基座规模与数据归因尚有明显空间**：预训练和中期训练的数据规模及专业领域覆盖仍有较大缺口，尤其是数据清洗流水线各环节缺少细粒度的因果评估，尚未完全量化每一步过滤或改写策略对下游能力的真实贡献。
2. **与顶级闭源编程仍有代差，努力度匹配与执行一致性待提升**：在深度软件工程上距离头部闭源模型仍有差距；此外，模型仍可能出现努力度与任务难度不匹配的情况，在复杂专家任务中也偶发“交付产物与口头自述不一致”（声称满足约束但实际遗漏细节）的问题。
3. **高分电脑操作基准尚未等价于流畅日常体验**：多轮截图感知与推理的开销使不少常规任务慢于人类手动操作；在 Windows 等桌面环境下，代理仍与用户争抢键鼠输入和窗口焦点。实用化落地需要模型效率、外部框架与操作系统层面的非侵入式人机协作协同演进。
4. **多教师整合冲突与代码驱动生成的物理瓶颈**：在 MOPD 合并阶段，不同领域专家在行为习惯和推理长度上可能存在冲突，合并后的统一模型并非总能在每个领域都同时保持单域专家的最高得分与最高 token 效率；代码驱动的 3D 和视频生成在人物、动物等有机体的自然动作以及复杂多体动力学上也离工业制作级有较大距离。

### 给算法与工程实践者的四条可迁移启发

即使没有 2.74T 模型与大规模异构集群，报告中的四类设计思路依然可以直接迁移到中小规模模型与日常工程项目中：

- **低精度设计优先规避“理论上可逆但数值上脆弱”的操作**：MSA2 放弃逆旋转的 VO-RoPE、直接将 Value 限制在 192 维非旋转子空间，彻底回避了 BF16/FP8 离群通道带来的不可逆舍入误差。在设计低精度注意力或量化模块时，应优先检查前向/反向是否存在放大舍入误差的数值路径。
- **模型超参数应结合底层硬件物理粒度反推**：$B_k=16$ 对齐 4 KiB SSD 页消除读放大、$G=128$ 垫高 Roofline 计算强度、$d_h=256$ 摊薄 SFU 指数运算开销，这套从硬件访存与算子比例反推模型结构的方法在任意参数规模下都成立。
- **长程 Agent RL 可优先尝试“分轨 RL + 分阶段视野在策略蒸馏”**：即便只有三五个垂直任务域，也可以先分轨训练避免奖励与长度互相干扰，再通过 MOPD 合并；同时引入“思考长度 + 交互轮次联合分位数惩罚”与“先蒸前缀再扩视野”，往往能以不到一半的算力换取更稳定的收敛。
- **系统优化应打破阶段边界，共享跨阶段状态**：无论是功耗墙下优化上游算子能耗为下游换取更高工作频率，还是利用 RL 闭环会话表做预测式 P/D 热切换、把 Rollout 路由统计直接反馈给训练做双向 EPLB，跨模块共享全局状态往往比在单一算子内做局部微调更具收益。

### 参考资料与延伸阅读

- **原论文与官方资源**：
  - MiniMax (2026). [*MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*](https://arxiv.org/abs/2612.11484)（arXiv:2612.11484 / [HTML 版](https://arxiv.org/html/2612.11484v1)）
  - 官方 GitHub 仓库与报告 PDF：[MiniMax-AI/MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4) / [MiniMax_M4_Technical_Report.pdf](https://raw.githubusercontent.com/MiniMax-AI/MiniMax-M4/main/docs/MiniMax_M4_Technical_Report.pdf)
  - 官方发布博客：[MiniMax M4: The Intelligence Frontier Under Compute Constraints](https://www.minimax.io/blog/m4)
  - 密码分析与研究开源验证仓库：[MiniMax-AI/Research](https://github.com/MiniMax-AI/Research)
- **本书关联章节**：
  - [第 4 章 语言模型架构和训练的技术细节](../chapter4/chapter4_第四章语言模型架构和训练的技术细节.md)（MHA/MQA/MLA/DSA/CSA 与 RMSNorm/RoPE 演进）
  - [第 5 章 混合专家模型](../chapter5/chapter5_混合专家模型.md)（Token-Choice 与 Expert-Choice 路由、无辅助损失负载均衡）
  - [第 6 章 GPU 和 GPU 相关的优化](../chapter6/chapter6_第六章GPU和GPU相关的优化.md)（Roofline 模型、计算强度、FlashAttention 与显存带宽瓶颈）
  - [第 8 章 分布式训练](../chapter8/chapter8_第八章分布式训练.md)（DP/TP/PP/EP/CP 并行与 1F1B 流水线调度）
  - [第 10 章 推理](../chapter10/chapter10_推理.md)（Prefill/Decode 阶段、KV Cache、MiniMax 混合注意力演进、MTP 与投机解码）
  - [第 14 章 可验证奖励的强化学习](../chapter14/chapter14_可验证奖励的强化学习.md)（PPO、GRPO 与 **RLVR** 可验证奖励强化学习基础）
- **相关前沿论文**：
  - Lai et al. (2026a): [*MiniMax Sparse Attention*](https://arxiv.org/abs/2606.13392)（初代 MSA 原论文，开源仓库：[MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA)）
  - DeepSeek-AI (2026a): *DeepSeek-V4 Technical Report*（CSA/HCA 混合稀疏注意力与 VO-RoPE 共享 KV 位置编码方案）
  - Jordan et al. (2024) / Amsel et al. (2026): *Muon* 与 *The Polar Express*（矩阵正交化优化器）
  - Agarwal et al. (2024): *On-Policy Distillation of Language Models*（**ICLR** 2024，在策略蒸馏）
  - Zadouri et al. (2026): *FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*
  - Tao & Huang (2025): *MagiAttention* / Zhao et al. (2025): *DeepEP*
