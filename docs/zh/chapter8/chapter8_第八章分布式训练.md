# 第 8 章 分布式训练

本章聚焦大语言模型跨多机多卡的**分布式训练**，从单 GPU 吞吐优化转向超大规模模型的并行架构与系统实现。

当模型规模超出单张 GPU 的显存与算力上限时，必须将模型与数据拆分到多台机器上协同训练，并妥善应对多层级异构互联带来的通信瓶颈。本章脉络分为三个部分：

- **网络与通信基础**：分析多机多卡互联拓扑、集合通信原语及其带宽成本模型。
- **核心并行策略**：逐一拆解数据并行（含 ZeRO / FSDP）、流水线并行、张量并行、专家并行、序列并行与上下文并行，并给出组合经验法则。
- **案例与 PyTorch + NCCL 实践**：结合前沿大模型配置案例，通过基准测试与可运行的分布式代码落地核心原理。

## 1 本章学习目标

学习完本章，应该能够明白这些问题：

- 理解多机多卡并行架构的必要性，掌握集体通信操作（All‑Reduce、Broadcast、All‑Gather、Reduce‑Scatter 等）的原理与成本模型。
- 深入分析核心并行策略：数据并行（含 ZeRO/FSDP 显存优化）、模型并行（流水线并行与张量并行）等，理解各自的通信开销、内存收益与适用场景。
- 学习基于 PyTorch + NCCL 的分布式训练场景，包括集体通信的基准测试以及数据并行、张量并行、流水线并行的原理和实现。
- 了解 GPU 硬件互联层级（NVLink、NVSwitch、PCIe 等）对通信带宽的影响。

## 2 LLM网络的基础知识

### 2.1 GPU的拓展背景

<div align="center">
  <img src="./images/8-1-GPU的算力增强曲线.png" alt="8-1-GPU的算力增强曲线" width="800">
  <p><em>图 1. GPU的算力增强曲线</em></p>
</div>

尽管单卡 GPU 的算力增长极为迅速，但大语言模型参数量的膨胀速度更快。以 DeepSeek 671B 为例，其训练所需显存已达 **TB 级别**，算力需求更是天文数字，单张 GPU 无论显存容量还是计算能力都远远不够。

下图展示了截至 2022 年主流模型尺寸的指数级增长趋势：

<div align="center">
  <img src="./images/8-2-模型的尺寸变化.png" alt="8-2-模型的尺寸变化" width="800">
  <p><em>图 2. 模型的尺寸变化</em></p>
</div>

因此，训练顶尖大模型必须依赖**多机多卡并行架构**。图 1 右侧 TOP500 算力演进图表中的**橙色三角曲线**代表全球最快的超级计算机（#1，算力已突破百亿亿次 / **1 EFlop/s** 级别；最上方的绿色曲线为 TOP500 全部 500 台超算的算力总和），这正是当前大模型训练的核心基础设施。

> **核心目标**：通过多机多卡扩展，理想情况下我们期望同时获得**线性内存扩展**（可容纳的最大模型参数随 GPU 数量线性增长）和**线性计算扩展**（有效 FLOPS 随 GPU 数量线性增长）。

### 2.2 多GPU、多机并行架构

所谓的多 GPU、多机并行，即单台服务器搭载多块 GPU，同时由多台服务器协同完成训练计算。

<div align="center">
  <img src="./images/8-3-多机并行.png" alt="8-3-多机并行" width="800">
  <p><em>图 3. 多机并行</em></p>
</div>

上图引自 GPT-NeoX 论文（虽然示例硬件较旧，但层级结构同样适用于当前的 H100 集群）：单节点内 8 块 GPU 通过高速互联与 CPU 相连，底层由 **NVSwitch / NVLink** 提供极快的机内通信；而跨机通信必须经过网络交换机（图中紫色 HDR InfiniBand 链路），吞吐量通常比机内 NVLink 慢约 **8 倍**。

> **核心结论**：单机内部通信极快，而跨机通信存在显著的带宽下降与延迟上升；一旦互联规模超过特定阈值（如 256 块 GPU），跨交换机层级还可能带来进一步减速。这一硬件层级直接决定了各类并行策略的部署边界。

在深入并行策略之前，我们先回顾分布式系统中最基础的**集体通信操作**。

### 2.3 集体通讯操作

<div align="center">
  <img src="./images/8-4-集体通讯操作.png" alt="8-4-集体通讯操作" width="800">
  <p><em>图 4. 集体通讯操作</em></p>
</div>

- **All-Reduce（全归约）**：对所有节点的输入执行归约运算（如求和），再将结果完整同步到每一台机器。以常见的 Ring All-Reduce 为例，每个节点先发出本地分片参与归约、再收回最终结果，单节点通信量为 $2(\Phi - \Phi/N)$，在 $N$ 较大时近似为 **$2\Phi$**（数据量的 2 倍）。
- **Broadcast（广播）**：以节点 2 的单个输入为例，将其复制到所有其他节点，通信成本大致与输出总量成正比。
- **Reduce（归约）**：将多个节点的输入求和后，**仅发送给单个目标节点**。
- **All-Gather（全收集）**：将每个节点持有的参数分区拼接并复制到所有节点；与 All-Reduce 的“聚合计算”不同，All-Gather **只做收集、不做归约计算**。
- **Reduce-Scatter（归约分散）**：先对所有节点的数据按块执行归约计算，再将结果分块分散到各节点，使每个节点仅持有属于自己的那一部分结果。

> **核心等价关系**：**All-Reduce = Reduce-Scatter + All-Gather**，两步相加的总通信量恰好等于一次 All-Reduce（约 $2\Phi$）。这一等价关系正是后续 ZeRO 优化器实现“零额外通信成本”节省显存的理论基石——将单次 All-Reduce 拆成两步后，就能在中间插入本地参数更新等计算。

<div align="center">
  <img src="./images/8-5-归约操作.png" alt="8-5-归约操作" width="800">
  <p><em>图 5. 归约操作</em></p>
</div>

All-Gather 与 Reduce-Scatter 之所以关键，是因为它们构成了众多并行算法的底层积木。

以图 5 的四卡数据并行（GPU A/B/C/D）为例：各卡处理不同样本后需要对梯度求和并同步回全部 GPU。若将其拆分为 **Reduce-Scatter**（按行求和并将各分片分别留在 A–D）与 **All-Gather**（将分片复制到全部 GPU），在带宽受限场景下即可达到 All-Reduce 的带宽理论上限。

### 2.4 GPU和TPU

<div align="center">
  <img src="./images/8-6-GPU和TPU.png" alt="8-6-GPU和TPU" width="800">
  <p><em>图 6. GPU和TPU</em></p>
</div>

---

在集群组网层面，**GPU 与 TPU 采用了截然不同的拓扑架构**：

- **GPU 胖树（Fat-Tree）拓扑**：单节点 8 卡经 NVSwitch 全互联，节点间通过多层交换机扩展，最多约 **256 块 GPU**（约单个机柜域）可保持高速互联，超出后需经由更慢的 spine switches。胖树适合随机、不可预测的通信模式（如 MoE）。
- **TPU 环面网格（Torus）拓扑**：单颗 TPU 芯片仅与**相邻节点**极速直连，边界环绕构成 2D/3D 环面网格，拓扑极简且易于扩展。由于 Ring All-Reduce、Reduce-Scatter 等密集集体通信只需邻居间传输，TPU 环面拓扑在此类通信上效率极高，性能不逊于全互联方案。

两者也在根据现代大模型负载演进：谷歌新一代 **TPU v6e（Trillium）** 的片间互联（ICI）仍采用 **2D 环面网格（单 Pod 最多 256 芯片）**，跨 Pod 扩展则依托数据中心网络（Jupiter DCN）。针对不规则的 MoE All-to-All 通信，环面拓扑需结合编译器映射或更大规模的可重构光交换（OCS）来缓解多跳延迟。

**极端硬件权衡：华为 CloudMatrix 384（昇腾 910C）**

华为昇腾 910C 的单芯片算力弱于 NVIDIA Blackwell（GB200），但 CloudMatrix 384 通过全光交换将 **384 颗芯片**全互联为超节点，以规模扩张弥补单芯片差距（总 BF16 算力约为 72 卡 GB200 NVL72 的 **1.7 倍**）。

其代价是整系统总功耗达到 GB200 NVL72 的约 **3.9 倍**（折合每 FLOP 功耗约 **2.3 倍**）。这体现了“以规模与功耗换算力和互联”的极端工程权衡，与 Groq 用全 SRAM 造芯片的思路异曲同工。

---

## 3 核心并行策略

要在大规模集群上高效训练超大模型，需要重点协调三种并行维度：

- **数据并行（Data Parallelism）**：在多张 GPU 间复制模型参数，将训练批次切分到不同设备分别计算梯度。
- **模型并行（Model Parallelism）**：当单卡放不下完整模型参数时，将模型本身切分到多张 GPU 上协同计算。
- **激活并行（Activation Parallelism）**：随着模型宽度与序列长度增长，激活显存同样会成为瓶颈，必须对激活值进行分片管理（如序列并行、上下文并行）。

当这三种策略协同工作时，我们才能在超大规模集群上实现稳定的计算与显存扩展。

### 3.1 数据并行（Data Parallelism）

数据并行的核心思想是**复制模型、分片数据批次**，其数学起点是最朴素的随机梯度下降（SGD）：

$$
\theta_{t+1} = \theta_t - \eta \sum_{i=1}^{B} \nabla f(x_i)
$$

其中 $\theta_t$ 与 $\theta_{t+1}$ 分别为当前与更新后的参数，$\eta$ 为学习率，$B$ 为批量大小（Batch size），$\nabla f(x_i)$ 为样本 $x_i$ 处的梯度。

在最基础的数据并行中，批次 $B$ 被均分到 $M$ 台设备（每张 GPU 处理 $B/M$ 个样本）。各设备计算局部梯度后，在参数更新前通过一次 All-Reduce 同步全部梯度，随后各自执行相同的参数更新。

> **核心权衡**：数据并行在批次足够大时可以充分饱和算力，并将每次迭代约 **$2\Psi$**（2 倍参数量）的 All-Reduce 通信开销掩盖在计算背后；但它完全没有优化显存——每张卡都必须保存完整的参数、梯度与优化器状态。

<div align="center">
  <img src="./images/8-7-朴素数据并行中的内存使用情况.png" alt="8-7-朴素数据并行中的内存使用情况" width="800">
  <p><em>图 7. 朴素数据并行中的内存使用情况</em></p>
</div>

在 FP16/BF16 混合精度 + Adam 训练下，每张卡上每个参数约需 **16 字节**显存（包含 5 个参数量级的张量，总显存相当于 BF16 权重本身的 8 倍或 FP32 权重的 4 倍）：

| 状态组件 | 数值精度 | 每参数显存 | 作用说明 |
| :--- | :---: | :---: | :--- |
| 模型参数（Weights） | FP16 / BF16 | 2 字节 | 前向与反向矩阵运算权重 |
| 梯度（Gradients） | FP16 / BF16 | 2 字节 | 反向传播得到的参数导数 |
| 主权重（Master Weights） | FP32 | 4 字节 | 混合精度更新中维持数值稳定性 |
| Adam 一阶矩（Momentum） | FP32 | 4 字节 | 记录历史梯度的指数移动平均 |
| Adam 二阶矩（Variance） | FP32 | 4 字节 | 记录历史梯度方差估计 |
| **合计（5 个参数量级张量）** | **混合精度** | **16 字节** | **其中优化器状态独占 $K=12$ 字节（75%）** |

#### ZeRO：消除数据并行的显存冗余

<div align="center">
  <img src="./images/8-8-ZeRO示意图.png" alt="8-8-ZeRO示意图" width="800">
  <p><em>图 8. ZeRO示意图</em></p>
</div>

上图中蓝色为参数、橙色为梯度、绿色为优化器状态。可以看到，**Adam 优化器状态占据了模型状态显存的绝对大头**（远超参数与梯度本身）。以 64 张卡训练 75 亿（7.5B）参数模型为例，朴素数据并行在每张卡上都要复制 120 GB 状态，冗余极其严重。

<div align="center">
  <img src="./images/8-9-优化器状态分片.png" alt="8-9-优化器状态分片" width="800">
  <p><em>图 9. 优化器状态分片</em></p>
</div>

ZeRO 的核心洞察是：并非每张卡都需要保存全部状态。以 7.5B 模型、64 卡集群为例，逐步扩大分片范围可带来数量级的单卡显存下降（优化器状态含 4 字节 FP32 主权重与一/二阶矩，共 $K=12$ 字节/参数）：

- **ZeRO-1（$P_{os}$，分片优化器状态）**：单卡显存从 **120 GB 降至 31.4 GB**。
- **ZeRO-2（$P_{os+g}$，再分片梯度）**：单卡显存进一步压至 **16.6 GB**。
- **ZeRO-3（$P_{os+g+p}$，全量分片参数）**：单卡显存极致降至 **1.9 GB**（64 卡总显存恰好等于无冗余的 120 GB）。

##### ZeRO 阶段 1：优化器状态分片

<div align="center">
  <img src="./images/8-10-ZeRO工作阶段1.png" alt="8-10-ZeRO工作阶段1" width="800">
  <p><em>图 10. ZeRO工作阶段1</em></p>
</div>

以 GPU 0 到 3（共 4 张 GPU）为例，ZeRO-1 的单步训练分为四步：

1. **各自前反向计算**：每张 GPU 处理不同的数据微批次，独立计算完整梯度。
2. **梯度 Reduce-Scatter**：对梯度执行 Reduce-Scatter，使每张 GPU 仅归约并保留自己所负责参数分片（例如 GPU 0 负责前 1/4 参数）的完整聚合梯度。
3. **本地参数更新**：每张 GPU 结合自己持有的该分片优化器状态与聚合梯度，完成局部参数更新。
4. **参数 All-Gather**：通过一次 All-Gather 将各卡更新后的参数分片同步回全部节点，为下一步前向传播做好准备。

> **核心结论**：由于 `Reduce-Scatter + All-Gather` 的总通信量恰好等于一次 `All-Reduce`（均为 $2\Psi$），ZeRO-1 在**不增加任何通信量**的前提下完成了优化器状态分片，几乎实现了“免费”的显存节省。

##### ZeRO 阶段 2：梯度与优化器状态分片

<div align="center">
  <img src="./images/8-11-ZeRO工作阶段2.png" alt="8-11-ZeRO工作阶段2" width="800">
  <p><em>图 11. ZeRO工作阶段2</em></p>
</div>

ZeRO-2 进一步将**梯度分片**（各卡保留完整参数 + 分片梯度 + 分片优化器状态），避免单卡在反向传播中累计保存所有层的梯度。

<div align="center">
  <img src="./images/8-12-ZeRO工作阶段2的工作流程.png" alt="8-12-ZeRO工作阶段2的工作流程" width="800">
  <p><em>图 12. 8-12-ZeRO工作阶段2的工作流程</em></p>
</div>

其反向执行流程采用“边算边传、用完即放”的策略：

- **逐层即时归约**：沿计算图反向传播时，每当完成某一层的梯度计算，就立即调用归约操作将其发送到负责该分片的目标 GPU（例如发往 2 号 GPU）。
- **即时释放显存**：非负责节点（如 0、1、3 号 GPU）无需保留该层梯度，传输后即可立刻释放对应显存。
- **本地更新与同步**：反向结束后，每张卡已持有各自参数分片的完整归约梯度与优化器状态，本地更新后再经 All-Gather 同步参数。

尽管逐层/分桶同步会引入少量调度开销，但每次仅传输分片梯度，**总通信量仍维持在 $2\Psi$**，实现依然简洁直观。

##### ZeRO 阶段 3：全量分片与 FSDP

<div align="center">
  <img src="./images/8-13-ZeRO工作阶段3.png" alt="8-13-ZeRO工作阶段3" width="800">
  <p><em>图 13. ZeRO工作阶段3</em></p>
</div>

ZeRO-3 将**参数本身**也按 GPU 数量均分，实现最大程度的模型状态显存节省。PyTorch 中的 **FSDP（全分片数据并行）** 本质上就是 ZeRO-3 的系统实现。

其核心思路是在遍历前向与反向计算图时，按层动态请求完整权重、算完即释放，并通过**通信与计算重叠**把额外通信延迟压到极低。

<div align="center">
  <img src="./images/8-14-FSDP的原理.png" alt="8-14-FSDP的原理" width="800">
  <p><em>图 14. FSDP的原理</em></p>
</div>

具体而言，单层参数在每个训练步中会经历三次集合通信：

- **前向 All-Gather**：计算某一层前，按需从各卡收集完整权重；完成该层前向后立即释放非本地权重（但前向激活值仍需驻留显存）。
- **反向 All-Gather**：反向计算该层前，再次按需收集完整权重以计算梯度，算完后立即释放权重。
- **反向 Reduce-Scatter**：将计算出的局部梯度归约并分片回各负责节点，随即释放多余梯度；各节点在本地更新所属参数分片即可，**更新后无需再次同步完整参数**。

与 ZeRO-2 相比，ZeRO-3 多了一次按需参数收集，总通信量从 $2\Psi$ 增至 **$3\Psi$**。但 FSDP 实际运行效率极高，秘诀在于后台预取机制：

<div align="center">
  <img src="./images/8-15-FSDP的实际工作情况.png" alt="8-15-FSDP的实际工作情况" width="800">
  <p><em>图 15. FSDP的实际工作情况</em></p>
</div>

以图 15 的计算图 $y = (W_1 \cdot W_0 + W_2 \cdot W_0) x$（$x$ 为输入，$y$ 为输出）为例，CPU 调度器会超前于 GPU 派发异步通信与计算指令，形成多流流水线：

- **前向预取与复用**：先执行 `All-Gather 0` 获取 $W_0$ 并启动 `FWD 0`；与此同时后台已同步预取 $W_1$（`All-Gather 1`），后续再并行预取 $W_2$。由于 $W_0$ 被复用两次，中间无需重复通信；每层算完即释放（黄色区块）。
- **反向提前就绪**：`FWD 2` 结束时，反向所需的 `All-Gather 2` 已提前完成，可直接无缝进入 `BWD 2` 与 `BWD 0`。
- **实际代价与显存缓冲区**：尽管理论通信量增至 **$3\Psi$**，通信与计算的重叠让实际吞吐损失通常仅为 **10%–20%**。不过，预取权重需要额外的临时缓冲区，且上述过程尚未削减持续驻留的**激活值显存**。

##### DDP 与 ZeRO 各阶段对比总结

| 策略 | 分片对象 | 单卡显存（7.5B / 64 卡） | 通信量与同步时机 |
| :--- | :--- | :---: | :--- |
| **朴素 DDP** | 无（全量复制） | 120 GB（$16\Psi$） | $2\Psi$；反向结束后 All-Reduce，无显存扩展 |
| **ZeRO-1**（$P_{os}$） | 优化器状态 | 31.4 GB（$4\Psi + 12\Psi/N_d$） | $2\Psi$；Reduce-Scatter + 更新后 All-Gather，几乎零额外开销 |
| **ZeRO-2**（$P_{os+g}$） | 优化器状态 + 梯度 | 16.6 GB（$2\Psi + 14\Psi/N_d$） | $2\Psi$；反向逐层/分桶归约并实时释放梯度，少量调度开销 |
| **ZeRO-3 / FSDP**（$P_{os+g+p}$） | 优化器状态 + 梯度 + 参数 | 1.9 GB（$16\Psi/N_d$） | $3\Psi$；前反向按需 All-Gather + 反向 Reduce-Scatter，靠预取隐藏延迟 |

从工程角度看，ZeRO/FSDP 最大的魅力在于**对模型架构几乎无侵入性**——只需用封装器包裹任意神经网络即可完成并行化，无需手工改写网络内部结构。即便在网络带宽相对有限的环境下，配合通信重叠依然表现稳健。

<div align="center">
  <img src="./images/8-16-ZeRO的实际工作情况.png" alt="8-16-ZeRO的实际工作情况" width="800">
  <p><em>图 16. ZeRO的实际工作情况</em></p>
</div>

图 16 展示了 8 块 A100（80 GB）单节点上的实测扩展能力：朴素基线仅能勉强容纳约 **60 亿（6B）** 参数模型，而启用 ZeRO-3 后可承载约 **500 亿（50B）** 参数模型，显存承载力提升近一个数量级。

#### 数据并行的根本局限：临界批次大小与显存下界

<div align="center">
  <img src="./images/8-17-批次大小存在边际效益.png" alt="8-17-批次大小存在边际效益" width="800">
  <p><em>图 17. 批次大小存在边际效益</em></p>
</div>

尽管 ZeRO 极大拓展了数据并行的能力边界，但数据并行仍面临两项根本制约：

- **临界批次大小（Critical Batch Size）**：由于每台设备**至少**需要处理 1 个样本，数据并行度无法超过全局批次大小（例如全局批次为 8 时，DP 最多只能开到 8）。OpenAI 的经典研究表明，一旦批次大小超过临界点，新增样本的优化收益会急剧递减——低于临界点时增大批次能有效降低梯度噪声，超过后瓶颈则变为**梯度更新步数**而非方差缩减。因此，全局批次大小是一种必须被多种并行策略共享的**有限资源**，不能无限制分配给数据并行。
- **固有显存下界与激活瓶颈**：ZeRO-1 与 ZeRO-2 未对参数分片，单卡模型状态分别存在 $4\Psi$ 与 $2\Psi$ 的下界；ZeRO-3 虽完全分片参数，但通信量升至 $3\Psi$。更重要的是，**所有数据并行变体都无法减少单卡的激活值显存**。

为了在不依赖扩大批次的前提下同时拆分参数与激活显存，我们必须转向**模型并行**——与 ZeRO-3 同样将参数分布到多张 GPU 上，但节点间传递的是**激活值**而非完整参数；当激活值远小于参数体积时，这会带来显著的通信与显存优势。

---

### 3.2 模型并行（Model Parallelism）

模型并行的核心思想同样是将参数分布到多张 GPU 上（类似 ZeRO-3），但设备间传递的是**激活值**而非完整参数。下面依次介绍四种关键的模型与激活切分策略：流水线并行、张量并行、专家并行与序列并行。

#### 流水线并行（Pipeline Parallelism）

<div align="center">
  <img src="./images/8-18-逐层并行.png" alt="8-18-逐层并行" width="800">
  <p><em>图 18. 逐层并行</em></p>
</div>

**流水线并行**是最直观的模型切分方式：按深度（层边界）将网络切分到不同 GPU，前向时依次向后传递激活值，反向时再从末级向首级回传梯度。

<div align="center">
  <img src="./images/8-19-层状并行的问题.png" alt="8-19-层状并行的问题" width="800">
  <p><em>图 19. 层状并行的问题</em></p>
</div>

然而，朴素逐层并行存在致命的利用率缺陷：在单样本串行执行下，下游 GPU 必须苦等上游算完才能启动，导致大量空白闲置期（“气泡”）。全流程中每张 GPU 的有效工作时间仅占 $1/n$——即便堆叠 4 块 GPU，总吞吐也几乎与单卡无异。

<div align="center">
  <img src="./images/8-20-流水线架构.png" alt="8-20-流水线架构" width="800">
  <p><em>图 20. 流水线架构</em></p>
</div>

为填补空档，**微批次流水线**将一个批次进一步拆分为 $m$ 个微批次（如图 20 中 $n_{\text{micro}}=4$）：第 1 块 GPU 算完第 1 个微批次后，立即将激活值发往第 2 块 GPU，同时自身立刻启动第 2 个微批次的计算，使各阶段并行运转。

假设流水线有 $p$ 个阶段、$m$ 个微批次，则**气泡时间与有效计算时间之比**为 $\frac{p-1}{m}$（占总时间比例为 $\frac{p-1}{m+p-1}$）。阶段越多气泡越大，必须依靠足够多的微批次来稀释——这再次印证了批次大小是 DP 与 PP 共享的有限资源。

尽管流水线并行（PP）因阶段依赖引入气泡，实际系统中仍广泛将其作为 DP 与 TP 的重要补充，核心在于其在显存与通信上的权衡：

- **显存互补**：PP 按层切分参数与该层激活，与 ZeRO 等纯参数分片策略天然互补。
- **点对点低通信开销**：PP 仅在相邻阶段间点对点传递少量边界激活值，避开了 DP/TP 的大规模全局 All-Reduce，对网络拓扑相对不敏感（在跨机低带宽环境下扩展性极佳）。

> **集群部署经验**：在 TPU（如 Google TPU v4）的高带宽环形/网格互联上，DP 与 TP 更容易高效扩展；而在跨机互联带宽相对受限的 GPU 集群中，工程上通常采用**节点内做 TP（利用 NVLink）+ 节点间做 PP（削减跨节点全局通信）**，并在外层叠加 DP，以平衡显存、通信与利用率。

<div align="center">
  <img src="./images/8-21-批次尺寸和利用率关系.png" alt="8-21-批次尺寸和利用率关系" width="800">
  <p><em>图 21. 批次尺寸和利用率关系</em></p>
</div>

图 21 展示了 NVIDIA 论文中的实测数据：当批次尺寸仅为 8 时，随流水线阶段增加，单卡利用率急剧下滑；而当批次尺寸增至 128 时，即便扩展至更大流水线规模仍能维持较高利用率，直观印证了大微批次数对掩盖气泡的关键作用。

##### 1F1B 调度策略（One Forward, One Backward）

<div align="center">
  <img src="./images/8-22-其他的流水线策略.png" alt="8-22-其他的流水线策略" width="800">
  <p><em>图 22. 其他的流水线策略</em></p>
</div>

朴素微批次调度（**GPipe**）要求设备先跑完全部 $M$ 个微批次的前向，再统一启动反向。这会导致所有微批次的中间激活必须全程滞留在显存中——峰值激活显存随 $M$ 线性膨胀（$O(M)$），极易触发显存溢出；同时首尾仍存在总计 $(P-1)(t_f+t_b)$ 的流水线气泡。

**1F1B**（又称 PipeDream-Flush，源自 PipeDream 系列工作并被 Megatron-LM 采用）通过让前向与反向交替执行来破解显存爆炸。

> **核心洞察**：尽早启动反向传播，使已产生的前向激活尽早被消费并释放，从而将峰值激活显存从 **$O(M)$** 压缩至 **$O(P)$**。

设共有 $P$ 个流水线阶段、$M$ 个微批次，第 $i$ 个设备（$i \in \{0, \dots, P-1\}$）按三个阶段运行：

1. **预热阶段**：先连续执行 $(P - i - 1)$ 次前向计算以填满流水线（末级设备 $i = P-1$ 无需预热，首级设备 $i = 0$ 预热 $P-1$ 次）。
2. **稳态阶段**：进入“一次前向 + 一次反向”的交替节奏；每生成一份新激活，便立刻消费并释放一份旧激活，使设备同时驻留的激活数恒定在 **$(P - i)$** 份，与总微批次数 $M$ 无关。
3. **冷却阶段**：全部前向结束后，执行剩余的反向传播直至清空流水线。

需要注意的是，在相同的 $P$ 与 $M$ 下，**标准（非交错）1F1B 与 GPipe 的气泡总时长完全相同**，仍为 $(P-1)(t_f+t_b)$（气泡与有效计算之比仍为 $(P-1)/M$）。

这是因为在每个同步更新周期（flush）的预热与冷却期，跨 $P$ 个阶段的串行依赖必然产生固定气泡，即便前反向耗时完全相等也无法消除。要进一步压缩气泡，必须转向**交错 1F1B（Interleaved 1F1B）**或**零气泡流水线**。

##### 零气泡流水线与 DualPipe

<div align="center">
  <img src="./images/8-23-零气泡流水线技术.png" alt="8-23-零气泡流水线技术" width="800">
  <p><em>图 23. 零气泡流水线技术</em></p>
</div>

**零气泡流水线**（Zero Bubble Pipeline Parallelism，Qi et al., 2024）的突破在于将反向传播进一步拆解为两个独立子任务（见图 23 左下 MLP 示例中的 $F$、$B$、$W$）：

- **$B$（激活梯度传播）**：根据上游传回的损失导数计算对本层输入 $x$ 的梯度，存在严格的跨阶段序列依赖，必须尽早按序回传。
- **$W$（权重梯度计算）**：虽然依赖同微批次的前向激活 $x$ 与本层 $B$ 产出的激活梯度 $\nabla_z L$，但它属于叶节点计算、**没有下游阶段依赖**，只要在对应 $B$ 之后、优化器更新之前的任意空闲时段执行即可。

从图 23 右侧可以看到，在 1F1B 调度基础上优先推进存在跨阶段依赖的 $F$ 与 $B$，并将可延迟的 $W$ 精准塞入原本空白的气泡时段，几乎可以将设备利用率推至接近零气泡。DeepSeek-V3 提出的 **DualPipe**（双向流水线，从两端同时送入微批次）同样借鉴了 $B/W$ 拆分来深度重叠计算与通信。

| 调度策略 | 峰值激活显存 | 气泡比例 / 特征 | 核心特点与代价 |
| :--- | :---: | :---: | :--- |
| **GPipe** | $O(M)$（全微批缓存） | $\frac{P-1}{M+P-1}$（气泡/计算 $= \frac{P-1}{M}$） | 先全前向再全反向，大微批下易显存爆炸 |
| **1F1B（PipeDream-Flush）** | $O(P)$（第 $i$ 级仅存 $P-i$ 份） | 与 GPipe 相同：$\frac{P-1}{M+P-1}$ | 预热-稳态-冷却交替释放激活，气泡总量未减 |
| **交错 1F1B（Interleaved）** | 略高于 1F1B | 按虚拟阶段数 $v$ 缩小至约 $1/v$ | 每卡负责多个不连续子层，以略增通信换低气泡 |
| **零气泡（Zero-Bubble）** | 接近 1F1B 级别 | 趋近于 0 | 拆分反向为 $B$ 与 $W$，将无下游依赖的 $W$ 填入气泡 |
| **DualPipe（DeepSeek-V3）** | 略增（双向缓存） | 极低（兼顾通信隐藏） | 双向送入微批次 + $B/W$ 拆分，工程实现极复杂 |

虽然原理图看起来清晰，但流水线并行的系统实现复杂度极高——业内甚至流传过某前沿实验室训练大模型时全团队仅两人彻底吃透其 PP 基础设施、一人离职后整个底座只剩一人支撑的真实趣闻。

#### 张量并行（Tensor Parallelism）

与流水线并行相比，**张量并行**无需面对复杂的跨阶段气泡调度，且应用更为广泛。大模型绝大多数参数与算力集中在矩阵乘法上，流水线并行沿**网络深度（层）**切分，而张量并行沿**矩阵宽度（隐藏维度）**将大矩阵拆分为子矩阵并行计算。

<div align="center">
  <img src="./images/8-24-矩阵乘法分割示例.png" alt="8-24-矩阵乘法分割示例" width="800">
  <p><em>图 24. 矩阵乘法分割示例</em></p>
</div>

如图 24 所示，对于 $X \cdot A = Y$，可将矩阵分块到不同设备上分别相乘，再通过部分和归约得到完整结果。下面以经典 Transformer 的两层 MLP 为例观察同步机制：

<div align="center">
  <img src="./images/8-25-MLP示例.png" alt="8-25-MLP示例" width="800">
  <p><em>图 25. MLP示例</em></p>
</div>

目标计算为 $Y = \text{GeLU}(X \cdot A)$ 与 $Z = \text{dropout}(Y \cdot B)$。将第一个权重按列切分为 $A_1, A_2$，第二个权重按行切分为 $B_1, B_2$，在两个同步点 $f$ 和 $g$ 之间形成严格的对偶关系：

- **前向传播**：同步点 $f$ 为 **Identity**（将输入 $X$ 复制给各卡），各卡独立计算 $Y_i = \text{GeLU}(X \cdot A_i)$ 及局部输出 $Y_i \cdot B_i$；同步点 $g$ 执行 **All-Reduce** 对局部结果求和，得到完整输出 $Z$。
- **反向传播**：角色完全反转——同步点 $g$ 变为 **Identity**（梯度直接沿两条路径回传），计算到 $f$ 处时再执行 **All-Reduce** 聚合两条路径传回的输入梯度。

> **核心对偶性**：单个 MLP 子块在前向和反向各需 **1 次 All-Reduce**（共 2 次）；在标准 Transformer 层（含注意力与 MLP 两个子块）中，单次前向 + 反向传播共需执行 **4 次 All-Reduce**，每层总通信量高达约 **$8\frac{t-1}{t}bsh$**（约 8 倍残差激活值）。

<div align="center">
  <img src="./images/8-26-张量并行的条件.png" alt="8-26-张量并行的条件" width="800">
  <p><em>图 26. 张量并行的条件</em></p>
</div>

高昂的同步通信量决定了张量并行必须运行在**低延迟、高带宽互联**（如单机 NVLink / NVSwitch）之上。图 26 给出的 Hugging Face 实测吞吐曲线清晰揭示了这一硬件边界：

- **单机 8 卡以内**：TP 从 2 增至 4、再从 4 增至 8 时，每次翻倍单卡吞吐仅下降约 **11%–12%**（TP=8 较 TP=2 累计下降约 22%），代价完全可接受。
- **跨机扩展（> 8 卡）**：一旦跨越机内 NVLink 边界，16 卡相对 8 卡吞吐骤降 **42.7%**，32 卡相对 16 卡**再降 65.6%**。

相比流水线并行，张量并行的突出优势在于**没有气泡、不消耗全局批次大小**，且代码改造成本相对可控；缺点则是每层高达 8 倍激活值的 All-Reduce 通信量（而 PP 仅需相邻阶段点对点传输单份激活）。

因此，工程界形成了一条通用组合法则：**单机内优先使用张量并行（通常 TP = 2 到 8，偶见 16），跨机则叠加流水线并行与数据并行**。只有当单机内存不足以容纳模型时才引入 PP（极少数例外如 DeepSeek-V3 放弃了 TP 而以大规模 EP + PP 替代）；若模型单机可装下，直接用 DP + TP 甚至纯 FSDP 即可。

#### 专家并行（Expert Parallelism）

在混合专家（MoE）模型中，**专家并行（EP）** 与张量并行同样拆分 MLP 层，但二者存在两项本质差异：

- **切分粒度不同**：TP 将单个大矩阵切碎到多卡，切分过细会导致 GEMM 算子尺寸过小、GPU 利用率暴跌；EP 则让每个专家保持完整的 MLP 矩阵，维持高计算效率。
- **路由天然契合**：MoE 本就需要将 token 路由至对应专家，EP 直接把 token 发送给目标设备上的专家计算，比 TP 搬运稠密大块激活自然得多。

> **工程建议**：NVIDIA Megatron 官方并行指南明确建议——在 MoE 模型中，**专家并行应优先于张量并行（EP over TP）**。

**通信模式与专用底层库**

EP 的通信模式为 **All-to-All**：每层 MoE 需按路由表将 token 分发至对应专家所在设备，计算后再回收结果。全流程对尾延迟极其敏感，所有设备必须等 token 到齐才能计算。业界为此打造了专用通信库：

- **DeepSeek DeepEP**：DeepSeek 为 V3 开源的 MoE 通信库，深入底层 GPU 网络原语；为榨干性能，它甚至使用了 PTX（NVIDIA GPU 虚拟指令集，非底层 SASS 机器码）中一种“未定义行为”用法——利用公开的只读加载指令 `ld.global.nc.L1::no_allocate.L2::256B` 读取易变数据（提供编译选项可关闭该优化）。
- **NVIDIA Hybrid EP**：NVIDIA 推出的底层通信库，在硬件层高效支持专家分发与合并。

**DP/EP 副本约束与注意力/MLP 解耦**

早期框架常强制数据并行副本与专家分片完全重合（例如 DP=8 时将 8 个专家一对一绑在这 8 个副本上），这会直接锁死 EP 的最大扩展规模，现代框架正逐步将其解耦。

此外，MoE 仅替换 MLP 而保留了稠密注意力层：注意力需要较高 TP 来分摊开销，但 MoE 同时开高 TP 与高 EP 会把矩阵切得过碎。为此，前沿模型普遍采用**解耦并行策略**——为注意力层配置较高 TP，而为 MoE 层采用极低 TP 甚至完全不用 TP（由 EP 主导）。

#### 序列并行（Sequence Parallelism）

<div align="center">
  <img src="./images/8-27-内存小结.png" alt="8-27-内存小结" width="800">
  <p><em>图 27. 内存小结</em></p>
</div>

至此我们已系统优化了参数、梯度与优化器状态，但训练中的显存占用是高度动态的（见图 27）：前向传播时激活值不断累积，进入反向传播后激活逐步释放、同时梯度开始累积——**显存峰值往往出现在反向初期（旧激活尚未清空、新梯度持续增长）**。

<div align="center">
  <img src="./images/8-28-激活内存的使用.png" alt="8-28-激活内存的使用" width="800">
  <p><em>图 28. 激活内存的使用</em></p>
</div>

图 28 来自 NVIDIA 论文：随着模型持续增大，即便用激进的 TP 与 PP 将参数和优化器状态压平，**激活显存仍在不断攀升**，因为部分非矩阵运算并未被张量并行分片。

在未做并行和重计算时，标准 Transformer **每层激活显存**（16-bit 精度，单位：字节）可由以下经验公式估算：

$$
\text{每层激活内存} = sbh \left(34 + 5 \frac{as}{h}\right)
$$

其中各符号含义如下：
- $a$：注意力头数（number of attention heads），$b$：微批次大小（microbatch size），$h$：隐藏层维度（hidden dimension size）
- $L$：Transformer 层数（number of transformer layers），$p$：流水线并行大小（pipeline parallel size）
- $s$：序列长度（sequence length），$t$：张量并行大小（tensor parallel size），$v$：词表大小（vocabulary size）

展开该公式可以看出清晰的物理结构：左侧 $34sbh$ 来自注意力线性投影、MLP 及逐点运算，与残差维度 $h$ 成正比；右侧展开为 $5as^2b$（$h$ 被约去），对应注意力机制中 softmax 与 dropout 的序列长度二次项——这一项可通过 **FlashAttention 与选择性激活重计算**大幅消除。

若仅启用张量并行（切分注意力与 MLP 矩阵运算），每层激活显存变为：

$$
\text{Activations memory per layer} = sbh \left(10 + \frac{24}{t} + 5\frac{as}{ht}\right)
$$

可以看到，尽管大部分激活成功除以了 $t$，仍残留一个无法随 $t$ 缩减的 **$10sbh$ 常量项**——它正是 LayerNorm、Dropout 及注意力/MLP 输入等非矩阵逐点操作所占用的显存。

<div align="center">
  <img src="./images/8-29-序列并行.png" alt="8-29-序列并行" width="800">
  <p><em>图 29. 序列并行</em></p>
</div>

**序列并行（Sequence Parallelism, SP）** 正是针对这最后的 $10sbh$ 逐点操作（LayerNorm、Dropout 等在序列不同位置上彼此独立）：将其沿序列维度切分到 $t$ 张卡上，并在序列并行区与张量并行区边界引入一对共轭算子 $g$ 与 $\bar{g}$：

- **前向传播**：进入张量并行区（$g$）执行 **All-Gather** 汇集完整序列供矩阵运算；离开张量并行区（$\bar{g}$）执行 **Reduce-Scatter** 聚合部分和并重新按序列分片给 Dropout/LayerNorm。
- **反向传播**：两个算子严格互换——$\bar{g}$ 变为 **All-Gather**，$g$ 变为 **Reduce-Scatter**。

由于 `All-Gather + Reduce-Scatter` 与原本张量并行的 `All-Reduce` 通信量完全一致，序列并行实现了**零额外通信开销**的逐点激活分片。

<div align="center">
  <img src="./images/8-30-序列并行2.png" alt="8-30-序列并行2" width="800">
  <p><em>图 30. 序列并行2</em></p>
</div>

综合**张量并行 + 序列并行 + 选择性激活重计算**（以 FlashAttention 消除 $5as^2b/t$ 二次项），每层激活显存（16-bit 精度，单位：字节）可轻松降至简洁的实用下界：

$$
\text{每层激活内存} = \frac{34 \cdot s \cdot b \cdot h}{t}
$$

> **实用估算**：$\frac{34sbh}{t}$ 是手工核算大模型能否装入 GPU 显存时最常用的激活基准值；若进一步启用全层激活重计算，每层可低至 **$2sbh/t$ 字节**，但计算开销会显著增加。

### 3.3 其他的并行策略

<div align="center">
  <img src="./images/8-31-其他的并行策略.png" alt="8-31-其他的并行策略" width="800">
  <p><em>图 31. 其他的并行策略</em></p>
</div>

**上下文并行（Context Parallelism, CP）** 又称**环形注意力（Ring Attention）**，专门用于应对超长序列训练中的计算与激活显存挑战。

其核心思路与 FlashAttention 的在线分块（tiling）一脉相承：将查询矩阵 $Q$ 沿序列维度切分到不同设备，键 $K$ 和值 $V$ 以环形方式在设备间依次传递；每张设备仅计算对应分块的局部注意力得分并在线累积，从而避免在任何单卡上实例化完整的 $O(s^2)$ 注意力矩阵。

例如，**Llama 3 405B** 在**长上下文预训练**阶段（扩展至 128K 序列长度）时，将上下文并行度从 1 提升至 **16**，同时将数据并行度从 128 降至 **8**（保持总 GPU 数 16,384 不变），以容纳超长序列的激活显存。

### 3.4 总结

<div align="center">
  <img src="./images/8-32-并行策略总结.png" alt="8-32-并行策略总结" width="800">
  <p><em>图 32. 并行策略总结</em></p>
</div>

将上述所有并行维度汇总对比，可以清晰看出不同策略在显存、通信与批次资源上的权衡：

| 并行策略 | 切分维度 | 通信原语与通信量 | 带宽依赖与适用范围 |
| :--- | :--- | :--- | :--- |
| **DP / ZeRO-1** | 数据批次（Batch） | All-Reduce（或 RS+AG），每步 $2\Psi$ | 带宽要求低；适合跨机扩展，消耗全局批次，参数与激活无线性缩放 |
| **ZeRO-3 / FSDP** | 批次 + 参数/梯度/优化器 | 前反向按需 AG + 反向 RS，每步 $3\Psi$ | 中等（依赖多流预取重叠）；跨机通用且架构无关，但不减少激活显存 |
| **流水线并行（PP）** | 模型深度（Layer） | 相邻阶段点对点 Send/Recv 激活值 | 带宽依赖最低；适合跨机切分超大模型，需消耗微批次数掩盖气泡 |
| **张量 + 序列并行（TP + SP）** | 矩阵宽度 + 逐点算子序列 | 每层 4 次 All-Reduce（或等量 AG+RS），约 $8\frac{t-1}{t}bsh$ | 极高（依赖 NVLink/NVSwitch）；限于单机内（通常 $\le 8$），不消耗批次大小 |
| **上下文并行（CP）** | 序列长度（长上下文注意力） | 环形传递 KV（Ring Attention） | 中高；专用于超长序列（如 128K）分摊注意力计算与激活显存 |
| **专家并行（EP）** | MoE 专家维度（Expert） | All-to-All 分发与回收 token | 对延迟极敏感；MoE 场景优先于 TP，常配合 DeepEP 等专用通信库 |

几点补充要点：

- **FSDP 的低损耗奥秘**：尽管 ZeRO-3 / FSDP 总通信量达到 $3\Psi$，但依靠 CPU 超前调度与多流（multi-stream）通信计算重叠，可将绝大部分预取延迟隐藏在计算之下，实际效率损失通常只有 **10%–20%**。
- **批次大小是稀缺资源**：DP 与 PP 都高度依赖足够大的全局批次；唯独 **TP 对全局批次大小零消耗**，因此在显存、带宽、算力与批次大小四项有限资源之间必须联合取舍。

<div align="center">
  <img src="./images/8-33-模型并行和张量并行.png" alt="8-33-模型并行和张量并行" width="800">
  <p><em>图 33. 模型并行和张量并行</em></p>
</div>

图 33 揭示了**批次大小与 GPU 数量之比**如何决定最优并行区间：

- **小批次 + 大集群（图下半区）**：受限于通信瓶颈，算力大部分浪费在等待通信上。
- **中等批次**：结合 **FSDP + 模型并行（MP/TP）** 可使系统率先跨入计算瓶颈区，充分释放 FLOPS。
- **超大批次**：计算耗时远大于通信耗时，仅凭纯数据并行（纯 FSDP）即可高效扩展。

<div align="center">
  <img src="./images/8-34-3D并行.png" alt="8-34-3D并行" width="800">
  <p><em>图 34. 3D并行</em></p>
</div>

当整合多种维度构成 **3D / 4D 并行**（近年甚至衍生出含 EP/CP 的 5D 并行概念）时，可遵循一套简明的三步经验法则：

1. **优先满足单机内显存**：先在单机高速 NVLink 域内启用**张量并行（TP，常配合 SP）**，这是单机内最高效的模型切分方案。
2. **跨机装载剩余模型**：若单机仍放不下模型与激活，再根据带宽与工程复杂度跨机叠加 **ZeRO-3（FSDP）或流水线并行（PP）**，直至模型完整装入显存。
3. **剩余规模全部分配给数据并行**：将集群剩余 GPU 全部用于**数据并行（DP）**；若单步批次受限，可借助**梯度累积**放大等效批次以降低跨机同步频率。

> **带宽分配优先级**：按通信带宽需求从内到外映射硬件层级，一般遵循 **TP $\to$ CP $\to$ PP $\to$ DP**（最耗带宽的放单机 NVLink 内，最耐延迟的放跨机网络）。

#### 典型论文与前沿大模型实践案例

<div align="center">
  <img src="./images/8-35-Narayanan论文.png" alt="8-35-Narayanan论文" width="800">
  <p><em>图 35. Narayanan论文</em></p>
</div>

在 Narayanan 等人（2021）的经典 3D 并行消融实验中，从 17 亿到 1 万亿参数的模型全部实现了 **43%–52%** 的理论峰值算力利用率。观察图 35 的表 1 可以发现：TP 增至 8 即封顶；PP 从 1 随模型膨胀逐步增加；DP 则相应缩减（因为 PP 会与 DP 争夺批次容量）。

<div align="center">
  <img src="./images/8-36-3D并行的收益.png" alt="8-36-3D并行的收益" width="800">
  <p><em>图 36. 3D并行的收益</em></p>
</div>

如图 36 的 PTD-P 曲线所示，经过精细配比的 3D 并行能够在 GPU 数量大规模扩张时维持几乎恒定的单卡有效算力，从而实现总吞吐量的近线性扩展。

<div align="center">
  <img src="./images/8-37-张量并行的最优解.png" alt="8-37-张量并行的最优解" width="800">
  <p><em>图 37. 张量并行的最优解</em></p>
</div>

图 37 对比了不同 TP 与 PP 配比的表现：无论在 128 的大批次还是更小的批次规模下，将 **TP 设为 8**（贴合单机 8 卡 NVLink 规模）通常都是最优解。

<div align="center">
  <img src="./images/8-38-激活值的重新计算.png" alt="8-38-激活值的重新计算" width="800">
  <p><em>图 38. 激活值的重新计算</em></p>
</div>

如图 38 所示，**激活重计算**释放出的显存可以换取更大的批次规模，进而有效稀释流水线气泡；虽然引入了额外前向重算，但整体吞吐收益往往远超成本（这与 FlashAttention 的权衡一脉相承）。

在近年前沿大模型中，也能看到上述法则的清晰印证：

- **稠密模型代表**：OLMo / Dolma（7B）直接采用纯 FSDP；DeepSeek 初代与 Yi 均采用经典的 `ZeRO-1 + TP + PP`（配合 SP）；Gemma 2 则依托 TPU 大网格高带宽使用 `FSDP + TP + SP` 而无需 PP。
- **MoE 模型代表**：DeepSeek-V3 采用 `ZeRO-1 + 16 PP + 64 EP`，Yi-lightning 与 Qwen 3 同样用大规模专家并行替代或压缩了张量并行。
- **超大规模训练的容错挑战（Llama 3 405B 实录）**：硬件故障在万卡集群中已是常态。Meta 披露，在预训练的一段 **54 天快照**中，共发生 **466 次**作业中断（47 次计划内维护、**419 次意外中断**）；其中 **148 次**由故障 GPU 引起（论文表 5 标为 **30.1%**，按 148/419 计约 **35.3%**），另有 **32 次**（7.6%）来自计划外主机维护，其余还包括 HBM3 故障、网络异常与软件缺陷。比显性宕机更隐蔽的是**静默数据损坏（Silent Data Corruption）**——GPU 无任何报错却输出错误结果，直接毁掉训练。因此，现代分布式训练底座必须内建冗余容错、健康监测与自动恢复机制。

**实际训练案例中的并行配置**

| 模型 | 并行策略组合 | 细节说明 |
|------|-------------|----------|
| **DeepSeek V1** | ZeRO-1 + TP + SP + PP | 标准稠密模型策略 |
| **DeepSeek V3** | ZeRO-1 + 16 PP + 64 EP | 用大规模 EP 替代 TP，MoE 模型 |
| **Yi (稠密)** | ZeRO-1 + TP + PP | 经典三件套 |
| **Yi-lightning (MoE)** | 用 EP 替代 TP | MoE 化后策略调整 |
| **Llama 3 405B** | 预训练：TP=8, CP=1, PP=16, DP=128 | 长上下文阶段将 CP 调至 16，DP 降低 |
| **Mixtral 8×22B** | EP=8, PP=4, TP=4 | TP 用于解耦的注意力层 |
| **Gemma 2 (TPU)** | FSDP + TP + SP，无 PP | 利用 TPU 大网格高带宽，无需流水线 |
| **Qwen 3** | EP=32, PP=8, TP=2 | 跟随 DeepSeek 的高 EP 路线 |
| **OLMo 7B** | 纯 FSDP | 小模型仅用 FSDP 即可 |

---

## 4 多GPU并行优化与分布式训练系统实践基础

### 4.1 基础构建模块

<div align="center">
  <img src="./images/8-39-多GPU架构图.png" alt="8-39-多GPU架构图" width="800">
  <p><em>图 39. 多GPU架构图</em></p>
</div>

在深入代码实践前，先建立图 39 所示的硬件层次心智模型：集群由多个计算节点组成，每节点通常配备 8 块 GPU；每块 GPU 内部包含多个流式多处理器（SM），真正的算术运算发生在 SM 内部的算术逻辑单元（ALU）上。

从数据访问速度由快到慢（容量由小到大），存储与互联呈现鲜明的金字塔层级：

1. **SM 片上 L1 缓存 / 共享内存**：最快、最小，单卡优化（算子融合、分块 tiling）的核心就是尽量将数据留在此层。
2. **单 GPU HBM（高带宽内存）**：容量更大，但带宽显著低于片上缓存。
3. **机内 NVLink / NVSwitch**：同节点内 GPU 间的高速直连链路（NVIDIA 生态）。
4. **跨节点网络（InfiniBand / 以太网）**：延迟最高、带宽最低。

> **核心原则**：分布式训练优化的本质是**保持高算术强度、尽量让 GPU 满载运行**。与单卡避免反复读写 HBM 一样，多卡训练必须围绕参数复制、分片与状态管理来精打细算通信成本。

接下来我们将通过 PyTorch + NCCL 代码锚定前文理论：先演示集合通信原语与带宽基准测试，再动手实现数据并行、张量并行与流水线并行。

### 4.2 集体通信原语

**集体通信（Collective Communication）** 原语可追溯至 20 世纪 80 年代的并行计算文献，它为多节点协同提供了比手工编写点对点收发更优雅、更可靠的抽象。

先明确两个基本术语：
- **`world_size`（世界大小）**：参与通信的设备（进程）总数。
- **`rank`**：单个设备的唯一编号，范围为 `0` 到 `world_size - 1`（注意与线性代数中的“秩”区分）。

以下是 7 种最核心的集体通信原语（结合图 40–图 46）：

<div align="center">
  <img src="./images/8-40-广播机制.png" alt="8-40-广播机制" width="800">
  <p><em>图 40. 广播机制</em></p>
</div>

- **Broadcast（广播）**：将指定 rank 上的张量（如 `t0`）完整复制到所有 rank。

<div align="center">
  <img src="./images/8-41-散射.png" alt="8-41-散射" width="800">
  <p><em>图 41. 散射</em></p>
</div>

- **Scatter（散射）**：将一个 rank 上的不同数据块分别分发给不同 rank，使每个 rank 获得各自不同的那一份。

<div align="center">
  <img src="./images/8-42-Gather.png" alt="8-42-Gather" width="800">
  <p><em>图 42. Gather</em></p>
</div>

- **Gather（收集）**：Scatter 的逆操作，将每个 rank 持有的不同张量汇集拼接到单个目标 rank（例如 rank 0）。

<div align="center">
  <img src="./images/8-43-Reduce.png" alt="8-43-Reduce" width="800">
  <p><em>图 43. 8-43-Reduce</em></p>
</div>

- **Reduce（归约）**：与 Gather 类似，但不是拼接，而是对所有 rank 的张量执行归约计算（如求和）并将结果仅发送到单个目标 rank。

<div align="center">
  <img src="./images/8-44-AllGather.png" alt="8-44-AllGather" width="800">
  <p><em>图 44. AllGather</em></p>
</div>

- **All-Gather（全收集）**：与 Gather 相同，但拼接后的完整结果会同步给**所有** rank。

<div align="center">
  <img src="./images/8-45-reduce_scatter.png" alt="8-45-reduce_scatter" width="800">
  <p><em>图 45. reduce_scatter</em></p>
</div>

- **Reduce-Scatter（归约分散）**：对所有 rank 的输入执行求和或其他归约操作，再将结果均分为 $N$ 块分散到各个 rank，使第 $i$ 个 rank 获得第 $i$ 块结果。

<div align="center">
  <img src="./images/8-46-all_reduce.png" alt="8-46-all_reduce" width="800">
  <p><em>图 46. all_reduce</em></p>
</div>

- **All-Reduce（全归约）**：对所有 rank 的输入执行归约并将完整结果同步给所有 rank，等价于 `Reduce-Scatter + All-Gather`（也等价于 `Reduce + Broadcast`）。

> **命名规律**：`Reduce` 通常执行满足结合律和交换律的运算，如 `SUM`、`PROD`、`MIN`、`MAX`（平均值 `AVG` 不满足结合律，底层通常由求和再除以设备数实现）；`Scatter` 与 `Gather` 互为逆操作（`Broadcast` 则是单张量全员复制）；前缀 **`All`** 表示输出同步到全部设备。

**集合通信原语速查表**

| 原语 | 通信模式与效果 | 单卡/瓶颈通信量（总量 $S$） | 典型分布式训练用途 |
| :--- | :--- | :---: | :--- |
| **Broadcast** | 1 对多：单卡张量复制到全部设备 | $S$ | 参数初始化同步、主节点配置广播 |
| **Scatter** | 1 对多：单卡数据切分并分发不同分片 | $\frac{N-1}{N}S$ | 批次数据或分片张量分发 |
| **Gather** | 多对 1：各卡不同分片拼接到单个目标卡 | $\frac{N-1}{N}S$ | 汇总各卡评估指标或输出日志 |
| **Reduce** | 多对 1：各卡张量归约（如求和）到单卡 | $\approx S$ | 单节点汇总统计量或梯度 |
| **All-Gather** | 多对多：各卡分片拼接并广播给所有卡 | $\frac{N-1}{N}S$ | ZeRO / FSDP 参数重建、SP 进入 TP 区 |
| **Reduce-Scatter** | 多对多：全局归约后按块分散给各卡 | $\frac{N-1}{N}S$ | ZeRO 梯度归约分片、SP 离开 TP 区 |
| **All-Reduce** | 多对多：全局归约并将完整结果同步给所有卡 | $2\frac{N-1}{N}S \approx 2S$ | DDP 梯度同步、TP 激活/梯度聚合 |

## 5 硬件架构与通信层级

### 5.1 GPU的硬件架构

<div align="center">
  <img src="./images/8-47-典型的GPU硬件架构.png" alt="8-47-典型的GPU硬件架构" width="800">
  <p><em>图 47. 典型的GPU硬件架构</em></p>
</div>

先看普通桌面或通用服务器架构（图 47）：同一节点上的 GPU 通过通用总线 **PCIe**（v7.0 x16 约 242 GB/s）连接，跨节点则走传统**以太网**（约 200 MB/s）。

PCIe 本是为声卡、SSD 等外设设计的通用总线，GPU 间传输数据往往要经过主机 CPU、操作系统内核及缓冲区拷贝，通信开销极高，难以支撑大规模深度学习训练。

<div align="center">
  <img src="./images/8-48-现代的数据中心.png" alt="8-48-现代的数据中心" width="800">
  <p><em>图 48. 现代的数据中心</em></p>
</div>

在现代 AI 数据中心（图 48）中，NVIDIA 通过 **NVLink** 与 **NVSwitch** 让 GPU 直接高速互联，彻底绕过 CPU、主机内核与传统以太网，专攻密集张量通信负载。

以 **H100 SXM** 为例，对比片上 HBM 与机内互联带宽可以清晰看到层级差距：

- **NVLink 带宽**：每张 GPU 配备 18 条第四代 NVLink，提供 **900 GB/s** 双向总带宽（**单向 450 GB/s**），远快于 PCIe 与以太网。
- **HBM3 带宽**：H100 SXM 的 HBM3 带宽达 **3.35 TB/s**（注：3.9 TB/s 对应的是 NVLink 带宽 600 GB/s 的 H100 NVL PCIe 版本），仍比双向 NVLink 快约 **3.7 倍**、比单向快约 **7.4 倍**。新一代 Blackwell 架构正持续推高这一上限。

### 5.2 NCCL

在单节点内部，GPU 之间通过 18 条 NVLink（在 `nvidia-smi topo -m` 中显示为 `NV18`）经由 NVSwitch 高速直连，无需经过 CPU；同时节点内仍需借助 **PCIe** 连接 CPU 以及负责跨节点通信的**网卡（NIC / InfiniBand HCA）**。

在硬件之上，NVIDIA 开发了集合通信库 **NCCL**，自动将 `all_reduce` 等高层原语翻译为最优的底层 GPU 数据包传输路径。启动 NCCL 进程组时，系统会自动探测硬件拓扑并规划传输通道；执行集合操作时则直接发射 CUDA 内核完成收发。

在 Python 生态中，PyTorch 通过 `torch.distributed` 提供了简洁的高层接口与跨后端可移植性：

- **NCCL 后端**：面向多 GPU 集群，发挥最高硬件互联性能。
- **Gloo 后端**：支持在无 GPU 的笔记本 CPU 环境下调试分布式逻辑（保证代码逻辑正确，虽然性能受限于硬件）。此外，`torch.distributed` 还封装了 FSDP 等高层并行原语。

#### `torch.distributed` 集合通信示例

下面通过多进程启动器在 4 个进程上演示集合通信（`rank` 分别为 `0, 1, 2, 3`）：

```python
spawn(collective_operations_main, world_size=4)
```

每个进程启动后必须先执行初始化协调（连接同一主节点地址/端口建立进程组；实际张量数据仍经 NCCL 传输）并在结束时销毁进程组。以下是核心的初始化与清理模板：

```python
def setup(rank: int, world_size: int):
    # 指定主服务器所在位置（排名 0），用于协调（实际数据通过 NCCL）
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "15623"
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        # PyTorch >= 2.3 还可额外传入 device_id=torch.device(f"cuda:{rank}") 以明确绑定设备
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    else:
        dist.init_process_group("gloo", rank=rank, world_size=world_size)

def cleanup():
    torch.distributed.destroy_process_group()
```

<details>
<summary>展开查看完整可运行代码（约 43 行）</summary>

```python
def setup(rank: int, world_size: int):
    # 指定主服务器所在位置（排名 0），用于协调（实际数据通过 NCCL）
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "15623"
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        # PyTorch >= 2.3 还可额外传入 device_id=torch.device(f"cuda:{rank}") 以明确绑定设备
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    else:
        dist.init_process_group("gloo", rank=rank, world_size=world_size)

def cleanup():
    torch.distributed.destroy_process_group()

def collective_operations_main(rank: int, world_size: int):
    """此函数针对每个进程（rank = 0, ..., world_size - 1）异步运行。"""
    setup(rank, world_size)
    
    # All-reduce
    dist.barrier()  # Waits for all processes to get to this point (in this case, for print statements)
    tensor = torch.tensor([0., 1, 2, 3], device=get_device(rank)) + rank  # Both input and output
    print(f"Rank {rank} [before all-reduce]: {tensor}", flush=True)
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)  # Modifies tensor in place
    print(f"Rank {rank} [after all-reduce]: {tensor}", flush=True)
    
    # Reduce-scatter
    dist.barrier()
    input = torch.arange(world_size, dtype=torch.float32, device=get_device(rank)) + rank  # Input
    output = torch.empty(1, device=get_device(rank))  # Allocate output
    print(f"Rank {rank} [before reduce-scatter]: input = {input}, output = {output}", flush=True)
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    print(f"Rank {rank} [after reduce-scatter]: input = {input}, output = {output}", flush=True)
    
    # All-gather
    dist.barrier()
    input = output  # Input is the output of reduce-scatter
    output = torch.empty(world_size, device=get_device(rank))  # Allocate output
    print(f"Rank {rank} [before all-gather]: input = {input}, output = {output}", flush=True)
    dist.all_gather_into_tensor(output_tensor=output, input_tensor=input, async_op=False)
    print(f"Rank {rank} [after all-gather]: input = {input}, output = {output}", flush=True)
    
    #Indeed, all-reduce = reduce-scatter + all-gather!
    cleanup()
```

</details>

下面分段拆解上述 `collective_operations_main` 中的三个核心集合操作：

**1. All-reduce**

```python
# All-reduce
dist.barrier()  # 等待所有进程到达此同步点（便于将打印输出分组）
tensor = torch.tensor([0., 1, 2, 3], device=get_device(rank)) + rank
print(f"Rank {rank} [before all-reduce]: {tensor}", flush=True)
dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)  # 原地修改 tensor
print(f"Rank {rank} [after all-reduce]: {tensor}", flush=True)
```

各进程是异步并发执行的，因此先用 `dist.barrier()` 设立同步栅栏以对齐日志分组。

随后每个进程创建 `[0, 1, 2, 3] + rank` 的张量，并调用 `dist.all_reduce(..., op=dist.ReduceOp.SUM, async_op=False)` 完成原地求和（实际训练中也可用 `async_op=True` 重叠通信与计算）。

<div align="center">
  <img src="./images/8-49-All_reduce打印结果.png" alt="8-49-All_reduce打印结果" width="800">
  <p><em>图 49. all_reduce打印结果</em></p>
</div>

从图 49 可以看到：归约前 rank 0 到 3 分别持有 `[0,1,2,3]`、`[1,2,3,4]`、`[2,3,4,5]`、`[3,4,5,6]`（因异步并发，打印顺序可能是乱序的）；执行 `all_reduce` 后，所有 rank 的张量均被原地覆写为按列求和结果 **`[6, 10, 14, 18]`**。

**2. Reduce-scatter**

```python
# Reduce-scatter
dist.barrier()
input = torch.arange(world_size, dtype=torch.float32, device=get_device(rank)) + rank
output = torch.empty(1, device=get_device(rank))  # 非原地操作，需预先分配输出
print(f"Rank {rank} [before reduce-scatter]: input = {input}, output = {output}", flush=True)
dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
print(f"Rank {rank} [after reduce-scatter]: input = {input}, output = {output}", flush=True)
```

与 `all_reduce` 不同，`reduce_scatter_tensor` 不是原地操作，因此需为每个 rank 预先分配长度为 1 的 `output` 缓冲张量。

<div align="center">
  <img src="./images/8-49-reduce_scatter打印结果.png" alt="8-49-reduce_scatter打印结果" width="800">
  <p><em>图 50. reduce_scatter打印结果</em></p>
</div>

如图 50 所示：执行前 `output` 为未初始化的任意值；执行求和归约分散后，第 0 列之和 `6` 落在 rank 0，第 1 列之和 `10` 落在 rank 1，第 2、3 列之和 `14`、`18` 分别落在 rank 2、3——结果与 `all_reduce` 一致，只是分散存放在不同 rank 上。

**3. All-gather**

```python
# All-gather
dist.barrier()
input = output  # 直接使用 reduce-scatter 的输出作为输入
output = torch.empty(world_size, device=get_device(rank))
print(f"Rank {rank} [before all-gather]: input = {input}, output = {output}", flush=True)
dist.all_gather_into_tensor(output_tensor=output, input_tensor=input, async_op=False)
print(f"Rank {rank} [after all-gather]: input = {input}, output = {output}", flush=True)
```

直接把 `reduce_scatter` 的输出喂给 `all_gather_into_tensor`，并为完整结果分配长度为 `world_size` 的输出张量：

<div align="center">
  <img src="./images/8-50-all_gather打印结果.png" alt="8-50-all_gather打印结果" width="800">
  <p><em>图 51. all_gather打印结果</em></p>
</div>

如图 51 所示，执行后所有 rank 都完整恢复出 `[6, 10, 14, 18]`，从代码结果直观验证了 **`all_reduce = reduce_scatter + all_gather`**。最后调用 `cleanup()` 清理进程组即可。

## 6 基准测试

理解集合通信原语后，我们通过基准测试实测 PyTorch + NCCL 的实际耗时与总线带宽（以 1 亿个 float32 元素、`world_size = 4` 为例）。

### 6.1 `all_reduce` 基准测试

测试核心遵循“**预热 → 显式同步 → 计时执行 → 再次同步**”四步，确保所有 CUDA 内核加载完毕且所有进程齐步起止：

```python
# 1. 预热并同步（确保 CUDA 内核完成初始化且各 rank 对齐）
dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)
if torch.cuda.is_available():
    torch.cuda.synchronize()
    dist.barrier()

# 2. 正式计时执行 all_reduce
start_time = time.time()
dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)
if torch.cuda.is_available():
    torch.cuda.synchronize()
    dist.barrier()
duration = time.time() - start_time
```

<details>
<summary>展开查看完整可运行代码（约 27 行）</summary>

```python
def all_reduce(rank: int, world_size: int, num_elements: int):
    setup(rank, world_size)
    # 创建张量
    tensor = torch.randn(num_elements, device=get_device(rank))
    # 预热
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 等待CUDA内核完成
        dist.barrier()            # 等待程序到这里
    # Perform all-reduce
    start_time = time.time()
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 等待CUDA内核完成
        dist.barrier()            # 等待程序到这里
    end_time = time.time()
    duration = end_time - start_time
    print(f"[all_reduce] Rank {rank}: all_reduce(world_size={world_size}, num_elements={num_elements}) took {render_duration(duration)}", flush=True)

    # 测量带宽
    dist.barrier()
    size_bytes = tensor.element_size() * tensor.numel()
    sent_bytes = size_bytes * 2 * (world_size - 1)  # 2x because send input and receive output
    total_duration = world_size * duration
    bandwidth = sent_bytes / total_duration
    print(f"[all_reduce] Rank {rank}: all_reduce measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)
    cleanup()
```

</details>

运行后的单次 `all_reduce` 耗时如下（由于执行极快，以微秒或毫秒衡量更为直观）：

<div align="center">
  <img src="./images/8-51-打印耗时.png" alt="8-51-打印耗时" width="800">
  <p><em>图 52. all_reduce打印耗时</em></p>
</div>

接下来将耗时折算为**单卡总线带宽（busBw）**：

```python
# 测量带宽
dist.barrier()
size_bytes = tensor.element_size() * tensor.numel()
sent_bytes = size_bytes * 2 * (world_size - 1)  # 2x because send input and receive output
total_duration = world_size * duration
bandwidth = sent_bytes / total_duration
print(f"[all_reduce] Rank {rank}: all_reduce measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)
cleanup()
```

按照 `nccl-tests` 标准口径，在带宽最优的 Ring All-Reduce 中，各 rank 并行收发，单卡发送字节数为 $2\frac{N-1}{N}\cdot\text{size\_bytes}$（系数 2 源于 Reduce-Scatter 与 All-Gather 两阶段），因此单卡总线带宽为：

$$
\text{busBw} = \frac{2(N-1)\cdot\text{size\_bytes}}{N \cdot \text{duration}}
$$

代码中先求全部 $N$ 张卡合计的发送量 `sent_bytes = size_bytes * 2 * (world_size - 1)`，再除以 `world_size * duration`，在代数上与上述单卡 busBw 公式完全等价。

<div align="center">
  <img src="./images/8-52-打印带宽结果.png" alt="8-52-打印带宽结果" width="800">
  <p><em>图 53. 打印带宽结果</em></p>
</div>

实测单卡总线带宽约为 **277 GB/s**。需要注意，前述 H100 SXM 的 **900 GB/s** 是**双向**总带宽，其**单向** NVLink 上限为 **450 GB/s**（见图 6）。

由于此处测量的 `busBw` 对应单向链路发送带宽，277 GB/s 已达到单向理论峰值的约 **62%**。实际带宽会随张量尺寸、设备数等变量波动，因此工程中始终应通过实测基准来确认真实吞吐。

### 6.2 `reduce_scatter` 基准测试

`reduce_scatter` 的基准结构类似，关键区别在于带宽计算**不含系数 2**——每个 rank 只需把不属于自己的 $N-1$ 块分片发出，单卡发送量直接为 `data_bytes * (world_size - 1)`：

```python
# 正式计时执行 reduce-scatter
start_time = time.time()
dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
if torch.cuda.is_available():
    torch.cuda.synchronize()
    dist.barrier()
duration = time.time() - start_time

# 测量单卡总线带宽（无 2 倍系数，且 sent_bytes 已是单卡发送量）
data_bytes = output.element_size() * output.numel()  # 单卡输出分片大小 S / N
sent_bytes = data_bytes * (world_size - 1)           # 单卡发送字节数 S * (N - 1) / N
bandwidth = sent_bytes / duration
```

<details>
<summary>展开查看完整可运行代码（约 27 行）</summary>

```python
def reduce_scatter(rank: int, world_size: int, num_elements: int):
    setup(rank, world_size)
    # 创建张量
    input = torch.randn(world_size, num_elements, device=get_device(rank))  # Each rank has a matrix
    output = torch.empty(num_elements, device=get_device(rank))
    # 预热
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 等待CUDA核心完成
        dist.barrier()            # 等待程序
    # Perform reduce-scatter
    start_time = time.time()
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 等待CUDA核心完成
        dist.barrier()            # 等待程序
    end_time = time.time()
    duration = end_time - start_time
    print(f"[reduce_scatter] Rank {rank}: reduce_scatter(world_size={world_size}, num_elements={num_elements}) took {render_duration(duration)}", flush=True)

    # 测量带宽
    dist.barrier()
    data_bytes = output.element_size() * output.numel()  # 单卡输出分片大小 S / N
    sent_bytes = data_bytes * (world_size - 1)  # 单卡发送字节数 S * (N - 1) / N（无 2 倍系数）
    bandwidth = sent_bytes / duration  # sent_bytes 已是单卡发送量，无需再除以 world_size
    print(f"[reduce_scatter] Rank {rank}: reduce_scatter measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)
    cleanup()
```

</details>

<div align="center">
  <img src="./images/8-53-打印带宽结果2.png" alt="8-53-打印带宽结果2" width="800">
  <p><em>图 54. 打印带宽结果2</em></p>
</div>

> **基准测试修正说明**：图 54 截图中原演示输出偏低至 **71–75 GB/s**，并非因为 NCCL 对 `all_reduce` 做了特殊在网计算优化，而是原代码误将已是单卡发送量的 `sent_bytes` 又多除以了一次 `world_size`（`sent_bytes / (world_size * duration)`），导致读数缩小了 $N=4$ 倍。按上方已修正公式 `bandwidth = sent_bytes / duration` 还原（乘回 4），实测总线带宽约为 **284–300 GB/s**，与 `all_reduce` 的 **272–279 GB/s** 完全处于同一水平。

由于 NCCL 内部调度与拓扑算法非常复杂，很难仅靠公式精确推演性能，因此工程上务必通过基准测试实测确认（注意本测试假定数据已在显存中，不计主机拷贝耗时）。同时这也再次印证：`reduce_scatter` 与 `all_gather` 各自不含 2 倍系数，两者叠加恰好构成 `all_reduce` 的 2 倍通信量。

## 7 分布式训练

接下来我们用深层 MLP 亲手实现数据并行、张量并行与流水线并行。在 Transformer 中，MLP 通常是主要计算瓶颈而非注意力层，因此深层 MLP 虽简洁，却能真实反映分布式切分的核心机制。

### 7.1 数据并行实践

<div align="center">
  <img src="./images/8-54-假设模型有四层.png" alt="8-54-假设模型有四层" width="800">
  <p><em>图 55. 假设模型有四层</em></p>
</div>

假设模型有 4 个 MLP 层，输入数据形状为 `batch_size × num_dim`（`128 × 1024`）。数据并行沿**批次维度**将数据均分，每个 rank 截取自己对应的 `local_batch_size` 行，并在本地持有完整的模型参数与优化器状态：

```python
# 生成随机数据
def generate_sample_data():
    batch_size = 128
    num_dim = 1024
    data = torch.randn(batch_size, num_dim)
    return data
```

DDP 的训练循环与单卡标准训练几乎完全一致——**唯一区别**是在 `loss.backward()` 之后、`optimizer.step()` 之前插入梯度同步循环：

```python
for step in range(num_steps):
    optimizer.zero_grad()
    # 前向传播与损失计算
    x = data
    for param in params:
        x = F.gelu(x @ param)
    loss = x.square().mean()
    # 反向传播
    loss.backward()
    # 同步工作节点间的梯度（使用 SUM / world_size 以同时兼容 NCCL 与 Gloo）
    for param in params:
        dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.SUM, async_op=False)
        param.grad /= world_size
    # 更新参数
    optimizer.step()
```

<details>
<summary>展开查看完整可运行代码（约 32 行）</summary>

```python
# 数据并行
def data_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int, num_steps: int):
    setup(rank, world_size)
    # 获取此rank对应的数据切片（实际上，每个rank应该只加载自己的数据）
    batch_size = data.size(0)  # @inspect batch_size
    num_dim = data.size(1)  # @inspect num_dim
    local_batch_size = int_divide(batch_size, world_size)  # @inspect local_batch_size
    start_index = rank * local_batch_size  # @inspect start_index
    end_index = start_index + local_batch_size  # @inspect end_index
    data = data[start_index:end_index].to(get_device(rank))

    # 创建 MLP 参数 params[0], ..., params[num_layers - 1]（每个层级包含所有参数）
    params = [get_init_params(num_dim, num_dim, rank) for i in range(num_layers)]
    optimizer = torch.optim.AdamW(params, lr=1e-3)  # 每个 rank 都有自己的优化器状态
    for step in range(num_steps):
        optimizer.zero_grad()
        # 前向传播
        x = data
        for param in params:
            x = x @ param
            x = F.gelu(x)
        loss = x.square().mean()  # 损失函数是平均平方幅值
        # 反向传播
        loss.backward()
        # 同步工作节点间的梯度（使用 SUM / world_size 以同时兼容 NCCL 与 Gloo）
        for param in params:
            dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.SUM, async_op=False)
            param.grad /= world_size
        # 更新参数
        optimizer.step()
        print(f"[data_parallelism] Rank {rank}: step = {step}, loss = {loss.item()}, params = {[summarize_tensor(params[i]) for i in range(num_layers)]}", flush=True)
    cleanup()
```

</details>

上述梯度同步刻意采用 `ReduceOp.SUM` 后再执行 `param.grad /= world_size`，而非直接传 `ReduceOp.AVG`，原因在于 **Gloo 后端原生不支持 `ReduceOp.AVG`**，这种写法可同时兼容 NCCL 与 Gloo。

此外，`all_reduce` 本身充当了天然的全局同步点，会阻塞所有进程直至归约完成。如果某个 rank 漏掉了 `all_reduce` 调用，其余进程就会无限期挂起等待。

<div align="center">
  <img src="./images/8-55-打印输出信息.png" alt="8-55-打印输出信息" width="800">
  <p><em>图 56. 打印输出信息</em></p>
</div>

> **DDP 核心特征**：如图 56 所示，各 rank 看到的局部样本不同，因此打印出的 **loss 各不相同**；但经过每步梯度 `all_reduce` 后，各卡上的**模型参数始终保持严格一致**。这相当于并行运行多个同步步调的优化器实例，且本地直接维护优化器状态远比跨卡传输状态高效。

### 7.2 张量并行实践

张量并行保持批次数据完整，转而沿**隐藏维度（`num_dim`）**切分模型参数——每个 rank 持有全部层，但每层权重矩阵仅为 `num_dim × local_num_dim`（本例 1024 切为 256）。

核心前向传播循环如下：每层先算出局部激活（`batch_size × local_num_dim`），再通过 `dist.all_gather` 收集所有分片并沿列拼接恢复为完整维度：

```python
local_num_dim = int_divide(num_dim, world_size)
# 每个 rank 仅持有每层 1/world_size 的权重分片
params = [get_init_params(num_dim, local_num_dim, rank) for i in range(num_layers)]

x = data
for i in range(num_layers):
    # 计算局部激活（batch_size × local_num_dim）
    x = F.gelu(x @ params[i])
    # 为所有分片分配缓冲并通过 all_gather 汇集激活
    activations = [torch.empty(batch_size, local_num_dim, device=get_device(rank)) for _ in range(world_size)]
    dist.all_gather(tensor_list=activations, tensor=x, async_op=False)
    # 拼接恢复为完整激活（batch_size × num_dim）
    x = torch.cat(activations, dim=1)
```

<details>
<summary>展开查看完整可运行代码（约 23 行）</summary>

```python
def tensor_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int):
    setup(rank, world_size)
    data = data.to(get_device(rank))
    batch_size = data.size(0)  # @inspect batch_size
    num_dim = data.size(1)  # @inspect num_dim
    local_num_dim = int_divide(num_dim, world_size)  # Shard `num_dim`  @inspect local_num_dim
    # 创建模型（每个rank获得 1/world_size 的参数）
    params = [get_init_params(num_dim, local_num_dim, rank) for i in range(num_layers)]
    # 前向传播
    x = data
    for i in range(num_layers):
        # 计算激活值（batch_size x local_num_dim）
        x = x @ params[i]  # 注意：这仅针对参数的一个切片。
        x = F.gelu(x)
        # 为激活分配内存（世界大小 x 批次大小 x 本地维度数）
        activations = [torch.empty(batch_size, local_num_dim, device=get_device(rank)) for _ in range(world_size)]
        # 通过 all gather 发送激活
        dist.all_gather(tensor_list=activations, tensor=x, async_op=False)
        # 将它们连接起来得到 batch_size x num_dim
        x = torch.cat(activations, dim=1)
    print(f"[tensor_parallelism] Rank {rank}: forward pass produced activations {summarize_tensor(x)}", flush=True)
    # Backward pass: homework exercise
    cleanup()
```

</details>

可以看到，每一层计算完成后都必须立即执行一次全局 `all_gather` 来同步激活值（反向传播实现相对繁琐，此处留作练习）。正是这种**逐层高频同步**决定了张量并行必须依托机内高速互联。

<div align="center">
  <img src="./images/8-56-打印输出信息2.png" alt="8-56-打印输出信息2" width="800">
  <p><em>图 57. 打印输出信息2</em></p>
</div>

如图 57 所示，张量并行的前向传播结束后，所有 rank 都得到了完全一致的完整尺寸激活输出。

### 7.3 流水线并行实践

流水线并行沿**网络深度**按层切分模型（例如 4 层分给 2 个 rank，每个 rank 负责 `local_num_layers = 2` 层），并将批次拆分为微批次（如 4 个大小为 32 的微批次）以缓解气泡。

与前两种策略不同，流水线并行采用**点对点通信原语（`dist.recv` / `dist.send`）**在相邻阶段间传递微批次激活：

```python
for x in micro_batches:
    # 接收上一阶段传来的激活值
    if rank - 1 >= 0:
        dist.recv(tensor=x, src=rank - 1)
    # 计算分配给当前 rank 的本地网络层
    for param in local_params:
        x = F.gelu(x @ param)
    # 发送给下一阶段
    if rank + 1 < world_size:
        dist.send(tensor=x, dst=rank + 1)
```

<details>
<summary>展开查看完整可运行代码（约 34 行）</summary>

```python
def pipeline_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int, num_micro_batches: int):
    setup(rank, world_size)
    # 使用所有数据
    data = data.to(get_device(rank))
    batch_size = data.size(0)  # @inspect batch_size
    num_dim = data.size(1)  # @inspect num_dim
    # 拆分图层
    local_num_layers = int_divide(num_layers, world_size)  # @inspect local_num_layers
    # 每个rank都获得一个层子集
    local_params = [get_init_params(num_dim, num_dim, rank) for i in range(local_num_layers)]
    # Forward pass
    # 分成小批量生产以最大程度减少气泡
    micro_batch_size = int_divide(batch_size, num_micro_batches)  # @inspect micro_batch_size
    if rank == 0:
        # The data
        micro_batches = data.chunk(chunks=num_micro_batches, dim=0)
    else:
        # 为激活分配内存
        micro_batches = [torch.empty(micro_batch_size, num_dim, device=get_device(rank)) for _ in range(num_micro_batches)]
    for x in micro_batches:
        # 获取上一级别激活次数
        if rank - 1 >= 0:
            dist.recv(tensor=x, src=rank - 1)
        # 计算分配给此rank的层
        for param in local_params:
            x = x @ param
            x = F.gelu(x)
        # 派往下一级k
        if rank + 1 < world_size:
            print(f"[pipeline_parallelism] Rank {rank}: sending {summarize_tensor(x)} to rank {rank + 1}", flush=True)
            dist.send(tensor=x, dst=rank + 1)
    # Not handled: overlapping communication/computation to eliminate pipeline bubbles
    # Backward pass: homework exercise
    cleanup()
```

</details>

上述朴素版仅演示了同步前向传播，真实工业级流水线系统还需解决以下关键工程问题：

- **非阻塞通信与前反向交替调度**：示例中的 `recv` 和 `send` 是阻塞的，未实现通信计算重叠；实战中需改用异步非阻塞发送（`isend`/`irecv` 返回通信句柄，批量发起后统一等待），并在引入反向传播后统筹安排 1F1B 或零气泡交替调度。
- **锁步同步 vs 事件驱动**：现代大规模分布式训练虽是多进程并发，但本质仍是**严格锁步的确定性同步范式**（数据来源与依赖完全确定），区别于十多年前流行、类似鼠标点击响应的异步参数服务器（事件驱动）模式。
- **多路通信匹配**：点对点通信通过源/目标 rank 编号（而非张量变量名）区分消息；同一对 rank 间连续发送按流保序，但跨节点时序可能交错。若某方发起 `send` 而无对应 `recv`，进程会阻塞直至超时。
- **末级节点的收尾与回传**：最后一级 rank 汇总得到完整前向输出并计算损失梯度，随后沿流水线反向逐级从第 $n$ 级回传至第 $n-1$ 级。

以上三个 MLP 示例锚定了数据、张量与流水线并行的本质骨架。将其扩展到真实 Transformer 并实现通信重叠与复杂状态管理时，代码量会急剧膨胀——实际生产建议直接研读并复用 **Megatron-LM** 或 **PyTorch FSDP** 的成熟实现。

## 8 Jax、TPU 和总结

尽管本课程采用 PyTorch 以揭示底层集合通信机制，但也值得关注 **JAX + TPU** 生态的另一套范式：

- **声明式自动分片（JAX / Levanter）**：在 JAX（如斯坦福的 Levanter 工具包）中，开发者只需声明模型结构与张量分片规则，编译器会自动映射到底层 TPU 集合通信原语，抽象层级远高于手写通信。
- **底层极限调优（PyTorch / DeepSeek）**：另一端则以 DeepSeek 为代表，在 GPU 互联受限时深入 NCCL 乃至 PTX 层面做精细调优。两者均支持通过 API 按需配置**选择性激活重计算**（例如仅在大矩阵乘法后重算），在显存与算力间折中。

硬件虽在持续演进，但“L1 缓存 → HBM → 机内互联 → 跨机网络”的存储通信层级由物理规律决定，模型规模总会不断逼近硬件边界，因此本章的分布式并行思想长期不会过时。

**常见问题补充**

- **GPU 会被 Transformer 专用硬件取代吗？**
  推理领域已出现 **Groq**（LPU，主打低延迟推理）与 **Cerebras**（晶圆级芯片，支持训练与推理）等专用架构，通过超大片上内存（如 Cerebras 的巨型片上 SRAM）规避数据搬运。
  与继承自 CPU 控制流时代的通用 GPU 相比，深度学习本质上是静态数据流，专用芯片在能效与带宽上仍有优化空间，但通常会以牺牲通用灵活性为代价。
- **分布式训练技术能否用于增量训练？**
  可以。所有并行策略操作的基本单元都是梯度更新，因此半训练模型在获得新数据时完全可以无缝继续训练，无需从头重算。

## 9 总结与测试题

### 9.1 课程总结

回顾全章，所有分布式并行策略本质上都是在**沿着不同张量或网络维度切分计算与显存**：

- **批次维度**：数据并行（DDP / ZeRO / FSDP）
- **矩阵宽度维度**：张量并行（TP）与专家并行（EP）
- **网络深度维度**：流水线并行（PP）
- **序列长度维度**：序列并行（SP）与上下文并行（CP）

围绕这些维度，工程决策的核心始终是在**计算重算、本地显存驻留与跨设备通信开销**三者之间做权衡——真实大规模训练几乎总是受限于通信带宽或显存容量，理解硬件层级与通信成本模型正是构建高效训练系统的关键。

### 9.2 测试题




