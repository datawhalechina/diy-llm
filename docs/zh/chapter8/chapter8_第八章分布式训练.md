# 第 8 章 分布式训练

本章聚焦大语言模型跨多机多卡的**分布式训练**，探讨当单张 GPU 显存装不下、算力算太慢时，如何构建高吞吐的多机并行系统。

> **本章主线**：围绕「单卡装不下、算太慢时，如何把显存与计算高效拆到成千上万张 GPU 上？」这一核心问题展开：**硬件互联约束**（机内 NVLink 单向 450 GB/s vs 跨机网络瓶颈）→ **多维并行范式逐层拆解**（DP/ZeRO/FSDP 拆状态 → PP 拆层与消气泡 → TP+SP 拆矩阵与激活 → CP/EP 拆长序列与专家）→ **工业界 3D/4D 并行协同与容错实战**（Megatron-LM / Llama 3 405B）→ **底层集合通信原语、带宽基准测试与 PyTorch 分布式代码实现**。

## 1 本章学习目标

学完本章，你应当能够掌握：

- 理解多机多卡硬件互联层级（L1/HBM → NVLink/NVSwitch → 跨机网络）如何划定各类并行策略的边界。
- 掌握核心并行策略（DP/ZeRO/FSDP、PP、TP+SP、CP、EP）的显存收益、通信开销与工业界 3D/4D 组合法则。
- 理解 7 种集合通信原语的成本模型与 `All-Reduce = Reduce-Scatter + All-Gather` 等价关系。
- 能够使用 PyTorch + NCCL 完成带宽基准测试，并手写数据、张量与流水线并行的骨架代码。

## 2 LLM网络的基础知识

单卡显存与算力已被千亿级模型远远甩在身后，要将训练扩展到多机多卡，第一步必须认清底层**硬件互联拓扑的带宽边界**与**集合通信的成本模型**。

### 2.1 GPU的拓展背景

<div align="center">
  <img src="./images/8-1-GPU的算力增强曲线.png" alt="8-1-GPU的算力增强曲线" width="800">
  <p><em>图 1. GPU的算力增强曲线</em></p>
</div>

尽管单卡算力飞速提升，模型参数量的膨胀速度更快。以 DeepSeek-V3（671B）为例，其训练状态显存已达 **TB 级**，远超单卡承载极限。图 2 展示了主流模型尺寸的指数级增长：

<div align="center">
  <img src="./images/8-2-模型的尺寸变化.png" alt="8-2-模型的尺寸变化" width="800">
  <p><em>图 2. 模型的尺寸变化</em></p>
</div>

训练前沿大模型必须依赖**多机多卡超级计算集群**（图 1 右侧橙色三角为 TOP500 榜首单系统，已突破 **1 EFlop/s**；绿色曲线为 TOP500 算力总和）。

> **核心目标**：随 GPU 数量增加，同时逼近**线性显存扩展**（可容纳参数量线性增长）与**线性计算扩展**（有效 FLOPS 线性增长）。

### 2.2 多GPU、多机并行架构

<div align="center">
  <img src="./images/8-3-多机并行.png" alt="8-3-多机并行" width="800">
  <p><em>图 3. 多机并行</em></p>
</div>

图 3 引自 GPT-NeoX 论文，清晰刻画了延续至今的层级结构：单机内 8 块 GPU 通过 **NVSwitch / NVLink** 高速全互联，而跨机必须经由交换机（紫色 HDR InfiniBand 链路），带宽通常比机内慢约 **8 倍**；一旦突破机柜域（如 256 卡），跨顶层交换机还会进一步降速。

> **硬件铁律**：**机内极快、跨机显著变慢**。这一物理断层直接决定了后文所有并行策略的放置边界。

### 2.3 集体通讯操作

多卡协同的底层语言是**集合通信（Collective Communication）**。在切入并行策略前，先抓住决定后续通信成本的 5 个基础原语（完整 7 原语与速查表见 4.2 节）：

<div align="center">
  <img src="./images/8-4-集体通讯操作.png" alt="8-4-集体通讯操作" width="800">
  <p><em>图 4. 集体通讯操作</em></p>
</div>

- **Broadcast / Reduce（1 对多 / 多对 1）**：Broadcast 将单个源节点张量（规模 $S$）复制到全部节点；Reduce 将全部节点张量归约（如求和）后仅发给单个目标节点。流水线树/环实现下，两者瓶颈通信量均为 **$S$**。
- **All-Gather / Reduce-Scatter（多对多积木）**：All-Gather 将各节点持有的分片拼接并复制到全员（只收集不计算）；Reduce-Scatter 先对所有节点数据按块归约，再将各块分散到对应节点。两者单卡通信量均为 $\frac{N-1}{N}S$。
- **All-Reduce（全归约）**：全局归约并将完整结果同步回每个节点。以 Ring All-Reduce 为例，单卡通信量为 $2\frac{N-1}{N}S$，当 $N$ 较大时近似为 **$2S$**。

> **核心等价关系**：**All-Reduce = Reduce-Scatter + All-Gather**，总通信量严格相等（均为 $2\frac{N-1}{N}S \approx 2S$）。把一次 All-Reduce 拆成两步后，就能在中间插入本地参数更新——这正是 ZeRO “零额外通信省显存”的理论基石。

<div align="center">
  <img src="./images/8-5-归约操作.png" alt="8-5-归约操作" width="800">
  <p><em>图 5. 归约操作</em></p>
</div>

如图 5 所示，四卡数据并行同步梯度时，先经 **Reduce-Scatter** 按行求和并将分片分别留在 A–D，再经 **All-Gather** 同步全员，即可在带宽受限场景下跑满 All-Reduce 的理论上限。

### 2.4 GPU和TPU

<div align="center">
  <img src="./images/8-6-GPU和TPU.png" alt="8-6-GPU和TPU" width="800">
  <p><em>图 6. GPU和TPU</em></p>
</div>

在集群组网层面，GPU 与 TPU 走了两条截然不同的路线：

- **GPU 胖树（Fat-Tree）拓扑**：节点内 8 卡经 NVSwitch 全互联，节点间经多层交换机扩展（约 **256 卡**机柜域内保持高对分带宽，超出后经较慢的 spine switches）。胖树天然适配随机、不可预测的通信（如 MoE）。
- **TPU 环面网格（Torus）拓扑**：单芯片仅与邻居极速直连并首尾环绕成 2D/3D 网格，拓扑极简且易于扩展。密集型 Ring 通信只需邻居传输，效率不输全互联；谷歌 **TPU v6e（Trillium）** 片间互联（ICI）仍采用固定 **2D 环面（单 Pod 最多 256 芯片，无片间 OCS）**，跨 Pod 走 Jupiter DCN；面对不规则 MoE All-to-All，v6e 主要依赖编译器映射优化，而 **TPU v4 / v5p** 等 3D 环面大 Pod 则可进一步借助片间光电路交换（OCS）重构拓扑缓解多跳延迟。
- **极端硬件权衡（华为 CloudMatrix 384）**：昇腾 910C 单芯片算力弱于单颗 NVIDIA Blackwell GPU（B200），但 CloudMatrix 384 通过**全光互连（光纤与高速光模块）配合两级 UB 电交换芯片**将 **384 颗芯片**全互联成超节点，总 BF16 算力达 72 卡 GB200 NVL72 的 **1.7 倍**；代价是整机功耗达 **3.9 倍**（每 FLOP 功耗约 **2.3 倍**），以规模与功耗换算力和互联。

---

## 3 核心并行策略

摸清“机内快、跨机慢”的硬件约束后，下一步便是按维度逐层拆解**显存与计算**：先用数据并行（DP / ZeRO / FSDP）拆分状态，再以流水线（PP）、张量与序列并行（TP+SP）以及上下文/专家并行（CP/EP）攻克模型与激活瓶颈，最终汇总为工业界 3D/4D 协同与容错实战。

### 3.1 数据并行（Data Parallelism）

数据并行的思想是**复制模型、分片批次**，源于随机梯度下降（SGD）：

$$
\theta_{t+1} = \theta_t - \frac{\eta}{B} \sum_{i=1}^{B} \nabla f(x_i)
$$

将批次 $B$ 均分给 $N_d$ 张卡（每卡处理 $B/N_d$ 样本），各卡独立算完局部梯度后，通过一次 All-Reduce 求平均，再各自同步更新参数。当批次足够大时，通信（每次约 **$2\Psi$** 参数元素）可被计算掩盖，但**朴素 DDP 对显存零优化**——每卡必须完整复制参数、梯度与优化器状态。

<div align="center">
  <img src="./images/8-7-朴素数据并行中的内存使用情况.png" alt="8-7-朴素数据并行中的内存使用情况" width="800">
  <p><em>图 7. 朴素数据并行中的内存使用情况</em></p>
</div>

在 FP16/BF16 混合精度 + Adam 训练下，设模型参数量为 $\Psi$，每参数需占 **16 字节**（相当于 BF16 权重的 8 倍或 FP32 权重的 4 倍），明细如下：

| 状态组件 | 数值精度 | 每参数显存 | 作用说明 |
| :--- | :---: | :---: | :--- |
| 模型参数（Weights） | FP16 / BF16 | 2 字节 | 前向与反向矩阵运算权重 |
| 梯度（Gradients） | FP16 / BF16 | 2 字节 | 反向传播得到的参数导数 |
| 主权重（Master Weights） | FP32 | 4 字节 | 混合精度更新中维持数值稳定性 |
| Adam 一阶矩（Momentum） | FP32 | 4 字节 | 记录历史梯度的指数移动平均 |
| Adam 二阶矩（Variance） | FP32 | 4 字节 | 记录历史梯度方差估计 |
| **合计（5 个参数量级张量）** | **混合精度** | **16 字节** | **其中优化器状态独占 $K=12$ 字节（75%）** |

**ZeRO：消除数据并行的显存冗余**

<div align="center">
  <img src="./images/8-8-ZeRO示意图.png" alt="8-8-ZeRO示意图" width="800">
  <p><em>图 8. ZeRO示意图</em></p>
</div>

<div align="center">
  <img src="./images/8-9-优化器状态分片.png" alt="8-9-优化器状态分片" width="800">
  <p><em>图 9. 优化器状态分片</em></p>
</div>

图 8–图 9 揭示了核心突破口：**优化器状态占去 75% 模型状态显存**，而每张卡其实不必保存全量状态。以 64 卡训练 7.5B 模型（全量状态 120 GB）为例，ZeRO 沿三个阶段逐步消除冗余（具体显存与通信量见后文对比表）。

**ZeRO 阶段 1（$P_{os}$）：优化器状态分片**

<div align="center">
  <img src="./images/8-10-ZeRO工作阶段1.png" alt="8-10-ZeRO工作阶段1" width="800">
  <p><em>图 10. ZeRO工作阶段1</em></p>
</div>

以 4 卡为例，ZeRO-1 利用 `All-Reduce = Reduce-Scatter + All-Gather` 将单步训练改写为四步：

1. 各卡处理不同微批次，独立算完完整梯度。
2. 对梯度执行 **Reduce-Scatter**，每卡仅归约并保留自己负责那 $1/N_d$ 参数的聚合梯度。
3. 各卡用本地持有的分片优化器状态，仅更新自己负责的参数分片。
4. 执行 **All-Gather** 将更新后的参数分片同步回全员。

总通信量仍为 **$2\Psi$**（与 DDP 完全一致），几乎是“免费”砍掉了绝大部分优化器显存。

**ZeRO 阶段 2（$P_{os+g}$）：梯度与优化器状态分片**

<div align="center">
  <img src="./images/8-11-ZeRO工作阶段2.png" alt="8-11-ZeRO工作阶段2" width="800">
  <p><em>图 11. ZeRO工作阶段2</em></p>
</div>

<div align="center">
  <img src="./images/8-12-ZeRO工作阶段2的工作流程.png" alt="8-12-ZeRO工作阶段2的工作流程" width="800">
  <p><em>图 12. ZeRO工作阶段2的工作流程</em></p>
</div>

ZeRO-2 进一步将**梯度分片**（各卡保留完整参数 + 分片梯度 + 分片优化器状态），反向传播采取“边算边传、用完即放”：

- **逐层即时归约**：每算完一层梯度，立刻归约并发送至负责该参数分片的目标 GPU。
- **即时释放显存**：非负责卡无需保留该层梯度，传输完成即刻释放显存。
- **本地更新与同步**：反向结束后各卡已集齐所属分片的聚合梯度，本地更新后再经 All-Gather 同步参数。

尽管分桶同步会引入少量调度开销，每次仅传分片梯度，**总通信量仍维持 $2\Psi$**。

**ZeRO 阶段 3（$P_{os+g+p}$）：全量分片与 FSDP**

<div align="center">
  <img src="./images/8-13-ZeRO工作阶段3.png" alt="8-13-ZeRO工作阶段3" width="800">
  <p><em>图 13. ZeRO工作阶段3</em></p>
</div>

<div align="center">
  <img src="./images/8-14-FSDP的原理.png" alt="8-14-FSDP的原理" width="800">
  <p><em>图 14. FSDP的原理</em></p>
</div>

ZeRO-3（PyTorch 中的 **FSDP**）连参数本身也彻底分片，按层动态请求完整权重、用完即释放。

单层参数在每个训练步中会经历**三次集合通信**，总通信量由此从 $2\Psi$ 增至 **$3\Psi$**：

- **前向 All-Gather**：算前收集完整权重，算完立刻释放非本地权重（但前向激活仍需驻留显存）。
- **反向 All-Gather**：反向算梯度前再次按需收集权重，用完随即释放。
- **反向 Reduce-Scatter**：将局部梯度归约分片回各自负责节点并释放多余梯度，本地更新后**无需再同步完整参数**。

<div align="center">
  <img src="./images/8-15-FSDP的实际工作情况.png" alt="8-15-FSDP的实际工作情况" width="800">
  <p><em>图 15. FSDP的实际工作情况</em></p>
</div>

FSDP 实际效率极高的秘诀在于**多流预取与通信计算重叠**。如图 15 的计算图 $y = (W_1 W_0 + W_2 W_0)x$ 所示，CPU 调度器会超前于 GPU 下发异步指令：

- **前向预取与复用**：`FWD 0` 运行期间，后台通信流同步预取 $W_1$（`AG1`）并接续预取 $W_2$；$W_0$ 复用两次无需重复拉取，用完即释放（黄色区块）。
- **反向无缝衔接**：`FWD 2` 结束时反向所需的 `AG2` 已提前就绪，可直接进入 `BWD 2` 与 `BWD 0`。

借助重叠，多出的 50% 通信量往往仅造成 **10%–20%** 吞吐损失；代价是需预留临时预取缓冲，且尚未缩减持续驻留的激活显存。

**DDP 与 ZeRO 各阶段对比总结**

（注：下表单卡显存按**字节**计；通信量沿用 ZeRO 论文惯例按**参数元素数**计，BF16/FP16 下每元素 2 字节，即 $2\Psi / 3\Psi$ 对应 $4\Psi / 6\Psi$ 字节。）

| 策略 | 分片对象 | 单卡显存（7.5B / 64 卡） | 通信量与同步时机 |
| :--- | :--- | :---: | :--- |
| **朴素 DDP** | 无（全量复制） | 120 GB（$16\Psi$ 字节） | $2\Psi$；反向结束后 All-Reduce，无显存扩展 |
| **ZeRO-1**（$P_{os}$） | 优化器状态 | 31.4 GB（$4\Psi + 12\Psi/N_d$ 字节） | $2\Psi$；Reduce-Scatter + 更新后 All-Gather，几乎零额外开销 |
| **ZeRO-2**（$P_{os+g}$） | 优化器状态 + 梯度 | 16.6 GB（$2\Psi + 14\Psi/N_d$ 字节） | $2\Psi$；反向逐层/分桶归约并实时释放梯度，少量调度开销 |
| **ZeRO-3 / FSDP**（$P_{os+g+p}$） | 优化器状态 + 梯度 + 参数 | 1.9 GB（$16\Psi/N_d$ 字节） | $3\Psi$；前反向按需 All-Gather + 反向 Reduce-Scatter，靠预取隐藏延迟 |

ZeRO/FSDP 最大的工程优势在于**对模型结构无侵入**，只需外层封装即可并行化。

<div align="center">
  <img src="./images/8-16-ZeRO的实际工作情况.png" alt="8-16-ZeRO的实际工作情况" width="800">
  <p><em>图 16. ZeRO的实际工作情况</em></p>
</div>

图 16 以 8 卡 80 GB 节点按 **12 字节/参数**（不含 4 字节 FP32 主权重与激活显存）给出了单卡承载理论上限：从基线的 **6.67B** 依次扩展至 ZeRO-1 的 **16B**、ZeRO-2 的 **24.62B** 与 ZeRO-3 的 **53.33B**（精确 8 倍线性扩展）。

**数据并行的根本局限：临界批次大小与激活瓶颈**

<div align="center">
  <img src="./images/8-17-批次大小存在边际效益.png" alt="8-17-批次大小存在边际效益" width="800">
  <p><em>图 17. 批次大小存在边际效益</em></p>
</div>

- **临界批次大小（Critical Batch Size）**：每卡至少处理 1 个样本，故 DP 并行度受限于全局批次大小。OpenAI 研究（图 17）表明，批次超过临界点后梯度降噪收益急剧递减，瓶颈转向更新步数——**全局批次是必须被多种并行策略共享的稀缺资源**。
- **激活显存无法缩减**：所有 DP/ZeRO 变体均不切分单卡**激活值显存**，且 ZeRO-1/2 分别存在 $4\Psi$ 与 $2\Psi$ 字节的固有显存下界。

要在不扩大批次的前提下同时拆分参数与激活，必须转向**模型并行**——设备间传递的是**激活值**而非完整参数。

---

### 3.2 模型并行（Model Parallelism）

模型并行同样将参数分散到多张 GPU，但通信对象由权重变为激活值。下面依次拆解按深度切分的**流水线并行**、按宽度切分的**张量并行**、面向 MoE 的**专家并行**，以及补齐逐点激活分片的**序列并行**。

**流水线并行（Pipeline Parallelism, PP）**

<div align="center">
  <img src="./images/8-18-逐层并行.png" alt="8-18-逐层并行" width="800">
  <p><em>图 18. 逐层并行</em></p>
</div>

<div align="center">
  <img src="./images/8-19-层状并行的问题.png" alt="8-19-层状并行的问题" width="800">
  <p><em>图 19. 层状并行的问题</em></p>
</div>

流水线并行沿**网络深度（层边界）**切分模型，前向逐级发送激活、反向逐级回传梯度。若朴素串行执行（图 19），下游干等上游，每卡有效利用率仅 $1/p$，产生巨量空闲“气泡”。

<div align="center">
  <img src="./images/8-20-流水线架构.png" alt="8-20-流水线架构" width="800">
  <p><em>图 20. 流水线架构</em></p>
</div>

为此，**微批次流水线**将单批次拆为 $m$ 个微批次（图 20 中 $m=4$），上游算完第 1 份即向下游传递并立刻启动第 2 份。设阶段数为 $p$，则**气泡与有效计算之比**为 $\frac{p-1}{m}$（占总步时 $\frac{p-1}{m+p-1}$），必须依靠足够大的 $m$ 稀释气泡——这再次与 DP 争夺批次容量。

PP 虽有气泡，却是跨机扩展的核心支柱：它按层切分参数与激活，且只需相邻阶段**点对点**传递边界激活，避开了大规模全局 All-Reduce。因此 GPU 集群普遍采取**机内 TP（用满 NVLink）+ 跨机 PP + 外层 DP**（而在高带宽环面互联的 TPU 上，纯 DP + TP 更易扩展）。

<div align="center">
  <img src="./images/8-21-批次尺寸和利用率关系.png" alt="8-21-批次尺寸和利用率关系" width="800">
  <p><em>图 21. 批次尺寸和利用率关系</em></p>
</div>

图 21 印证了微批次规模的决定性作用：批次为 8 时随阶段增加利用率骤降，而批次增至 128 时即便扩大流水线仍维持高利用率。

**1F1B、零气泡与 DualPipe 调度演进**

<div align="center">
  <img src="./images/8-22-其他的流水线策略.png" alt="8-22-其他的流水线策略" width="800">
  <p><em>图 22. 其他的流水线策略</em></p>
</div>

朴素微批次调度（**GPipe**）要求先跑完全部 $m$ 个微批次的前向，再统一启动反向。所有中间激活被迫全程滞留显存（峰值 **$O(m)$**），大微批下极易显存溢出。

**1F1B（PipeDream-Flush）** 通过前反向交替尽早消费并释放旧激活，将峰值激活压至 **$O(p)$**。第 $i$ 级设备（$i \in \{0,\dots,p-1\}$）严格按三阶段推进：

1. **预热阶段**：连续执行 $(p-i-1)$ 次前向以填满流水线（末级 $i=p-1$ 无需预热，首级预热 $p-1$ 次）。
2. **稳态阶段**：进入“1 前向 + 1 反向”交替循环，每产出一份新激活即消费并释放一份旧激活，同时驻留激活数恒定为 **$p-i$** 份，与 $m$ 无关。
3. **冷却阶段**：全部前向结束后，依次执行剩余反向直至清空流水线。

> **关键辨析**：标准 1F1B 将峰值激活从 $O(m)$ 压至 $O(p)$，但因每次同步更新（flush）前后串行依赖不变，其**气泡总量与 GPipe 完全相同**，仍为 $(p-1)(t_f+t_b)$。

<div align="center">
  <img src="./images/8-23-零气泡流水线技术.png" alt="8-23-零气泡流水线技术" width="800">
  <p><em>图 23. 零气泡流水线技术</em></p>
</div>

要进一步压缩气泡，一种路线是 **Interleaved 1F1B**（每卡交错负责 $v$ 个非连续子层，以 $v$ 倍点对点通信换取气泡降至约 $1/v$）。

另一种突破是**零气泡流水线**（Qi et al., 2024，图 23），它将反向传播拆解为两个独立子任务：

- **$B$（激活梯度传播）**：计算对本层输入的梯度，存在严格跨阶段依赖，必须优先按序回传。
- **$W$（权重梯度计算）**：仅依赖同微批次前向激活与本层 $B$ 算得的中间激活梯度（如 $\nabla_z L$），**不阻塞其他（上游）阶段的反向传播**，可延后并精准塞入空闲气泡时段。

DeepSeek-V3 的 **DualPipe** 在此基础上采用双向送入微批次 + $B/W$ 拆分，兼顾近零气泡与跨节点通信隐藏。

| 调度策略 | 峰值激活 / 参数显存 | 气泡比例 / 特征 | 核心特点与代价 |
| :--- | :---: | :---: | :--- |
| **GPipe** | 激活 $O(m)$（全微批缓存） | $\frac{p-1}{m+p-1}$（气泡/计算 $= \frac{p-1}{m}$） | 先全前向再全反向，大微批下易显存爆炸 |
| **1F1B（PipeDream-Flush）** | 激活 $O(p)$（第 $i$ 级存 $p-i$ 份） | 与 GPipe 相同：$\frac{p-1}{m+p-1}$ | 预热-稳态-冷却交替释放激活，气泡总量未减 |
| **交错 1F1B（Interleaved）** | 激活略高于 1F1B | 按虚拟阶段数 $v$ 降至约 $1/v$ | 每卡持 $v$ 个不连续子层，P2P 通信量增至 $v$ 倍（基数小） |
| **零气泡（Zero-Bubble）** | 激活接近 1F1B 级别 | 趋近于 0 | 拆分反向为 $B$ 与 $W$，将不阻塞其他阶段回传的 $W$ 填入气泡 |
| **DualPipe（DeepSeek-V3）** | 激活 $p+1$ 份 + **$2\times$ 参数副本** | 极低（深度重叠通信） | 双向微批次 + $B/W$ 拆分；靠大 EP 摊薄参数副本，工程极复杂 |

（注：工业界 PP 调度实现复杂度极高，业内曾出现某前沿实验室全团队仅两人彻底掌握 PP 底座、一人离职后仅剩单点支撑的案例。）

**张量并行（Tensor Parallelism, TP）**

相比 PP 沿深度切层，**张量并行**沿**矩阵宽度（隐藏维度）**切分大矩阵乘法，完全没有气泡且不消耗批次大小。

<div align="center">
  <img src="./images/8-24-矩阵乘法分割示例.png" alt="8-24-矩阵乘法分割示例" width="800">
  <p><em>图 24. 矩阵乘法分割示例</em></p>
</div>

<div align="center">
  <img src="./images/8-25-MLP示例.png" alt="8-25-MLP示例" width="800">
  <p><em>图 25. MLP示例</em></p>
</div>

以经典两层 MLP $Z = \text{dropout}(\text{GeLU}(X A) B)$ 为例（图 25）：第一层按列切分为 $A_1, A_2$，第二层按行切分为 $B_1, B_2$，两同步点 $f, g$ 呈严格对偶：

- **前向**：$f$ 为 Identity（复制输入 $X$），各卡独立算完 $Y_i B_i$ 后，在 $g$ 处执行 **All-Reduce** 求和得完整输出 $Z$。
- **反向**：角色反转——$g$ 为 Identity，梯度沿各卡回传后，在 $f$ 处执行 **All-Reduce** 聚合输入梯度。

单个子块前反向各需 1 次 All-Reduce；完整 Transformer 层（注意力 + MLP）共需 **4 次 All-Reduce**，每层总通信量约 **$8\frac{t-1}{t}bsh$ 元素**（约 8 倍残差激活体积，BF16 下折合 $16\frac{t-1}{t}bsh$ 字节）。

<div align="center">
  <img src="./images/8-26-张量并行的条件.png" alt="8-26-张量并行的条件" width="800">
  <p><em>图 26. 张量并行的条件</em></p>
</div>

图 26 的 Hugging Face 实测曲线直白地划出了 TP 的硬件红线：

- **单机 8 卡 NVLink 内**：TP 从 2→4→8，单卡吞吐每次仅降 **10.8% / 12.2%**（累计约 22%），代价完全可控。
- **跨机扩展（> 8 卡）**：一旦越过 NVLink 边界，16 卡较 8 卡暴跌 **42.7%**，32 卡较 16 卡再跌 **65.6%**。

相比 PP，TP **没有气泡、不消耗全局批次**，但每层通信量高达 8 倍残差激活（PP 仅点对点传单份边界激活）。因此工程铁律是：**机内优先 TP（通常 2–8 卡），跨机切 PP 与 DP**（极少数如 DeepSeek-V3 放弃 TP 改走大 EP + PP）。

**专家并行（Expert Parallelism, EP）**

在 MoE 模型中，**专家并行（EP）** 与 TP 同样拆分 MLP 层，但切分粒度截然不同：

- **保留完整 GEMM**：TP 切碎单个大矩阵易导致算子过小、GPU 利用率骤降；EP 让每张卡保留完整的专家矩阵，维持高计算效率。
- **天然契合路由**：MoE 本就需要将 token 路由至目标专家，EP 直接按路由分发 token，比 TP 搬运稠密大块激活自然得多。

NVIDIA Megatron 官方指南因此明确建议：**MoE 场景优先 EP 而非 TP（EP over TP）**。

EP 采用 **All-to-All** 通信分发并回收 token，对尾延迟极度敏感，催生了专用底层库：

- **DeepSeek DeepEP**：开源 MoE 通信库，甚至在 PTX 层借用公开只读加载指令 `ld.global.nc.L1::no_allocate.L2::256B` 读取易变数据以榨干延迟（可编译关闭）。
- **NVIDIA Hybrid EP**：NVIDIA 官方推出的底层硬件加速专家分发/合并通信库。

同时，前沿框架正打破早期“DP 副本与 EP 强绑定”的限制，并对**稠密注意力层与稀疏 MoE 层解耦配置**——注意力用高 TP，MoE 用极低 TP 甚至 0 TP，由 EP 主导。

**序列并行（Sequence Parallelism, SP）**

<div align="center">
  <img src="./images/8-27-内存小结.png" alt="8-27-内存小结" width="800">
  <p><em>图 27. 内存小结</em></p>
</div>

<div align="center">
  <img src="./images/8-28-激活内存的使用.png" alt="8-28-激活内存的使用" width="800">
  <p><em>图 28. 激活内存的使用</em></p>
</div>

训练显存峰值往往落在反向初期（图 27：旧激活未清、新梯度已增）。图 28 显示，即便靠 TP/PP 压平了参数与优化器状态，**激活显存仍持续攀升**。无并行与重计算时，标准 Transformer **每层激活显存**（16-bit，单位：字节）为：

$$
\text{每层激活内存} = sbh \left(34 + 5 \frac{as}{h}\right)
$$

其中 $a$ 为注意力头数，$b$ 为微批次大小，$s$ 为序列长度，$h$ 为隐藏维度，$t$ 为张量并行度。左侧 $34sbh$ 来自注意力投影、MLP 及逐点算子；右侧展开为 $5as^2b$，对应 softmax 与 dropout 的序列二次项（可由 **FlashAttention / 选择性激活重计算**大幅消除）。

仅启用 TP 切分矩阵运算后，每层激活变为：

$$
\text{Activations memory per layer} = sbh \left(10 + \frac{24}{t} + 5\frac{as}{ht}\right)
$$

仍有无法随 $t$ 缩减的 **$10sbh$ 常量项**，来自 LayerNorm、Dropout 等非矩阵逐点操作。

<div align="center">
  <img src="./images/8-29-序列并行.png" alt="8-29-序列并行" width="800">
  <p><em>图 29. 序列并行</em></p>
</div>

**序列并行（SP）** 将这些沿序列独立的逐点算子按序列轴切分到 $t$ 张卡，在 SP 与 TP 边界引入共轭算子 $g$ 与 $\bar{g}$：**前向**在 $g$ 处 **All-Gather** 汇集全序列、在 $\bar{g}$ 处 **Reduce-Scatter** 聚合后重按序列分片；**反向**严格互换。由于 `All-Gather + Reduce-Scatter` 通信量严格等于原 TP 的 `All-Reduce`，SP 实现了**零额外通信开销**的逐点激活分片。

<div align="center">
  <img src="./images/8-30-序列并行2.png" alt="8-30-序列并行2" width="800">
  <p><em>图 30. 序列并行2</em></p>
</div>

叠加 **TP + SP + 选择性激活重计算（FlashAttention）** 后，每层激活显存（16-bit 字节）化简为工程估算常用的简洁基准：

$$
\text{每层激活内存} = \frac{34 \cdot s \cdot b \cdot h}{t}
$$

若进一步开启全层激活重计算，每层可压至 **$2sbh/t$ 字节**（仅存层输入），代价是显著增加前向重算开销。

### 3.3 其他的并行策略

<div align="center">
  <img src="./images/8-31-其他的并行策略.png" alt="8-31-其他的并行策略" width="800">
  <p><em>图 31. 其他的并行策略</em></p>
</div>

面对超长序列训练，**上下文并行（Context Parallelism, CP）** 又称**环形注意力（Ring Attention）**，专门用于分摊注意力层的计算与激活显存。

其思路与 FlashAttention 的在线分块（tiling）一脉相承：将查询 $Q$ 沿序列维切分到各卡，键 $K$ 与值 $V$ 沿设备环依次传递并在线累积局部得分，从而避免任何单卡实例化完整的 $O(s^2)$ 注意力矩阵。

例如 **Llama 3 405B** 在 128K 长上下文预训练阶段，将 CP 从 1 升至 **16**、DP 从 128 降至 **8**（保持总规模 16,384 卡不变），以容纳超长序列的激活显存。

### 3.4 总结

<div align="center">
  <img src="./images/8-32-并行策略总结.png" alt="8-32-并行策略总结" width="800">
  <p><em>图 32. 并行策略总结</em></p>
</div>

> 注：图 32 中“流水线”带宽列的“激活函数”实指层间**激活值**（activations），“DDP/ZeRO1”内存列的“无缩放”指参数与激活无线性缩放（ZeRO-1 已切分优化器状态），精确口径以下表为准。

六大并行维度的核心权衡汇总如下（注：仅 **DP 与 PP 消耗全局批次**，TP/SP/CP/EP 均不消耗批次大小；而 FSDP 虽有 $3\Psi$ 通信量，靠多流重叠实际损耗仅约 10%–20%）：

| 并行策略 | 切分维度 | 通信原语与通信量 | 带宽依赖与适用范围 |
| :--- | :--- | :--- | :--- |
| **DP / ZeRO-1** | 数据批次（Batch） | All-Reduce（或 RS+AG），每步 $2\Psi$ | 带宽要求低；适合跨机扩展，消耗全局批次，参数与激活无线性缩放 |
| **ZeRO-3 / FSDP** | 批次 + 参数/梯度/优化器 | 前反向按需 AG + 反向 RS，每步 $3\Psi$ | 中等（依赖多流预取重叠）；跨机通用且架构无关，但不减少激活显存 |
| **流水线并行（PP）** | 模型深度（Layer） | 相邻阶段点对点 Send/Recv 激活值 | 带宽依赖最低；适合跨机切分超大模型，需消耗微批次数掩盖气泡 |
| **张量 + 序列并行（TP + SP）** | 矩阵宽度 + 逐点算子序列 | 每层 4 次 All-Reduce（或等量 AG+RS），约 $8\frac{t-1}{t}bsh$ 元素 | 极高（依赖 NVLink/NVSwitch）；限于单机内（通常 $\le 8$），不消耗批次大小 |
| **上下文并行（CP）** | 序列长度（长上下文注意力） | 环形传递 KV（Ring Attention） | 中高；专用于超长序列（如 128K）分摊注意力计算与激活显存 |
| **专家并行（EP）** | MoE 专家维度（Expert） | All-to-All 分发与回收 token | 对延迟极敏感；MoE 场景优先于 TP，常配合 DeepEP 等专用通信库 |

<div align="center">
  <img src="./images/8-33-模型并行和张量并行.png" alt="8-33-模型并行和张量并行" width="800">
  <p><em>图 33. 模型并行和张量并行</em></p>
</div>

图 33 揭示了**批次大小与 GPU 数量之比**如何决定最优并行区间：

- **小批次 + 大集群（图下半区）**：受通信瓶颈拖累，算力大量闲置在等待同步上。
- **中等批次**：联合 **FSDP + 模型并行（MP/TP）** 可率先跨入计算瓶颈区，充分释放 FLOPS。
- **超大批次**：计算耗时远大于通信耗时，仅凭纯 FSDP 即可高效扩展。

<div align="center">
  <img src="./images/8-34-3D并行.png" alt="8-34-3D并行" width="800">
  <p><em>图 34. 3D并行</em></p>
</div>

组合 **3D / 4D 并行**（含 EP/CP 亦称 5D 并行）可遵循三步经验法则：

1. **机内先装 TP + SP**：优先用满单机高速 NVLink 域（通常 $\le 8$ 卡）。
2. **跨机补 FSDP 或 PP**：单机装不下时跨机叠加 ZeRO-3/FSDP 或 PP，直至显存满足。
3. **剩余卡全给 DP**：若全局批次受限，用**梯度累积**降低跨机同步频率。

> **带宽映射优先级（由内到外）**：**TP $\to$ CP $\to$ PP $\to$ DP**（最耗带宽留机内，最耐延迟放跨机）。

**典型论文与前沿大模型实践案例**

<div align="center">
  <img src="./images/8-35-Narayanan论文.png" alt="8-35-Narayanan论文" width="800">
  <p><em>图 35. Narayanan论文</em></p>
</div>

<div align="center">
  <img src="./images/8-36-3D并行的收益.png" alt="8-36-3D并行的收益" width="800">
  <p><em>图 36. 3D并行的收益</em></p>
</div>

<div align="center">
  <img src="./images/8-37-张量并行的最优解.png" alt="8-37-张量并行的最优解" width="800">
  <p><em>图 37. 张量并行的最优解</em></p>
</div>

<div align="center">
  <img src="./images/8-38-激活值的重新计算.png" alt="8-38-激活值的重新计算" width="800">
  <p><em>图 38. 激活值的重新计算</em></p>
</div>

Narayanan 等人（2021）的 Megatron-LM 3D 并行消融给出了清晰实证：

- **近线性算力扩展（图 35–36）**：从 1.7B 到 1T 参数均维持 **43%–52%** 峰值算力利用率，随卡数扩张保持近恒定单卡吞吐。
- **黄金配比（图 35、37）**：TP 增至 **8**（贴合单机 8 卡 NVLink）即达最优并封顶；随模型变大，PP 递增而 DP 因与 PP 争夺批次容量而递减。
- **以重算换批次（图 38）**：**激活重计算**释放的显存可换取更大批次、稀释流水线气泡，整体吞吐收益往往远超重算成本。

前沿大模型的实战配置（下表）清晰印证了上述法则：小模型直上纯 FSDP，稠密大模型走经典 `ZeRO-1 + TP/SP + PP`（TPU 集群因高带宽省去 PP），而前沿 MoE 模型普遍以大规模 EP 替代或压缩 TP。

| 模型 | 并行策略组合 | 细节说明 |
|------|-------------|----------|
| **DeepSeek V1** | ZeRO-1 + TP + SP + PP | 标准稠密模型策略 |
| **DeepSeek V3** | ZeRO-1 + 16 PP + 64 EP | 用大规模 EP 替代 TP，MoE 模型 |
| **Yi (稠密)** | ZeRO-1 + TP + PP | 经典三件套 |
| **Yi-lightning (MoE)** | 用 EP 替代 TP | MoE 化后策略调整 |
| **Llama 3 405B** | 预训练：TP=8, CP=1, PP=16, DP=128 | 长上下文阶段将 CP 调至 16，DP 降至 8 |
| **Mixtral 8×22B**（Megatron-Core 参考配方） | EP=8, PP=4, TP=4 | 非官方披露；TP 用于解耦的注意力层 |
| **Gemma 2 (TPU)** | GSPMD + 类 ZeRO-3 分片（等价 FSDP+TP），无 PP | 基于 JAX + Pathways 自动分片，利用 TPU 大网格高带宽免去流水线 |
| **Qwen3-235B-A22B**（Megatron 参考配方） | EP=32, PP=8, TP=2 | 官方报告未披露并行度；MoE 型号参考高 EP 路线 |
| **OLMo 7B** | 纯 FSDP | 小模型仅用 FSDP 即可 |

**万卡容错实战（Llama 3 405B 54 天快照）**

在万卡集群中，硬件故障已是常态而非例外。Meta 披露，在预训练的一段 **54 天快照**中，共发生 **466 次**作业中断（47 次计划内维护 + **419 次意外中断**）：

- **显性硬件故障**：**148 次**源于故障 GPU（论文表 5 标 **30.1%**，按 148/419 计约 **35.3%**），**32 次**（7.6%）来自计划外主机维护，其余涵盖 HBM3 故障、网络异常与软件缺陷。
- **隐蔽静默损坏**：比宕机更棘手的是**静默数据损坏（Silent Data Corruption）**——GPU 无任何报错却算出错误数值，直接毁掉训练。因此，现代训练底座必须内建冗余容错、健康监测与自动恢复。

---

## 4 多GPU并行优化与分布式训练系统实践基础

理解上层并行策略与工业界配比法则后，本章后半段下沉到底层系统实现——先锚定从片上缓存到跨机网络的**存储通信金字塔**，并完整梳理驱动所有并行策略的 **7 种集合通信原语**。

### 4.1 基础构建模块

<div align="center">
  <img src="./images/8-39-多GPU架构图.png" alt="8-39-多GPU架构图" width="800">
  <p><em>图 39. 多GPU架构图</em></p>
</div>

图 39 展示了完整硬件层级：多节点 × 8 卡 × 多 SM（内含 ALU）。数据访问速度由快到慢（容量由小到大）呈四级金字塔：

1. **SM 片上 L1 / 共享内存**：最快最小，是单卡融合与分块（tiling）的主战场。
2. **单卡 HBM**：容量更大，带宽明显低于片上内存。
3. **机内 NVLink / NVSwitch**：同节点 GPU 高速直连。
4. **跨节点网络（InfiniBand / 以太网）**：延迟最高、带宽最低。

> **核心原则**：分布式优化与单卡优化同源——尽量提高算术强度、减少跨慢速层级的数据搬运，让 GPU 持续满载。

### 4.2 集体通信原语

集合通信为多进程协同提供了比手工收发更优雅的抽象，先明确两个基本概念：**`world_size`** 为参与进程总数，**`rank`** 为单个进程编号（`0` 到 `world_size - 1`，勿与矩阵的秩混淆）。

下面通过图 40–图 46 直观对照 7 种核心原语的数据流向（模式、瓶颈通信量与用途汇总见下方速查表）：

<div align="center">
  <img src="./images/8-40-广播机制.png" alt="8-40-广播机制" width="800">
  <p><em>图 40. 广播机制</em></p>
</div>

- **Broadcast**：将指定 rank 的张量完整复制给全部 rank。

<div align="center">
  <img src="./images/8-41-散射.png" alt="8-41-散射" width="800">
  <p><em>图 41. 散射</em></p>
</div>

- **Scatter**：将单卡上的不同数据块分别分发给对应 rank。

<div align="center">
  <img src="./images/8-42-Gather.png" alt="8-42-Gather" width="800">
  <p><em>图 42. Gather</em></p>
</div>

- **Gather**：Scatter 的逆操作，将各卡分片汇集拼接到单个目标 rank。

<div align="center">
  <img src="./images/8-43-Reduce.png" alt="8-43-Reduce" width="800">
  <p><em>图 43. Reduce</em></p>
</div>

- **Reduce**：对各卡张量执行归约计算（如求和），结果仅留存在单个目标 rank。

<div align="center">
  <img src="./images/8-44-AllGather.png" alt="8-44-AllGather" width="800">
  <p><em>图 44. AllGather</em></p>
</div>

- **All-Gather**：拼接各卡分片并将完整结果同步给所有 rank。

<div align="center">
  <img src="./images/8-45-reduce_scatter.png" alt="8-45-reduce_scatter" width="800">
  <p><em>图 45. reduce_scatter</em></p>
</div>

- **Reduce-Scatter**：全局归约后按块切分，第 $i$ 个 rank 仅获得第 $i$ 块结果。

<div align="center">
  <img src="./images/8-46-all_reduce.png" alt="8-46-all_reduce" width="800">
  <p><em>图 46. all_reduce</em></p>
</div>

- **All-Reduce**：全局归约并将完整结果同步给全员，等价于 `Reduce-Scatter + All-Gather`。

> **命名速记**：`Reduce` 执行满足结合律/交换律的归约（`SUM`/`PROD`/`MIN`/`MAX`；`AVG` 底层常由 `SUM` 除以设备数实现）；`Scatter` 与 `Gather` 互逆；前缀 **`All`** 表示结果同步给全员，且 `All-Reduce = Reduce-Scatter + All-Gather`。

**集合通信原语速查表**

| 原语 | 通信模式与效果 | 单卡/瓶颈通信量（总量 $S$） | 典型分布式训练用途 |
| :--- | :--- | :---: | :--- |
| **Broadcast** | 1 对多：单卡张量复制到全部设备（图 40） | $S$ | 参数初始化同步、主节点配置广播 |
| **Scatter** | 1 对多：单卡数据切分并分发不同分片（图 41） | $\frac{N-1}{N}S$ | 批次数据或分片张量分发 |
| **Gather** | 多对 1：各卡不同分片拼接到单个目标卡（图 42） | $\frac{N-1}{N}S$ | 汇总各卡评估指标或输出日志 |
| **Reduce** | 多对 1：各卡张量归约（如求和）到单卡（图 43） | $S$ | 单节点汇总统计量或梯度 |
| **All-Gather** | 多对多：各卡分片拼接并广播给所有卡（图 44） | $\frac{N-1}{N}S$ | ZeRO / FSDP 参数重建、SP 进入 TP 区 |
| **Reduce-Scatter** | 多对多：全局归约后按块分散给各卡（图 45） | $\frac{N-1}{N}S$ | ZeRO 梯度归约分片、SP 离开 TP 区 |
| **All-Reduce** | 多对多：全局归约并将完整结果同步给所有卡（图 46） | $2\frac{N-1}{N}S \approx 2S$ | DDP 梯度同步、TP 激活/梯度聚合 |

## 5 硬件架构与通信层级

集合通信原语的真实速度取决于底层物理链路与通信库调度：本节拆解 **PCIe/以太网到 NVLink/NVSwitch 的硬件演进**，并通过 **PyTorch + NCCL** 运行第一段多进程集合通信代码。

### 5.1 GPU的硬件架构

<div align="center">
  <img src="./images/8-47-典型的GPU硬件架构.png" alt="8-47-典型的GPU硬件架构" width="800">
  <p><em>图 47. 典型的GPU硬件架构</em></p>
</div>

普通服务器（图 47）依赖通用外设总线 **PCIe**（当前主流 PCIe 5.0 x16 单向约 63 GB/s，即便是前瞻的 PCIe 7.0 x16 单向有效带宽亦约 242 GB/s）与传统以太网（办公级约 200 MB/s；现代数据中心 100–400 Gbps 仍远慢于机内直连）。

由于 PCIe 本为外设设计，GPU 间传输常需绕道主机 CPU、内核与缓冲区拷贝，通信延迟与带宽都难以支撑大模型训练。

<div align="center">
  <img src="./images/8-48-现代的数据中心.png" alt="8-48-现代的数据中心" width="800">
  <p><em>图 48. 现代的数据中心</em></p>
</div>

现代 AI 数据中心（图 48）以 **NVLink + NVSwitch** 实现 GPU 绕过 CPU 的全直连。以 **H100 SXM** 为例，其带宽层级依然悬殊：

- **NVLink 带宽**：18 条第四代 NVLink，**双向总带宽 900 GB/s**（**单向 450 GB/s**）。
- **HBM3 带宽**：达 **3.35 TB/s**（注：3.9 TB/s 对应 NVLink 为 600 GB/s 的 H100 NVL PCIe 版），仍比双向 NVLink 快约 **3.7 倍**、比单向快约 **7.4 倍**。

### 5.2 NCCL

单节点内 GPU 间通过 18 条 NVLink（`nvidia-smi topo -m` 显示为 `NV18`）经 NVSwitch 直连；同时节点内仍借助 **PCIe** 连接 CPU 及跨机网卡（InfiniBand HCA）。

软件栈上，**NCCL** 自动探测硬件拓扑并直接发射 CUDA 内核完成集合通信；PyTorch 的 `torch.distributed` 则提供统一接口，既可在多 GPU 集群调用高速 **NCCL 后端**，也可切至 **Gloo 后端**在无 GPU 的笔记本 CPU 上验证分布式逻辑。

**`torch.distributed` 集合通信示例**

下面以 `world_size=4` 启动 4 个并发进程演示集合通信：

```python
spawn(collective_operations_main, world_size=4)
```

各进程启动后先经主节点地址建立进程组，结束时销毁进程组：

```python
def setup(rank: int, world_size: int):
    # 指定主节点地址（rank 0），用于协调建组（实际张量经 NCCL 传输）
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
    # 指定主节点地址（rank 0），用于协调建组（实际张量经 NCCL 传输）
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
    dist.barrier()  # 同步栅栏，便于对齐各进程打印顺序
    tensor = torch.tensor([0., 1, 2, 3], device=get_device(rank)) + rank  # 同时作为输入与输出
    print(f"Rank {rank} [before all-reduce]: {tensor}", flush=True)
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)  # 原地修改 tensor
    print(f"Rank {rank} [after all-reduce]: {tensor}", flush=True)

    # Reduce-scatter
    dist.barrier()
    input = torch.arange(world_size, dtype=torch.float32, device=get_device(rank)) + rank
    output = torch.empty(1, device=get_device(rank))  # 非原地操作，预先分配输出缓冲
    print(f"Rank {rank} [before reduce-scatter]: input = {input}, output = {output}", flush=True)
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    print(f"Rank {rank} [after reduce-scatter]: input = {input}, output = {output}", flush=True)

    # All-gather
    dist.barrier()
    input = output  # 直接将 reduce-scatter 输出作为输入
    output = torch.empty(world_size, device=get_device(rank))
    print(f"Rank {rank} [before all-gather]: input = {input}, output = {output}", flush=True)
    dist.all_gather_into_tensor(output_tensor=output, input_tensor=input, async_op=False)
    print(f"Rank {rank} [after all-gather]: input = {input}, output = {output}", flush=True)

    # 验证：all-reduce = reduce-scatter + all-gather
    cleanup()
```

</details>

分段验证三个核心操作（`dist.barrier()` 用于分组日志，训练中亦可设 `async_op=True` 重叠计算）：

**1. All-reduce**

```python
# All-reduce
dist.barrier()  # 等待所有进程到达此同步点（便于将打印输出分组）
tensor = torch.tensor([0., 1, 2, 3], device=get_device(rank)) + rank
print(f"Rank {rank} [before all-reduce]: {tensor}", flush=True)
dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)  # 原地修改 tensor
print(f"Rank {rank} [after all-reduce]: {tensor}", flush=True)
```

<div align="center">
  <img src="./images/8-49-All_reduce打印结果.png" alt="8-49-All_reduce打印结果" width="800">
  <p><em>图 49. all_reduce打印结果</em></p>
</div>

图 49 中，归约前 rank 0–3 分别持有 `[0..3]` 至 `[3..6]`（并发打印顺序可能乱序）；`all_reduce` 后全员原地覆写为按列求和结果 **`[6, 10, 14, 18]`**。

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

<div align="center">
  <img src="./images/8-49-reduce_scatter打印结果.png" alt="8-49-reduce_scatter打印结果" width="800">
  <p><em>图 50. reduce_scatter打印结果</em></p>
</div>

`reduce_scatter_tensor` 非原地执行，需预分配输出张量；图 50 中求和结果 `6, 10, 14, 18` 依次分散落在 rank 0–3。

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

<div align="center">
  <img src="./images/8-50-all_gather打印结果.png" alt="8-50-all_gather打印结果" width="800">
  <p><em>图 51. all_gather打印结果</em></p>
</div>

图 51 拼接后各卡全部恢复 **`[6, 10, 14, 18]`**，直观验证了 `all_reduce = reduce_scatter + all_gather`。

## 6 基准测试

理论带宽（如 H100 SXM 单向 NVLink 450 GB/s）不等于实测吞吐；本节以约 1 亿个 float32 元素（$100 \times 2^{20} = 104{,}857{,}600$，约 400 MiB、`world_size = 4`）实测**单卡总线带宽（`busBw`）**，并剖析一个经典的带宽核算误区。

### 6.1 `all_reduce` 基准测试

计时必须遵循“**预热 → `cuda.synchronize` + `barrier` → 正式计时 → 再次同步**”四步：预热消除首次内核初始化抖动；`cuda.synchronize` 确保异步发射的 CUDA 通信内核真正执行完毕（否则仅测到 CPU 下发耗时）；`dist.barrier` 确保所有进程齐步起止：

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
    dist.barrier()            # 等待各进程对齐
    # Perform all-reduce
    start_time = time.time()
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 等待CUDA内核完成
    dist.barrier()            # 等待各进程对齐
    end_time = time.time()
    duration = end_time - start_time
    print(f"[all_reduce] Rank {rank}: all_reduce(world_size={world_size}, num_elements={num_elements}) took {render_duration(duration)}", flush=True)

    # 测量带宽
    dist.barrier()
    size_bytes = tensor.element_size() * tensor.numel()
    sent_bytes = size_bytes * 2 * (world_size - 1)  # 2x 源于 Reduce-Scatter 与 All-Gather 两阶段
    total_duration = world_size * duration
    bandwidth = sent_bytes / total_duration
    print(f"[all_reduce] Rank {rank}: all_reduce measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)
    cleanup()
```

</details>

<div align="center">
  <img src="./images/8-51-打印耗时.png" alt="8-51-打印耗时" width="800">
  <p><em>图 52. all_reduce打印耗时</em></p>
</div>

（注：400 MiB 张量按约 277 GiB/s 实际单次耗时约 **2.1 ms**；图 52 截图因演示脚本的秒级格式化精度截取而显示为 `0.00ms`。）

将耗时折算为 `nccl-tests` 标准**单卡总线带宽（`busBw`）**：

```python
# 测量带宽
dist.barrier()
size_bytes = tensor.element_size() * tensor.numel()
sent_bytes = size_bytes * 2 * (world_size - 1)  # 2x 源于 Reduce-Scatter 与 All-Gather 两阶段
total_duration = world_size * duration
bandwidth = sent_bytes / total_duration
print(f"[all_reduce] Rank {rank}: all_reduce measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)
cleanup()
```

Ring All-Reduce 单卡发送 $2\frac{N-1}{N}\cdot\text{size\_bytes}$，故单卡总线带宽为（代码中分子分母同乘 $N$，代数完全等价）：

$$
\text{busBw} = \frac{2(N-1)\cdot\text{size\_bytes}}{N \cdot \text{duration}}
$$

<div align="center">
  <img src="./images/8-52-打印带宽结果.png" alt="8-52-打印带宽结果" width="800">
  <p><em>图 53. 打印带宽结果</em></p>
</div>

图 53 实测单卡读数为 **272–279 GB/s**（代码按 $1024^3$ 实为 **GiB/s**，折合十进制约 **292–300 GB/s**），对应 H100 SXM 单向 NVLink 峰值 **450 GB/s**（双向 900 GB/s）的约 **65%**。实际带宽随张量尺寸与卡数波动，务必以实测为准。

### 6.2 `reduce_scatter` 基准测试

`reduce_scatter` 单卡仅发送不属于自己的 $N-1$ 块分片，**无 2 倍系数**，且 `data_bytes` 已是单卡分片大小 $S/N$：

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
    input = torch.randn(world_size, num_elements, device=get_device(rank))  # 每个 rank 持有一个矩阵
    output = torch.empty(num_elements, device=get_device(rank))
    # 预热
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 等待CUDA核心完成
    dist.barrier()            # 等待各进程对齐
    # Perform reduce-scatter
    start_time = time.time()
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 等待CUDA核心完成
    dist.barrier()            # 等待各进程对齐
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

> **基准测试修正说明**：图 54 截图读数仅 **71–75 GB/s**，源于原演示脚本误将已是单卡发送量的 `sent_bytes` 又多除了一次 `world_size`（缩小 $N=4$ 倍）。按上方修正公式乘回 4 后实测为 **284–300 GB/s**，与 `all_reduce` 的 **272–279 GB/s** 完全同级（测试假定张量已在显存，不计主机拷贝）。

## 7 分布式训练

掌握原语与实测带宽后，本节回到第 3 节的三大核心范式，用 4 层 MLP（输入 `128 × 1024`）亲手编写**数据并行、张量并行与流水线并行**的 `torch.distributed` 骨架代码。

### 7.1 数据并行实践

<div align="center">
  <img src="./images/8-54-假设模型有四层.png" alt="8-54-假设模型有四层" width="800">
  <p><em>图 55. 假设模型有四层</em></p>
</div>

数据并行沿**批次维**将 `128 × 1024` 均分给各 rank（例如 4 卡下每卡截取 `32 × 1024`），每卡本地持有完整的 4 层权重与独立 AdamW 优化器状态：

```python
# 生成随机数据
def generate_sample_data():
    batch_size = 128
    num_dim = 1024
    data = torch.randn(batch_size, num_dim)
    return data
```

训练循环与单卡几乎完全一致，**唯一区别**是在 `loss.backward()` 与 `optimizer.step()` 之间插入梯度 `all_reduce`：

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
    # 获取此 rank 对应的数据切片（实际场景每个 rank 仅加载自身数据）
    batch_size = data.size(0)  # @inspect batch_size
    num_dim = data.size(1)  # @inspect num_dim
    local_batch_size = int_divide(batch_size, world_size)  # @inspect local_batch_size
    start_index = rank * local_batch_size  # @inspect start_index
    end_index = start_index + local_batch_size  # @inspect end_index
    data = data[start_index:end_index].to(get_device(rank))

    # 创建 MLP 参数 params[0], ..., params[num_layers - 1]（各 rank 保持相同初始权重）
    params = [get_init_params(num_dim, num_dim, rank) for i in range(num_layers)]
    optimizer = torch.optim.AdamW(params, lr=1e-3)  # 每个 rank 独立维护本地优化器状态
    for step in range(num_steps):
        optimizer.zero_grad()
        # 前向传播
        x = data
        for param in params:
            x = x @ param
            x = F.gelu(x)
        loss = x.square().mean()  # 损失函数为平均平方幅值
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

这里刻意采用 `ReduceOp.SUM` 再除 `world_size`，因为 **Gloo 原生不支持 `ReduceOp.AVG`**；同时 `all_reduce` 是全局阻塞同步点，任何 rank 漏调都会导致全员挂起。

<div align="center">
  <img src="./images/8-55-打印输出信息.png" alt="8-55-打印输出信息" width="800">
  <p><em>图 56. 打印输出信息</em></p>
</div>

如图 56 所示，各 rank 处理的局部样本不同，因此打印的 **loss 各不相同**；但每步经梯度 `all_reduce` 后，各卡上的**模型参数严格同步**——这等价于并行运行多个同频步调的优化器，且本地维护优化器状态远比跨卡搬运高效。

### 7.2 张量并行实践

张量并行保持完整批次 `128 × 1024` 不变，转而沿**隐藏维（`num_dim`）**切分每层权重（4 卡下每层为 `1024 × 256`）。每层先算得局部激活 `128 × 256`，再经 `dist.all_gather` 收集并沿特征维拼回 `128 × 1024`：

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
    local_num_dim = int_divide(num_dim, world_size)  # 切分隐藏维度  @inspect local_num_dim
    # 创建模型（每个 rank 获得 1/world_size 的参数）
    params = [get_init_params(num_dim, local_num_dim, rank) for i in range(num_layers)]
    # 前向传播
    x = data
    for i in range(num_layers):
        # 计算局部激活值（batch_size × local_num_dim）
        x = x @ params[i]
        x = F.gelu(x)
        # 为所有分片分配激活缓冲（world_size × batch_size × local_num_dim）
        activations = [torch.empty(batch_size, local_num_dim, device=get_device(rank)) for _ in range(world_size)]
        # 通过 all_gather 汇集激活
        dist.all_gather(tensor_list=activations, tensor=x, async_op=False)
        # 沿特征维拼接为 batch_size × num_dim
        x = torch.cat(activations, dim=1)
    print(f"[tensor_parallelism] Rank {rank}: forward pass produced activations {summarize_tensor(x)}", flush=True)
    # Backward pass: homework exercise
    cleanup()
```

</details>

<div align="center">
  <img src="./images/8-56-打印输出信息2.png" alt="8-56-打印输出信息2" width="800">
  <p><em>图 57. 打印输出信息2</em></p>
</div>

如图 57 所示，前向结束后各卡得到完全一致的 `128 × 1024` 激活输出（反向传播留作练习）。正是这种**逐层高频同步**决定了张量并行必须依托机内高速 NVLink。

注：此处为教学简化版的逐层列并行 + `all_gather`；工业界 Megatron-LM（见 3.2 节）通过“列并行 + 行并行”成对省去层间同步，两层合计仅需 1 次 `all_reduce`。

### 7.3 流水线并行实践

流水线并行沿**深度按层切分**（如 4 层分给 2 个 rank、每卡负责 `local_num_layers = 2` 层），再将 128 样本拆为 4 个大小为 32 的微批次，并通过**点对点原语（`dist.recv` / `dist.send`）**在相邻阶段传递激活：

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
    # 使用完整输入数据
    data = data.to(get_device(rank))
    batch_size = data.size(0)  # @inspect batch_size
    num_dim = data.size(1)  # @inspect num_dim
    # 按层切分
    local_num_layers = int_divide(num_layers, world_size)  # @inspect local_num_layers
    # 每个 rank 获得一部分连续网络层
    local_params = [get_init_params(num_dim, num_dim, rank) for i in range(local_num_layers)]
    # Forward pass
    # 拆分为微批次以减少气泡
    micro_batch_size = int_divide(batch_size, num_micro_batches)  # @inspect micro_batch_size
    if rank == 0:
        # 首级节点切分输入数据
        micro_batches = data.chunk(chunks=num_micro_batches, dim=0)
    else:
        # 其余节点预先分配激活接收缓冲
        micro_batches = [torch.empty(micro_batch_size, num_dim, device=get_device(rank)) for _ in range(num_micro_batches)]
    for x in micro_batches:
        # 接收上一阶段的激活值
        if rank - 1 >= 0:
            dist.recv(tensor=x, src=rank - 1)
        # 计算分配给此 rank 的本地层
        for param in local_params:
            x = x @ param
            x = F.gelu(x)
        # 发送至下一阶段
        if rank + 1 < world_size:
            print(f"[pipeline_parallelism] Rank {rank}: sending {summarize_tensor(x)} to rank {rank + 1}", flush=True)
            dist.send(tensor=x, dst=rank + 1)
    # Not handled: overlapping communication/computation to eliminate pipeline bubbles
    # Backward pass: homework exercise
    cleanup()
```

</details>

上述同步前向骨架距工业级系统仍有三道关键工程跨越：

- **非阻塞通信与交替调度**：将阻塞的 `send`/`recv` 改为异步 `isend`/`irecv` 重叠计算，并引入反向传播统筹 1F1B 或零气泡调度（末级计算损失后沿流水线逐级回传梯度）。
- **锁步同步与消息匹配**：现代大模型分布式训练本质是确定性**锁步同步**，区别于早期事件驱动的异步参数服务器；点对点通信仅按源/目标 `rank` 区分消息（同对 rank 内按流保序，跨节点时序可交错），若 `send` 缺少配对 `recv` 会阻塞直至超时。
- **复用成熟框架**：真实 Transformer 的通信重叠与状态管理极度复杂，生产环境应直接研读并复用 **Megatron-LM** 或 **PyTorch FSDP**。

## 8 Jax、TPU 和总结

在 PyTorch 手写集合通信之外，另一条主流工程路线是以 **JAX + TPU** 为代表的声明式自动分片；本节对比两种生态，并回看硬件演进下分布式思想的长期生命力。

- **声明式自动分片（JAX / Levanter）**：开发者只需声明模型结构与张量分片规则，由编译器自动映射到底层 TPU 集合通信原语，抽象层级远高于手写通信。
- **底层极限调优（PyTorch / DeepSeek）**：另一端是在 GPU 互联受限时深入 NCCL 乃至 PTX 压榨极限；两者均支持按需配置**选择性激活重计算**。

只要“片上缓存 → HBM → 机内互联 → 跨机网络”的物理存储层级存在、模型规模持续逼近硬件上限，本章的切分与通信权衡便不会过时。

**常见问题补充**

- **GPU 会被专用硬件取代吗？** **Groq**（LPU，主打低延迟推理）与 **Cerebras**（晶圆级超大片上 SRAM，支持训推）通过静态数据流与超大片上内存规避数据搬运，在能效与带宽上具潜力，但通常以牺牲通用性为代价。
- **分布式训练支持增量训练吗？** 支持。所有并行策略操作的基本单元都是梯度更新，半训练模型接入新数据可无缝续训。

## 9 总结与测试题

### 9.1 课程总结

回扣本章主线——面对“单卡装不下、算太慢”的物理墙，一切分布式训练系统都遵循同一套自底向上的工程逻辑：

1. **受制于硬件互联断层**：机内 NVLink（H100 单向 450 GB/s）远快于跨机网络，决定了通信映射优先级（`TP → CP → PP → DP`）。
2. **沿四大维度逐层拆解**：**批次维**用 DP/ZeRO/FSDP 拆状态，**深度维**用 PP（1F1B/零气泡/DualPipe）拆层与消气泡，**宽度维**用 TP/EP 拆矩阵与专家，**序列维**用 SP/CP 拆逐点激活与超长注意力。
3. **协同、容错与底层落地**：在显存、算力、通信与有限批次之间构建 3D/4D 组合与万卡容错机制，并最终落回 **7 种集合通信原语**、`busBw` 基准实测与 PyTorch/NCCL 代码实现。

### 9.2 测试题

1. 为什么在环形拓扑下 `All-Reduce = Reduce-Scatter + All-Gather`，且单卡发送通信量是 $2\frac{N-1}{N}S$ 而非 $S$？

2. 对比 ZeRO-1、ZeRO-2、ZeRO-3（FSDP）在显存切分对象与每步通信量（$2\Psi$ vs $3\Psi$）上的核心权衡；为什么 FSDP 实际通信损耗通常远低于理论 1.5 倍通信量？

3. 流水线并行（PP）的气泡率 $\frac{p-1}{m+p-1}$ 如何随微批次数 $m$ 变化？1F1B、零气泡（拆分为 $B$ 与 $W$）和 DualPipe 分别通过什么机制压缩显存或气泡？

4. 为什么张量并行（TP）通常被限制在单机 8 卡以内，而数据并行（DP）和流水线并行（PP）适合跨机扩展？结合 Llama 3 405B 的 4D 并行配置（`TP=8, CP=1→16, PP=16, DP=128→8`）说明长上下文阶段为何要调整 CP 与 DP 配比？
