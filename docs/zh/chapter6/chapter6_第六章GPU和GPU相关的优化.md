# 第 6 章 GPU 与 GPU 相关优化

神经网络训练与推理的本质是大规模规则、高数据并行度的矩阵乘加，这正好契合 GPU 的硬件设计目标。约自 2010 年起，GPU 便从图形处理器演进为深度学习的核心算力引擎。

> **本章主线**：围绕**「为什么 GPU 算得动却喂不饱，算法又该如何适配硬件？」**这一核心问题展开——先建立**硬件底盘**（GPU 架构、执行模型与分层存储，并对比 TPU），再揭示算力远超内存带宽的**根本矛盾**（Roofline 内存墙），继而掌握六项**通用底层优化武器**（避发散、低精度、算子融合、重计算、合并访存、分块 Tiling），最终落脚到注意力机制的**两大系统级软硬协同典范**：**FlashAttention（V1→V2→V3）**解决“算得快”，**PagedAttention** 解决“存得省”。

## 1 本章学习目标

围绕上述主线，本章聚焦四个核心目标：

- **硬件底盘**：理解 GPU 架构、与 CPU/TPU 的差异，以及 `Block → Warp → Thread` 执行模型与四级分层存储体系。
- **性能瓶颈**：理解算力与显存带宽的剪刀差，会用 Roofline 模型区分访存受限与计算受限。
- **底层优化武器**：掌握减少分支发散、低精度与混合精度、算子融合、重计算、访存合并与分块（Tiling）。
- **注意力软硬协同**：掌握 FlashAttention（V1→V2→V3）与 PagedAttention 的核心原理及联合部署要点。

## 2 GPU的起源

理解大模型优化的第一步是看清硬件底盘：GPU 为何天生擅长高吞吐矩阵计算，又由哪些硬件模块支撑起大规模并行？

早期 3D 渲染把模型拆解为海量小三角形，只存储顶点坐标并实时光栅化生成像素——对海量顶点与片元执行高度规则、重复的数据并行操作，催生了 GPU，并推动其演进为通用计算加速器。

<div align="center">
  <img src="./images/6-1三维模型与三角形光栅化.png" alt="3D模型和三角形的计算" width="800">
  <p><em>图1.三维模型与三角形光栅化</em></p>
</div>

---

### 2.1 CPU 和 GPU 的区别

CPU 与 GPU 的根本差异在于设计目标与芯片晶体管的分配策略：

| 对比维度 | CPU | GPU |
| :--- | :--- | :--- |
| **设计目标** | 低延迟、复杂控制流 | 高吞吐量、大规模数据并行 |
| **晶体管分配** | 大量用于分支预测、乱序执行、大容量缓存与控制逻辑 | 大部分投入并行算术单元（ALU），控制逻辑精简 |
| **核心特点** | 核心数量相对较少，但单核性能强 | 核心数量极多，可协调海量轻量级线程 |
| **适用负载** | 不规则、分支密集的调度与控制任务 | 规则、重复、数据并行度高的计算（如矩阵乘加） |

<div align="center">
  <img src="./images/6-2CPU与GPU结构对比.png" alt="GPU和CPU的结构" width="800">
  <p><em>图2.CPU与GPU结构对比</em></p>
</div>

> **核心结论**：异构程序通常由 CPU 负责调度控制、GPU 执行高并行 kernel；设计时必须同时计入**主机与设备间的数据传输和同步开销**。

---

### 2.2 A100 显卡核心的构成

一张典型 GPU 板卡包含四大部分：**供电电路**（稳定高功耗供电）、**GPU 核心**（并行计算主体）、**高带宽显存**（紧贴核心供给数据）与**主机接口**（经 PCIe / NVLink 连接 CPU 及多卡）。

<div align="center">
  <img src="./images/6-3消费级GPU板卡结构.png" alt="GPU的结构" width="800">
  <p><em>图3.消费级GPU板卡结构</em></p>
</div>

数据中心纯计算卡 **A100** 去除了图形输出接口，外接 5 颗 HBM2e 堆栈，芯片按 **GPC → TPC → SM** 层级组织。

完整 GA100 设计 8 个 GPC、128 个 SM，量产 A100 启用 **7 个 GPC、108 个 SM**（每 SM 含 64 个 FP32 CUDA Core 与 4 个第 3 代 Tensor Core）。

<div align="center">
  <img src="./images/6-4GA100芯片架构.png" alt="GPU核心的架构" width="800">
  <p><em>图4.GA100芯片架构</em></p>
</div>

| 项目 | A100 80GB 代表性规格 |
| :--- | :--- |
| **显存** | 80 GB HBM2e（5 个堆栈） |
| **显存带宽** | PCIe ≈ 1.935 TB/s，SXM ≈ 2.039 TB/s |
| **启用 SM** | 108（完整 GA100 为 128） |
| **FP32 CUDA Core** | 6912（每 SM 64 个，峰值 19.5 TFLOPS） |
| **Tensor Core** | 432（第 3 代，每 SM 4 个） |
| **FP16/BF16 Tensor Core 峰值** | 312 TFLOPS（稠密） |
| **TF32 Tensor Core 峰值** | 156 TFLOPS（稠密） |
| **FP64 峰值** | 9.7 TFLOPS（CUDA Core）/ 19.5 TFLOPS（Tensor Core） |

CUDA Core 与 Tensor Core 属于不同的执行管线；弄清这一物理层级，是后续分析占用率、共享内存与矩阵算力利用率的基础。

## 3 GPU 的执行模型

看清芯片的物理构成后，下一步要弄清软件提交的成千上万个线程，究竟如何在 SM 与计算管线上被组织和调度。

---

### 3.1 执行模型

GPU 将并行任务按 **Block（线程块）→ Warp（线程束）→ Thread（线程）** 三级粒度逐层映射到底层硬件：

<div align="center">
  <img src="./images/6-5CUDA执行层级.png" alt="GPU执行模型粒度" width="800">
  <p><em>图5.CUDA执行层级</em></p>
</div>

<div align="center">
  <img src="./images/6-6SM线程调度.png" alt="SM线程调度" width="800">
  <p><em>图6.SM线程调度</em></p>
</div>

- **Block（线程块）**：每个 Block 映射至**单个 SM** 且不能跨 SM 执行，独占分配给它的共享内存与寄存器，块内线程可经共享内存通信并同步；由于硬件以任意顺序独立调度各 Block，标准 CUDA 内核不能依赖跨块同步（否则当总块数超出 SM 并发容量时易引发死锁）。
- **Warp（线程束）**：SM 调度的最小硬件单元，由 **32 个连续编号的线程**组成并锁步执行同一指令；一旦同 Warp 线程因分支走向不同路径，就会触发 **Warp Divergence（线程束发散）**。
- **Thread（线程）**：最细粒度执行单元，凭 `threadIdx` 定位各自数据元素；每线程拥有私有寄存器（硬件上限 **255 个 32-bit 寄存器**，高占用率下通常仅用 **32–64 个**）。

---

### 3.2 SM 的作用

SM 是 GPU 独立调度与执行的基本单元：同时驻留数千线程并实现近乎零开销的上下文切换；A100 每 SM 配备 **4 个 Warp 调度器**（每周期最多向 4 个 Warp 发射指令）以及独立的可配置 L1/共享内存。

计算管线层面，每个 SM 内分工明确：

- **CUDA Core（通用计算单元）**：工作在 **SIMT 模型**下，以 Warp 为单位并行执行标量浮点/整数运算（单周期通常完成一次标量 FMA）。
- **Tensor Core（专用矩阵加速单元）**：通过 warp 级（Hopper 上为 warpgroup 级）MMA 指令流水线式完成小块矩阵乘加，大矩阵经软件分块（Tiling）迭代完成。A100 共 432 个第 3 代 Tensor Core，支持 TF32、BF16、FP16、FP64、INT8、INT4 及 2:4 结构化稀疏。

> **注**：在非矩阵运算、不规则控制流、极小矩阵（无法填满 Tensor Core tile）或不可降精度的场景中，CUDA Core 仍是不可替代的执行单元。

## 4 GPU的内存模型

仅有海量并行线程还不够——计算单元能否满载，取决于数据如何穿过 GPU 四级分层存储送达核心。

<div align="center">
  <img src="./images/6-7A100分层存储.png" alt="GPU的内存模型" width="800">
  <p><em>图7.A100分层存储</em></p>
</div>

根据 A100 微基准测试（Abdelkhalik et al., 2022），片上共享内存（~19–23 周期）与片外全局显存（~290 周期）存在**约一个数量级的延迟鸿沟**：

| 存储层级 | 物理位置与作用域 | A100 容量与典型延迟 | 管理方式与典型用途 |
| :--- | :--- | :--- | :--- |
| **寄存器文件** | SM 内部，线程私有 | 256 KB/SM（单线程上限 255 个 32-bit 寄存器）；几乎零延迟 | 编译器自动分配；保存局部变量与临时计算结果 |
| **共享内存 / L1 缓存** | SM 内部，同 Block / SM 共享 | 192 KB/SM（共享内存最高配 164 KB）；共享内存 ~19–23 周期，L1 ~33 周期 | 共享内存手动管理（Tiling 与块内协作）；L1 硬件自动管理 |
| **L2 缓存** | 芯片内部（参见图 4 蓝色区域），全卡 SM 共享 | 40 MB；~200 周期 | 硬件自动管理；缓存热点数据，作为跨 SM 数据总枢纽 |
| **全局显存（HBM2e）** | 芯片外部（经边缘 PHY 连接），全卡共享 | 80 GB（带宽约 1.9–2.0 TB/s）；~290 周期 | 程序员手动管理；存放权重、激活、梯度与主机交互数据 |

> **核心结论**：频繁访问片外全局显存会让 SM 空转等待；GPU 内存优化的本质就是**尽量把数据留在离 SM 更近的片上层级复用**。

---

### 4.1 全局内存（Global Memory）

全局内存虽延迟最高，但具备容纳大模型海量参数的超大容量，是数据持久化的基石，同时承载 CPU 主机经 PCIe 与 GPU 之间的全部数据交换。

---

### 4.2 L2 缓存（二级缓存）

NVIDIA 架构中 SM 与 HBM 之间绝大多数流量都必经 L2。除了缓存热点权重，L2 还承担跨 SM 数据交换的一致性枢纽角色，提高 L2 命中率是提升有效带宽的关键。

---

### 4.3 L1 缓存/共享内存（Shared Memory）

两者共享每 SM 192 KB 的片上 SRAM：未显式分配给共享内存的部分自动作为硬件管理的 L1。共享内存可由程序员精确编排数据布局与块内复用，是矩阵 Tiling 与高性能算子的核心战场。

---

### 4.4 寄存器文件（Register File）

单线程消耗寄存器越少，SM 能同时驻留的 Warp 就越多。编写高性能 kernel 时，必须在局部缓存与**寄存器压力（occupancy 下降甚至溢出）**之间精细权衡。

---

### 4.5 GPU 分层存储的原因

物理上信号传输受光速与芯片面积、功耗约束：距核心越近则延迟越低、容量越小，反之亦然。分层存储正是为了在速度、容量与能耗间取得平衡，并顺应程序天然的数据局部性：

- **时间局部性**（短期内重复访问同一数据，如循环权重）→ 依赖 **L2 缓存**自动留存热点、减少 HBM 访问。
- **空间局部性**（相邻地址一起访问，如行主序矩阵同行元素）→ 依赖**共享内存**显式加载数据块供同 Block 复用。
- **高频临时态** → 驻留于**寄存器文件**，以近乎零延迟供给计算单元。

## 5 TPU架构（Tensor Processing Unit）

梳理完 GPU 的执行与存储底盘后，横向对比 Google 自 2015 年起专为神经网络打造的 ASIC 芯片 **TPU**，可以更清晰地看清通用并行与专用矩阵架构的分野。

<div align="center">
  <img src="./images/6-8TPU抽象结构.png" alt="TPU的抽象模型" width="800">
  <p><em>图8.TPU抽象结构</em></p>
</div>

### 5.1 TPU与GPU的相似性

TPU 芯片由一个或多个 **TensorCore**（Google 专有命名，不同于 NVIDIA 的 Tensor Core）构成，内部包含负责控制流的**标量单元**、处理逐元素激活的**矢量单元**，以及占地最大、采用**脉动阵列**执行大规模矩阵乘的 **MXU**。

两者均采用“计算核心 + 片上高速存储 + 片外 HBM”的分层思想，但架构取舍差异显著：

| 对比维度 | GPU | TPU |
| :--- | :--- | :--- |
| **设计定位** | 从图形处理器演进的通用并行加速器，适用面广 | 专为神经网络密集矩阵计算打造的 ASIC，结构更精简、能效更高 |
| **计算核心** | CUDA Core + Tensor Core（兼顾通用并行与矩阵乘） | TensorCore 内的标量/矢量单元与**脉动阵列 MXU**（专注大规模矩阵乘） |
| **线程模型** | 显式层次化线程模型（Block/CTA、Warp、Thread） | 无 Warp/CTA 线程模型，由硬件流水线直接驱动张量运算 |
| **编程范式** | CUDA / Triton 等显式并行编程与底层手动调优 | 主要依赖 **XLA 编译器**自动完成图优化与调度 |

> **核心结论**：GPU 是兼顾灵活与吞吐的通用并行平台；TPU 则是剥离通用线程调度、把密集矩阵乘能效推向极致的专用加速器。

## 6 性能扩展趋势

至此硬件底盘已经清晰；但硬件算力与内存带宽长达二十年的失衡演进，催生了决定大模型效率上限的根本矛盾——内存墙。

### 6.1 我们希望矩阵运算又快又好

<div align="center">
  <img src="./images/6-9矩阵与标量运算峰值对比.png" alt="矩阵运算在各个设备的速度" width="800">
  <p><em>图9.矩阵与标量运算峰值对比</em></p>
</div>

自 Volta（V100）引入专用矩阵电路 **Tensor Core** 以来，矩阵乘（matmul）峰值与普通非矩阵浮点运算迅速拉开 **10 倍以上**的差距——把计算尽量转化为稠密矩阵乘是释放算力的前提。

### 6.2 计算与内存扩展不平衡

<div align="center">
  <img src="./images/6-10算力与带宽增长趋势.png" alt="计算速度扩展的比内存扩展速度更快" width="800">
  <p><em>图10.算力与带宽增长趋势</em></p>
</div>

过去 20 年，硬件峰值 FLOPS 暴涨约 **60000 倍**，而 DRAM 带宽仅提升约 **100 倍**，互联带宽仅约 **30 倍**，“算得动但喂不饱”的矛盾愈发突出。

<div align="center">
  <img src="./images/6-11Roofline模型.png" alt="屋顶线模型" width="800">
  <p><em>图11.Roofline模型</em></p>
</div>

**Roofline 模型**定量刻画了这一瓶颈：图 11 在**双对数坐标**下以**算术强度**（FLOPs/Byte）为横轴、实际吞吐量为纵轴；斜线对应带宽受限关系 $P = \text{BW} \cdot I$（取对数后为 $\log P = \log I + \log\text{BW}$，故各存储层级的斜线**斜率均为 1 且彼此平行**，带宽上限决定斜线的**纵截距/高度**——寄存器最高、主存最低）：

- **左侧斜坡（内存受限，Memory-Bound）**：搬运跟不上计算，性能卡在带宽上。
- **右侧平台（计算受限，Compute-Bound）**：计算单元满载，性能由峰值算力决定。

> **核心结论**：硬件带宽增长远慢于算力，性能优化的核心就是**减少慢速显存访问、提高数据复用率**，把算子从内存受限区推向计算受限区。

## 7 性能优化技术

既然 Roofline 墙指明了“降访存、提复用、满算力”的方向，本节系统梳理六项跨越计算层与访存层的通用底层优化武器。

### 7.1 避免串行执行

在 SIMT 架构下，条件分支若处理不当，会迫使并行线程退化为串行执行：

```c
// 代码示例
if (x < 4) {
    A;  // x < 4 时执行
    B;
} else {
    X;  // x >= 4 时执行
    Y;
}
Z;      // 无论 x 取何值都会执行
```

- **CUDA Core（SIMT 模型）**：同一 Warp（32 线程）锁步执行相同指令；若同 Warp 内部分线程走 `if`、部分走 `else`，硬件只能掩码串行跑完两条路径，总耗时近似为两者之和（**分支发散**）。
- **Tensor Core（MMA 模型）**：以 warp 级矩阵乘加指令工作，执行语义与数据布局不同于 SIMT。

> **核心原则**：尽量让同一 Warp 内所有线程走一致路径——只要不发生 Warp 内部分化，分支开销几乎为零。

---

### 7.2 使用低精度提升性能

低精度的本质是**以适度精度换取更低带宽占用与更高硬件吞吐**，实际工程中通常采用**混合精度**（低精度存储与乘加 + 高精度累加及敏感操作），并配合动态缩放与溢出/NaN 数值检查兼顾效率与数值稳定。

<div align="center">
  <img src="./images/6-12低精度存储与混合精度.png" alt="低精度提升速度" width="800">
  <p><em>图12.低精度存储与混合精度</em></p>
</div>

| 精度类型 | 位数 | 典型数值范围 | 典型场景 | 硬件算力特点（稠密峰值） |
| :--- | :--- | :--- | :--- | :--- |
| **FP32** | 32 位 | ±3.40×10³⁸ | 传统训练、精度敏感操作 | A100 CUDA Core 19.5 TFLOPS（1× 基准） |
| **TF32** | 19 位计算（32 位存储） | ±3.40×10³⁸ | Ampere+ 矩阵乘加速（需显式开启） | A100 Tensor Core 156 TFLOPS（8×，不减显存） |
| **FP16** | 16 位 | ±6.55×10⁴ | 混合精度训练/推理 | A100 Tensor Core 312 TFLOPS（16×，显存减半） |
| **BF16** | 16 位 | ±3.39×10³⁸ | 大模型训练首选 | A100 Tensor Core 312 TFLOPS（16×，显存减半） |
| **FP8** | 8 位 | E4M3 ±448 / E5M2 ±57344 | Hopper/Blackwell 训练与推理 | H100 SXM 1979 TFLOPS（约 2× FP16） |
| **INT8** | 8 位 | -128 ~ 127（有符号） | 量化推理 | A100 Tensor Core 624 TOPS（32×） |
| **INT4** | 4 位 | -8 ~ 7（有符号） | 极致权重量化推理 | 显存占用仅为 FP16 的 1/4 |

低精度加速源于三重机制：

- **显存与带宽减半**：GPT-3 175B 权重在 FP32 下占 **700 GB**，BF16 降至 **350 GB**（激活与梯度同步减半）；按 2 TB/s 带宽算，每秒参数吞吐从 $5 \times 10^{11}$ 翻倍至 $10^{12}$。
- **Tensor Core 专用流水线**：硬件通过专用矩阵乘加（MMA）电路并行处理低精度矩阵分块输入，并用 **FP32 累加器**保精度，将吞吐推高至 FP32 CUDA Core 的 8–32 倍。
- **更高硅片算力密度**：在相同 SM 面积内，Tensor Core 低精度矩阵乘吞吐远超 64 个 FP32 CUDA Core。

<div align="center">
  <img src="./images/6-13TensorCore矩阵乘加.png" alt="张量核心可进行的操作" width="800">
  <p><em>图13.TensorCore矩阵乘加</em></p>
</div>

---

<a id="73-算子融合"></a>

### 7.3 算子融合

算子融合将多个连续算子合并为单个 Kernel，核心收益是**消除中间结果的全局内存往返读写**并**降低 Kernel 启动开销**。

<div align="center">
  <img src="./images/6-14算子融合与数据搬运.png" alt="算子融合演示" width="800">
  <p><em>图14.算子融合与数据搬运</em></p>
</div>

<div align="center">
  <img src="./images/6-15逐元素算子融合.png" alt="算子融合示例" width="800">
  <p><em>图15.逐元素算子融合</em></p>
</div>

以 $\sin^2 x + \cos^2 x$ 为例（图 14–15）：未融合时需依次启动多个 Kernel 反复读写显存；融合后 $\sin x$、$\cos x$ 及其平方全部驻留在寄存器内，仅最终写回全局内存一次。

> **核心结论**：凡能在片上寄存器或共享内存衔接完成的中间结果，绝不落回全局显存。

---

### 7.4 重计算

重计算的核心权衡是**用富余算力换取紧缺的显存容量与全局内存带宽**。

<div align="center">
  <img src="./images/6-16计算图与反向传播.png" alt="反向传播算法" width="800">
  <p><em>图16.计算图与反向传播</em></p>
</div>

标准反向传播需在前向时将所有激活值（图 16 黄色节点）写入全局内存，反向时再全部读回与雅可比矩阵相乘，I/O 开销巨大。以三层堆叠 sigmoid 为例：

<div align="center">
  <img src="./images/6-17Sigmoid重计算.png" alt="三个sigmoid函数堆叠" width="800">
  <p><em>图17.Sigmoid重计算</em></p>
</div>

- **保存方案**：前向写回 `S1`、`S2` 与输出 $y$，反向全量读回；前反向各自融合时，不计上游梯度 $D_{\text{out}}$ 需 **8 次**全局读写（计入 $D_{\text{out}}$ 为 **9 次**）。
- **重计算方案**：前向丢弃 `S1`、`S2`，仅保留 $x$ 与 $y$；反向读回 $x$ 与 $D_{\text{out}}$ 后在片上重算三次 sigmoid，全局访问量减半至 **4 次**（计入 $D_{\text{out}}$ 为 **5 次**）。

> **核心权衡**：当算子受限于显存带宽导致计算单元闲置时，多算几次轻算子以换取访存腰斩极为划算。

---

### 7.5 访存合并

DRAM 的**突发模式（Burst Mode）**在激活一行后会连续送出整段数据（通常 4 或 8 字），因为行激活耗时最高、同排后续数据几乎免费——因此连续对齐访问才能跑满有效带宽，随机访问则会反复支付行激活延迟。

<div align="center">
  <img src="./images/6-18全局内存访问事务.png" alt="突发模式" width="800">
  <p><em>图18.全局内存访问事务</em></p>
</div>

GPU 硬件将同指令下多个线程的请求合并为少量突发事务，即**访存合并（Memory Coalescing）**。

<div align="center">
  <img src="./images/6-19Warp合并访存.png" alt="合并同一个线程块中的内存访问" width="800">
  <p><em>图19.Warp合并访存</em></p>
</div>

判定合并的关键是**同一时刻整个 Warp（32 线程）的地址集合**，而非单线程随时间的访问顺序：

- **连续访问**（线程 $t$ 读 `base + 4t`）：32 个 FP32 仅覆盖 128 B（4 个 32 B 段），合并为极少事务。
- **跨步访问**（线程 $t$ 读 `base + 128t`）：地址打散到 32 个独立缓存行，事务数暴增。

<div align="center">
  <img src="./images/6-20行主序矩阵线程映射.png" alt="矩阵乘法的合并" width="800">
  <p><em>图20.行主序矩阵线程映射</em></p>
</div>

以行主序矩阵为例（图 20）：每线程沿**行**遍历时，同 Warp 线程在同一时刻跨距为矩阵宽度，无法合并；改由每线程沿**列**遍历后，同 Warp 线程同时读取同一行的相邻元素，即可完全合并。

> **核心原则**：确保同 Warp 线程在同一指令内访问**连续且对齐**的地址（注意事务减少比例不等于最终加速比），遍历方向设计失当常导致数量级性能退化。

---

### 7.6 分块（Tiling）

分块的核心思想是**把数据块加载到共享内存重复利用，以成倍压低全局内存读取量**。

<div align="center">
  <img src="./images/6-21朴素矩阵乘法访存.png" alt="矩阵乘法分块" width="800">
  <p><em>图21.朴素矩阵乘法访存</em></p>
</div>

朴素矩阵乘法中，每个线程直接从全局内存读入 $M$ 的一行与 $N$ 的一列，同一元素被反复读取且不易合并。

<div align="center">
  <img src="./images/6-22共享内存分块矩阵乘法.png" alt="矩阵乘法分块（Tiling）化" width="800">
  <p><em>图22.共享内存分块矩阵乘法</em></p>
</div>

将 $M, N$ 切分为 $T \times T$ 小块，每次协同加载一对小块至共享内存（同时更易实现合并访存），完成部分积累加后再加载下一批小块。

<div align="center">
  <img src="./images/6-23分块数据复用分析.png" alt="矩阵乘法分块的数学分析" width="800">
  <p><em>图23.分块数据复用分析</em></p>
</div>

总计算量保持 $O(N^3)$ 不变，但输入全局内存读取量从 $2N^3$ 降至 $2N^3 / T$，减少 **$T$ 倍**。然而 Tile 尺寸微调也会引发剧烈的性能波折：

<div align="center">
  <img src="./images/6-24分块边界与资源利用.png" alt="分块（Tiling）分块的复杂性" width="800">
  <p><em>图24.分块边界与资源利用</em></p>
</div>

以 $128 \times 128$ Tile 为例（图 24）：$256 \times 256$ 恰好由 **4 个** Tile 均匀覆盖；宽度仅增至 $256 \times 257$ 时，却需启动 **6 个**线程块，其中 2 个边界 Tile 仅含 1 列有效数据，造成 SM 算力浪费（Tile 量化效应）。

因此选择 Tile 大小需同时权衡**访存合并、单 SM 共享内存容量与维度可整除性**；此外，当维度非 DRAM 突发长度整数倍时，跨突发段会令内存事务激增，工程上常通过 **padding（补齐）** 恢复对齐。

> **注**：这里的**事务**指 **GPU 内存事务**，即内存控制器向 DRAM 发起的一次实际数据传输请求。

## 8 FlashAttention

前述六项通用优化并非孤立技巧——**FlashAttention** 正是将**分块、算子融合、重计算与硬件异步低精度**系统化组合，把注意力算子推向硬件极限的“算得快”典范。

<div align="center">
  <img src="./images/6-25FlashAttention分块与融合.png" alt="FlashAttention V1原理图" width="800">
  <p><em>图25.FlashAttention分块与融合</em></p>
</div>

标准 Attention 在序列长度 $N$ 下兼具 $O(N^2)$ 计算与显存复杂度，其实际瓶颈并非纯计算，而是对高带宽显存（HBM）的频繁读写。

FlashAttention 保持 $O(N^2)$ 计算量不变，而是通过**分块与算子融合**，在片上 SRAM 内完成分块 $QK^T$、online softmax 与 $PV$ 累加，避免将完整 $N \times N$ 矩阵物化到 HBM，把算子从访存受限推向计算受限。

> **精确等价性**：FlashAttention 与标准 Attention 数学上完全等价（仅差浮点舍入），非近似算法。可运行 [FlashAttention.ipynb](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter6/Flashattention.ipynb) 实测对比误差。

<div align="center">
  <img src="./images/6-26注意力运行时间与显存对比.png" alt="左图：前向传播+反向传播的运行时间；右图：注意力内存使用情况。" width="800">
  <p><em>图26.注意力运行时间与显存对比</em></p>
</div>

从图 26 可见其在长序列下的优势：

- **显存占用（右图）**：随序列长度线性增长，较 PyTorch 精确实现最高省 **20 倍**，甚至低于线性近似方法 Linformer 约 **2 倍**。
- **运行时间（左图，对数纵轴）**：显著快于 PyTorch 与 Megatron，仅在更长序列处才被 Linformer 与 OpenAI Sparse Attention 反超（图中两处红圈交叉点）；Block-Sparse FlashAttention 则在全长度范围内进一步提速。

### 8.1 FlashAttention V1计算原理

设 $Q, K, V \in \mathbb{R}^{N \times d}$，$Q$ 按行分 $T_r$ 块（大小 $B_r$），$K, V$ 按行分 $T_c$ 块（大小 $B_c$）。支持因果掩码的 V1 前向流程如下（下例设 $B_r = B_c$ 故 $T_r = T_c$；若块大小不等，则按块起止 token 位置判定因果区间）：

```text
O = 0, l = 0, m = -inf                        # 在 HBM 中初始化所有 Q 块的输出与统计量
for j = 1 .. T_c:                             # 外循环：遍历 K, V 块
    load K_j, V_j from HBM to SRAM
    for i = 1 .. T_r:                         # 内循环：遍历 Q 块
        if causal and j > i:                  # 跳过未来 Key 块（B_r = B_c 时即 j > i）
            continue
        load Q_i, O_i, l_i, m_i from HBM to SRAM
        S_ij = Q_i @ K_j^T / sqrt(d)          # 形状 (B_r, B_c)
        if causal and i == j:
            apply causal mask to S_ij
        update m_i, l_i, O_i (online softmax) # 片上更新统计量与输出
        write updated O_i, l_i, m_i back to HBM
```

例如单头 $Q, K, V$ 形状为 $1024 \times 64$ 时，各按行切分 8 块（每块 $128 \times 64$，FP16 仅占 16 KB），每次只在片上 SRAM 内计算 $128 \times 128$ 分数子块并流式累加，彻底避免物化 $1024 \times 1024$ 矩阵。

### 8.2 online softmax

`online softmax` 与标准 softmax 数学等价，区别在于逐块流式维护当前行最大值 $m_i$ 与指数和 $l_i$，无需完整分数矩阵即可完成全局归一化：

```text
m_ij  = rowmax(S_ij)
m_new = max(m_i, m_ij)
alpha = exp(m_i - m_new)
P_ij  = exp(S_ij - m_new[:, None])
l_new = alpha * l_i + rowsum(P_ij)
# V1 每步将归一化后的 O_i 写回 HBM，故旧 O_i 需先乘回旧 l_i 再除以 l_new
O_i = (alpha * l_i)[:, None] / l_new[:, None] * O_i \
      + (P_ij @ V_j) / l_new[:, None]
m_i = m_new; l_i = l_new
```

> **注**：8.3 节的 FlashAttention V2 让未归一化输出全程驻留寄存器，将除以 $l_i$ 推迟到循环结束执行一次，省去每步标量乘除。

---

### 8.3 FlashAttention V2：面向Tensor Core的并行优化

V1 虽然打通了 HBM I/O 瓶颈，但其“外 $K/V$、内 $Q$”循环导致三大短板：内循环反复读写 $O_i, l_i, m_i$ 且每步乘除 $l_i$（非矩阵乘开销大）；跨块仅沿 `batch × head` 并行，长序列小 batch 下 SM 吃不饱；块内 split-K 划分需经共享内存跨 warp 归约。

**FlashAttention V2 将循环反转为外 $Q$、内 $K/V$**，实施三项重构：

1. **延迟归一化**：未归一化累加器全程留驻片上寄存器，仅末端除以 $l_i$ 一次并写回 $O_i$ 与 $L_i = m_i + \log l_i$（供反向重计算使用），大幅削减非矩阵乘 FLOPs 与 HBM 写回。
2. **沿 $Q$ 序列维度扩展跨块并行**：不同 $Q_i$ 块分配至不同线程块并行，显著提高长序列小 batch 下的 SM 占用率（推理解码 $Q$ 极短时沿 KV 维切分归约属于后续的 **Flash-Decoding**）。
3. **块内改用 split-Q 划分 warp**：各 warp 分担 $Q_i$ 的不同行、共享读取同一 $K_j, V_j$，彻底消除 warp 间共享内存归约。

```text
for each Q block i in parallel:                  # 沿 Q 序列维度跨块并行
    load Q_i from HBM to SRAM
    m_i = -inf; l_i = 0; O_i = 0                 # 累加器全程驻留片上寄存器
    for each K, V block j:
        load K_j, V_j from HBM to SRAM
        S_ij  = Q_i @ K_j^T / sqrt(d)            # Tensor Core 矩阵乘
        m_new = max(m_i, rowmax(S_ij))
        alpha = exp(m_i - m_new)
        P_ij  = exp(S_ij - m_new[:, None])
        l_i   = alpha * l_i + rowsum(P_ij)
        O_i   = alpha[:, None] * O_i + (P_ij @ V_j)  # 延迟除以 l_i
        m_i   = m_new
    O_i = O_i / l_i[:, None]                     # 末端一次性归一化
    write O_i (and L_i = m_i + log(l_i)) to HBM
```

**硬件适配原因**：A100 上 FP16 Tensor Core（**312 TFLOPS**）与 FP32 非矩阵乘（**19.5 TFLOPS**）存在 **16 倍**算力差，因此削减每步标量乘除收益巨大。

同时，V2 紧贴 A100 单 SM **192 KB** SRAM（共享内存最高配 **164 KB**，单块上限 **163 KB**）精细选取 $B_r, B_c$（例如头维度 128 时常用 $B_r=128, B_c=64$），在寄存器占用率与 Tensor Core 粒度之间取得平衡。

在 A100（512–16k 序列）上，V2 保持 $O(N \cdot d)$ 显存的同时，较 V1 提速约 **1.7–2.0 倍**、较标准 PyTorch 最高提速可达 **9–10 倍**，已被 PyTorch SDPA、Megatron-LM、vLLM 与 Llama 3 等主流训练推理系统广泛集成。

> **关键过渡**：SM 占用率高不等于计算单元满载——只要数据加载与计算串行等待，Tensor Core 仍会空转，这正是 V3 引入异步流水线的直接动机。

---

### 8.4 FlashAttention V3：异步与低精度优化

面对 **H100（Hopper）** 新增的**异步执行模型、WGMMA 指令与原生 FP8**，V3 沿用 V2“外 $Q$ 内 $K/V$”框架，但在底层重构为**生产者–消费者异步流水线**。

具体而言，生产者 warpgroup 通过 **TMA（Tensor Memory Accelerator）** 异步预取下一块 $K/V$ 至共享内存，消费者 warpgroup 并行执行当前块的异步 WGMMA 与 online softmax，从而隐藏访存延迟。

以下是简化的双缓冲核心结构（完整逐行伪代码见下方折叠块）：

```text
# 双缓冲示意（实际 FA3 采用多级环形缓冲区 + 生产者/消费者 warpgroup 分离）
buffer_K[2], buffer_V[2]
for each Q block i in parallel:
    load Q_i; m_i = -inf; l_i = 0; O_i = 0
    async_load(buffer_K[0], buffer_V[0])
    wait_for(buffer_K[0], buffer_V[0])           # 确保首块数据就绪
    for j in range(num_blocks):
        curr, next = j % 2, (j + 1) % 2
        if j + 1 < num_blocks:                   # 生产者 warpgroup：TMA 预取下一块
            async_load(buffer_K[next], buffer_V[next])
        # 消费者 warpgroup：异步 WGMMA + online softmax（与预取重叠）
        S_ij = wgmma(Q_i, buffer_K[curr]^T) / sqrt(d)
        m_new, alpha, P_ij, l_i = online_softmax_update(S_ij, m_i, l_i)
        O_i  = alpha[:, None] * O_i + wgmma(P_ij, buffer_V[curr])
        m_i  = m_new
        if j + 1 < num_blocks:
            wait_for(buffer_K[next], buffer_V[next])
    O_i = O_i / l_i[:, None]; write O_i to HBM
```

<details>
<summary>展开查看 FlashAttention V3 完整双缓冲逐行伪代码</summary>

```text
# 初始化 double buffer（实际 FA3 通常采用多级环形缓冲区 + 生产者/消费者 warpgroup 分离）
buffer_K[2], buffer_V[2]
for each Q block i in parallel:
    load Q_i
    m_i = -inf; l_i = 0; O_i = 0
    async_load(buffer_K[0], buffer_V[0])
    wait_for(buffer_K[0], buffer_V[0])             # 确保首块数据就绪
    for j in range(num_blocks):
        curr = j % 2
        next = (j + 1) % 2
        # 生产者 warpgroup：经 TMA 预取下一块
        if j + 1 < num_blocks:
            async_load(buffer_K[next], buffer_V[next])
        # 消费者 warpgroup：使用当前就绪 buffer 执行异步 WGMMA
        S_ij  = wgmma(Q_i, buffer_K[curr]^T) / sqrt(d)
        m_new = max(m_i, rowmax(S_ij))
        alpha = exp(m_i - m_new)
        P_ij  = exp(S_ij - m_new[:, None])
        l_i   = alpha * l_i + rowsum(P_ij)
        O_i   = alpha[:, None] * O_i + wgmma(P_ij, buffer_V[curr])
        m_i   = m_new
        # 仅当存在下一块时，等待下一块数据就绪
        if j + 1 < num_blocks:
            wait_for(buffer_K[next], buffer_V[next])
    O_i = O_i / l_i[:, None]
    write O_i to HBM
```

</details>

V3 的三项硬件协同关键技术：

- **异步 WGMMA 与 Warp 专精**：WGMMA 以 128 线程（4 个 warp）组成 **warpgroup** 执行原生异步矩阵乘加，叠加 TMA 预取与块间 matmul/softmax 交错重叠，将 H100 FP16 利用率从 **V2 的 ~35% 推升至 ~75%（最高约 740 TFLOPS）**，较 V2 提速 **1.5–2.0 倍**。
- **原生 FP8 与精度保护**：H100 SXM 第 4 代 Tensor Core 的 FP8 峰值达 **1979 TFLOPS**（为 FP16 **989 TFLOPS** 的 2 倍）。V3 采用 **FP8 矩阵乘 + FP32 累加**（Hopper FP8 WGMMA 支持 FP32/FP16 累加，不支持 BF16 累加）与 **FP32 Softmax**；针对 FP8 窄动态范围（E4M3 ±448 / E5M2 ±57344）与离群值，引入**按块量化缩放**及**非相干处理（随机符号 Hadamard 变换分散离群值）**，将数值误差较朴素 FP8 降低约 **2.6 倍**，吞吐逼近 **1.2 PFLOPS（~60% 利用率）**。
- **SMEM 对齐与寄存器控制**：适配 H100 每 SM **256 KB** 统一 SRAM（共享内存最高 **228 KB**；寄存器同为 256 KB）与 WGMMA 形状 `m64nNkK`（$M=64$，$N$ 为 8 的倍数，$K=16$ 对应 FP16/BF16 或 $32$ 对应 FP8）；典型配置如 $d=128$ 下取 $B_r=128, B_c=64$ 对齐共享内存 bank，并严控 $m_i, l_i, O_i$ 驻留寄存器，避免溢出到片外 Local Memory。凭借上述协同，V3 在 16k–128k+ 超长上下文下仍保持线性显存与高算力利用率。

**FlashAttention V1 → V2 → V3 演进对比**

| 对比维度 | FlashAttention V1 | FlashAttention V2 | FlashAttention V3 |
| :--- | :--- | :--- | :--- |
| **循环顺序** | 外层 $K, V$ 块，内层 $Q$ 块 | 外层 $Q$ 块，内层 $K, V$ 块 | 延续 V2（外 $Q$ 内 $K, V$）+ 异步多级环形流水线 |
| **并行粒度** | 跨块仅沿 `batch × head`；块内 split-K（需 SMEM 归约） | 跨块增加 $Q$ 序列维度；块内改 split-Q（消除归约） | 生产者/消费者 warpgroup 分离（128 线程 WGMMA + TMA） |
| **核心瓶颈与突破** | 突破 HBM IO 瓶颈，显存降至 $O(N \cdot d)$，但算力利用率偏低 | 延迟归一化降 non-matmul FLOPs，显著提升并行度 | 解耦搬运与计算消除等待，引入 FP8 按块量化与非相干处理 |
| **典型效率表现** | 奠定 IO-aware 精确注意力基础 | A100 较 V1 快 1.7–2.0×；H100 FP16 利用率约 **35%** | H100 FP16 约 **75%**（~740 TFLOPS）；FP8 约 **1.2 PFLOPS** |

> **核心结论**：三代演进一脉相承——**V1 破 IO 墙，V2 提并行与算力占比，V3 用异步与低精度让 SM 持续满载**。

---

## 9 PagedAttention

FlashAttention 解决了单次注意力计算的“算得快”，但自回归推理中动态增长的 **KV Cache** 还会造成严重的显存碎片；**PagedAttention** 从系统层出发，给出了“存得省”的解法。

<div align="center">
  <img src="./images/6-27连续KV缓存的显存浪费.png" alt="传统KV Cache分布" width="800">
  <p><em>图27.连续KV缓存的显存浪费</em></p>
</div>

传统推理为满足 CUDA 连续访存需求，常按最大序列长度静态预分配连续 KV Cache，因真实生成长度未知而引发三类浪费（图 27）：**预留浪费**（为未来 token 预占）、**内部碎片**（预留超出实际长度永未使用）与**外部碎片**（请求释放后零散空洞难以拼出大块连续空间）。

<div align="center">
  <img src="./images/6-28KV缓存显存利用率对比.png" alt="显存占用分析" width="800">
  <p><em>图28.KV缓存显存利用率对比</em></p>
</div>

如图 28 所示，传统方案的 KV Cache 有效利用率仅 **20%–38%**；vLLM 提出的 **PagedAttention** 借鉴操作系统**虚拟内存分页（Paging）**机制，将利用率推升至 **96.3%**。

### 9.1 PagedAttention 原理分析

假设系统按最大长度 **2048 token** 静态预留连续空间：

$$
[ K_1 | K_2 | K_3 | ... | K_{2048} ]
$$

当并发处理请求 A（128 token）、B（1024 token）、C（300 token）时，仅请求 C 就会白白浪费 **1748 个 token** 的内部碎片，且多请求交错释放还会留下难以复用的外部空洞。

**PagedAttention** 将“静态连续圈地”改为“**按需动态分页**”：把 KV Cache 切分为固定大小的块（**Page**，如每 Page 存 16 个 token），由**页表（Block Table）**把逻辑连续的 token 段（1–16、17–32、33–48）映射到物理不相邻的块（如 `Block 7`、`Block 2`、`Block 19`）：

```text
for each block:
    查页表 -> 找到对应物理 block -> 读取 KV
```

仍以 **300 token**、每 Page 容纳 **16 token** 计算：所需 Page 为 $\lceil 300 / 16 \rceil = \mathbf{19}$ 个，实际占用 $19 \times 16 = \mathbf{304}$ token 容量。

相比传统静态预留的 1748 token 浪费，分页机制将其骤降至仅 **4 token**；且物理块释放后立即可供其他请求复用，彻底消除外部碎片。

由此，单请求的显存浪费从 $O(\text{max\_seqlen})$ 严格压缩至 $O(\text{page\_size})$（每请求最多浪费不足 1 个 Page）。vLLM 源码中的地址映射链路对应操作系统分页抽象如下：

```text
抽象模型：虚拟地址 -> 页表 -> 物理地址
vLLM 映射：请求 ID + Token 偏移量 -> 逻辑块索引 -> Block Table 检索 -> 物理内存基址 -> 偏移读取
```

---

### 9.2 FlashAttention 与 PagedAttention 的对比

两者分别在算子微观层与系统宏观层互补优化注意力效率：

| 对比维度 | FlashAttention | PagedAttention |
| :--- | :--- | :--- |
| **优化目标** | 降低单次前向/反向的 HBM IO 复杂度（算得更快） | 消除 KV Cache 显存碎片、提升显存利用率（存得更高效） |
| **优化粒度** | 算子级微观优化（micro-level），作用于 Attention Kernel 本身 | 系统级宏观设计（macro-level），管理 KV Cache 全生命周期 |
| **作用阶段与架构** | 训练与推理均适用；编码器与解码器均可使用 | 基本仅适用于推理阶段；主要面向带 KV Cache 的自回归解码（常见于 decoder-only，亦可扩展至 encoder-decoder 的解码器端） |
| **显存与吞吐收益** | 避免存储 $O(N^2)$ 注意力矩阵，显存降至 $O(N \cdot d)$，降低单次算子延迟 | 显存浪费从 $O(\text{max\_seqlen})$ 降至 $O(\text{page\_size})$，大幅提升并发吞吐 |

**协同使用与工程适配**

生产推理框架通常联合部署二者，兼顾低延迟与高并发吞吐。但页表间接寻址打破了物理连续性，可能破坏 FlashAttention 的连续合并访存假设。

> **核心结论**：联合部署时，FlashAttention kernel 需以 **Page 为最小 streaming 单元**适配，或使 `block_size` 与 `tile_size` 对齐，从而在零碎片显存管理下依然保持高共享内存与带宽利用率。

## 10 总结与测试题

### 10.1 课程总结

回扣本章主线——**「为什么 GPU 算得动却喂不饱，算法又该如何适配硬件？」**：

- **硬件底盘**：从图形并行起源出发，以 A100 剖析了 `Block → Warp → Thread` 执行模型、SM 与 CUDA/Tensor Core 分工及四级分层存储，并对比了 TPU 脉动阵列与编译驱动范式。
- **根本矛盾**：二十年算力与带宽的剪刀差（60000× vs 100×）筑起 Roofline 内存墙，决定了软件优化必须向减少慢速 HBM 访存、提高数据复用倾斜。
- **通用底层武器**：避分支发散、低精度与混合精度、算子融合、重计算、合并访存与分块（Tiling）构成软硬协同的基本工具箱。
- **两大系统级典范**：**FlashAttention（V1→V2→V3）** 组合分块、融合、并行重构与异步 FP8 解决“算得快”；**PagedAttention** 借分页与页表消除 KV Cache 碎片解决“存得省”，二者协同支撑现代大模型长上下文与高并发推理。

> **核心思想**：极致性能并非单靠硬件堆料，而是让算法的计算组织与访存布局深度契合硬件的并行与存储层级。

---

### 10.2 测试题

1. 为什么 GPU 上的线程块不能依赖跨块同步？Warp 发散会带来什么代价？

2. Roofline 模型的横轴和纵轴是什么？算术强度高是否必然更快？

3. 低精度训练为什么通常需要混合精度和数值检查？

4. 算子融合、重计算和 Tiling 分别减少或增加了什么成本？

5. FlashAttention 和 PagedAttention 解决的问题有什么不同？分页布局会带来哪些额外开销？

## 参考资料

- [FlashAttention原理](https://arxiv.org/pdf/2205.14135)
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)
- [PagedAttention原理](https://arxiv.org/pdf/2309.06180)
- [NVIDIA A100 Tensor Core GPU Architecture](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf)
- [Demystifying the Nvidia Ampere Architecture through Microbenchmarking and Instruction-level Analysis (arXiv:2208.11174)](https://arxiv.org/abs/2208.11174)
- [NVIDIA A100 Tensor Core GPU](https://images.nvidia.cn/aem-dam/en-zz/Solutions/data-center/a100/nvidia-a100-datasheet-nvidia-a4-2188504-r5-zhCN.pdf#1#1)
- [英伟达技术博客](https://developer.nvidia.com/blog/using-tensor-cores-in-cuda-fortran/)
- [斯坦福大学cs336中的数据](https://cs336.stanford.edu/)
- [NVIDIA Ampere 架构详解](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)
- [NVIDIA Ampere GPU 架构应用优化](https://developer.download.nvidia.cn/video/gputechconf/gtc/2020/presentations/s21819-optimizing-applications-for-nvidia-ampere-gpu-architecture.pdf?ref=blog.paperspace.com#3#1)
- [NVIDIA GPU 每线程寄存器限制讨论](https://forums.developer.nvidia.com/t/whats-the-max-register-number-that-causes-slowdown/234969#main-container)
- [FlashAttention.ipynb](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter6/Flashattention.ipynb)
- [Ascend NPU 大语言模型部署教程](https://github.com/datawhalechina/self-llm/blob/master/support_model_Ascend.md)
