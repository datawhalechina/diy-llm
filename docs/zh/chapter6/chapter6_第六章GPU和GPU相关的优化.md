
# 第 6 章 GPU 与 GPU 相关优化

进入 AI 时代后，深度学习中的**矩阵运算**把 GPU 推上了核心位置。神经网络训练与推理的本质是大量的矩阵乘加，这类计算规则、重复且数据并行度高，正好契合 GPU 的设计目标。大约从 2010 年前后开始，研究者就逐步把 GPU 用于加速深度学习相关计算。

## 1 本章学习目标

在进入具体分析前，先明确本章关注的重点。我们将围绕大模型训练与推理所依赖的硬件加速器展开，主要包括：

- 理解 GPU 的基本架构、与 CPU 的差异，以及从图形处理器到通用计算加速器的发展历程。
- 掌握 GPU 的执行模型（SM、Warp、Block、Thread）和分层内存体系（全局内存、L2 缓存、共享内存、寄存器等）。
- 学习 GPU 性能优化的关键技术：减少串行瓶颈、低精度计算、算子融合、重计算、内存合并访问、分块（Tiling）等。
- 深入理解 FlashAttention 与 PagedAttention 的核心原理，以及它们对长序列训练与推理效率的改进。

## 2 GPU的起源

在深度学习概念没有火起来之前，GPU 在普通人眼中是**游戏显卡**，即图形处理器。下面用一个例子来说明 GPU 为什么适合这类计算。

当我们打开游戏里面的 3D 模型，可以发现 3D 模型都是由一个一个**小三角形**构成。三角形由三根线构成，为了节省存储空间，我们只存储三角形的三个顶点坐标，构成线的像素点坐标并不预先存储，而是实时计算出来。

<div align="center">
  <img src="./images/6-1三维模型与三角形光栅化.png" alt="3D模型和三角形的计算" width="800">
  <p><em>图1.三维模型与三角形光栅化</em></p>
</div>

渲染需要对大量顶点、片元执行高度相似的操作。这种大规模、规则的数据并行需求，正是图形处理器被设计出来的直接原因。后来 GPU 进一步演变成通用计算加速器。

---

### 2.1 CPU 和 GPU 的区别

CPU 与 GPU 的根本差异在于设计目标与芯片资源的分配策略：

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

从图中可以直观看到资源分配的差异：CPU 的计算单元较少，控制与缓存占比高；GPU 则大幅压缩控制逻辑，把芯片面积主要留给并行计算单元。

> **核心结论**：实际程序中通常由 CPU 负责调度与控制，GPU 执行适合数据并行的 kernel；但程序设计时必须一并考虑**主机与设备之间的数据传输和同步开销**。

---

### 2.2 A100 显卡核心的构成

一个实际 GPU 的结构：

<div align="center">
<img src="./images/6-3消费级GPU板卡结构.png" alt="GPU的结构" width="800">
<p><em>图3.消费级GPU板卡结构</em></p>
</div>

一张典型的数据中心 GPU 主要由四大部分组成：

- **供电电路**：把机箱电力稳定转换为 GPU 所需的多路电压，支撑高功耗下的持续运算。
- **GPU 核心**：计算主体，负责大规模矩阵运算与并行处理。
- **显存**：紧贴核心并提供极高带宽，满足大模型训练与推理的数据吞吐需求。
- **主机接口**：负责与服务器 CPU 及其他 GPU 通信，常见形式包括 PCIe 与 NVLink。

以 A100 为例，它是面向数据中心的纯计算 GPU，不提供传统图形输出接口，整体设计完全服务于高密度 AI 算力场景。完整 GA100 芯片设计有 128 个 SM，量产 A100 通常启用 108 个 SM。

**Ampere 核心架构拓扑**：

<div align="center">
<img src="./images/6-4GA100芯片架构.png" alt="GPU核心的架构" width="800">
<p><em>图4.GA100芯片架构</em></p>
</div>

A100 的层级结构大致为：

- **GPC**（Graphics Processing Cluster）：完整芯片设计 8 个，量产 A100 通常启用 7 个。
- **TPC**（Texture Processing Cluster）：每个 GPC 含多个 TPC。
- **SM**（Streaming Multiprocessor）：最终启用 108 个。每个 SM 有 64 个 FP32 CUDA Core 和 4 个第 3 代 Tensor Core。
- 显存：5 个 HBM2e 堆栈，总计 80 GB，带宽约 1.9–2.0 TB/s（PCIe 与 SXM 略有差异）。

| 项目 | A100 80GB 代表性规格 |
|------|----------------------|
| 显存 | 80 GB HBM2e |
| 显存带宽 | PCIe ≈ 1.935 TB/s，SXM ≈ 2.039 TB/s |
| 启用 SM | 108 |
| FP32 CUDA Core | 6912 |
| Tensor Core | 432（第 3 代） |
| FP16/BF16 Tensor Core 峰值 | 312 TFLOPS（稠密） |
| TF32 Tensor Core 峰值 | 156 TFLOPS（稠密） |
| FP64 峰值 | 9.7 TFLOPS（CUDA Core）/ 19.5 TFLOPS（Tensor Core） |

Tensor Core 是专门的矩阵乘加单元，与 CUDA Core 属于不同执行管线。理解这个层级结构，对后续做占用率、共享内存、Tensor Core 利用率等优化很有帮助。


## 3 GPU 的执行模型

我们简单介绍了 A100 GPU 的结构，但还不知道 GPU 是如何真正执行计算的。下面介绍 GPU 各个部分是如何协同完成计算的。

---

### 3.1 执行模型

在 GPU 运行中，我们按三个粒度层级来理解执行过程：**Block（线程块）→ Warp（线程束）→ thread（线程）**，粒度逐级细化。

<div align="center">
<img src="./images/6-5CUDA执行层级.png" alt="GPU执行模型粒度" width="800">
<p><em>图5.CUDA执行层级</em></p>
</div>

- **Block（线程块）**：程序员在启动 Kernel 时指定的线程组，每个 Block 映射给**单个 SM** 处理，块内所有线程不能跨 SM 执行。
- **Warp（线程束）**：SM 调度的最小硬件单元，由 **32 个连续编号的线程**组成并同步执行。
- **Thread（线程）**：最细粒度的执行单元，各线程执行相同指令但处理各自的数据元素。

多个 Block 分配到不同 SM 上，每个 Block 切分为多个 Warp，每个 Warp 含 32 个线程——这就是 GPU 层次化并行执行的基本模型。

<div align="center">
<img src="./images/6-6SM线程调度.png" alt="SM线程调度" width="800">
<p><em>图6.SM线程调度</em></p>
</div>

三个层级在资源隔离与调度上的关键特性如下：

- **Block（施工队）**：每个 Block 独占该 SM 分配给它的共享内存与寄存器资源，块内线程可通过共享内存交换数据并通过同步指令协调，但必须在同一个 SM 内完成执行。
- **Warp（最小调度单元）**：硬件每次向整个 Warp（32 线程）发射同一条指令，以锁步方式执行。若部分线程因 `if-else` 等分支走向不同路径，就会发生 **Warp Divergence（线程束发散）**。
- **Thread（私有执行单元）**：每个线程执行相同的 Kernel 代码，但通过 `threadIdx.x`（及 `y`、`z`）定位各自的数据元素。每个线程拥有私有寄存器（硬件上限为每线程最多 **255 个 32-bit 寄存器**，高占用率场景下通常仅使用 **32–64 个**）。

---

### 3.2 SM 的作用

SM 是 GPU 中**独立调度与执行的基本硬件单元**，负责控制逻辑（含分支判断）与内存通信，内部的流处理器（SP）则把相同指令应用到不同数据上。

一个 SM 的核心职能包括：

- **线程调度与执行**：同时管理数千个线程，采用极轻量级的上下文切换机制，几乎没有切换开销。
- **指令流水线**：A100 每个 SM 配备 **4 个 Warp 调度器**，每个时钟周期最多可同时向 4 个不同 Warp 发射指令。
- **数据缓存与共享**：每个 SM 拥有独立、可配置的 L1 缓存 / 共享内存；L2 缓存与全局显存（HBM）则由整块 GPU 共享。

在计算单元层面，SM 内主要包含两类执行管线：

- **CUDA Core（通用计算单元）**：负责常规浮点与整数运算，单周期通常完成一次标量 FMA（乘加）。它工作在 **SIMT 执行模型**下，由 warp scheduler 以 warp（32 线程）为单位发射指令并并行处理各线程数据。
- **Tensor Core（专用矩阵加速单元）**：专为矩阵乘加（MMA）设计，通过 warp 级（或 Hopper 上的 warpgroup 级）MMA 指令协同完成小型矩阵 tile 的乘加。单条 MMA 指令跨越多个时钟周期并依赖流水线重叠保持满载，单位周期乘加吞吐远超 CUDA Core；大矩阵则通过软件分块（tiling）多次调用 MMA 完成。

A100 的第 3 代 Tensor Core（每 SM 4 个，全卡 **432 个**）支持 TF32、BF16、FP16、FP64、INT8、INT4 及 2:4 结构化稀疏计算，是深度学习矩阵算力的核心来源。

> **注**：CUDA Core 在矩阵吞吐上远不如 Tensor Core，但在非矩阵运算、不规则控制流、极小矩阵（无法有效填满 Tensor Core tile）或无法使用混合精度/稀疏的场景中，CUDA Core 仍是必要且可能更优的选择。

## 4 GPU的内存模型

<div align="center">
  <img src="./images/6-7A100分层存储.png" alt="GPU的内存模型" width="800">
  <p><em>图7.A100分层存储</em></p>
</div>


内存距离 SM 越近，访问延迟越低，但容量也越小。根据 A100 微基准测试结果（Abdelkhalik et al., 2022），从共享内存（约 19–23 周期）到片外全局显存（约 290 周期）存在**约一个数量级的延迟差距**。

下表汇总了 A100 GPU 分层存储的关键规格与管理方式：

| 存储层级 | 物理位置与作用域 | A100 容量与典型延迟 | 管理方式与典型用途 |
| :--- | :--- | :--- | :--- |
| **寄存器文件** | SM 内部，线程私有 | 256 KB/SM（单线程上限 255 个 32-bit 寄存器）；几乎零延迟 | 编译器自动分配；保存局部变量与临时计算结果 |
| **共享内存 / L1 缓存** | SM 内部，同 Block / SM 共享 | 192 KB/SM（共享内存最高配 164 KB）；共享内存 ~19–23 周期，L1 ~33 周期 | 共享内存手动管理（Tiling 与块内协作）；L1 硬件自动管理 |
| **L2 缓存** | 芯片内部（参见图 4 蓝色区域），全卡 SM 共享 | 40 MB；~200 周期 | 硬件自动管理；缓存热点数据，作为跨 SM 数据总枢纽 |
| **全局显存（HBM2e）** | 芯片外部（经边缘 PHY 连接），全卡共享 | 80 GB（带宽约 1.9–2.0 TB/s）；~290 周期 | 程序员手动管理；存放权重、激活、梯度与主机交互数据 |

> **核心结论**：如果计算过程频繁访问高延迟的全局显存，SM 很容易因等待数据而空转；GPU 内存优化的本质就是**尽量把数据留在离 SM 更近的片上层级复用**。

---

### 4.1 全局内存（Global Memory）

全局内存是 GPU 中容量最大、位置最远的存储层。它物理上位于 GPU 芯片外部的 HBM2e 显存堆栈中。比如，A100 80GB 版本使用 HBM2e，总容量达到 80GB，带宽约为 2 TB/s。

全局内存由程序员手动管理，所有线程都可以访问。它用于存放模型权重、激活值、梯度、训练数据以及各类中间结果，是数据持久化的主要场所。主机与 GPU 之间的数据传输也通过 PCIe 经过全局内存完成。

虽然延迟较高，但全局内存提供了巨大的容量，能够容纳大模型所需的海量参数，是**整个 GPU 存储体系的基础**。

---

### 4.2 L2 缓存（二级缓存）

L2 缓存位于 GPU 芯片内部，由所有 SM 共享，A100 上容量为 **40MB**，带宽显著高于全局内存。

它由硬件自动管理，对全卡所有线程可见，核心作用是缓存全局内存中的热点数据（如频繁访问的模型权重），同时充当跨 SM 交换数据的一致性枢纽。

在 NVIDIA 架构中，SM 与全局显存之间的绝大多数数据通路都会经过 L2 缓存。提高 L2 命中率，是缓解内存墙、提升有效带宽的关键手段。

---

### 4.3 L1 缓存/共享内存（Shared Memory）

L1 缓存与共享内存位于每个 SM 内部，共享同一块可配置 SRAM（总容量 **192KB/SM**），访问延迟仅约 **20–30 个周期**，远低于 L2。

- **共享内存**：由程序员手动管理，同一 Block 内所有线程共享，常用于块内协作与矩阵乘法分块（Tiling）。
- **L1 缓存**：未显式分配为共享内存的 SRAM 自动作为 L1，由硬件管理，用于缓存全局内存访问。

由于低延迟且可编程控制，共享内存是高性能算子优化的核心战场，能以接近寄存器的速度支持复杂的线程协作。

---

### 4.4 寄存器文件（Register File）

寄存器文件是距离计算单元最近、速度最快的存储层，位于 SM 内部并紧邻 CUDA Core。A100 每 SM 拥有 **256KB** 寄存器文件，访问延迟几乎为零。

寄存器由编译器自动分配且线程私有，单线程最多可使用 **255 个** 32-bit 寄存器，用于存放局部变量与临时结果。

寄存器用量越少，SM 上能同时驻留的 Warp 就越多，直接影响并行度与占用率。由于容量有限且成本高昂，编写高性能算子时需要在计算复杂度与**寄存器压力**之间做好权衡（trade-off）。

---

### 4.5 GPU 分层存储的原因

物理世界中信号传播速度受光速限制：**物理距离越短，传输延迟越低**，因此片上（On-Chip）通信远快于片外（Off-Chip）通信。

受芯片面积、功耗和工艺密度限制，越靠近计算核心的存储，速度越快、延迟越低，但容量越小；越远离计算核心，容量可以做得更大，但延迟和能耗也更高。需要在访问速度、存储容量、功耗之间找到平衡，这就是为什么 GPU 必须采用多层存储结构。

程序访问数据时通常具有局部性：
- **时间局部性**：刚被访问的数据很可能很快再次被访问，例如循环中反复使用的权重。
- **空间局部性**：相邻地址的数据很可能被一起访问，例如行主序矩阵中同一行的相邻元素。

GPU 也可以通过分层存储来利用这些局部性：
- **L2 缓存**主要利用时间局部性，自动缓存被反复访问的全局数据（如模型权重），减少对高延迟 HBM 的访问。
- **共享内存**由程序员手动管理，把同一 Block 内线程需要协作或反复使用的数据块（如 Tiling 后的矩阵分块）加载进来，实现低延迟、高带宽的数据共享与复用。
- **寄存器**则保存线程最频繁使用的临时变量，提供几乎零延迟的访问。

## 5 TPU架构（Tensor Processing Unit）

**TPU**是Google从2015年开始自己设计的专用芯片（ASIC），专门为神经网络计算打造。如果说GPU是“从游戏显卡转型做AI”，那TPU就是“天生只为AI服务”的芯片。

它从设计之初就只聚焦一件事——把张量（尤其是矩阵）运算做得又快又省电。

<div align="center">
  <img src="./images/6-8TPU抽象结构.png" alt="TPU的抽象模型" width="800">
  <p><em>图8.TPU抽象结构</em></p>
</div>

### 5.1 TPU与GPU的相似性

TPU芯片里有一个或多个叫 **TensorCore** 的计算单元，这里的 TensorCore 是 Google 自己的叫法，和NVIDIA的Tensor Core不是一回事。

每个 TensorCore 大致可以分成这几部分：

- **标量单元**：负责控制流程、计算地址这类工作。
- **矢量单元**：处理逐个元素的运算，比如激活函数。
- **MXU（矩阵乘法单元）**：芯片里占地最大、最核心的部分。它用一种叫“脉动阵列”的特殊结构，专门高效做大规模矩阵乘法。
- 片上有高速小容量存储，片外则是大容量的高带宽内存（HBM）。

GPU 和 TPU 都采用了“计算核心 + 片上高速存储 + 片外大内存（HBM）”的分层结构，并针对矩阵运算做了专门加速，但二者在定位与执行模型上存在明显差异：

| 对比维度 | GPU | TPU |
| :--- | :--- | :--- |
| **设计定位** | 从图形处理器演进的通用并行加速器，适用面广 | 专为神经网络密集矩阵计算打造的 ASIC，结构更精简、能效更高 |
| **计算核心** | CUDA Core + Tensor Core（兼顾通用并行与矩阵乘） | TensorCore 内的标量/矢量单元与**脉动阵列 MXU**（专注大规模矩阵乘） |
| **线程模型** | 显式层次化线程模型（Block/CTA、Warp、Thread） | 无 Warp/CTA 线程模型，由硬件流水线直接驱动张量运算 |
| **编程范式** | CUDA / Triton 等显式并行编程与底层手动调优 | 主要依赖 **XLA 编译器**自动完成图优化与调度 |

> **核心结论**：GPU 像一台功能全面的通用计算工具，适配范围广；TPU 则是将矩阵乘法做到极致的专用加速器。

## 6 性能扩展趋势

### 6.1 我们希望矩阵运算又快又好

<div align="center">
  <img src="./images/6-9矩阵与标量运算峰值对比.png" alt="矩阵运算在各个设备的速度" width="800">
  <p><em>图9.矩阵与标量运算峰值对比</em></p>
</div>

从上图可以看出，从 V100 开始，橙色的矩阵乘法（matmul）性能与蓝色的非矩阵运算性能开始显著分化。这主要得益于 NVIDIA 在 Volta 架构引入的 **Tensor Core**，它是专门为矩阵乘法设计的硬件电路，使矩阵乘法运算比其他浮点运算快 10 倍以上。

### 6.2 计算与内存扩展不平衡

<div align="center">
  <img src="./images/6-10算力与带宽增长趋势.png" alt="计算速度扩展的比内存扩展速度更快" width="800">
  <p><em>图10.算力与带宽增长趋势</em></p>
</div>

过去 20 年，硬件峰值 FLOPS 提升了约 60000 倍（灰线），而内存带宽仅提升约 100 倍（绿线），互联带宽提升更慢（约 30 倍，蓝线）。计算能力的扩展速度远超内存，导致“算得动但喂不饱”的问题日益严重。

<div align="center">
  <img src="./images/6-11Roofline模型.png" alt="屋顶线模型" width="800">
  <p><em>图11.Roofline模型</em></p>
</div>

Roofline Model 横轴是算术强度（即每字节数据能支撑的浮点运算次数），纵轴是吞吐量：

- 左侧区域属于**内存受限**：数据搬运速度跟不上计算，性能受限于内存带宽。
- 右侧区域属于**计算受限**：计算单元已满载，性能受限于算力上限。

不同颜色的斜线代表不同存储层次的带宽上限（寄存器最高，主存最低）。理想情况下，我们希望算法落在右侧计算受限区域，尽量减少对低速全局内存的访问，提高数据复用率。

> **核心结论**：由于硬件层面内存带宽的增长远慢于算力增长，性能优化越来越依赖软件层面的**内存友好设计**，尽量让算法从内存受限推向计算受限区域。


## 7 性能优化技术

### 7.1 避免串行执行

下面是一个简单的分支示例：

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

- **CUDA Core（SIMT 模型）**：同一 Warp（32 线程）内的所有线程必须执行相同指令。当部分线程走 `if`、另一部分走 `else` 时，会发生**分支发散（Warp Divergence）**——硬件通过掩码串行执行两条路径，总耗时近似等于两条路径之和，导致算力利用率下降。
- **Tensor Core（MMA 模型）**：以 warp 级矩阵乘加指令形式工作，其执行语义和数据组织方式与 SIMT 不同。

> **核心原则**：尽量避免同一 Warp 内的线程走不同分支。只要一个 Warp 内所有线程路径一致，分支开销几乎为零。

---

### 7.2 使用低精度提升性能

使用低精度的本质是用**精度**换取更快的计算和更省的带宽。这背后主要有硬件电路简化、数据量减少、专用加速单元三重优化。

<div align="center">
<img src="./images/6-12低精度存储与混合精度.png" alt="低精度提升速度" width="800">
<p><em>图12.低精度存储与混合精度</em></p>
</div>

常见的低精度格式：

| 精度类型 | 位数 | 典型数值范围 | 典型场景 | 硬件算力特点（以 Tensor Core 为例） |
|---------|------|-------------|----------|------------------------------------|
| **FP32** | 32 位 | ±3.40×10³⁸ | 传统训练、精度敏感操作 | 基准（CUDA Core） |
| **TF32** | 19 位计算（32 位存储） | ±3.40×10³⁸ | Ampere+ 矩阵乘加速（需显式开启） | A100 稠密峰值 8× FP32（不减少显存占用） |
| **FP16** | 16 位 | ±6.55×10⁴ | 混合精度训练/推理 | A100 稠密峰值 16× FP32，显存与带宽减半 |
| **BF16** | 16 位 | ±3.39×10³⁸ | 大模型训练首选 | A100 稠密峰值 16× FP32，显存与带宽减半 |
| **FP8** | 8 位 | E4M3 ±448 / E5M2 ±57344 | Hopper/Blackwell 训练与推理 | H100 稠密峰值约 2× FP16 |
| **INT8** | 8 位 | -128 ~ 127（有符号） | 量化推理 | A100 稠密峰值 32× FP32 |
| **INT4** | 4 位 | -8 ~ 7（有符号） | 极致权重量化推理 | 显存占用为 FP16 的 1/4 |

低精度虽然能显著降低数据搬运量和计算开销，但也会损失一定的数值精度，这是正确性与效率之间的权衡。因此在实际训练和推理中，通常采用**混合精度**计算：关键路径传输使用低精度加速，累加和部分敏感操作保持较高精度，以兼顾性能与稳定性。

低精度带来加速主要来自以下三个机制：

**1. 显存占用与搬运量降低**

低精度下同参数模型的显存需求大幅下降。以 GPT-3 175B 为例，FP32 权重约占 **700 GB**，BF16 降至约 **350 GB**，激活值与梯度同样减半。

按 HBM2e 约 2 TB/s 带宽估算，FP32 每秒约传输 $5 \times 10^{11}$ 个参数，BF16 可翻倍至 $10^{12}$ 个，既缩短权重加载时间，也让显存容纳更大模型。

**2. Tensor Core 专用加速**

Tensor Core 是 NVIDIA 为低精度矩阵乘专门设计的硬件，并非缩小版 FP32 单元。A100 峰值算力（稠密）参考如下：

| 精度 | 峰值算力 | 相对 FP32 CUDA Core |
|---|---|---|
| FP32（CUDA Core） | 19.5 TFLOPS | 1×（基准） |
| TF32 | 156 TFLOPS | 8× |
| FP16 / BF16 | 312 TFLOPS | 16× |
| INT8 | 624 TOPS | 32× |

其加速原理包括将权重预加载到阵列以减少搬运，以及在接收低精度输入的同时使用 **FP32 累加器**兼顾精度与速度。

**3. 同样芯片面积集成更高计算密度**

在 A100 的 SM 中，Tensor Core 与 CUDA Core 共享资源：FP32 模式主要依赖 64 个 CUDA Core；而在低精度模式下，Tensor Core 能在相同硅片面积内提供远高于 CUDA Core 的矩阵乘吞吐。

<div align="center">
<img src="./images/6-13TensorCore矩阵乘加.png" alt="张量核心可进行的操作" width="800">
<p><em>图13.TensorCore矩阵乘加</em></p>
</div>


---

### 7.3 算子融合

算子融合通过**消除中间结果的内存读写**和**减少 Kernel 启动开销**，实现性能提升。

<div align="center">
  <img src="./images/6-14算子融合与数据搬运.png" alt="算子融合演示" width="800">
  <p><em>图14.算子融合与数据搬运</em></p>
</div>

- **左侧（未融合）**：每个算子独立执行，中间结果必须写回全局内存再被下一算子读取，数据在 Memory 与 Compute 之间多次往返。
- **右侧（融合 Kernel）**：多个连续算子合并到同一个 Kernel 中，中间结果直接保留在寄存器或共享内存，仅在最终需要时写回全局内存。

> **核心结论**：能在片上计算单元内完成的操作，就不要把中间结果写回全局内存——既减少显存带宽消耗，又降低 Kernel 启动开销。

这里举一个更直观的例子：

<div align="center">
  <img src="./images/6-15逐元素算子融合.png" alt="算子融合示例" width="800">
  <p><em>图15.逐元素算子融合</em></p>
</div>

以计算 $\sin^2 x + \cos^2 x$ 为例：

- **普通逐算子执行**：PyTorch 依次启动多个 CUDA Kernel（计算 $\sin x$、$\cos x$、分别平方、相加），每步都要读写全局内存，导致数据反复往返。
- **融合为单个 Kernel**：$\sin x$、$\cos x$ 及其平方等中间结果全部驻留在寄存器中，仅在最后将结果写回全局内存，将多次启动与多次访存压缩为一次融合计算。

---

### 7.4 重计算

重计算的核心思想是**用额外的计算量换取更少的全局内存访问**。

<div align="center">
  <img src="./images/6-16计算图与反向传播.png" alt="反向传播算法" width="800">
  <p><em>图16.计算图与反向传播</em></p>
</div>

在标准反向传播中：前向阶段从底层输入出发逐层计算并保存激活值（图中黄色节点）至全局内存；反向阶段需将这些激活值从全局内存重新读回计算单元，并与边上的雅可比矩阵（绿色数值）相乘以传递梯度。

这会带来海量内存 I/O。以三层堆叠的 sigmoid 函数为例，可以通过重计算显著减少读写：

<div align="center">
  <img src="./images/6-17Sigmoid重计算.png" alt="三个sigmoid函数堆叠" width="800">
  <p><em>图17.Sigmoid重计算</em></p>
</div>

- **常规做法**：前向时将中间激活值 `S1`、`S2` 与最终输出写入全局内存，反向时再读回求梯度。若前向、反向各自融合，不计上游梯度 $D_{\text{out}}$ 共需 **8 次**全局内存读写（计入 $D_{\text{out}}$ 读取则为 **9 次**）。
- **重计算做法**：前向时不保存 `S1` 和 `S2`，只保留输入 $x$ 与最终输出；反向时读取 $x$ 和上游梯度 $D_{\text{out}}$，在**片上寄存器/共享内存**中动态重算三次 sigmoid 再求梯度，全局内存访问量降至 **4 次**（计入 $D_{\text{out}}$ 为 **5 次**）。

> **核心权衡**：代价是在反向传播中多算三次 sigmoid，但当计算单元因显存带宽受限而闲置时，用富余算力换取紧缺的显存带宽往往非常划算。

---

### 7.5 访存合并

GPU 的全局内存（DRAM）延迟极高，为了提升吞吐，硬件与调度层面都会进行专门优化。

<div align="center">
  <img src="./images/6-18全局内存访问事务.png" alt="突发模式" width="800">
  <p><em>图18.全局内存访问事务</em></p>
</div>

DRAM 的一项重要硬件优化是**突发模式（Burst Mode）**：一次读请求后，内存不会只返回单个字，而是连续返回整个突发段（常见长度为 4 或 8 个字）。

原因在于“打开一行并送入读出放大器”是最耗时的步骤；一旦完成，同一行内后续连续地址的数据几乎可以“免费”依次传出。因此，**连续且对齐**的访问能充分利用突发模式、显著提升有效带宽，而**随机访问**则需反复承担行激活延迟。

在 GPU 中，硬件会把多个线程的访存请求合并为少量匹配突发长度的内存事务，这一机制称为**访存合并（Memory Coalescing）**。

<div align="center">
  <img src="./images/6-19Warp合并访存.png" alt="合并同一个线程块中的内存访问" width="800">
  <p><em>图19.Warp合并访存</em></p>
</div>

访存合并看的是**同一条指令下整个 Warp（32 线程）产生的地址集合**，而不是单个线程随时间的访问顺序：

- **连续访问**（线程 $t$ 读 `base + 4t`）：32 个 FP32 仅覆盖少量 32 字节段，可合并成极少的内存事务。
- **跨步访问**（线程 $t$ 读 `base + 128t`）：地址分散到大量段，需要发起大量事务。

同一线程内部连续访问**并不保证** Warp 能合并，关键在于同一时刻 Warp 内所有线程的地址是否连续对齐。以行主序矩阵为例：

<div align="center">
  <img src="./images/6-20行主序矩阵线程映射.png" alt="矩阵乘法的合并" width="800">
  <p><em>图20.行主序矩阵线程映射</em></p>
</div>

- **按行分配**（每线程负责一行）：Warp 内线程同一时刻访问的地址间隔为矩阵宽度，高度跨步，无法合并。
- **按列分配**（每线程负责一列）：Warp 内线程同一时刻访问同一行的连续元素，可完全合并，带宽利用率高。

> **核心原则**：尽量让同一 Warp 的线程在同一指令里访问**连续、对齐**的地址以充分利用 DRAM 突发和缓存行（注意事务数减少比例不等于最终加速比）。遍历顺序一旦设计不当，性能往往出现数量级下降。

---

### 7.6 分块（Tiling）

分块的核心思想是**通过分组复用内存访问来减少全局内存的访问量**。

<div align="center">
  <img src="./images/6-21朴素矩阵乘法访存.png" alt="矩阵乘法分块" width="800">
  <p><em>图21.朴素矩阵乘法访存</em></p>
</div>


以朴素矩阵乘法为例，每个线程直接从全局内存读取 $M$ 的一行和 $N$ 的一列做内积。这种访问通常无法合并，且同一元素会被多个线程反复读取，全局内存流量很大，性能较差。

理想做法是把需要的数据块先加载到共享内存，在共享内存里完成大量计算，再处理下一批数据，从而大幅减少全局内存访问。

<div align="center">
  <img src="./images/6-22共享内存分块矩阵乘法.png" alt="矩阵乘法分块（Tiling）化" width="800">
  <p><em>图22.共享内存分块矩阵乘法</em></p>
</div>

将 $M$ 和 $N$ 划分成小块（如 $2\times2$ ）。每次把当前需要的 $M$ 小块和 $N$ 小块加载到共享内存，计算对应的部分积并累加到结果中，再加载下一批小块，重复直至完成。

这样做大幅减少了全局内存访问。同时，因为加载的是完整小块，可以灵活选择遍历顺序，更容易实现合并访问，从而获得更好的整体性能。

<div align="center">
  <img src="./images/6-23分块数据复用分析.png" alt="矩阵乘法分块的数学分析" width="800">
  <p><em>图23.分块数据复用分析</em></p>
</div>

计算量不变，通过把大部分访问转移到共享内存，全局内存读取量减少约 $T$ 倍。

但是分块策略本身很复杂，这也是 GPU 矩阵乘法性能常表现得“难以理解”的原因之一。

<div align="center">
  <img src="./images/6-24分块边界与资源利用.png" alt="分块（Tiling）分块的复杂性" width="800">
  <p><em>图24.分块边界与资源利用</em></p>
</div>

以 $128 \times 128$ 的 Tile 为例，矩阵尺寸微小变化就可能引发显著的性能波动：

- **可整除（尺寸 256）**：$2 \times 2$ 个 Tile 刚好完整覆盖，负载均匀、效率高。
- **无法整除（尺寸 257）**：需额外分配边界 Tile，其中部分 Tile 几乎无有效数据；由于每个 Tile 对应一个线程块并调度到 SM，这些“空”Tile 会导致部分 SM 空转、利用率下降。

因此，选择 Tile 大小需要同时权衡三点：

- 能否实现良好的访存合并；
- 是否超出单 SM 的共享内存容量；
- 矩阵维度能否被较均匀整除，避免大量空闲线程块。

更深一层的问题是**与 DRAM 突发段的对齐**。当矩阵或 Tile 尺寸是突发长度的整数倍时，一次 Tile 加载仅需少量对齐的突发事务；一旦无法整除（如末尾多出一个元素），同一行数据会跨多个突发段导致事务数激增。工程上常通过对矩阵做 **padding（补齐）** 恢复对齐，避免额外内存流量。

> **注**：这里的**事务**指 **GPU 内存事务**，即内存控制器向 DRAM 发起的一次实际数据传输请求。

## 8 FlashAttention

<div align="center">
  <img src="./images/6-25FlashAttention分块与融合.png" alt="FlashAttention V1原理图" width="800">
  <p><em>图25.FlashAttention分块与融合</em></p>
</div>

标准 Attention 在序列长度为 $N$ 时具有 $O(N^2)$ 的计算与显存复杂度，其实际瓶颈往往来自对高带宽显存（HBM）的频繁读写，而非纯计算开销。许多近似注意力方法虽然降低了理论复杂度，但受限于 GPU 上的 kernel 调度开销与不规则访存，实践中常难以获得理想加速。

FlashAttention 并不改变渐进计算复杂度（FLOPs 仍为 $O(N^2)$），而是利用**分块（Tiling）与算子融合**，在片上 SRAM 内完成分块 $QK^T$、online softmax 与 $PV$ 累加，避免将完整的 $N \times N$ 注意力矩阵显式物化并写入 HBM。

这大幅减少了 HBM 访问次数并提升了数据复用率，使 Attention 在实际 GPU 上从访存受限（memory-bound）推向更接近计算受限（compute-bound），从而获得显著加速。

> **精确等价性**：FlashAttention 在数学上与标准 Attention 完全等价（仅存在浮点舍入误差），属于精确重排而非近似计算。可运行 [FlashAttention.ipynb](https://github.com/datawhalechina/diy-llm/blob/main/docs/zh/chapter6/Flashattention.ipynb) 对比二者的计算结果差异。

<div align="center">
  <img src="./images/6-26注意力运行时间与显存对比.png" alt="左图：前向传播+反向传播的运行时间；右图：注意力内存使用情况。" width="800">
  <p><em>图26.注意力运行时间与显存对比</em></p>
</div>

结合图 26 可以看出 FlashAttention 在长序列场景下的显著优势：

- **显存占用（右图）**：随序列长度呈线性增长，比 PyTorch 标准精确注意力最多节省约 **20 倍**，甚至比线性近似方法 Linformer 还低约 **2 倍**。
- **运行时间（左图，纵轴为对数坐标）**：显著快于 PyTorch、Megatron 等精确注意力实现，仅在更长序列处才被 Linformer、Block-Sparse FlashAttention 等近似/稀疏方法反超（图中红圈交叉点）。

### 8.1 FlashAttention V1计算原理

设 $Q, K, V \in \mathbb{R}^{N \times d}$（$N$ 为序列长度，$d$ 为单头特征维度）。将 $Q$ 按行划分为 $T_r$ 块（下标 $i \in \{1, \dots, T_r\}$），将 $K, V$ 按行划分为 $T_c$ 块（下标 $j \in \{1, \dots, T_c\}$）。

支持因果掩码的 FlashAttention V1 前向计算核心流程如下：

```text
O = 0, l = 0, m = -inf                        # 在 HBM 中初始化所有 Q 块的输出与统计量
for j = 1 .. T_c:                             # 外循环：遍历 K, V 块
    load K_j, V_j from HBM to SRAM
    for i = 1 .. T_r:                         # 内循环：遍历 Q 块
        if causal and j > i:                  # 跳过未来 Key 块（Key 位置 > Query 位置）
            continue
        load Q_i, O_i, l_i, m_i from HBM to SRAM
        S_ij = Q_i @ K_j^T / sqrt(d)          # 形状 (B_r, B_c)
        if causal and i == j:
            apply causal mask to S_ij
        update m_i, l_i, O_i (online softmax) # 片上更新统计量与输出
        write updated O_i, l_i, m_i back to HBM
```

> **为什么 FlashAttention V1 要分块（Tiling）？**
> 直接计算 $Q K^T$ 会生成 $N \times N$ 的中间矩阵，序列较长时无法放入片上 SRAM，频繁往返 HBM 会成为主要瓶颈。分块将计算限制在 SRAM 可容纳的小块内，并配合流式 softmax 累加，在保持数值稳定与精确等价的同时大幅降低 HBM 访问量。

具体举例：

- 假设 $Q, K$ 的形状为 $1024 \times 512$。
- 将 $Q$ 按行分成 8 块（每块 $128 \times 512$），将 $K^T$ 按列分成 8 块（每块 $512 \times 128$）。
- 每次只在 SRAM 内计算一个 $128 \times 128$ 的子矩阵并累加结果，直至完成整个 $Q K^T$ 与 $Q K^T V$ 的计算。

### 8.2 online softmax

`online softmax` 与标准 softmax 在数学上完全等价，二者都完成全局归一化，区别在于计算组织方式。

它采用**流式（streaming）更新**：在逐块遍历注意力分数 tile 的过程中，动态维护当前行最大值 $m_i$ 与指数累加和 $l_i$，从而无需保存完整的 $N \times N$ 中间分数矩阵即可实现跨块全局归一化。

**online softmax 在 8.1 节 FlashAttention V1 单步更新中的计算过程：**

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

> **注**：在 8.3 节的 FlashAttention V2 中，由于 $O_i$ 全程留在片上寄存器中，可将除以 $l_i$ 推迟到整个 $K/V$ 循环结束后执行一次，省去每步乘除 $l_i$ 的非矩阵乘开销。

因此，`online softmax` 是 FlashAttention 在不显式构造完整注意力矩阵的前提下实现精确计算的关键组件。

---

### 8.3 FlashAttention V2：面向Tensor Core的并行优化

FlashAttention V1 通过分块与在线 softmax 解决了显存 IO 瓶颈，但在 A100 等现代 GPU 上仍未充分发挥 Tensor Core 的峰值算力。

具体而言，V1 采用**外层遍历 $K/V$ 块、内层遍历 $Q$ 块**的结构，带来三个瓶颈：

- **HBM 反复读写与非矩阵乘开销大**：每个 $Q_i$ 块的 $O_i, l_i, m_i$ 在内循环中反复读写 HBM，且每步都对 $O_i$ 乘除归一化因子 $l_i$，增加了低吞吐的标量/向量运算。
- **跨线程块并行度不足**：跨线程块仅沿 `batch × head` 维度切分，在长序列、小 batch 场景下难以填满全部 SM。
- **块内 split-K 引入共享内存归约**：线程块内将 $K/V$ 切分给不同 warp，各 warp 算出局部结果后必须经共享内存同步归约。

**FlashAttention V2 将循环顺序反转为 $Q$ 在外层、$K/V$ 在内层**，并从三个层面重构计算与并行：

1. **延迟归一化，减少非矩阵乘 FLOPs 与 HBM 写回**：未归一化输出累加器 $\tilde{O}_i$ 全程驻留片上寄存器，内循环不再乘除 $l_i$，仅在循环末端除以 $l_i$ 一次并写回 HBM（同时仅需保存对数和指数 $L_i = m_i + \log l_i$ 供反向传播使用）。
2. **沿 $Q$ 序列维度扩展跨块并行**：除 `batch` 和 `head` 外，将不同 $Q_i$ 块分配给不同线程块并行执行，大幅提高长序列小 batch 下的 SM 占用率。（注：推理解码 $Q$ 很短时沿 KV 维度跨块切分归约属于后续的 **Flash-Decoding**。）
3. **块内改用 split-Q 划分 warp**：将 $Q_i$ 切分给各 warp，所有 warp 共享读取同一批 $K_j, V_j$ 并独立累加各自输出行，彻底消除 warp 间共享内存归约通信。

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

**为什么这些改进能显著提速？**

- **算力剪刀差显著**：在 A100 上，FP16 Tensor Core 矩阵乘峰值高达 **312 TFLOPS**，而普通 FP32 非矩阵乘算力仅 **19.5 TFLOPS**（相差 **16 倍**）。减少每步的标量乘除能避免非矩阵乘拖慢整体执行。
- **硬件适配与分块设计**：A100 每 SM 的 L1 与共享内存合计 **192KB**（共享内存最高可配 **164KB**，单块上限 **163KB**）。V2 在兼顾寄存器占用率的前提下精细选取 $B_r, B_c$；例如序列长度 4096、头维度 128 时设 $B_r = 128, B_c = 128$，恰好适配 Tensor Core 指令粒度。

> **关键过渡**：SM 占用率高并不等同于计算单元满载——若数据加载与计算之间存在同步等待，Tensor Core 仍会出现空闲。这正是 FlashAttention V3 引入异步流水线的直接动机。

**性能表现**：

- **速度提升**：在 A100（序列长度 512–16k）上，V2 相比 V1 平均加速 **1.7–2.0 倍**，相比 PyTorch 标准实现加速 **8–10 倍**。
- **显存占用**：与 V1 一致仍为 $O(N \cdot d)$，计算效率提升使单卡 40GB A100 可稳定训练 **32k** 长度序列。
- **工程影响**：V2 已被 Llama 2、GPT-4 等现代大模型训练与推理系统广泛采用或借鉴，也为 H100 上的 V3 奠定了基础。

---

### 8.4 FlashAttention V3：异步与低精度优化

FlashAttention V2 在 A100 上已接近 Tensor Core 利用上限，但 **H100（Hopper）** 架构带来了三项关键新特性：**异步执行模型**、**WGMMA（Warpgroup Matrix Multiply-Accumulate）指令**以及**原生 FP8 支持**。

V3 并非改变 V2“$Q$ 在外、$K/V$ 在内”的循环顺序，而是在 V2 并行框架上重构底层执行机制，将其组织为**生产者–消费者异步流水线**：

- **数据搬运与计算解耦**：利用 Hopper 的 **TMA（Tensor Memory Accelerator）** 异步将数据从全局显存加载到共享内存，与 Tensor Core 计算解耦。
- **跨 warpgroup 流水线重叠**：消费者 warpgroup 计算当前块的同时，生产者 warpgroup 预取下一块数据，大幅消除 SM 等待数据的空闲周期。

以下是简化的双缓冲异步流水线核心结构（完整逐行更新见下方折叠块）：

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

**1. 异步 WGMMA 与 Warp 专精**

**WGMMA** 将 4 个 warp 组织为 128 线程的 **warpgroup**，在硬件层面原生支持异步矩阵乘累加。

结合生产者 TMA 预取、消费者 WGMMA 计算与多级流水线，V3 在 H100 上将 FP16 计算利用率从 **V2 的约 35% 提升至约 75%（最高约 740 TFLOPS）**。

**2. 原生 FP8 与混合精度稳定性**

H100 第 4 代 Tensor Core 的 FP8 峰值算力为 FP16 的 2 倍（H100 SXM：FP8 约 **1979 TFLOPS** vs FP16 约 **989 TFLOPS**）。为兼顾高吞吐与数值稳定，V3 采用精细的混合精度策略：

- **FP8 矩阵乘 + FP32 累加**：$QK^T$ 与 $PV$ 均以 FP8 在 Tensor Core 执行，并用 **FP32 累加器**累加（Hopper FP8 WGMMA 支持 FP32/FP16 累加，不支持 BF16 累加）。
- **FP32 Softmax 保护**：将易溢出的指数与除法提升到 FP32 完成，随后将权重 $P$ 量化为 FP8 参与 $PV$，最终输出按需写回 BF16/FP16。
- **按块动态缩放因子**：针对 FP8 较窄的数值范围（E4M3 约 ±448，E5M2 约 ±57344），在 $QK^T$ 前按 tile 动态计算并在流水线中传递缩放因子，使 FP8 精度接近 FP16。

**3. 块布局与寄存器精细控制**

- **适配 H100 SMEM 与 WGMMA 形状**：H100 单 SM 的 L1/共享内存为 **256KB**（共享内存最高可配 **228KB**，大于 A100 的 164KB；寄存器文件同为 256KB）。V3 调整 $B_r, B_c$ 以匹配 WGMMA 形状 `m64nNkK`（$M=64$，$N$ 为 8 的倍数，$K=16$ 对应 FP16/BF16 或 $32$ 对应 FP8）。
- **Bank 对齐配置**：在序列长度 8192、头维度 128 的典型配置下设 $B_r = 128, B_c = 64$，使每个 warpgroup 的矩阵乘恰好对齐共享内存 bank。
- **避免寄存器溢出（Register Spilling）**：尽量将 $m_i, l_i, O_i$ 的部分累加驻留在寄存器内，防止溢出到物理上位于片外显存的本地内存（Local Memory，一旦 L1/L2 未命中代价极高）。

**性能表现**：

- **计算效率**：H100 SXM 上 FP16 最高达约 **740 TFLOPS（~75% 峰值利用率）**，FP8 吞吐接近 **1.2 PFLOPS（~60% 峰值利用率）**。
- **速度提升**：同为 FP16 时较 V2 加速 **1.5–2.0 倍**；启用 FP8 后进一步接近 1.2 PFLOPS。
- **超长上下文**：128k–1M 序列上保持高吞吐，单卡 H100 80GB 可稳定训练 **256k** 长度模型，支撑工业界 100k–1M 上下文窗口落地。

**FlashAttention V1 → V2 → V3 演进对比**

| 对比维度 | FlashAttention V1 | FlashAttention V2 | FlashAttention V3 |
| :--- | :--- | :--- | :--- |
| **循环顺序** | 外层 $K, V$ 块，内层 $Q$ 块 | 外层 $Q$ 块，内层 $K, V$ 块 | 延续 V2（外 $Q$ 内 $K, V$）+ 异步多级环形流水线 |
| **并行粒度** | 跨块仅沿 `batch × head`；块内 split-K（需 SMEM 归约） | 跨块增加 $Q$ 序列维度；块内改 split-Q（消除归约） | 生产者/消费者 warpgroup 分离（128 线程 WGMMA + TMA） |
| **核心瓶颈与突破** | 突破 HBM IO 瓶颈，显存降至 $O(N \cdot d)$，但算力利用率偏低 | 延迟归一化降 non-matmul FLOPs，显著提升并行度 | 解耦搬运与计算消除等待，引入 FP8 混合精度与动态缩放 |
| **H100 / 典型利用率** | 奠定 IO-aware 精确注意力基础 | A100 较 V1 快 1.7–2.0×；H100 FP16 利用率约 **35%** | H100 FP16 利用率约 **75%**（~740 TFLOPS）；FP8 约 **1.2 PFLOPS** |

> **核心结论**：FlashAttention 的三代演进可以一句话概括——从 **V1 解决 IO 瓶颈**，到 **V2 提升并行调度与 GPU 利用率**，再到 **V3 实现计算与访存异步重叠、让 SM 始终满载**。

---

## 9 PagedAttention

<div align="center">
  <img src="./images/6-27连续KV缓存的显存浪费.png" alt="传统KV Cache分布" width="800">
  <p><em>图27.连续KV缓存的显存浪费</em></p>
</div>

在传统的 KV Cache 管理方式中，系统通常为每个请求预先分配一段逻辑上连续的缓存空间，用于存储历史生成的 Key/Value 状态。由于实际生成长度难以预先得知，静态预分配会带来两类显存碎片：

- **内部碎片（Internal Fragmentation）**：预留空间大于实际生成长度，造成已分配却未使用的显存浪费。
- **外部碎片（External Fragmentation）**：不同请求生命周期与释放时间各异，显存中散落大量零散空闲块；即使总空闲容量充足，也找不到足够大的连续空间来满足新请求。

<div align="center">
  <img src="./images/6-28KV缓存显存利用率对比.png" alt="显存占用分析" width="800">
  <p><em>图28.KV缓存显存利用率对比</em></p>
</div>

这些碎片会严重拉低 HBM 的实际利用率。为从系统层面缓解上述显存碎片问题，**PagedAttention** 借鉴操作系统的**分页机制（Paging）**，将 KV Cache 拆分为固定大小的页面（Page），并通过页表完成间接地址映射，使逻辑连续的 KV 存储不再依赖物理连续内存。

### 9.1 PagedAttention 原理分析

在标准自回归（AR）推理中，每生成一个新 token，都会将其对应的 $K, V$ 按时间顺序追加至 KV Cache。

为满足 CUDA kernel 的连续访存与合并访存（memory coalescing）需求，传统实现将 KV Cache 组织为连续张量并按最大序列长度预分配。然而，各请求实际生成长度差异巨大，且 GPU 显存分配器难以低代价完成动态扩容与重排，导致严重的内外部碎片。

例如，假设每次请求都按最大长度 **2048 个 token** 预留连续物理空间：

$$
[ K_1 | K_2 | K_3 | ... | K_{2048} ]
$$

当同时处理三个长度各异的请求时：

```text
请求 A：128 token
请求 B：1024 token
请求 C：300 token
```

两类碎片问题立刻暴露：

- **内部碎片**：每个请求都提前占用了 2048 长度的连续空间，例如请求 C 实际仅用 300 token，白白浪费了 **1748 个 token** 的容量。
- **外部碎片**：显存中残留大量不连续的小块空闲区域，难以拼凑出可供新请求使用的整块连续显存。

vLLM 提出的 **PagedAttention** 将“静态连续存储”改造为“**动态分页管理**”：核心思路是把 KV Cache 切分为固定大小的块（**Page**，例如每 Page 容纳 16 个 token 的 KV），并通过**页表（Block Table）**将逻辑连续的 token 映射到物理上不必相邻的存储块。

例如，三个逻辑连续的 token 段（1–16、17–32、33–48）可通过页表分别映射到物理块 `Block 7`、`Block 2` 和 `Block 19`，无需在物理地址上连续。

在 Attention 计算时，系统只需按页表逐块寻址即可保证正确的逻辑顺序，无需连续物理内存：

```text
for each block:
    查页表 -> 找到对应物理 block -> 读取 KV
```

更重要的是，内存分配完全**按需动态进行**——随着请求生成的 token 增长，逐步为其分配新 Page，从“以请求为单位的静态圈地”转变为“以块为单位的动态分配”。仍以生成 **300 token**、每 Page 容纳 **16 token** 为例：

- 所需 Page 数：$300 / 16 = 18.75$，向上取整需 **19 个 Page**；
- 实际分配空间：$19 \times 16 = 304$ 个 token 容量；
- 显存浪费：仅 $304 - 300 = 4$ 个 token（对比传统 2048 预分配浪费的 **1748 个 token**），显著提升同卡并发吞吐。

用餐场景可以做一个直观类比：

- **标准 AR（按次收费的满汉全席）**：无论食量多少，都必须按 2048 道菜占位；吃 300 道离开后，剩下 1748 道的空间无法回收复用。
- **PagedAttention（按需取餐的自助餐）**：每 16 个 token 是一盘菜，吃完再取下一盘，空盘可立即回收供其他请求使用。

因此，传统 AR 的浪费规模为 $O(\text{max\_seqlen})$，而 PagedAttention 将浪费严格控制在 $O(\text{page\_size})$ 级别。其寻址抽象与 vLLM 源码级映射链路如下：

```text
抽象模型：虚拟地址 -> 页表 -> 物理地址
vLLM 映射：请求 ID + Token 偏移量 -> 逻辑块索引 -> Block Table 检索 -> 物理内存基址 -> 偏移读取
```

---

### 9.2 FlashAttention 与 PagedAttention 的对比

尽管 FlashAttention 与 PagedAttention 都旨在提升大模型注意力性能，但二者的优化维度截然不同：

- **FlashAttention（“算得更快”）**：算子级微观优化，通过分块计算（Tiling）与在线 Softmax 避免物化 $QK^T$，显著减少 HBM 与 SRAM 之间的数据往返。
- **PagedAttention（“存得更高效”）**：系统级宏观设计，不改变 Attention 数学公式，而是以分页和 Block Table 解耦 KV Cache 的逻辑与物理顺序，消除显存碎片并支撑动态批处理。

下表从关键维度系统对比二者差异：

| 对比维度 | FlashAttention | PagedAttention |
| :--- | :--- | :--- |
| **优化目标** | 降低单次前向/反向的 HBM IO 复杂度（算得更快） | 消除 KV Cache 显存碎片、提升显存利用率（存得更高效） |
| **优化粒度** | 算子级微观优化（micro-level），作用于 Attention Kernel 本身 | 系统级宏观设计（macro-level），管理 KV Cache 全生命周期 |
| **作用阶段与架构** | 训练与推理均适用；编码器与解码器均可使用 | 基本仅适用于推理阶段；主要面向带 KV Cache 的自回归解码（常见于 decoder-only，亦可扩展至 encoder-decoder 的解码器端） |
| **显存与吞吐收益** | 避免存储 $O(N^2)$ 注意力矩阵，显存降至 $O(N \cdot d)$，降低单次算子延迟 | 显存浪费从 $O(\text{max\_seqlen})$ 降至 $O(\text{page\_size})$，大幅提升并发吞吐 |

**协同使用与工程适配**

在实际推理框架中，二者通常**协同使用**以兼顾单请求延迟与整体吞吐量。但需要注意，PagedAttention 通过页表间接寻址引入了非连续的 KV 物理布局，可能打破 FlashAttention 对连续内存访问与合并访存（memory coalescing）的假设。

> **核心结论**：联合部署时，FlashAttention kernel 通常需要以 **page 为最小 streaming 计算单元**进行适配，或使 `block_size` 与 `tile_size` 相近，从而在享受零碎片显存管理的同时维持高共享内存利用率与访存效率。

## 10 总结与测试题

### 10.1 课程总结

本章围绕大模型训练与推理的底层硬件加速器及核心优化方法展开：

- **硬件架构与执行/存储模型**：从 GPU 起源与 CPU 差异出发，以 A100 为例剖析了 Block → Warp → Thread 执行模型、SM 与 CUDA/Tensor Core 分工、四级分层存储体系，并对比了 TPU 的脉动阵列与编译驱动范式。
- **通用 GPU 性能优化技术**：结合算力与内存带宽剪刀差及 Roofline 模型，系统梳理了减少分支发散、低精度与混合精度、算子融合、重计算、访存合并和分块（Tiling）等关键方法。
- **注意力专项优化**：深入解析了 FlashAttention V1→V2→V3 在 IO 压缩、并行调度与异步低精度流水线上的演进，以及 PagedAttention 通过分页管理消除 KV Cache 碎片并协同加速推理的系统设计。

> **核心思想**：高效利用硬件的本质，在于让算法的计算组织与数据访问方式深度适配硬件架构，在算力、存储容量与数据搬运开销之间取得最佳平衡。

---

### 10.2 测试题

1. 为什么GPU上的线程块不能依赖跨块同步？warp发散会带来什么代价？

2. Roofline模型的横轴和纵轴是什么？算术强度高是否必然更快？

3. 低精度训练为什么通常需要混合精度和数值检查？

4. 算子融合、重计算和Tiling分别减少或增加了什么成本？

5. FlashAttention和PagedAttention解决的问题有什么不同？分页布局会带来哪些额外开销？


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
