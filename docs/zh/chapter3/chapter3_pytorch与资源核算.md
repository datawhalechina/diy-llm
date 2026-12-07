# 第 3 章 pytorch 与资源核算

上一章讨论了分词（Tokenization），本章深入**模型训练机制**：先通过简单线性模型掌握所有深度学习训练通用的“原语”（Primitives），暂不涉及 Transformer 架构。

## 1 本章学习目标

学习完本章，应该能够理解这些内容：
- **机制（Mechanics）：** 掌握 PyTorch 的基础操作（自底向上：张量 -> 构建模型 -> 优化器 -> 训练循环）。
- **思维模式（Mindset）：** 养成**资源核算**的习惯。你需要清楚每一行代码消耗了多少内存（GB）和算力（FLOPs）。
- **直觉（Intuitions）：** 理解为什么大模型需要特定的硬件和算法优化。

## 2 为什么需要资源核算？

大模型训练的资源消耗直接对应时间与成本，下面通过两个实际估算问题切入：

### 2.1 场景一：时间估算

> **问题：** 假设你是一个 AI 工程师，老板问你：“在 1024 张 H100 显卡上，训练一个 70B（700亿参数）的模型，数据量是 15T（15万亿 tokens），大概要多久？”

实测可能需要数天甚至数月，因此必须学会“Napkin math”（餐巾纸快速估算）。

**第一步：计算总工作量**

训练本质上是执行大量浮点运算（FLOPs, Floating Point Operations），经验公式为：

$$总计算量 \approx 6 \times \text{参数量} \times \text{Token数量}$$

> 为什么是 **6** 倍？
> *   **前向传播 (Forward Pass):** 计算一次约为 $2 \times$ 参数量（乘法+加法）。
> *   **反向传播 (Backward Pass):** 计算梯度约为前向传播的 2 倍工作量，即 $4 \times$ 参数量。

代入数据：

$$6 \times (70 \times 10^9) \times (15 \times 10^{12}) \approx 6.3 \times 10^{24} \text{ FLOPs}$$

**第二步：计算硬件算力**

查阅 [NVIDIA H100 的白皮书](https://www.nvidia.com/en-sg/data-center/h100/)，其 FP16/BF16 的峰值算力约为 **1979 TFLOPS**（每秒万亿次浮点运算）。

<div align="center">
  <img src="./images/3-1-H100数值细览.png" alt="H100 数值细览" width="800">
  <p><em>图 1. H100 数值细览</em></p>
</div>

注意：1979 TFLOPS 是启用稀疏（Sparsity）时的理论峰值；训练普通稠密模型（如 LLaMA-1~3、Qwen3 等）时峰值减半，约 **990 TFLOPS**。

<div align="center">
  <img src="./images/3-2-H100性能明细.png" alt="H100 性能明细" width="800">
  <p><em>图 2. H100 性能明细</em></p>
</div>

> **关于半结构化稀疏剪枝**：
> - **H100 加速的是半结构化（细粒度结构化）稀疏**：通常按 50% 稀疏度记作 $N:M$ 稀疏，即每 $M$ 个连续权重中**至多保留 $N$ 个非零值**、剪掉至少 $M-N$ 个（常见如 2:4、4:8、8:16；NVIDIA Ampere/Hopper Sparse Tensor Core 原生加速 **2:4**）。
> - **与非结构化剪枝对比**：非结构化剪枝灵活度更高、同稀疏度下精度通常更好，但因非零元素不规则、访存不连续，在通用 GPU 上的**硬件加速性能（实际运行速度）**往往更差。

<div align="center">
  <img src="./images/3-3-剪枝方法介绍.png" alt="剪枝方法介绍" width="800">
  <p><em>图 3. 剪枝方法介绍</em></p>
</div>

受软硬件开销限制，实际**模型算力利用率（MFU, Model FLOPs Utilization）**通常仅 30%–60%，这里取 50% 估算：

- 单卡实际算力 $\approx (990 \times 10^{12}) \times 0.5 \approx 5 \times 10^{14} \text{ FLOPS}$
- 1024 张卡总算力 $\approx 5 \times 10^{17} \text{ FLOPS}$。

**第三步：得出结果**

$$ \text{时间} = \frac{\text{总工作量}}{\text{总算力}} = \frac{6.3 \times 10^{24}}{5 \times 10^{17}} \approx 1.26 \times 10^7 \text{ 秒} \approx \textbf{146 天} $$

即便全程不中断也需近五个月，可见系统优化的必要性。

### 2.2 场景二：内存估算

> **问题：** 在 8 张 H100 GPU 上，使用 AdamW 优化器（朴素实现，即所有数据都用 float32 存储，没有混合精度或压缩），你能训练的最大模型参数量是多少？

8 张 80GB H100 共 640GB 显存，按 FP32 每参数 4 字节算似乎能放 160B 参数？**错！**

训练时显存除**参数**外，还需存储**梯度**和**优化器状态**（如 AdamW 需为每个参数保存一阶矩与二阶矩估计），FP32 下合计每参数 **16 字节**：

| 显存组成 | 精度与说明 | 每参数占用 |
| :--- | :--- | :--- |
| **参数（Parameters）** | 模型可学习权重（FP32） | **4 bytes** |
| **梯度（Gradients）** | 反向传播计算的参数梯度（FP32） | **4 bytes** |
| **优化器状态（Optimizer States）** | AdamW 一阶矩与二阶矩（2 × FP32） | **8 bytes** |
| **静态显存合计** | 不含激活值 | **16 bytes** |

$$ \text{最大参数量} = \frac{640 \times 10^9 \text{ bytes}}{16 \text{ bytes/param}} \approx \textbf{400 亿 (40B)} $$

> **重要前提**：上述计算忽略了**激活值**（前向传播各层产生的中间结果，大小取决于 batch size 和序列长度），因此 40B 只是**理论上界**，实际可训练规模更小。

## 3 张量 (Tensors)

### 3.1 张量基础

张量是深度学习存储一切的基本单元——数据（data）、模型参数（parameters）、梯度（gradients）、优化器状态（optimizer state）和激活值（activations）均以张量形式存在。

> **参考与实例**：详见 [PyTorch docs on tensors](https://pytorch.org/docs/stable/tensors.html)。例如，[DeepSeek V3.2](https://arxiv.org/abs/2512.02556) 的所有权重都以张量形式存放在模型文件中（见 [DeepSeek V3.2 on HuggingFace](https://huggingface.co/deepseek-ai/DeepSeek-V3.2?show_file_info=model.safetensors.index.json)）。

**创建方式**

```python
x = torch.tensor([[1., 2, 3], [4, 5, 6]])  # 从 Python 列表创建
x = torch.zeros(4, 8)                      # 4x8 全 0 矩阵
x = torch.ones(4, 8)                       # 4x8 全 1 矩阵
x = torch.randn(4, 8)                      # 4x8 标准正态分布随机数

# 分配但不初始化，再按需自定义初始化（如截断正态分布，仅保留 [-2, 2] 区间内的值）
x = torch.empty(4, 8)
nn.init.trunc_normal_(x, mean=0, std=1, a=-2, b=2)
```

**张量的秩（Rank）**

张量的秩即维度数；在 Transformer 中，注意力特征常以 4 维张量 `(B, S, H, D)` 表示：

```python
# 低维张量：秩 1（向量）、秩 2（矩阵）、秩 3
v = torch.zeros(4)           # shape = (4,)
m = torch.zeros(4, 8)        # shape = (4, 8)
t = torch.zeros(4, 8, 2)     # shape = (4, 8, 2)

# Transformer 常见秩 4 张量：(Batch, Sequence, Heads, HeadDim)
B, S, H, D = 32, 16, 16, 64
x = torch.zeros(B, S, H, D)  # shape = (32, 16, 16, 64)
```

### 3.2 张量的操作

**张量视图（view）**

视图操作只改元数据、不复制底层数据，因此修改原张量会同步影响视图：

```python
x = torch.tensor([[1., 2, 3], [4, 5, 6]])

# 以下操作均为零拷贝视图（不复制底层数据）
y = x[0]               # 第 0 行
y = x[:, 1]            # 第 1 列
y = x.view(3, 2)       # 重塑为 3x2
y = x.transpose(1, 0)  # 转置

assert same_storage(x, y)  # 底层存储相同

# 修改原张量会同步影响视图
x[0][0] = 100
assert y[0][0] == 100
```

视图在内存中未必连续（Contiguous）。例如 `transpose` 会打乱步长，直接 `.view()` 会报错，必须先 `.contiguous()` 复制到连续内存：

```python
x = torch.tensor([[1., 2, 3], [4, 5, 6]])
y = x.transpose(1, 0)
assert not y.is_contiguous()  # 转置后内存不再连续

# 1. 对非连续张量直接调用 view() 会触发 RuntimeError
try:
    y.view(2, 3)
except RuntimeError as e:
    assert "view size is not compatible with input tensor's size and stride" in str(e)

# 2. 先调用 contiguous() 复制到新的连续内存，再重塑
y = y.contiguous().view(2, 3)
assert not same_storage(x, y)  # 已分配新存储
```

| 操作类型 | 代表 API | 是否复制底层数据 | 连续性与注意事项 |
| :--- | :--- | :--- | :--- |
| **零拷贝视图** | `x[0]`、`x[:, 1]`、`view()`、`transpose()` | **否**（共享 Storage） | 修改原张量同步影响视图；`transpose` 会导致**非连续** |
| **触发拷贝** | `contiguous()`、`clone()` | **是**（分配新内存） | 将非连续张量重排为连续内存，之后方可调用 `view()` |

**逐元素操作（Element-wise Operations）**

逐元素操作对每个元素独立施加运算，返回同形状张量（不涉及行列交互）：

```python
x = torch.tensor([1, 4, 9])

# 幂、开方与平方根倒数（rsqrt = reciprocal of sqrt）
assert torch.equal(x.pow(2), torch.tensor([1, 16, 81]))
assert torch.equal(x.sqrt(), torch.tensor([1, 2, 3]))
assert torch.equal(x.rsqrt(), torch.tensor([1, 1/2, 1/3]))

# 基本算术运算
assert torch.equal(x + x, torch.tensor([2, 8, 18]))
assert torch.equal(x * 2, torch.tensor([2, 8, 18]))
assert torch.equal(x / 0.5, torch.tensor([2, 8, 18]))
```

三角矩阵操作 **`tril`**（下三角）与 **`triu`**（上三角）常用于构造语言模型的**因果注意力掩码（causal attention mask）**：

- **下三角 `tril()`**：按主流约定（注意力矩阵 `A[i, j]` 中行 $i$ 为 query、列 $j$ 为 key），因果性要求 query $i$ 只能关注 $j \le i$（不偷看未来），非零区域恰好为**下三角（含对角线）**。
- **上三角 `triu()`**：若行列约定相反（行=key、列=query）则呈上三角；也可用 `triu(1)` 构造严格上三角再取反，等价得到下三角掩码。

```python
# 下三角（含对角线）：第 i 个词只能看到第 0..i 个词
causal_mask = torch.ones(3, 3).tril()
# [[1, 0, 0],
#  [1, 1, 0],
#  [1, 1, 1]]

# 上三角（含对角线）
upper = torch.ones(3, 3).triu()
# [[1, 1, 1],
#  [0, 1, 1],
#  [0, 0, 1]]

# 严格上三角（不含对角线），取反后同样等价于因果掩码
strict_upper = torch.ones(3, 3).triu(1)
# [[0, 1, 1],
#  [0, 0, 1],
#  [0, 0, 0]]
```

**矩阵乘法（Matrix Multiplication）**

矩阵乘法是神经网络（全连接、卷积、注意力等）最核心的计算操作：$(M \times K) \times (K \times N) \to (M \times N)$。

```python
# 基本 2D 矩阵乘法
x = torch.ones(16, 32)  # 16x32 输入矩阵
w = torch.ones(32, 2)   # 32x2 权重矩阵
y = x @ w               # 结果：16x2 矩阵
assert y.size() == torch.Size([16, 2])
```

实际训练中通常按批次（batch）和序列（sequence）并行处理：

<div align="center">
  <img src="./images/3-4-矩阵乘法.png" alt="矩阵乘法" width="800">
  <p><em>图 4. 矩阵乘法</em></p>
</div>

PyTorch 会自动保留 `x` 的前导维度（如 `batch`、`sequence`），仅对最后两维执行矩阵乘法：

```python
x = torch.ones(4, 8, 16, 32)  # [批大小, 序列长度, 样本特征, 特征维度]
w = torch.ones(32, 2)         # 权重矩阵
y = x @ w                     # 仅最后两维相乘，前导维度自动保留
assert y.size() == torch.Size([4, 8, 16, 2])
```

### 3.3 使用 Einops 库对张量操作进行优化

原生 PyTorch 的 `.view()` 和 `.transpose(-2, -1)` 依赖位置索引，维度较多或新增 `heads` 维度时极易写错。推荐组合：**用 `jaxtyping` 命名维度，用 `einops` 显式操作维度**。

**用 jaxtyping 命名维度**

```python
from jaxtyping import Float

# 传统方式：仅靠注释说明维度，增删维度时容易出错
x_raw = torch.ones(2, 2, 1, 3)  # batch seq heads hidden

# jaxtyping：在类型注解中显式命名每个维度
x: Float[torch.Tensor, "batch seq heads hidden"] = torch.ones(2, 2, 1, 3)

# 注意：Python 类型注解默认不强制校验，以下形状不符的代码运行时不会报错
y: Float[torch.Tensor, "batch seq hidden"] = torch.randn(100, 5)
```

> **工程价值**：虽然运行时不强制校验，但 `jaxtyping` 让维度契约一目了然；配合静态类型检查器可校验基础类型（如 `torch.Tensor`），若结合 `beartype` / `typeguard` 等运行时检查器，还可在运行阶段自动捕获维度不匹配与维度名拼写错误。

**Einops 三大核心操作速览**

| 操作 | 替代的原生写法 | 核心优势 |
| :--- | :--- | :--- |
| **`einsum`** | `x @ y.transpose(-2, -1)` | 按维度名做乘法与求和，用 `...` 通配任意前导维度 |
| **`reduce`** | `x.mean(dim=-1)` | 显式写出被消去的维度名与聚合方式（`mean` / `sum` / `max`） |
| **`rearrange`** | `view()` + `transpose()` | 按语义直接拆分或合并维度（如多头注意力拆合 `heads`） |

**1. `einops.einsum`：按维度名做矩阵乘与求和**

未出现在输出中的维度（如下例中的 `hidden`）会按爱因斯坦求和约定自动求和；用 `...` 还可通配任意前导维度（如 `(device, batch)`），天然支持广播：

```python
from einops import einsum

x: Float[torch.Tensor, "batch seq1 hidden"] = torch.ones(2, 3, 4)
y: Float[torch.Tensor, "batch seq2 hidden"] = torch.ones(2, 3, 4)

# 传统写法：依赖位置索引 -2, -1
z = x @ y.transpose(-2, -1)

# Einops 写法：语义清晰，hidden 自动求和
z = einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")

# 用 ... 通配任意前导维度，天然支持广播
z = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")
```

**2. `einops.reduce`：按维度名做聚合归约**

显式指定被聚合掉的维度与聚合方式（`"mean"`、`"sum"`、`"max"` 等），比 `dim=-1` 语义更清晰：

```python
from einops import reduce

x: Float[torch.Tensor, "batch seq hidden"] = torch.ones(2, 3, 4)

# 传统写法 vs Einops 写法
y = x.mean(dim=-1)
y = reduce(x, "... hidden -> ...", "mean")
```

**3. `einops.rearrange`：拆分与合并多头维度**

例如 `total_hidden = 8` 实际由 `heads = 2` 与 `hidden1 = 4` 扁平化而来，完整流程为“拆分（需指定 `heads=2` 消除歧义）→ 线性变换 → 合并”：

```python
from einops import einsum, rearrange

x: Float[torch.Tensor, "batch seq total_hidden"] = torch.ones(2, 3, 8)
w: Float[torch.Tensor, "hidden1 hidden2"] = torch.ones(4, 4)

# 1. 拆分 total_hidden -> (heads, hidden1)，指定 heads=2 消除歧义
x = rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)

# 2. 对每个 head 的 hidden1 维度做矩阵乘法
x = einsum(x, w, "... hidden1, hidden1 hidden2 -> ... hidden2")

# 3. 合并回扁平维度 (heads, hidden2) -> total_hidden
x = rearrange(x, "... heads hidden2 -> ... (heads hidden2)")
```

更多用法参见 [Einops tutorial](https://einops.rocks/1-einops-basics/)。

## 4 内存（Memory）

张量的内存占用 = **元素数量** × **单元素字节数（数据类型）**。

### 4.1 浮点类型

选择浮点精度本质是在**显存占用、计算速度与数值稳定性**之间做权衡，下表汇总了 LLM 训练与推理中最常见的五种浮点格式：

| 格式 | 字节 / 位结构 | 动态范围与特点 | 典型用途 |
| :--- | :--- | :--- | :--- |
| **FP32** | **4 B**（1+8+23） | 精度高、范围大，显存为 16 位的 **2×** | 主权重（Master Weights）、优化器状态 |
| **FP16** | **2 B**（1+5+10） | 范围窄、易上/下溢，需 **Loss Scaling** | V100 等旧卡混合精度训练 |
| **BF16** | **2 B**（1+8+7） | 与 FP32 同动态范围、**免 Loss Scaling** | **当前 LLM 训练主流**（前/反向 GEMM、激活值） |
| **FP8** | **1 B**（E4M3 / E5M2） | 极致显存压缩与吞吐，需分块缩放 | 推理量化、Hopper / Blackwell 超大规模预训练 |
| **NVFP4** | **0.5 B**（E2M1） | 16 种编码（15 值），块共享 scale | 推理量化、前沿 4-bit 训练（如 Nemotron 3 Super） |

下面逐一拆解各格式的位布局与工程细节：

1. **Float32（FP32 / 单精度浮点数）**

<div align="center">
  <img src="./images/3-5-fp32.png" alt="单精度浮点数" width="800">
  <p><em>图 5. 单精度浮点数</em></p>
</div>

- **规格**：4 字节（32 bits = 1 符号位 + **8 指数位** + 23 尾数位），PyTorch 默认类型。
- **优缺点**：精度高、动态范围大、训练最稳定；但显存是 16 位格式的 2 倍，且在现代 GPU 上的吞吐远低于低精度。
- **用途**：存储**主权重（Master Weights）**与**优化器状态（Optimizer States）**，防止累积更新因精度不足导致不收敛。

> 参考：[Wikipedia — Single-precision floating-point format](https://en.wikipedia.org/wiki/Single-precision_floating-point_format)

2. **Float16（FP16 / 半精度浮点数）**

<div align="center">
  <img src="./images/3-6-fp16.png" alt="半精度浮点数" width="800">
  <p><em>图 6. 半精度浮点数</em></p>
</div>

- **规格**：2 字节（16 bits = 1 符号位 + **5 指数位** + 10 尾数位）。
- **优缺点**：显存减半、计算更快，但**动态范围太窄**——5 位指数极易上溢为 `Inf` 或下溢为 `0`（如 `1e-8` 直接归零导致梯度消失）。
- **用途**：上一代 GPU（如 V100）混合精度训练的主流，必须配合**损失缩放（Loss Scaling）**防溢出；如今在 LLM 训练中正被 BF16 取代。

> 参考：[Wikipedia — Half-precision floating-point format](https://en.wikipedia.org/wiki/Half-precision_floating-point_format)

3. **BFloat16（BF16 / Brain Floating Point）**

<div align="center">
  <img src="./images/3-7-bf16.png" alt="BF16" width="800">
  <p><em>图 7. BF16</em></p>
</div>

- **规格**：2 字节（16 bits = 1 符号位 + **8 指数位** + 7 尾数位），由 Google Brain 专为深度学习设计。
- **核心设计**：截断 FP32 尾数而保留全部 8 位指数——**牺牲尾数精度换取与 FP32 相同的动态范围**。神经网络对小数后几位不敏感，却极怕溢出/下溢（`NaN` 或归零），因此 BF16 兼顾 16 位显存与 A100/H100 的高吞吐，且**无需 Loss Scaling** 即可稳定训练。
- **用途**：**当前 LLM 训练的绝对主流**，广泛用于前向/反向矩阵乘法与**激活值（Activations）**存储。

> 参考：[Wikipedia — Bfloat16 floating-point format](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format)

4. **FP8（8 位浮点数）**

<div align="center">
  <img src="./images/3-8-fp8.png" alt="8位浮点数" width="800">
  <p><em>图 8. 8位浮点数</em></p>
</div>

- **规格**：1 字节（8 bits），常见变体为 **E4M3**（4 指数 + 3 尾数，精度稍高）与 **E5M2**（5 指数 + 2 尾数，范围更大）。
- **硬件支持**：NVIDIA Hopper（H100）、Ada Lovelace（如 RTX 4090、L40S）及后续 Blackwell 架构原生支持 FP8 矩阵乘法（训练常配合 Transformer Engine 使用），提供极致的显存压缩与计算吞吐。
- **用途**：既用于推理量化，也已成功应用于超大规模预训练——通过细粒度分块缩放（fine-grained scaling）与关键算子高精度累积等混合精度框架，FP8 已能稳定训练数千亿参数模型（如 DeepSeek-V3 相对 BF16 基线的相对损失误差始终低于 0.25%）。

5. **FP4 / NVFP4（4 位浮点）**

- **编码与数值**：2025 年，NVIDIA 推出 [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)，每个值仅 4 bits，采用 E2M1 格式，共 **16 种编码**（$2^4 = 16$，对应 **15 个**不同数值，含 `-0.0` 和 `+0.0` 两个有符号零）：
  `-6, -4, -3, -2, -1.5, -1.0, -0.5, -0.0, +0.0, 0.5, 1.0, 1.5, 2, 3, 4, 6`
- **块缩放（Block Scaling）**：仅靠这 16 种编码无法有效训练。NVFP4 将数据划分为 **block**，每块共享一个缩放因子（scale factor）以整体平移量级——单个值因此拥有超过 4 bits 的动态范围，代价是同一 block 内相邻值的比值仍受限于 4 bits（无法一大一小共存）。
- **训练 vs 推理**：推理时可将 BF16 权重量化到 1–2 bits，但 1-bit 训练语言模型仍极困难（Percy 直言尚未见到可信的 1-bit 训练）；不过 4-bit 训练已逐步落地，如 2026 年的 **Nemotron 3 Super**（[技术报告](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf)）即基于 NVFP4 训练。
- **底层实现**：这类底层精度操作通常由 NVIDIA 软件栈在底层（`under the hood`）自动完成，而非手动调用 `tensor.fp4()`。

> **硬件趋势**：现代 GPU 的算力优化已转向 BF16 乃至 FP8，继续使用 FP32 训练会显著拖慢速度。

### 4.2 张量在内存中的存储机制

PyTorch 张量由两部分组成：**元数据**（形状 `size`、步长 `stride`、数据类型 `dtype`、偏移量 `storage offset`）与存放实际字节数据的连续一维**存储区（Storage）**。

多个张量（如各类视图）可共享同一块底层存储区，并可通过公开 API `tensor.untyped_storage()` 访问（PyTorch 2.x 仅弃用了按数据类型区分的旧 `TypedStorage` 类，保留了统一的 `torch.UntypedStorage`）。以一个 4×4 张量为例：

```python
x = torch.tensor([
    [0., 1, 2, 3],
    [4, 5, 6, 7],
    [8, 9, 10, 11],
    [12, 13, 14, 15],
])
```

NumPy 与 PyTorch 均按**行优先（row-major）**将多维张量展开到连续一维内存中：

<div align="center">
  <img src="./images/3-9-tensor-memory.png" alt="张量内存" width="800">
  <p><em>图 9. 张量内存</em></p>
</div>

张量通过**步长（Stride）**将多维逻辑结构映射到一维物理内存——每个维度的 stride 定义了该维度前进一步需跳过的元素数：

```python
# 步长（stride）：在每个维度上移动时跳过的元素数
assert x.stride(0) == 4  # 行维度：移动到下一行需跳过 4 个元素
assert x.stride(1) == 1  # 列维度：移动到下一列需跳过 1 个元素

# 计算元素位置：行索引 r，列索引 c
r, c = 1, 2
index = r * x.stride(0) + c * x.stride(1)  # 位置 6
```

**Zero-copy 与坑点**：`view`、`transpose`、`slice` 等操作仅修改 stride 而不复制数据；但转置会破坏连续性，若后续需 `.view()` 须先调用 `.contiguous()`（会触发数据复制）：

```python
x = torch.randn(32, 32)
y = x.view(1024)        # 仅改变视图形状，底层内存地址不变
z = x.transpose(0, 1)   # 仅交换 stride，未复制数据
```

### 4.3 将张量（tensors）从CPU内存移动到GPU内存

张量默认分配在 CPU 内存中：

```python
x = torch.zeros(32, 32)
assert x.device == torch.device("cpu")
```

为利用 GPU 的大规模并行算力，需将其迁移至 GPU 显存：

<div align="center">
  <img src="./images/3-10-cpu与gpu之间的通信.png" alt="CPU与GPU之间的通信" width="800">
  <p><em>图 10. CPU与GPU之间的通信</em></p>
</div>

CPU（及系统内存 RAM）与 GPU（含流式多处理器 SM 与高速显存 DRAM）通过 **PCIe 总线**相连。由于 PCIe 带宽远低于 GPU 内部显存带宽，实践中应尽量减少 CPU–GPU 数据往返。

在 PyTorch 中完成“设备检查 → 迁移/直建张量 → 显存核算”的标准流程如下：

```python
if torch.cuda.is_available():
    # 1. 查询 GPU 数量、设备属性与当前已分配显存
    for i in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(i)
    memory_allocated = torch.cuda.memory_allocated()

    # 2. 迁移现有张量，或直接在目标 GPU 上创建（后者省去 CPU 分配与拷贝）
    y = x.to("cuda:0")
    assert y.device == torch.device("cuda", 0)
    z = torch.zeros(32, 32, device="cuda:0")

    # 3. 核算新增显存：2 个 32x32 FP32 矩阵 = 2 * 32 * 32 * 4 bytes
    memory_used = torch.cuda.memory_allocated() - memory_allocated
    assert memory_used == 2 * (32 * 32 * 4)
```

## 5 计算效率

### 5.1 浮点运算总数（FLOPs）

一个浮点运算（FLOP, Floating Point Operation）指一次基本算术操作（如 `x + y` 或 `x * y`）。注意区分两个易混指标：

- **FLOPs**（小写 s）：浮点运算**总数**（衡量计算量）。
- **FLOP/s**（亦写作 **FLOPS**，大写 S）：每秒浮点运算次数（衡量计算**速度**，如 H100 稠密峰值约 990 TFLOP/s）。

量级参考：

| 模型 / 硬件 | 指标与量级 | 说明 |
| :--- | :--- | :--- |
| **GPT-3（2020）** | 约 **$3.14 \times 10^{23}$ FLOPs** | 训练总计算量（[文章](https://lambda.ai/blog/demystifying-gpt-3)） |
| **GPT-4（2023）** | 约 **$2 \times 10^{25}$ FLOPs** | 据推测的训练总计算量（[文章](https://patmcguinness.substack.com/p/gpt-4-details-revealed)） |
| **美国行政命令阈值** | **$1 \times 10^{26}$ FLOPs** | 曾要求超阈基础模型上报（已于 2025 年撤销） |
| **NVIDIA A100** | **312 TFLOP/s**（$3.12 \times 10^{14}$） | BF16 稠密峰值（[官方手册](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-nvidia-us-2188504-web.pdf)） |
| **NVIDIA H100** | **989.5 TFLOP/s**（稀疏 **1979**） | BF16 稠密矩阵乘约减半（[官方手册](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)） |

**线性模型的计算量**

以线性模型 `y = x @ w` 为例（$B$ 个 $D$ 维样本映射到 $K$ 维输出，即 `x:(B, D)`、`w:(D, K)`、`y:(B, K)`）：

```python
if torch.cuda.is_available():
    B, D, K = 16384, 32768, 8192  # GPU 规模：样本数、输入维度、输出维度
else:
    B, D, K = 1024, 256, 64       # CPU 回退规模

device = get_device()
x = torch.ones(B, D, device=device)
w = torch.randn(D, K, device=device)
y = x @ w
```

单个输出元素 `y[i, k]` 是长度为 $D$ 的向量点积：

$$y[i, k] = \sum_{j=0}^{D-1} x[i, j] \cdot w[j, k]$$

含 $D$ 次乘法和 $D - 1$ 次加法（$\approx 2D$ FLOPs），全部 $B \times K$ 个元素总计：

$$\text{总 FLOPs} \approx 2 \times B \times D \times K$$

由于 $D \times K$ 即线性层参数量，可改写为 $\text{FLOPs} = 2 \times \text{数据量（或 token 数）} \times \text{参数量}$。

> Transformer 虽含注意力、LayerNorm 等额外操作，但矩阵乘法占主导，该估算同样基本成立。

**其他操作的 FLOPs**

- **逐元素操作**（如 `x + 1`、`x.sqrt()`、`torch.relu(x)`）与**张量加法**（`x + y`）：对 $m \times n$ 张量的计算量均为 $O(mn)$（加法精确为 $mn$ FLOPs）。
- 对比矩阵乘法 $A_{m \times k} @ B_{k \times n}$ 的 $2mkn$ FLOPs，当 $k$ 较大（如 1024）时相差上千倍。现代深度模型（Transformer、MLP 等）90%+ 的 FLOPs 来自矩阵乘法，因此**粗略资源核算只需统计矩阵乘法即可**。

**实测吞吐与硬件峰值对比**

通过实测耗时换算实际吞吐，并与对应硬件和 `dtype` 的理论峰值对比：

```python
actual_time = time_matmul(x, w)                                 # 实际矩阵乘耗时（秒）
actual_flop_per_sec = actual_num_flops / actual_time            # 实测吞吐（FLOP/s）
promised_flop_per_sec = get_promised_flop_per_sec(device, x.dtype)  # 硬件理论峰值
```

**实际计时与 Benchmarking**

```python
def benchmark(func, num_trials=5):
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 确保之前的 CUDA 操作已完成
    # 多次运行 func() 并取平均耗时
    ...
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 等待本次 CUDA 核函数全部执行完毕
```

> **计时要点**：GPU 执行是异步的，计时前后必须调用 `torch.cuda.synchronize()`，否则会误测成“核函数尚未执行完就返回”的假速度；同时需多次运行取平均以减小噪声。

### 5.2 MFU (Model FLOPs Utilization)

$$ \text{MFU} = \frac{\text{实测 FLOPS}}{\text{硬件理论峰值 FLOPS}} $$

- $\text{MFU} \ge 0.5$ 通常已属相当不错的表现；受访存与系统开销制约，几乎不可能接近 1.0。

> 注意：MFU 的分子只计模型前向 + 反向所需的有效 FLOPs（不含激活重计算等额外开销），而分母对应的实测耗时包含了访存、通信和系统开销——因此这些开销会直接拉低 MFU。本节测的是单卡单个矩阵乘法，不涉及多卡通信；在实际分布式训练中，通信往往是拉低 MFU 的主要因素之一。

在 `bfloat16` 下测量 MFU：

```python
# 将张量转换为 bfloat16
x = x.to(torch.bfloat16)
w = w.to(torch.bfloat16)

# 测量实际性能
bf16_actual_time = time_matmul(x, w)
bf16_actual_flop_per_sec = actual_num_flops / bf16_actual_time

# 获取 bfloat16 的理论峰值并计算 MFU
bf16_promised_flop_per_sec = get_promised_flop_per_sec(device, x.dtype)
bf16_mfu = bf16_actual_flop_per_sec / bf16_promised_flop_per_sec
```

BF16 的实测 FLOP/s 通常高于 FP32（硬件对低精度优化更好），但 MFU 仍可能偏低——厂商公布的理论峰值往往偏乐观。

### 5.3 PyTorch 中的梯度计算

**梯度反向传播**

以简单线性损失为例（`x` 为输入，`w` 为参数，`y` 为损失）：

$$y = \frac{1}{2}(x \cdot w - 5)^2$$

```python
# 1. 前向传播：仅对可学习参数 w 开启梯度追踪
x = torch.tensor([1., 2, 3])
w = torch.tensor([1., 1, 1], requires_grad=True)
pred_y = x @ w                           # 向量点积预测值
loss = 0.5 * (pred_y - 5).pow(2)         # 标量损失

# 2. 反向传播与梯度核验
loss.backward()
assert loss.grad is None                 # 非叶子张量默认不保留 .grad（retain_grad() 后为 1.0）
assert pred_y.grad is None               # 中间变量同样默认不保存 .grad
assert x.grad is None                    # 未设 requires_grad=True，不追踪梯度
assert torch.equal(w.grad, torch.tensor([1., 2, 3]))
```

- `requires_grad=True` 指示 PyTorch 为 `w` 构建计算图并累积梯度；输入 `x` 通常不需要。
- 由运算产生的**非叶子张量（non-leaf tensor）**如 `loss`、`pred_y` 默认不保存 `.grad` 以节省显存，除非显式调用 `.retain_grad()`。

**计算反向传播（梯度）所需的浮点运算次数**

将 5.1 中的线性模型扩展为两层线性模型：

```python
if torch.cuda.is_available():
    B = 16384  # Number of points
    D = 32768  # Dimension
    K = 8192   # Number of outputs
else:
    B = 1024
    D = 256
    K = 64
device = get_device()
x = torch.ones(B, D, device=device)
w1 = torch.randn(D, D, device=device, requires_grad=True)
w2 = torch.randn(D, K, device=device, requires_grad=True)

# Model: x --w1--> h1 --w2--> h2 -> loss
h1 = x @ w1               # 第一层：输入 x 乘权重 w1 得隐状态 h1
h2 = h1 @ w2              # 第二层：h1 乘权重 w2 得输出 h2
loss = h2.pow(2).mean()   # 计算均方损失
```

前向两层矩阵乘法共需 `num_forward_flops = (2 * B * D * D) + (2 * B * D * K)`。调用 `loss.backward()` 后，反向传播沿计算图依次求出各层梯度（下文中 `grad` 简记 $\partial L / \partial(\cdot)$）：

**（1）第二层权重梯度 `w2.grad`**：由 $h_2 = h_1 W_2$ 得 ${w_2.\text{grad}} = h_1^{\mathsf{T}} @ {h_2.\text{grad}}$，形状 $(D, B) \times (B, K) \to (D, K)$，耗时 **$2BDK$ FLOPs**：

$$
\frac{\partial L}{\partial W_{2}[j,k]} = \sum_{i} h_{1}[i,j]\,\frac{\partial L}{\partial h_{2}[i,k]}
$$

**（2）中间激活梯度 `h1.grad`**：为继续反传至第一层，由 ${h_1.\text{grad}} = {h_2.\text{grad}} @ W_2^{\mathsf{T}}$，形状 $(B, K) \times (K, D) \to (B, D)$，耗时同为 **$2BDK$ FLOPs**：

$$
\frac{\partial L}{\partial h_{1}[i,j]} = \sum_{k} \frac{\partial L}{\partial h_{2}[i,k]}\, W_{2}[j,k]
$$

**（3）第一层权重梯度 `w1.grad`**：同理，由 $h_1 = x W_1$ 得 ${w_1.\text{grad}} = x^{\mathsf{T}} @ {h_1.\text{grad}}$，形状 $(D, B) \times (B, D) \to (D, D)$，耗时 **$2BDD$ FLOPs**：

$$
\frac{\partial L}{\partial W_{1}[j,k]} = \sum_{i} x[i,j]\,\frac{\partial L}{\partial h_{1}[i,k]}
$$

将整个前向与反向计算过程[可视化](https://medium.com/@dzmitrybahdanau/the-flops-calculus-of-language-model-training-3b19c1f025e4)：

<div align="center">
  <img src="./images/3-11-反向梯度传播.png" alt="反向梯度传播" width="800">
  <p><em>图 11. 反向梯度传播</em></p>
</div>

将前向与反向各阶段的 FLOPs 汇总对比如下（设单层或整网参数量为 $N$）：

| 阶段 | 矩阵乘法内容 | 本例 FLOPs | 通用规律（每样本 / token） |
| :--- | :--- | :--- | :--- |
| **前向传播** | $h_1 = xW_1$、$h_2 = h_1W_2$ | $2BD^2 + 2BDK$ | **$2N$** |
| **反向：权重梯度** | $W_2.\text{grad}$、$W_1.\text{grad}$ | $2BDK + 2BD^2$ | **$2N$** |
| **反向：激活梯度** | $h_1.\text{grad}$（首层输入 $x$ 无需梯度） | $2BDK$ | **$2N$**（首层占 $O(1/L)$ 可忽略） |
| **训练一步合计** | 前向 + 反向（`2N + 4N`） | $4BD^2 + 6BDK$ | **$6N$** |

**为何 6× 规则仍然成立？**

任一层完整反向传播都包含两次矩阵乘法——求权重梯度与求输入梯度，各等于 1× 前向，合计 **2× 前向**（如第二层前向 `2*B*D*K`、反向 `4*B*D*K`）。

本例第一层因输入 $x$ 未设 `requires_grad=True`，跳过了 $x.\text{grad} = h_1.\text{grad} @ w_1^{\mathsf{T}}$（故反向总计 `(2 * B * D * D) + (4 * B * D * K)`）；但在真实多层深网络中首层参数仅占 $O(1/L)$ 可忽略。

> **核心结论**：训练一步（前向 $2N$ + 反向 $4N$）的总计算量 $\approx \mathbf{6 \times \text{数据量} \times \text{参数量}}$，这正是 2.1 节时间估算公式的由来。

## 6 模型构建与训练基础

### 6.1 参数初始化 (Initialization)

下面从零构建深度线性网络并手写优化器。PyTorch 用 `nn.Parameter`（`torch.Tensor` 子类，底层张量可通过 `.data` 访问）封装可训练参数。

若直接用标准正态分布 `torch.randn` 初始化，当 `input_dim = 16384` 时，输出每个元素的方差为 16384、标准差高达 $\sqrt{16384} = 128$（典型量级随 $\sqrt{\text{input\_dim}}$ 增长），逐层放大将引发梯度爆炸、难以收敛。实践中需对权重按维度缩放：

- **LeCun 初始化**：令 $\sigma = 1/\sqrt{d_{\text{in}}}$，将权重除以 $\sqrt{d_{\text{in}}}$，使输出尺度与输入维度无关。
- **Xavier 初始化**：同时兼顾输入与输出维度，令 $\sigma = \sqrt{2/(d_{\text{in}} + d_{\text{out}})}$（见 [paper](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf) / [stackexchange社区](https://ai.stackexchange.com/questions/30491/is-there-a-proper-initialization-technique-for-the-weight-matrices-in-multi-head)），在 $d_{\text{in}} = d_{\text{out}}$ 时与 LeCun 完全等价。
- **截断正态分布（Truncated Normal）**：避免正态分布无界尾部产生极端值（outliers），将随机数限制在 $[-3\sigma, 3\sigma]$ 内（注意 `trunc_normal_` 的 `a`、`b` 是绝对截断边界而非标准差倍数）。

```python
# 1. 朴素初始化：未缩放时，输出标准差随 sqrt(input_dim) 放大
w_naive = nn.Parameter(torch.randn(input_dim, output_dim))
x = nn.Parameter(torch.randn(input_dim))
output = x @ w_naive

# 2. 缩放初始化（LeCun，std = 1 / sqrt(input_dim)）
std = 1 / np.sqrt(input_dim)
w_scaled = nn.Parameter(torch.randn(input_dim, output_dim) * std)

# 3. 截断正态分布初始化：将权重截断至 [-3*std, 3*std]
w_trunc = nn.Parameter(
    nn.init.trunc_normal_(torch.empty(input_dim, output_dim), std=std, a=-3 * std, b=3 * std)
)
```

### 6.2 使用 pytorch 自定义模型

**定义模型结构**：下面先实现基础线性层 `Linear`，再组合成深度线性模型 `Cruncher`——由 `num_layers` 个保持特征维度不变的线性层（`dim → dim`）和 1 个标量输出层（`dim → 1`）组成：

```python
class Linear(nn.Module):
    """Simple linear layer."""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(input_dim, output_dim) / np.sqrt(input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight
```

将多个 `Linear` 堆叠为深度线性模型 `Cruncher`：

```python
class Cruncher(nn.Module):
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Linear(dim, dim) for _ in range(num_layers)])
        self.final = Linear(dim, 1)  # 将 dim 维特征映射到标量输出

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D = x.size()
        for layer in self.layers:
            x = layer(x)
        x = self.final(x)
        assert x.size() == torch.Size([B, 1])
        x = x.squeeze(-1)            # 去掉大小为 1 的尾维，输出形状 (B,)
        assert x.size() == torch.Size([B])
        return x
```

**检查参数、迁移 GPU 与前向测试**：

`model.state_dict()` 返回包含所有可学习参数（`nn.Parameter`）与持久化缓冲区（persistent buffers，如 BatchNorm 的运行均值/方差）的字典。本例未注册缓冲区，故仅含可学习参数（若只需遍历可学习参数可使用 `model.named_parameters()`）：

```python
D, num_layers, B = 64, 2, 8
model = Cruncher(dim=D, num_layers=num_layers)

# 1. 检查各参数张量的元素总数（param.numel()）
param_sizes = [(name, param.numel()) for name, param in model.state_dict().items()]
assert param_sizes == [
    ("layers.0.weight", D * D),
    ("layers.1.weight", D * D),
    ("final.weight", D),
]

# 2. 迁移至目标设备并运行前向测试
device = get_device()
model = model.to(device)
x = torch.randn(B, D, device=device)
y = model(x)
assert y.size() == torch.Size([B])
```

### 6.3 如何管理随机性（Randomness）以确保结果的可重现性

深度学习的随机性主要来自参数初始化、Dropout、数据打乱、随机数据增强（Random Augmentation），以及 GPU 并行归约（如原子加）带来的非确定性。为保证实验可调试、可对比，需在程序启动时统一固定三个库的随机种子：

```python
import random
import numpy as np

seed = 0
torch.manual_seed(seed)  # PyTorch（参数初始化、Dropout 等）
np.random.seed(seed)     # NumPy（数据加载、划分等）
random.seed(seed)        # Python 标准库
```

> **关键提示**：
> - 通常将三者设为同一 `seed` 即可。
> - 仅设随机种子在 GPU 上仍不能保证完全确定性；若需严格复现，还需开启确定性算法（`torch.use_deterministic_algorithms(True)`、`torch.backends.cudnn.deterministic = True`、`torch.backends.cudnn.benchmark = False`）。
> - 即便开启确定性算法，跨硬件平台或 PyTorch 版本仍无法保证逐比特一致。

### 6.4 数据加载

语言建模的输入是分词后的整数序列（token ID）。面向 LLaMA 等高达 **2.8TB** 的数据集，无法全部读入内存，工程上采用**原始二进制文件 + 内存映射（`np.memmap`）**按需加载：

- **原始二进制 `.bin`**：不含文件头，可直接按字节偏移映射。
- **标准 `.npy` 注意事项**：若用 `np.save` 保存为带文件头的 `.npy` 文件，须改用 `np.load("data.npy", mmap_mode="r")` 映射，切勿直接用 `np.memmap` 按原始字节读取，否则会把 `.npy` 文件头误读为 token ID。

```python
# 1. 将 token ID 数组以无头原始二进制形式写入磁盘
orig_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.int32)
orig_data.tofile("data.bin")

# 2. 以只读方式创建内存映射（仅保存磁盘指针，切片时按需加载）
data = np.memmap("data.bin", dtype=np.int32, mode="r")
assert np.array_equal(data, orig_data)
```

训练时通过 `get_batch` 从一维 `data` 中随机采样 `B` 条长度为 `L` 的序列，并借助锁页内存异步传输至 GPU：

```python
def get_batch(data: np.ndarray, batch_size: int, sequence_length: int, device: str) -> torch.Tensor:
    # 随机采样起始位置（torch.randint 上界为开区间，故 +1 以覆盖闭区间 [0, len(data) - sequence_length]）
    start_indices = torch.randint(len(data) - sequence_length + 1, (batch_size,))
    assert start_indices.size() == torch.Size([batch_size])

    # 按起始索引切片并堆叠为 (batch_size, sequence_length)
    x = torch.from_numpy(np.stack([data[s:s + sequence_length] for s in start_indices]))
    assert x.size() == torch.Size([batch_size, sequence_length])

    # 锁页内存（Pinned Memory）+ 异步数据传输
    if torch.cuda.is_available():
        x = x.pin_memory()
    return x.to(device, non_blocking=True)

# 调用示例：采样 B=2 条长度为 L=4 的序列
x = get_batch(data, batch_size=2, sequence_length=4, device=get_device())
assert x.size() == torch.Size([2, 4])
```

**锁页内存（Pinned Memory）与异步传输**：

- **默认可分页内存的瓶颈**：CPU 张量默认位于可分页内存（pageable memory）中，传入 GPU 时 CUDA 驱动须先在主机端分配临时锁页缓冲区并完成一次拷贝，再通过 DMA 经 PCIe 发送，且无法真正异步。
- **锁页内存（`.pin_memory()`）**：将数据拷贝至物理页锁定（不会被换出到磁盘）的锁页内存，使后续 `.to(device, non_blocking=True)` 可由 GPU 通过 DMA 直接异步读取。
- **异步重叠（`non_blocking=True`）**：实际训练中常由 DataLoader 后台线程提前完成锁页拷贝，使 CPU 加载下一批次与 GPU 计算当前批次重叠，大幅减少 GPU 空等。

> **延伸阅读**：[How to Optimize Data Transfers in CUDA C/C++](https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/)、[Tricks to Speed Up Data Loading with PyTorch](https://gist.github.com/ZijiaLewisLu/eabdca955110833c0ce984d34eb7ff39?permalink_comment_id=3417135)。

### 6.5 优化器 (Optimizer)

优化器除更新参数外，还维护各参数的历史状态，直接影响训练显存占用：

| 优化器 | 核心更新机制 | 状态显存（FP32，每参数） |
| :--- | :--- | :--- |
| **SGD** | 沿负梯度乘学习率直接更新 | **0 bytes** |
| **Momentum** | 引入梯度指数移动平均（动量），加速收敛、抑制震荡 | **4 bytes**（1 个状态） |
| **AdaGrad** | 按历史梯度平方和自适应缩放步长，对稀疏特征友好 | **4 bytes**（1 个状态） |
| **RMSProp** | 改用梯度平方的指数加权平均，避免学习率过早衰减 | **4 bytes**（1 个状态） |
| **Adam / AdamW** | 融合 Momentum 与 RMSProp（LLM 常用带解耦权重衰减的 AdamW） | **8 bytes**（一阶矩 + 二阶矩） |

**基本调用流程**（每次迭代需清空梯度防累积；推荐 `set_to_none=True`，置 `None` 而非填零更省内存）：

```python
optimizer = AdaGrad(model.parameters(), lr=0.01)  # 传入所有可学习参数

loss.backward()                                   # 1. 反向传播计算梯度
optimizer.step()                                  # 2. 按梯度与内部状态更新参数
optimizer.zero_grad(set_to_none=True)             # 3. 清空梯度，为下一步做准备
```

**手写对比：SGD 与 [AdaGrad](https://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf)**

最基础的 `SGD` 无内部状态，直接沿梯度反方向更新：

```python
class SGD(torch.optim.Optimizer):
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
        super().__init__(params, dict(lr=lr))

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                grad = p.grad.data
                p.data -= lr * grad
```

`AdaGrad` 在 `self.state[p]` 中用 `g2` 累加历史梯度平方，按 $1/\sqrt{g_2 + 10^{-5}}$ 自适应缩放步长（高频更新参数步长变小、稀疏参数步长更大，`1e-5` 防止除零）：

```python
class AdaGrad(torch.optim.Optimizer):
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
        super().__init__(params, dict(lr=lr))

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                state = self.state[p]
                grad = p.grad.data

                g2 = state.get("g2", torch.zeros_like(grad))  # 获取或初始化梯度平方和
                g2 += torch.square(grad)                      # 累加当前梯度平方
                state["g2"] = g2

                p.data -= lr * grad / torch.sqrt(g2 + 1e-5)   # 自适应更新参数
```

### 6.6 资源核算

**内存占用分析**

以全 FP32（4 字节/元素）的深度线性模型 `Cruncher`（配 AdaGrad）为例，训练显存由四部分构成：

| 组成部分 | 含义 | 本例元素数（`Cruncher` + AdaGrad） | FP32 显存占用 |
| :--- | :--- | :--- | :--- |
| **参数（Parameters）** | 模型可学习权重 | $N = D^2 \cdot \text{num\_layers} + D$ | **$4N$** Bytes |
| **梯度（Gradients）** | 反向传播计算的参数梯度 | $N$ | **$4N$** Bytes |
| **优化器状态（Optimizer States）** | 历史统计量（AdaGrad 存 `g2`） | $N$（AdamW 为 **$2N$**） | **$4N$** Bytes（AdamW 为 **$8N$**） |
| **激活值（Activations）** | 前向各层中间输出，用于反向求导 | $B \cdot D \cdot \text{num\_layers}$ | **$4BD \cdot \text{num\_layers}$** Bytes |

$$\text{total\_memory} = 4 \times (N_{\text{parameters}} + N_{\text{activations}} + N_{\text{gradients}} + N_{\text{optimizer\_states}})$$

> 实际 Transformer 因注意力机制等结构更复杂，但以上四部分显存核算框架完全一致。

**计算量（FLOPs）分析**

由 5.3 节的 6× 规则，单步训练（前向 + 反向）计算量为：

$$\text{FLOPs} \approx 6 \times B \times N_{\text{parameters}}$$

> **延伸阅读**：Transformer 的完整资源核算可参考 [Transformer训练的内存使用情况](https://shjwudp.github.io/blog/2023/gpt-training-memory-estimation-nemo-training-practice/)、[Transformer的FLOPs](https://www.adamcasson.com/posts/transformer-flops)。

### 6.7 训练循环：整合所有组件

以线性回归（`num_layers=0` 表示单层线性模型）为例，标准训练循环核心包含“取批次 → 前向算损失 → 反向求梯度 → 参数更新与清零”四步：

```python
def train(name: str, get_batch, D: int, num_layers: int,
          B: int, num_train_steps: int, lr: float):
    model = Cruncher(dim=D, num_layers=num_layers).to(get_device())
    optimizer = SGD(model.parameters(), lr=lr)

    for t in range(num_train_steps):
        x, y = get_batch(B=B)                 # 1. 获取当前批次输入与目标
        loss = F.mse_loss(model(x), y)        # 2. 前向传播并计算均方误差损失
        loss.backward()                       # 3. 反向传播计算各参数梯度
        optimizer.step()                      # 4. 更新参数并清空梯度
        optimizer.zero_grad(set_to_none=True)
```

<details>
<summary>展开查看完整训练循环代码（含合成数据生成与学习率对比，约 30 行）</summary>

```python
def train(name: str, get_batch,
          D: int, num_layers: int,
          B: int, num_train_steps: int, lr: float):
    # 初始化模型和优化器
    model = Cruncher(dim=D, num_layers=num_layers).to(get_device())
    optimizer = SGD(model.parameters(), lr=lr)

    # 主训练循环
    for t in range(num_train_steps):
        x, y = get_batch(B=B)                 # 获取当前批次输入与目标输出
        pred_y = model(x)                     # 前向传播
        loss = F.mse_loss(pred_y, y)          # 计算均方误差（MSE）损失
        loss.backward()                       # 反向传播，将梯度写入 .grad
        optimizer.step()                      # 按 SGD 规则更新参数
        optimizer.zero_grad(set_to_none=True) # 清空梯度，为下一步做准备


def train_loop():
    # 合成线性回归数据：真实权重 true_w = [0, 1, ..., 15]
    D = 16
    true_w = torch.arange(D, dtype=torch.float32, device=get_device())

    def get_batch(B: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(B, D).to(get_device())
        true_y = x @ true_w
        return (x, true_y)

    # 执行训练并对比不同学习率（超参数调优）
    train("simple", get_batch, D=D, num_layers=0, B=4, num_train_steps=10, lr=0.01)
    train("simple", get_batch, D=D, num_layers=0, B=4, num_train_steps=10, lr=0.1)
```

</details>

### 6.8 检查点（Checkpointing）

大模型训练动辄数周数月，软硬件故障难以避免，必须定期保存**检查点（Checkpoint）**以便断点续训、避免前功尽弃。

**检查点包含两类核心状态**：

- **模型状态（`model.state_dict()`）**：所有可学习权重（`nn.Parameter`）与持久化缓冲区（persistent buffers）。
- **优化器状态（`optimizer.state_dict()`）**：除学习率外，还保存内部统计量——如 Adam 的一阶矩（动量，梯度的指数移动平均）与二阶矩（梯度平方的指数移动平均，即未中心化方差），或 AdaGrad 的历史梯度平方累加和。

> **注意**：若只保存模型权重而忽略优化器状态，续训时优化器从零初始化会导致训练不连续、性能下降甚至不收敛。

```python
# 1. 保存检查点（文件名通常使用 .pt 或 .pth 后缀）
checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
}
torch.save(checkpoint, "model_checkpoint.pt")

# 2. 加载并恢复检查点（加载后须调用 load_state_dict() 写回模型与优化器）
loaded_checkpoint = torch.load("model_checkpoint.pt")
model.load_state_dict(loaded_checkpoint["model"])
optimizer.load_state_dict(loaded_checkpoint["optimizer"])
```

### 6.9 混合精度训练 (Mixed Precision)

为兼顾 FP32 的稳定性与低精度的速度/显存优势，实践中广泛采用**混合精度训练**（[Mixed Precision Training, 2017](https://arxiv.org/pdf/1710.03740.pdf)）。

其核心策略是：在占绝大部分计算量与激活显存的**前向/反向矩阵乘法（GEMM）及中间激活值**中使用低精度（FP16 / BF16 / FP8），在对微小更新敏感的**参数更新与优化器状态**中保留 FP32。

实践中常见两种存储布局：

| 方案 | 权重 / 梯度 / 优化器状态精度 | 前向/反向计算与激活值 | 显存与注意事项 |
| :--- | :--- | :--- | :--- |
| **经典混合精度**（Micikevicius 2017 / Megatron / DeepSpeed） | FP16/BF16 副本 + **FP32 主权重与优化器状态** | 低精度（FP16 / BF16） | 混合精度 Adam 约 **$2+2+12=16$ B/param**；FP16 需 Loss Scaling |
| **PyTorch AMP 默认**（`autocast`） | 保持 **FP32** | 名单内安全算子自动转 **BF16/FP16** | 上手最简便；非名单算子（如 `torch.zeros`）不变 dtype |

**常用工具库**：

- **PyTorch AMP**（[官方文档](https://pytorch.org/docs/stable/amp.html)）：`autocast` 自动将名单内的安全算子（如矩阵乘法）转为 BF16，将对精度敏感的算子（如 `exp`、`softmax`）保留为 FP32；不在名单内的算子（如 `torch.zeros` 等创建函数）不改变 dtype：

```python
x = torch.randn(4, 8, device="cuda")
w = torch.randn(8, 16, device="cuda")
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    y = x @ w                            # matmul 在 autocast 名单内：y.dtype == torch.bfloat16
    z = torch.zeros(4, 8, device="cuda") # 不在名单内：仍保持默认的 torch.float32
```

- **NVIDIA Transformer Engine**：面向 Transformer 的优化库，支持在 Hopper、Ada 和 Blackwell GPU 上对线性层矩阵乘法（及部分注意力计算）使用 FP8，而归一化、Softmax、主权重与优化器状态仍保持更高精度（BF16/FP16/FP32）以保证收敛。
- **更激进的 FP8 框架**：学术界也提出了如微软 [FP8-LM: Training FP8 Large Language Models](https://arxiv.org/pdf/2310.18313) 等方案，进一步将梯度与一阶优化器状态压缩到 FP8，同时保留 FP16 主权重与二阶矩。

## 7 算术强度与 Roofline 分析

### 7.1 计算不是只有"算"

<div align="center">
  <img src="./images/3-12-compute-memory.png" alt="计算与内存" width="800">
  <p><em>图 12. 计算与内存</em></p>
</div>

GPU 执行任何算子都包含三步：**从 HBM 读入数据 → 计算核心运算 → 将结果写回 HBM**。因此内存占用不仅关乎能否装进显存，还直接决定搬运耗时。总时间取决于两个硬件上限：

| 因素 | 含义 | H100 规格 |
| :--- | :--- | :--- |
| **加速器速度**（FLOP/s） | 算得有多快 | **989.5 TFLOPS** (bf16) |
| **内存带宽**（Bytes/s） | 数据搬得有多快 | **3.35 TB/s** |

### 7.2 ReLU 的算术强度分析

以 bf16 张量（$1024 \times 1024$，共 $n = 2^{20} \approx 10^6$ 个元素）上的 ReLU 为例：

- **内存移动**：读入 `x`（$2n$）+ 写出 `y`（$2n$）= **$4n$ Bytes**
- **计算量**：$n$ 次比较（`max(x, 0)`）= **$n$ FLOPs**
- **通信时间**：$4n / (3.35 \times 10^{12}) \approx 1.2 \times 10^{-6}\text{ s}$
- **计算时间**：$n / (989.5 \times 10^{12}) \approx 1.0 \times 10^{-9}\text{ s}$

> 理想情况下通信与计算可完全重叠（overlap），总耗时为 $\max(\text{通信时间}, \text{计算时间})$。此处通信耗时远超计算耗时，ReLU 是典型的 **memory-bound（内存受限）** 操作。

### 7.3 算术强度的定义

引入**算术强度（Arithmetic Intensity）**可直接判断瓶颈，无需每次换算耗时：

$$\text{加速器强度} = \frac{\text{FLOP/s}}{\text{Bytes/s}} \approx \mathbf{295\text{ FLOP/byte}} \quad (\text{H100 BF16})$$

$$\text{算术强度} = \frac{\text{FLOPs}}{\text{Bytes}} \quad (\text{每搬运 1 字节能完成的 FLOP 数})$$

- 算术强度 < 加速器强度 → **Memory-bound**（受限于数据搬运带宽）
- 算术强度 > 加速器强度 → **Compute-bound**（受限于计算算力）

> **核心直觉**：对 H100（bf16）而言，每搬运 1 字节至少要做约 **300 次**浮点运算才能摆脱内存瓶颈。

### 7.4 一系列操作的算术强度对比

下表对比常见操作的算术强度（统一以 **bf16**、维度参数 **$n = 1024$** 为例：向量操作长度为 $n$，矩阵-向量乘和矩阵-矩阵乘的矩阵尺寸均为 $n \times n$）：

| 操作 | FLOPs | Bytes | 算术强度 | 瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **ReLU** | $n$ | $4n$ | $\approx$ **0.25** | Memory-bound |
| **GeLU** | $20n$ | $4n$ | $\approx$ **5** | Memory-bound |
| **Dot Product** | $2n-1$ | $4n+2$ | $\approx$ **0.5** | Memory-bound |
| **Matrix-Vector** | $n(2n-1)$ | $2n^2+4n$ | $\approx$ **1** | Memory-bound |
| **Matrix-Matrix** | $n^2(2n-1)$ | $6n^2$ | $\approx n/3 \approx$ **340** | **Compute-bound** |

**关键直觉**：

1. **ReLU vs GeLU**：GeLU 包含 tanh/多项式等运算、FLOPs 是 ReLU 的 20 倍，但两者实测耗时几乎一致——因同属 memory-bound，瓶颈在访存而非计算。
2. **矩阵乘法的 $O(n)$ 优势**：$n \times n$ 矩阵乘仅搬运 $O(n^2)$ 字节却执行 $O(n^3)$ 次计算，算术强度随 $n$ 线性增长（远优于逐元素操作 0.25 的极低强度）。
3. **大 batch size 的意义**：算术强度低于硬件拐点时，缩小矩阵并不会提速；只有将计算规模推过拐点，才能真正喂饱 GPU 算力。

### 7.5 Roofline 图

<div align="center">
  <img src="./images/3-13-Roofline分析.png" alt="Roofline 分析" width="800">
  <p><em>图 14. Roofline 分析</em></p>
</div>

Roofline 图直观刻画算术强度与可达性能的关系：

- **X 轴**：算术强度（每个位置对应特定算法）
- **Y 轴**：实际可达性能（FLOP/s）
- **两条分段线性曲线**：同一峰值算力下、两种不同内存带宽（$BW_1 < BW_2$）对应的理论性能上限（更一般地，一条 Roofline 折线对应一种“峰值算力 + 内存带宽”硬件配置；带宽越高，斜线越靠上、拐点越靠左）
- **转折点（kink）**：该硬件的加速器强度——左侧为斜坡状 memory-bound 区域（远低于峰值），右侧为水平 compute-bound 天花板

**单个算子利用率上限与 Roofline 的关系**：

$$\frac{\text{实际 FLOP/s}}{\text{峰值 FLOP/s}} \le \min\!\left(1,\ \frac{\text{算术强度}}{\text{加速器强度}}\right)$$

这也是端到端训练 MFU 通常仅 0.5 左右的重要原因之一——尽管矩阵乘法本身多为 compute-bound，但大量低算术强度的逐元素操作（归一化、激活函数、残差相加、注意力 Softmax 等）与多卡通信消耗了可观时间，令计算单元空等。

> 参考：[JAX Scaling Book — Roofline](https://jax-ml.github.io/scaling-book/roofline/)

---

## 8 总结与测试题

### 8.1 课程总结

结合 Roofline 视角，训练与推理不同阶段的性能瓶颈一目了然：

| 阶段 | 核心计算形态 | 算术强度 | 性能瓶颈 |
| :--- | :--- | :--- | :--- |
| **训练（Training）** | 并行处理整个序列，核心为**矩阵-矩阵乘** | 高 | **Compute-bound** |
| **推理预填充（Prefill）** | 并行处理全部输入提示词，仍为**矩阵-矩阵乘** | 高 | **Compute-bound** |
| **推理解码（Decode）** | 小批次逐 token 生成，退化为**矩阵-向量乘** | 极低 | **Memory-bound** |

> **核心结论**：推理 Decode 阶段的 MFU 远低于训练，并非因为计算单元跑得慢，而是算术强度过低——计算单元大部分时间都在空等权重数据从 HBM 搬运。

### 8.2 测试题

1. 假设你是一个 AI 工程师，老板问你：“在 1024 张 H100 显卡上，训练一个 70B（700亿参数）的模型，数据量是 15T（15万亿 tokens），大概要多久？”

2. 在 8 张 H100 GPU 上，使用 AdamW 优化器（朴素实现，即所有数据都用 float32 存储，没有混合精度或压缩），你能训练的最大模型参数量是多少？

## 参考资料

- [DeepSeek V3.2](https://arxiv.org/abs/2512.02556) — DeepSeek V3.2 技术报告
- [Mixed Precision Training (2017)](https://arxiv.org/pdf/1710.03740.pdf) — 混合精度训练奠基论文
- [FP8 Formats for Deep Learning (2022)](https://arxiv.org/pdf/2209.05433.pdf) — FP8 标准化论文
- [NVFP4 Introduction (2025)](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) — NVIDIA 4 位浮点介绍
- [Nemotron 3 Super (2026)](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf) — 首个 NVFP4 训练的大模型
- [FP8 Primer (NVIDIA)](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html) — FP8 入门指南
- [Einops Tutorial](https://einops.rocks/1-einops-basics/) — Einops 官方教程
- [H100 Datasheet](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306) — NVIDIA H100 规格表
- [GPT-3 FLOPs Analysis](https://lambdalabs.com/blog/demystifying-gpt-3) — Lambda Labs 对 GPT-3 计算量的分析
- [GPT-4 Details Revealed](https://patmcguinness.substack.com/p/gpt-4-details-revealed) — GPT-4 细节推测
- [AdaGrad (2011)](https://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf) — AdaGrad 原始论文
- [Transformer Memory Usage (2023)](https://erees.dev/transformer-memory/) — Transformer 内存使用详解
- [Transformer FLOPs](https://www.adamcasson.com/posts/transformer-flops) — Transformer FLOPs 核算
- [JAX Scaling Book — Roofline](https://jax-ml.github.io/scaling-book/roofline/) — Roofline 分析参考
- [PyTorch AMP Documentation](https://pytorch.org/docs/stable/amp.html) — PyTorch 自动混合精度文档
- [CS336 Course Website](https://cs336.stanford.edu/)
- [NVIDIA H100 的白皮书](https://www.nvidia.com/en-sg/data-center/h100/)
- [PyTorch docs on tensors](https://pytorch.org/docs/stable/tensors.html)
- [DeepSeek V3.2 on HuggingFace](https://huggingface.co/deepseek-ai/DeepSeek-V3.2?show_file_info=model.safetensors.index.json)
- [Wikipedia — Single-precision floating-point format](https://en.wikipedia.org/wiki/Single-precision_floating-point_format)
- [Wikipedia — Half-precision floating-point format](https://en.wikipedia.org/wiki/Half-precision_floating-point_format)
- [Wikipedia — Bfloat16 floating-point format](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format)
- [GPT-3 计算量分析](https://lambda.ai/blog/demystifying-gpt-3)
- [NVIDIA A100 数据手册](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-nvidia-us-2188504-web.pdf)
- [NVIDIA H100 数据手册](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)
- [语言模型训练的 FLOPs 计算与可视化](https://medium.com/@dzmitrybahdanau/the-flops-calculus-of-language-model-training-3b19c1f025e4)
- [Xavier 参数初始化论文](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf)
- [多头注意力权重矩阵初始化讨论](https://ai.stackexchange.com/questions/30491/is-there-a-proper-initialization-technique-for-the-weight-matrices-in-multi-head)
- [How to Optimize Data Transfers in CUDA C/C++](https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/)
- [Tricks to Speed Up Data Loading with PyTorch](https://gist.github.com/ZijiaLewisLu/eabdca955110833c0ce984d34eb7ff39?permalink_comment_id=3417135)
- [Transformer训练的内存使用情况](https://shjwudp.github.io/blog/2023/gpt-training-memory-estimation-nemo-training-practice/)
- [FP8-LM: Training FP8 Large Language Models](https://arxiv.org/pdf/2310.18313)
