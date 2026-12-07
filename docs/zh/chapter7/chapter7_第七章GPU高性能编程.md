# 第 7 章 GPU高性能编程

[第 6 章](../chapter6/chapter6_第六章GPU和GPU相关的优化.md)已经介绍了 GPU 架构、执行模型、分层内存和常见优化原理。本章在此基础上，重点学习如何测量性能、定位瓶颈，并用 CUDA、Triton 和 `torch.compile` 实现与验证优化。

## 1 本章学习目标

学习完本章，应该能够明白这些问题：

- 运用执行模型与分层内存知识，分析线程块配置、寄存器压力和数据访问方式对内核性能的影响。
- 掌握基准测试（Benchmarking）与性能分析（Profiling）的方法，学会使用 PyTorch 内置分析器及 Nsight Systems 等专业工具定位性能瓶颈。
- 将算子融合原理落实到 GeLU 内核，通过手写 CUDA、Triton 与 PyTorch 实现的对比，验证优化效果。
- 学习使用 Triton 编写高效 GPU 内核，理解其以块为中心的编程模型，并与 PyTorch 原生实现、手写 CUDA 进行性能对比。
- 了解 `torch.compile` 的自动优化能力及其适用场景，明确何时值得手写底层内核、何时依赖编译器。

## 2 回顾 GPU 架构与执行模型

GPU 的基本概念与执行模型已在第六章详细讲解，建议先回顾该章内容。本章不再重复展开相关基础描述，直接进入知识的应用部分。

---

### 2.1 编程细节

**共享内存 bank conflict**

共享内存划分为 32 个 bank，每个 bank 宽 4 字节。**同一时钟周期内，每个 bank 只能服务一个 32 位地址的访问**（同一 warp 内多个线程读取同一 bank 的相同地址时会触发广播，不产生冲突）。

若同一时钟周期内，warp 中多个线程访问同一 bank 的不同地址，就会发生 bank conflict，导致访问被串行化。

**延迟隐藏与驻留 Warp**

当 warp 执行高延迟操作（如从 HBM 读数据）时，SM 的调度器会立即切换到其他就绪 warp，几乎无开销。因此 SM 可通过并发多个 warp 隐藏内存延迟；只要有足够可切换的 warp，计算单元就能保持忙碌——这也是 GPU 需要大量线程的根本原因之一。

**占用率与寄存器压力**

寄存器用量直接影响并行度（详见第 6 章）。结合每 block 线程数与每线程寄存器数，可估算 SM 能同时驻留的 block/warp 数量，并观察尾波（tail wave）导致部分 SM 空闲的情况。

以 **B200** 为例，假设一个 Block 含 128 个线程，每线程使用 160 个寄存器：

- **每 Block 寄存器需求**：$128 \times 160 = 20480$
- **每 SM 最大驻留 Block 数**：B200 每 SM 共 65536 个寄存器，最多驻留 $\frac{65536}{20480} \approx 3$ 个 Block
- **每 SM 驻留 Warp 数**：每 Block 含 $\frac{128}{32} = 4$ 个 Warp，故最多驻留 $3 \times 4 = 12$ 个 Warp
- **Warp 占用率**：B200 每 SM 最多驻留 64 个 Warp，占用率仅为 $\frac{12}{64} \approx 18.75\%$

这是典型的**寄存器压力导致低占用率**的场景。需要注意：高占用率并非总是最优，实际调优时仍需在寄存器溢出、指令级并行度（ILP）等维度之间权衡。

**线程粗化（Thread Coarsening）**

对于极轻量的逐元素操作，若每线程只处理一个元素，会产生大量短线程。让每线程处理多个元素（如 8 个）可以减少线程总数、摊薄索引计算与调度开销，并提升指令级并行度（ILP）或配合向量化访存（注：纯逐元素操作本身无数据复用，线程粗化不会改变其算术强度）。

**用硬件原理辅助判断瓶颈**

后续基准测试与性能分析沿用第 6 章的算术强度与 Roofline 思路。阅读结果时，重点结合输入规模、数据类型和实际内核，判断时间主要花在计算、访存还是启动/调度上。

> **补充说明**：
> - Block 的作用是把多个需要紧密协作的 Warp 打包在一起，使它们可以高效地通过 Shared Memory 通信并同步。
> - 硬件调度时，必须把一个完整的 Block 放到同一个 SM 上执行，不能将 Block 拆分到多个 SM。



## 3 性能分析方法

编写高性能代码时，必须以**基准测试和性能分析**为依据。常见误区是凭主观感觉猜测瓶颈，投入大量时间优化后才发现它并非真正瓶颈，甚至引入了新的性能问题。

借助 PyTorch Profiler、Nsight Systems 等专业工具，可以准确揭示真实瓶颈位置和机器的实际运行状态，把精力集中在收益最高的环节。

> **核心原则**：GPU 架构和编写算子的方式会随工具链不断演进（甚至直接依赖编译器自动 JIT 优化），但**持续写出高性能代码，离不开持续的性能分析**。

---

### 3.1 基准测试

我们先构造一个简单的实验负载：由多层 `Linear + GeLU` 组成的 MLP 模型。每次运行生成随机高斯输入，连续执行 `num_steps` 步前向传播、平均池化与反向传播（省略具体损失函数，只关注计算与梯度流程）。

```python
class MLP(nn.Module):
    """简单的 MLP: linear -> GeLU -> linear -> GeLU -> ..."""
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor):
        for layer in self.layers:
            x = layer(x)
            x = torch.nn.functional.gelu(x)
        return x
```

<details>
<summary>展开查看完整可运行代码（含 run_mlp 包装函数，共 26 行）</summary>

```python
class MLP(nn.Module):
    """
    简单的MLP: linear -> GeLU -> linear -> GeLU -> ... -> linear -> GeLU以此类推
    """
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
    def forward(self, x: torch.Tensor):
        for layer in self.layers:
            x = layer(x)
            x = torch.nn.functional.gelu(x)
        return x

def run_mlp(dim: int, num_layers: int, batch_size: int, num_steps: int) -> Callable:
    # 定义一个随机权重的模型
    model = MLP(dim, num_layers).to(get_device())
    # 随机高斯分布的输入X
    x = torch.randn(batch_size, dim, device=get_device())
    def run():
        #  运行模型 num_steps 次
        for step in range(num_steps):
            # 前向传播
            y = model(x).mean()
            # 反向传播
            y.backward()
    return run
```

</details>

下面以 128 维、16 层、批次大小 128、5 个训练步的配置为例，串起整个测量流程——先做**基准测试（Benchmarking）**，再做**性能分析（Profiling）**：

```python
# 基准测试（测总耗时）与性能分析（看时间分布）的整体流程
def benchmarking_and_profiling():
    run_mlp(dim=128, num_layers=16, batch_size=128, num_steps=5)
    benchmarking()  # 需要多长时间？
    profiling()     # 时间花在哪里？
```

基准测试的目标是测量操作的端到端执行耗时，用来横向对比原生 PyTorch、手写 C++/CUDA、Triton 和 `torch.compile` 的性能差异，并观察耗时随输入规模的缩放规律。

本章后续会反复复用同一个 `benchmark` 函数。要让 GPU 计时结果可靠，必须抓住三个关键点：

- **预热（Warmup）**：首次运行 PyTorch 代码通常明显偏慢，因为包含编译、缓存与指令初始化开销。预热能让程序进入稳定状态，确保测到的是稳态性能而非启动开销。
- **CUDA 同步（`torch.cuda.synchronize()`）**：CPU 与 GPU 异步执行，Python 分发完内核后会立即继续往下跑。若不显式同步，计时可能在 GPU 还没算完时就结束，导致耗时严重偏低；调用同步会让 CPU 阻塞等待 GPU 全部任务完成（若 GPU 已提前完成则立即返回）。
- **多次测量取平均**：单次计时容易受 GPU 热特性、调度抖动影响，需要多次重复运行取均值。

```python
def benchmark(description: str, run: Callable, num_warmups: int = 1, num_trials: int = 3):
    """Benchmark `func` by running it `num_trials`, and return all the times."""
    # 预热：排除首次编译和缓存开销，测量稳态运行时间
    for _ in range(num_warmups):
        run()
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 等待 CUDA 线程完成

    times: list[float] = []
    for trial in range(num_trials):
        start_time = time.time()
        run()  # 实际执行计算
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # 等待 CUDA 线程完成同步
        end_time = time.time()
        times.append((end_time - start_time) * 1000)
    return mean(times)
```

> **核心结论**：GPU 基准测试必须同时做好**预热**、**CUDA 同步**和**多次重复取均值**，否则测出的时间往往失真。

---

### 3.2 矩阵乘法的基准测试

下面对不同尺寸的矩阵乘法进行实证测试。演示截图取自原课程在 **H100 GPU（80GB HBM3）** 上测得的耗时数据（其中 `run_operation2` 负责生成两个 `dim × dim` 随机矩阵并返回待测闭包，完整定义见第 4.2 节）。

```python
benchmark("sleep", lambda: time.sleep(50 / 1000))  # 验证基准测试函数

dims = (1024, 2048, 4096, 8192, 16384) if torch.cuda.is_available() else (1024, 2048)
matmul_results = []
for dim in dims:
    result = benchmark(
        f"matmul(dim={dim})",
        run_operation2(dim=dim, operation=lambda a, b: a @ b),
    )
    matmul_results.append((dim, result))
```

<div align="center">
  <img src="./images/7-1-矩阵运算时间.png" alt="7-1-矩阵运算时间.png" width="800">
  <p><em>图 1. 矩阵运算时间</em></p>
</div>

从图 1 可以看出，随着矩阵尺寸增大，运行时间呈现**超线性增长**：

- **小尺寸区间（1024、2048）**：耗时几乎不变，此时内核启动等固定开销占主导。
- **大尺寸区间（4096 及以上）**：计算量按 $O(n^3)$ 显著攀升。虽然矩阵数据规模仅按 $O(n^2)$ 增长（超出片上缓存后，分块矩阵乘法的实际 HBM 访存量按 $O(n^3 / \sqrt{M})$ 随缓存容量 $M$ 缩放），但借助分块与缓存复用，算术强度足以越过 GPU 的 Roofline 拐点、进入**计算受限区**，因此 $O(n^3)$ 的计算量成为耗时上升的主导因素。

---

### 3.3 MLP 的基准测试

接下来以 256 维、4 层网络、批大小 256、2 个训练步作为基准配置（`mlp_base`），分别对 `num_steps`、`num_layers`、`batch_size`、`dim` 四个参数进行 `2x`–`5x` 缩放测试。以下先展示核心测量模板（其余三个参数的循环结构完全一致）：

```python
dim, num_layers, batch_size, num_steps = 256, 4, 256, 2
mlp_base = benchmark(
    "run_mlp",
    run_mlp(dim=dim, num_layers=num_layers, batch_size=batch_size, num_steps=num_steps),
)

# 沿训练步数缩放（num_layers / batch_size / dim 同理，详见下方完整代码）
step_results = [
    (scale, benchmark(
        f"run_mlp({scale}x num_steps)",
        run_mlp(dim=dim, num_layers=num_layers, batch_size=batch_size, num_steps=scale * num_steps),
    ))
    for scale in (2, 3, 4, 5)
]
```

<details>
<summary>展开查看完整可运行代码（四维缩放实验 benchmarking()，共 42 行）</summary>

```python
def benchmarking():
    
    # 测试MLP

    dim = 256  # @inspect dim
    num_layers = 4  # @inspect num_layers 
    batch_size = 256  # @inspect batch_size
    num_steps = 2  # @inspect num_steps
    mlp_base = benchmark("run_mlp", run_mlp(dim=dim, num_layers=num_layers, batch_size=batch_size, num_steps=num_steps)) # @inspect mlp_base

    # 对步数进行缩放
    step_results = []

    for scale in (2, 3, 4, 5):
        result = benchmark(f"run_mlp({scale}x num_steps)", 
                         run_mlp(dim=dim, num_layers=num_layers, 
                                batch_size=batch_size, num_steps=scale * num_steps)) # @inspect result, @inspect scale, @inspect num_steps
        step_results.append((scale, result))  # @inspect step_results
    
    # 增加层数
    layer_results = []
    for scale in (2, 3, 4, 5):
        result = benchmark(f"run_mlp({scale}x num_layers)", 
                         run_mlp(dim=dim, num_layers=scale * num_layers, 
                                batch_size=batch_size, num_steps=num_steps))
        layer_results.append((scale, result)) 
    
    # 增加批次大小
    batch_results = []
    for scale in (2, 3, 4, 5):
        result = benchmark(f"run_mlp({scale}x batch_size)", 
                         run_mlp(dim=dim, num_layers=num_layers, 
                                batch_size=scale * batch_size, num_steps=num_steps)) 
        batch_results.append((scale, result)) 
    
    # 对维度进行缩放
    dim_results = []
    for scale in (2, 3, 4, 5):
        result = benchmark(f"run_mlp({scale}x dim)", 
                         run_mlp(dim=scale * dim, num_layers=num_layers, 
                                batch_size=batch_size, num_steps=num_steps))
        dim_results.append((scale, result))  # @inspect dim_results
```

</details>

<div align="center">
  <img src="./images/7-2-缩放各种参数的规律.png" alt="7-2-缩放各种参数的规律" width="800">
  <p><em>图 2. 缩放各种参数的规律</em></p>
</div>

将图 2 中的实测耗时整理如下：

| 实验组 | 配置变化 | 实测耗时（ms） | 缩放规律 |
| :--- | :--- | :--- | :--- |
| 基准配置 (`mlp_base`) | 256 维、4 层、batch 256、2 步 | 约 `6.3` | 基线耗时 |
| 训练步数扩展 (`2x`–`5x`) | 4 / 6 / 8 / 10 步 | `11.33` / `16.76` / `22.03` / `27.31` | 线性增长，每档约 `+5.3 ms` |
| 网络层数扩展 (`2x`–`5x`) | 8 / 12 / 16 / 20 层 | `9.70` / `13.27` / `16.86` / `20.43` | 线性增长，每档约 `+3.6 ms` |

与矩阵乘法按维度超线性增长不同，增加 MLP 的训练步数或网络层数时，总耗时均呈清晰的**线性缩放规律**。

不过，基准测试属于粗粒度工具，只能回答“整体快不快”，无法定位具体时间花在了哪个算子或内核上。要进一步拆解耗时构成，需要进入 **Profiling（性能分析）**。

## 4 Profiling

PyTorch 内置了 [Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) 工具，可直接在 Python 环境中定位耗时分布，并通过调用栈追踪从 PyTorch 接口到底层 CUDA 内核的完整执行路径。

性能分析同样需要先预热、同步，再在 `torch.profiler.profile` 上下文中执行目标代码并汇总统计表：

```python
with torch.profiler.profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    with_stack=with_stack,
    experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True),
) as prof:
    run()
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 等待 CUDA 线程结束

table = prof.key_averages().table(
    sort_by="cuda_time_total", max_name_column_width=80, row_limit=10
)
```

<details>
<summary>展开查看完整可运行代码（profile() 函数，含预热与堆栈导出，共 30 行）</summary>

```python
def profile(description: str, run: Callable, num_warmups: int = 1, with_stack: bool = False):
    # 预热
    for _ in range(num_warmups):
        run()
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 等待CUDA线程结束
    
    # 使用性能分析器运行代码
    
    with torch.profiler.profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            # 输出堆栈跟踪以进行可视化
            with_stack=with_stack,
            #  需要导出堆栈跟踪以进行可视化
            experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True)) as prof:
        run()
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # 等待CUDA线程结束
    # 打印表格
    table = prof.key_averages().table(sort_by="cuda_time_total",
                                      max_name_column_width=80,
                                      row_limit=10)
    #text(f"## {description}")
    #text(table, verbatim=True)
    # Write stack trace visualization
    if with_stack:
        text_path = f"var/stacks_{description}.txt"
        svg_path = f"var/stacks_{description}.svg"
        prof.export_stacks(text_path, "self_cuda_time_total")
    return table
```

</details>

### 4.1 `sleep` 函数的性能分析

先用一个纯 Python 的 `sleep` 函数验证分析器的观测边界：

```python
sleep_function = lambda: time.sleep(50 / 1000)
sleep_profile = profile("sleep", sleep_function)
```

<div align="center">
  <img src="./images/7-3-sleep的性能分析.png" alt="7-3-sleep的性能分析" width="800">
  <p><em>图 3. sleep的性能分析</em></p>
</div>

观察图 3 会发现，`Self CPU time total` 仅记录了 `11.610 us`，且其中 100% 都来自 `cudaDeviceSynchronize`，50 毫秒的 `time.sleep` 并未出现。

> **核心结论**：`torch.profiler` 只追踪 PyTorch 算子与 CUDA API 调用，无法统计纯 Python 函数的执行时间。由于本例没有任何 PyTorch/GPU 计算任务，分析器唯一捕获到的事件就是外层包装函数调用的 `cudaDeviceSynchronize`。

### 4.2 矩阵加法的性能分析

下面来看具体的 GPU 算子。先定义一个通用辅助函数 `run_operation2`，负责构造两个服从高斯分布的随机 `dim × dim` 矩阵并返回待测闭包（后续第 4.3–4.5 节均直接复用该函数），然后测试两个 $2048 \times 2048$ 矩阵相加：

```python
def run_operation2(dim: int, operation: Callable) -> Callable:
    # 创建两个随机 dim x dim 矩阵（后续第 4.3–4.5 节均复用此辅助函数）
    x = torch.randn(dim, dim, device=get_device())
    y = torch.randn(dim, dim, device=get_device())
    return lambda: operation(x, y)

add_profile = profile("add", run_operation2(dim=2048, operation=lambda a, b: a + b))
```

<div align="center">
  <img src="./images/7-4-add的性能分析.png" alt="7-4-add的性能分析" width="800">
  <p><em>图 4. add的性能分析</em></p>
</div>

在 Python 中看似只调用了一次 `a + b`，但底层经历了多个执行阶段：

- **C++ 分派层**：经过 PyTorch 的 C++ 接口 `aten::add`（第 1 条记录），完成加法操作的封装与分派。
- **GPU 模板内核**：调用 `at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add...>`（第 2 条记录，其中 `4` 表示单线程向量化处理 4 个元素），执行实际逐元素加法。
- **启动与同步开销**：CPU 向 GPU 发起内核启动，并在完成后执行设备同步，两者同样消耗时间。

最终总耗时为：**CPU 上 1.4 毫秒，CUDA 上 17 微秒**。可见 GPU 实际计算极快，而 `aten::add` 等 CPU 端接口调用、内核启动和同步占据了主要耗时。

### 4.3 矩阵乘法

复用第 4.2 节的 `run_operation2`，先分析 $2048 \times 2048$ 矩阵乘法：

```python
matmul_profile = profile("matmul", run_operation2(dim=2048, operation=lambda a, b: a @ b))
```

矩阵乘法的调用路径与加法类似：Python 的 `a @ b` 先进入底层接口 `aten::matmul`，随后分派到 NVIDIA 高性能线性代数库 **CUTLASS** 的具体内核。内核名称中的参数体现了分块（Tile）尺寸、线程块数量等关键配置。

与矩阵加法不同的是，矩阵乘法计算量显著增加，因此在 CUDA 启动（`cuLaunchKernel`）和同步（`cudaDeviceSynchronize`）之外，GPU 侧的实际计算耗时大幅上升。

<div align="center">
  <img src="./images/7-5-矩阵乘法的性能分析.png" alt="7-5-矩阵乘法的性能分析" width="800">
  <p><em>图 5. 矩阵乘法的性能分析</em></p>
</div>

接下来将矩阵尺寸缩小到 $128 \times 128$，对比底层内核的变化：

```python
matmul_profile_128 = profile("matmul(dim=128)", run_operation2(dim=128, operation=lambda a, b: a @ b))
```

<div align="center">
  <img src="./images/7-6-矩阵乘法的性能分析2.png" alt="7-6-矩阵乘法的性能分析2" width="800">
  <p><em>图 6. 矩阵乘法的性能分析2</em></p>
</div>

通过 Profiler 输出的内核名称，可以直接读出大量底层实现细节。以图 5 中的 `cutlass_80_simt_sgemm_64x64x16` 为例：

- `cutlass`：使用 NVIDIA 的 CUTLASS 线性代数库。
- `80`：面向的 SM 架构版本（SM80 对应 Ampere/A100，在更高架构如 Hopper/H100 上也会兼容复用）。
- `sgemm`：单精度通用矩阵乘法（Single-precision GEMM）。
- `64x64x16`：内核使用的分块尺寸。

而切换到 $128 \times 128$ 小矩阵后（图 6），PyTorch 不再调用 CUTLASS，而是分派到专门的 `xmma_gemm` 内核（其中 `f32` 表示 float32，其余参数描述分块尺寸、流水线阶段与 Warp 配置）。

> **核心结论**：Python 层的同一个 `A @ B`，底层会根据矩阵维度和硬件条件自动分派到完全不同的 CUDA 内核。相比基准测试，Profiler 不仅能看耗时，还能直接透视底层分派策略。

---

### 4.4 `torch.cdist` 计算距离的复杂操作

前面的加法和矩阵乘法基本是一对一映射（一次高层调用对应一个核心内核）。下面看一个更复杂的组合算子——`torch.cdist`，用于计算矩阵 A 和 B 中所有向量之间的成对欧几里得距离：

```python
cdist_profile = profile("cdist", run_operation2(dim=2048, operation=lambda a, b: torch.cdist(a, b)))
```

<div align="center">
  <img src="./images/7-7-cdist的性能分析.png" alt="7-7-cdist的性能分析" width="800">
  <p><em>图 7. cdist的性能分析</em></p>
</div>

从图 7 可以看到，Python 层的 `cdist` 会依次进入 `aten::cdist` 和 `aten::euclidean_dist`，并进一步拆解为 `aten::matmul`、`aten::pow`、`aten::sum` 等一系列基础算子，每个算子各自触发对应的 CUDA 内核：

- **GEMM（矩阵乘法）**：占 GPU 执行时间的 **78%**，是绝对主导开销。
- **数组复制与连接**：占 GPU 执行时间的 **6%**。
- **向量化逐元素内核**：执行乘幂、开方等逐元素运算，占 **5%**。

> **核心结论**：矩阵乘法占据了 GPU 70% 以上的执行时间，因此应优先优化 GEMM 部分，而非盲目优化占比仅 5% 的逐元素操作。同时需注意，这些百分比反映的是 GPU 时间分布，不等同于程序端到端耗时占比。

---

### 4.5 GeLU 和 Softmax

继续观察两个常见非线性算子与加法组合时的内核调用情况。先看 `gelu(a + b)`：

```python
gelu_profile = profile("gelu", run_operation2(dim=2048, operation=lambda a, b: torch.nn.functional.gelu(a + b)))
```

GELU 的数学定义已在第 4 章介绍，这里重点观察 `a + b` 与 `gelu` 在分析器中分别对应的 CUDA 内核。

<div align="center">
  <img src="./images/7-8-gelu的性能分析.png" alt="7-8-gelu的性能分析" width="800">
  <p><em>图 8. gelu的性能分析</em></p>
</div>

图 8 清晰展示了两段独立调用：`aten::add` 及其 CUDA 逐元素加法内核完成 `a + b`，随后 PyTorch 内置的融合 GeLU 内核完成激活计算（约占 33% 的 GPU 时间）。

再看 `softmax(a + b, dim=-1)`，其算子映射模式类似：

```python
softmax_profile = profile("softmax", run_operation2(dim=2048, operation=lambda a, b: torch.nn.functional.softmax(a + b, dim=-1)))
```

<div align="center">
  <img src="./images/7-9-softmax的性能分析.png" alt="7-9-softmax的性能分析" width="800">
  <p><em>图 9. softmax的性能分析</em></p>
</div>

可以看到，单个 PyTorch 算子（如 `gelu`、`softmax`）在底层往往对应专门编写的融合内核。算子融合减少显存读写与内核启动的原理已在[第 6 章第 7.3 节](../chapter6/chapter6_第六章GPU和GPU相关的优化.md#73-算子融合)说明，第 5 节将用 GeLU 实战量化这一收益。

**PyTorch Profiler 汇总表的局限性**

当分析对象升级到第 3 节的多层 MLP 时，直接对 `profile()` 的 `key_averages()` 汇总表（`row_limit=10`）进行解读会遇到三个明显局限：

- **汇总口径不对等**：叶算子 `aten::mm` 的 `Self CUDA` 汇总了它触发的全部底层 GEMM 内核（约占 60%），而单个具体内核符号（如某个 `xmma` 变体，约占 31%）只对应其中一部分。
- **长尾内核被截断**：其余不同转置或分块变体往往被 `row_limit=10` 截断，难以拼出全貌。
- **缺少时间线视角**：扁平汇总表无法呈现各层前向、反向调用点与底层 CUDA 内核在时间上的对应关系。

对于包含大量算子的复杂模型，仅靠汇总表很难完整定位端到端瓶颈，需要借助时间线级分析工具。

---

### 4.6 专业级分析工具 Nsight Systems

NVIDIA 提供的专业级工具 **Nsight Systems** 可以在同一条时间线上追踪 CPU 与 GPU 的全部执行活动，直观展现各阶段的耗时、依赖与资源调度。

<div align="center">
  <img src="./images/7-10-NsightSystems.png" alt="7-10-NsightSystems" width="800">
  <p><em>图 10. NsightSystems</em></p>
</div>

配合 NVTX 对关键代码段打标签（如 `define_model`），分析器能在时间线上清晰标出每个逻辑阶段的起止范围，方便快速定位热点区间。

<div align="center">
  <img src="./images/7-12-NsightSystems2.png" alt="7-12-NsightSystems2" width="800">
  <p><em>图 11. NsightSystems2</em></p>
</div>

例如从图 11 可以看到，程序启动后 CPU 会先完成环境初始化、库加载和模型构建，在此期间 GPU 一直处于等待状态，直到计算任务真正提交后才开始忙碌。

> **核心结论**：Nsight Systems 的核心价值在于通过 CPU/GPU 联合时间线，暴露初始化开销、CPU 调度瓶颈与 GPU 空闲气泡，从而锁定真正值得优化的端到端环节。

至此，我们完成了三类常用测量与分析工具的实战，按定位场景汇总如下：

| 工具 | 适用问题 | 分析粒度 | 核心优势 |
| :--- | :--- | :--- | :--- |
| **Benchmarking**（自写计时） | 整体有多快？哪个实现更快？ | 端到端粗粒度 | 简单直观，适合横向对比与规模缩放测试 |
| **PyTorch Profiler** | 时间花在哪些算子和内核上？ | 算子级 / 内核级 | 内置 Python 环境，映射 `aten` 算子到底层内核与调用栈 |
| **Nsight Systems** | CPU 与 GPU 如何协作？哪里空闲？ | 系统级时间线 | 全局时间线 + NVTX 标注，定位初始化、调度与 GPU 空闲 |


## 5 内核融合（Kernel Fusion）

算子融合的原理、显存搬运开销与示意图已在[第 6 章第 7.3 节](../chapter6/chapter6_第六章GPU和GPU相关的优化.md#73-算子融合)详细介绍。本节直接进入 GeLU 实战：先对比 PyTorch 原生实现与手工组合算子的耗时和内核调用，再用 CUDA、Triton 和 `torch.compile` 逐一验证优化效果。

---

### 5.1 PyTorch 和手工实现 GeLU 的内核

GeLU 的数学背景参见第 4 章。我们先写出两个数值等价的版本——原生版通过 `approximate="tanh"` 使用双曲正切近似，与手工版本保持一致：

```python
# 1. PyTorch 原生实现（使用 tanh 近似，以匹配后续手写实现）
def pytorch_gelu(x: torch.Tensor):
    return torch.nn.functional.gelu(x, approximate="tanh")

# 2. 手工组合实现
def manual_gelu(x: torch.Tensor):
    return 0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))
```

手写版本对应公式：

$$
0.5 x \left(1 + \tanh\left(0.79788456 \left(x + 0.044715 x^3\right)\right)\right)
$$

该公式包含立方、常数乘法、加法、双曲正切以及与 $0.5$ 和 $x$ 的乘法等一连串逐元素运算。若每个子运算都拆成独立 CUDA 内核执行，效率会明显偏低。

首先验证两个实现的数值一致性：

```python
x = torch.tensor([1.])
y1 = pytorch_gelu(x)
y2 = manual_gelu(x)
assert torch.allclose(y1, y2)  # 检查结果是否匹配
```

<div align="center">
  <img src="./images/7-13-两个gelu的计算结果.png" alt="7-13-两个gelu的计算结果" width="800">
  <p><em>图 12. 两个gelu的计算结果</em></p>
</div>

图 12 确认两者计算结果一致（同样可在随机高斯张量上系统验证）。接下来在 $16384 \times 16384$ 的大张量上进行基准测试：

```python
def run_operation1(dim: int, operation: Callable) -> Callable:
    # 创建一个 dim x dim 的随机矩阵，返回执行该操作的闭包
    x = torch.randn(dim, dim, device=get_device())
    return lambda: operation(x)

manual_time = benchmark("manual_gelu", run_operation1(dim=16384, operation=manual_gelu))
pytorch_time = benchmark("pytorch_gelu", run_operation1(dim=16384, operation=pytorch_gelu))
```

<div align="center">
  <img src="./images/7-14-两个gelu的时间.png" alt="7-14-两个gelu的时间" width="800">
  <p><em>图 13. 两个gelu的时间</em></p>
</div>

实测结果差距悬殊：手工实现耗时 **8.1 毫秒**，而 PyTorch 原生实现仅需 **1.1 毫秒**。

---

### 5.2 对两个实现进行性能分析

用第 4 节的 `profile()` 透视两者底层的 CUDA 内核调用：

```python
manual_gelu_profile = profile("manual_gelu", run_operation1(dim=16384, operation=manual_gelu))
pytorch_gelu_profile = profile("pytorch_gelu", run_operation1(dim=16384, operation=pytorch_gelu))
```

<div align="center">
  <img src="./images/7-15-手动gelu的性能分析.png" alt="7-15-手动gelu的性能分析" width="800">
  <p><em>图 14. 手动 gelu 的性能分析</em></p>
</div>

剖析图 14 的底层执行过程，可以看到未融合实现慢约一个数量级的根本原因：

- **拆分为 9 个独立 CUDA 内核**：虽然每个子算子都做了向量化，但整个表达式仍被拆成了 6 次乘法、2 次加法和 1 次 `tanh`。
- **HBM 访存量膨胀超 10 倍**：对于 $16384 \times 16384$（约 1 GiB）的大张量，每个内核都要从 HBM 读入输入并将中间结果写回 HBM，导致 `Self CUDA` 从 `0.702 ms` 暴增至 `7.669 ms`，还叠加了多次内核启动开销。

<div align="center">
  <img src="./images/7-16-pytorch的gelu的性能分析.png" alt="7-16-pytorch的gelu的性能分析" width="800">
  <p><em>图 15. PyTorch gelu 的性能分析</em></p>
</div>

相比之下，图 15 显示 PyTorch 原生 GeLU 仅启动了**单个 CUDA 内核**就完成全部计算，因此速度快了数倍。下面我们通过 C++/CUDA API 亲手编写一个融合内核来复现这一效果。

---

### 5.3 使用 C++ API 编写内核

一次 CUDA 内核启动对应一个由多个 Block 组成的 Grid。对于一维连续数据，GPU 端内核通过全局坐标公式定位每个线程负责的元素，CPU 端包装函数则负责合法性检查与网格配置。

下面先看最核心的 GPU 内核函数 `gelu_kernel`（完整 `gelu.cu` 含头文件与 CPU 包装函数见下方折叠块）：

```cpp
__global__ void gelu_kernel(float* in, float* out, int num_elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_elements) {
        float x = in[i];
        out[i] = 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
    }
}
```

<details>
<summary>展开查看完整可运行代码（gelu.cu，含头文件与 CPU 包装函数，共 35 行）</summary>

```cpp
// 文件保存为 gelu.cu
// Python 端通过 cuda_gelu_src = open("gelu.cu").read() 调用
#include <math.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

// 第一部分：内核
__global__ void gelu_kernel(float* in, float* out, int num_elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_elements) {
        float x = in[i];
        out[i] = 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
    }
}

inline unsigned int cdiv(unsigned int a, unsigned int b) {
    return (a + b - 1) / b;
}

// 第二部分：包装函数
torch::Tensor gelu(torch::Tensor x) {
    TORCH_CHECK(x.device().is_cuda());
    TORCH_CHECK(x.is_contiguous());

    torch::Tensor y = torch::empty_like(x);
    int num_elements = x.numel();
    int block_size = 1024;
    int num_blocks = cdiv(num_elements, block_size);

    gelu_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), num_elements);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return y;
}
```

</details>

这份代码由两部分协作完成：

**第一部分：GPU 内核（`gelu_kernel`）**

- **声明与全局索引**：`__global__` 声明函数在 GPU 上执行；每个线程通过 `int i = blockIdx.x * blockDim.x + threadIdx.x;` 计算自己负责的一维全局坐标（由 Block 索引、每块线程数和块内线程索引组合得到）。
- **边界检查与融合计算**：线程总数可能略多于元素数，必须用 `if (i < num_elements)` 防止越界访问；合法线程一次读入 `in[i]`，在寄存器内直接完成全部 GeLU 计算并写回 `out[i]`。

**第二部分：CPU 包装函数（`gelu`）**

- **输入检查**：`TORCH_CHECK(x.device().is_cuda())` 确保张量位于 GPU 上；`TORCH_CHECK(x.is_contiguous())` 确保内存连续，避免按一维偏移寻址出错。
- **分配输出张量**：使用 `torch::empty_like(x)` 而非 `zeros_like`，因为内核会完整覆写每个位置，省去不必要的清零开销。
- **计算网格并启动**：取 `block_size = 1024`（实际应结合基准测试调优），用 `num_blocks = cdiv(num_elements, block_size)` 向上取整覆盖全部元素，再以 `gelu_kernel<<<num_blocks, block_size>>>(...)` 启动内核，并通过 `C10_CUDA_KERNEL_LAUNCH_CHECK()` 检查启动状态。

在 Python 端，借助 `torch.utils.cpp_extension.load_inline` 可以直接即时编译 `gelu.cu` 并绑定为可调用函数：

```python
# 调试阶段建议开启同步模式，确保 CUDA 错误及时暴露（正式测速时可关闭）
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

module = load_inline(
    cuda_sources=[open("gelu.cu").read()],
    cpp_sources=["torch::Tensor gelu(torch::Tensor x);"],
    functions=["gelu"],
    extra_cflags=["-O2"],
    verbose=True,
    name="inline_gelu",
    build_directory="var/cuda_gelu",
)
cuda_gelu = getattr(module, "gelu")
```

<details>
<summary>展开查看完整可运行代码（create_cuda_gelu()，共 35 行）</summary>

```python
# 在python中编译运行
# CUDA 是 C/C++ 的扩展，具有管理 GPU 的 API
# 写 f(i)，CUDA 内核计算 f(i) 对所有 i

import os
import torch
from torch.utils.cpp_extension import load_inline

# 设置调试模式，这样如果出现错误，CUDA 会告诉你出了什么问题。
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"


def create_cuda_gelu():

    cuda_gelu_src = open("gelu.cu").read()
    # C++代码中定义了 gelu 函数

    cpp_gelu_src = "torch::Tensor gelu(torch::Tensor x);"
    # 编译 CUDA 代码并将其绑定到 Python 模块。
    ensure_directory_exists("var/cuda_gelu")
    if not torch.cuda.is_available():
        return None
    
    # ` load_inline ` 函数使得编写 CUDA 代码并将其绑定到 Python 模块以立即使用变得方便。  
    module = load_inline(
        cuda_sources=[cuda_gelu_src],
        cpp_sources=[cpp_gelu_src],
        functions=["gelu"],
        extra_cflags=["-O2"],
        verbose=True,
        name="inline_gelu",
        build_directory="var/cuda_gelu",
    )
    cuda_gelu = getattr(module, "gelu")
    return cuda_gelu
```

</details>

> **调试提示**：开发和排错阶段开启 `CUDA_LAUNCH_BLOCKING=1` 会牺牲部分运行时性能，但能让越界访问、非法指令等异步 CUDA 报错在对应代码行立即抛出，大幅降低调试难度。

验证 CUDA 版本与手工实现数值一致后，执行基准测试与性能分析：

```python
if cuda_gelu is not None:
    cuda_time = benchmark("cuda_gelu", run_operation1(dim=16384, operation=cuda_gelu))
    cuda_gelu_profile = profile("cuda_gelu", run_operation1(dim=16384, operation=cuda_gelu))
```

<div align="center">
  <img src="./images/7-17-cuda的gelu的性能分析.png" alt="7-17-cuda的gelu的性能分析" width="800">
  <p><em>图 16. cuda的gelu的性能分析</em></p>
</div>

从图 16 可以看到，手写 CUDA 融合内核将耗时从 8.1 毫秒直接降至约 **1.8 毫秒**。虽然距离 PyTorch 原生深度调优版（1.1 毫秒）还有一定差距，但已取得数倍提速。

<div align="center">
  <img src="./images/7-18-cuda的gelu的性能分析2.png" alt="7-18-cuda的gelu的性能分析2" width="800">
  <p><em>图 17. CUDA 版 GELU 性能分析</em></p>
</div>

查看图 17 的 Profiler 结果，除 `aten::empty_like`、`aten::empty_strided` 等张量分配以及启动同步开销外，GPU 时间 **100%** 都集中在单个 `gelu_kernel` 上。对比第 5.2 节的 9 个内核调用，这直接证实了算子融合已成功生效。

除了直接写 C++/CUDA，我们还可以使用更友好的 Python 抽象来编写 GPU 内核——下面进入 **Triton**。

## 6 Triton

Triton 是 OpenAI 在 2021 年推出的领域特定语言（DSL），开发者可用熟悉的 Python 语法直接编写高性能 GPU 内核，重点关注 **Block（数据块）** 而非单个线程。

在 Triton 中，通常用 `tl.program_id` 定位当前程序实例处理的数据块，用 `tl.load` / `tl.store` 读写显存，并通过块内归约和 `tl.dot` 完成计算。线程映射等底层细节由编译器接管，而数据块划分与边界检查仍需在代码中显式写出。

相比手写 CUDA，Triton 常常能写出接近甚至超越许多原生 PyTorch 实现的高性能内核，且全程留在 Python 环境中开发与调试，门槛低得多。

---

### 6.1 使用 Triton 编写

**1. Triton 实现 Softmax（整行装入一个块）**

当矩阵一行的长度不超过单个数据块大小 `BLOCK_SIZE`（且能装入片上寄存器/SRAM）时，可以将一整行交给一个程序实例处理。注意 Triton 要求 `BLOCK_SIZE` 为 2 的幂且满足 `BLOCK_SIZE >= n_cols`，块内操作会自动完成归约与广播，写起来几乎与普通 PyTorch 一致：

```python
@triton.jit
def softmax_kernel(x_ptr, y_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)          # 每个块负责一行
    row_start = pid * n_cols        # 该行的起始地址
    offsets = row_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < (pid + 1) * n_cols  # 确保不越界

    x = tl.load(x_ptr + offsets, mask=mask, other=-float('inf'))
    x_max = tl.max(x, axis=0)       # 求最大值（数值稳定）
    x_exp = tl.exp(x - x_max)
    x_sum = tl.sum(x_exp, axis=0)
    y = x_exp / x_sum
    tl.store(y_ptr + offsets, y, mask=mask)
```

启动时网格大小等于行数，每个程序实例独自完成整行 softmax，**只需一次 HBM 读写**，无需跨块通信。

---

**2. Triton 实现行求和（数据超过块大小，需分块归约）**

当行长度超过单次能处理的 `BLOCK_SIZE` 时，需要在程序实例内**沿列方向循环处理多个 tile**：用长度为 `BLOCK_SIZE` 的块级向量累加器累加每个 tile，最后再对累加器执行块内归约：

```python
@triton.jit
def row_sum_kernel(x_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)          # 负责第pid行
    row_start = pid * N
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)  # 块级向量累加器

    for start in range(0, N, BLOCK_SIZE):
        offsets = row_start + start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < row_start + N
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        acc += x                     # 累加当前tile

    result = tl.sum(acc, axis=0)     # 块内归约求和
    tl.store(y_ptr + pid, result)    # 标量结果写回
```

关键要点：

- **沿列分块遍历**：外层循环每次加载一个 tile，无效位置用 `other=0.0` 填充后累加进 `acc`。
- **循环末尾块内归约**：通过 `tl.sum(acc, axis=0)` 汇总出整行总和并写回标量。
- **通用分块范式**：这种**块内循环 + 局部累加 + 最后归约**的模式，也是后续大矩阵分块乘法的基础。

---

**3. Triton 实现矩阵乘法**

设 A 为 $M \times K$ 矩阵、B 为 $K \times N$ 矩阵、C 为 $M \times N$ 矩阵（假设行优先连续存储）。每个程序实例负责输出 C 的一个 `BLOCK_M × BLOCK_N` 数据块，沿 K 维循环加载输入块并用 `tl.dot` 累加部分结果（重点关注二维索引、掩码保护与输出写回）：

```python
@triton.jit
def matmul_kernel(A_ptr, B_ptr, C_ptr, M, N, K,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        b_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
        a = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :], mask=a_mask, other=0.0)
        b = tl.load(B_ptr + offs_k[:, None] * N + offs_n[None, :], mask=b_mask, other=0.0)
        acc += tl.dot(a, b)

    # 可选：若需融合激活函数（如 ReLU），可在写回前添加 acc = tl.maximum(acc, 0)
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=c_mask)
```

实现细节：

- **二维网格与 K 维分块**：网格对应输出矩阵 C 的 tile 划分，沿 K 维循环加载 A、B 子块以利用片上数据复用。
- **就地融合激活**：`tl.dot` 完成局部矩阵乘累加后，可在写回 HBM 前直接叠加 ReLU 等逐元素激活函数，零额外访存。
- **超参数搜索**：`BLOCK_M`、`BLOCK_N`、`BLOCK_K` 等分块尺寸在工程中通常借助 Triton 自动调优工具搜索最优组合。

---

**4. Triton 实现 GeLU**

包装函数 `triton_gelu` 与 CUDA 版本思路一致：断言输入在 GPU 上且内存连续，用 `empty_like` 分配输出张量 `y`，计算所需 block 数后调用 `triton_gelu_kernel[(num_blocks,)](...)`。

内核第一步计算块级全局偏移向量：

```python
pid = tl.program_id(axis=0)
block_start = pid * BLOCK_SIZE
offsets = block_start + tl.arange(0, BLOCK_SIZE)
```

这里 `block_start` 是当前 block 的起始坐标，`tl.arange(0, BLOCK_SIZE)` 生成块内相对偏移，相加得到的 `offsets` **是一个向量**——体现了 Triton 以 block 为单位的向量化编程模型。

接着用 `mask = offsets < num_elements` 屏蔽末尾越界位置，一次性通过 `x = tl.load(x_ptr + offsets, mask=mask)` 加载整个块，并执行数值稳定的 GeLU 计算：

```python
a = 0.79788456 * (x + 0.044715 * x * x * x)
# 利用 0.5 * (1 + tanh(a)) = sigmoid(2a)，避免直接计算 (exp(2a)-1)/(exp(2a)+1) 在 x >= 10.07 (FP32) 时因 inf/inf 溢出产生 NaN
# 也可在 Triton 3.x 中调用 from triton.language.extra import libdevice; tanh = libdevice.tanh(a)
y = x * tl.sigmoid(2.0 * a)
```

> **数值稳定性说明**：这里利用恒等式 $\frac{1 + \tanh(a)}{2} = \sigma(2a)$，直接调用 Triton 内置的 `tl.sigmoid`。若改写成 `(tl.exp(2 * a) - 1) / (tl.exp(2 * a) + 1)`，在 FP32 下当 $x \ge 10.07$ 时 `tl.exp(2 * a)` 会上溢为 `inf`，进而产生 `inf / inf = NaN`。

计算完成后，调用 `tl.store(y_ptr + offsets, y, mask=mask)` 将结果写回输出张量。

---

### 6.2 Triton 的测试

将四种 GeLU 实现放在同一 $16384 \times 16384$ 规模下横向基准测试，并对 Triton 版本做性能分析：

```python
manual_time = benchmark("manual_gelu", run_operation1(dim=16384, operation=manual_gelu))
pytorch_time = benchmark("pytorch_gelu", run_operation1(dim=16384, operation=pytorch_gelu))
cuda_time = benchmark("cuda_gelu", run_operation1(dim=16384, operation=create_cuda_gelu()))
triton_time = benchmark("triton_gelu", run_operation1(dim=16384, operation=triton_gelu))
triton_gelu_profile = profile("triton_gelu", run_operation1(dim=16384, operation=triton_gelu))
```

<div align="center">
  <img src="./images/7-19-triton的gelu的性能分析.png" alt="7-19-triton的gelu的性能分析" width="800">
  <p><em>图 18. triton 的 GELU 实现性能分析</em></p>
</div>

实测结果如下：手工实现 **8.1 ms**、PyTorch 原生 **1.1 ms**、手写 CUDA **1.84 ms**、Triton **1.848 ms**。

虽然 Triton 耗时与手写 CUDA 几乎持平，但开发体验轻松得多——全程在 Python 中以 block 为单位自然表达向量化计算；面对更复杂的算子时，Triton 自动接管了大量底层内存与线程编排细节，综合性价比很高。

<div align="center">
  <img src="./images/7-20-triton的gelu的性能分析2.png" alt="7-20-triton的gelu的性能分析" width="800">
  <p><em>图 19. triton的gelu的性能分析</em></p>
</div>

图 19 的 Profiler 结果再次确认：单个融合后的 Triton 内核承担了全部 GPU 计算时间。

## 7 `torch.compile`

相比手动编写 CUDA 或 Triton 内核，`torch.compile` 可以用一行代码开启自动编译优化：

```python
compiled_gelu = torch.compile(manual_gelu)
```

`torch.compile` 会捕获并优化 PyTorch 计算图，由后端 TorchInductor 自动完成算子融合与代码生成。以手工 GeLU 为例，立方、乘法、加法和 `tanh` 等连续运算会被自动融合为单个 Triton kernel，显著减少启动次数与中间张量读写。

需要注意：**编译后的代码在语义上与原始实现等价，但由于浮点运算顺序和底层数学指令可能发生变化，不保证逐 bit 数值完全相同**。因此同样应先做数值容差校验：

```python
def pytorch_compilation():
    compiled_gelu = torch.compile(manual_gelu)
    check_equal(compiled_gelu, manual_gelu)
    if not torch.cuda.is_available():
        return
```

将 `torch.compile` 与前面几种实现放在一起对比耗时：

<div align="center">
  <img src="./images/7-21-compile的的时间消耗.png" alt="7-21-compile的的时间消耗" width="800">
  <p><em>图 20. compile的的时间消耗</em></p>
</div>

在图 20 的实测中，手工版 8.1 ms、原生 PyTorch 1.1 ms、手写 CUDA 1.81 ms，而 **`torch.compile` 仅需 1.47 ms**，直接超越了我们手写的 CUDA 与 Triton 版本。

<div align="center">
  <img src="./images/7-22-compile的gelu的性能分析.png" alt="7-22-compile的gelu的性能分析" width="800">
  <p><em>图 21. compile的gelu的性能分析</em></p>
</div>

图 21 同样验证了编译器已将全部运算融合成单个内核。下面把本章 GeLU 五种实现的实测数据与工程权衡汇总对比：

| 实现方式 | 实测耗时（16384×16384） | 内核数 | 编程成本与适用场景 |
| :--- | :--- | :--- | :--- |
| **手工 PyTorch**（未融合） | `8.1 ms` | 9 个 | 极低；仅适合原型验证，中间张量反复读写 HBM |
| **原生 PyTorch** (`F.gelu`) | `1.1 ms` | 1 个 | 零开发成本；官方深度调优，标准算子首选 |
| **手写 CUDA** (`gelu.cu`) | `1.81–1.84 ms` | 1 个 | 高（C++/CUDA + 调试）；需精细掌控硬件细节时使用 |
| **Triton** (`triton_gelu`) | `1.848 ms` | 1 个 | 中（Python 块级 DSL）；自定义复杂融合算子性价比高 |
| **`torch.compile`** | `1.47 ms` | 1 个（自动融合） | 极低（1 行代码）；静态/规律形状的逐元素融合首选 |

### 7.1 选型指南：手写 CUDA vs Triton vs `torch.compile`

在真实工程中，不同抽象层级各有最佳发力点：

| 方案 | 抽象层级 | 核心优势 | 推荐适用场景 |
| :--- | :--- | :--- | :--- |
| **`torch.compile`** | 计算图级（自动 JIT） | 零侵入自动融合与内核选择，迭代成本最低 | 常规训练/推理、形状规律的逐元素链式运算（优化首选起点） |
| **Triton** | Block 块级（Python DSL） | 自动处理线程映射与片上内存编排，开发效率高 | 编译器难以自动融合的定制算子（如 FlashAttention、定制归一化） |
| **手写 CUDA** | Thread 线程级（C++） | 完全掌控寄存器、共享内存、指令流水线与新硬件特性 | 极致吞吐核心算子、新架构特性挖掘或基础算子库研发 |

> **核心结论**：对于简单的算子融合和矩阵乘法这类场景，只要形状信息已知，`torch.compile` 就能自动选择合适的内核，人工很难在这些方面做得更好。实际调优建议按 **原生算子 → `torch.compile` → Triton → 手写 CUDA** 的顺序逐级深入。

## 8 总结与测试题

### 8.1 课程总结

- **从原理到代码的权衡**：本章将第 6 章的 GPU 架构、算子融合与访存优化思路落实到 GeLU 实战，系统对比了原生 PyTorch、手写 CUDA、Triton 与 `torch.compile` 在开发复杂度与性能之间的取舍。
- **警惕“越底层越快”的误区**：看似简单的算子仍可能遭遇索引越界、数据布局不匹配、寄存器压力与数值溢出等问题。代码更底层或内核更少并不必然更快，每次优化都必须先验证数值正确性，再用含预热、同步与重复测量的基准测试量化收益。
- **建立端到端调优闭环**：在真实训练与推理中，需借助 PyTorch Profiler 与 Nsight Systems 将局部算子放回 CPU/GPU 端到端时间线中定位瓶颈，再有针对性地采取融合、调参或编译优化，最后重新复测，形成**“测量—分析—优化—验证”**的闭环。

---

### 8.2 测试题

1. 基准测试为什么需要预热、CUDA 同步和重复测量？比较 `torch.compile` 时，如何区分首次编译耗时与稳定运行耗时？

2. 基准测试与性能分析分别回答什么问题？当 CPU 耗时明显高于 CUDA 耗时时，如何结合 Profiler 和 Nsight Systems 定位开销？

3. 手工组合 PyTorch 算子的 GeLU 为什么可能比融合实现慢？为什么融合成一个内核后，仍不一定超过 PyTorch 原生实现？

4. Triton 中的 `tl.program_id`、`tl.arange` 和 `mask` 分别有什么作用？输入为 1000 个元素、`BLOCK_SIZE=256` 时，需要多少个程序实例，哪些偏移量应被屏蔽？

5. 某个 GeLU 内核耗时减半，但端到端推理几乎没有加速，应如何继续定位瓶颈？如何权衡原生实现、`torch.compile`、Triton 和手写 CUDA 的收益与成本？

## 参考资料

- [性能分析（Profiling）工具](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
