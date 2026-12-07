# 第 7 章 GPU高性能编程

[第 6 章](../chapter6/chapter6_第六章GPU和GPU相关的优化.md)讲解了 GPU 架构、执行模型、分层内存与常见优化原理。本章聚焦工程落地，学习如何量化性能、定位瓶颈，并用 CUDA、Triton 与 `torch.compile` 实现并验证优化。

> **本章主线**：围绕**“如何把第 6 章的 GPU 优化原理落地成可验证的高性能内核”**展开——先速览硬件编程约束（Bank Conflict、延迟隐藏、寄存器占用率），再建立**先测量、后优化**的工具链（Benchmarking 端到端耗时 → PyTorch Profiler 算子归因 → Nsight Systems 全链路时间线），随后以 **GeLU 算子融合**为统一标尺横向实战（手工 PyTorch `8.1 ms` → 原生 PyTorch `1.1 ms` → 手写 CUDA `~1.8 ms` → Triton 块级编程 `1.73–1.85 ms` → `torch.compile` `1.47 ms`），最后提炼工程选型原则。

## 1 本章学习目标

学习完本章，应能掌握以下内容：

- 运用执行模型与分层内存约束，分析线程块配置、寄存器占用率与访存方式对内核性能的影响。
- 掌握 Benchmarking、PyTorch Profiler 与 Nsight Systems 三级测量工具，定位真实端到端瓶颈。
- 以 GeLU 算子融合为例，横向对比原生 PyTorch、手写 CUDA、Triton 与 `torch.compile` 的性能与实现成本。
- 理解 Triton 以块为中心的编程模型，明确何时直接依赖编译器、何时手写底层内核。

## 2 回顾 GPU 架构与执行模型

要把第 6 章的硬件原理转化为可写、可调的内核代码，先速览直接左右实测性能的几项底层编程约束。

---

### 2.1 编程细节

**共享内存 bank conflict**

共享内存划分为 32 个 bank，每个 bank 宽 4 字节。**同一时钟周期内，每个 bank 只能服务一个 32 位地址的访问**（同一 warp 内多线程读取同 bank 的相同地址会触发广播，不产生冲突）；若访问同 bank 的不同地址，则发生 bank conflict 并串行化。

**延迟隐藏与驻留 Warp**

当 warp 等待高延迟访存（如读 HBM）时，SM 调度器会零开销切换到其他就绪 warp。只要 SM 上驻留足够多的就绪 warp，计算单元就能保持忙碌——这是 GPU 依赖海量线程隐藏延迟的根本原因。

**占用率与寄存器压力**

寄存器用量直接限制 SM 可同时驻留的 Block/Warp 数量（详见第 6 章），并可能引发尾波（tail wave）导致部分 SM 空闲。以 **B200** 为例，设每 Block 含 128 线程、每线程用 160 个寄存器：

- **每 Block 寄存器需求**：$128 \times 160 = 20480$
- **每 SM 最大驻留 Block 数**：B200 每 SM 共 65536 个寄存器，最多整块驻留 $\lfloor 65536 / 20480 \rfloor = 3$ 个 Block
- **每 SM 驻留 Warp 数**：每 Block 含 $128 / 32 = 4$ 个 Warp，共 $3 \times 4 = 12$ 个 Warp
- **Warp 占用率**：B200 每 SM 上限为 64 个 Warp，占用率仅为 $12 / 64 = 18.75\%$

实际调优时高占用率并非唯一目标，还需在寄存器溢出与指令级并行度（ILP）之间权衡。

**线程粗化（Thread Coarsening）**

轻量逐元素算子若每线程只处理 1 个元素，调度与索引开销偏高。让每线程处理多个元素（如 8 个）可减少线程总数、摊薄开销，并提升 ILP 或配合向量化访存（注：纯逐元素操作无数据复用，不会改变算术强度）。

**硬件约束与瓶颈判断**

后续所有测速与分析都沿用第 6 章的 Roofline 思路：结合规模、数据类型与实际内核，判断耗时瓶颈在计算、访存还是启动调度。

> **Block 调度补充**：Block 将紧密协作的 Warp 打包以便共享内存通信与同步；硬件必须将整个 Block 完整调度到同一个 SM 上执行，不能跨 SM 拆分。

## 3 性能分析方法

摸清硬件约束后，切忌凭直觉猜瓶颈——性能优化必须坚持**“先测量、后优化”**，第一步是用基准测试（Benchmarking）获取可靠的端到端耗时。

> **核心原则**：硬件与编译工具链会持续演进，但**写出高性能代码永远离不开持续测量与性能分析**。

---

### 3.1 基准测试

我们先构造一个由多层 `Linear + GeLU` 组成的简单 MLP 负载，连续执行 `num_steps` 步前向、均值池化与反向传播：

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

整体测量流程分两步——先测总耗时（Benchmarking），再查时间归属（Profiling）：

```python
def benchmarking_and_profiling():
    run_mlp(dim=128, num_layers=16, batch_size=128, num_steps=5)()
    benchmarking()  # 端到端需要多长时间？
    profiling()     # 时间具体花在哪里？
```

基准测试用于横向对比原生 PyTorch、CUDA、Triton 与 `torch.compile` 的端到端耗时，并观察性能随规模的缩放规律。复用 `benchmark` 函数时必须守住三条铁律：

- **预热（Warmup）**：排除首次运行的编译、缓存与初始化开销，确保测到稳态耗时。
- **CUDA 同步（`torch.cuda.synchronize()`）**：CPU 异步分发内核后即返回，不显式阻塞等待 GPU 算完会导致计时严重偏低（若 GPU 已完成则立即返回）。
- **多次重复取均值**：平滑单次运行的温控与调度抖动。

```python
def benchmark(description: str, run: Callable, num_warmups: int = 1, num_trials: int = 3):
    """预热后重复运行 num_trials 次，返回平均耗时（ms）。"""
    for _ in range(num_warmups):
        run()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times: list[float] = []
    for trial in range(num_trials):
        start_time = time.time()
        run()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.time()
        times.append((end_time - start_time) * 1000)
    return mean(times)
```

---

### 3.2 矩阵乘法的基准测试

以下实测截图来自原课程在 **H100 GPU（80GB HBM3）** 上的结果（`run_operation2` 生成两个随机 `dim × dim` 矩阵并返回闭包，定义见第 4.2 节）：

```python
benchmark("sleep", lambda: time.sleep(50 / 1000))  # 校验计时函数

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

图 1 展示了典型的**超线性缩放**规律：

- **小尺寸（1024–2048）**：耗时约 `0.84–0.87 ms` 几乎持平，此时内核启动等固定开销占主导。
- **大尺寸（4096 及以上）**：耗时从 `3.15 ms` → `21.69 ms` → `162.94 ms` 逼近 $8\times$ 增长（对应 $16384$ 维下约 `54 TFLOP/s` 的 H100 FP32 吞吐）。尽管超缓存后分块访存量按 $O(n^3/\sqrt{M})$ 缩放，但片上复用使算术强度越过 Roofline 拐点进入**计算受限区**，$O(n^3)$ 计算量成为主导。

---

### 3.3 MLP 的基准测试

以 `dim=256, num_layers=4, batch_size=256, num_steps=2` 为基线，对四个超参分别做 `2x`–`5x` 缩放（下方展示核心模板，完整四维循环见折叠代码）：

```python
dim, num_layers, batch_size, num_steps = 256, 4, 256, 2
mlp_base = benchmark(
    "run_mlp",
    run_mlp(dim=dim, num_layers=num_layers, batch_size=batch_size, num_steps=num_steps),
)

# 沿训练步数缩放（num_layers / batch_size / dim 结构相同，见折叠块）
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

| 实验组 | 配置变化 | 实测耗时（ms） | 缩放规律 |
| :--- | :--- | :--- | :--- |
| 基准配置 (`mlp_base`) | 256 维、4 层、batch 256、2 步 | `6.29` | 基线耗时 |
| 训练步数扩展 (`2x`–`5x`) | 4 / 6 / 8 / 10 步 | `11.33` / `16.76` / `22.03` / `27.31` | 线性增长，每档约 `+5.3 ms` |
| 网络层数扩展 (`2x`–`5x`) | 8 / 12 / 16 / 20 层 | `9.70` / `13.27` / `16.86` / `20.43` | 线性增长，每档约 `+3.6 ms` |

上表表明，增加步数（每档约 `+5.3 ms`）或层数（每档约 `+3.6 ms`）仅重复固定规模的前反向内核序列，因此耗时呈清晰的**线性缩放**。

不过基准测试只能回答“整体快不快”，无法定位具体耗时的算子或内核；要拆解耗时归属，需进入 **Profiling**。

## 4 Profiling

拿到总耗时后，第二步是用 PyTorch 内置 [Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) 做算子级归因，追踪 Python 接口到底层 CUDA 内核的执行路径。

分析前同样需预热与同步，再在 `torch.profiler.profile` 上下文中统计耗时表：

```python
with torch.profiler.profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    with_stack=with_stack,
    experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True),
) as prof:
    run()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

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

先用纯 Python `sleep` 测试分析器的观测边界：

```python
sleep_function = lambda: time.sleep(50 / 1000)
sleep_profile = profile("sleep", sleep_function)
```

<div align="center">
  <img src="./images/7-3-sleep的性能分析.png" alt="7-3-sleep的性能分析" width="800">
  <p><em>图 3. sleep的性能分析</em></p>
</div>

图 3 中 50 ms 的 `time.sleep` 完全未出现，仅捕获到外层同步调用 `cudaDeviceSynchronize`（`11.610 us`）。这说明 `torch.profiler` **只追踪 PyTorch 算子与 CUDA API**，无法统计纯 Python 耗时。

### 4.2 矩阵加法的性能分析

定义通用辅助函数 `run_operation2`（第 4.3–4.5 节均复用），先分析 $2048 \times 2048$ 矩阵相加：

```python
def run_operation2(dim: int, operation: Callable) -> Callable:
    # 创建两个随机 dim x dim 矩阵（第 4.3–4.5 节复用）
    x = torch.randn(dim, dim, device=get_device())
    y = torch.randn(dim, dim, device=get_device())
    return lambda: operation(x, y)

add_profile = profile("add", run_operation2(dim=2048, operation=lambda a, b: a + b))
```

<div align="center">
  <img src="./images/7-4-add的性能分析.png" alt="7-4-add的性能分析" width="800">
  <p><em>图 4. add的性能分析</em></p>
</div>

图 4 揭示了看似简单的 `a + b` 背后的多层执行路径：

- **分派与向量化内核**：Python 调用经 C++ 接口 `aten::add` 分派至 `vectorized_elementwise_kernel<4, CUDAFunctor_add...>`（单线程向量化处理 4 个元素）。
- **CPU 开销占主导**：算子总计耗时 **CPU `1.42 ms` vs CUDA `17.1 us`**，GPU 实际计算极快，主要时间花在 CPU 端接口分派、`cudaLaunchKernel` 启动与设备同步上。

### 4.3 矩阵乘法

对比 $2048 \times 2048$ 与 $128 \times 128$ 两种尺寸的矩阵乘法：

```python
matmul_profile = profile("matmul", run_operation2(dim=2048, operation=lambda a, b: a @ b))
```

<div align="center">
  <img src="./images/7-5-矩阵乘法的性能分析.png" alt="7-5-矩阵乘法的性能分析" width="800">
  <p><em>图 5. 矩阵乘法的性能分析</em></p>
</div>

```python
matmul_profile_128 = profile("matmul(dim=128)", run_operation2(dim=128, operation=lambda a, b: a @ b))
```

<div align="center">
  <img src="./images/7-6-矩阵乘法的性能分析2.png" alt="7-6-矩阵乘法的性能分析2" width="800">
  <p><em>图 6. 矩阵乘法的性能分析2</em></p>
</div>

对比图 5 与图 6 可直接从内核符号读出底层分派策略：

- **图 5（$2048 \times 2048$）**：经 `aten::matmul` → `aten::mm` 分派到 NVIDIA **CUTLASS** 内核（完整符号如 `cutlass_80_simt_sgemm_64x64x16`，依次表示库名、SM80 架构兼容复用、FP32 SGEMM 与分块尺寸），GPU 计算耗时升至 `342.6 us`，超过 CPU 侧 `327.7 us`。
- **图 6（$128 \times 128$）**：自动改派专门的小分块内核 `sm80_xmma_gemm`（`f32`、`tilesize32x32x8`、`stage3`、`warpsize1x2x1`），GPU 仅 `5.0 us` 而 CPU 启动与分派达 `421.1 us`。

> **核心结论**：Python 层的同一个 `a @ b` 会随矩阵维度与硬件自动切换截然不同的 CUDA 内核，Profiler 可直接透视这类底层调度策略。

---

### 4.4 `torch.cdist` 计算距离的复杂操作

再看一个由多算子组合而成的高层操作——计算成对欧氏距离的 `torch.cdist`：

```python
cdist_profile = profile("cdist", run_operation2(dim=2048, operation=lambda a, b: torch.cdist(a, b)))
```

<div align="center">
  <img src="./images/7-7-cdist的性能分析.png" alt="7-7-cdist的性能分析" width="800">
  <p><em>图 7. cdist的性能分析</em></p>
</div>

图 7 显示 `aten::cdist` → `aten::_euclidean_dist` 被拆解为多项基础 CUDA 内核（总 `Self CUDA = 440.1 us`）：

- **GEMM（`aten::mm` / `sm80_xmma_gemm`）**：占 GPU 时间 **78.1%**，是绝对主导开销。
- **数组复制与连接（`aten::cat` / `CatArrayBatchedCopy`）**：占 **6.8%**。
- **逐元素乘幂与归约**：`aten::pow` 占 **5.1%**，`aten::sum` 占 **3.4%**（其余算子受 `row_limit=10` 截断）。

> **核心结论**：优化必须抓大头——应优先攻克占比近 80% 的 GEMM，而非占比 5% 的逐元素内核；同时注意这些比例仅针对 GPU 内部时间，不等同于端到端耗时占比。

---

### 4.5 GeLU 和 Softmax

继续观察激活/归一化算子与加法组合时的底层内核调用：

```python
gelu_profile = profile("gelu", run_operation2(dim=2048, operation=lambda a, b: torch.nn.functional.gelu(a + b)))
```

<div align="center">
  <img src="./images/7-8-gelu的性能分析.png" alt="7-8-gelu的性能分析" width="800">
  <p><em>图 8. gelu的性能分析</em></p>
</div>

```python
softmax_profile = profile("softmax", run_operation2(dim=2048, operation=lambda a, b: torch.nn.functional.softmax(a + b, dim=-1)))
```

<div align="center">
  <img src="./images/7-9-softmax的性能分析.png" alt="7-9-softmax的性能分析" width="800">
  <p><em>图 9. softmax的性能分析</em></p>
</div>

图 8 与图 9 显示，标准复合算子（`aten::gelu` 占 GPU 时间 `33.1%`、`cunn_SoftMaxForwardSmem` 占 `52.2%`）在 PyTorch 底层均已封装为单个融合内核，与前置 `aten::add` 分别启动。

算子融合通过消除中间张量读写与多余内核启动来提速（原理见[第 6 章第 7.3 节](../chapter6/chapter6_第六章GPU和GPU相关的优化.md#73-算子融合)），第 5 节将以 GeLU 为主线实测量化这一收益。

**PyTorch Profiler 汇总表的局限性**

面对多层 MLP 等复杂模型时，`key_averages()` 汇总表（`row_limit=10`）有三大盲区：

- **口径不对等**：叶算子（如 `aten::mm`）的 `Self CUDA` 汇总了其下全部 GEMM 内核，而单个内核变体只占其中一部分。
- **长尾被截断**：不同分块/转置内核分散在长尾中，易被 `row_limit` 截断。
- **缺少时间线视角**：扁平表格看不到 CPU 调度、初始化等待与 GPU 空闲气泡的时序关系。

因此复杂模型的端到端排查需要升级到时间线级工具。

---

### 4.6 专业级分析工具 Nsight Systems

NVIDIA **Nsight Systems** 将 CPU、GPU 与内存拷贝画在同一条全局时间线上，配合 NVTX 对关键代码段（如 `define_model`、训练步）打标，可一眼定位热点与空闲气泡。

<div align="center">
  <img src="./images/7-10-NsightSystems.png" alt="7-10-NsightSystems" width="800">
  <p><em>图 10. NsightSystems</em></p>
</div>

<div align="center">
  <img src="./images/7-12-NsightSystems2.png" alt="7-12-NsightSystems2" width="800">
  <p><em>图 11. NsightSystems2</em></p>
</div>

图 10–11 直观暴露了程序启动期的端到端瓶颈：CPU 执行 `define_model`（耗时 `5.72 s`）期间 GPU 几乎全程闲置，直到约 `7.1 s` 才发生权重拷贝（HtoD），约 `8.4 s` 才进入各 NVTX 标注的训练步。

三类测量工具按定位场景汇总如下：

| 工具 | 适用问题 | 分析粒度 | 核心优势 |
| :--- | :--- | :--- | :--- |
| **Benchmarking**（自写计时） | 整体有多快？哪个实现更快？ | 端到端粗粒度 | 简单直观，适合横向对比与规模缩放测试 |
| **PyTorch Profiler** | 时间花在哪些算子和内核上？ | 算子级 / 内核级 | 内置 Python 环境，映射 `aten` 算子到底层内核与调用栈 |
| **Nsight Systems** | CPU 与 GPU 如何协作？哪里空闲？ | 系统级时间线 | 全局时间线 + NVTX 标注，定位初始化、调度与 GPU 空闲 |

## 5 内核融合（Kernel Fusion）

掌握三级测量工具后，正式进入优化实战主线：以 **GeLU 算子融合**为统一标尺（融合原理见[第 6 章第 7.3 节](../chapter6/chapter6_第六章GPU和GPU相关的优化.md#73-算子融合)），依次对比手工 PyTorch、原生 PyTorch、手写 CUDA、Triton 与 `torch.compile` 的实测收益。

---

### 5.1 PyTorch 和手工实现 GeLU 的内核

先写出数值等价的两个版本——原生版显式启用 `approximate="tanh"` 与手工近似公式对齐：

```python
# 1. PyTorch 原生实现（tanh 近似）
def pytorch_gelu(x: torch.Tensor):
    return torch.nn.functional.gelu(x, approximate="tanh")

# 2. 手工组合实现
def manual_gelu(x: torch.Tensor):
    return 0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))
```

对应近似公式（其中 $\sqrt{2/\pi} \approx 0.79788456$）：

$$
\text{GeLU}(x) \approx 0.5 x \left(1 + \tanh\left(0.79788456 \left(x + 0.044715 x^3\right)\right)\right)
$$

该表达式包含立方、常数乘、加法、`tanh` 等一连串逐元素运算；在 PyTorch 急切执行（eager）模式下，每步若拆成独立内核，中间结果将反复往返 HBM。

优化前先校验数值一致（图 12 确认两者在 $x=1$ 均输出 `0.841192`，随机大张量上同理）：

```python
x = torch.tensor([1.])
y1, y2 = pytorch_gelu(x), manual_gelu(x)
assert torch.allclose(y1, y2)
```

<div align="center">
  <img src="./images/7-13-两个gelu的计算结果.png" alt="7-13-两个gelu的计算结果" width="800">
  <p><em>图 12. 两个gelu的计算结果</em></p>
</div>

接着在 $16384 \times 16384$（FP32 约 1 GiB）张量上做基准测试：

```python
def run_operation1(dim: int, operation: Callable) -> Callable:
    x = torch.randn(dim, dim, device=get_device())
    return lambda: operation(x)

manual_time = benchmark("manual_gelu", run_operation1(dim=16384, operation=manual_gelu))
pytorch_time = benchmark("pytorch_gelu", run_operation1(dim=16384, operation=pytorch_gelu))
```

<div align="center">
  <img src="./images/7-14-两个gelu的时间.png" alt="7-14-两个gelu的时间" width="800">
  <p><em>图 13. 两个gelu的时间</em></p>
</div>

图 13 实测差距超 **7 倍**：手工版耗时 **`8.15 ms`**（约 `8.1 ms`），PyTorch 原生版仅 **`1.13 ms`**（约 `1.1 ms`）。

---

### 5.2 对两个实现进行性能分析

用第 4 节的 `profile()` 透视二者底层内核：

```python
manual_gelu_profile = profile("manual_gelu", run_operation1(dim=16384, operation=manual_gelu))
pytorch_gelu_profile = profile("pytorch_gelu", run_operation1(dim=16384, operation=pytorch_gelu))
```

<div align="center">
  <img src="./images/7-15-手动gelu的性能分析.png" alt="7-15-手动gelu的性能分析" width="800">
  <p><em>图 14. 手动 gelu 的性能分析</em></p>
</div>

<div align="center">
  <img src="./images/7-16-pytorch的gelu的性能分析.png" alt="7-16-pytorch的gelu的性能分析" width="800">
  <p><em>图 15. PyTorch gelu 的性能分析</em></p>
</div>

对比图 14 与图 15 可精确定量算子融合的威力：

- **手工版（图 14）**：表达式被拆为 **9 个独立内核**（6 `mul` + 2 `add` + 1 `tanh`）。每个内核都需从 HBM 读入并写回 1 GiB 中间张量，总访存量达 `22 GiB`（13 读 9 写），是融合版（1 读 1 写 = `2 GiB`）的 **11 倍**；实测 `Self CUDA` 从 `0.702 ms` 暴涨至 **`7.669 ms`**（**10.9 倍**），与访存膨胀比例严丝合缝。
- **原生版（图 15）**：仅启动 **1 个融合内核**，`Self CUDA = 0.702 ms`，折合显存有效带宽约 `3.06 TB/s`，已逼近 H100 HBM3 理论峰值（`3.35 TB/s`）。

下面我们用 C++/CUDA 亲手写出融合内核来复现这一优化。

---

### 5.3 使用 C++ API 编写内核

一维逐元素 CUDA 内核只需为每个线程计算全局索引并在寄存器内完成全链路计算（完整 `gelu.cu` 见折叠块）：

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

关键设计由两部分协作完成：

- **GPU 内核（`gelu_kernel`）**：`__global__` 声明设备端入口；`i = blockIdx.x * blockDim.x + threadIdx.x` 计算全局偏移，`if (i < num_elements)` 防止末尾越界；合法线程单次读入 `in[i]` 并在寄存器内算完写回 `out[i]`。
- **CPU 包装函数（`gelu`）**：用 `TORCH_CHECK` 保证张量在 GPU 且内存连续；用 `torch::empty_like(x)` 避免多余清零；按 `block_size = 1024`（实际应测速调优）与向上取整 `cdiv` 启动网格，并用 `C10_CUDA_KERNEL_LAUNCH_CHECK()` 捕获启动错误。

Python 端通过 `torch.utils.cpp_extension.load_inline` 即时编译并绑定：

```python
# 排错期需在 import torch / 初始化 CUDA 之前开启同步模式，正式测速请保持关闭：
# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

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
# 排错期可取消下行注释（须在 import torch / 初始化 CUDA 之前设置；正式测速请关闭）
# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import torch
from torch.utils.cpp_extension import load_inline


def create_cuda_gelu():

    cuda_gelu_src = open("gelu.cu").read()
    # C++代码中定义了 gelu 函数

    cpp_gelu_src = "torch::Tensor gelu(torch::Tensor x);"
    # 编译 CUDA 代码并将其绑定到 Python 模块。
    os.makedirs("var/cuda_gelu", exist_ok=True)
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

> **调试提示**：开发排错阶段开启 `CUDA_LAUNCH_BLOCKING=1` 虽会牺牲部分运行时性能，但能让越界访问、非法指令等异步 CUDA 报错在对应代码行立即抛出，大幅降低定位难度。

确认数值一致后，在同等规模下测速与分析：

```python
if cuda_gelu is not None:
    cuda_time = benchmark("cuda_gelu", run_operation1(dim=16384, operation=cuda_gelu))
    cuda_gelu_profile = profile("cuda_gelu", run_operation1(dim=16384, operation=cuda_gelu))
```

<div align="center">
  <img src="./images/7-17-cuda的gelu的性能分析.png" alt="7-17-cuda的gelu的性能分析" width="800">
  <p><em>图 16. cuda的gelu的性能分析</em></p>
</div>

<div align="center">
  <img src="./images/7-18-cuda的gelu的性能分析2.png" alt="7-18-cuda的gelu的性能分析2" width="800">
  <p><em>图 17. CUDA 版 GELU 性能分析</em></p>
</div>

图 16–17 显示：手写 CUDA 将端到端耗时从 `8.10 ms` 压至 **`1.80 ms`**，GPU 时间 **100%** 落入单个 `gelu_kernel`（`Self CUDA = 1.664 ms`），直接证实算子融合生效。

之所以仍慢于 PyTorch 原生（`Self CUDA = 0.702 ms`），主因是该朴素内核仅做标量 `float` 访存（未采用 `float4` 128 位向量化读写），且编译时未开启 `--use_fast_math` 硬件快速超越函数。

手写 C++/CUDA 需跨语言调试且优化细节繁琐；能否留在 Python 中以更高抽象写出同等甚至更快的融合内核？下一节引入 **Triton**。

## 6 Triton

为兼顾算子融合性能与 Python 开发效率，本节沿着 GeLU 主线转向 OpenAI 推出的领域特定语言 **Triton**，以 **Block（数据块）** 而非单线程为中心编写 GPU 内核。

开发者只需用 `tl.program_id` 定位数据块，并通过 `tl.load`/`tl.store` 显式管理分块与边界掩码；线程映射、内存合并与片上内存排布则交由编译器自动优化，全程留在 Python 环境即可开发调试。

---

### 6.1 使用 Triton 编写

**1. Softmax（整行装入单块）**

当行长不超过片上可容纳的 `BLOCK_SIZE`（须为 2 的幂且 `>= n_cols`）时，每程序实例独占一行，单次 HBM 读写即可完成归约与归一化：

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

---

**2. 行求和（行长超过块大小，分块归约）**

若行长超过 `BLOCK_SIZE`，则在程序实例内沿列循环累加各 tile，末尾再执行一次块内归约——这种**循环分块 + 局部累加 + 最终归约**是处理超大维度的通用范式：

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

---

**3. 矩阵乘法（二维分块与就地融合）**

设行优先连续存储矩阵 $A \in \mathbb{R}^{M \times K}$、$B \in \mathbb{R}^{K \times N}$、$C \in \mathbb{R}^{M \times N}$。二维网格中每个实例负责 $C$ 的一个 `BLOCK_M × BLOCK_N` 数据块，沿 $K$ 维循环加载子块并用 `tl.dot` 累加：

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

实现要点：

- **分块复用与就地融合**：沿 $K$ 维循环加载子块复用片上数据；写回 HBM 前可直接叠加 ReLU 等逐元素激活，实现零额外访存融合。
- **自动调优分块超参**：`BLOCK_M`、`BLOCK_N`、`BLOCK_K` 等尺寸通常借助 Triton 自动调优工具搜索最优组合。

---

**4. GeLU（回到主线实战）**

与 `gelu.cu` 结构一一对应，但用块级偏移向量 `offsets` 替代单线程索引 `i`，整块加载计算并写回：

```python
@triton.jit
def triton_gelu_kernel(x_ptr, y_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    a = 0.79788456 * (x + 0.044715 * x * x * x)
    # 利用 0.5*(1+tanh(a)) = sigmoid(2a)，避免 exp(2a) 上溢致 inf/inf=NaN
    # 亦可在 Triton 3.x 中调用 libdevice.tanh(a)
    y = x * tl.sigmoid(2.0 * a)
    tl.store(y_ptr + offsets, y, mask=mask)

def triton_gelu(x: torch.Tensor):
    assert x.is_cuda and x.is_contiguous()
    y = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)
    triton_gelu_kernel[grid](x, y, x.numel(), BLOCK_SIZE=1024)
    return y
```

与 CUDA 每线程计算单个标量索引 `i` 不同，这里的 `offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` 是一个**块级偏移向量**，`mask = offsets < num_elements` 屏蔽末尾越界位置，一次完成整块加载、计算与写回。

> **数值稳定性说明**：利用恒等式 $\frac{1 + \tanh(a)}{2} = \sigma(2a)$ 直接调用 `tl.sigmoid`，可避免手写 `(tl.exp(2 * a) - 1) / (tl.exp(2 * a) + 1)` 在 FP32 下当 $x \ge 10.07$ 时 `tl.exp(2 * a)` 上溢为 `inf` 进而产生 `inf / inf = NaN`。

---

### 6.2 Triton 的测试

在同等 $16384 \times 16384$ 规模下横向对比四种实现，并对 Triton 版做 Profiler 分析：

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

<div align="center">
  <img src="./images/7-20-triton的gelu的性能分析2.png" alt="7-20-triton的gelu的性能分析" width="800">
  <p><em>图 19. triton的gelu的性能分析</em></p>
</div>

图 18 四路实测显示：手工版 `8.16 ms`、原生版 `1.17 ms`、手写 CUDA `1.85 ms`，Triton 端到端 **`1.85 ms`**（`1.848 ms`），与 CUDA 持平但 Python 开发体验轻松得多。

更关键的是图 19 的 `Self CUDA`：单个 `triton_gelu_kernel` 仅耗时 **`0.705 ms`**，已追平 PyTorch 原生（`0.702 ms`）并打满 H100 显存带宽；端到端剩余差距主要来自 Python 包装、张量分配（`aten::empty_strided`）与内核启动开销。

## 7 `torch.compile`

既然 Triton 编译器已能把块级代码优化到带宽极限，能否连块级内核都不手写？沿着 GeLU 主线的最后一站，我们检验一行 `torch.compile` 的自动优化能力。

`torch.compile` 捕获 PyTorch 计算图并由 TorchInductor 自动完成算子融合与 Triton 代码生成。由于编译后浮点运算顺序与底层数学指令可能变化，语义等价但**不保证逐 bit 相同**，同样需先做容差校验再测速分析：

```python
compiled_gelu = torch.compile(manual_gelu)
x = torch.randn(1024, device=get_device())
assert torch.allclose(compiled_gelu(x), manual_gelu(x), atol=1e-5)

compiled_time = benchmark("compiled_gelu", run_operation1(dim=16384, operation=compiled_gelu))
compiled_profile = profile("compiled_gelu", run_operation1(dim=16384, operation=compiled_gelu))
```

<div align="center">
  <img src="./images/7-21-compile的的时间消耗.png" alt="7-21-compile的的时间消耗" width="800">
  <p><em>图 20. compile 的时间消耗</em></p>
</div>

<div align="center">
  <img src="./images/7-22-compile的gelu的性能分析.png" alt="7-22-compile的gelu的性能分析" width="800">
  <p><em>图 21. compile的gelu的性能分析</em></p>
</div>

图 20 五路同轮实测中，一行 `torch.compile` 跑出 **`1.47 ms`**，直接超越手写 CUDA（`1.82 ms`）与 Triton（`1.73 ms`）。

图 21 进一步证实，TorchInductor 已自动生成单个融合 Triton 内核 `triton_poi_fused_add_mul_tanh_0`（`Self CUDA = 0.707 ms`）。

将本章五种 GeLU 实现的实测数据（$16384 \times 16384$ FP32，H100）汇总对比如下：

| 实现方式 | 端到端耗时（图 20 / 跨轮区间） | `Self CUDA`（纯 GPU） | 内核数 | 工程权衡与适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **手工 PyTorch**（未融合） | `8.10 ms`（`8.10–8.16 ms`） | `7.67 ms`（图 14） | 9 个 | 仅适合原型验证；HBM 访存膨胀 11 倍 |
| **原生 PyTorch** (`F.gelu`) | `1.11 ms`（`1.11–1.17 ms`） | `0.70 ms`（图 15） | 1 个 | 零开发成本；官方深度调优，标准算子首选 |
| **手写 CUDA** (`gelu.cu`) | `1.82 ms`（`1.80–1.85 ms`） | `1.66 ms`（图 17） | 1 个 | 开发调试成本高；未做向量化/快速数学时仍落后 |
| **Triton** (`triton_gelu`) | `1.73 ms`（`1.73–1.85 ms`） | `0.71 ms`（图 19） | 1 个 | 中等成本；纯 GPU 已打满带宽，差距在 Python 启动 |
| **`torch.compile`** | `1.47 ms` | `0.71 ms`（图 21） | 1 个（自动融合） | 1 行代码；静态/规律逐元素链式融合的高性价比首选 |

### 7.1 选型指南：手写 CUDA vs Triton vs `torch.compile`

| 方案 | 抽象层级 | 核心优势 | 推荐适用场景 |
| :--- | :--- | :--- | :--- |
| **`torch.compile`** | 计算图级（自动 JIT） | 零侵入自动融合与内核选择，迭代成本最低 | 常规训练/推理、形状规律的逐元素链式运算（优化起点） |
| **Triton** | Block 块级（Python DSL） | 自动处理线程映射与片上内存编排，开发效率高 | 编译器难以自动融合的定制算子（如 FlashAttention、定制归一化） |
| **手写 CUDA** | Thread 线程级（C++） | 完全掌控寄存器、共享内存、指令流水线与新硬件特性 | 极致吞吐核心算子、新架构特性挖掘或基础算子库研发 |

> **工程选型原则**：形状已知的常规融合与矩阵乘场景下，编译器已极难被手写代码超越。实际调优应遵循 **原生算子 → `torch.compile` → Triton → 手写 CUDA** 的阶梯逐级深入。

## 8 总结与测试题

### 8.1 课程总结

- **硬件约束指明方向**：共享内存 bank conflict、Warp 延迟隐藏与寄存器占用率决定了内核性能上限与调优抓手。
- **建立“测量—分析—优化—验证”闭环**：用含预热、CUDA 同步与重复测量的 Benchmarking 看端到端耗时，用 PyTorch Profiler 做算子级归因，用 Nsight Systems 看 CPU/GPU 全局时间线，确保精力始终投入真正瓶颈。
- **GeLU 融合实战与选型阶梯**：五种实现印证了“越底层不一定越快”（未融合 `8.1 ms` → 手写 CUDA `~1.8 ms` → Triton `1.73–1.85 ms` → `torch.compile` `1.47 ms` → 原生 `1.1 ms`）；每次优化务必先验数值正确性、再测端到端收益，按 **原生算子 → `torch.compile` → Triton → 手写 CUDA** 逐级权衡投入产出比。

---

### 8.2 测试题

1. 基准测试为什么需要预热、CUDA 同步和重复测量？比较 `torch.compile` 时，如何区分首次编译耗时与稳定运行耗时？

2. 基准测试与性能分析分别回答什么问题？当 CPU 耗时明显高于 CUDA 耗时时，如何结合 Profiler 和 Nsight Systems 定位开销？

3. 手工组合 PyTorch 算子的 GeLU 为什么比融合实现慢？为什么融合成单内核后，手写 CUDA 仍不一定快过 PyTorch 原生或 `torch.compile`？

4. Triton 中的 `tl.program_id`、`tl.arange` 和 `mask` 分别有什么作用？输入为 1000 个元素、`BLOCK_SIZE=256` 时，需要多少个程序实例，哪些偏移量应被屏蔽？

5. 某个 GeLU 内核耗时减半，但端到端推理几乎没有加速，应如何继续定位瓶颈？如何权衡原生实现、`torch.compile`、Triton 和手写 CUDA 的收益与成本？

## 参考资料

- [性能分析（Profiling）工具](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
