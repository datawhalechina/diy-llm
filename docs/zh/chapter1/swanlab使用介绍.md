# SwanLab 使用介绍

`SwanLab` 是一个面向机器学习的实验记录与分析平台，功能上与 Weights & Biases（W&B）接近：自动记录实验配置、实时可视化指标、比较多次运行的结果。它与 50 多个主流训练框架集成，支持在浏览器里查看曲线，也可以通过 `mode="local"` 和本地看板在完全离线的环境里使用。

对国内读者来说，它通常被当作 W&B 的平替：服务在境内，不用处理网络问题；训练机不联网时也能把记录留在本地，事后再看或再同步。

## 1. 安装与登录

```bash
pip install swanlab
```

网络较慢时可以指定镜像源：

```bash
pip install swanlab -i https://mirrors.cernet.edu.cn/pypi/web/simple
```

首次使用先到 [swanlab.cn](https://swanlab.cn) 注册，然后在命令行登录：

```bash
swanlab login
```

按提示把「用户设置」页里的 API Key 粘贴进去即可，之后不需要重复登录。不适合在命令行里粘贴的场景，可以直接带上 Key，或者在脚本里登录：

```bash
swanlab login -k your-api-key
```

```python
import swanlab

swanlab.login(api_key="你的 API Key", save=True)
```

> 💡 **无外网环境**：不登录也能跑，用 `mode="local"` 把记录写在本地（见第 3 节）。

## 2. 基础用法：`swanlab.init()`

在训练脚本开头创建一个实验，把超参数放进 `config`：

```python
import swanlab

run = swanlab.init(
    project="diy-llm-sft",              # 项目名
    experiment_name="qwen-sft-v2",      # 可读的实验名
    description="SFT 第一轮，对比不同学习率",
    tags=["sft", "baseline"],
    config={
        "model": "Qwen2.5-Math-1.5B",
        "batch_size": 64,
        "learning_rate": 2e-5,
        "max_examples": 1000,
        "seed": 2026,
    },
)
```

`project` 不写时取当前目录名，`experiment_name` 不写时自动生成一个「动物名 + 序号」。`config` 里的内容会显示在实验概览页，之后可以按它筛选实验，也可以写成 YAML 或 JSON 文件，传入文件路径。

实验结束时 SwanLab 会自动关闭。在 Jupyter Notebook 里需要手动调用一次 `swanlab.finish()`，否则同一个内核里再次 `init` 会叠在同一个实验上。

## 3. 本地模式与离线看板

W&B 在国内最常见的做法是离线记录再同步。SwanLab 多提供一种：记录留在本地，看板也开在本地，整条链路都不需要联网。

```python
swanlab.init(
    project="diy-llm-sft",
    mode="local",          # 不向云端上传
    logdir="./swanlog",    # 日志目录，默认就是 swanlog
    config={"learning_rate": 2e-5},
)
```

训练完（或者训练还在跑），在另一个终端把它看开：

```bash
swanlab watch ./swanlog
```

命令会起一个本地服务，默认地址是 `http://127.0.0.1:5092`，浏览器打开就能看到曲线。远程服务器上跑训练时，可以把这个端口转发到本机再看。

> 📌 **模式对照**：`online` 上传云端；`local` 只写本地，可用 `swanlab watch` 查看；`offline` 只写本地，之后用 `swanlab sync` 上传；`disabled` 完全不记录。

### 把本地记录同步到云端

需要上传时，把日志目录带到有网络的机器，或者在同一台机器上登录后直接执行：

```bash
swanlab sync ./swanlog/run-xxx
```

只同步到已有的那个实验上，用 `--id`；批量同步用通配符：

```bash
swanlab sync ./swanlog/run-xxx --id <实验ID>
swanlab sync ./swanlog/run-*
```

> ⚠️ 注意：`swanlab sync` 与生成日志的 SDK 版本需要匹配。低于 v0.8.0 的日志格式与新版不兼容，请用相同版本同步。

## 4. 记录指标：`swanlab.log()`

在训练和评估循环里记录标量、图像、文本：

```python
for step, batch in enumerate(dataloader):
    loss = model(batch)
    swanlab.log({
        "train/loss": loss.item(),
        "train/lr": scheduler.get_last_lr()[0],
    }, step=step)
```

支持的记录类型包括：

- 标量（int、float）
- 图像与音频（`swanlab.Image`、`swanlab.Audio`）
- 文本（`swanlab.Text`）
- 自定义图表（ECharts）、3D 对象、混淆矩阵与 PR / ROC 曲线

> 📌 **技巧**：用 `/` 分隔命名空间（如 `eval/human_eval_pass@1`），看板会自动按前缀分组。

## 5. 已有 W&B 项目的迁移

如果项目已经在用 W&B，不必改代码。在 `wandb.init()` 之前加一行，原有的 `wandb.log()` 会同时写进 SwanLab：

```python
import swanlab

swanlab.sync_wandb()

...
wandb.init(project="test", config={"a": 1, "b": 2})
```

`sync_wandb()` 会沿用 `wandb.init()` 里的 `project`、`name` 和 `config`，不需要再手动初始化 SwanLab。默认仍会向 W&B 上传；如果完全不想连 W&B，可以传 `wandb_run=False`。也可以先 `swanlab.init()` 定好项目名，再调 `sync_wandb()`。

已经在 W&B 上跑完的历史实验，用 `swanlab convert` 转换：

```bash
swanlab convert -t wandb --wb-project <项目名> --wb-entity <空间名>
```

转换需要能访问 W&B，且当前环境已登录。完全离线的环境可以先把数据下载到本地再上传：

```bash
swanlab convert --mode offline -t wandb --wb-project <项目名> --wb-entity <空间名>
swanlab sync ./swanlog/run-xxx
```

> 🔒 **注意**：当前版本只转换标量图表，图片与多媒体记录不会带过来。

## 6. 常见问题

#### Q1：训练机不联网，能不能先记录、之后再传？

可以。用 `mode="local"` 或 `mode="offline"` 记录，日志默认写在项目目录的 `swanlog/` 下，每个实验一个 `run-<实验ID>` 目录。之后用 `swanlab sync` 上传，或者直接 `swanlab watch` 在本地看。

#### Q2：服务器上开着看板，本地怎么访问？

`swanlab watch` 默认只监听本机。需要从外部访问时指定 host 与端口：

```bash
swanlab watch ./swanlog --host 0.0.0.0 --port 5092
```

更稳妥的方式是用 SSH 端口转发，把服务器的 5092 映射到本机，不额外暴露端口。

#### Q3：多次 `init` 之后实验变得很乱？

一个进程里只保留一个活动实验。需要开新的之前先调用 `swanlab.finish()`，否则新的记录会继续写进上一个实验。

#### Q4：怎么临时关掉记录？

```python
swanlab.init(mode="disabled")   # 不产生任何记录
```

调试时不想让日志混进正式项目，用这个模式。

---

## 7. 参考材料

- 官方文档：https://docs.swanlab.cn
- 快速开始：https://docs.swanlab.cn/guide_cloud/general/quick-start.html
- 离线看板：https://docs.swanlab.cn/guide_cloud/offline-board.html
- 与 W&B 的迁移：https://docs.swanlab.cn/guide_cloud/integration/integration-wandb.html
- 开源仓库：https://github.com/SwanHubX/SwanLab

> ✨ **小贴士**：`config` 写全、实验名写清楚，比事后翻日志省事得多。用 W&B 的读者可以先用 `sync_wandb()` 并行跑一段时间，确认 SwanLab 的看板够用，再决定是否整体切过来。
