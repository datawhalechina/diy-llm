# 第 14 章 可验证奖励的强化学习

在之前的课程中，我们讨论了 RLHF（Reinforcement Learning from Human Feedback，基于人类反馈的强化学习）。虽然 RLHF 是使模型遵循指令的关键，但它面临着巨大的扩展性挑战：人类反馈昂贵、缓慢且容易被“过度优化”（Goodhart's Law）。

本章我们将目光转向 **o1** 和 **DeepSeek R1** 等推理模型背后的核心技术——**RLVR (Reinforcement Learning from Verifiable Rewards，基于可验证奖励的强化学习)**。

## 1 本章学习目标

学习完本章，应该能明白这些问题：

- **算法演进**：理解从 PPO 到 GRPO 的演变逻辑，以及为什么 GRPO 更适合大模型推理训练。
- **工程实现**：深入 PPO 和 GRPO 的代码实现细节，掌握 Advantage 计算与 Loss 设计。
- **前沿案例**：解构 DeepSeek R1、Kimi k1.5 和 Qwen 3 的训练流水线，理解“冷启动数据”、“思维链（CoT）”与“长度控制”的关键作用。

本章讲解过程中的[专业名词解释](#缩写速查表)。

## 2 为什么需要 RLVR？

在 AlphaGo、AlphaZero 或 AlphaTensor 等领域，强化学习取得了巨大成功，因为它们拥有**完美的模拟器**和**明确的奖励函数**（如棋局胜负、矩阵分解算法的正确性与步数）。

在语言模型中，如果我们能找到类似的领域——**答案客观、可验证**（如数学题、代码生成），我们就能利用大规模的计算资源来替代昂贵的人类标注，通过强化学习让模型自我进化。这就是 RLVR 的核心愿景。

### 2.1 RLHF 的困境

传统的 RLHF 依赖人类对模型输出的成对偏好判断（如“A 比 B 好”）。然而，这种方法存在三大根本性问题：

- **奖励噪声高**：人类判断主观、不一致，且易被表面修辞迷惑；
- **难以规模化**：高质量偏好数据标注成本极高，无法支撑万亿 token 级训练；
- **过优化（Over-optimization）**：模型学会“讨好”奖励模型，生成看似合理但内容空洞、冗长甚至幻觉的输出。

> **核心结论**：RLHF 优化的是代理目标（人类偏好），而非真实目标（任务正确性）。

### 2.2 成功案例的启示

回顾 AlphaGo、AlphaTensor 等 RL 成功案例，其共同点是：**奖励函数是明确、可验证、可自动计算的**。例如：

- **围棋（AlphaGo/AlphaZero）**：最终是否获胜（0/1）；
- **算法发现（AlphaTensor/AlphaDev）**：生成的矩阵乘法分解或排序指令序列是否在数学/测试上完全正确且步数更少。

这类任务中，RL 算法可直接优化**真实目标**，无需人类中介。这启发我们：**能否将 RL 引入语言模型的“可验证任务”中？**

### 2.3 RLVR 的定位

RLVR 聚焦于一类特殊任务：**输出可被程序自动判分**。典型场景包括：

- **数学推理**：答案是否与标准解一致（如 GSM8K、MATH）；
- **代码生成**：生成的程序是否通过所有测试用例；
- **形式化证明**：证明步骤是否逻辑自洽。

在这些场景中，奖励函数 $R(z)$ 可定义为：

$$
R(z) =
\begin{cases}
1 & \text{若 } z \text{ 正确} \\
0 & \text{否则}
\end{cases}
$$

或更精细的**过程奖励**（如每步推理得分）。这种**高信噪比、可规模化**的奖励，正是 RL 大展身手的舞台。

> **核心结论（RLVR 的本质）**：在那些“对错可被自动判定”的窄域任务中，绕过人类偏好，直接用形式化验证机制提供强化学习的奖励信号，从而实现更可靠、可扩展、可验证的智能体训练。

**传统 RLHF vs RLVR（可验证奖励强化学习）对比**

| 对比维度 | 传统 RLHF | RLVR（可验证奖励） |
| --- | --- | --- |
| **奖励来源** | 人类偏好标注 + 神经奖励模型（RM） | 程序化自动验证（单元测试、符号求解、规则校验） |
| **过拟合风险** | 高（易出现奖励黑客、冗长讨好与幻觉） | 极低（规则验证客观，仅需防范猜答案等边缘作弊） |
| **适用任务** | 通用、开放域任务（对话、写作、安全对齐） | 答案客观可验证的结构化任务（数学、编程、形式化证明） |
| **成本与可扩展性** | 标注昂贵且缓慢，难以大规模扩展 | 自动计算、边际成本低，可随算力大规模扩展 |
| **优化目标** | 代理目标（“让人觉得好”） | 真实目标（“在形式意义上正确”） |

## 3 算法演进：从 PPO 到 GRPO

要理解现在的 DeepSeek-R1 等推理模型背后的 GRPO 算法，我们必须先回顾它的前身 PPO，并明白为什么要抛弃它。

### 3.1 PPO

**强化学习中策略优化方法的发展脉络**

从原始的策略梯度（Policy Gradient） → 到更稳定的TRPO（Trust Region Policy Optimization） → 再到更实用的PPO（Proximal Policy Optimization）

在强化学习中，我们有一个**策略**（policy）$\pi_\theta(a|s)$，它用参数 $\theta$ 控制智能体如何根据状态 $s$ 选择动作 $a$。
目标是：**最大化期望回报**（expected return）：

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \right]
$$

其中 $\tau = (s_1, a_1, s_2, a_2, ..., s_T)$ 是一条轨迹（trajectory）， $R(\tau)$ 是总奖励。

我们需要计算 $\nabla_\theta J(\theta)$ 来用梯度上升更新 $\theta$。

尝试 1: 策略梯度（Policy Gradient）

利用**似然比技巧**（likelihood ratio trick），可以推出：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \nabla_\theta \log \pi_\theta(\tau) \right]
$$

轨迹概率满足 $\pi_\theta(\tau) = p(s_1) \prod_{t=1}^T \pi_\theta(a_t|s_t) p(s_{t+1}|s_t, a_t)$。

由于环境转移概率与 $\theta$ 无关，取对数求导后仅剩策略项：$\nabla_\theta \log \pi_\theta(\tau) = \sum_{t=1}^T \nabla_\theta \log \pi_\theta(a_t|s_t)$。

于是得到基础的策略梯度形式（**REINFORCE** 算法）：

$$
\begin{aligned}
\nabla_\theta J(\theta)
&= \mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \sum_{t=1}^T \nabla_\theta \log \pi_\theta(a_t|s_t) \right] \\
&= \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=1}^T \gamma^{t-1} G_t \nabla_\theta \log \pi_\theta(a_t|s_t) \right]
\end{aligned}
$$

其中 $R(\tau) = \sum_{t=1}^T \gamma^{t-1} r_t$ 为整条轨迹的折扣总回报；第二个等号利用因果性（第 $t$ 步动作不影响此前奖励）化简为从时间 $t$ 开始的未来折扣回报（reward-to-go）$G_t = \sum_{k=t}^T \gamma^{k-t} r_k$。

策略梯度存在哪些问题：
- **高方差（high variance）**：因为整个轨迹的总奖励 $R(\tau)$ 被用作每个动作的“信号”，但很多动作其实和最终结果无关。
- **更新不稳定**：一次更新可能太大，导致策略崩溃（“catastrophic collapse”）。

> 所以策略梯度**理论上正确，但实践中难用**。

尝试 2: TRPO（Trust Region Policy Optimization）

核心思想：不要直接用原始梯度更新，而是**每次只允许策略变动一点点**，确保新策略 $\pi_{\theta_{\text{new}}}$ 和旧策略 $\pi_{\theta_{\text{old}}}$ 足够接近。

具体做法：解一个**带约束的优化问题**：

$$
\max_\theta \quad \mathbb{E}_{s,a \sim \pi_{\theta_{\text{old}}}} \left[ \frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)} A^{\pi_{\text{old}}}(s,a) \right] \\
\text{subject to} \quad \mathbb{E}_s \left[ D_{\text{KL}} \left( \pi_{\theta_{\text{old}}}(\cdot|s) \,\|\, \pi_\theta(\cdot|s) \right) \right] \leq \delta
$$

- 这个目标是**近似**策略改进（使用重要性采样 + 优势函数 $A$）
- 约束项限制 KL 散度不超过一个小常数 $\delta$

TRPO 特点：
-  稳定，理论保证单调改进
-  实现极其复杂：需要用共轭梯度（conjugate gradient）或二阶优化，难以扩展到大模型（如 LLM）

> 所以 TRPO 是“理想但笨重”的方法。

尝试 3: PPO（Proximal Policy Optimization）

动机：能不能**用一个简单的方法，近似 TRPO 的“小步更新”思想**，而不用解复杂的约束优化？

PPO 的核心创新：**裁剪概率比（Clipped Probability Ratio）**

定义**概率比**（likelihood ratio）：

$$
r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}
$$

在 TRPO 中，我们希望 $r_t(\theta) \approx 1$（即新旧策略输出概率接近）。

PPO 的想法是：**如果 $r_t(\theta)$ 太大或太小，就把它“裁剪”掉**！

于是提出**裁剪目标函数**（Clipped Surrogate Objective）：

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\left( r_t(\theta) A_t, \ \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \cdot A_t \right) \right]
$$

直观解释：
- 如果 $A_t > 0$（这个动作好）：
  - 我们希望增大 $\pi_\theta(a_t|s_t)$，即让 $r_t > 1$
  - 但如果 $r_t > 1+\epsilon$，说明更新太大 → 裁剪掉，只取 $1+\epsilon$
- 如果 $A_t < 0$（这个动作差）：
  - 我们希望减小 $\pi_\theta(a_t|s_t)$，即让 $r_t < 1$
  - 但如果 $r_t < 1-\epsilon$，说明惩罚太猛 → 裁剪为 $1-\epsilon$

> 这样，PPO **自动限制了策略更新的步长**，无需显式 KL 约束！

**三者关系总结**

| 方法 | 核心思想 | 是否约束更新步长？ | 实现难度 | 适合 LLM 吗？ |
| --- | --- | --- | --- | --- |
| **Policy Gradient** | 直接梯度上升 | 否 | 简单 | 不适合（方差大） |
| **TRPO** | 用 KL 散度约束更新 | 是（硬约束） | 极难 | 不适合（内存/计算高） |
| **PPO** | 用裁剪近似小步更新 | 是（软约束） | 中等 | 适合（主流选择） |

**PPO 的痛点**

下图展示了强化学习从人类反馈（RLHF）中，使用近端策略优化（PPO）算法训练语言模型的整体流程。

<div align="center">
  <img src="./images/14-0-ppo-flowchart.png" alt="ppo算法流程图" width="800">
  <p><em>图 1. ppo算法流程图</em></p>
</div>

整个流程图可拆解为**采样打分、优势估计与损失更新**三个环节：

**① 采样与打分（Rollout & Scoring）**

- **状态与动作 $(s_t, a_t)$**：给定用户查询 $x$，旧策略模型（**Policy LM**）自回归生成响应序列 $y_1, y_2, \dots, y_{t-1}$；其中状态 $s_t$ 为当前上下文，动作 $a_t$ 为下一个生成的 token。
- **奖励模型（Reward Model）**：接收问答对 $(x, y)$，输出标量奖励 $r(x, y)$ 衡量回答质量（越高越好）。
- **价值模型（Value Model）**：接收当前状态 $s_t$，输出 $V(s_t)$ 以估计从该状态出发未来可获得的总回报（Return）。

**② 优势估计与经验存储（GAE & Buffer）**

- **时序差分误差（TD Error）**：$\delta_t = r(s_t, a_t) + \gamma V(s_{t+1}) - V(s_t)$，衡量“实际回报”与“当前价值估计”的差距（$r_t$ 为即时奖励，$\gamma \in [0,1]$ 为折扣因子，通常取 $0.95\sim 1.0$）。
- **优势函数（Advantage Function）**：由**广义优势估计（GAE）**对未来多步 TD error 加权求和得到 $\hat{A}(s_t, a_t) = \sum_{l} (\gamma\lambda)^{l} \delta_{t+l}$，其中 $\lambda$ 控制偏差–方差权衡。
- **估计回报（Return）**：$\hat{R}_t = \hat{A}(s_t, a_t) + V(s_t)$。
- **经验回放缓冲区（Experience Buffer）**：缓存每次 rollout 的状态–动作对 $(s_t, a_t)$、优势估计 $\hat{A}(s_t, a_t)$、估计回报 $\hat{R}_t$ 以及旧策略概率 $\pi_{\theta_{\text{old}}}(a_t|s_t)$。

**③ 策略与价值更新（Policy & Value Update）**

当前优化的 Policy LM $\pi_\theta^{\text{RL}}(a_t|s_t)$ 接收状态 $s_t$，输出动作 $a_t$ 的新概率分布，并联合以下三项损失进行优化：

- **PPO-clip Loss**：PPO 的核心策略损失，在限制策略更新幅度的前提下最大化期望回报；
- **LM Loss**：标准的自回归语言建模交叉熵损失，防止策略在优化奖励时“忘记”如何说人话（灾难性遗忘）；
- **MSE Loss**：价值函数的回归目标，使价值网络 $V_\phi(s_t)$ 准确预测从状态 $s_t$ 出发的期望总回报。

其中核心的 **PPO-clip Loss** 定义如下：

$$
\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\left(
r_t(\theta) \cdot \hat{A}_t,\
\text{clip}\big(r_t(\theta), 1-\epsilon, 1+\epsilon\big) \cdot \hat{A}_t
\right) \right]
$$

其中 $r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{\text{old}}}(a_t | s_t)}$ 为新旧策略概率比，$\hat{A}_t$ 为 GAE 优势函数，$\epsilon$（通常 $0.1\sim 0.2$）控制裁剪区间 $[1-\epsilon, 1+\epsilon]$。

> **核心结论**：PPO-clip Loss 决定“往哪里走”（偏好方向），LM Loss 确保“不走偏”（语言合理），MSE Loss 提供“地图”（价值估计）——三者合力让 LLM 在偏好空间中稳健航行。

完整训练按以下三步循环迭代：

- **采样阶段**：用 $\pi_{\theta_{\text{old}}}$ 生成回答 $y$ → 奖励模型打分 $r(x,y)$ → 价值模型与 GAE 计算 $\hat{A}(s_t, a_t)$ 和 $\hat{R}_t$ → 存入 Experience Buffer。
- **更新阶段**：从 Buffer 采样 mini-batch → 计算 PPO-clip Loss、LM Loss 与 MSE Loss → 反向传播更新 Policy LM 和 Value Model → 新策略成为下一轮 $\pi_{\theta_{\text{old}}}$。
- **迭代循环**：重复“采样 → 计算奖励与优势 → 更新策略 → 新策略采样”的在线闭环。

当我们看 OpenAI 关于 [PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) 算法的文档，它看起来非常简单：

<div align="center">
  <img src="./images/14-1-ppo算法伪代码.png" alt="ppo算法伪代码" width="800">
  <p><em>图 2. ppo算法伪代码</em></p>
</div>

但在实践中，PPO 的理论简洁与工程落地完全是两回事。价值函数训练、优势估计、KL 控制和奖励归一化等环节布满调参陷阱。

有篇经典博客甚至总结了 [37个PPO实现细节](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)，实验表明不同的细微实现变体会显著改变基准得分：

<div align="center">
  <img src="./images/14-2-ppo实现细节对性能的影响.png" alt="ppo实现细节对性能的影响.png" width="800">
  <p><em>图 3. ppo实现细节对性能的影响.png</em></p>
</div>

论文 [Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO](https://arxiv.org/abs/2005.12729) 也系统探讨了代码细节为何如此关键——有时即便策略梯度实现存在偏差，其他工程技巧仍可能左右最终效果。

因此，要真正吃透 PPO，必须深入代码层面的具体实现。

下面参考 [alpaca_farm 的 PPO 实现](https://github.com/tatsu-lab/alpaca_farm/blob/30717ddae735365de756ee2085191b491a71788d/src/alpaca_farm/rl/ppo_trainer.py)，拆解典型 on-policy LLM 训练循环的四个核心模块：

- **Rollout（采样）**：用当前策略生成回复并收集前后向数据；
- **奖励塑形（Reward Shaping）**：结合任务奖励与逐 token KL 惩罚；
- **优势估计（GAE）**：利用价值网络估计每个 token 的低方差优势；
- **损失计算（Policy + Value Loss）**：用双裁剪损失联合优化 Actor 与 Critic（此外还包含日志记录与模型保存）。

**1. 奖励塑形（Reward Shaping）**

将稀疏的任务奖励（仅在序列末尾给出）与密集的逐 token KL 惩罚结合，构造出可直接训练的每步奖励信号：

```python
def _shape_reward(self, rewards, responses, logprobs, ref_logprobs):
    # 计算 KL 散度：用 (logp - ref_logp) 的正值部分（即新策略比参考策略更“自信”才惩罚）
    kl = torch.clamp(logprobs - ref_logprobs, min=0.0)

    # 非任务奖励 = -β * KL（β 由 self.kl_ctl 控制，可动态调整）
    non_score_rewards = -self.kl_ctl.value * kl

    # 初始化塑形奖励：先填入 KL 惩罚（每个 token 都有）
    shaped_rewards = non_score_rewards.clone()

    # 找到每个序列的最后一个非 padding token 的位置（即 EOS 或真实结尾）
    terminal_positions = (responses != self.tokenizer.pad_token_id).sum(dim=1) - 1

    # 在最后一个 token 处加上任务奖励（如数学题是否答对）
    shaped_rewards[list(range(rewards.size(0))), terminal_positions] += rewards

    return dict(shaped_rewards=shaped_rewards, non_score_rewards=non_score_rewards, kl=kl)
```

**2. 广义优势估计（GAE）**

核心做法是从序列末尾**反向递推**累加折扣 TD 误差得到每个 token 的优势，再通过减均值除标准差（whitening）稳定梯度方差：

```python
# 从后往前递推计算 GAE（反向遍历生成 token）
lastgaelam = 0
advantages_reversed = []
for t in reversed(range(gen_length)):
    nextvalues = values[:, t + 1] if t < gen_length - 1 else 0.0
    delta = rewards[:, t] + self.args.gamma * nextvalues - values[:, t]  # TD error: δ_t
    lastgaelam = delta + self.args.gamma * self.args.lam * lastgaelam    # GAE: A_t = δ_t + γλ A_{t+1}
    advantages_reversed.append(lastgaelam)

advantages = torch.stack(advantages_reversed[::-1], dim=1)
returns = advantages + values  # Q(s,a) ≈ A(s,a) + V(s)
advantages = torch_ops.whiten(advantages, shift_mean=True)  # 优势标准化以降低方差
```

<details>
<summary>展开查看完整可运行代码：_estimate_advantage（约 24 行）</summary>

```python
def _estimate_advantage(self, rewards, values):
    if self.args.whiten_rewards:
        rewards = torch_ops.whiten(rewards, shift_mean=False)  # 奖励标准化（可选）

    lastgaelam = 0
    advantages_reversed = []
    gen_length = self.args.response_len  # 生成长度（如 128）

    # 从后往前计算 GAE（反向遍历 token）
    for t in reversed(range(gen_length)):
        nextvalues = values[:, t + 1] if t < gen_length - 1 else 0.0
        # TD error: δ_t = r_t + γ * V(s_{t+1}) - V(s_t)
        delta = rewards[:, t] + self.args.gamma * nextvalues - values[:, t]
        # GAE: A_t = δ_t + γλ A_{t+1}
        lastgaelam = delta + self.args.gamma * self.args.lam * lastgaelam
        advantages_reversed.append(lastgaelam)

    advantages = torch.stack(advantages_reversed[::-1], dim=1)  # 反转回正常顺序
    returns = advantages + values  # Q(s,a) ≈ A(s,a) + V(s)

    # 优势函数标准化（减均值、除标准差）→ 降低方差
    advantages = torch_ops.whiten(advantages, shift_mean=True)

    return dict(returns=returns, advantages=advantages)
```

</details>

**3. 轨迹采样（Rollout）**

`rollout` 串联起“采样回复 → 前向计算策略与参考模型对数概率 → 奖励打分与塑形 → 合并整批后统一计算 GAE”四步流水线：

```python
for batch in queries_data:
    # 1. 从当前策略生成回复，并分别前向计算 policy 与 ref_policy 输出
    responses = unwrapped_policy.respond(queries, masks, temperature=temperature)
    policy_outputs = self.policy(queries, masks, responses)
    ref_outputs = self.ref_policy(queries, masks, responses)

    # 2. 用 reward model 打分，并叠加逐 token KL 惩罚完成奖励塑形
    reward_outputs = self.post_reward(self.reward_model(**sequences), responses)
    shaped = self._shape_reward(reward_outputs["rewards"], responses, policy_outputs["logprobs"], ref_outputs["logprobs"])
    rollouts.append(rollouts_batch.cpu())

# 3. 合并全部 batch 后统一计算 GAE，使优势归一化更稳定
rollouts = common.merge_dict(rollouts, merge_fn=torch.cat)
advantages = self._estimate_advantage(rollouts["shaped_rewards"].to(device), rollouts["values"].to(device))
```

<details>
<summary>展开查看完整 PPO rollout 流程伪代码（约 46 行）</summary>

```
@torch.inference_mode()
def rollout(self, queries_data):
    self.policy.eval()
    unwrapped_policy = self.accelerator.unwrap_model(self.policy, keep_fp32_wrapper=True)
    self.ref_policy.eval()
    self.reward_model.eval()

    rollouts = []
    for batch in tqdm.tqdm(queries_data, desc="rollout"):
        # 1. 从当前策略生成 responses
        queries, masks = batch['queries'], batch['query_attn_masks']
        responses = unwrapped_policy.respond(queries, masks, temperature=...)  # 生成

        # 2. 用当前策略计算 logprobs 和 values（critic 输出）
        policy_outputs = self.policy(queries, masks, responses, ...)  # forward

        # 3. 用参考策略（SFT 模型）计算 ref_logprobs（用于 KL）
        ref_outputs = self.ref_policy(queries, masks, responses, ...)

        # 4. 将 response 转为文本，再用 reward tokenizer 重新 tokenize
        #    （因为 policy 和 reward model 的 tokenizer 可能不同）
        text_queries = decode(queries); text_responses = decode(responses)
        text_sequences = [q + r for q, r in zip(text_queries, text_responses)]
        sequences = reward_tokenizer(text_sequences, ...)  # 重新 tokenize

        # 5. 用 reward model 计算任务奖励
        reward_outputs = self.reward_model(**sequences)
        reward_outputs = self.post_reward(reward_outputs, responses)  # 处理未正常结束的序列

        # 6. 奖励塑形：加入 KL 惩罚
        shaped = self._shape_reward(rewards=reward_outputs['rewards'], ...)

        # 7. 保存所有数据到 rollouts
        rollouts_batch.update(policy_outputs, ref_outputs, reward_outputs, shaped)
        rollouts.append(rollouts_batch.cpu())

    # 合并所有 batch
    rollouts = common.merge_dict(rollouts, merge_fn=torch.cat)

    # 8. 统一计算 GAE（用整个 rollout 数据集，更稳定）
    advantages = self._estimate_advantage(
        rewards=rollouts["shaped_rewards"].to(device),
        values=rollouts["values"].to(device),
    )

    return {**rollouts, **advantages}
```

</details>

**4. PPO 损失计算（`compute_loss`）**

`compute_loss` 同时对 Critic（价值预测）与 Actor（新旧策略概率比）施加裁剪，防止单步更新幅度过大导致策略崩塌：

```python
# --- Value Loss (Critic)：裁剪价值预测防止震荡 ---
vpred_clipped = torch.clamp(vpred, values - cliprange_value, values + cliprange_value)
vf_loss = 0.5 * torch.maximum((vpred - returns) ** 2, (vpred_clipped - returns) ** 2).mean()

# --- Policy Loss (Actor)：按概率比裁剪策略梯度 ---
ratio = torch.exp(logprob - old_logprob)
pg_losses = -advantages * ratio
pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
pg_loss = torch.maximum(pg_losses, pg_losses2).mean()

# 总损失 = 策略损失 + vf_coef * 价值损失
loss = pg_loss + self.args.vf_coef * vf_loss
```

<details>
<summary>展开查看完整 PPO 损失计算伪代码（约 30 行）</summary>

```
def compute_loss(self, rollouts):
    # 提取旧策略数据（from rollout）
    values, old_logprob, returns, advantages, ... = rollouts

    # 用当前策略重新计算 logprobs 和 values
    outputs = self.policy(queries, masks, responses, ...)
    vpred = outputs["values"]      # 新的 value 预测
    logprob = outputs["logprobs"]  # 新的 log prob

    # --- Value Loss (Critic) ---
    # 裁剪 value 预测（类似 PPO 裁剪）
    vpredclipped = torch.clamp(vpred, values ± cliprange_value)
    vf_losses1 = (vpred - returns) ** 2
    vf_losses2 = (vpredclipped - returns) ** 2
    vf_loss = 0.5 * max(vf_losses1, vf_losses2).mean()  # PPO-style value loss

    # --- Policy Loss (Actor) ---
    ratio = exp(logprob - old_logprob)  # 新旧策略概率比
    pg_losses = -advantages * ratio
    pg_losses2 = -advantages * clip(ratio, 1-ε, 1+ε)
    pg_loss = max(pg_losses, pg_losses2).mean()  # PPO 裁剪目标

    # 总损失 = 策略损失 + vf_coef * 价值损失
    loss = pg_loss + self.args.vf_coef * vf_loss

    # 记录统计量
    approxkl = 0.5 * (logprob - old_logprob)^2 的均值
    entropy = outputs["entropies"].mean()

    return loss, stats
```

</details>

在语言模型的 PPO 训练过程中，一个健康、合理的训练曲线是什么样？

<div align="center">
  <img src="./images/14-3-ppo训练过程曲线.png" alt="ppo训练过程曲线" width="800">
  <p><em>图 4. ppo训练过程曲线</em></p>
</div>

- **`objective/kl_sum_seq`（左图）**：该指标按字面含义表示策略模型与参考模型之间每条回复的逐 token KL 散度之和（对 batch 取平均），其上升说明策略正在逐步偏离初始 SFT 模型。
  - **标注勘误**：图中左上角原始标注“Increasing overall rewards”有误；塑形奖励在 AlpacaFarm 中另行记录为 `objective/shaped_rewards`（数值应为中图 `objective/rewards` 与右图 `objective/non_score_rewards` 之和，约 2–3 左右，而非左图的 15–50）。
- **`Incl. reward model`（中图）**：不含 KL 惩罚的原始任务奖励稳步上升，反映模型在回答准确性与指令遵循等核心任务上持续变好。
- **`Negative KL rewards`（右图）**：即负的 KL 惩罚项 $-\beta \cdot \text{KL}$；缓慢下降表明模型在合理范围内探索改进而未失控，体现了 PPO“近端”约束的思想。

> **核心结论**：这三条曲线共同描绘了健康的 PPO 训练轨迹——模型在奖励信号引导下稳步提升，同时借助 KL 惩罚避免过度偏离初始策略。

### 3.2 为什么我们需要另一个强化学习（RL）算法？

**1. 为什么不直接用 PPO？**
PPO 是目前最成功的在线强化学习算法之一，尤其在语言模型的对齐（Alignment）中被广泛应用。但它有两个主要缺点：

- **实现复杂 (complicated implementation)**：PPO 不是一个简单的“开箱即用”的算法。它包含多个复杂的组件，如：**Rollout 采样**、**奖励塑形**、 **优势估计**、**损失计算**等。这些步骤需要精心设计和调试，对于新手或追求快速迭代的研究者来说，门槛很高。

- **价值模型 (Value model) 的负担**：PPO 需要一个额外的 **价值网络（Value Model）** 来估计状态的价值（`V(s)`），从而计算优势函数（`A = Q - V`）。
    - **内存消耗大 (memory hungry)**：在大模型 RLHF 中，价值模型通常是一个与策略模型同等规模的独立模型（参数 $\phi$ 独立于策略参数 $\theta$，一般从奖励模型或 SFT 模型初始化），需要额外维护一套完整的模型权重、梯度与优化器状态，显存和计算开销几乎翻倍。
    - **额外的调参 (additional tuning)**：价值网络本身也需要训练和优化，这增加了整个系统的复杂性和超参数搜索空间。你需要同时调优策略网络和价值网络，确保它们协同工作。

> **总结**：PPO 虽然强大且有效，但其**工程复杂度高、资源消耗大、调参困难**，尤其是在低资源或追求高效开发的场景下，显得不够轻便。

**2. 为什么不直接用 DPO？**

DPO（Direct Preference Optimization）是近年来兴起的一种替代方案，它绕过了传统的强化学习框架，直接从人类偏好数据中进行优化。但其也存在以下限制：

- **数据形式不匹配（Data not inherently pairwise）**：DPO 依赖**成对偏好比较**（同一提示下对比 response A 与 B 谁更好）；但在“可验证奖励”任务中，反馈通常是单个回复的标量分数（如数学题答对 1 分、答错 0 分），无法直接套用 DPO。

- **离线算法（Offline）**：DPO 在预先收集的固定偏好数据集上一次性训练，无法像 PPO 那样持续在线采样、即时获得反馈并迭代探索。虽可通过迭代扩展为在线版本，但会增加系统复杂度，失去离线方法的简洁优势。

> **总结**：DPO 在处理**人类偏好数据**时非常优雅和高效，但它**不适用于非成对的、可验证的标量奖励场景**，并且其离线特性限制了它在需要持续探索和在线学习任务中的应用。

### 3.3 GRPO：去掉了价值函数的 PPO

**GRPO（Group Relative Policy Optimization）** 最早提出于 [DeepSeekMath](https://arxiv.org/pdf/2402.03300)，并在 [Deepseek-R1](https://arxiv.org/abs/2501.12948) 中得到广泛关注。

与 PPO 相比，GRPO 最大的改动是**移除了价值函数（Value Function）及基于价值网络的广义优势估计（GAE）**——这是其轻量化的根本原因。取而代之，它通过“组内 z-score”（z-score within group）直接估算每条回复的相对优势。

<div align="center">
  <img src="./images/14-4-ppo与grpo的对比.png" alt="PPO与GRPO的对比" width="800">
  <p><em>图 5. PPO与GRPO的对比</em></p>
</div>

> **核心公式**：GRPO = PPO - Value Model + Group Z-Score Advantage。

**GRPO 的目标函数**

$$
\begin{aligned}
\mathcal{J}_{\text{GRPO}}(\theta)
&= \mathbb{E}_{q \sim P(Q),\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(O|q)} \Bigg[
\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \Bigg(
\min\left(
\frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})} \hat{A}_{i,t},\ 
\text{clip}\left( \frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})}, 1-\epsilon, 1+\epsilon \right) \hat{A}_{i,t}
\right) \\
&\qquad - \beta \mathbb{D}_{\text{KL}} \left( \pi_\theta \,\|\, \pi_{\text{ref}} \right)
\Bigg) \Bigg]
\end{aligned}
$$

- `min(...)` 部分：是逐 token 的 PPO 经典裁剪目标函数（并对每条回复按长度 $|o_i|$ 取平均），用于更新策略 $\pi_\theta$。
    - $\frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})}$ 是新旧策略在生成第 $i$ 条回复第 $t$ 个 token 时的条件概率比。
    - $\hat{A}_{i,t}$ 是第 $i$ 个输出 $o_i$ 在第 $t$ 个 token 处的“优势”，在结果监督（Outcome Supervision）下整条回复共享同一个组内归一化优势 $\hat{A}_{i,t} = A_i$，这是 GRPO 最大的创新点。
    - `clip(...)` 是 PPO 的裁剪机制，防止策略更新过大。
- $-\beta \mathbb{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ 部分：这是逐 token 的 KL 散度惩罚项，用于防止新策略 $\pi_\theta$ 偏离参考策略 $\pi_{\text{ref}}$ 太远，保证生成结果的稳定性。
    - $\beta$ 是控制 KL 惩罚强度的超参数。

PPO 的目标函数：

$$
\min \left(
\frac{\pi_\theta(a|s)}{\pi_{\theta_k}(a|s)} A^{\pi_{\theta_k}}(s,a),\
\text{clip} \left( \frac{\pi_\theta(a|s)}{\pi_{\theta_k}(a|s)}, 1-\epsilon, 1+\epsilon \right) A^{\pi_{\theta_k}}(s,a)
\right)
$$

GRPO 与 PPO 两者的目标函数结构非常相似，都包含概率比和裁剪。核心区别在于 `A` 的来源：
- **PPO**: `A` 是通过价值网络 `V(s)` 和 GAE 计算出来的，这是一个复杂且资源密集的过程。
- **GRPO**: `A` 是通过组内 z-score 计算出来的，这是一个简单、快速、无需额外模型的过程。

**KL 散度的计算**

$$
\mathbb{D}_{\text{KL}} \left( \pi_\theta \,\|\, \pi_{\text{ref}} \right)
= \frac{\pi_{\text{ref}}(o_{i,t}|q, o_{i,<t})}{\pi_\theta(o_{i,t}|q, o_{i,<t})}
- \log \frac{\pi_{\text{ref}}(o_{i,t}|q, o_{i,<t})}{\pi_\theta(o_{i,t}|q, o_{i,<t})} - 1
$$

这是 John Schulman 提出的无偏且非负的 KL 散度估计量（$k_3$ 估计量），在每个采样 token $o_{i,t}$ 处逐 token 计算，用于衡量当前策略 $\pi_\theta$ 和参考策略 $\pi_{\text{ref}}$ 在给定上下文 $(q, o_{i,<t})$ 时的条件概率差异。

**组内 z-score 优势**

$$
A_i = \frac{r_i - \text{mean}(\{r_1, r_2, \cdots, r_G\})}{\text{std}(\{r_1, r_2, \cdots, r_G\})}
$$

这是 GRPO 的灵魂所在！它完全抛弃了 PPO 中复杂的 GAE 计算。

**如何计算？**

- 对于每一个问题 $q$，从旧策略 $\pi_{\text{old}}$ 中**采样一组（$G$ 个）不同的回复** $\{o_1, o_2, \dots, o_G\}$。
- 用奖励模型或可验证规则，为这 $G$ 个回复**分别打分**，得到一组奖励 $\{r_1, r_2, \dots, r_G\}$。
- 计算这组奖励的**均值（mean）和标准差（std）**。
- 将每个回复 $o_i$ 的奖励 $r_i$ 减去均值，再除以标准差，得到它的 $A_i$。

**为什么叫 “z-score”？**

在统计学中，z-score 表示一个数据点距离平均值有多少个标准差。这里，$A_i$ 表示回复 $o_i$ 的奖励在本组中的“相对优劣程度”：$A_i > 0$ 说明比组内平均水平好，$A_i < 0$ 则说明比平均水平差。

**为什么有效？**

- **简单高效**：不需要训练额外的价值网络，也不需要复杂的 GAE 计算。
- **自归一化**：通过组内比较，自动消除了不同问题之间奖励尺度不一致的问题。例如，一道题最高 10 分、另一道最高 5 分，z-score 仍能公平地反映组内相对好坏。
- **适用于可验证奖励**：对于一道数学题，模型生成多个答案后由程序自动判分（0 或 1），再用 z-score 放大正确答案并抑制错误答案。

> **核心结论**：在在线学习（边采样边更新）的场景下，GRPO 本质上就是一种使用了组内标准化奖励的策略梯度方法。

**代码解读：一个极简的 GRPO 实现**

GRPO 的工程实现非常简洁，无需维护价值网络或 GAE 循环。下面基于 [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment/blob/main/nano_r1_script.py) 项目的源码，拆解其**损失计算**与**组内优势构造**两大核心函数。

> **实现说明（$\mu = 1$ 单步严格 on-policy 特例）**：下面的 `compute_pg_loss` 对应每次 rollout 仅执行单步更新的特例（$\mu = 1$ 且 $\pi_\theta = \pi_{\theta_{\text{old}}}$），此时重要性采样比率恒为 $1$、裁剪项不触发；若在同一批 rollout 上执行多步内循环更新（$\mu > 1$），则需额外缓存 `old_logps` 并显式计算带 PPO 裁剪的重要性采样比率。

**1. 策略梯度与 KL 损失计算（`compute_pg_loss`）**

核心逻辑仅需四步：将 `labels_mask` 右移对齐有效回复 token，利用 Schulman $k_3$ 近似计算逐 token `kl_penalty`，仅在有效 response token 上累计 `entropy` 与 `policy_loss`，最后统一除以 `total_response_len` 归一化：

```python
# 1. 对齐 response mask，用 Schulman k3 近似高效计算逐 token KL 惩罚
labels_mask = labels_mask[..., 1:].to(logps.dtype)
ref_logratio = ref_logps - logps
kl_penalty = (torch.exp(ref_logratio) - 1 - ref_logratio) * labels_mask

# 2. 辅助统计量：仅对有效 response token 统计负对数概率之和（后续统一除以 total_response_len）
with torch.no_grad():
    entropy = -(logps * labels_mask).sum()

# 3. 策略梯度损失（单步严格 on-policy 特例：μ=1 且 π_θ = π_{θ_old}，重要性采样比恒为 1）
policy_loss = (-logps * advantages[..., 1:]) * labels_mask

# 4. 组合总损失并按 batch 有效回复 token 总数归一化
loss = (policy_loss + KL_COEFFICIENT * kl_penalty).sum() / total_response_len
```

<details>
<summary>展开查看完整可运行代码：compute_pg_loss（约 83 行）</summary>

```python
def compute_pg_loss(
    policy_model: Union[DeepSpeedEngine, PreTrainedModel], # 当前要训练的语言模型
    batch: Dict[str, torch.Tensor], # 一个包含训练数据的字典
    total_response_len: torch.Tensor, # 当前 batch 中有效回复 token 的总数（标量张量）
    TEMPERATURE: float, # 生成时的温度参数（影响 log-prob 计算）
    KL_COEFFICIENT: float, # 控制 KL 惩罚强度的超参数
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute the policy gradient loss with KL penalty between policy and reference models.

    This function:
    1. Calculates KL divergence penalty between the models
    2. Computes policy gradient loss using advantages
    3. Combines the losses with KL coefficient

    Args:
        policy_model: The model being trained
        batch: Dictionary containing:
            - input_ids: Tensor of shape [batch_size, seq_len]
            - attention_mask: Tensor of shape [batch_size, seq_len]
            - labels: Tensor of shape [batch_size, seq_len] with -100 for ignored positions
            - advantages: Tensor of shape [batch_size, seq_len]
            - ref_log_probs: Tensor of shape [batch_size, seq_len-1]
        total_response_len: Total number of valid tokens in the batch. This is a scalar tensor.

    Returns:
        Tuple containing:
            - loss: Combined policy gradient and KL penalty loss (scalar tensor)
            - metrics: Dictionary with detailed loss components:
                - policy_loss: Pure policy gradient loss
                - kl_penalty: KL divergence penalty
                - entropy: Policy entropy
    """

    # 1. 从 batch 中提取关键张量
    input_ids = batch["input_ids"]  # [batch_size, seq_len]，完整序列（prompt + response）
    attention_mask = batch["attention_mask"]  # [batch_size, seq_len]，指示有效 token
    labels = batch["labels"]  # [batch_size, seq_len]，通常与 input_ids 相同或右移一位
    labels_mask = batch["labels_mask"]  # [batch_size, seq_len]，1 表示该位置是 response token，0 表示 prompt 或 padding
    advantages = batch["advantages"]  # [batch_size, seq_len]，每个 token 的“优势”值（来自组内归一化）
    ref_logps = batch["ref_log_probs"]  # [batch_size, seq_len-1]，参考模型在 response token 上的 log-prob（长度比 input_ids 少 1）

    # 2. 构建模型输入
    model_inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "labels_mask": labels_mask,
    }

    # 3. 计算当前策略的 token log-probabilities
    logps = compute_token_log_probs(policy_model, model_inputs, TEMPERATURE)  # 让 policy_model 对 input_ids 做前向传播，得到每个 token 的 log-probability，输出形状是 [batch_size, seq_len-1]，因为模型预测的是 input_ids[1:]

    # 4. 对齐 mask 并计算 KL 惩罚项
    labels_mask = labels_mask[..., 1:].to(logps.dtype)  # 将 labels_mask 也右移一位，与 logps 对齐，只保留 response token 的 mask，输出形状是 [batch_size, seq_len-1]，
    
    # 直接计算 KL 需要对整个词汇表求和（sum(p * log(p/q))），计算量极大。使用了 Bregman divergence 的一种近似，而这个近似只依赖于 logps 和 ref_logps（即 token-level 的 log-prob），非常高效。
    ref_logratio = ref_logps - logps
    kl_penalty = torch.exp(ref_logratio) - 1 - ref_logratio  # [batch_size, seq_len-1]
    kl_penalty = kl_penalty * labels_mask  # [batch_size, seq_len-1]，只对 response token 计算 KL 惩罚，忽略 prompt

    # 5. 计算辅助统计量（不参与梯度）
    with torch.no_grad():
        entropy = -(logps * labels_mask).sum()  # 仅统计有效 response token 的负对数概率之和（后续统一除以 total_response_len）
        zero_advantages = close_to_zero(advantages[..., 1:], labels_mask)  # scalar

    # 6. 计算策略梯度损失（对应单步严格 on-policy 特例：μ=1 且 π_θ = π_{θ_old}，重要性采样比恒为 1）
    policy_loss = -logps * advantages[..., 1:]  # [batch_size, seq_len-1]，advantages[..., 1:]取 advantage 从第 2 个 token 开始，与 logps 对齐
    policy_loss = policy_loss * labels_mask  # [batch_size, seq_len-1]

    # 7. 组合总损失并归一化
    loss = (policy_loss + KL_COEFFICIENT * kl_penalty).sum() / total_response_len  # 将策略损失和 KL 惩罚加权求和，除以 total_response_len，将总损失归一化为每个有效 token 的平均损失，使 loss 值在不同 batch size 下可比。

    # 8. 构建返回的指标字典
    metrics = {
        "policy_loss": policy_loss.sum().item() / total_response_len.item(),
        "kl_penalty": kl_penalty.sum().item() / total_response_len.item(),
        "entropy": entropy.item() / total_response_len.item(),
        "zero_advantages_ratio": zero_advantages.item() / total_response_len.item(),
    }

    return loss, metrics

```

</details>

**2. 组内 z-score 优势构造（`create_training_episodes`）**

对每个样本生成的 $G$ 条回复先调用可验证奖励函数打分，再在组内做 z-score 归一化（分母加 `1e-4` 防止组内全对或全错时除以 0），最后将回复级优势广播至每个回复 token：

```python
for sample, group_indices in zip(samples, groups):
    response_token_ids = [all_generations[i] for i in group_indices]
    responses = tokenizer.batch_decode(response_token_ids, skip_special_tokens=False)

    # 1. 调用可验证奖励函数（如数学对错、代码单测）为组内每条回复打分
    rewards_and_metrics = [compute_reward(resp, sample, EOS_TOKEN) for resp in responses]
    rewards, reward_metrics = zip(*rewards_and_metrics)

    # 2. 组内 z-score 归一化优势（+ 1e-4 防止组内奖励全相同时方差为 0 导致 NaN）
    rewards = np.array(rewards)
    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

    # 3. 将回复级标量优势广播到每个 response token，对齐 log-probability 维度
    per_token_advantages = [[adv] * len(resp) for adv, resp in zip(advantages, response_token_ids)]
```

<details>
<summary>展开查看完整可运行代码：create_training_episodes（约 64 行）</summary>

```python
def create_training_episodes(
    samples,
    all_generations,
    all_finish_reasons,
    tokenizer,
    EOS_TOKEN: str,
    GENERATIONS_PER_SAMPLE: int,
):
    # 1. 数据校验与分组

    assert len(all_generations) == len(all_finish_reasons) # all_generations 是模型生成的所有回复，all_finish_reasons 是每个回复的结束原因（如 "stop" 或 "length"），samples 是原始输入样本
    assert len(all_generations) == len(samples) * GENERATIONS_PER_SAMPLE # GENERATIONS_PER_SAMPLE 是一个超参数，表示对每个输入样本 sample，要生成多少个不同的回复（例如 3 个）。所以总回复数 = 样本数 × 每样本生成数。

    # 将所有生成的回复按样本分组。例如，如果 GENERATIONS_PER_SAMPLE=3，那么 groups = [[0,1,2], [3,4,5], ...]，其中 [0,1,2] 对应第一个样本生成的三个回复
    groups = [
        list(range(i, i + GENERATIONS_PER_SAMPLE)) for i in range(0, len(all_generations), GENERATIONS_PER_SAMPLE)
    ]

    # 2. 初始化存储变量

    all_query_token_ids, all_response_token_ids, all_advantages = [], [], []
    stats = {"response_lengths": [], "rewards": [], "non_stop_rate": []}

    # 3. 核心循环：对每个样本及其生成的回复组进行处理
    # 对于当前样本 sample，获取它对应的 group_indices（如 [0,1,2]），然后提取出该组的结束原因、token ID 和解码后的文本
    for sample, group_indices in zip(samples, groups):
        finish_reasons = [all_finish_reasons[i] for i in group_indices]
        response_token_ids = [all_generations[i] for i in group_indices]
        responses = tokenizer.batch_decode(response_token_ids, skip_special_tokens=False)

        # 对组内的每一个回复 resp，调用 compute_reward 函数计算其奖励分数。compute_reward 是你自定义的函数，比如判断数学题是否答对、代码是否能运行等
        rewards_and_metrics = [compute_reward(resp, sample, EOS_TOKEN) for resp in responses]
        rewards, reward_metrics = zip(*rewards_and_metrics) # zip(*rewards_and_metrics) 将 (reward, metrics) 元组解包成两个列表：rewards 和 reward_metrics

        # 4. 关键步骤：计算组内归一化的“优势” (Advantages)
        rewards = np.array(rewards)
        advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4) # rewards - rewards.mean()：计算每个回复的奖励相对于组内平均值的偏差; 除以组内标准差，得到 z-score; 当组内所有奖励都相同时（标准差为 0），直接除以 0 会导致 NaN 错误。加上一个极小的常数 1e-4 可以避免这种情况，保证计算稳定

        # 将每个回复的标量优势值 resp_adv 扩展为一个序列，使其长度与回复的 token 数相同,目的是为了让优势信号可以与每个 token 的 log-probability 对齐，从而计算策略梯度损失
        per_token_advantages = [[adv] * len(resp) for adv, resp in zip(advantages, response_token_ids)]

        # 5. 收集最终数据并返回
        # 将当前组的数据（样本、回复 token ID、优势）追加到全局列表中，以便后续统一处理
        all_query_token_ids.extend([sample["input_ids"]] * GENERATIONS_PER_SAMPLE)
        all_response_token_ids.extend(response_token_ids)
        all_advantages.extend(per_token_advantages)

        # 记录一些有用的统计信息，如平均奖励、未正常结束的比例、回复长度等
        stats["rewards"].extend(rewards)
        stats["non_stop_rate"].extend([fr != "stop" for fr in finish_reasons])
        stats["response_lengths"].extend([len(ids) for ids in response_token_ids])

        for rm in reward_metrics:
            for k, v in rm.items():
                stats.setdefault(f"reward_metrics/{k}", []).append(v)

    # 将所有数据打包成一个字典 episodes 返回，供后续的 compute_pg_loss 函数使用
    episodes = {
        "all_query_token_ids": all_query_token_ids,
        "all_response_token_ids": all_response_token_ids,
        "all_advantages": all_advantages,
    }

    return episodes, stats
```

</details>

**GRPO 的实际效果**

GRPO 的实际效果如何呢？下图展示了在两个数学推理基准测试上的模型性能：

<div align="center">
  <img src="./images/14-5-grpo与其他训练方法在两个数学推理基准测试上的模型性能对比.png" alt="GRPO与其他训练方法在两个数学推理基准测试上的模型性能对比" width="800">
  <p><em>图 6. GRPO与其他训练方法在两个数学推理基准测试上的模型性能对比</em></p>
</div>

左图 GSM8K 是小学数学应用题数据集，右图 MATH 是高难度高中数学竞赛题数据集；纵轴为准确率（Acc %），横轴为训练步数（Steps），四条曲线对应四种方法：

- **RFT（Rejection Sampling Fine-Tuning，拒绝采样微调，紫线）**：先从 SFT 模型采样多条回答，过滤错误答案、保留正确答案，再做监督微调。
- **Online RFT（绿线）**：RFT 的在线版本，过滤采样来自训练中的实时策略模型而非固定 SFT 模型。
- **GRPO+OS（Outcome Supervision，结果监督，橙线）**：仅根据最终答案对错打分，整条回答的所有 token 共享同一个组内归一化优势。
- **GRPO+PS（Process Supervision，过程监督，蓝线）**：在 GRPO 基础上额外引入过程监督，不仅奖励最终答案，也奖励正确的中间解题步骤。

从两张图中可以得出三点核心结论：

- **GRPO 显著优于 RFT**：在 GSM8K 与 MATH 上，橙线（GRPO+OS）和蓝线（GRPO+PS）均明显高于紫线（RFT），说明组相对强化学习比单纯拒绝采样微调更有效。
- **过程监督带来额外增益**：大多数训练步数下，蓝线（GRPO+PS）略高于橙线（GRPO+OS），表明步骤级监督信号可进一步提升推理表现。
- **训练过程更平滑稳定**：相较波动较大的 RFT 与 Online RFT，GRPO 曲线整体更加平滑。

### 3.4 GRPO 的潜在缺陷：长度偏差 (Length Bias)

虽然 GRPO 效果拔群，但学术界（如 "Dr. GRPO" 论文）指出其数学上存在瑕疵：

**有偏梯度**

GRPO 通过“组内 z-score”来归一化奖励或计算优势，这样做是为了在不引入值函数的情况下提高训练稳定性。然而，z-score 中涉及的标准差（stdev）依赖于所观察到的样本（与当前策略输出有关），使整个过程不再是严格无偏的基线减法，会在理论上引入偏差。

一个无偏梯度版本的 GRPO 是怎样的？

<div align="center">
  <img src="./images/14-6-Dr-GRPO与标准的GRPO的数学公式与性能对比.png" alt="Dr.GRPO与标准的GRPO的数学公式与性能对比" width="800">
  <p><em>图 7. Dr.GRPO与标准的GRPO的数学公式与性能对比</em></p>
</div>

Dr. GRPO 的核心改动在于移除了 GRPO 原有的 $\frac{1}{|o_i|}$（响应长度归一化）和 $\frac{1}{\text{std}(\{R(q, o_1), \dots, R(q, o_G)\})}$（标准差归一化），从而修正了 GRPO 中存在的响应长度偏见和问题难度偏见。

右图展示了 GRPO 和 Dr. GRPO 在训练过程中的奖励（Reward）与输出长度（Output length）之间的关系。Dr. GRPO 通过移除偏见，有效地阻止了模型生成不必要的冗长响应（尤其是在回答错误时），从而提高了 token 效率。

**问题难度偏见**

GRPO 优势函数中的标准差归一化项 $\frac{1}{\text{std}(\{R(q, o_1), \dots, R(q, o_G)\})}$ 会过度加权（upweight）那些“太容易”或“太难”的问题。

具体而言，对于 0/1 二值可验证奖励，组内成功率为 $p$ 时标准差约为 $\sqrt{p(1-p)}$；当题目极易（$p \to 1$）或极难（$p \to 0$）时标准差最小，取倒数后反而获得更大的梯度权重。

**长度偏见**

响应长度偏见源于在 GRPO 的目标函数中，将每个 token 的优势函数（Advantage）除以整条响应的长度 $|o_i|$：

$$
\dots \times \frac{\hat{A}_{i,t}}{|o_i|} \dots
$$

其中 $|o_i|$ 表示响应 $o_i$ 的长度（token 数量），优势函数为：

$$
\hat{A}_{i,t} = \frac{R(q, o_i) - \text{mean}(\{R(q, o_1), \dots, R(q, o_G)\})}{\text{std}(\{R(q, o_1), \dots, R(q, o_G)\})}
$$

这会对正确回答与错误回答产生不对称的梯度诱导：

- **对正确回答的影响（正优势 $\hat{A}_{i,t} > 0$）**：除以较小的长度 $|o_i|$ 会得到更大的正向梯度，激励模型偏好生成**更短**的正确答案（简洁性偏好）。
- **对错误回答的影响（负优势 $\hat{A}_{i,t} < 0$）**：除以较大的长度 $|o_i|$ 会使负向梯度绝对值变小，从而减轻对冗长错误回答的惩罚。

> **核心结论**：长度归一化项 $\frac{1}{|o_i|}$ 会诱导模型在答错时生成更长的回复，引发“**越错越长**”现象。

**GRPO 两大偏差与 Dr. GRPO 修正对照表**

| 偏差类型 | GRPO 原始归一化项 | 成因与负面影响 | Dr. GRPO 修正方式 |
| --- | --- | --- | --- |
| **问题难度偏见** | 优势项中的 $\frac{1}{\text{std}(\{R(q, o_1), \dots, R(q, o_G)\})}$ | 二值奖励下标准差约 $\sqrt{p(1-p)}$，导致极易（$p \to 1$）或极难（$p \to 0$）题目获得过大梯度权重 | 移除标准差归一化，仅保留组内去均值优势 $R(q, o_i) - \text{mean}(\cdot)$ |
| **响应长度偏见** | 目标函数中的逐序列平均项 $\frac{1}{\lvert o_i \rvert}$ | 正优势偏向短回答、负优势下回复越长惩罚越轻，诱导“越错越长” | 移除 $\frac{1}{\lvert o_i \rvert}$ 归一化，消除长错误回答的惩罚衰减，提升 token 效率 |

## 4 案例研究

这里我们介绍三个关于 RLVR 的工作：
- Deepseek R1：是许多近期 RLVR 工作的核心，包含许多有趣的细节。
- Kimi K1.5：与 R1 同时期，RLVR 提供了与 R1 互补的细节。
- Qwen 3：最新的开源推理模型尝试，低数据量 RLVR

### 4.1 DeepSeek R1

[DeepSeek R1](https://arxiv.org/pdf/2501.12948)这篇论文引起了不小的轰动。

<div align="center">
  <img src="./images/14-7-DeepSeek-R1引起广泛的关注.png" alt="DeepSeek-R1引起广泛的关注" width="800">
  <p><em>图 8. DeepSeek-R1引起广泛的关注</em></p>
</div>

R1 有何特别之处？

- 在推理任务上性能与 OpenAI o1（o1-1217）相当
- 开放的 RL 配方（且相当简单）
    - 终结了关于 MCTS/PRM 必要性的猜测
- SFT 见解（包括 R1-zero 和 distil-r1）

他们沿用来自 DeepSeekMath 这篇论文里的 GRPO 成果。

<div align="center">
  <img src="./images/14-8-GRPO和其他算法的对比.png" alt="GRPO和其他算法的对比" width="800">
  <p><em>图 9. GRPO和其他算法的对比</em></p>
</div>

该图展示了在两个数据集——GSM8K（左图）和 MATH（右图）——上，四种不同算法（RFT、Online RFT、GRPO+OS、GRPO+PS）在训练过程中准确率（Acc %）随训练步数（Steps）的变化。

DeepSeek R1 的成功证明了**纯强化学习**在推理任务上的巨大潜力。

**R1-Zero：纯粹的 RL**

- **设置**：直接在 Base 模型（DeepSeek-V3）上运行 GRPO。
- **奖励**：
  - **准确性奖励**：答案是否正确（通过规则匹配或编译器验证）。
  - **格式奖励**：强制模型使用 `<think>` 和 `</think>` 标签包裹思维过程。
- **数据**：未公开。

<div align="center">
  <img src="./images/14-9-Deepseek-R1-Zero和OpenAI-o1在相关推理基准上的性能对比.png" alt="Deepseek-R1-Zero和OpenAI-o1在相关推理基准上的性能对比" width="800">
  <p><em>图 10. Deepseek-R1-Zero和OpenAI-o1在相关推理基准上的性能对比</em></p>
</div>

在大多数情况下，DeepSeek-R1-Zero 与 o1-mini 的表现相当或更好，并且在几个数学与推理任务上与 o1-0912 接近或相当。但在代码领域（LiveCodeBench、CodeForces），DeepSeek-R1-Zero 的表现不如 o1 模型。

**Aha Moment（顿悟时刻）**：DeepSeek-R1-Zero 在训练中期开始自发涌现自我反思（Self-correction）行为，例如输出“等等，我算错了，应该重新尝试……”。

<div align="center">
  <img src="./images/14-10-DeepSeek-R1-Zero在训练期间的AIME准确率和在训练集上的平均响应长度.png" alt="DeepSeek-R1-Zero在训练期间的AIME准确率和在训练集上的平均响应长度" width="800">
  <p><em>图 11. DeepSeek-R1-Zero在训练期间的AIME准确率和在训练集上的平均响应长度</em></p>
</div>

思维时间的增加促进了复杂行为的自主发展。 具体而言，DeepSeek-R1-Zero 越来越多地展现出高级推理策略，例如反思性推理和系统性地探索替代解决方案，显著提升了其在数学和编码等可验证任务上的表现。

<div align="center">
  <img src="./images/14-11-aha-moment的发现.png" alt="aha moment的发现" width="800">
  <p><em>图 12. aha moment的发现</em></p>
</div>

值得注意的是，在训练过程中，DeepSeek-R1-Zero 表现出一个“顿悟时刻”，其特征是在反思过程中使用“等等”一词的频率突然增加。这一时刻标志着推理模式的显著变化，并清晰地展示了 DeepSeek-R1-Zero 的自我演化过程。

**但也许有点言过其实？**

Dr. GRPO 指出，GRPO 的优化目标中本身包含响应长度归一化项 $\frac{1}{|o_i|}$，即使只使用规则可验证奖励，模型在最大化该有偏目标的过程中也会在答错时倾向于生成越来越长的回复，从而放大响应长度增长的现象。

<div align="center">
  <img src="./images/14-6-Dr-GRPO与标准的GRPO的数学公式与性能对比.png" alt="Dr.GRPO与标准的GRPO的数学公式与性能对比" width="800">
  <p><em>图 13. Dr.GRPO与标准的GRPO的数学公式与性能对比</em></p>
</div>

基础模型早已表现出“aha moment”：

<div align="center">
  <img src="./images/14-12-DeepSeek-V3-Base早已展现出aha-moment现象案例.png" alt="DeepSeek-V3-Base早已展现出aha-moment现象案例" width="800">
  <p><em>图 14. DeepSeek-V3-Base早已展现出aha-moment现象案例</em></p>
</div>

**DeepSeek-R1**

尽管 DeepSeek-R1-Zero 展现出强大的推理能力，但它也面临可读性差和语言混合等挑战（因为 DeepSeek-V3-Base 在中英等多语种上训练）。

为解决这些问题，DeepSeek 团队设计了多阶段训练流水线 DeepSeek-R1，整体流程如图 15 所示：

<div align="center">
  <img src="./images/14-13-Deepseek-R1开发流程.png" alt="Deepseek-R1开发流程" width="800">
  <p><em>图 15. Deepseek-R1开发流程</em></p>
</div>

**阶段 1：DeepSeek-R1-Zero**

以 DeepSeek-V3-Base 为基座，完全依赖强化学习训练；奖励信号仅来自规则型奖励（Rule-based Reward），包含准确性（Accuracy）与格式（Format）奖励。

**阶段 2：冷启动数据与语言一致性 RL**

以 DeepSeek-V3-Base 为基座，先使用**冷启动长思维链数据**做 **SFT** 得到 **DeepSeek-R1-Dev1**。冷启动数据的构造分为四步：

1. **高温度采样**：收集数千个高质量、多样化的推理提示，用 DeepSeek-R1-Zero 在较高温度（`temperature = 1.0`）下为每个提示生成多条推理轨迹。
2. **正确性与格式过滤**：仅保留答案正确且格式可读的样本——数学输出借助 [SymPy](https://www.sympy.org/) 解析并做表达式等价比较，格式上则应用重复检测和语言混合过滤等规则。
3. **精炼与语言统一**：提示 DeepSeek-V3 精炼推理过程并统一语言（指令：“Translate the thinking process to the same language as the question.”），消除中英混杂。
4. **生成人类可读摘要**：由于 DeepSeek-R1-Zero 仅提供最终答案，借助图 16（Listing 1）中的摘要提示生成简洁易读的解题概述与最终结果。

<div align="center">
  <img src="./images/14-14-产生人类可读回答的提示.png" alt="产生人类可读回答的提示" width="800">
  <p><em>图 16. 产生人类可读回答的提示</em></p>
</div>

随后，在 DeepSeek-R1-Dev1 基础上继续进行 RL 训练，奖励信号结合规则奖励（准确性 + 格式）与语言一致性奖励，得到 **DeepSeek-R1-Dev2**。

**阶段 3：大规模 SFT 与全场景后训练**

重新以 **DeepSeek-V3-Base** 为基座，使用 **800k** 监督数据（600k 推理数据 + 200k 非推理数据）进行 **SFT** 得到 **DeepSeek-R1-Dev3**：

- **600k 推理数据**：通过从 DeepSeek-R1-Dev2 检查点进行拒绝采样生成高质量推理轨迹。
- **200k 非推理数据**：涵盖写作、事实 QA、自我认知和翻译，沿用 DeepSeek-V3 流水线并复用部分 SFT 数据集，同时整合程序修复、前端网页开发等软件工程数据以增强现实问题解决能力。
- **按需生成 CoT**：对部分非推理任务，先调用 DeepSeek-V3 生成潜在思维链再作答；但对“hello”等简单查询不附带 CoT。

最后在 DeepSeek-R1-Dev3 上执行第二轮 RL：推理数据继续采用基于规则的可验证奖励；通用数据则使用 Reward Models 从 helpful 与 safety 两个维度捕捉人类偏好。

**DeepSeek-R1 效果如何呢？**

<div align="center">
  <img src="./images/14-15-DeepSeek-R1和其他模型的比较.png" alt="DeepSeek-R1和其他模型的比较" width="800">
  <p><em>图 17. DeepSeek-R1和其他模型的比较</em></p>
</div>

**蒸馏：我们可以将非推理模型转换为推理模型吗？**

R1 的另一个巨大贡献是证明了**大模型的推理能力可以蒸馏给小模型**。使用 R1 生成的 800k 条数据微调 Qwen2.5，让学生模型（Qwen2.5）学会教师模型（R1）的推理能力！

<div align="center">
  <img src="./images/14-16-Deepseek-R1蒸馏模型和其他模型的比较.png" alt="Deepseek-R1蒸馏模型和其他模型的比较" width="800">
  <p><em>图 18. Deepseek-R1蒸馏模型和其他模型的比较</em></p>
</div>

**使用少量高质量 SFT 样本提升数学推理能力**

除了 DeepSeek-R1 这种多阶段 RL 范式可以得到强大的推理模型外，直接在已有的强基座/指令微调模型（如 Qwen2.5-32B-Instruct）上使用少量高质量长思维链数据进行 SFT，也可以激发较强的推理能力。

<div align="center">
  <img src="./images/14-17-s1使用1k高质量样本提高数学推理能力.png" alt="s1使用1k高质量样本提高数学推理能力" width="800">
  <p><em>图 19. s1使用1k高质量样本提高数学推理能力</em></p>
</div>

李飞飞团队的文章[s1: Simple test-time scaling](https://arxiv.org/pdf/2501.19393)使用 1k 个高质量、带有长思维链的数据，在 Qwen2.5-32B-Instruct 上进行 SFT 从而获得了强大的数学推理能力。

上海交通大学的刘鹏飞团队在[LIMO: Less is More for Reasoning](https://arxiv.org/pdf/2502.03387)中也得到了相似的结论，仅使用 817（约 800）个高质量、带有长思维链的数据，在 Qwen2.5-32B-Instruct 上进行 SFT 就大大提高了模型的数学推理能力。

<div align="center">
  <img src="./images/14-18-limo使用800高质量样本提高数学推理能力.png" alt="LIMO使用约800条高质量样本提高数学推理能力" width="800">
  <p><em>图 20. LIMO 使用约 800 条（精确为 817 条）高质量样本提高数学推理能力</em></p>
</div>

> 但需要注意的是，通过少量样本来提高模型推理能力对于基座模型的能力要求比较高，上述结果在 Qwen2.5-32B-Instruct 效果较好，但是在 Qwen2.5-7B-Instruct 和 Qwen2.5-3B-Instruct 上效果较差。

**使用少量高质量样本进行 RL 提升数学推理能力**

通过 `Base + RL` 路线同样可以用少量高质量样本训练出强推理模型。

除 DeepSeek-R1-Zero 外，[LIMR](https://arxiv.org/abs/2502.11886) 基于 Qwen2.5-Math-7B 与 PPO，仅筛选 **1,389 条**样本即可匹敌乃至超越全量 **8,523 条**数据的训练效果，证明了小样本 RLVR 的可行性。

> **文献辨析**：同期工作 [Less is More: Improving LLM Alignment via Preference Data Selection](https://arxiv.org/abs/2502.14560) 研究的是通用对话偏好数据筛选与离线 DPO 对齐，而非 `Base + RL` 数学推理。

<div align="center">
  <img src="./images/14-19-limr与其他模型的性能比较.png" alt="limr与其他模型的性能比较" width="800">
  <p><em>图 21. limr与其他模型的性能比较</em></p>
</div>

**推理模型训练路线对比：DeepSeek-R1-Zero vs DeepSeek-R1 vs s1 / LIMO / LIMR**

| 代表工作 | 训练范式 | 数据需求 | 核心优缺点 |
| --- | --- | --- | --- |
| **DeepSeek-R1-Zero** | Base + 纯 RL（GRPO + 规则奖励） | 仅需可验证推理题，无 SFT 冷启动 | 证明纯 RL 可涌现长思考与自我反思；但存在可读性差、语言混合问题 |
| **DeepSeek-R1** | 冷启动 SFT + 多阶段 RL（GRPO）+ 800k SFT | 数千条冷启动 CoT + 800k SFT（600k 推理 + 200k 非推理） | 性能媲美 o1，兼具可读性与通用能力，可蒸馏赋能小模型；流水线复杂、开销大 |
| **s1 / LIMO** | 强指令模型 + 小样本长 CoT SFT | 约 817–1,000 条精选高质量长思维链 | 成本极低、实现简单；强依赖强基座（32B 有效，7B/3B 效果较差） |
| **LIMR** | Base + 小样本 RLVR（PPO + 样本筛选） | 仅筛选 1,389 条样本（匹敌 8,523 条全量） | 证明小样本 RLVR 对 7B 数学模型同样有效；依赖高质量样本筛选机制 |

**不成功的尝试**

DeepSeek-R1 团队也坦诚分享了早期探索中的两条失败路线：

**1. 过程奖励模型（Process Reward Model, PRM）**

PRM 试图评估中间推理步骤以进行重排或搜索引导，但在大规模训练中存在三大瓶颈：

- **步骤边界难以界定**：很难给出通用、可自动化评估的“正确中间步骤”定义，逐步注释与评估困难。
- **正确性标注不可靠**：自动判断中间步骤对错误差大，人工标注又无法扩展到大规模训练。
- **易发奖励黑客且成本高**：引入神经奖励模型后模型易找到作弊路径偏离真实目标，且重训奖励模型显著增加算力与管线复杂度。

**2. 蒙特卡洛树搜索（MCTS）**

受 AlphaGo / AlphaZero 启发，团队曾尝试将答案拆分为多个带标签的推理步骤，并用 MCTS 探索解空间，但面临两大核心障碍：

- **搜索空间指数爆炸**：与规则明确的棋类不同，token 生成的搜索空间呈指数级膨胀；为节点设置最大扩展限制又易陷入局部最优。
- **细粒度价值模型难以迭代训练**：搜索每一步高度依赖价值模型质量，而在开放 token 空间中训练高精度价值模型极难，难以复制 AlphaGo 的自博弈闭环。

> **核心结论**：MCTS 配合预训练价值模型虽能在推理期提升表现，但很难作为自我搜索框架在训练期持续迭代提升模型上限。

### 4.2 Kimi k1.5

**长思维链推理策略**

<div align="center">
  <img src="./images/14-20-Kimi-k1.5的长思维链结果.png" alt="Kimi-k1.5的长思维链结果" width="800">
  <p><em>图 22. Kimi-k1.5的长思维链结果</em></p>
</div>

关键步骤：
- 数据构建（困难度过滤）
- Long-CoT SFT
- RL（使用它们自己的策略梯度损失）

**数据管理**

RL 提示集（Prompt Set）的质量和多样性直接决定强化学习上限，既能引导鲁棒推理，又能抑制奖励黑客与过拟合。高质量 RL 提示集需满足三大属性：

- **多样化覆盖**：涵盖 STEM、编码和通用推理等广泛学科，通过标签系统分类以保证跨学科均衡分布。
- **平衡的难度**：合理覆盖易、中、难梯度以支持渐进式学习；采用基于模型自身能力的自适应难度评估，预过滤极简样本，方便在 RL 中灵活调整采样策略。
- **精确的可评估性**：确保推理过程与最终答案均可被客观可靠地验证，防止模型经由错误推理猜中答案（假阳性验证）：
  - **排除易猜题型**：主动剔除选择题、判断题和难以自动校验的证明题。
  - **无 CoT 盲猜过滤**：在通用问答任务中，让模型不经过任何 CoT 步骤直接盲猜答案；若在 $N = 8$ 次尝试内即可猜对，则视为易受奖励黑客攻击并予以移除。

**长思维链（Long-CoT）SFT**

在进入复杂的强化学习阶段前，先通过监督微调让模型初步内化类似人类的复杂推理范式，相当于为后续 RL 进行“预热”，使其能更高效地利用奖励信号。

具体做法是从精炼后的 RL 提示集中抽题，借助提示工程（prompt engineering）构建少量高质量、经过精确验证的长 CoT 推理路径（覆盖文本与图像输入）。这与拒绝采样（RS）类似，但更强调通过精心设计的提示主动“引导”长 CoT 生成，而非简单地从大量随机采样中筛优。

**Kimi RL**

我们希望最大化模型在参考答案上的期望奖励，同时不让模型偏离原始行为太多，目标函数为：

$$
\max_{\theta} \mathbb{E}_{(x,y^*) \sim \mathcal{D}} \left[
\mathbb{E}_{(y,z) \sim \pi_\theta} \left[ r(x, y, y^*) \right]
- \tau \text{KL}\big(\pi_\theta(x) \,\|\, \pi_{\theta_i}(x)\big)
\right]
$$

与无显式奖励的 DPO 不同，Kimi k1.5 拥有**明确的可验证奖励 $r(x, y, y^*) \in \{0, 1\}$**，其核心思想是采用**在线镜像下降（Online Mirror Descent，OMD）**：先求出 KL 正则化目标的闭式最优策略，再让参数化策略 $\pi_\theta$ 直接逼近该最优策略。

对于第 $i$ 轮迭代的 KL 正则化目标，其闭式最优策略 $\pi^*$ 为：

$$
\pi^*(y, z|x) = \frac{1}{Z} \pi_{\theta_i}(y, z|x) \exp\!\left(\frac{r(x, y, y^*)}{\tau}\right)
$$

其中 $Z = \sum_{y', z'} \pi_{\theta_i}(y', z'|x)\exp\!\left(\frac{r(x, y', y^*)}{\tau}\right)$ 为配分函数。对上式两边取对数，即可得到最优性条件：

$$
r(x, y, y^*) - \tau \log Z = \tau \log \frac{\pi^*(y, z|x)}{\pi_{\theta_i}(y, z|x)}
$$

为使参数化策略 $\pi_\theta$ 逼近最优策略 $\pi^*$，Kimi k1.5 在第 $i$ 轮直接从当前迭代策略 $\pi_{\theta_i}$ 采样轨迹 $(y, z)$，构造如下平方残差代理损失 $L(\theta)$ 并加以最小化：

$$
L(\theta) = \mathbb{E}_{(x,y^*) \sim \mathcal{D}} \left[
\mathbb{E}_{(y,z) \sim \pi_{\theta_i}} \left[
\left( r(x, y, y^*) - \tau \log Z - \tau \log \frac{\pi_\theta(y, z|x)}{\pi_{\theta_i}(y, z|x)} \right)^2
\right] \right]
$$

实际计算中，用组内采样平均奖励 $\bar{r}$ 近似不可直接求解的 $\tau \log Z$，沿负梯度方向 $-\frac{1}{2\tau}\nabla_\theta L(\theta)$ 更新参数，即得到最终的带正则化基线策略梯度：

$$
\frac{1}{k} \sum_{j=1}^{k} \left(
\nabla_\theta \log \pi_\theta(y_j, z_j | x) \left( r(x, y_j, y^*) - \bar{r} \right)
- \frac{\tau}{2} \nabla_\theta \left( \log \frac{\pi_\theta(y_j, z_j | x)}{\pi_{\theta_i}(y_j, z_j | x)} \right)^2
\right)
$$

对每条采样轨迹 $(y_j, z_j)$，更新梯度由两部分合成：**奖励驱动的策略改进**与**平方对数比正则的行为约束**，最后对 $k$ 条样本取均值作为更新方向。

**长度控制**

Kimi 团队同样观察到 RL 训练中的“过度思考”现象——响应长度随训练显著增长，虽有助于提分，但大幅推高训练与推理成本，也不符合人类阅读偏好。为此，团队引入长度奖励来约束 token 增长、提升 token 效率：

$$
\text{len\_reward}(i) = \begin{cases}
    \lambda & \text{If } r(x, y_i, y^*) = 1 \\
    \min(0, \lambda) & \text{If } r(x, y_i, y^*) = 0
\end{cases}\text{, where } \lambda = 0.5 - \frac{\text{len}(i) - \text{min\_len}}{\text{max\_len} - \text{min\_len}}.
$$

> **核心结论**：该长度奖励鼓励模型在答对的前提下尽量简洁；而对于错误回答，绝不给予正向长度奖励，且对过长的错误回答施加额外惩罚。

**横向对比：PPO vs GRPO vs Dr. GRPO vs Kimi k1.5 OMD**

| 算法 | 价值网络与优势估计 | KL 正则形式 | 偏差修正与核心特点 |
| --- | --- | --- | --- |
| **PPO** | 需要独立 Value Model + GAE | 融入塑形奖励（每 token $-\beta \cdot \text{KL}$）+ 概率比裁剪 | 通用且理论成熟，但显存开销近似翻倍、实现与调参复杂 |
| **GRPO** | 无需价值网络；组内 z-score 归一化优势 | 目标函数显式叠加逐 token Schulman $k_3$ KL 惩罚 | 轻量化、契合 RLVR，但存在长度偏见（$1/\lvert o_i \rvert$）与难度偏见（$1/\text{std}$） |
| **Dr. GRPO** | 无需价值网络；组内去均值优势（去除 $1/\text{std}$） | 同 GRPO，并移除逐序列长度归一化项 $1/\lvert o_i \rvert$ | 修正“越错越长”与极端难度过加权，显著提升 token 效率 |
| **Kimi k1.5 OMD** | 无需价值网络；组内去均值基线（$r - \bar{r}$） | 平方对数比正则 $\frac{\tau}{2}\big(\log \frac{\pi_\theta}{\pi_{\theta_i}}\big)^2$ | 基于在线镜像下降逼近闭式最优策略，配合长度奖励抑制过度思考 |

**额外细节**

采样策略：
- 为数据集分配难度标签，从易到难
- 问题的采样比例与(1-success_rate)成正比，以避免重复已解决的问题

奖励：
- 对于代码——采用具有 ground truth 解的问题，生成新的测试用例
- 对于数学——使用800k个样本来训练一个CoT奖励模型，用于答案等价性检查

**Scaling 结果**

Kimi-k1.5 在性能上与“o1”大致相当，甚至可能更优:

<div align="center">
  <img src="./images/14-21-Kimi-k1.5与其他的方法的性能对比.png" alt="Kimi-k1.5与其他模型的性能对比" width="800">
  <p><em>图 23. Kimi-k1.5 与其他代表性推理及多模态模型的性能对比</em></p>
</div>

其他有趣的结果：

<div align="center">
  <img src="./images/14-22-Kimi-k1.5模型在不同基准测试上的训练准确率和长度的变化.png" alt="Kimi-k1.5模型在不同基准测试上的训练准确率和长度的变化" width="800">
  <p><em>图 24. Kimi-k1.5 模型在不同基准测试上的训练准确率和响应长度随迭代次数的变化</em></p>
</div>

> 注意，图 24 中的分数来自一个内部的 long-CoT 实验模型，其模型尺寸远小于完整的 Kimi k1.5 long-CoT 模型。

**消融实验**

<div align="center">
  <img src="./images/14-23-Kimi-k1.5和ReST用于策略梯度优化的比较.png" alt="Kimi-k1.5和ReST用于策略梯度优化的比较" width="800">
  <p><em>图 25. Kimi-k1.5和ReST用于策略梯度优化的比较</em></p>
</div>

### 4.3 Qwen 3：思维模式融合

Qwen3 家族最大型号的模型 Qwen3-235B-A22B 性能超过了 OpenAI-o1 和 Deepseek-R1，哪怕是 Qwen3-32B 也与 o1 性能相当。

<div align="center">
  <img src="./images/14-24-Qwen3和其他模型的性能比较.png" alt="Qwen3和其他模型的性能比较" width="800">
  <p><em>图 26. Qwen3和其他模型的性能比较</em></p>
</div>

Qwen3 的后训练流程精心设计了两个核心目标：

<div align="center">
  <img src="./images/14-25-Qwen3系列模型的后训练管道.png" alt="Qwen3系列模型的后训练管道" width="800">
  <p><em>图 27. Qwen3系列模型的后训练管道</em></p>
</div>

- **思考控制**：这涉及两种不同模式的集成，即“非思考”模式和“思考”模式，使用户能够灵活选择模型是否进行推理，并通过指定思考过程的 token 预算来控制思考的深度
- **强到弱蒸馏**：这旨在简化和优化轻量级模型的训练后流程。 通过利用大型模型的知识，大大降低了构建小型模型所需的计算成本和开发工作量。

**SFT + 推理强化学习**

我们现在都知道这个套路了，Qwen 也用了很多。

- 按难度过滤（通过 best-of-n，例如 kimi）
    - 移除模型在没有 CoT 的情况下就能正确回答的问题
    - 移除与验证数据过于相似的内容
- 手动过滤 CoT 的质量（猜测 vs 正确回答）
- 使用 GRPO 在仅 3995 个示例上进行强化学习

**Qwen 3 特有的新内容**

思考模式融合——控制 CoT 的长度。

1. 混合带标签的非思考和思考数据

<div align="center">
  <img src="./images/14-26-思考模式融合阶段的SFT数据示例.png" alt="思考模式融合阶段的SFT数据示例" width="800">
  <p><em>图 28. 思考模式融合阶段的SFT数据示例</em></p>
</div>

2. **通过特殊字符串实现早停**

思考模式融合带来了一个意外优势：一旦模型同时掌握“思考”与“非思考”模式，便会自然涌现**根据不完整思考直接作答**的能力，无需专门显式训练。

借助这一特性，只需在思考 token 数达到用户预算上限时手动截断，并插入停止思考指令：“考虑到用户的时间有限，我必须直接根据思考给出解决方案。\n`</think>`.\n\n”，模型即可基于已有推理直接生成最终回答，从而实现细粒度的思考预算控制。

**测试时间扩展（Test time scaling，TTS）**

这张图表展示了在不同基准测试（AIME'24, AIME'25, LiveCodeBench (v5), GPQA Diamond）上，两种模式（“思考模式”和“非思考模式”）下的模型性能（Pass@1）如何随“思考预算”（Thinking Budget，以K tokens为单位）的变化而变化。

<div align="center">
  <img src="./images/14-27-Qwen3-235B-A22B随thinking budget的性能表现.png" alt="Qwen3-235B-A22B随thinking budget的性能表现" width="800">
  <p><em>图 29. Qwen3-235B-A22B随thinking budget的性能表现</em></p>
</div>

**不同阶段的组成**

下图展示了 Qwen3-32B 模型在不同后训练阶段（Post-training）的性能变化：

<div align="center">
  <img src="./images/14-28-Qwen3-32B在不同阶段的性能.png" alt="Qwen3-32B在不同阶段的性能" width="800">
  <p><em>图 30. Qwen3-32B在不同阶段的性能</em></p>
</div>

> **实践提示**：以通用对话为目的的 RLHF 可能会使模型的数学 / STEM 推理能力略有下降。

## 5 总结与测试题

### 5.1 课程总结

本章围绕**可验证奖励的强化学习（RLVR）**展开，串联了核心动机、算法演进与三大前沿推理模型实践：

- **RLVR 范式**：在数学、代码等对错可自动判定的任务中，用客观规则验证替代昂贵且易被过优化的人类偏好，让算力直接驱动模型自我进化。
- **算法演进**：从 PPO 迈向无需价值网络的 GRPO（组内 z-score 优势），再到消除长度偏见与难度偏见的 Dr. GRPO，以及基于在线镜像下降的 Kimi k1.5 OMD。
- **前沿案例**：DeepSeek-R1 证明了纯 RL 涌现与多阶段后训练/蒸馏的价值，Kimi k1.5 凸显了难度过滤与长度奖励的重要性，而 Qwen 3 提出 **Thinking Mode Fusion**，在一个模型中融合“思考”与“非思考”两种模式：
  - **训练**：混合使用带 `<think>` 的数据与直接输出答案的数据。
  - **效果**：用户可通过 Prompt 灵活控制模型是否展开长推理。
  - **测试时计算（Test-time Compute）**：可在推理阶段通过截断 `<think>` 过程，动态权衡计算预算与任务性能。

### 5.2 测试题

1.运用到大模型中，为什么我们改进之前的强化学习算法？

## 参考资料

- [PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
- [37个PPO实现细节](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- [Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO](https://arxiv.org/abs/2005.12729)
- [alpacafarm 中关于 PPO 的实现](https://github.com/tatsu-lab/alpaca_farm/blob/30717ddae735365de756ee2085191b491a71788d/src/alpaca_farm/rl/ppo_trainer.py)
- [DeepSeekMath](https://arxiv.org/pdf/2402.03300)
- [Deepseek-R1](https://arxiv.org/abs/2501.12948)
- [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment/blob/main/nano_r1_script.py)
- [s1: Simple test-time scaling](https://arxiv.org/pdf/2501.19393)
- [LIMO: Less is More for Reasoning](https://arxiv.org/pdf/2502.03387)
- [LIMR](https://arxiv.org/abs/2502.11886)
- [Less is More: Improving LLM Alignment via Preference Data Selection](https://arxiv.org/abs/2502.14560)
- [SymPy](https://www.sympy.org/)

## 缩写速查表


| 缩写 | 英文全称 | 中文名 | 主要作用 |
|------|----------|--------|----------|
| **RL** | Reinforcement Learning | 强化学习 | 通过环境反馈的奖励信号优化策略，使模型逐步学会采取能够获得更高回报的行为。 |
| **RLHF** | Reinforcement Learning from Human Feedback | 基于人类反馈的强化学习 | 通过收集人类偏好数据训练奖励模型，再使用强化学习微调大模型，使模型输出更符合人类价值观和预期，是当前对齐技术的核心框架。 |
| **RLVR** | Reinforcement Learning from Verifiable Rewards | 基于可验证奖励的强化学习 | 利用可自动验证的客观信号（如数学题答案正确性、代码执行结果）作为奖励，无需人工标注，有效提升模型在推理、数学等领域的准确性。 |
| **LLM** | Large Language Model | 大语言模型 | 以海量文本训练、能够理解和生成自然语言的模型，也是本章强化学习训练的主要对象。 |
| **LM** | Language Model | 语言模型 | 根据上下文对下一个 token 建模并生成序列的模型；本章中的 Policy LM 是正在被优化的策略模型。 |
| **CoT** | Chain of Thought | 思维链 | 让模型显式生成中间推理步骤，有助于提升复杂数学、代码和逻辑任务的推理能力。 |
| **SFT** | Supervised Fine-Tuning | 监督微调 | 使用带有目标答案或示范推理过程的数据对预训练模型进行有监督训练，常用于 RL 之前的冷启动。 |
| **DPO** | Direct Preference Optimization | 直接偏好优化 | 绕过显式奖励模型和在线强化学习，直接利用偏好数据优化策略的对齐方法。 |
| **RM** | Reward Model | 奖励模型 | 根据任务目标或人类偏好为模型输出打分，为策略优化提供奖励信号。 |
| **VM** | Value Model | 价值模型 | 估计给定状态未来能够获得的回报，在 PPO 中用于计算优势函数。 |
| **PPO** | Proximal Policy Optimization | 近端策略优化 | 通过裁剪概率比率限制参数更新幅度，兼顾训练稳定性和样本效率，是 RLHF 最常用的底层算法之一。 |
| **TRPO** | Trust Region Policy Optimization | 信任域策略优化 | 通过约束策略更新的 KL 散度，确保每次更新处于“信任域”内；它是 PPO 的前身，理论上更稳定但计算开销较大。 |
| **GRPO** | Group Relative Policy Optimization | 组相对策略优化 | DeepSeek 提出的 PPO 改进方法，无需单独的价值网络，在组内通过相对奖励标准化来降低方差，减少显存占用并加速大模型训练。 |
| **GAE** | Generalized Advantage Estimation | 广义优势估计 | 使用多个时间步的时序差分误差估计优势函数，在偏差和方差之间取得平衡，降低策略梯度的方差。 |
| **TD** | Temporal Difference | 时序差分 | 根据即时奖励和下一状态的价值估计更新当前价值，是 GAE 和许多价值函数方法的基础。 |
| **KL** | Kullback–Leibler Divergence | KL 散度 / 相对熵 | 衡量两个概率分布的差异，在 PPO 和 RLHF 中常用于约束策略不要偏离参考模型太远。 |
| **MSE** | Mean Squared Error | 均方误差 | 衡量预测值与目标值之间平方误差的损失函数，本章用于训练价值模型。 |
| **PRM** | Process Reward Model | 过程奖励模型 | 对中间推理步骤而非只有最终答案进行评分，为模型提供更细粒度的过程监督。 |
| **MCTS** | Monte Carlo Tree Search | 蒙特卡洛树搜索 | 通过反复模拟和扩展候选路径搜索解空间，曾被探索用于增强推理模型的测试时计算。 |
| **RFT** | Rejection Sampling Fine-Tuning | 拒绝采样微调 | 从模型采样多条候选回答并过滤保留正确答案，再对其进行监督微调（SFT）。 |
| **PS** | Process Supervision | 过程监督 | 对解题过程或中间步骤提供监督信号，而不只评价最终答案。 |
| **OS** | Outcome Supervision | 结果监督 | 仅根据最终答案的正确性给出奖励信号（与过程监督 PS 相对）。 |
| **TTS** | Test-Time Scaling | 测试时扩展 | 在推理阶段增加或调整计算预算（例如思考 token 数），以换取更高的任务性能。 |
| **GSM8K** | Grade School Math 8K | 小学数学应用题数据集 | 包含约 8.5K 道小学数学文字题，常用于评估模型的数学推理能力。 |
| **MATH** | MATH benchmark | 数学推理基准 | 覆盖高中竞赛数学等多种难度的数学题，用于评估更复杂的数学推理能力。 |
| **AIME** | American Invitational Mathematics Examination | 美国数学邀请赛 | 高难度数学竞赛评测，常用于衡量推理模型的数学能力。 |
| **GPQA** | Graduate-Level Google-Proof Q&A | 研究生水平问答基准 | 需要专业知识和深度推理的问答评测，题目设计为不易通过简单检索解决。 |

