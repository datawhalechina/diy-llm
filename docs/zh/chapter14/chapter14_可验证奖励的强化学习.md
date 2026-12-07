# 第 14 章 可验证奖励的强化学习

上一章讨论的 RLHF（Reinforcement Learning from Human Feedback）虽是指令对齐的关键，却受限于人工标注昂贵、噪声高与过优化（Goodhart's Law）。

本章转向 **OpenAI o1** 与 **DeepSeek-R1** 等推理模型背后的核心范式——**RLVR（Reinforcement Learning from Verifiable Rewards，基于可验证奖励的强化学习）**。

> **本章主线**：「当答案可自动验真时，强化学习如何突破人类标注瓶颈、激发长思维链推理？」沿着“**动机转向 → 算法轻量化与去偏 → 工业界推理模型落地**”推进：先阐明为何从 RLHF 转向可验证奖励（RLVR），再沿 PPO → GRPO → Dr. GRPO 剖析如何去掉价值网络并修正长度与难度偏差，最后串联 DeepSeek-R1、小样本蒸馏对比、Kimi k1.5 与 Qwen3 看清推理大模型的工程演进。

## 1 本章学习目标

- **动机转向**：理解 RLHF 的扩展瓶颈，以及 RLVR 如何用可自动验真的奖励替代人工偏好。
- **算法与实现**：掌握 PPO → GRPO → Dr. GRPO（及 Kimi k1.5 OMD）的推导、去偏机制与核心代码。
- **工业界落地**：解构 DeepSeek-R1、小样本 SFT/RL 对比、Kimi k1.5 与 Qwen3 的训练流水线与推理控制策略。

文中专业术语可随时查阅文末[缩写速查表](#缩写速查表)。

## 2 为什么需要 RLVR？

沿着主线第一环——**动机转向**，先厘清传统 RLHF 为何难以扩展到复杂推理，以及为何“可自动验真”能让算力直接驱动模型自我进化。

### 2.1 RLHF 的困境

传统 RLHF 依赖人类对输出做“A 比 B 好”的成对偏好标注，存在三项根本瓶颈：

- **奖励噪声高**：人类偏好主观不一致，易被表面修辞迷惑。
- **难以规模化**：高质量标注昂贵缓慢，难撑起大规模探索训练。
- **过优化（Over-optimization）**：策略学会“讨好”奖励模型，输出冗长、空洞甚至幻觉。

> **核心结论**：RLHF 优化的是代理目标（人类偏好），而非真实目标（任务正确性）。

### 2.2 成功案例的启示

AlphaGo/AlphaZero（棋局胜负 0/1）与 AlphaTensor/AlphaDev（矩阵分解或排序指令序列的正确性与步数）之所以能靠强化学习持续突破，在于拥有**完美的模拟器与可自动计算的真实奖励函数**，无需人类中介。

这意味着只要任务具备客观验真机制，就能以“大规模算力探索 + 自动判分”替代昂贵人工标注，在语言模型的推理领域复现自我进化闭环。

### 2.3 RLVR 的定位

RLVR 聚焦于**输出可由程序自动判分**的窄域任务——如数学推理（符号等价或标准答案校验，如 GSM8K、MATH）、代码生成（通过全部单元测试）与形式化证明（逻辑验证器检查）。其最基础的二值结果奖励为：

$$
R(z) =
\begin{cases}
1 & \text{若 } z \text{ 正确} \\
0 & \text{否则}
\end{cases}
$$

也可进一步细化为步骤级过程奖励。

> **核心结论（RLVR 的本质）**：在对错可自动判定的任务中绕过人类偏好，直接用形式化验证机制提供高信噪比、可扩展的奖励信号。

**传统 RLHF vs RLVR（可验证奖励强化学习）对比**

| 对比维度 | 传统 RLHF | RLVR（可验证奖励） |
| --- | --- | --- |
| **奖励来源** | 人类偏好标注 + 神经奖励模型（RM） | 程序化自动验证（单测、符号求解、规则校验） |
| **过拟合风险** | 高（易出现奖励黑客、冗长讨好与幻觉） | 极低（规则客观，仅需防范盲猜等边缘作弊） |
| **适用任务** | 通用开放域任务（对话、写作、安全对齐） | 答案客观可验真的任务（数学、编程、证明） |
| **成本与扩展性** | 标注昂贵缓慢，难以随算力扩展 | 自动计算、边际成本低，可大规模扩展 |
| **优化目标** | 代理目标（“让人觉得好”） | 真实目标（“在形式意义上正确”） |

## 3 算法演进：从 PPO 到 GRPO

有了高信噪比的可验证奖励，进入主线第二环——**算法轻量化与去偏**：从经典 PPO 出发，定位它在大模型上的显存与工程瓶颈，再沿 GRPO 到 Dr. GRPO 剖析如何去掉价值网络并修正梯度偏差。

### 3.1 PPO

**策略优化演进脉络：Policy Gradient → TRPO → PPO**

给定参数化策略 $\pi_\theta(a \mid s)$，强化学习的目标是最大化期望回报：

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[R(\tau)\right]
$$

其中轨迹 $\tau = (s_1, a_1, \dots, s_T, a_T, s_{T+1})$，折扣总回报 $R(\tau) = \sum_{t=1}^T \gamma^{t-1} r_t$。

- **Policy Gradient（REINFORCE）**：利用似然比技巧，先写出轨迹层面的策略梯度：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[R(\tau) \nabla_\theta \log \pi_\theta(\tau)\right]
$$

轨迹概率分解为 $\pi_\theta(\tau) = p(s_1) \prod_{t=1}^T \pi_\theta(a_t \mid s_t) p(s_{t+1} \mid s_t, a_t)$。

环境转移与 $\theta$ 无关，取对数求导后仅剩策略项 $\sum_{t=1}^T \nabla_\theta \log \pi_\theta(a_t \mid s_t)$；再由因果性（第 $t$ 步动作不影响此前奖励）化简得：

$$
\begin{aligned}
\nabla_\theta J(\theta)
&= \mathbb{E}_{\tau \sim \pi_\theta}\!\left[R(\tau)\sum_{t=1}^T \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right] \\
&= \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_{t=1}^T \gamma^{t-1} G_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]
\end{aligned}
$$

其中 $G_t = \sum_{k=t}^T \gamma^{k-t} r_k$ 为未来折扣回报（reward-to-go）。整条轨迹共享最终信号导致**方差极高**，且缺少步长限制，单次更新过大易引发策略崩塌。

- **TRPO**：引入显式 KL 散度硬约束，限制每次更新的新旧策略偏差，从而在理论上保证单调改进：

$$
\max_\theta \quad \mathbb{E}_{s,a \sim \pi_{\theta_{\text{old}}}}\!\left[\frac{\pi_\theta(a \mid s)}{\pi_{\theta_{\text{old}}}(a \mid s)} A^{\pi_{\theta_{\text{old}}}}(s,a)\right]
\quad \text{s.t.} \quad
\mathbb{E}_s\!\left[D_{\text{KL}}\!\left(\pi_{\theta_{\text{old}}}(\cdot \mid s) \,\|\, \pi_\theta(\cdot \mid s)\right)\right] \le \delta
$$

但其求解依赖共轭梯度与二阶近似，计算和显存开销过大，难以扩展至大语言模型。

- **PPO**：定义新旧策略概率比 $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$，用裁剪代理目标近似 TRPO 的小步更新（工程中梯度下降最小化其相反数 $-\mathcal{L}^{\text{CLIP}}(\theta)$）：

$$
\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t\!\left[\min\!\Big(r_t(\theta)\hat{A}_t,\ \text{clip}\big(r_t(\theta), 1-\epsilon, 1+\epsilon\big)\hat{A}_t\Big)\right]
$$

裁剪配合外层 $\min$ 起到“只拦激进更新、不拦纠偏更新”的作用（$\epsilon$ 常取 $0.1\sim 0.2$）：

- 当 $\hat{A}_t > 0$（好动作）时，若 $r_t > 1+\epsilon$ 则被截断，防止单步过度推高概率；但若 $r_t < 1-\epsilon$，未裁剪项更小，梯度仍会将其拉回。
- 当 $\hat{A}_t < 0$（坏动作）时，若 $r_t < 1-\epsilon$ 则被截断，防止惩罚过猛；反之则保留梯度继续抑制。

**三者演进对比**

| 方法 | 核心思想 | 更新步长约束 | 实现难度 | LLM 适用性 |
| --- | --- | --- | --- | --- |
| **Policy Gradient** | 直接梯度上升 | 否 | 简单 | 差（高方差、易崩塌） |
| **TRPO** | KL 散度硬约束 | 是（硬约束） | 极高 | 差（二阶计算开销大） |
| **PPO** | 概率比裁剪近似 | 是（软约束） | 中等 | 好（RLHF 主流基线） |

**PPO 在 LLM 中的完整训练闭环**

<div align="center">
  <img src="./images/14-0-ppo-flowchart.png" alt="ppo算法流程图" width="800">
  <p><em>图 1. ppo算法流程图</em></p>
</div>

图 1 展示的在线训练闭环包含三个核心环节：

- **① 采样与打分**：旧策略 $\pi_{\theta_{\text{old}}}^{\text{RL}}$ 按查询 $x$ 自回归生成回复 $y$（状态 $s_t=(x, y_{<t})$，动作 $a_t=y_t$）；奖励模型打分 $r(x,y)$，冻结的 **SFT 参考模型 $\pi^{\text{SFT}}$** 计算逐 token KL 惩罚并与之叠加形成每步奖励 $r(s_t, a_t)$；价值模型 $V_\phi(s_t)$ 估计当前状态未来回报。
- **② 优势估计与缓存**：由时序差分误差 $\delta_t = r(s_t, a_t) + \gamma V(s_{t+1}) - V(s_t)$ 计算广义优势估计（GAE）$\hat{A}(s_t, a_t) = \sum_{l}(\gamma\lambda)^l \delta_{t+l}$ 与回报目标 $\hat{R}_t = \hat{A}(s_t, a_t) + V(s_t)$，连同旧概率存入 Experience Buffer。
- **③ 联合更新**：从 Buffer 采样 mini-batch，同时最小化三项损失——策略裁剪损失 $-\mathcal{L}^{\text{CLIP}}(\theta)$（决定优化方向）、预训练数据 $x'$ 上的 LM Loss（防止语言能力遗忘）和价值回归 MSE Loss（校准 $V_\phi$），更新后替换 $\pi_{\theta_{\text{old}}}^{\text{RL}}$ 进入下一轮采样。

**理论简洁与工程陷阱**

OpenAI 的 [PPO 文档](https://spinningup.openai.com/en/latest/algorithms/ppo.html) 伪代码看似简明（图 2），但工程落地布满调参陷阱。

经典博客 [37 个 PPO 实现细节](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)（图 3）系统展示了各类细微变体对基准得分的显著影响。

论文 [Implementation Matters in Deep Policy Gradients](https://arxiv.org/abs/2005.12729) 同样证实：奖励归一化、价值裁剪、优势白化等工程细节往往直接决定最终表现。

<div align="center">
  <img src="./images/14-1-ppo算法伪代码.png" alt="ppo算法伪代码" width="800">
  <p><em>图 2. ppo算法伪代码</em></p>
</div>

<div align="center">
  <img src="./images/14-2-ppo实现细节对性能的影响.png" alt="ppo实现细节对性能的影响" width="800">
  <p><em>图 3. PPO 实现细节对性能的影响</em></p>
</div>

**核心代码拆解（参考 [alpaca_farm PPO 实现](https://github.com/tatsu-lab/alpaca_farm/blob/30717ddae735365de756ee2085191b491a71788d/src/alpaca_farm/rl/ppo_trainer.py)）**

下面拆解典型 on-policy LLM 训练循环的四个关键函数：奖励塑形、GAE 优势估计、轨迹采样与双裁剪损失计算。

**1. 奖励塑形（`_shape_reward`）**

将稀疏的任务奖励（仅加在回复最后一个有效 token）与密集的逐 token KL 惩罚组合为每步奖励：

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

> **实现注记**：此处用 `clamp(logp - ref_logp, min=0)` 截断负值，可避免单 token 出现“负惩罚（变相鼓励偏离）”，但引入了显著的正向偏差——当策略接近参考模型时，其期望退化为一阶全变差距离 $\mathrm{TV}(\pi_\theta, \pi_{\text{ref}}) = O(\sqrt{D_{\text{KL}}})$ 而非二阶 $D_{\text{KL}}$，在典型小 KL 区间可高估真实 KL 数倍乃至一个数量级；后文 GRPO 将改用既非负又无偏的 Schulman $k_3$ 估计器。

**2. 广义优势估计（`_estimate_advantage`）**

从序列末尾反向递推累加折扣 TD 误差得到每 token 优势，再做白化（减均值除标准差）降低方差：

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

**3. 轨迹采样（`rollout`）**

`rollout` 串联采样、双前向对数概率计算与奖励塑形，并在汇总整批轨迹后统一执行 GAE（使优势白化的均值与方差估计更稳定；若策略与奖励模型词表不同，中间还需解码并重新 tokenize）：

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

**4. 双裁剪损失（`compute_loss`）**

对 Critic 价值预测与 Actor 策略概率比同时施加裁剪（因最小化 $-\mathcal{L}^{\text{CLIP}}$，公式中的 $\min$ 转为 `torch.maximum`）：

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

**健康训练曲线判读**

<div align="center">
  <img src="./images/14-3-ppo训练过程曲线.png" alt="ppo训练过程曲线" width="800">
  <p><em>图 4. ppo训练过程曲线</em></p>
</div>

- **`objective/kl_sum_seq`（左图）**：每条回复逐 token KL 散度之和的均值，温和上升后趋稳，说明策略受控偏离初始模型。（**图注勘误**：左上角原标题“Increasing overall rewards”有误；塑形总奖励在 AlpacaFarm 中另记为 `objective/shaped_rewards`，数值约等于中、右图之和 2–3，而非左图的 15–50。）
- **`Incl. reward model`（中图）**：不含 KL 惩罚的原始任务奖励稳步上升，反映回答质量持续改善。
- **`Negative KL rewards`（右图）**：即 $-\beta \cdot \text{KL}$ 惩罚项，平稳缓降表明探索未失控，体现近端约束效果。

> **核心结论**：健康的 PPO 训练应在奖励稳步提升的同时，借 KL 惩罚把策略偏离控制在可控区间内。

### 3.2 为什么需要新的 RL 算法？

既然 PPO 已很成熟、DPO 又无需在线采样，为何 RLVR 推理训练仍要另寻出路？

- **PPO 的显存与长序列痛点**：大模型 PPO 通常需同时驻留策略、参考、奖励与价值四个模型；独立**价值网络** $V_\phi$ 与策略同规模（常由 RM 或 SFT 模型初始化），维护全套权重、梯度与优化器状态令显存开销近似翻倍。更棘手的是，长思维链场景下奖励仅出现在数千 token 的末尾，价值网络极难准确估计中间推理步的价值，调参门槛极高。
- **DPO 的形式与离线局限**：DPO 依赖**成对偏好数据**（A 优于 B），无法直接消费单条回复的 0/1 标量可验证奖励；且其本质为**离线优化**，缺乏持续在线采样与自我探索能力（若强行扩展为在线迭代，又会失去离线方法的简洁优势）。

因此，RLVR 亟需一种**保留 PPO 在线裁剪稳定性、同时彻底卸下价值网络包袱**的轻量级算法——这正是 GRPO 的出发点。

### 3.3 GRPO：去掉价值函数的 PPO

**GRPO（Group Relative Policy Optimization）** 最早提出于 [DeepSeekMath](https://arxiv.org/pdf/2402.03300)，并在 [DeepSeek-R1](https://arxiv.org/abs/2501.12948) 中大放异彩。其核心突破是**彻底移除价值模型与 GAE**，改用同一问题下多条采样回复的**组内 z-score** 直接估计相对优势（图 5）：

<div align="center">
  <img src="./images/14-4-ppo与grpo的对比.png" alt="PPO与GRPO的对比" width="800">
  <p><em>图 5. PPO与GRPO的对比</em></p>
</div>

> **核心公式**：GRPO = PPO − Value Model + Group Z-Score Advantage。

**目标函数、KL 估计器与组内优势**

$$
\begin{aligned}
\mathcal{J}_{\text{GRPO}}(\theta)
&= \mathbb{E}_{q \sim P(Q),\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(O \mid q)} \Bigg[
\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \Bigg(
\min\!\left(
\frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})} \hat{A}_{i,t},\ 
\text{clip}\!\left(\frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}, 1-\epsilon, 1+\epsilon\right) \hat{A}_{i,t}
\right) \\
&\qquad - \beta \mathbb{D}_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right)
\Bigg) \Bigg]
\end{aligned}
$$

其裁剪结构与 3.1 节 PPO 一致，核心创新体现在以下两项设计：

1. **逐 token 无偏非负 KL 惩罚（Schulman $k_3$ 估计器）**：直接并入目标函数而非混入奖励塑形，无需对整个词表求和，仅凭采样 token 的概率比 $r = \pi_{\text{ref}} / \pi_\theta$ 即可高效计算：

$$
\mathbb{D}_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right)
= \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}
- \log \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1
$$

由 $r - \log r - 1 \ge 0$ 保证逐点非负；同时在 $o_{i,t} \sim \pi_\theta$ 下取期望满足 $\mathbb{E}[r] = 1$，故期望严格等于 $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$（无偏估计）。

2. **组内 z-score 相对优势**：对每个问题 $q$ 从旧策略 $\pi_{\theta_{\text{old}}}$ 采样 $G$ 条回复 $\{o_1,\dots,o_G\}$ 并打分 $r_i = R(q, o_i)$；在**结果监督（OS）**下整条回复所有 token 共享同一组内标准化优势：

$$
\hat{A}_{i,t} = \hat{A}_i = \frac{r_i - \text{mean}(\{r_1, r_2, \dots, r_G\})}{\text{std}(\{r_1, r_2, \dots, r_G\})}
$$

若采用**过程监督（PS）**，则对中间推理步骤分别打分并做组内标准化，再将后续步骤的标准化奖励累加作为当前 token 的 $\hat{A}_{i,t}$。

该设计免除了价值网络与 GAE，自动消除不同题目的奖励尺度差异：优于均值的回复获正优势（被放大），劣于均值的获负优势（被抑制）。若组内全对或全错，所有优势退化为 0、不产生有效梯度（对应下方代码监控的 `zero_advantages_ratio`）——这正是后文 Kimi k1.5 与 Qwen3 强调**难度过滤**的算法根源。

**极简代码解读（基于 [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment/blob/main/nano_r1_script.py)）**

> **实现说明**：① 下方 `compute_pg_loss` 对应单步严格 on-policy 特例（$\mu = 1$ 且 $\pi_\theta = \pi_{\theta_{\text{old}}}$），此时重要性采样比恒为 $1$；若同一批 rollout 执行多步内循环更新（$\mu > 1$），则需缓存 `old_logps` 并显式加入 PPO 裁剪。② 该代码按 batch 有效回复 token 总数 `total_response_len` 归一化（token 级平均），而非原始 GRPO 公式中的逐序列 $\frac{1}{|o_i|}$ 平均（该差异与下节长度偏差直接相关）。

**1. 策略梯度与 KL 损失（`compute_pg_loss`）**

右移对齐 `labels_mask` 后，用 Schulman $k_3$ 公式计算逐 token KL 惩罚并与策略梯度损失合并归一化：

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
    labels_mask = labels_mask[..., 1:].to(logps.dtype)  # 将 labels_mask 也右移一位，与 logps 对齐，只保留 response token 的 mask，输出形状是 [batch_size, seq_len-1]
    
    # 直接计算 KL 需对整个词表求和，开销极大；此处采用 Schulman k3 无偏非负估计量（基于 -log 的 Bregman 散度），仅需采样 token 的 logps 与 ref_logps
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

**2. 组内优势构造（`create_training_episodes`）**

对每题的 $G$ 条回复调用可验证奖励函数打分，做组内 z-score（分母加 `1e-4` 防全对或全错时除零），再广播到每个回复 token：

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

**GRPO 实验效果**

<div align="center">
  <img src="./images/14-5-grpo与其他训练方法在两个数学推理基准测试上的模型性能对比.png" alt="GRPO与其他训练方法在两个数学推理基准测试上的模型性能对比" width="800">
  <p><em>图 6. GRPO与其他训练方法在两个数学推理基准测试上的模型性能对比</em></p>
</div>

在 GSM8K（小学数学）与 MATH（高中竞赛数学）上对比四种方法可见：

- **显著超越拒绝采样微调**：无论仅用结果监督（GRPO+OS，橙线）还是引入步骤监督（GRPO+PS，蓝线），均明显高于从固定 SFT 模型筛正样本微调的 RFT（紫线）与实时策略采样的 Online RFT（绿线）。
- **过程监督锦上添花**：GRPO+PS 多数步数略高于 GRPO+OS，但单靠低成本的结果监督已获得绝大部分增益。
- **训练更平滑稳定**：相较剧烈波动的 RFT 曲线，GRPO 在两项基准上均展现出更稳健的收敛趋势。

### 3.4 GRPO 的偏差与 Dr. GRPO 修正

GRPO 虽轻量化有效，但 Dr. GRPO 论文指出其目标函数中的两项归一化破坏了无偏策略梯度，分别引入**问题难度偏差**与**响应长度偏差**（图 7）：

<div align="center">
  <img src="./images/14-6-Dr-GRPO与标准的GRPO的数学公式与性能对比.png" alt="Dr.GRPO与标准的GRPO的数学公式与性能对比" width="800">
  <p><em>图 7. Dr.GRPO与标准的GRPO的数学公式与性能对比</em></p>
</div>

- **问题难度偏差（$1/\text{std}$）**：仅减去组内均值 $R(q, o_i) - \text{mean}(\cdot)$ 仍保持无偏策略梯度（仅差常数因子 $\frac{G-1}{G}$），但再除以依赖样本的标准差后引入偏差。对 0/1 奖励，成功率为 $p$ 时标准差约 $\sqrt{p(1-p)}$，导致极易（$p \to 1$）或极难（$p \to 0$）题目因分母极小反而获得过大梯度权重。
- **响应长度偏差（$1/|o_i|$）**：逐序列平均使每个 token 的优势按如下比例缩放：

$$
\dots \times \frac{\hat{A}_{i,t}}{|o_i|} \dots
$$

答对（$\hat{A}_{i,t} > 0$）时短回复获得更大正向梯度（偏好简洁），答错（$\hat{A}_{i,t} < 0$）时长回复的负梯度反而被拉长稀释，从而诱导“**越错越长**”。

Dr. GRPO 直接移除 $\frac{1}{|o_i|}$ 与 $\frac{1}{\text{std}}$（且原论文在规则型 RLVR 实验中进一步将 KL 系数设为 $\beta = 0$、省去参考模型），得到无偏改进目标（其中 $r_{i,t}(\theta)$ 为新旧策略概率比）：

$$
\mathcal{J}_{\text{Dr.GRPO}}(\theta)
= \mathbb{E}_{q,\, \{o_i\}_{i=1}^G}\!\left[
\frac{1}{G} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|}
\min\!\Big(r_{i,t}(\theta)\hat{A}_{i,t},\ \text{clip}\big(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon\big)\hat{A}_{i,t}\Big)
\right]
$$

此时仅保留去均值优势 $\hat{A}_{i,t} = R(q, o_i) - \text{mean}(\{R(q, o_1), \dots, R(q, o_G)\})$；工程中常除以固定常数最大生成长度 $L_{\max}$ 来稳定梯度尺度而不引入长度偏差。

如图 7 右图所示，该无偏修正有效遏制了错误回复的无效拉长，在相同甚至更高奖励下显著提升 token 效率。

**GRPO 两大偏差与 Dr. GRPO 修正对照表**

| 偏差类型 | GRPO 原始归一化项 | 成因与负面影响 | Dr. GRPO 修正方式 |
| --- | --- | --- | --- |
| **问题难度偏差** | 优势项 $\frac{1}{\text{std}(\{R(q, o_1), \dots, R(q, o_G)\})}$ | 0/1 奖励标准差约 $\sqrt{p(1-p)}$，极易/极难题目权重过大且梯度有偏 | 移除标准差归一化，保留无偏去均值优势 $R(q, o_i) - \text{mean}(\cdot)$ |
| **响应长度偏差** | 目标函数逐序列平均项 $\frac{1}{\lvert o_i \rvert}$ | 正优势偏短、负优势下回复越长惩罚越轻，诱导“越错越长” | 移除 $\frac{1}{\lvert o_i \rvert}$ 归一化，消除长错答惩罚衰减，提升 token 效率 |

## 4 案例研究

算法轻量化与去偏完成后，进入主线第三环——**工业界推理模型落地**：串联 DeepSeek-R1、小样本 SFT/RL 对比、Kimi k1.5 与 Qwen3，观察 RLVR 如何转化为可控的长思维链推理能力。

### 4.1 DeepSeek-R1

[DeepSeek-R1](https://arxiv.org/abs/2501.12948) 凭借三项突破引发广泛关注（图 8）：推理能力媲美 OpenAI o1-1217；开源极简 RLVR 配方，打破对 PRM 与 MCTS 的路径依赖；系统揭示了纯 RL 涌现与大模型蒸馏规律。

<div align="center">
  <img src="./images/14-7-DeepSeek-R1引起广泛的关注.png" alt="DeepSeek-R1引起广泛的关注" width="800">
  <p><em>图 8. DeepSeek-R1引起广泛的关注</em></p>
</div>

DeepSeek-R1 沿用 DeepSeekMath 验证有效的 GRPO 框架（图 9，详见 3.3 节），并将纯强化学习推进至大规模复杂推理场景。

<div align="center">
  <img src="./images/14-8-GRPO和其他算法的对比.png" alt="GRPO和其他算法的对比" width="800">
  <p><em>图 9. GRPO和其他算法的对比</em></p>
</div>

**DeepSeek-R1-Zero：纯 RL 与“Aha Moment”**

团队先在基座 `DeepSeek-V3-Base` 上直接运行 GRPO（零 SFT 冷启动），奖励仅含规则型**准确性奖励**与**格式奖励**（要求用 `<think>` 与 `</think>` 包裹思考过程、`<answer>` 与 `</answer>` 输出最终答案）。

完全绕开神经奖励模型与人工步骤干预，既杜绝了奖励黑客，也给策略留出自由探索长推理路径的空间。

<div align="center">
  <img src="./images/14-9-Deepseek-R1-Zero和OpenAI-o1在相关推理基准上的性能对比.png" alt="Deepseek-R1-Zero和OpenAI-o1在相关推理基准上的性能对比" width="800">
  <p><em>图 10. Deepseek-R1-Zero和OpenAI-o1在相关推理基准上的性能对比</em></p>
</div>

如图 10 所示，DeepSeek-R1-Zero 在数学与推理基准上追平或超越 o1-mini、逼近 o1-0912，仅在代码竞赛（LiveCodeBench、CodeForces）上弱于 o1。训练中，模型平均思考长度自然增长（图 11），并在中期涌现自我回溯与纠错策略（**Aha Moment**，如频繁出现“等等”重新验算，图 12）。

<div align="center">
  <img src="./images/14-10-DeepSeek-R1-Zero在训练期间的AIME准确率和在训练集上的平均响应长度.png" alt="DeepSeek-R1-Zero在训练期间的AIME准确率和在训练集上的平均响应长度" width="800">
  <p><em>图 11. DeepSeek-R1-Zero在训练期间的AIME准确率和在训练集上的平均响应长度</em></p>
</div>

<div align="center">
  <img src="./images/14-11-aha-moment的发现.png" alt="aha moment的发现" width="800">
  <p><em>图 12. aha moment的发现</em></p>
</div>

**理性审视“Aha Moment”**：Dr. GRPO 指出，原版 GRPO 的 $\frac{1}{|o_i|}$ 偏差会推高错误回复的长度增长（图 13，见 3.4 节）；且基座 `DeepSeek-V3-Base` 在预训练后已具备部分自我反思模式（图 14），说明 RLVR 更多是在**放大与稳定**基座原有潜能，而非凭空创造推理能力。

<div align="center">
  <img src="./images/14-6-Dr-GRPO与标准的GRPO的数学公式与性能对比.png" alt="Dr.GRPO与标准的GRPO的数学公式与性能对比" width="800">
  <p><em>图 13. Dr.GRPO与标准的GRPO的数学公式与性能对比</em></p>
</div>

<div align="center">
  <img src="./images/14-12-DeepSeek-V3-Base早已展现出aha-moment现象案例.png" alt="DeepSeek-V3-Base早已展现出aha-moment现象案例" width="800">
  <p><em>图 14. DeepSeek-V3-Base早已展现出aha-moment现象案例</em></p>
</div>

**DeepSeek-R1：四阶段完整训练流水线**

由于基座经多语预训练且未经格式对齐，DeepSeek-R1-Zero 存在可读性差与中英混杂短板。为此，团队借助 R1-Zero 辅助构建冷启动数据，再按**四阶段流水线**训练出 DeepSeek-R1（图 15）：

<div align="center">
  <img src="./images/14-13-Deepseek-R1开发流程.png" alt="Deepseek-R1开发流程" width="800">
  <p><em>图 15. Deepseek-R1开发流程</em></p>
</div>

- **冷启动数据构造**：用 R1-Zero 高温采样（`temperature = 1.0`）推理轨迹，经 [SymPy](https://www.sympy.org/) 数学等价性校验与防重复/防混语过滤，再结合 DeepSeek-V3 与人工精炼统一语言，并用图 16（Listing 1）提示补充人类可读解题摘要。

<div align="center">
  <img src="./images/14-14-产生人类可读回答的提示.png" alt="产生人类可读回答的提示" width="800">
  <p><em>图 16. 产生人类可读回答的提示</em></p>
</div>

- **阶段 1（冷启动 SFT → Dev-1）**：用数千条高质量长 CoT 微调 `DeepSeek-V3-Base`，确立清晰可读的推理起点。
- **阶段 2（面向推理的 RL → Dev-2）**：在 Dev-1 上运行 GRPO，除准确性与格式奖励外新增**语言一致性奖励**，消除多语混杂。
- **阶段 3（拒绝采样与 800k SFT → Dev-3）**：从 Dev-2 拒绝采样 **600k 推理数据**，合并复用 DeepSeek-V3 管线收集的 **200k 非推理数据**（写作、问答、翻译与软件工程等；按需附带 CoT，对“hello”等简单查询不加思考），重新微调 `DeepSeek-V3-Base`。
- **阶段 4（全场景 RL → DeepSeek-R1）**：在 Dev-3 上融合规则型可验证奖励（推理）与偏好奖励模型（通用 helpfulness 与 safety），在强推理与通用对齐间取得平衡（图 17）。

<div align="center">
  <img src="./images/14-15-DeepSeek-R1和其他模型的比较.png" alt="DeepSeek-R1和其他模型的比较" width="800">
  <p><em>图 17. DeepSeek-R1和其他模型的比较</em></p>
</div>

**蒸馏与小样本路线对比**

- **大规模蒸馏（纯 SFT 赋能小模型）**：直接用上述 800k 数据微调 **Qwen2.5（1.5B–32B）** 与 **Llama-3（8B / 70B）**（未额外做 RL），即可将 R1 推理能力迁移至小模型——如 `DeepSeek-R1-Distill-Qwen-32B` 在 AIME 2024 达 72.6、MATH-500 达 94.3，大幅超越 GPT-4o 与 Claude-3.5-Sonnet（图 18）。论文对比实验还揭示了一个关键规律：**对 32B 级小模型，直接从强推理教师蒸馏远比在其自身从零跑大规模 RL 更高效、上限更高**；但若要突破现有智能边界，仍离不开超大基座上的 RLVR 探索。

<div align="center">
  <img src="./images/14-16-Deepseek-R1蒸馏模型和其他模型的比较.png" alt="Deepseek-R1蒸馏模型和其他模型的比较" width="800">
  <p><em>图 18. Deepseek-R1蒸馏模型和其他模型的比较</em></p>
</div>

- **小样本 SFT（s1 / LIMO）**：[s1](https://arxiv.org/pdf/2501.19393) 用 1,000 条长 CoT 微调 `Qwen2.5-32B-Instruct`，并在推理期通过 **Budget Forcing**（插入“Wait”延长思考或按上限截断）调控计算（图 19）；[LIMO](https://arxiv.org/pdf/2502.03387) 仅用 817 条精选样本也在同一 32B 基座上大幅提分（图 20）。但两者强依赖强基座，在 7B/3B 模型上收益明显减弱。

<div align="center">
  <img src="./images/14-17-s1使用1k高质量样本提高数学推理能力.png" alt="s1使用1k高质量样本提高数学推理能力" width="800">
  <p><em>图 19. s1使用1k高质量样本提高数学推理能力</em></p>
</div>

<div align="center">
  <img src="./images/14-18-limo使用800高质量样本提高数学推理能力.png" alt="LIMO使用约800条高质量样本提高数学推理能力" width="800">
  <p><em>图 20. LIMO 使用约 800 条（精确为 817 条）高质量样本提高数学推理能力</em></p>
</div>

- **小样本 RLVR（LIMR）**：[LIMR](https://arxiv.org/abs/2502.11886) 在 `Qwen2.5-Math-7B` 上基于 PPO 仅筛选 **1,389 条**样本，即匹敌甚至超越 **8,523 条**全量训练；如图 21 所示，其在 7B 规模上取得 58.1 均分，远超 s1（38.0）与 LIMO（45.7）。（文献辨析：同期 [Less is More](https://arxiv.org/abs/2502.14560) 研究通用偏好筛选与离线 DPO，而非数学 RLVR。）

<div align="center">
  <img src="./images/14-19-limr与其他模型的性能比较.png" alt="limr与其他模型的性能比较" width="800">
  <p><em>图 21. limr与其他模型的性能比较</em></p>
</div>

**推理模型训练路线对比**

| 代表工作 | 训练范式 | 数据需求 | 核心优缺点 |
| --- | --- | --- | --- |
| **DeepSeek-R1-Zero** | Base + 纯 RL（GRPO + 规则奖励） | 仅需可验证推理题，无 SFT 冷启动 | 验证纯 RL 可涌现长思考与反思；但可读性差、语言混杂 |
| **DeepSeek-R1** | 冷启动 SFT + 多阶段 RL + 800k SFT | 数千冷启动 CoT + 800k SFT（600k 推理 + 200k 非推理） | 性能媲美 o1，兼顾可读性与通用能力，可蒸馏；开销与复杂度高 |
| **s1 / LIMO** | 强指令模型 + 小样本长 CoT SFT | 817–1,000 条精选长思维链 | 成本极低、实现简单；强依赖强基座（32B 佳，7B/3B 弱） |
| **LIMR** | Base + 小样本 RLVR（PPO + 筛选） | 仅筛选 1,389 条样本（匹敌 8,523 条全量） | 7B 规模依然高效；依赖高质量样本筛选机制 |

**不成功的尝试：PRM 与 MCTS**

- **过程奖励模型（PRM）**：开放推理难以界定通用步骤边界；中间步骤自动标注误差大而人工不可扩展；引入神经 RM 易触发奖励黑客并增加重训成本。
- **蒙特卡洛树搜索（MCTS）**：开放 token 空间呈指数膨胀（限制扩展又易局部最优），且极难迭代训练高精度细粒度价值模型；MCTS 可用于推理期搜索，难作训练期自博弈主框架。

### 4.2 Kimi k1.5

同期发布的 Kimi k1.5 在数学、代码与视觉推理上与 OpenAI o1 相当甚至领先（图 22），其工程配方由**提示集管理、Long-CoT SFT、在线镜像下降 RL 与长度奖励**组成，与 DeepSeek-R1 形成互补。

<div align="center">
  <img src="./images/14-20-Kimi-k1.5的长思维链结果.png" alt="Kimi-k1.5的长思维链结果" width="800">
  <p><em>图 22. Kimi-k1.5的长思维链结果</em></p>
</div>

**提示集管理与 Long-CoT SFT**

- **提示集三原则**：跨 STEM、编程与通用推理的**多样覆盖**；按模型自身能力自适应分级并剔除极简题的**均衡难度**；剔除选择题、判断题与难校验题，并做**无 CoT 盲猜过滤**（不思考在 $N=8$ 次内猜对即移除），严防假阳性验证与奖励黑客。
- **Long-CoT SFT 预热**：从精炼提示集中借提示工程主动构造少量经严格验证的长 CoT 轨迹（覆盖文本与图像）进行微调，为后续 RL 预热类人反思范式。

**Kimi RL：在线镜像下降（OMD）**

设问题为 $x$、标准答案为 $y^*$、思维链与最终回答为 $(z, y)$，可验证奖励 $r(x, y, y^*) \in \{0, 1\}$。与隐式奖励的 DPO 不同，Kimi k1.5 直接在第 $i$ 轮优化 KL 正则化期望奖励：

$$
\max_{\theta} \mathbb{E}_{(x,y^*) \sim \mathcal{D}} \left[
\mathbb{E}_{(y,z) \sim \pi_\theta} \left[ r(x, y, y^*) \right]
- \tau \text{KL}\big(\pi_\theta(x) \,\|\, \pi_{\theta_i}(x)\big)
\right]
$$

在策略分布空间中，该 KL 正则化目标存在唯一的闭式最优策略：

$$
\pi^*(y, z \mid x) = \frac{1}{Z} \pi_{\theta_i}(y, z \mid x) \exp\!\left(\frac{r(x, y, y^*)}{\tau}\right)
$$

其中配分函数 $Z = \sum_{y', z'} \pi_{\theta_i}(y', z' \mid x)\exp\!\left(\frac{r(x, y', y^*)}{\tau}\right)$。两边取对数即得最优性条件：

$$
r(x, y, y^*) - \tau \log Z = \tau \log \frac{\pi^*(y, z \mid x)}{\pi_{\theta_i}(y, z \mid x)}
$$

在线镜像下降（OMD）同样无需价值网络与概率比裁剪，而是直接从当前策略 $\pi_{\theta_i}$ 采样 $(y, z)$，最小化如下平方残差代理损失使 $\pi_\theta$ 逼近 $\pi^*$：

$$
L(\theta) = \mathbb{E}_{(x,y^*) \sim \mathcal{D}} \left[
\mathbb{E}_{(y,z) \sim \pi_{\theta_i}} \left[
\left( r(x, y, y^*) - \tau \log Z - \tau \log \frac{\pi_\theta(y, z \mid x)}{\pi_{\theta_i}(y, z \mid x)} \right)^2
\right] \right]
$$

工程中以 $k$ 条采样均分 $\bar{r}$ 近似不可直接求解的 $\tau \log Z$（充当去均值基线），沿负梯度方向 $-\frac{1}{2\tau}\nabla_\theta L(\theta)$ 更新，即得融合“去均值策略梯度 + 平方对数比约束”的更新量：

$$
\frac{1}{k} \sum_{j=1}^{k} \left(
\nabla_\theta \log \pi_\theta(y_j, z_j \mid x) \left( r(x, y_j, y^*) - \bar{r} \right)
- \frac{\tau}{2} \nabla_\theta \left( \log \frac{\pi_\theta(y_j, z_j \mid x)}{\pi_{\theta_i}(y_j, z_j \mid x)} \right)^2
\right)
$$

该更新量结构直观：第一项沿组内去均值优势 $(r - \bar{r})$ 提升正确轨迹概率，第二项用平滑的平方对数比惩罚牵制策略不偏离上一轮 $\pi_{\theta_i}$，无需硬裁剪即可稳定收敛。

**长度奖励控制“过度思考”**

为遏制响应无限拉长带来的算力开销，Kimi 在组内引入不对称长度奖励：

$$
\text{len\_reward}(i) = \begin{cases}
    \lambda & \text{If } r(x, y_i, y^*) = 1 \\
    \min(0, \lambda) & \text{If } r(x, y_i, y^*) = 0
\end{cases}, \quad \lambda = 0.5 - \frac{\text{len}(i) - \text{min\_len}}{\text{max\_len} - \text{min\_len}}
$$

答对时鼓励简洁（$\lambda \in [-0.5, 0.5]$）；答错时绝不给正向奖励并对过长错答额外扣分（若组内回复等长即 $\text{max\_len}=\text{min\_len}$，则置为 0）。该项按权重叠加到总奖励中，避免模型为省 token 而牺牲正确率。

**横向对比：PPO vs GRPO vs Dr. GRPO vs Kimi k1.5 OMD**

| 算法 | 价值网络与优势估计 | KL 正则形式 | 偏差修正与核心特点 |
| --- | --- | --- | --- |
| **PPO** | 需独立 Value Model + GAE | 融入每 token 塑形奖励 $-\beta \cdot \text{KL}$ + 概率比裁剪 | 通用成熟，但显存近似翻倍、工程调参复杂 |
| **GRPO** | 无价值网络；组内 z-score 优势 | 目标函数显式叠加逐 token Schulman $k_3$ KL 惩罚 | 轻量化契合 RLVR，但存在长度（$1/\lvert o_i \rvert$）与难度（$1/\text{std}$）偏差 |
| **Dr. GRPO** | 无价值网络；组内去均值优势（去 $1/\text{std}$） | 原论文 RLVR 配方设 $\beta = 0$ 省去 KL 项（如需约束亦可兼容 $k_3$） | 同时移除逐序列长度归一化 $1/\lvert o_i \rvert$，修正“越错越长”与极端难度过加权 |
| **Kimi k1.5 OMD** | 无价值网络；组内去均值基线（$r - \bar{r}$） | 平方对数比正则 $\frac{\tau}{2}\big(\log \frac{\pi_\theta}{\pi_{\theta_i}}\big)^2$ | 以在线镜像下降逼近闭式最优策略，配长度奖励抑过度思考 |

**采样、验证器与 Scaling 结果**

- **采样策略**：按难度标签由易到难推进，并以正比于 $1 - \text{success\_rate}$ 的概率优先采样未攻克难题。
- **验证器增强**：代码题基于标准解合成新测试用例；数学题用 800k 样本训练 CoT 奖励模型校验答案等价性。
- **实验验证**：Kimi k1.5 在推理与多模态基准上与 o1 持平或更优（图 23）；内部小尺寸 long-CoT 实验模型验证了准确率与响应长度随 RL 迭代同步攀升（图 24）；消融实验显示 OMD 在多项推理基准上持续领先离线迭代式的 ReST（图 25）。

<div align="center">
  <img src="./images/14-21-Kimi-k1.5与其他的方法的性能对比.png" alt="Kimi-k1.5与其他模型的性能对比" width="800">
  <p><em>图 23. Kimi-k1.5 与其他代表性推理及多模态模型的性能对比</em></p>
</div>

<div align="center">
  <img src="./images/14-22-Kimi-k1.5模型在不同基准测试上的训练准确率和长度的变化.png" alt="Kimi-k1.5模型在不同基准测试上的训练准确率和长度的变化" width="800">
  <p><em>图 24. Kimi-k1.5 模型在不同基准测试上的训练准确率和响应长度随迭代次数的变化</em></p>
</div>

<div align="center">
  <img src="./images/14-23-Kimi-k1.5和ReST用于策略梯度优化的比较.png" alt="Kimi-k1.5和ReST用于策略梯度优化的比较" width="800">
  <p><em>图 25. Kimi-k1.5和ReST用于策略梯度优化的比较</em></p>
</div>

### 4.3 Qwen3：思考模式融合

旗舰模型 `Qwen3-235B-A22B` 在九项主流基准上全面超越 OpenAI-o1 与 DeepSeek-R1，32B 稠密版 `Qwen3-32B` 也与 o1 相当（图 26）。

<div align="center">
  <img src="./images/14-24-Qwen3和其他模型的性能比较.png" alt="Qwen3和其他模型的性能比较" width="800">
  <p><em>图 26. Qwen3和其他模型的性能比较</em></p>
</div>

**四阶段旗舰后训练与强到弱蒸馏**

Qwen3 后训练围绕**思考控制**与**强到弱蒸馏**两大目标设计（图 27）：

- **旗舰四阶段**：依次经历 ① Long-CoT 冷启动 → ② 推理 RL → ③ 思考模式融合 → ④ 通用 RL。
- **轻量强到弱蒸馏（0.6B–30B）**：先用教师双模式输出做离线微调，再以学生自采样在线对齐教师 logits 分布，以极低算力复现双模式推理。

在推理 RL 阶段，Qwen3 延续难度过滤（剔除无 CoT 即可答对的简单题与验证集近似题）与人工质量筛查，仅用 **3,995 条**高质量样本运行 GRPO 即可获得显著推理提升。

<div align="center">
  <img src="./images/14-25-Qwen3系列模型的后训练管道.png" alt="Qwen3系列模型的后训练管道" width="800">
  <p><em>图 27. Qwen3系列模型的后训练管道</em></p>
</div>

**思考模式融合与预算早停**

专用推理模型常在简单问答上“过度思考”浪费延迟。Qwen3 借由**思考模式融合**将推理深度的控制权交还给用户：

- **统一双模式模板（图 28）**：混训带 `/think`（填充思维链）与 `/no_think`（保留空 `<think></think>` 块）标签的数据，让单模型按需切换是否展开长推理。

<div align="center">
  <img src="./images/14-26-思考模式融合阶段的SFT数据示例.png" alt="思考模式融合阶段的SFT数据示例" width="800">
  <p><em>图 28. 思考模式融合阶段的SFT数据示例</em></p>
</div>

- **预算早停与测试时扩展（TTS）**：掌握双模式后，模型自然涌现基于不完整思考直接作答的能力。当思考 token 触及预算上限时，手动截断并插入早停提示“考虑到用户的时间有限，我必须直接根据思考给出解决方案。\n`</think>`.\n\n”即可直接输出最终解。图 29 表明，随思考预算从 1K 增至 32K tokens，各项基准 Pass@1 平滑攀升。

<div align="center">
  <img src="./images/14-27-Qwen3-235B-A22B随thinking budget的性能表现.png" alt="Qwen3-235B-A22B随thinking budget的性能表现" width="800">
  <p><em>图 29. Qwen3-235B-A22B随thinking budget的性能表现</em></p>
</div>

**多阶段能力权衡（图 30）**

<div align="center">
  <img src="./images/14-28-Qwen3-32B在不同阶段的性能.png" alt="Qwen3-32B在不同阶段的性能" width="800">
  <p><em>图 30. Qwen3-32B在不同阶段的性能</em></p>
</div>

> **实践启示**：在 `Qwen3-32B` 上，Stage 3（思考模式融合）与 Stage 4（通用 RL）大幅拉升了通用对话、指令遵循与工具调用能力，但思考模式下的数学与代码指标略有回落（如 AIME'24 从 83.8 降至 81.4）。这也呼应了第 2 节的讨论：人类偏好对齐与纯可验证正确性之间存在一定张力，工程落地需按场景权衡配比。

## 5 总结与测试题

### 5.1 课程总结

回扣本章主线——当答案可自动验真时，强化学习按“**动机转向 → 算法轻量化与去偏 → 工业界落地**”重塑了大模型推理：

- **动机转向（RLHF → RLVR）**：用数学校验、代码单测等客观规则奖励替代昂贵易偏的人类偏好，让算力直接驱动任务正确性提升。
- **算法轻量化与去偏（PPO → GRPO → Dr. GRPO / OMD）**：GRPO 用组内 z-score 卸下价值网络包袱；Dr. GRPO 移除 $1/|o_i|$ 与 $1/\text{std}$ 修正“越错越长”与难度偏差；Kimi k1.5 用在线镜像下降与长度奖励兼顾稳定与 token 效率。
- **工业界落地**：从 DeepSeek-R1 的纯 RL 涌现、四阶段后训练与蒸馏，到小样本 SFT/RLVR（s1、LIMO、LIMR）的基座依赖对比，再到 Qwen3 将 `/think` 与空 `<think></think>` 的 `/no_think` 融合于单模型，实现预算可控的测试时扩展（TTS）。

### 5.2 测试题

1. 运用到大模型中，为什么我们要不断改进之前的强化学习算法（如从 PPO 演进到 GRPO 与 Dr. GRPO）？

## 参考资料

- [PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
- [37个PPO实现细节](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- [Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO](https://arxiv.org/abs/2005.12729)
- [alpacafarm 中关于 PPO 的实现](https://github.com/tatsu-lab/alpaca_farm/blob/30717ddae735365de756ee2085191b491a71788d/src/alpaca_farm/rl/ppo_trainer.py)
- [DeepSeekMath](https://arxiv.org/pdf/2402.03300)
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment/blob/main/nano_r1_script.py)
- [s1: Simple test-time scaling](https://arxiv.org/pdf/2501.19393)
- [LIMO: Less is More for Reasoning](https://arxiv.org/pdf/2502.03387)
- [LIMR](https://arxiv.org/abs/2502.11886)
- [Less is More: Improving LLM Alignment via Preference Data Selection](https://arxiv.org/abs/2502.14560)
- [SymPy](https://www.sympy.org/)

## 缩写速查表

| 缩写 | 英文全称 | 中文名 | 主要作用 |
| --- | --- | --- | --- |
| **RL** | Reinforcement Learning | 强化学习 | 借环境奖励优化策略以最大化期望回报 |
| **RLHF** | Reinforcement Learning from Human Feedback | 基于人类反馈的强化学习 | 用人类偏好与奖励模型对齐大模型行为 |
| **RLVR** | Reinforcement Learning from Verifiable Rewards | 基于可验证奖励的强化学习 | 用客观可自动验真信号驱动推理模型训练 |
| **LLM** | Large Language Model | 大语言模型 | 海量文本预训练的通用语言模型 |
| **LM** | Language Model | 语言模型 | 建模条件 token 概率的序列生成模型 |
| **CoT** | Chain of Thought | 思维链 | 显式展开中间推理步骤以提升复杂任务表现 |
| **SFT** | Supervised Fine-Tuning | 监督微调 | 用示范数据有监督微调，常作 RL 冷启动 |
| **DPO** | Direct Preference Optimization | 直接偏好优化 | 绕过显式 RM，直接用成对偏好离线优化策略 |
| **RM** | Reward Model | 奖励模型 | 为模型输出打分以提供强化学习奖励信号 |
| **VM** | Value Model | 价值模型 | 估计状态未来期望回报，用于 PPO 优势计算 |
| **PPO** | Proximal Policy Optimization | 近端策略优化 | 以概率比裁剪限制更新步长的在线 RL 算法 |
| **TRPO** | Trust Region Policy Optimization | 信任域策略优化 | 用 KL 硬约束保障单调改进的二阶策略优化 |
| **GRPO** | Group Relative Policy Optimization | 组相对策略优化 | 去掉价值网络、用组内 z-score 估计优势的 PPO 变体 |
| **Dr. GRPO** | GRPO Done Right | 去偏组相对策略优化 | 移除长度与标准差归一化以消除 GRPO 偏差的改进版 |
| **OMD** | Online Mirror Descent | 在线镜像下降 | 逼近 KL 正则闭式最优策略的在线更新方法（Kimi k1.5） |
| **GAE** | Generalized Advantage Estimation | 广义优势估计 | 加权多步 TD 误差以权衡优势估计的偏差与方差 |
| **TD** | Temporal Difference | 时序差分 | 用即时奖励与下步价值估计更新当前价值预测 |
| **KL** | Kullback–Leibler Divergence | KL 散度 / 相对熵 | 衡量策略分布差异，约束新策略不偏离参考模型 |
| **MSE** | Mean Squared Error | 均方误差 | 回归损失函数，本章用于训练价值模型 |
| **PRM** | Process Reward Model | 过程奖励模型 | 对中间推理步骤而非仅对最终结果打分 |
| **MCTS** | Monte Carlo Tree Search | 蒙特卡洛树搜索 | 通过树扩展与模拟搜索解空间的决策算法 |
| **RFT** | Rejection Sampling Fine-Tuning | 拒绝采样微调 | 采样并滤除错答后，对正确答案做监督微调 |
| **PS** | Process Supervision | 过程监督 | 对中间解题步骤施加监督信号 |
| **OS** | Outcome Supervision | 结果监督 | 仅依据最终答案对错提供奖励信号 |
| **TTS** | Test-Time Scaling | 测试时扩展 | 推理期动态调节思考 token 预算换取更高精度 |
| **GSM8K** | Grade School Math 8K | 小学数学应用题集 | 约 8.5K 道小学应用题，评估基础数学推理 |
| **MATH** | MATH benchmark | 数学竞赛基准 | 涵盖高中竞赛难度的数学推理评测集 |
| **AIME** | American Invitational Mathematics Examination | 美国数学邀请赛 | 高难度数学竞赛题，常用于评测强推理模型 |
| **GPQA** | Graduate-Level Google-Proof Q&A | 研究生水平问答基准 | 难以简单检索的高难度专业科学推理评测 |
