# SuperMimic TensorBoard

在一次运行的输出目录下，TensorBoard 事件写入 `tensorboard/`，相同的 scalar 同步写入
`metrics/train.jsonl` 和 `metrics/eval.jsonl`。两类曲线的横轴都是累计 optimizer update
编号。每次 update 训练世界模型一次，WM-only 阶段之后同一次 update 也训练 actor 和 critic。

```bash
.venv/bin/tensorboard --logdir outputs/<experiment>/<run>/tensorboard --host 127.0.0.1 --port 6006
```

训练按配置的 `log_interval` 写入，固定 update 预算结束时也写入最后一个不足整周期的窗口。
评估按已有的评估和 checkpoint 调度写入。多卡训练由 rank 0 写入，环境和 optimizer
指标先跨 rank 汇总。缺少样本的指标跳过，非有限值跳过并打印 Tag。

## Scalar 分类

| Tag | 含义与数据来源 |
| --- | --- |
| `Train/mean_reward` | 最近每个 rank 最多 1000 个已结束 episode 的累计环境奖励均值，包括所有奖励项和最后一步 |
| `Train/mean_episode_length` | 同一批 episode 的平均长度，单位为控制步 |
| `Episode/termination/<reason>_rate` | 同一批 episode 中结束当步触发指定 Isaac Lab 终止项的比例。同一 episode 可以命中多个原因 |
| `Reward/total_step_mean`、`Reward/step/<term>_mean` | 日志窗口内所有并行环境实际交互步的平均总奖励和分项贡献。分项已应用权重及控制步长 |
| `Reward/episode/<term>_sum` | 最近已结束 episode 各加权分项的累计和，再按 episode 取平均 |
| `Reward/imagined_step/<term>_mean` | 世界模型想象轨迹中的分项奖励，每一步都已应用权重及控制步长。按有效训练更新取平均 |
| `Loss/world_model_loss`、`Loss/world_model_nse_{1step,kstep}` | 世界模型训练损失和单步、多步归一化平方误差，多步步长由 `wm_window` 决定 |
| `Loss/policy_loss`、`Loss/value_loss` | actor 反传时的 BPTT 损失，即负的想象目标除以 horizon。critic 是每次更新最后一个 minibatch 的拟合损失，再按日志窗口取平均 |
| `Loss/{world_model,actor,critic}_learning_rate`、`Loss/{world_model,actor}_grad_norm` | 各优化器有效学习率以及裁剪前梯度范数。actor、critic 指标在相应更新开始后写入 |
| `Loss/critic_value_mean`、`Loss/critic_target_mean` | 价值网络在想象轨迹上的预测和对应的 lambda-return 目标均值 |
| `Policy/action_norm_mean` | 实际用于 simulator 的归一化动作的 L2 范数均值，含环境采样噪声，取关节缩放及目标裁剪之前的量，按控制步平均 |
| `Policy/imagined_action_abs_mean` | actor 在想象中的动作分量绝对值均值 |
| `Rollout/imagined_{return_mean,horizon_survival_mean,done_mean,truncation_rate}` | 想象轨迹的未折扣生存加权累积奖励 `Σ cₜrₜ`、软生存权重终值、每步预测终止量、窗口内到达参考片段末端的比例 |
| `Metrics/Task/normalized_episode_return` | 首先将每个 episode 的累计回报除以其长度和理论每步正向奖励上限，再对已结束 episode 取平均 |
| `Metrics/Task/eval/[<dataset>/]<metric>` | 原有评估器按整段动作计算误差和成功率，再按动作平均。位置、旋转和关节位置误差分别使用米、弧度和弧度范数。成功率是评估中最大误差均未超过所配置阈值的动作比例 |
| `Metrics/Env/reset/*`、`Metrics/Env/sampling/*` | 启用按失败状态重置时的采样计数、比例、触发重置的 episode 平均长度以及采样数据来源占比 |
| `Perf/{collection,learning,iteration,world_model,policy}_time` | rank 0 日志窗口内平均每次 update 的壁钟秒数。总迭代包含采样、学习和窗口内开销。评估和日志写盘在窗口之外 |
| `Perf/total_fps` | 所有 rank 的环境转移数除以 rank 0 窗口壁钟时间，单位为 transitions/s，并行环境各自计步 |
| `Perf/vector_env_steps`、`Perf/elapsed_hours` | 累计向量化环境步数和本次执行的总壁钟小时数，作为同一横轴上的辅助曲线 |
| `Perf/{world_model,actor,critic}_allreduce_ms_per_update` | 多 rank 训练时相应阶段每次更新在梯度 all-reduce 内耗时，取 rank 和 window 均值 |

Episode 日志只统计训练交互。评估前后因显式重置而中断的训练片段不会进入 episode 窗口。
环境 `extras` 中的奖励按配置的最大 episode 时长归一化，终止项的批次统计随 Isaac Lab
版本而异。日志直接从对应的 reward manager 和 termination manager 读取构成量，只保留一份
可比较的统计。训练任务没有单独定义成功事件，`success_rate` 来自独立评估。

## 旧指标映射

- `Train/episode_norm_return` 移至 `Metrics/Task/normalized_episode_return`。新增的
  `Train/mean_reward` 对应实际累计奖励。
- `SuperMimic/{wm_loss,critic_loss,imag_objective,...}` 拆入 `Loss/`、`Policy/` 和
  `Rollout/`。`imag_objective` 按真实反传定义转换为 `Loss/policy_loss`。
- `SuperMimic/{sim_reward,imag_reward}/*` 拆入 `Reward/step/` 和 `Reward/imagined_step/`。
- `Reset/*`、`Sampling/*` 移入 `Metrics/Env/`。`Eval_Test/*` 移入 `Metrics/Task/eval/`。
- `Perf/{sim,wm,policy}_s` 的窗口总耗时改为平均每次 update 的耗时。
  `Perf/env_steps` 和 `Perf/hours` 重命名为 `Perf/vector_env_steps` 和 `Perf/elapsed_hours`。

SuperMimic 以确定性 actor 的输出训练，模拟器单独施加动作噪声。其优化中没有可训练的
action std、PPO KL、entropy 或 clip fraction，这些 Tag 不生成。当前实现也省略 action
saturation 与资源监控。原有 PPO runner 和 checkpoint 格式保持兼容。

## 验证

```bash
.venv/bin/python -m unittest discover -s tests -p test_supermimic_logging.py
```

测试覆盖已结束 episode、step 分项、终止项重叠、多卡加权分母、非有限值过滤和实际
TensorBoard event 读回。测试同时核对两次写入的 Tag 和横轴与 JSONL 一致。
