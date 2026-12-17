# 0009：WVR/BFM v2——胜负奖励对齐、混战指引与负向消融

## 目标

实验 0008 的四机 FFA 模型已经达到 2 机 99%、3 机 60%、4 机公平 7g 约
49.7%，但仍存在三个问题：

1. “1 杀获胜”约 390 分，而“2 杀后阵亡”约 380 分，奖励对胜利的偏好不够强；
2. 近距 0.3–0.6 km 常出现无射击解绕圈，攻击机能量差平均约 −450 m；
3. PPO 全量微调容易破坏已经达到 90% 的 1v1 BFM 主干。

本轮的目标是提高公平 7g 四机胜率，同时不牺牲 2 机能力，并保留可解释性和
checkpoint 兼容性。

## 代码与接口变化

### 1. 观测扩展到 68 维

前 66 维保持实验 0008 的顺序不变，末尾增加两维飞行指引杆量：

- `steer_heading_cue`：炮口航向误差 + LOS 水平角速度前馈，换算成当前控制模式的
  归一化航向操纵；
- `steer_fpa_cue`：炮口航迹角误差 + LOS 俯仰角速度前馈，换算成俯仰操纵。

旧 33 维 1v1 checkpoint、66 维 FFA checkpoint 都可以自动扩展：旧输入列原样复制，
新特征权重初始化为零，因此在对应状态下数值等价。

### 2. 可选控制模式

新增 `control_mode`：

- `heading`（默认）：保持 0007/0008 的 `heading_delta` 语义；
- `rate`：把航向动作解释为当前最大转弯率的比例。

转弯率模式在 25 局早期原型中一度看似更好，但在 100 局公平 7g 上，旧模型从
heading 的 53% 降到 rate 的 39%，从头训练的 rate 模型也仅约 34%。说明已训练的
1v1 BFM 动作尺度与 heading 语义高度绑定，rate 模式保留为消融项，不设为默认。

### 3. 多目标管理器

新增四种独立目标选择模式，均只在每个 agent 自己锁定期到期时生效：

- `nearest`（默认）：最近目标；
- `vulnerable`：偏好尾后角大、未用机头指向己方的目标；
- `third_party`：偏好正在攻击其他飞机的目标；
- `energy`：偏好能量高度更低的对手。

在 seed 20000 的 50 局筛选中，`vulnerable` 达到 68% vs `nearest` 46%，但扩大到
3×100 后退化到平均 53.0% vs 49.7%；在 3 个全新种子上又以 44% 输给 `nearest`
的 56%。这说明该启发式对种子分布敏感，不能作为稳定默认，继续保留为可选模式。

### 4. 真实共享策略自博弈

实现 `fleet_selfplay`：

- 4 架飞机同时由同一策略控制；
- `FFAEnv(termination_mode="last_alive")` 只在最后存活或超时时结束回合；
- 每架飞机有独立观测、动作和自私奖励；
- 死亡后的转移用 mask 从 PPO policy/value loss 中剔除；
- `_ppo_update` 新增可选 `RolloutBatch.mask`，保持旧单智能体训练数学不变。

在 8 万环境步（约 32 万 agent-step）的自博弈训练中，固定规则评测从初始 45%
变为最终 40%。全对称自博弈经常收敛到“互相不冒险”的保守平衡，因此本轮最终模型
没有采用纯 fleet self-play；接口保留给后续带规则/历史快照的 league。

### 5. 直接绕圈干预消融

在近距低闭合无射击解状态连续 3/6/10 步后，直接覆盖为直线加速脱离、纯追踪或高
Yo-Yo，以强模型做 40 局对照：

| 策略 | 胜率 | 平均击杀 | 阵亡率 |
|---|---:|---:|---:|
| 原策略 | 42.5% | 1.25 | 10% |
| 直线加速脱离（3 步） | 17.5% | 0.57 | 32.5% |
| 纯追踪（6 步） | 7.5% | 0.45 | 60% |
| 高 Yo-Yo（6 步） | 17.5% | 0.65 | 17.5% |

说明在当前多人几何下，强行离场会暴露给第三方，原来“留在近距保持压力”并不完全
是错误策略；不能用硬编码机动覆盖来制造好看的轨迹。

## 奖励对齐：win-focused 预设

新增 `reward_mode="win"`，改变稀疏项的配比：

| 分项 | combat（旧默认） | win-focused |
|---|---:|---:|
| 击毁 | +200 | +100 |
| 命中 | +40 | +20 |
| 最后存活 | +150 | **+400** |
| 阵亡 | −100 | **−200** |
| 被命中 | −20 | −30 |
| 超时 | −20 | **−50** |
| 存活每步 | −0.005 | −0.01 |
| 势函数系数 | 0.80 | 0.25 |
| 绕圈僵持惩罚 | −0.25 | −0.50 |

对齐后：

- 1 杀获胜约 +520；
- 2 杀后阵亡约 0；
- 4 机获胜明显高于任何“换命”行为。

## 最终模型

两个模型都冻结 1v1 BFM 主干，只训练读取 FFA 专属特征的线性残差头（105 个参数），
默认使用 heading 控制、nearest 目标管理、手工机炮弹道和 7g 物理上限。

### 通用版

- 训练：40k env steps，win-focused 奖励，对手过载在 5.5–7.0g 混合采样；
- checkpoint：`artifacts/ppo_ffa_residual.pt`；
- 训练种子：50，最终 20 局验证 65%。

### 公平 7g 专精版

- 训练：80k env steps，win-focused 奖励，全部对手 7g；
- 选择第 60,416 步 checkpoint（验证 75%）；
- checkpoint：`artifacts/ppo_ffa_7g_specialist.pt`。

## 评测结果

每回合 240 秒、2 Hz、确定性执行。公平 7g 四机使用三个独立种子各 100 局。

| 模型 / 场景 | 胜率 | 平均击杀 | 阵亡率 | 公平份额 |
|---|---:|---:|---:|---:|
| 通用版 4 机公平 7g（3×100） | **51.0%** | 1.36 | 12.0% | 25% |
| 通用版 4 机异构 5.5–6.5g（100） | **59%** | 1.49 | 5% | 25% |
| 通用版 3 机公平 7g（100） | **53%** | 0.97 | 24% | 33.3% |
| 通用版 2 机公平 7g（100） | **100%** | 1.00 | 0% | 50% |
| 7g 专精版 4 机公平 7g（3×100） | **54.0%** | 1.42 | 11.7% | 25% |
| 7g 专精版 4 机异构 5.5–6.5g（100） | 48% | 1.41 | 16% | 25% |
| 7g 专精版 3 机公平 7g（100） | 55% | 0.95 | 24% | 33.3% |
| 7g 专精版 2 机公平 7g（100） | 99% | 0.99 | 0% | 50% |
| 实验 0008 基线 4 机公平 7g | 49.7% | 1.33 | 15.0% | 25% |
| 实验 0008 基线 4 机异构 | 57% | 1.50 | 8% | 25% |
| 1v1 WVR 机炮（实验 0007） | 90.0% | — | — | 50% |

通用版相对 0008 同时提高了公平 7g、异构对手胜率，并把异构阵亡率从 8% 降到 5%；
7g 专精版将公平 7g 四机推到 54.0%（公平份额 2.16 倍）。

## 仍未达到的目标

预定目标“公平 7g 四机 ≥60%”尚未达到。当前剩余瓶颈：

1. 3 机模式阵亡率 24%，比原模型的 18% 高，win-focused 奖励仍会鼓励高风险进攻；
2. 200–240 秒仍有 30–38% 超时；
3. 全对称 fleet self-play 会产生保守僵局，需要引入历史快照与规则混合的真实 league；
4. 目标收益噪声很大，单种子 20 局验证没有选择价值，必须使用多组 100 局。

其中第 3 项已在后续 [0010-ffa-snapshot-league.md](0010-ffa-snapshot-league.md)
中实现并验证。

## 复现

通用版：

```bash
./.venv/bin/python -m skyweave.cli ffa-train \
  --config configs/ppo_ffa_winreward_mixed_40k_seed50.json \
  --init-checkpoint artifacts/ppo_ffa_0008_baseline.pt \
  --residual \
  --control-mode heading \
  --target-selection-mode nearest \
  --reward-mode win \
  --opponent-min-g 5.5 \
  --opponent-max-g 7.0 \
  --output runs/ffa_winreward_mixed
```

公平 7g 专精版：

```bash
./.venv/bin/python -m skyweave.cli ffa-train \
  --config configs/ppo_ffa_winreward_7g_80k_seed40.json \
  --init-checkpoint artifacts/ppo_ffa_0008_baseline.pt \
  --residual \
  --control-mode heading \
  --target-selection-mode nearest \
  --reward-mode win \
  --opponent-min-g 7.0 \
  --opponent-max-g 7.0 \
  --output runs/ffa_winreward_7g
```

模型和完整指标见：

- [ppo_ffa_residual.pt](../../artifacts/ppo_ffa_residual.pt)
- [ppo_ffa_7g_specialist.pt](../../artifacts/ppo_ffa_7g_specialist.pt)
- [ppo_ffa_0008_baseline.pt](../../artifacts/ppo_ffa_0008_baseline.pt)
- [ffa_eval.json](../../artifacts/ffa_eval.json)
- [ffa_residual_3d.mp4](../../artifacts/videos/ffa_residual_3d.mp4)
