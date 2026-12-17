# 0010：历史快照 + 规则飞行员的 FFA League

## 目标

实验 0009 的全对称 fleet self-play 容易收敛到互相规避的保守平衡；固定规则
微调则缺少对手多样性。本轮实现一个更接近真实训练的 **多快照 league**：

- 学习机仍只有一架，独立选择自己的动作；
- 每个对手在回合开始时从“历史策略快照池”或规则飞行员中独立采样；
- 每隔一定迭代把当前学习策略加入快照池，同时保留初始基线和最近快照；
- 仍按 `win-focused` 奖励和公平/混合过载环境训练。

## 实现

### 快照采样

`FFASelfPlayEnv` 不再只持有一个 `opponent_policy`，而是接收一个策略列表：

1. 每个回合开始时，对每个对手独立采样 `Bernoulli(selfplay_fraction)`；
2. 被选中的对手从当前 snapshots 中均匀抽取一个；
3. 未被选中的对手由可解释 `reactive` / `bfm` 规则控制；
4. 选中的策略对象绑定在当前回合上，训练过程中扩充 league 不会改变正在进行的对局。

初始 league 包含：

- 当前通用 FFA 模型（同时作为学习机初始化）；
- 7g 专精模型 `ppo_ffa_7g_specialist.pt`；
- 实验 0008 的历史基线 `ppo_ffa_0008_baseline.pt`（66 维自动扩展为 68 维）。

训练配置：

- `selfplay_fraction = 0.5`；
- `snapshot_interval = 20` 次 PPO 迭代（每 10,240 env steps）；
- `league_size = 8`；满员时保留初始种子，移除最旧的非种子快照；
- 新快照冻结参数并执行 `eval()`；
- 对手最大过载在 5.5–7.0g 采样，规则对手使用同一目标管理；
- `reward_mode="win"`、`control_mode="heading"`、`target_selection_mode="nearest"`；
- 60,000 env steps，8 并行环境，学习率 `2e-4`，2 epochs。

## 训练结果

20 局验证点：

| env steps | league 大小 | 验证胜率 | 验证击杀 |
|---:|---:|---:|---:|
| 20,480 | 5 | **75%** | 1.65 |
| 40,448 | 6 | 50% | 1.55 |
| 59,904 | 8 | 40% | 1.15 |

和之前一样，20 局验证点方差很大；这里只选择 20,480 步的 `best.pt` 进入大样本，
并继续用三组独立 100 局确认。

## 大样本评测

240 秒、2 Hz、确定性执行：

| 场景 | 胜率 | 平均击杀 | 阵亡率 | 公平份额 |
|---|---:|---:|---:|---:|
| 4 机公平 7g（seed 10000/20000/30000） | 49% / 58% / 50% | 1.33 | 11% | 25% |
| 4 机异构 5.5–6.5g（seed 10000） | 51% | 1.39 | 19% | 25% |
| 3 机公平 7g（seed 10000） | **57%** | 0.94 | 24% | 33.3% |
| 2 机公平 7g（seed 10000） | 98% | 0.98 | 0% | 50% |

与两个已有模型对比：

| 模型 | 4 机公平 7g 平均 | 4 机异构 | 3 机公平 7g | 2 机公平 7g |
|---|---:|---:|---:|---:|
| 通用版 | 51.0% | **59%** | 53% | **100%** |
| 7g 专精版 | **54.0%** | 48% | 55% | 99% |
| 快照 league 版 | 52.3% | 51% | **57%** | 98% |

League 版相对通用版提高了公平四机（+1.3 pp）和三机（+4 pp），但异构对手下降
8 pp、异构阵亡率从 5% 升到 19%。它不是全局占优模型，因此：

- **默认通用模型仍是 `artifacts/ppo_ffa_residual.pt`**；
- league 版保存为 `artifacts/ppo_ffa_league.pt` 作为可选策略；
- 当前快照池仍缺少针对学习机胜率的加权采样，后续应升级为 PFSP/Elo league。

## 局限与下一步

1. 当前快照是在固定环境中滚动追加的，尚未实现按对局胜率/Elo 优先采样；
2. 只保存策略权重，没有为快照记录规则设置、随机种子和技能标签；
3. 异构对手仍是同一规则族，未覆盖 BVR、电子战、低能量/低空等不同威胁；
4. League 结果说明仅在 WVR 规则池继续微调的边际收益有限，下一阶段应把对手
   扩展到导弹平台与传感器估计，进入 BVR→WVR 混合交战环境。

## 产物与复现

- League 模型：[ppo_ffa_league.pt](../../artifacts/ppo_ffa_league.pt)
- PPO 配置：[ppo_ffa_league_60k_seed60.json](../../configs/ppo_ffa_league_60k_seed60.json)
- 汇总：[ffa_eval.json](../../artifacts/ffa_eval.json)

```bash
./.venv/bin/python -m skyweave.cli ffa-train \
  --config configs/ppo_ffa_league_60k_seed60.json \
  --init-checkpoint artifacts/ppo_ffa_residual.pt \
  --residual \
  --selfplay-fraction 0.5 \
  --snapshot-interval 20 \
  --league-size 8 \
  --league-checkpoints artifacts/ppo_ffa_7g_specialist.pt \
  --league-checkpoints artifacts/ppo_ffa_0008_baseline.pt \
  --control-mode heading \
  --target-selection-mode nearest \
  --reward-mode win \
  --opponent-min-g 5.5 \
  --opponent-max-g 7.0 \
  --output runs/ffa_league
```
