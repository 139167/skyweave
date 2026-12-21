# 0026 同场换边与航向改令验证

本实验用两组独立对照检查评估结论。第一组检查对局中初始条件和阵营分配的影响，第二组检查后端和打分时间窗的影响。两组数据不能合并成一个飞行员总分。

## 结论

**只看模型胜负会漏掉明显的方向差异。** 同一个 WVR v3 模型对打，按模型记分是 20 比 20，按阵营记分却是蓝方 0 比红方 40。把开局整体旋转 180° 后，蓝方 42 比红方 0。航向改令实验也显示，只看结束瞬间会改变对过程表现的判断。

本轮冻结已有模型，训练步数为 0。没有调整动力学参数、传感器精度、奖励、胜负规则或联赛选王流程。所有结果仅适用于本次仿真和所列权重。

## 对局协议 `same_seed_swap_v1`

- `--paired` 以两局为一组。种子为 `seed + 组号`，组号从 0 开始。第一局 A 蓝 B 红，第二局 A 红 B 蓝。两局重置到相同场景和各阵营的初始观测，后续动作与轨迹可以不同。
- `--episodes` 是总局数，配对时必须为正偶数。64 局对应 32 个种子。比较不确定性时应以种子为单位，不能把同种子的两局当作独立样本。省略 `--paired` 时继续逐局递增种子并交替阵营。
- WVR 使用独立传感器、受限视觉、标准随机开局和 90 秒上限。可加 `--rotate-180` 将两机初始水平位置、速度和航向整体旋转半周，保持身份、高度、相对几何和随机抽样顺序。该选项仅适用于标准开局，不能与混合课程同时使用。
- BVR 使用现有双机环境、各自的观测和 210 秒上限。转入 WVR 时仅记录交接，不继续裁定胜负。两项评估均使用确定性推理。
- JSON 保留原汇总字段。配对结果的 `pairing.games` 逐局记录种子、A 的阵营、终局原因和获胜阵营。无直接胜方时为 `null`。用 `pairing.by_candidate_a_side` 核对模型换边成绩，用 `pairing.direct_wins_by_side` 核对红蓝胜场。旋转对照另有顶层 `rotation_deg`。

## 对局结果

各行均为 64 局，互毁均为 0。模型胜场和阵营胜场是同一组结果的两种统计口径。v3 指 [0025](0025-model-vs-model-king-league.md) 联赛冠军，v2 是对应项目的初始王。

| 项目及开局 | A / B | A 胜 | B 胜 | 蓝胜 | 红胜 | 超时 | 转入 WVR |
|---|---|---:|---:|---:|---:|---:|---:|
| WVR 标准 | v3 / v2 | 22 | 10 | 0 | 32 | 32 | — |
| WVR 旋转 180° | v3 / v2 | 24 | 13 | 37 | 0 | 27 | — |
| WVR 标准 | v3 / v3 | 20 | 20 | 0 | 40 | 24 | — |
| WVR 旋转 180° | v3 / v3 | 21 | 21 | 42 | 0 | 22 | — |
| BVR | v3 / v2 | 11 | 7 | 6 | 12 | 28 | 18 |

WVR 使用种子 962600 至 962631。标准开局 v3 对 v2 的 32 组里，有 9 组红方两局都赢，9 组两局都超时，14 组一局红胜一局超时。A 在蓝方时战绩为 0 比 10，在红方时为 22 比 0。两模型的 SEARCH 占比分别为 59.6% 和 58.9%。同权重对照中，每组的两局重复相同结果，标准朝向有 20 个种子红胜，旋转后有 21 个种子蓝胜。

BVR 使用种子 962700 至 962731。A 在蓝方时为 4 比 5，在红方时为 7 比 2。双方均发射的对局占 40.6%。仅 18 局分出直接胜负，无法据此判断跨阶段能力。

### 回合初始化修正

配对测试发现 `WvrVersusEnv` 红方保留上一局最后三个动作分量。蓝方在标准开局重复采样视觉，替换开局时还可能沿用替换前的航迹。现在重置红方动作历史，确保双方仅以最终开局生成首帧视觉。此修正对所有使用该环境的调用生效，**包括未启用配对的 WVR 对局**。

| v3 对 v2，均为 64 局 | 修复前的 A 胜 / B 胜 / 超时 | 修复后的 A 胜 / B 胜 / 超时 |
|---|---|---|
| 0025 逐局换种子，起始 951000 | 21 / 15 / 28 | 18 / 14 / 32 |
| 标准配对，起始 962600 | 24 / 13 / 27 | 22 / 10 / 32 |

0025 的冠军身份保留为历史记录。不同种子日程之间的差值不能解释为模型进步。修正后仍有方向差异。标准开局蓝方航向接近北，红方接近南，输入中包含绝对航向。旋转对照检查了从观测到终局的整个系统，尚未确定原因。下一步应在固定输入和相同动作回放下分别检查观测、策略与世界更新，找出最早出现差异的环节，再在新种子上复核。

## 航向改令协议 `heading_revisions_v1`

[航向改令实验](../../skyweave/evaluation/heading.py)已接入 CLI。每个后端覆盖 162 个组合，改变高度、速度、前段时长、方向和改令幅度。分别从平飞、同向转弯、反向转弯开始，相对于改令瞬间的实际航向给出等幅指令。改令后每 0.5 秒测一次绝对航向误差，共 8 次。

| 后端 | 同向过程均值 | 反向过程均值 | 同向第 4 秒 | 反向第 4 秒 |
|---|---:|---:|---:|---:|
| Kinematic | 0.56° | 0.56° | 0.00° | 0.00° |
| JSBSim | 3.30° | 6.77° | 3.12° | 1.98° |

JSBSim 下反向的平均过程误差高 3.47°，终点误差却低 1.14°。有 87 个组合同时出现这两种现象。结果随方向变化，不能归因为某一个物理因素。两个后端共 972 行 CSV 与已有记录逐字节一致。本实验没有实飞数据，也没有验证自研雷达的物理精度。

## 复现

从仓库根目录运行。环境为 Python 3.12.13、NumPy 2.5.5、Gymnasium 1.4.0、PyTorch 2.15.0、JSBSim 1.3.3。权重仅保存在本地。以下给出 SHA-256 前 12 位，便于核对版本。

| 权重文件 | 摘要前缀 |
|---|---|
| `ppo_wvr_league_v3_king.pt` | `f24b00231670` |
| `ppo_wvr_tactics_v2.pt` | `68c3a3400d3e` |
| `ppo_bvr_league_v3_king.pt` | `2c59bec4233c` |
| `ppo_bvr_duel_v2.pt` | `5e523fedc2fa` |

```bash
out=runs/validation/0026
wvr_a=artifacts/ppo_wvr_league_v3_king.pt
wvr_b=artifacts/ppo_wvr_tactics_v2.pt

run_wvr_validation() {
  .venv/bin/python -m skyweave.cli wvr-tactics-match \
    --checkpoint-a "$wvr_a" --checkpoint-b "$1" --output "$out/$2.json" \
    --episodes 64 --seed 962600 --paired "${@:3}"
}
run_wvr_validation "$wvr_b" wvr
run_wvr_validation "$wvr_b" wvr_rotated --rotate-180
run_wvr_validation "$wvr_a" wvr_self
run_wvr_validation "$wvr_a" wvr_self_rotated --rotate-180

.venv/bin/python -m skyweave.cli wvr-tactics-match \
  --checkpoint-a "$wvr_a" --checkpoint-b "$wvr_b" \
  --episodes 64 --seed 951000 --output "$out/wvr_legacy_schedule.json"

.venv/bin/python -m skyweave.cli bvr-duel-match \
  --checkpoint-a artifacts/ppo_bvr_league_v3_king.pt \
  --checkpoint-b artifacts/ppo_bvr_duel_v2.pt \
  --episodes 64 --seed 962700 --paired --output "$out/bvr.json"

.venv/bin/python -m skyweave.cli validate-heading --backend both --output "$out/heading"
```

对局命令生成逐项 JSON，航向命令生成 `heading/trials.csv` 和 `heading/summary.json`。若没有 JSBSim，可单独运行 `--backend kinematic`。修复前的配对快照保留在本地 `runs/validation/0026/wvr_before_reset_fix.json`，上面的命令仅复现修复后的结果。
