# 0025 — 模型对模型王者联赛（取消静态目标训练/评测）

目标：把 WVR/BVR 的训练、评估与演示统一为“模型打模型”：候选只与冻结
王者模型对战学习，循环赛按头对头胜负选出新冠军，冠军成为下一轮王者并
继续被新挑战者学习/挑战；不再以规则教师机或脚本静态目标作为联赛对手。

## 实现

文件：`skyweave/core/wvr_versus.py`、`training/wvr_tactics.py`、
`training/wvr_league.py`、`training/bvr_duel.py`、`replay/wvr_tactics.py`、
`cli.py`。

### WVR

- `WvrVersusEnv.tactic_step(blue_option, red_option)`：双方独立传感器站共享
  同一个世界；同时归一化选项、生成飞行目标、推进物理、更新双前向视觉传感器、
  计算双方对称奖励项（势函数塑形、选项切换、机炮点射、机炮解算、重捕获、
  终局）、返回双方观测与详细 info（选项名、飞行目标、奖励项、开火事件）。
- 修复 `reset()` 随机场景把 `max_time_s` 重置为 90 s 的问题；`defensive`
  开局距离统一为 3000 m，与前向视场可恢复性一致。
- `evaluate_wvr_option_match(policy_a, policy_b, ...)`：交替蓝/红侧的模型
  对模型评测，统计胜负、互毁、超时、射击命中率、双方选项分布与回报。
- `skyweave/training/wvr_league.py`：
  - `train_wvr_versus_challenger`：从冻结王者初始化挑战者，在混合场景
    （standard/merge/defensive/offensive/low_energy/cross_angle/high_low）
    中与冻结王者对战做 PPO（`behavior_coef=0.0`，不使用规则教师），按
    对王者胜率−超时评分保存 best/latest。
  - `train_wvr_selfplay_league`：迭代王者制；每代挑战者从当前王者初始化，
    与王者及同代候选做头对头循环赛，净胜场优先选新冠军；冠军成为下一轮
    王者；最终输出与初始王者的大样本头对头以及冠军自博弈评估。

### BVR

- `train_selfplay_option_policy`：当 `behavior_coef=0.0` 且提供初始王时，
  完全跳过规则教师 BC 数据集与教师动作收集，避免静态教师影响；冻结对手
  比例支持 `1.0`，联赛挑战者全部对战冻结王者模型。
- `LeagueConfig`/`train_selfplay_league` 新增 `initial_king_checkpoint`：
  第 1 代候选直接从初始王者初始化且不做规则 BC；后续代从当前王者初始化；
  联赛内 `behavior_coef=0.0`，全部为模型对模型 PPO；淘汰赛头对头选王，
  记录 `vs_initial_king`（若王者变化）。
- `evaluate_policy_match` 将坠地胜/负计入头对头胜负并报告互毁率，供
  联赛选王与 `bvr-duel-match` 使用。

### 命令与回放

- 新增 CLI：`wvr-league-train`、`wvr-tactics-match`、`bvr-duel-match`；
  `bvr-duel-league-train --initial-king-checkpoint`。
- `wvr-tactics-replay` 默认模型对模型（自博弈或 `--opponent-checkpoint`），
  `--no-self-play` 保留旧脚本目标回放；`bvr-duel-replay` 已支持
  `--self-play` / `--opponent-checkpoint`。
- 中文/模式元数据在回放结果中明确 `mode: model_vs_model` 与双方检查点。

## WVR 联赛结果（`runs/wvr_league_v3`）

配置：初始王 `artifacts/ppo_wvr_tactics_v2.pt`，2 代 × 2 候选，每候选
16,384 步，8 env，rollout 64，淘汰赛 16 场/配对，最终 32 场，种子 1301。

- 第 1 代积分：`g1_c0` 13-9、`g1_c1` 11-12、`initial_king` 9-12；
  配对：`g1_c0` 7-5 `g1_c1`、`g1_c0` 6-4 初始王、`g1_c1` 6-5 初始王；
  `g1_c0` 成为王者。
- 第 2 代积分：`g2_c0` 11-11、`g2_c1` 11-12、`g1_c0` 11-10；
  配对：`g2_c0` 7-5 `g2_c1`、`g2_c0` 4-6 `g1_c0`、`g2_c1` 6-5 `g1_c0`；
  `g1_c0` 守擂成功，成为最终冠军。王者归档
  `artifacts/ppo_wvr_league_v3_king.pt`。
- 64 场头对头 vs 初始王 `artifacts/wvr_league_v3_vs_initial_eval.json`：
  王者 21 胜、初始王 15 胜、超时 43.75%；命中率 50.0% vs 55.6%；
  平均回报 −54.3 vs −84.5。
- 48 场自博弈 `artifacts/wvr_league_v3_selfplay_eval.json`：18-18、
  超时 25.0%；双方命中率 54.5%/56.25%；选项 SEARCH 58.1%、
  PURE 14.7%、LEAD 12.8%、HIGH_YOYO 11.2%、CLIMB 2.5%、
  BREAK 0.6%、LAG/EXTEND 0%。
- 模型对模型视频：`artifacts/videos/wvr_league_v3_vs_initial.mp4`
  （种子 700005，68.5 s，蓝方初始王、红方联赛王者，红方 4 次点射后
  击落蓝方；`blue_shot_down`）。
- 最新独立演示文件：`artifacts/videos/demo_wvr_latest.mp4`（同 seed/对局，
  用于统一演示入口）。

负结果/限制：头对头仍有 43.75% 超时；策略仍未使用 LAG/EXTEND，BREAK
极少；SEARCH 占比约 58%，说明大量决策处于视场丢失后的搜索阶段。王者
相对初始王的优势幅度有限，尚未做更大步数/多代验证。

## BVR 联赛结果（`runs/bvr_league_v3`）

配置：初始王 `artifacts/ppo_bvr_duel_v2.pt`，2 代 × 2 候选，每候选
4,096 步（8 env × 128 rollout，约 4 次迭代），淘汰赛 12 场/配对，最终
16 场，种子 1311；联赛内 `behavior_coef=0.0`，挑战者对战冻结王者。

- 第 1 代积分：`g1_c0` 5-3、`g1_c1` 4-5、`initial_king` 2-3；
  配对：`g1_c0` 4-2 `g1_c1`（发射 13/3）、`g1_c0` 1-1 初始王、
  `g1_c1` 2-1 初始王；`g1_c0` 成为王者。
- 第 2 代积分：`g2_c0` 4-3、`g2_c1` 4-2、`g1_c0` 3-6；
  配对：`g2_c0` 0-2 `g2_c1`、`g2_c0` 4-1 `g1_c0`、
  `g2_c1` 2-2 `g1_c0`；`g2_c1` 成为最终冠军（第 2 代冠军替换第 1 代，
  实现“冠军继续学习/被挑战”的迭代链）。王者归档
  `artifacts/ppo_bvr_league_v3_king.pt`。
- 64 场头对头 vs 初始王 `artifacts/bvr_league_v3_vs_initial_eval.json`：
  8-8、超时 26.6%、融合 48.4%；发射 41 vs 47、命中 8 vs 8、
  PK 19.5% vs 17.0%（头对头未优于初始王，仅持平）。
- 48 场自博弈 `artifacts/bvr_league_v3_selfplay_eval.json`：有直接结果
  43.75%（蓝胜 12.5%、红胜 31.25%）、双方均发射 33.3%、均至少导引一次
  33.3%、融合 35.4%、超时 20.8%；照射支持比 20.7%/35.6%；
  PRESS_DRY 84.6%/69.7%、CRANK 6.7%/12.0%、BEAM 8.0%/3.8%、
  NOTCH 0.4%/0.1%、DRAG 0%。
- 模型对模型视频：`artifacts/videos/bvr_league_v3_vs_initial.mp4`
  （种子 800022，131 s，蓝方联赛王者击落红方初始王，`blue_win`）。
- 最新独立演示文件：`artifacts/videos/demo_bvr_latest.mp4`（同 seed/对局，
  用于统一演示入口）。

负结果/限制：BVR 王者对初始王 8-8 持平，融合率仍 48.4%，自博弈红蓝
直接胜率不对称（12.5% vs 31.25%）；支持照射比仍偏低，NOTCH 几乎不用；
当前联赛步数较少，只能证明模型对模型流程与“冠军被新候选挑战”的链条，
不足以宣称 BVR 行为已明显超越旧候选。

## 测试

新增测试覆盖：WVR 对称 `tactic_step` 与超时、模型对模型匹配/回放构建、
WVR 联赛选王与初始王评估、BVR 初始王自博弈零教师退化、BVR 联赛从王者
初始化与 `behavior_coef=0`。全量 `pytest` 通过（119 passed）。

```bash
PYTHONPATH=. ./.venv/bin/pytest
PYTHONPATH=. ./.venv/bin/python -m skyweave.cli wvr-league-train \
  --initial-king-checkpoint artifacts/ppo_wvr_tactics_v2.pt \
  --generations 2 --candidates 2 --steps 16384 --tournament-episodes 16 \
  --final-eval-episodes 32 --seed 1301 --output runs/wvr_league_v3
PYTHONPATH=. ./.venv/bin/python -m skyweave.cli wvr-tactics-match \
  --checkpoint-a artifacts/ppo_wvr_league_v3_king.pt \
  --checkpoint-b artifacts/ppo_wvr_tactics_v2.pt --episodes 64 \
  --seed 951000 --output artifacts/wvr_league_v3_vs_initial_eval.json
PYTHONPATH=. ./.venv/bin/python -m skyweave.cli bvr-duel-league-train \
  --initial-king-checkpoint artifacts/ppo_bvr_duel_v2.pt \
  --generations 2 --candidates 2 --iteration-steps 4096 \
  --tournament-episodes 12 --final-eval-episodes 16 --seed 1311 \
  --output runs/bvr_league_v3
PYTHONPATH=. ./.venv/bin/python -m skyweave.cli bvr-duel-match \
  --checkpoint-a artifacts/ppo_bvr_league_v3_king.pt \
  --checkpoint-b artifacts/ppo_bvr_duel_v2.pt --episodes 64 \
  --seed 953000 --output artifacts/bvr_league_v3_vs_initial_eval.json
PYTHONPATH=. ./.venv/bin/python -m skyweave.cli wvr-tactics-replay \
  --checkpoint artifacts/ppo_wvr_tactics_v2.pt \
  --opponent-checkpoint artifacts/ppo_wvr_league_v3_king.pt \
  --seed 700005 --max-time 90 \
  --output artifacts/videos/wvr_league_v3_vs_initial.mp4 \
  --poster artifacts/videos/wvr_league_v3_vs_initial.png
PYTHONPATH=. ./.venv/bin/python -m skyweave.cli bvr-duel-replay \
  --checkpoint artifacts/ppo_bvr_league_v3_king.pt \
  --opponent-checkpoint artifacts/ppo_bvr_duel_v2.pt --seed 800022 \
  --output artifacts/videos/bvr_league_v3_vs_initial.mp4 \
  --poster artifacts/videos/bvr_league_v3_vs_initial.png
```
