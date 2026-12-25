# 模型训练、评估与回放命令

从[项目根目录](../../README.md)运行，先按快速开始安装完整依赖。训练会写入指定目录。保留已有实验时，给新一轮选择独立目录，并同步修改后续命令中的路径。

## 从训练结果生成回放

两组命令可以分别运行。训练结束后，查看输出目录中的 `summary.json`，其中 `best_checkpoint` 指向评估和回放使用的权重。示例直接读取本次训练的 `checkpoints/best.pt`，不需要预先下载模型。生成 MP4 还需要支持 libx264 的 FFmpeg，详见[复盘系统](../replay.md)。

```bash
# 视距内对抗（WVR）
.venv/bin/python -m skyweave.cli wvr-tactics-train \
  --steps 98304 --bc-steps 20000 --output runs/wvr_tactics_expanded
.venv/bin/python -m skyweave.cli wvr-tactics-eval \
  --checkpoint runs/wvr_tactics_expanded/checkpoints/best.pt --episodes 100
.venv/bin/python -m skyweave.cli wvr-tactics-replay \
  --checkpoint runs/wvr_tactics_expanded/checkpoints/best.pt --seed 730000 \
  --output runs/wvr_tactics_expanded/replay.mp4

# BVR 选项训练、评估与回放
.venv/bin/python -m skyweave.cli bvr-duel-train \
  --steps 102400 --bc-steps 24000 --output runs/bvr_duel_expanded
.venv/bin/python -m skyweave.cli bvr-duel-eval \
  --checkpoint runs/bvr_duel_expanded/checkpoints/best.pt --episodes-per-profile 24
.venv/bin/python -m skyweave.cli bvr-duel-replay \
  --checkpoint runs/bvr_duel_expanded/checkpoints/best.pt --no-self-play \
  --opponent-profile ace_crank --seed 30008 \
  --output runs/bvr_duel_expanded/replay.mp4

# 局部 BVR：80 维机头坐标观测与 9 选项
.venv/bin/python -m skyweave.cli bvr-duel-train \
  --observation-schema bvr_local_v1 --steps 1024 --bc-steps 32768 \
  --bc-epochs 60 --bc-launch-weight 4 --seed 5411 \
  --output runs/pilot/bvr_local_launch_w4
# 从 v2 做模型自访问状态上的 DAgger 续训，得到当前纯 BVR 主候选 v3
.venv/bin/python -m skyweave.cli bvr-duel-train \
  --observation-schema bvr_local_v1 --steps 256 --seed 5701 \
  --bc-steps 0 --bc-epochs 0 --bc-launch-weight 4 \
  --dagger-rounds 2 --dagger-steps 16384 --dagger-epochs 12 \
  --eval-interval 256 --eval-episodes 16 \
  --init-checkpoint artifacts/ppo_bvr_local_v2.pt \
  --output runs/pilot/bvr_local_v2_dagger
.venv/bin/python -m skyweave.cli bvr-duel-eval \
  --checkpoint artifacts/ppo_bvr_local_v3.pt --episodes-per-profile 48 \
  --seed 700000 --max-time 210
.venv/bin/python -m skyweave.cli bvr-duel-replay \
  --checkpoint artifacts/ppo_bvr_local_v2.pt --seed 500004 \
  --opponent-profile ace_crank --no-self-play \
  --output runs/pilot/videos/07_bvr_local_v2_win.mp4
```

## 使用本地归档权重

以下示例需要[模型登记表](model-registry.md)中的指定文件。训练命令从 v2 启动联赛，匹配与回放命令分别读取已归档的 v2 和 v3。运行联赛不会自动替换 `artifacts/` 下的权重。

默认匹配逐局更换种子并交替阵营。复现相同种子换边和整体旋转的结果，请使用 [0026 配对复测](../experiments/0026-validation.md)中的命令。单局回放只展示该次对局。

```bash
.venv/bin/python -m skyweave.cli wvr-league-train \
  --initial-king-checkpoint artifacts/ppo_wvr_tactics_v2.pt \
  --generations 2 --candidates 2 --steps 16384 \
  --output runs/wvr_league_v3
.venv/bin/python -m skyweave.cli wvr-tactics-match \
  --checkpoint-a artifacts/ppo_wvr_league_v3_king.pt \
  --checkpoint-b artifacts/ppo_wvr_tactics_v2.pt --episodes 64
.venv/bin/python -m skyweave.cli bvr-duel-league-train \
  --initial-king-checkpoint artifacts/ppo_bvr_duel_v2.pt \
  --generations 2 --candidates 2 --iteration-steps 4096 \
  --output runs/bvr_league_v3
.venv/bin/python -m skyweave.cli bvr-duel-match \
  --checkpoint-a artifacts/ppo_bvr_league_v3_king.pt \
  --checkpoint-b artifacts/ppo_bvr_duel_v2.pt --episodes 64
.venv/bin/python -m skyweave.cli wvr-tactics-replay \
  --checkpoint artifacts/ppo_wvr_tactics_v2.pt \
  --opponent-checkpoint artifacts/ppo_wvr_league_v3_king.pt \
  --seed 700005 --output artifacts/videos/wvr_league_v3_vs_initial.mp4
.venv/bin/python -m skyweave.cli bvr-duel-replay \
  --checkpoint artifacts/ppo_bvr_league_v3_king.pt \
  --opponent-checkpoint artifacts/ppo_bvr_duel_v2.pt --seed 800022 \
  --output artifacts/videos/bvr_league_v3_vs_initial.mp4
```

## 4v4 共享战场

需要本地的八机团队模型。单机训练不会生成这份权重。

```bash
.venv/bin/python -m skyweave.cli bvr-team-eval \
  --checkpoint artifacts/ppo_bvr_team4v4.pt --episodes 48
```

## 连续改令闭环基线

重跑七项机动、即时与延迟改令、取消保持和重置检查。只使用现有 FDM，不加载学习权重；结果分别列出 3DoF 与 JSBSim。控制器可选 `legacy`、`v2`、`v3`：`legacy` 重现 0039，`v2` 是 0040 修复，`v3` 修正有效垂直速度反馈并已成为 `JSBSimF16FDM` 默认。`validate-order-generalization` 运行 0041 留出日程。

```bash
.venv/bin/python -m skyweave.cli validate-order-generalization --backend both --jsbsim-controller v3
.venv/bin/python -m skyweave.cli validate-order-tracking --backend both --jsbsim-controller v3
```

## 空战 AI Pilot、飞行课与记录

`pilot` 在同一架次中连续运行 BVR 与 WVR，`--orders` 可接入定时向量/保持/恢复命令，`--live` 提供本地回路实时控制台。`pilot-lessons` 依次执行基本飞行控制、WVR 狗斗、BVR 交战和 BVR→WVR 交接，每一项都写出 `flight.json` 与自包含的 `replay.html`。

```bash
# 无需权重的规则基线
.venv/bin/python -m skyweave.cli pilot-lessons --policy rules --opponent rules --output runs/pilot/lessons

# 用当前配对的 PPO 模型对规则对手或模型对模型
.venv/bin/python -m skyweave.cli pilot-lessons --policy ppo --opponent rules --output runs/pilot/ppo_vs_rules
.venv/bin/python -m skyweave.cli pilot-lessons --policy ppo --opponent ppo --output runs/pilot/ppo_vs_ppo

# 单架次与实时命令
.venv/bin/python -m skyweave.cli pilot --policy ppo --opponent rules --seed 42 --start visual --output runs/pilot/live_demo
.venv/bin/python -m skyweave.cli pilot --policy rules --opponent rules --orders configs/pilot_orders.json --output runs/pilot/orders_demo

# 仅回环监听的授权外部 Pilot Bridge；令牌只从环境变量读取
export SKYWEAVE_BRIDGE_TOKEN="$(openssl rand -hex 24)"
.venv/bin/python -m skyweave.cli pilot-bridge --policy bfm --port 8766
# 健康检查：curl http://127.0.0.1:8766/healthz
# 协议与战争雷霆合法边界见 war-thunder-interface.md；不用于未授权游戏自动化。

# 连续 BVR/WVR 架次直接渲染为 H.264 MP4（不生成 HTML）
.venv/bin/python -m skyweave.cli pilot-video --policy ppo --opponent rules --seed 0 --start standard --output runs/pilot/videos/ppo_sortie.mp4
.venv/bin/python -m skyweave.cli pilot-video --policy rules --opponent rules --seed 0 --start standard --output runs/pilot/videos/rules_sortie.mp4
```

模型训练、评估和 WVR/BVR 联赛仍使用上文的 `wvr-tactics-train/eval`、`bvr-duel-train/eval` 与 `*-league-train`。新训练权重先放 `runs/`，必须经过独立种子与换边评测才进入 `artifacts/`。

连续 BFM 可选局部观测、ACE/纯追踪/提前量/高 Yo-Yo/混合对手，并从已有连续检查点继续课程：

```bash
.venv/bin/python -m skyweave.cli wvr-bfm-train --opponent-style pure --bc-steps 8192 --bc-epochs 20 --steps 8192 --output runs/pilot/wvr_bfm_stage1
.venv/bin/python -m skyweave.cli wvr-bfm-train --opponent-style mixed --init-checkpoint runs/pilot/wvr_bfm_stage1/checkpoints/best.pt --steps 8192 --output runs/pilot/wvr_bfm_stage2
.venv/bin/python -m skyweave.cli wvr-bfm-eval --checkpoint artifacts/ppo_wvr_bfm_sensor_v2.pt --episodes 32 --max-time 300 --soft-timeout 90 --soft-timeout-penalty 5

# 当前 v3：连续偏置提前量教师示范（2 Hz、300 s 硬上限、90 s 软预算只轻罚）
.venv/bin/python -m skyweave.cli wvr-bfm-train \
  --observation-schema continuous_local_v2 --steps 256 --seed 4401 \
  --bc-steps 131072 --bc-epochs 40 --bc-action-clip 0.99 \
  --expert-lead-offset-deg 15 --expert-speed 120 \
  --eval-episodes 64 --output runs/pilot/wvr_bfm_stage15_offset_bc131k
.venv/bin/python -m skyweave.cli wvr-bfm-eval \
  --checkpoint artifacts/ppo_wvr_bfm_sensor_v3.pt --episodes 64 \
  --opponent-style mixed --max-time 300 --soft-timeout 90 --soft-timeout-penalty 5
# 默认启用能量/高度包线保护；加 --no-energy-guard 可复现裸权重。

# 把连续 WVR BFM 与 BVR 王者组合为完整 Pilot
.venv/bin/python -m skyweave.cli pilot-lessons --policy bfm --opponent rules --weights artifacts --output runs/pilot/bfm_vs_rules
.venv/bin/python -m skyweave.cli pilot-video --policy bfm --opponent rules --weights artifacts --seed 0 --output runs/pilot/videos/bfm_sortie.mp4
# DAgger BVR v3 + 交接专项 WVR；完整链胜局低于 bfm，但纯 BVR 与单 WVR 更强
.venv/bin/python -m skyweave.cli pilot-lessons --policy bfm_v3 --opponent rules --weights artifacts --output runs/pilot/bfm_v3_vs_rules
.venv/bin/python -m skyweave.cli pilot-video --policy bfm_v3 --opponent rules --weights artifacts --seed 0 --output runs/pilot/videos/09_bfm_v3_handoff_chain_win.mp4
# 最强单 WVR 狗斗专家（199/5/45/71），用于视觉开局；完整连续链默认仍用 bfm
.venv/bin/python -m skyweave.cli pilot-video --policy wvr --opponent rules --weights artifacts --start visual --seed 3000000 --output runs/pilot/videos/10_wvr_handoff_v2_win.mp4
```

## 旧版演示的本地路径

这两段视频来自 [0025 联赛](../experiments/0025-model-vs-model-king-league.md)，不随仓库分发。0026 修正了 WVR 的回合初始化，同种子重跑可能得到不同结果。

| 场景 | 本地文件 | 种子 | 当时记录的终局 |
|---|---|---:|---|
| BVR | `artifacts/videos/demo_bvr_latest.mp4` | 800022 | 131 秒，蓝方 v3 胜红方 v2 |
| WVR | `artifacts/videos/demo_wvr_latest.mp4` | 700005 | 68.5 秒，红方 v3 胜蓝方 v2 |
