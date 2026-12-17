# 仿真复盘视频

## 目标

复盘视频不是独立动画，而是直接回放真实仿真回合：每个画面都来自实际环境状态、策略动作和奖励记录。当前版本输出战术俯视图 + 关键概念 + 动作/决策依据。

## 数据记录

`skyweave.replay.record_episode` 记录每个决策区间：

- 起始/结束时间
- 本机与目标的起始/结束状态
- 归一化动作和物理 `FlightTarget`
- 规则 Router 的技能、置信度、依据和约束（规则策略时）
- 奖励及 `reward_terms`
- 结束时的战术概念和终止原因

渲染时在决策区间之间做线性插值，并重新用物理公式计算进入角、距离、闭合速度和能量优势，不直接平滑 HUD 数值。

## 渲染内容

- 战术地图：北向朝上、1 km 网格、目标与距离环、机炮包线圆、双方航迹和朝向
- 任务信息：仿真时间、策略、后端（3DoF/6DoF）和场景
- 战术概念：距离、进入角、目标方位角、闭合速度、能量优势、燃油、BVR/机炮包线
- 飞机状态：高度、速度、航向
- 决策依据：动作目标、规则技能与物理依据，或 PPO 学习策略说明
- 终止横幅：机炮包线达成、超时、高度损失等

## 依赖

- Python 侧：Pillow（在 `pyproject.toml` 的 `replay` extra 中）
- 系统侧：`ffmpeg`（需要 libx264）

## 命令

渲染 PPO 成功对局：

```bash
./.venv/bin/python -m skyweave.cli replay \
  --policy ppo \
  --checkpoint artifacts/ppo_wvr_100k_seed0.pt \
  --scenario wvr \
  --backend kinematic \
  --randomize \
  --seed 10004 \
  --fps 20 \
  --output artifacts/videos/wvr_ppo_seed10004.mp4 \
  --poster artifacts/videos/wvr_ppo_seed10004.png \
  --title "Skyweave | WVR Guns | PPO 100k | Seed 10004"
```

渲染规则策略（带 Router/技能依据）：

```bash
./.venv/bin/python -m skyweave.cli replay \
  --policy rule \
  --scenario wvr \
  --backend kinematic \
  --randomize \
  --seed 10004 \
  --output runs/replays/rule_wvr.mp4
```

渲染 JSBSim 6DoF 回合：

```bash
./.venv/bin/python -m skyweave.cli replay \
  --policy rule \
  --scenario wvr \
  --backend jsbsim \
  --output runs/replays/rule_jsbsim_wvr.mp4
```

## 当前示例

- 视频：[wvr_ppo_seed10004.mp4](../artifacts/videos/wvr_ppo_seed10004.mp4)
- 封面：[wvr_ppo_seed10004.png](../artifacts/videos/wvr_ppo_seed10004.png)

这是 `ppo_wvr_100k_seed0` 在随机 WVR 场景、种子 10004 下的一次真实成功对局（26 秒，1280×720，20fps，H.264）。

## 后续扩展

1. 加入侧视高度图和速度/能量曲线。
2. 支持 3D Three.js/Unreal 渲染，而不仅俯视战术图。
3. 输出多个对局并排对比（PPO vs 规则 vs 随机）。
4. 接入 Tacview/ACMI 格式，便于外部分析。
5. 在视频上叠加规则 Router 的反事实解释（例如“若导弹告警则切到 DEFENSIVE”）。

