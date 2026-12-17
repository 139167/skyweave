# 仿真复盘视频

## 目标

复盘视频不是独立动画，而是直接回放真实仿真回合：每个画面都来自实际环境状态、策略动作和奖励记录。当前版本输出 3D 透视战术场景 + 关键概念 + 动作/决策依据。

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

- 3D 透视场景：定时相机、地面参考网格、垂直高度桩、双方 3D 航迹和朝向
- 3D 机炮包线球：本机高度水平环 + 两个垂直截面环，高度方向显示放大 2.5 倍
- 机炮点射 3D 曳光线（蓝/红实际开火时显示）
- 飞机机翼随真实滚转角倾斜，便于观察机动姿态
- 方向标：东/北/高度三轴投影
- 任务信息：仿真时间、策略、后端（3DoF/6DoF）和场景
- 阶段信息：`HEAD-ON MERGE` 与 `ENGAGED`
- 战术概念：距离、进入角、机炮提前量误差、目标方位角、闭合速度、能量优势、燃油、可开火状态、红方机炮威胁
- 飞机状态：高度、速度、航向
- 决策依据：航向/FPA/速度目标、规则技能与物理依据，或 PPO 学习策略说明
- 终止横幅：机炮包线达成、蓝方被击落、互毁、超时、高度损失等

## 依赖

- Python 侧：Pillow（在 `pyproject.toml` 的 `replay` extra 中）
- 系统侧：`ffmpeg`（需要 libx264）

## 命令

渲染 PPO 成功对局：

```bash
./.venv/bin/python -m skyweave.cli replay \
  --policy ppo \
  --checkpoint artifacts/ppo_wvr_bfm_10k.pt \
  --scenario wvr \
  --backend kinematic \
  --randomize \
  --seed 10022 \
  --fps 20 \
  --output artifacts/videos/wvr_bfm_3d.mp4 \
  --poster artifacts/videos/wvr_bfm_3d.png \
  --title "Skyweave | WVR BFM: Energy + Yo-Yo + Reactive Red | PPO 10k"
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

- 视频：[wvr_bfm_3d.mp4](../artifacts/videos/wvr_bfm_3d.mp4)
- 封面：[wvr_bfm_3d.png](../artifacts/videos/wvr_bfm_3d.png)

这是 `ppo_wvr_bfm_10k` 在“对头交汇 + 红方反制 + 能量管理 + 机炮弹道 + BFM”随机 WVR 场景、种子 10022 下的一次真实成功对局（49.5 秒，1280×720，20fps，H.264）。对局中高度变化 854.6 m、速度变化 69.3 m/s、9 次滚转方向变化，最终机炮命中。

## 后续扩展

1. 加入独立的侧视高度图和速度/能量曲线。
2. 支持可交互 3D 摄像机、Three.js/Unreal 渲染。
3. 输出多个对局并排对比（PPO vs 规则 vs 随机）。
4. 接入 Tacview/ACMI 格式，便于外部分析。
5. 在视频上叠加规则 Router 的反事实解释（例如“若导弹告警则切到 DEFENSIVE”）。

