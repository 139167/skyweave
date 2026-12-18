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
  --checkpoint artifacts/ppo_wvr_smooth_best.pt \
  --scenario wvr \
  --backend kinematic \
  --randomize \
  --seed 10011 \
  --fps 20 \
  --output artifacts/videos/wvr_smooth_3d.mp4 \
  --poster artifacts/videos/wvr_smooth_3d.png \
  --title "Skyweave | WVR Smooth Policy (Action History) | DAgger+PPO"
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

- 视频：[wvr_smooth_3d.mp4](../artifacts/videos/wvr_smooth_3d.mp4)
- 封面：[wvr_smooth_3d.png](../artifacts/videos/wvr_smooth_3d.png)

这是 `ppo_wvr_smooth_best` 在随机 WVR 场景、种子 10011 下的一次真实成功对局（51.0 秒，1280×720，20fps，H.264）。对局中高度变化 175.1 m、速度变化 47.5 m/s、2 次滚转方向变化、2 次点射，最终机炮命中。

## 4 机 FFA 3D 复盘

FFA 复盘记录四架飞机的真实状态、动作、目标、奖励和所有机炮事件。渲染器使用
跟随存活机群的自适应 3D 透视相机，显示：

- 四机 3D 轨迹、机翼朝向、速度/高度和存活状态；
- 独立对手角色（`REACTIVE` / `BFM`）和各自击杀数；
- 学员当前目标、目标锁定原因、距离、进入角、提前量、能量和机炮射击解；
- 所有飞机的开火曳光线、命中/击毁事件和最终胜负；
- 逐步奖励、累计奖励和时间进度。

```bash
./.venv/bin/python -m skyweave.cli ffa-replay \
  --checkpoint artifacts/ppo_ffa_residual.pt \
  --seed 10023 \
  --fps 10 \
  --output artifacts/videos/ffa_residual_3d.mp4 \
  --poster artifacts/videos/ffa_residual_3d.png \
  --title "Skyweave | 4-Way FFA | Win-Focused Residual BFM"
```

当前示例：

- 视频：[ffa_residual_3d.mp4](../artifacts/videos/ffa_residual_3d.mp4)
- 封面：[ffa_residual_3d.png](../artifacts/videos/ffa_residual_3d.png)

该回合（seed 10023）持续 44.0 秒，通用残差模型完成 2 次击杀并成为最后存活者，
最终回报 638.4；视频为 1280×720、10 fps、455 帧（45.5 秒，含 1.5 秒定格）。

## 选择载机查看机载传感器

推荐使用带按钮的离线交互观看器：

```bash
./.venv/bin/python -m skyweave.cli bvr-viewer \
  --checkpoint artifacts/ppo_bvr_sensor.pt \
  --seed 20006 \
  --output artifacts/viewer/bvr_interactive.html
```

打开 `artifacts/viewer/bvr_interactive.html` 后可点击 `全局 / 载机视角 /
载机传感器` 与 `蓝方载机 / 红方载机`，并有暂停、倍速和时间轴。传感器页按
F/A-18C `RDR ATTK` 与 JF-17 KLJ-7 文档重构为 B-scope：横轴 ATA、纵轴距离，
显示 TWS/LOCK、量程、扫描周期、trackfile、估计 Mach/高度/Vc/高差/航迹角、
LAR、σ/age/quality；未建模的 bars/PRF/DT2/MSI 明确显示 N/A。研究依据见
[0014-radar-page-content-research.md](experiments/0014-radar-page-content-research.md)。

下方 MP4 是早期固定传感器页预览，不能点击切换；交互观看器取代其作为主演示。

`bvr-replay --view-aircraft blue|red` 不再绘制全局真值目标/导弹，而是把主画面
换成所选载机的机载传感器工作站：

- 航向向上的 120 km **方形雷达 B-scope**、方形距离门/网格、边界罗盘、
  航迹位置/速度领先线、估计误差圈；
- 锁定框、航迹来源（radar/visual/memory）、航迹年龄、质量、位置/速度 σ；
- RWR 外环：照射、锁定、发射告警、信号强度与含噪粗方位；
- 本机遥测、本机发射导弹遥测；
- 只包含该机可知事件的 cockpit event feed（如 OWN LAUNCH、RWR MISSILE
  LAUNCH WARNING、RADAR TRACK LOST），不显示对手内部发射/诱骗/制导状态；
- 无当前航迹时只显示合法的“最后已知位置”，不显示真实目标或真实导弹。

选中蓝方：

```bash
./.venv/bin/python -m skyweave.cli bvr-replay \
  --checkpoint artifacts/ppo_bvr_sensor.pt \
  --seed 20006 --view-aircraft blue \
  --output artifacts/videos/bvr_sensor_blue.mp4 \
  --poster artifacts/videos/bvr_sensor_blue.png
```

选中红方（同一场真实对局）：

```bash
./.venv/bin/python -m skyweave.cli bvr-replay \
  --checkpoint artifacts/ppo_bvr_sensor.pt \
  --seed 20006 --view-aircraft red \
  --output artifacts/videos/bvr_sensor_red.mp4 \
  --poster artifacts/videos/bvr_sensor_red.png
```

当前示例：

- 蓝方载机：[bvr_sensor_blue.mp4](../artifacts/videos/bvr_sensor_blue.mp4)
- 红方载机：[bvr_sensor_red.mp4](../artifacts/videos/bvr_sensor_red.mp4)
- 封面：[bvr_sensor_blue.png](../artifacts/videos/bvr_sensor_blue.png)、
  [bvr_sensor_red.png](../artifacts/videos/bvr_sensor_red.png)

同一 seed 20006 的 SARH 对局持续 154 秒；红方在 38.5 s 和 113.5 s 两次发射
半主动弹，蓝方均曾以 notch 使制导中断，红方恢复照射后第二枚导弹在 154 s
命中。录像以双方各自传感器画面展示 120 km 锁定、RWR 告警与 `M1:ILLUM`
照射状态，不向任一方展示目标真值。

## 后续扩展

1. 加入可暂停/切换载机的实时传感器工作站；当前通过 CLI 参数选择并渲染蓝/红独立视频。
2. 支持可交互 3D 摄像机、Three.js/Unreal 渲染。
3. 输出多个对局并排对比（PPO vs 规则 vs 随机）。
4. 接入 Tacview/ACMI 格式，便于外部分析。
5. 在视频上叠加规则 Router 的反事实解释（例如“若导弹告警则切到 DEFENSIVE”）。

