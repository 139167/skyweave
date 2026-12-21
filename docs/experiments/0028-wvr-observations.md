# 0028 WVR 观测版本与旋转复测

[0027](0027-wvr-pilot.md) 发现旧模型的请求会随绝对航向改变。本轮固定控制，检查两个可单独验证的问题。场景整体旋转后，同一侧收到的局部观测是否一致？传感器持续看到目标时，输入中的接触时长是否与逐帧检测记录相符？

**32 个新种子共得到 3,840 对观测。** 新版在这批样本上通过了两项检查。实验没有加载模型，也没有比较胜率。

## 使用范围

这里的 v2、v3 是**观测版本**。[模型登记表](../operations/model-registry.md)中的 WVR v2 和联赛 v3 两份权重都使用 **v2 观测**。既有训练、评估、回放继续默认使用 v2。v3 可在单机 Gym 或双机环境中显式选择，原有选项权重和保存格式不能直接用于 57 维输入。

```python
from skyweave.core.wvr_tactics import WvrTacticsEnv
from skyweave.core.wvr_versus import WvrVersusEnv

gym_env = WvrTacticsEnv(observation_schema="v3")
obs, info = gym_env.reset(seed=982800)
assert obs.shape == (len(info["observation_names"]),) == (57,)

duel = WvrVersusEnv(observation_schema="v3")
duel.reset(seed=982800)
assert duel.observation_names == info["observation_names"]
blue = duel.tactic_observation(0)
red = duel.tactic_observation(1)
```

## 字段变化

| 含义 | v2，59 维 | v3，57 维 |
|---|---|---|
| 绝对航向 | `yaw_sin`、`yaw_cos` | 删除这两项 |
| 水平相对位置 | 北向、东向 | `relative_forward_horizontal_norm`、`relative_right_horizontal_norm` 沿本机航向和水平右侧投影，仍除以 120,000 米 |
| 视线角速度 | 角速度向量的负下向分量与北向分量 | `tactic_los_azimuth_rate_norm`、`tactic_los_elevation_rate_norm` 分别使用方位角与仰角的时间导数 |
| 连续接触 | 正常步长下 `tactic_track_age_norm` 一直为零 | `tactic_continuous_contact_norm` 从连续检测的首帧开始计时，除以 15 秒并截断到 1 |

方位角从北顺时针为正，仰角向上为正。用估计相对位置和相对速度计算瞬时导数，乘以决策步长，再分别除以航向和航迹倾角的最大步进量，截断至 [-1, 1]。水平距离小于 10⁻⁶ 米时方位导数无唯一定义，两项按约定返回零。测试用 128 组角度中心差分独立核对导数，另在 0°、37°、90°、180°、259° 检查单帧投影、符号与尺度。

传感器每次采样维护连续检测的起点。首帧、丢失、重获首帧和新架次开始时，持续时间均为零。重复读取或跳过策略读取不会改变计时。这个量与距上次看到目标的时间、最近一帧测量的新鲜程度分别记录。仅在特权调试模式下，目标始终已知，时长按回合经过时间计算。

## 协议与结果

从仓库根目录执行，使用项目的仿真依赖即可，无需下载权重。

```bash
.venv/bin/python -m skyweave.cli audit-wvr-observations \
  --seed 982800 --episodes 32 --max-time 30 \
  --output runs/validation/0028/observations.json
.venv/bin/python -m pytest
```

`wvr_observation_rotation_v1` 使用种子 982800 至 982831，标准开局和 3DoF 运动学后端。原场景和整体旋转 180° 的场景都保留视场、距离与跟踪滤波，只关闭视觉测量噪声。每个种子以 `seed ^ 0x28` 初始化独立随机源，每步为双方的三个归一化控制量分别在 [-0.25, 0.25] 均匀采样。两场景使用相同控制，观测不参与选动作。

每 0.5 秒在推进世界前比较双方各自的输入。两版读取同一份传感器样本，每侧每步算一对，任一特征绝对误差大于 `1e-5` 就算一对超差。另从原场景的每帧检测标志独立重建连续接触时长，按同一容差与实际输入比较。

| 指标 | v2 | v3 |
|---|---:|---:|
| 旋转后输入超差的观测对 | 1,315 | 0 |
| 跟踪时长大于零的样本 | 0 | 1,251 |
| 跟踪时长与独立计时不符的样本 | 1,251 | 0 |

原场景有 1,315 个可见样本，其中 64 个是连续检测的首帧。32 组的终局原因全部一致。两个版本都沿用旧环境丢失目标时清零基础观测的规则，2,525 个不可见样本也计入总数。样本在同一架次内相关。结论仅覆盖上述开环控制与半周旋转，不能外推到带噪声的闭环、任意场景或真实飞行。

## 兼容性回归

默认 v2 的 33 组轨迹摘要与 0027 重构前一致。重跑 0027 两份冻结模型的方向诊断，两份 JSON 与原报告逐字节一致。本轮全套 161 项测试通过。下一项需要单独检查带噪声时不同坐标系下的测量误差分布，不能直接要求两份独立噪声逐帧相等。
