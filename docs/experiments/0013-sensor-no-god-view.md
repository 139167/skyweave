# 实验 0013：无上帝视角的雷达/RWR/视觉估计层

> 历史说明：本文的传感器评测使用旧主动雷达弹模型。当前默认已替换为半主动
> SARH 模型，结果见 [0015-semi-active-sarh-retrain.md](0015-semi-active-sarh-retrain.md)。

## 目标

实验 0012 的 BVR/WVR 全链仍然把目标真实位置、速度、姿态、能量和来袭导弹
制导状态输入策略，这相当于飞机的“上帝视角”。本轮把策略输入切换到显式
传感器估计，同时保持命中、伤害和边界判定仍由环境裁判真值完成。

验收原则：

1. 传感器模式下任何策略观测不得使用目标真值；
2. 未探测时目标相关通道必须中性化，不能通过隐藏特征泄漏真实几何；
3. 探测器输出必须具有物理含义：扫描周期、检测概率、噪声、外推/记忆；
4. RWR 只能提供告警、信号强度、接触年龄和粗方位，不能提供导弹精确距离、
   导引头锁定或数据链状态；
5. 所有训练/评测 checkpoint 记录 `observation_mode` 和 `sensor_config`；
6. 给出特权 vs 传感器的配对结果，接受负向退化并定位原因。

## 传感器模型

实现：`skyweave/core/sensors.py`。

### 机载雷达

| 项目 | 默认值 |
|---|---:|
| 雷达距离 / 万向节 | 120 km / ±60° |
| 扫描周期 | 2.0 s |
| 航迹 coast | 3.0 s |
| 检测概率 | `clamp(0.92 - 0.72 * (r/120)^2, 0.18, 0.92)` |
| notch 时检测概率 | ≤0.04 |
| 位置量测 σ | `120 + 12 * r_km` m |
| 速度量测 σ | `6 + 0.65 * r_km` m/s |
| 位置 / 速度滤波 α | 0.68 / 0.55 |

雷达只在扫描 tick 尝试检测；两次扫描之间使用估计速度外推，连续扫描失败且
超过 coast 时间后航迹失效。失效航迹只保留“最后已知位置”用于搜索记忆，目标
检测位和雷达锁定位置零，不把旧真值伪装成当前测量。

`SENSOR_BVR_OBSERVATION_NAMES` 替换了 7 个不可观测通道：

- `active_incoming_missile_count_norm` → `rwr_signal_strength_norm`
- `nearest_incoming_range_norm` → `rwr_emitter_bearing_norm`
- `incoming_closure_norm` → `rwr_contact_age_norm`
- `incoming_bearing_error_norm` → `rwr_launch_age_norm`
- `incoming_seeker_locked` → `rwr_launch_signal_strength_norm`
- `incoming_datalink_locked` → `radar_track_age_norm`
- `incoming_beam_quality` → `radar_track_quality_est`

其余目标相对量、角度、闭合速度、目标姿态、能量优势和拦截指引全部由雷达
估计航迹计算；未探测时归零/中性化。`info["policy_observation_uses_ground_truth_target"]`
明确标记为 `False`，真值仅作为裁判和日志保留。

### RWR

RWR 接收机输出：

- 敌方雷达照射/锁定告警；
- 导弹发射告警、信号强度（随距离接近增强并随距离变远衰减）；
- 接触年龄和发射告警年龄；
- 带 6° 方位噪声的粗方位。

它不读取导弹速度、导引头锁定、数据链锁定或精确距离。BVR 规则教师在传感器
模式下也只能用 RWR 强度决定释放干扰弹，并在失锁后用最后已知航迹方向搜索。

### 视觉航迹

| 项目 | 默认值 |
|---|---:|
| 目视距离 | 10 km |
| 位置量测 σ | `5 + 3 * r_km` m |
| 速度量测 σ | `1 + 0.6 * r_km` m/s |
| 位置 / 速度滤波 α | 0.95 / 0.90 |

WVR 的全部目标相对位置、速度、目标姿态、提前量、闭合速度和能量优势都由
视觉估计航迹计算，目标真值仍只用于子弹碰撞判定。无目视接触时目标相关 21
个通道归零，仅保留本机状态、上一动作和 RWR 告警。

早期版本使用较低滤波 α，导致高转弯率下估计速度严重滞后，传感器规则教师
仅 52%；修正延迟-噪声权衡后才进入训练。

## 训练与负向结果

旧特权策略在传感器输入上发生明显分布外失效：10 局整链仅 10% 胜、20% 阵亡、
0% 交接、70% 超时，说明不能用旧模型直接“假装无上帝视角”。

### 传感器 WVR

第一次使用特权规则教师生成标签、但给策略喂噪声观测，BC 训练后仅 40% 左右；
原因是标签与观测不对应。把教师也限制为视觉估计后重训，传感器 WVR 在独立
100 局评测中达到 **76%** 胜率、平均回报 +50.18；特权版本约 90%，差异
来自真实视觉量测噪声/估计延迟，而不是把真值偷偷放回输入。

产物：`artifacts/ppo_wvr_sensor.pt`，checkpoint 元数据为
`observation_mode="sensor"`。

### 传感器 BVR

传感器模式下的规则教师 50 局：胜率 44%、阵亡 40%、交接 10%，说明在噪声
航迹和 RWR 限制下 BVR 本身更难。BC/DAgger 阶段 20 局曾达到 45% 胜、40%
阵亡、10% 交接；继续 PPO 在部分阶段发生退化，因此保存并比较了多个
checkpoint，最终按 continuation-aware 验证回报选择
`artifacts/ppo_bvr_sensor.pt`。

这不是“传感器没影响”的结果。它说明当前传感器估计/滤波和 BVR 防御策略还
不足以在噪声观测下稳定达到特权性能，下一轮应做多模型滤波、传感器域随机化、
更强的防御/发射纪律与保守 PPO 更新，而不是倒回特权输入。

## 三组 100 局无上帝视角整链评测

设置：BVR 与 WVR 都使用各自训练 metadata 中的 sensor 配置；BVR 上限 360 s、
WVR 续战 150 s；评测期间两专家冻结。

评测产物：`artifacts/a2a_sensor_eval.json`。

| 组合 | 整场胜率 | 阵亡 | 互毁 | 超时 | 交接率 | 交接后 WVR 胜率 | 平均回报 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 特权 BVR + 特权 WVR（0012） | 72.7% | 21.0% | 3.0% | 3.3% | 46.7% | 100% | 123.41 |
| **传感器学习 BVR + 传感器 WVR** | **49.3%** | 40.3% | 0.3% | 10.0% | 8.0% | 100% | 42.82 |
| 传感器规则 BVR + 传感器 WVR | 51.0% | 37.0% | 0.3% | 11.7% | 11.7% | 93.3% | 51.52 |

传感器学习模型在 300 局中：

- BVR 直接胜率 41.3%，BVR 阶段阵亡 40.3%；
- 24 次交接由 WVR 专家全部转化为胜；没有交接后阵亡/超时；
- 平均发射 2.72 枚、导弹命中率 30.3%、chaff 诱骗 2.18 次/局；
- 平均整场耗时 202.4 s。

传感器规则基线略优于学习模型（+1.7 个百分点胜率、-3.3 阵亡），因此当前
学习传感器 BVR 尚未超过规则教师；这被保留为明确负结论，而不是选择性报告。

## 复现与测试

传感器训练：

```bash
./.venv/bin/python -m skyweave.cli train \
  --config configs/ppo_wvr_smooth_50k_seed0.json \
  --observation-mode sensor \
  --output runs/ppo_wvr_sensor_v3_50k

./.venv/bin/python -m skyweave.cli bvr-train \
  --config configs/ppo_bvr_continuation_40k_seed0.json \
  --observation-mode sensor \
  --output runs/ppo_bvr_sensor_bc_40k
```

传感器整链评测：

```bash
./.venv/bin/python -m skyweave.cli a2a-eval \
  --bvr-checkpoint artifacts/ppo_bvr_sensor.pt \
  --wvr-checkpoint artifacts/ppo_wvr_sensor.pt \
  --episodes 100 --seeds 20000 30000 40000 \
  --max-bvr-time 360 --max-wvr-time 150 \
  --output artifacts/a2a_sensor_eval.json
```

新增 6 个传感器测试覆盖：噪声差异、无探测中性化、RWR 禁用导弹真值通道、
WVR 视觉估计、无目视中性化、A2A 两阶段均标记为 sensor 且不含真值目标。

## 载机传感器视角复盘

`bvr-replay --view-aircraft blue|red` 可在同一真实对局中选择任一载机：

- `artifacts/videos/bvr_sensor_blue.mp4`：蓝方学习策略的固定方形 PPI 预览；
- `artifacts/videos/bvr_sensor_red.mp4`：红方规则对手的固定方形 PPI 预览；
- 同步附带所选载机遥测、估计误差、航迹质量、自身导弹遥测和本机事件流。

两段录像使用 seed 20006、同一传感器 checkpoint；画面不包含 3D 真值目标、
敌方导弹或敌方内部决策。传感器记录独立于策略模式：即使回放特权策略，也可用
双方“影子传感器”观察其机载视角，而不会把影子估计反馈给特权策略。

可点击切换全局/载机视角/载机传感器和蓝红载机、并按 DCS RDR ATTK/KLJ-7
信息内容重构的真正 B-scope 页面，是
`artifacts/viewer/bvr_interactive.html`；固定 MP4 仅为早期 PPI 预览。

## 结论

飞机现在不再拥有目标真值：BVR 依赖有限扫描/带噪雷达航迹、RWR 粗方位和
最后已知航迹；WVR 依赖带噪视觉估计和估计提前量；环境裁判仍使用真值只负责
物理结果。整链性能从特权 72.7% 降到 49.3%，说明感知层是下一阶段真正的瓶颈。

下一步优先做：

1. 多模型/粒子滤波与传感器域随机化，提升机动目标速度/姿态估计；
2. RWR 多威胁方位关联与更真实的主动导引头告警；
3. 在传感器噪声下重新设计 BVR 防御/发射纪律奖励，并用保守 PPO + 教师锚
   避免策略漂移；
4. 再做特权 vs 传感器配对消融，目标是缩小而不是掩盖感知差距。
