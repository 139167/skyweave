# 实验 0012：BVR→WVR 端到端交接与续战价值对齐

> 历史说明：本文的 72.7% 模型基于旧主动雷达弹。当前默认已替换为半主动
> SARH 模型，结果见 [0015-semi-active-sarh-retrain.md](0015-semi-active-sarh-retrain.md)。

## 目标

实验 0011 已分别训练了 BVR 导弹专家和 90% 独立胜率的 WVR 机炮专家，但
`wvr_transition` 只是 BVR 的终点。本轮把两者接成一条真实可执行的全空战链：

- BVR 超视距阶段；
- 进入 10 km 且无未决导弹后继承全部飞机状态切换到 WVR；
- WVR 阶段继续使用 Guns/能量/姿态/红方反制；
- 以整场胜负而非阶段终点结算奖励；
- 每一步记录路由专家、模式、触发原因和信号。

本轮验收目标：

1. 无非法状态跳转，交接保留位置、速度、姿态、燃油、弹药和健康值；
2. 交接后 WVR 转化胜率至少 70%；
3. 完整空战胜率显著高于单独 BVR，并尽量不增加阵亡；
4. 路由器每一步可解释。

## 实现

### WVR 状态注入

`AirCombatEnv.reset_from_state()` 直接从 BVR 的两架 `AircraftState` 构造
`wvr_handoff` 场景并重置 `AirCombatWorld`，不会重新采样理想对头残局。旧的
`reset()` 完全不变，因此原 WVR 训练/评测协议保持兼容。

### 统一 A2A 管理器

`A2AEnv` 管理两个阶段：

- BVR 阶段接受 4 维动作，调用 `BVREnv`；
- WVR 阶段接受 3 维动作（也接受 4 维并忽略第 4 维），调用 `AirCombatEnv`；
- 联合观测固定 88 维：
  - `bvr__*`：53 维 BVR 专家输入；
  - `wvr__*`：33 维 WVR 专家输入；
  - `router__phase_bvr` / `router__phase_wvr`：阶段 one-hot；
  - 非活动专家的输入块全部清零，避免隐式信息泄漏。

`A2AEnv.global_observation()` 给未来单一联合策略使用；
`active_expert_observation()` 给当前冻结的层次专家使用。

### 交接条件和路由

交接必须同时满足：

- BVR 环境判定 `wvr_transition`；
- 双方存活；
- 距离 ≤10 km；
- 导弹列表中没有仍存活/未决导弹。

交接后的 WVR 预交汇门控：

- 当前闭合速度 >150 m/s：保留 WVR 训练时的 pre-merge 逻辑，先接近再激活
  机炮；
- 闭合速度 ≤150 m/s：直接激活机炮，避免已经分离或缓慢接近时永远等不到
  “交汇”。

`A2AEnv` 每步输出：

```json
{
  "selected_expert": "BVR / WVR",
  "tactical_mode": "INTERCEPT / DEFENSIVE / GUNS",
  "trigger": "guided_missile_inbound / bvr_to_wvr_handoff / ...",
  "reason": "可读的人话依据",
  "range_km": 0.0,
  "closure_mps": 0.0,
  "active_missiles": 0,
  "guided_incoming": 0
}
```

当前 BVR 专家本身包含 beam/notch/chaff 防御训练，因此有来袭弹时路由器记录
`selected_expert=BVR, tactical_mode=DEFENSIVE`，而不是假装存在一个尚未训练的
独立防御专家。未来拆分 DEFENSIVE option 后可保持同一路由接口。

### 统一奖励

各阶段原有连续/事件塑形保留并加前缀，例如：

- `bvr__radar_track`、`bvr__first_launch`、`bvr__missile_hit`、
  `bvr__defense_response`、`bvr__decoy`；
- `wvr__range`、`wvr__nose_alignment`、`wvr__gun_envelope`。

管理器删除两套阶段终局项：

- BVR：删除 `kill`、`death`、`timeout`、`wvr_transition`；
- WVR：删除原 `terminal`。

最后只添加一套 canonical full-game 终局奖励：

| 整场结果 | 奖励 |
|---|---:|
| `blue_win`（BVR 击毁或 WVR 机炮击毁） | +200 |
| `blue_loss`（BVR/WVR 被击毁或坠毁） | -200 |
| `mutual` | -100 |
| `timeout` | -50 |

这样可以分别统计“BVR 直接击杀”“交接后 WVR 击杀”“BVR 阵亡”“WVR 阵亡”，
但策略优化时使用同一套整场终局尺度。

## 零样本发现：交接价值错位

最初冻结实验 0011 的 BVR 模型与 WVR 模型，默认 WVR 续战 90 s。三组 100 局
结果：

- 学习 BVR+WVR：整场胜率 53.3%、阵亡 30.3%；
- 规则 BVR+WVR：整场胜率 40.3%、阵亡 22.7%、超时 32.7%。

学习模型交接后转化胜率 74.7%，但规则 BVR 更愿意进入 WVR。进一步检查发现：

1. 旧 BVR 训练把 `wvr_transition` 仅估值为 +0.25，而 BVR 直接击杀约 +140；
2. 下游 WVR 专家对学习 BVR 的交接实际有 98.5% 胜率；
3. 旧 BVR 的终局价值与真实下游收益严重错位，因此它过度追求 BVR 直接击杀，
   交接率只有 24%，阵亡率 30.3%。

### WVR 续战时间 sweep

交接时距离常常在 8–10 km，而原 WVR 独立训练从 4–6.5 km 开始。固定同一模型
和 seed 20000，只延长 WVR 续战预算：

| WVR 预算 | 整场胜率 | 交接后胜率 | 交接后超时/其他 | 整场超时 | 平均回报 |
|---:|---:|---:|---:|---:|---:|
| 90 s | 57% | 77.3% | 25.3% | 11% | 81.53 |
| 120 s | 60% | 90.9% | 9.1% | 8% | 89.30 |
| 150 s | 61% | 95.5% | 4.5% | 7% | 91.78 |
| 180 s | 61% | 95.5% | 4.5% | 7% | 91.76 |

收益在 150 s 饱和，因此默认续战预算定为 150 s。没有用无限延时掩盖交接状态
质量问题。

## 续战价值重训

按照下游 WVR 转化价值给 BVR 的交接终局奖励定为 **+180**：

- 下游整场胜 +200，观测转化约 98.5%，理论值接近 +196；
- 取 +180 作为保守折价，仍高于旧 BVR 直接击杀的约 +140；
- PPO γ 提升到 0.999，避免长回合把 200–300 s 后的交接价值过度折扣。

直接拿旧 BVR 权重追加大终局奖励的第一次尝试失败：无专家行为锚时策略漂移，
最终 20 局 BVR 胜率 20%、阵亡 50%、交接 0%，因此明确拒绝该 checkpoint。

最终采用：

- 从规则教师重新 BC 60 epochs + 一轮 DAgger 20 epochs；
- PPO 40k，行为克隆正则 0.3，学习率 1e-4；
- `configs/ppo_bvr_continuation_40k_seed0.json`；
- 最佳 checkpoint 按 continuation-aware 回报选择，而不是按纯 BVR 击杀率；
- 产物：`artifacts/ppo_bvr_continuation.pt`。

训练内 20 局（含 +180 交接奖励）：

- BC/DAgger 后：BVR 胜 35%、阵亡 30%、交接 20%，平均回报 +38.74；
- continuation-aware PPO 后：BVR 胜 25%、阵亡 20%、交接 55%、超时 0%，
  平均回报 +115.71。

注意此处的 BVR 胜率下降是价值函数变化后的预期取舍：模型把更安全、极高胜率
的 WVR 交接视为与直接击杀同等甚至更优的终局。

## 最终三组 100 局结果

设置：随机初始几何，BVR 上限 360 s，WVR 续战上限 150 s，冻结 WVR 专家。

| 组合 | 整场胜率 | 整场阵亡 | 互毁 | 超时 | 交接率 | 交接后 WVR 胜率 | 平均回报 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧 BVR + WVR | 59.0% | 30.3% | 4.0% | 6.7% | 24.0% | 98.5% | 80.56 |
| 规则 BVR + WVR | 67.0% | 22.7% | 4.3% | 6.0% | 52.0% | 87.8% | 98.80 |
| **续战价值 BVR + WVR** | **72.7%** | **21.0%** | **3.0%** | **3.3%** | 46.7% | **100.0%** | **123.41** |

续战价值模型的分解：

- 300 局中 BVR 直接胜 26.0%，BVR 阶段阵亡 21.0%；
- 140 次交接全部由 WVR 专家取得机炮胜，交接后阵亡/超时/互毁均为 0；
- 交接时平均距离 4.87 km、闭合 448.5 m/s、能量差 -576.6 m；
- 交接后平均 47.1 s 解决，整场平均耗时 211.1 s；
- 平均每局 BVR 发射 3.01 枚、命中率 17.6%、chaff 诱骗 3.23 次。

相对规则 BVR+WVR，整场胜率 +5.7 个百分点、阵亡 -1.7、超时 -2.7、平均回报
+24.6；相对旧 BVR+WVR，胜率 +13.7、阵亡 -9.3、平均回报 +42.9。

由于 WVR 冻结专家在 140 次真实 BVR 交接上达到 100% 转化，本轮没有微调旧
WVR checkpoint，避免为了层次评测破坏它原本约 90% 的独立 WVR 能力。

## 可复现命令与产物

最终层次评测：

```bash
./.venv/bin/python -m skyweave.cli a2a-eval \
  --bvr-checkpoint artifacts/ppo_bvr_continuation.pt \
  --wvr-checkpoint artifacts/ppo_wvr_smooth_best.pt \
  --episodes 100 --seeds 20000 30000 40000 \
  --max-bvr-time 360 --max-wvr-time 150 \
  --output artifacts/a2a_eval.json
```

产物：

- `artifacts/ppo_bvr_continuation.pt`：完整 BVR→WVR 链默认 BVR 模型；
- `artifacts/a2a_eval.json`：最终续战价值模型与规则基线的三组 100 局结果；
- `artifacts/a2a_eval_zero_shot.json`：旧 BVR 零样本交接对照；
- `configs/ppo_bvr_continuation_40k_seed0.json`：重训配置。

## 结论与下一步

BVR→WVR 已从“两个独立专家”变成同一条可审计的空战链，并且整场胜率/阵亡/
回报都超过规则 BVR+WVR 基线。关键结论是：**独立 BVR 最优不等于体系最优，
阶段终局奖励必须用下游专家价值重新标定。**

下一阶段应把 53/33 维静态特权观测替换为雷达/RWR/ECM 估计层，同时保持这次
已经验证的 router/reward/hand-off 契约不变，做“真值传感器 vs 估计传感器”
的配对消融。
