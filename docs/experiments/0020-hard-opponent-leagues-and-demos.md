# 0020 — 难对手交叉联赛、淘汰结果与演示视频

## 为什么重测

上一轮 WVR “81%”是对内置 `ReactiveTargetPolicy`，BVR “23.4%”是同一模型
左右手互搏。这两个指标都不等于战胜独立强模型。本轮改为候选模型共享同一
物理/传感器环境、红蓝换边直接对抗，按真实直接胜场选王。

## WVR 公平传感器循环赛

`WvrVersusEnv` 使用一份共享 3-DoF `AirCombatWorld`，蓝红各有独立视觉噪声
序列；红蓝每局换边。参赛者：

- `moe`：本轮新训练的 WVR 战术 MoE；
- `old_sensor`：`ppo_wvr_sensor.pt`，旧传感器连续 BFM；
- `old_smooth`：`ppo_wvr_smooth_best.pt`，旧高胜率连续 BFM。

每对 64 场，结果见
[wvr_hard_league_eval.json](../../artifacts/wvr_hard_league_eval.json)：

| 对抗 | A 胜 | B 胜 | 超时 | 互毁 |
|---|---:|---:|---:|---:|
| WVR MoE vs old_sensor | 0 | **10** | 54 | 0 |
| WVR MoE vs old_smooth | 0 | **10** | 54 | 0 |
| old_sensor vs old_smooth | **10** | 3 | 51 | 0 |

结论：新 WVR 战术 MoE 是**失败挑战者**，没有夺冠。旧传感器连续模型
`ppo_wvr_sensor.pt` 以 20 胜 3 负成为当前 WVR 王。另做了专家替换消融：
把 MoE 攻击专家换成 `old_sensor`、扫描速度融合 0/0.25/0.4/0.55，24 场中
MoE 仍为 0 胜、4～7 负、17～20 超时，说明当前门控会破坏强连续 BFM 的
机炮追踪，而不是攻击专家不够强。这个候选必须回炉，不能上线冒充王者。

## BVR 硬对抗

新 `ppo_bvr_tactical.pt` 对上一任 `ppo_bvr_duel_league_rwr_king.pt`，
64 场红蓝换边、纯 BVR 原始策略、关闭安全罩：

- 新战术：2 次直接胜；
- 旧 RWR 王：4 次直接胜；
- 38/64 超时、20/64 汇合；
- 双方都发射 43/64；
- 新战术发射 46 次命中 3（6.5%），旧王发射 89 次命中 4（4.5%）。

结论：新模型导弹效率稍高但直接胜场更少，旧 RWR 王以 4:2 保住 BVR 王者。
完整记录：[bvr_hard_league_eval.json](../../artifacts/bvr_hard_league_eval.json)。

下一轮训练课程必须直接对 `old_sensor` / 旧 BVR 王采样，而不是继续只打规则
目标机；当前代码已提供 `WvrVersusEnv` 和 `evaluate_wvr_match`，可用于真正的
硬对手 PPO 迭代。

## 演示视频

这些是单场精选，只用于看战术执行，不代表总体胜率。

### WVR — 新 MoE 对内置规则目标机

- [WVR MoE seed 730000](../../artifacts/videos/wvr_tactical_moe.mp4)：59 s，
  `LEAD / PURE / HIGH_YOYO` 混合，机炮命中；不是对学习模型。
- [WVR High Yo-Yo seed 730001](../../artifacts/videos/wvr_high_yoyo.mp4)：
  62.5 s，展示角点速度与高 Yo-Yo 修正。

### BVR — 新战术对上一任 RWR 王（真实学习模型 vs 学习模型）

- [BVR hard match seed 990007](../../artifacts/videos/bvr_crossplay_hard.mp4)：
  154.5 s，新战术模型胜；双方各发射 1 枚并进入连续照射，共 13 包箔条。
- [BVR hard match seed 990054](../../artifacts/videos/bvr_hard_match_2.mp4)：
  178 s，新战术模型用 2 枚弹击败旧王；双方都发射并进入照射。

总体 64 场仍是旧王 4:2 占优，因此这两段只能证明新模型具备硬对抗能力，
不能证明它已经成为新王。
