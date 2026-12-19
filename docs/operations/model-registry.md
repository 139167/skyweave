# 模型与评测登记表

更新时间：2026-12-19。传感器协议变化后，旧权重必须按状态使用。

## BVR / 1v1

| 产物 | 维度 | 状态 | 对手/口径 | 备注 |
|---|---:|---|---|---|
| `artifacts/ppo_bvr_duel_league_rwr_king.pt` | 81 | 当前 BVR 硬对抗参考王 | 对 BVR 战术挑战者 4:2 | 旧 RWR 联赛权重；FOV 修正后仍需复评 |
| `artifacts/ppo_bvr_tactical.pt` | 81 | 战术挑战者/行为参考 | 自博弈64场；硬对抗2:4 | 519 个持续告警步中 92.1% notch；16场177包箔条 |
| `artifacts/ppo_bvr_duel_league.pt` | 75 | 历史版本 | 旧 PD 规则 | 当前 81 维环境不能直接加载 |
| `artifacts/ppo_bvr_duel_selfplay.pt` | 75 | 历史版本 | 旧 S ARH 自博弈 | 当前环境不兼容 |
| `artifacts/ppo_bvr_missile.pt` | 53 | 历史主动弹 | 旧特权模型 | 主动弹语义已停用 |
| `artifacts/ppo_bvr_continuation.pt` | 88 | 历史 BVR→WVR 链 | 旧整链 WVR 交接 | 不能代表纯 BVR 直接战果 |
| `artifacts/ppo_bvr_sensor.pt` | 53 | 历史传感器基座 | 旧 360°/旧雷达 | 仅作迁移参考 |

评测：

- `artifacts/bvr_tactical_eval.json`：新 BVR 战术自博弈 64 场 + 告警审计；
- `artifacts/bvr_hard_league_eval.json`：新战术 vs 旧 RWR 王 64 场，
  旧王 4:2；
- `artifacts/bvr_hard_challenger_eval.json`：针对旧王的 PPO 挑战者 1:7，
  已拒绝；
- `artifacts/bvr_hard_pool_eval.json`：多场景双对手池课程，最佳净胜 0，
  最终 −3，已拒绝。

## WVR / BFM

> **协议警告**：2026-12 的 FOV 修正后，以下旧 WVR 权重均为 360° 视觉下
> 训练，不能再引用旧胜率作为受限传感器部署成绩。

| 产物 | 维度/结构 | 状态 | 说明 |
|---|---|---|---|
| `artifacts/ppo_wvr_fov_tactics_v1.pt` | 54 / 8 选项 | 当前唯一 FOV 重训基线 | 对规则机 54.2%、0阵亡；公平对战仍95%+超时，未称王 |
| `artifacts/ppo_wvr_sensor.pt` | 33 连续 | 旧360°传感器参考 | FOV 后对 smooth 2:3、对 hard_v2 全超时 |
| `artifacts/ppo_wvr_sensor_hard_v2.pt` | 54 残差 | 旧360°专门候选 | 曾对原王8:6；FOV 后不能直接部署 |
| `artifacts/ppo_wvr_sensor_pool_v4.pt` | 54 残差 | 旧360°多对手候选 | 对原王8:5、hard_v2 3:8，未晋升 |
| `artifacts/ppo_wvr_tactical_moe.pt` | 54 MoE | 旧360° MoE | 门控+连续BFM，FOV后失效 |
| `artifacts/ppo_wvr_smooth_best.pt` | 33 连续 | 历史高胜率参考 | 旧 90%+ 特权/360°统计，不可继续作为当前成绩 |

评测：

- `wvr_fov_tactics_eval.json`：FOV 重训基线及旧模型非全知退化；
- `wvr_hard_league_eval.json`：旧360°公平循环赛；
- `wvr_hard_challenger_eval.json`、`..._v2_eval.json`：旧360°冻结王迭代；
- `wvr_pool_v4_eval.json`：旧360°多场景多对手池；
- `wvr_tactical_moe_eval.json`：旧360° MoE 标准/防御指标。

## 4v4 与 FFA

| 产物 | 状态 | 说明 |
|---|---|---|
| `artifacts/ppo_bvr_team4v4.pt` | 4v4 BVR 研究模型 | 共享八机世界、2弹/机；依赖延迟安全罩；FOV视觉回退修正后仍需重训复核 |
| `artifacts/ppo_ffa_residual.pt` | FFA 特权基线 | 68维混战观测，非受限传感器部署 |
| `artifacts/ppo_ffa_7g_specialist.pt` | FFA 7g专精 | 研究/对比用 |
| `artifacts/ppo_ffa_league.pt` | FFA 历史league | 可选举例 |

## 归档

`artifacts/archive/` 存放已不被代码或文档默认引用的历史模型/视频/观看器。
归档不是删除，只表示不应作为当前入口；需要追溯时仍可通过 Git 历史或归档
文件访问。

## 更新登记表规则

新增正式产物时必须同时：

1. 写对应 `*_eval.json`，明确对手、局数、种子和传感器条件；
2. 在本文件增加一行，写清维度/结构与状态；
3. 新模型未通过硬对手或公平传感器评测时，写“候选/已拒绝”，不得覆盖王者；
4. 废弃产物移动至 `artifacts/archive/` 或从默认 CLI 路径移除。
