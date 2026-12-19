# 0017 — 分区扫描 PD 雷达、严格 SARH、2 弹限制与联赛王者迭代

## 参考与边界

本轮按用户指定的 R-27R/ER 使用约束重构半主动弹：

- DCS Su-27/Su-33 飞行手册明确写明 R-27R/ER 在整个飞行时间需要 STT 锁定，
  雷达从扫描转为单目标跟踪；本实现选择更严格的“中途一旦失去本机照射，
  导弹永久转弹道”语义，不再允许恢复照射后重新导引；
- 发射后雷达从 SEARCH 区扫进入 STT，导弹每个物理子步都检查本机是否仍存活、
  是否仍保持雷达锁定、射手到目标距离是否仍在数据链范围；
- 参考：[DCS Su-27 Flight Manual](https://www.digitalcombatsimulator.ch/upload/iblock/e28/DCS_Su33_FC3_Flight_Manual_EN.pdf)、
  [公开飞行手册 PDF](https://dl.icdst.org/pdfs/files3/2595bf28acca752983951da789e88031.pdf)。

这不是武器级工程手册复刻。地形高程、真实 PRF/bars、多目标 STT/TWS 切换和
电子对抗细节仍未建模，但本轮已经把这些行为从“布尔锁/全局雷达”细化成显式
状态机。

## 雷达模型

`SensorConfig` 与 `RadarSensor` 新增：

1. **分区扫描**：默认 6 个方位区块、2.0 s 全扇区扫描；天线只刷新当前跨过的
   区块，目标不在该区块时只用历史航迹外推；
2. **STT 单目标跟踪**：搜索测量质量达到阈值后进入 `stt`，天线按 0.5 s 重访，
   记录 `scan_mode / scan_block / track_quality`；
3. **PD 多普勒凹口**：目标相对雷达视线的径向速度落入凹口（默认 `|dot|≤0.28`，
   距离 ≥ 12 km）时，搜索检测概率压到 0.04，STT 质量衰减并在 1.5 s 驻留后
   脱锁；
4. **下视地面杂波**：目标低于载机且越低、高差越大，杂波越强；最高 72% 杂波
   同时降低检测概率、放大量测误差并压低跟踪质量；
5. **遥测**：`track_snapshot()` 暴露扫描模式、区块、跟踪质量、notch 驻留计时
   和杂波强度；交互复盘与视频 HUD 同步显示。

## SARH 与弹量

- `MissileState.radar_support_lost` 为不可逆断链锁存；只要一个子步没有本机
  连续照射，`guided` 永久为 false，后续只能按惯性/气动飞行直至命中或耗尽；
- 每架默认只携带 **2 枚**中距半主动弹；两枚耗尽后只能等待进入 10 km 内的
  WVR 交接；
- 最终结算不再“谁先死谁输/赢”。如果先死一方仍有在飞导弹，仿真继续；若该弹
  已转弹道且线性最近会合点仍在双倍杀伤半径外，才产生 `missile_harmless`
  事件并判定存活方安全；如果它随后命中，则记为互毁。

## 打法修正

严格的 1.5 s notch 脱锁使旧教案在 20–30 km 发射远界全部失效。教案把默认发射
窗口收窄到 DLZ 质量 ≥ 0.90 的近界 BVR；双方同时发弹时优先 crank 保持 STT，
一方转入 3-9 beam 则其 PD 凹口在 1.5 s 后切断对方照射。因为只有 2 枚弹，
不能再用无限补射覆盖早射失败。

## 迭代联赛

`train_selfplay_league()` 的正式两代流程：

1. 第一代独立训练两个双边自博弈候选 `g1_c0/g1_c1`；
2. 两候选红蓝换边对练 24 场，`g1_c1` 以 4:1 胜出成为王；
3. 第二代两个挑战者从 `g1_c1` 初始化，各微调 8,192 步；
4. 三角循环赛：`g2_c1` 对 `g2_c0` 3:1，对旧王 4:1；总战绩 7 胜 2 负，
   成为新王并保存为正式模型。

模型：[ppo_bvr_duel_league.pt](../../artifacts/ppo_bvr_duel_league.pt)；
完整联赛记录：[bvr_duel_league_eval.json](../../artifacts/bvr_duel_league_eval.json)。

## 96 场独立结果

新王在 96 场独立随机自博弈中：

| 指标 | 结果 |
|---|---:|
| BVR 直接决策率 | 10.4% |
| 蓝/红 BVR 直杀率 | 4.2% / 6.25% |
| 双方都发射 | 9.4% |
| 蓝/红发射率 | 45.8% / 52.1% |
| 蓝/红导弹命中率 | 14.8% / 15.2% |
| WVR 汇合率 | 26.0% |
| 互毁率 | 4.2% |
| 超时率 | 59.4% |
| 蓝/红照射支持比例 | 19.0% / 18.9% |
| 蓝/红选项切换 / 100 步 | 0.50 / 0.66 |

直杀率显著低于旧“无扫描/可重导引/4 枚弹”版本，这是物理约束收紧后的真实
退化，不应拿旧数字冒充。当前模型主要问题是对手精确 beam 时双方都避免在
无效窗口浪费仅有的两枚弹，导致较长时间超时；下一步需要真正的 F-pole /
多目标扫描与能量惩罚，而不是放宽弹量或重新加回 WVR 交接奖励。

## 新物理复盘

- [MP4](../../artifacts/videos/bvr_duel_league.mp4)：seed 50096。102.0 s 双方
  同时发射并保持 STT 照射；110.5 s 双方导弹被箔条诱骗；114.0 s 红弹失照转
  弹道；116.5 s 蓝弹命中红方。红方最后的弹道弹经 CPA 判定无法命中蓝方，
  产生 `missile_harmless` 后才以 `blue_win` 结束。
- [交互 HTML](../../artifacts/viewer/bvr_duel_league.html)：传感器页显示
  `SEARCH BLOCK / STT / PD NOTCH / LOOK-DOWN CLUTTER`，蓝红均可切换。

复现：

```bash
./.venv/bin/python -m skyweave.cli bvr-duel-league-train \
  --generations 2 --candidates 2 \
  --generation1-steps 20480 --iteration-steps 8192 \
  --bc-steps 16000 --bc-epochs 45 \
  --tournament-episodes 24 --final-eval-episodes 96 \
  --seed 131 --output runs/bvr_duel_league_v2
```
