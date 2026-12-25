# 模型与评测登记表

更新于 2026-12-25。传感器协议变化后，旧权重必须按状态使用。

> `artifacts/` 中的权重、评测 JSON、视频和 HTML 都是本地生成产物，
> 已被 `.gitignore` 排除，不随仓库提交。本表用于登记本地产物状态；
> 首次使用请参阅[训练、评估与回放命令](commands.md)。

## 连续 WVR BFM 候选（2026-12）

| 产物 | 结构 | 独立验证 | 状态 |
|---|---|---|---|
| `artifacts/ppo_wvr_bfm_sensor_v3.pt` + 能量包线保护 | 46 维局部战术传感器观测 / 3 维连续动作 / 185 m/s 降舵与 2600 m 拉起保护 | 标准独立 320 局：176 胜、9 负、45 互毁、90 超时；胜率 55.0%，阵亡率 2.8%。完整 100 架次：55 胜、25 负、15 互毁、5 超时，41 次交接后 WVR 击杀 | **当前连续 WVR / BFM 主候选**，`make_airman("bfm")` 默认启用保护。`--no-energy-guard` 可复现原权重裸策略。四项飞行课全部蓝胜，BVR→WVR 227 s 机炮击杀；完整架次 MP4 见 `runs/pilot/videos/08_full_pilot_bvr_to_wvr_win.mp4` |
| `artifacts/ppo_wvr_bfm_handoff_v2_v1.pt` | 同保护配置，BVR v2 交接状态 guard-aware PPO | 标准 320 局 **199 胜、5 负、45 互毁、71 超时**；胜率 62.2%、阵亡率 1.6%；54 个独立交接状态 33 胜、9 负、12 超时；v2 完整链 44 胜、14 超时 | **最强单 WVR 专家**，已接入 `make_airman("wvr")`；因完整链未超过55胜默认，不替换 `bfm`。视觉开局验证 MP4 `runs/pilot/videos/10_wvr_handoff_v2_win.mp4` |
| `artifacts/ppo_wvr_bfm_handoff_v3_v1.pt` | 同保护配置，BVR v3 交接状态续训权重 | 标准 320 局 **189 胜、5 负、45 互毁、81 超时**；BVR v3 完整链 46 胜、19 负、20 互毁、15 超时；BVR v2 链仅 48 胜、10 超时 | 标准 WVR 最强权重，已接入 `make_airman("bfm_v3")` 与 DAgger BVR v3 显式配对；`bfm` 默认仍使用完整链胜局更高的 v2 配对。详见 [0047](../experiments/0047-wvr-handoff-transfer.md) |
| `artifacts/ppo_wvr_bfm_handoff_mixed_v1.pt` | 同保护配置，BVR v2/v3 混合交接续训 | 103 个交接状态 55 胜、19 负、29 超时；标准 320 局仅 166 胜、104 超时；连续链均未超过默认 | 负结果候选，不晋升 |
| `artifacts/ppo_wvr_bfm_handoff_mixed_v2.pt` | 同上，从候选 A 再联合微调 | 103 个混合交接状态 61 胜、12 负、30 超时；标准 320 局 185 胜、5 负、85 超时；v2/v3 完整链仅 43/41 胜 | 不替换显式专家配对，保留为统一化研究候选 |
| `artifacts/ppo_wvr_bfm_sensor_v2.pt` | 31 维局部传感器观测 / 3 维连续动作 | 同一 320 局独立口径：115 胜、14 负、45 互毁、146 超时；胜率 35.9%，阵亡率 4.4%，128 局在 90 s 内解决 | 上一代低阵亡/低终结候选，保留作防守型对照；不再由 `make_airman("bfm")` 首选 |
| `artifacts/ppo_wvr_bfm_sensor_v1.pt` | 同上 | 混合对手 32 局 8 胜 0 负 4 互毁 20 超时；ACE 7 胜 1 负 | 上一代连续候选，保留作对照 |
| `artifacts/ppo_wvr_bfm_pure_v1.pt` | 同上 | 对纯追踪：32 局 11 胜、0 负、4 互毁、17 超时 | Stage1 课程检查点，作为 Stage2 初始化 |
| `artifacts/ppo_wvr_bfm_lead_v1.pt` | 同上 | 对 Lead：7 胜、1 负、4 互毁、20 超时（阵亡率 3.1%）；对混合：7 胜、1 负、4 互毁、20 超时 | Stage3 防守专项候选；比主候选更稳但更保守，不替换主候选 |

连续候选由 `wvr-bfm-train` 训练。v3 的对照、失败实验和可复现口径见[偏置提前量连续 BFM](../experiments/0043-lead-offset-bfm.md)，BVR 局部观测结果见 [BVR 局部观测与双侧自博弈](../experiments/0044-local-bvr-duel.md)，部署包线保护与交接训练见[连续 WVR 能量包线保护](../experiments/0045-wvr-energy-guard.md)，BVR DAgger v3 见 [BVR DAgger 续训](../experiments/0046-bvr-dagger.md)，交接迁移候选见 [BVR 交接状态到 WVR 的续训迁移](../experiments/0047-wvr-handoff-transfer.md)。这些是 3DoF 仿真和脚本对手成绩，不是《战争雷霆》真人评测。

## 0042 JSBSim v3 内环

[垂直速度反馈修复](../experiments/0042-altitude-feedback.md)把 `JSBSimF16FDM` 默认控制器改为 `v3`。`v3` 与 `v2` 使用相同增益和积分，但读取有效的 `velocities/h-dot-fps` 向上速度；旧 `legacy`、`v2` 保留用于归档复现。CLI 的 `--jsbsim-controller` 可选三者。两套 0042 档案位于 [heldout](../research/0042-feedback/heldout/manifest.json) 与 [regression](../research/0042-feedback/regression/manifest.json)，独立复算与重放一致。`v3` 尚未用新的独立日程确认，收敛速度仍偏慢。

## 0040 JSBSim 内环版本

[持续跟踪修复](../experiments/0040-controller-repair.md)没有改变任何学习权重。`JSBSimF16FDM` 当时将 `v2` 设为默认，0042 已改为 `v3`；`controller="legacy"` 可重现 0039。用 `validate-order-tracking --backend both --jsbsim-controller v2` 生成 0040 报告；`validate-order-tracking` 默认仍选择 `legacy` 以保持旧归档复现。[精简清单](../research/0040-controller/manifest.json)和[逐步观测](../research/0040-controller/observations.csv.xz)随仓库保存。`v2` 参数在公开 0039 日程上调过，新日程独立验证见 0041 与 0042。

## 0039 闭环指令跟踪基线

[连续改令闭环基线](../experiments/0039-closed-loop-tracking.md)没有训练或替换任何学习权重，使用现有 `KinematicFDM` 与 JSBSim `legacy` F-16 内环。用 `validate-order-tracking --backend both` 生成 `runs/validation/0039/tracking.json`。仓库保存[精简清单](../research/0039-tracking/manifest.json)、[逐步观测](../research/0039-tracking/observations.csv.xz)和独立复算脚本。3DoF 全部通过固定判据；JSBSim `legacy` 的持续跟踪和取消保持未通过，由 0040 的 `v2` 作为修复候选。

## 0033–0038 指令分类器档案

[独立复验与固定阈值](../experiments/0038-order-transfer.md)新增 107300–107319 共 80 份权重，位于 `runs/validation/0038/`。用 `audit-transfer` 评估 20 个联合训练模型，追加 `--check` 复核。[档案摘要和阈值](../research/0038-transfer/manifest.json)及[逐题观测](../research/0038-transfer/observations.csv.xz)随仓库保存。诊断阈值未接入 Pilot。

[记忆与分类层诊断](../experiments/0037-order-readout.md)复用 0036 新组的 20 份联合训练权重，未新增模型。使用 `audit-readout --output runs/validation/0037/diagnosis.json` 生成报告，追加 `--check` 复核。[逐题隐状态、原分数和判断](../research/0037-readout/observations.csv.xz)随仓库保存。

[观察窗口复测](../experiments/0036-order-windows.md)复用 0035 新组 40 份权重，另训练 106300–106319 共 80 份权重，保存在 `runs/validation/0036/new/`。两组的 `audit-windows` 报告在 `runs/validation/0036/` 下的 old 和 new 目录。仓库保留[权重与档案摘要](../research/0036-windows/sources.csv)。

[静默位置配对](../experiments/0035-order-timing.md)沿用 0033 的 52 份权重，新增 105300–105309 共 40 份权重，保存在 `runs/validation/0035/new/`。三个组的 `audit-timing` 结果分别存于 `runs/validation/0035/` 下的 main、extra、new 目录。仓库保留[权重和档案摘要](../research/0035-timing/sources.csv)。

[持续学习与旧科目复测](../experiments/0033-order-retention.md)使用离线 GRU 分类器。主实验与复测分别保存在 `runs/validation/0033/retention.json` 和 `runs/validation/0033/extra/retention.json`。每份报告关联同目录的 NPZ 权重，合计 52 份。使用 `verify-retention` 可重新判卷，使用 `audit-retention` 可检查其他八步历史。运行产物仅在本地保留。现有飞行策略及联赛排名未变化。

[长序列复核](../experiments/0034-order-recovery.md)复用以上权重。使用 `audit-recovery` 生成报告，追加 `--check` 重新评分并核对报告。本次通过 `--output` 分别保存到 `runs/validation/0034/recovery.json` 和 `runs/validation/0034/extra/recovery.json`。

## 0028–0029 WVR 观测兼容性

权重名称中的 v2、v3 表示模型迭代版本。两份既有权重 `ppo_wvr_tactics_v2.pt` 和 `ppo_wvr_league_v3_king.pt` 都采用 v2 观测。

| 观测版本 | 输入维度 | 适用范围 |
|---|---:|---|
| v2（默认） | 59 | 上述两份权重均使用此版本，含绝对航向信息 |
| [v3](../experiments/0028-wvr-observations.md) | 57 | 局部观测，已检查旋转和接触计时，未发布对应权重 |
| [v4](../experiments/0029-visual-memory.md) | 58 | 仅传感器模式，保留丢失接触前的目视方位，闭环效果待测 |

## 0027 WVR 固定控制回放

v3 和 v2 均沿用 59 维、9 选项的原权重。旋转开局时，两个模型各自的 32 个种子都出现过动作请求差异。
单独恢复绝对航向输入后，v3 的 1,159 次分歧中有 1,141 次消失，v2 的 1,249 次中有 1,241 次消失。
此项仅诊断请求差异，模型排名不变。详见[实验条件和旧输入限制](../experiments/0027-wvr-pilot.md)。

## 0026 独立配对复测

每项 32 对，均为 v3 对同项目的 v2。WVR 标准开局 22 胜、10 负、32 超时，
整体旋转 180° 后 24 胜、13 负、27 超时。前者全部红胜，后者全部蓝胜。
WVR 双机环境已修正首帧初始化，0025 的 WVR 成绩仅作历史记录。
BVR 11 胜、7 负、28 超时、18 次转入 WVR。权重未更新。
详见[同场换边与航向改令验证](../experiments/0026-validation.md)。

## BVR / 1v1

> **契约警告（0044）**：BVR 选项环境现支持 80 维 `bvr_local_v1` 与 82 维
> `bvr_world_v2` 观测 + 9 选项 + 名称/schema 校验。以下 81 维权重与当前加载器不兼容，不能直接加载；旧成绩仅作历史参考。

| 产物 | 维度 | 状态 | 对手/口径 | 备注 |
|---|---:|---|---|---|
| `artifacts/ppo_bvr_local_v3.pt` | 80 / 9 选项，`bvr_local_v1` | **当前纯 BVR 主候选** | 独立固定种子两套共 288 局：88 胜、5 负、101 转 WVR、94 超时；直接胜率 30.6%、阵亡率 1.7%、命中率 32.5%，aggressive 21 胜 | 由 v2 经两轮 DAgger（各 16384 状态）和保守 PPO 得到；`make_airman("ppo"/"auto")` 纯 BVR 首选。完整链只用 v3 时为 34 胜、19 负、20 互毁、27 超时，暂不用于 `bfm` 连续 Pilot |
| `artifacts/ppo_bvr_local_v2.pt` | 80 / 9 选项，`bvr_local_v1` | 连续 `bfm` Pilot 的 BVR 专家 / 纯 BVR 上一候选 | 同 288 局：84 胜、10 负、102 转 WVR、92 超时；直接胜率 29.2%、阵亡率 3.5%、命中率 31.0% | 4 倍发射类权重 BC。用于 185 m/s / 2600 m WVR 保护的连续链时，100 架次为 55 胜、25 负、15 互毁、5 超时；`make_airman("bfm")` 保留该 BVR 专家；MP4 见 `runs/pilot/videos/07_bvr_local_v2_win.mp4` |
| `artifacts/ppo_bvr_local_v1.pt` | 80 / 9 选项，`bvr_local_v1` | 纯 BVR 上一候选 | 同 288 局：73 胜、11 负、104 转 WVR、100 超时，直接胜率 25.4%、阵亡率 3.8%、命中率 27.2% | 32768 步、发射权重 1 倍。300 秒完整架次为 38 胜、37 负、14 互毁、11 超时，低于 v2；保留作对照，MP4 见 `runs/pilot/videos/06_bvr_local_v1_win.mp4` |
| `artifacts/ppo_bvr_league_v3_king.pt` | 82 / 9 选项，`bvr_world_v2` | 上一代模型对模型联赛王者 | 同 288 局：48 胜、13 负、118 转 WVR、109 超时，直接胜率 16.7%；自博弈蓝/红胜率 8.3%/30.2% | 保留作旧口径对照，不再由 `make_airman` 首选；局部观测自博弈复测把座位偏置基本消除，但固定对手直接胜率未超过新主候选 |
| `artifacts/ppo_bvr_duel_v2.pt` | 82 / 9 选项，`bvr_world_v2` | 上一代规则对手候选兼联赛初始王 | 同 288 局：54 胜、17 负、114 转 WVR、103 超时，直接胜率 18.8% | 旧 96 场规则对手曾记录 22.9% 直接胜；保留作历史对照 |
| `artifacts/ppo_bvr_duel_league_rwr_king.pt` | 81 | 旧契约参考王（不兼容） | 对旧 BVR 战术挑战者 4:2 | 0024 后不可加载；不得作为新口径王者引用 |
| `artifacts/ppo_bvr_tactical.pt` | 81 | 旧契约战术参考（不兼容） | 旧自博弈64场 | 告警下 92.1% notch、177 包箔条 |
| `artifacts/ppo_bvr_duel_league.pt` | 75 | 历史版本 | 旧 PD 规则 | 不能加载 |
| `artifacts/ppo_bvr_duel_selfplay.pt` | 75 | 历史版本 | 旧 S ARH 自博弈 | 当前环境不兼容 |
| `artifacts/ppo_bvr_missile.pt` | 53 | 历史主动弹 | 旧特权模型 | 主动弹语义已停用 |
| `artifacts/ppo_bvr_continuation.pt` | 88 | 历史 BVR→WVR 链 | 旧整链 WVR 交接 | 不能代表纯 BVR 直接战果 |
| `artifacts/ppo_bvr_sensor.pt` | 53 | 历史传感器基座 | 旧 360°/旧雷达 | 仅作迁移参考 |

评测：

- `artifacts/baseline_bvr_rwr_king_eval.json`：0024 改动前旧契约冻结基线
  （64 场）；
- `artifacts/bvr_duel_pilot_eval.json`、`bvr_duel_pilot_v2_eval.json`：
  0024 迭代审计（v1 暴露 NOTCH 87%/箔条 1.51 每发射；v2 修正后
  NOTCH 3.2%/BEAM 78.6%）；
- `artifacts/bvr_duel_expanded_best_eval.json`（候选
  `ppo_bvr_duel_v2.pt`，96 场）与 `..._final_eval.json`（同批最终权重）；
- `artifacts/bvr_league_v3_vs_initial_eval.json`（联赛王者 vs 初始王 v2，
  64 场）、`artifacts/bvr_league_v3_selfplay_eval.json`（冠军自博弈 48 场）；
- `artifacts/videos/bvr_league_v3_vs_initial.mp4`：蓝方联赛王者 vs 红方初始王
  v2 模型对模型复现（种子 800022，蓝胜 131 s）；
- `artifacts/videos/bvr_duel_expanded.mp4`：候选对 ace_crank 规则对手复现；
- `artifacts/bvr_tactical_eval.json`：旧契约 BVR 战术自博弈 64 场 + 告警审计；
- `artifacts/bvr_hard_league_eval.json`：新战术 vs 旧 RWR 王 64 场，
  旧王 4:2；
- `artifacts/bvr_hard_challenger_eval.json`：针对旧王的 PPO 挑战者 1:7，
  已拒绝；
- `artifacts/bvr_hard_pool_eval.json`：多场景双对手池课程，最佳净胜 0，
  最终 −3，已拒绝。

## WVR / BFM

> **兼容性提示**　[前向视场修正](../experiments/0023-forward-cone-non-omniscience.md)后，旧 360° 视觉下的胜率只作历史参考。使用前向视场的旧版 54 维、8 选项权重也无法由当前战术加载器读取。默认配置使用 59 维、9 选项，并校验选项名称和观测版本。

| 产物 | 维度/结构 | 状态 | 说明 |
|---|---|---|---|
| `artifacts/ppo_wvr_league_v3_king.pt` | 59 / 9 选项 | 历史联赛王者（0025） | 对 v2 逐局换种子，初始化修正前为 21 胜、15 负、28 超时，修正后为 18 胜、14 负、32 超时。另用同种子换边得到 22 胜、10 负、32 超时。见 [0026](../experiments/0026-validation.md) |
| `artifacts/ppo_wvr_tactics_v2.pt` | 59 / 9 选项 | 当前 WVR 行为候选兼联赛初始王（未单独称王） | 标准 100 场：胜 55%、阵亡 0%、超时 45%、重新捕获率 100%；防御开局 50 场：胜 98%、威胁破转 100%、命中率 27.2%；标准局仍偏超时且未用 BREAK |
| `artifacts/ppo_wvr_fov_tactics_v1.pt` | 54 / 8 选项 | 旧契约 FOV 基线（不兼容） | 0024 后不能加载；旧成绩 54.2% |
| `artifacts/ppo_wvr_sensor.pt` | 33 连续 | 旧360°传感器参考 | FOV 后对 smooth 2:3、对 hard_v2 全超时 |
| `artifacts/ppo_wvr_sensor_hard_v2.pt` | 54 残差 | 旧360°专门候选 | 曾对原王8:6；FOV 后不能直接部署 |
| `artifacts/ppo_wvr_sensor_pool_v4.pt` | 54 残差 | 旧360°多对手候选 | 对原王8:5、hard_v2 3:8，未晋升 |
| `artifacts/ppo_wvr_tactical_moe.pt` | 54 MoE | 旧360° MoE | 门控+连续BFM，FOV后失效 |
| `artifacts/ppo_wvr_smooth_best.pt` | 33 连续 | 历史高胜率参考 | 旧 90%+ 特权/360°统计，不可继续作为当前成绩 |

评测：

- `baseline_wvr_fov_v1_eval.json`：0024 改动前冻结基线（32 场）；
- `wvr_tactics_pilot_eval.json`、`wvr_tactics_expanded_eval.json`、
  `wvr_tactics_expanded_defensive_eval.json`：0024 候选审计（标准/防御）；
- `wvr_league_v3_vs_initial_eval.json`（联赛王者 vs 初始王 v2，64 场）、
  `wvr_league_v3_selfplay_eval.json`（冠军自博弈 48 场）；
- `videos/wvr_league_v3_vs_initial.mp4`：红方联赛王者 vs 蓝方初始王 v2
  模型对模型复现（种子 700005，红方击落蓝方 68.5 s）；
- `videos/wvr_tactics_expanded.mp4`：候选机炮命中复现（45.5 s）；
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

新增本地正式产物时必须同时：

1. 写对应 `*_eval.json`，明确对手、局数、种子和传感器条件；
2. 在本文件增加一行，写清维度/结构与状态；
3. 新模型未通过硬对手或公平传感器评测时，写“候选/已拒绝”，不得覆盖王者；
4. 废弃产物移动至 `artifacts/archive/` 或从默认 CLI 路径移除；
5. 不得用 `git add -f` 把权重、评测输出、视频或测试报告强制加入仓库。
