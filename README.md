# Skyweave

[当前进度、下一步与研究交接](TODO.md)

可解释的空战仿真、传感器感知、战术决策与多智能体训练平台。当前实现包含
3-DoF 快速训练后端、JSBSim F-16 接口、BVR/WVR 战术选项、半主动 SARH、
PD 雷达与 RWR、4v4 共享战场，以及可离线查看的复盘视频/交互观看器。

> **重要状态：2026-12 非全知视场修正**
>
> 所有视觉都必须同时满足前向 **60° 机头视场**与视觉距离；目标转出视锥或进入
> 六点盲区后，不再更新目标距离、速度、能量或机炮解。WVR 无视觉目标时也不会
> 从全局几何 RWR 回退。此前所有“360° 视觉”下得到的 WVR 胜率已经失效，不能
> 作为当前部署成绩。
>
> 当前 WVR 行为候选为 `artifacts/ppo_wvr_tactics_v2.pt`；模型对模型王者联赛
> 已产出 `artifacts/ppo_wvr_league_v3_king.pt` 与
> `artifacts/ppo_bvr_league_v3_king.pt`（0025），挑战者只对战冻结王者模型，
> 循环赛选王、冠军成为下一轮王者，不再用静态目标训练/评测。旧 WVR 权重只保留
> 为历史/迁移参考。完整说明见
> [FOV 非全知修正](docs/experiments/0023-forward-cone-non-omniscience.md) 与
> [模型对模型王者联赛](docs/experiments/0025-model-vs-model-king-league.md)。
>
> **0026 评估更新**　WVR 已修复跨局动作残留与首帧视觉采样。旧联赛成绩仅作历史记录。
> 同权重对打时，旋转开局会改变获胜阵营。详见[换边与旋转对照](docs/experiments/0026-validation.md)。
>
> **0027 双机 Pilot**　WVR 选项评估和回放已共用 Pilot 接口。重跑 0026 的 256 局，四份报告逐字节一致。
> 固定控制回放显示 v2、v3 的请求都对绝对航向敏感。详见[方向差异与复现方法](docs/experiments/0027-wvr-pilot.md)。
>
> **0028 观测版本**　新增可选的 57 维 WVR 局部观测。两份旧权重继续使用 59 维输入。
> 运行 `python -m skyweave.cli audit-wvr-observations` 可在无权重条件下复现[旋转和连续计时检查](docs/experiments/0028-wvr-observations.md)。
>
> **0029 目视记忆**　可选 v4 在丢失接触后保留本机状态和最后目视方位。
> 用 `python -m skyweave.cli audit-wvr-visual` 复现[跳帧读取与误差分解](docs/experiments/0029-visual-memory.md)。
>
> **0030 连续改令**　用 `python -m skyweave.cli validate-orders --backend both` 复现[改令、取消与双后端评分对照](docs/experiments/0030-flight-orders.md)。
> 同一段飞行按机上目标和发布方目标评分，航向误差的比较结果可能反转。
>
> **0031–0032 记忆实验**　[跨改令目视记录](docs/experiments/0031-visual-order-recall.md)比较不同记忆时限。
> [指令状态分类](docs/experiments/0032-order-state-probe.md)中，GRU 和一位显式状态都能通过配对检查。
>
> **0033 持续学习**　[新旧科目复测](docs/experiments/0033-order-retention.md)发现，两个直接微调的模型在取消生效当步出现退步。
> 用 `python -m skyweave.cli probe-retention` 生成档案，随后用 `verify-retention` 重新判卷。
>
> **0034 长序列复核**　[收令与静默期分开评分](docs/experiments/0034-order-recovery.md)后发现，两个联合训练模型在收令当步答对，随后在没有新消息时改变了判断。
> 用 `python -m skyweave.cli audit-recovery` 考核本地 0033 主档案，追加 `--check` 复核已有报告。
>
> **0035 静默位置**　[配对实验](docs/experiments/0035-order-timing.md)在 10 个新种子上观察到延迟错误净增 11 对，全部来自同一种子。
> [中文研究报告](docs/research/0035-timing/report.pdf)附逐题复查路径，运行 `python3 docs/research/0035-timing/check.py` 即可核对配对统计和曲线。
>
> **0036 观察窗口与恢复**　[20 个新种子的复测](docs/experiments/0036-order-windows.md)未复现预设的方向反转。
> [中文研究报告](docs/research/0036-windows/report.pdf)记录了持续到第 512 步的错误。运行 `python3 docs/research/0036-windows/check.py` 可复算。
>
> **0037 记忆与分类层**　[末条消息配对诊断](docs/experiments/0037-order-readout.md)发现，答案相同仍可能保留可读信息。5 个末步只答一类的模型中，1 个仅调阈值就能在留出历史上全对。
> [中文研究报告](docs/research/0037-readout/report.pdf)附精度检查，运行 `python3 docs/research/0037-readout/check.py` 可复算。

> **0038 独立复验**　[20 个新种子的跨时间检查](docs/experiments/0038-order-transfer.md)中，末步只答一类的两个模型均未完整读出末条消息。第 96 步固定的阈值在第 512 步均答对 0 对。
> [中文研究报告](docs/research/0038-transfer/report.pdf)附逐模型对照，运行 `python3 docs/research/0038-transfer/check.py` 可复算。

## 快速开始

环境由项目内 `.venv` 管理：

```bash
conda create -p ./.venv python=3.12 pip -y
chflags -R nohidden .venv
./.venv/bin/python -m pip install -e ".[all]"
```

运行演示与测试：

```bash
./.venv/bin/python -m skyweave.cli list-skills
./.venv/bin/python -m skyweave.cli demo --scenario wvr --steps 8
./.venv/bin/pytest
```

查看全部 CLI：

```bash
./.venv/bin/python -m skyweave.cli --help
```

## 最新模型对模型演示

- [BVR 最新联赛王 vs 初始王](artifacts/videos/demo_bvr_latest.mp4)：seed
  `800022`，131 秒，蓝方 `ppo_bvr_league_v3_king.pt` 击落红方
  `ppo_bvr_duel_v2.pt`，终局 `blue_win`。
- [WVR 最新联赛王 vs 初始王](artifacts/videos/demo_wvr_latest.mp4)：
  seed `700005`，68.5 秒，红方 `ppo_wvr_league_v3_king.pt` 击落蓝方
  `ppo_wvr_tactics_v2.pt`，终局 `blue_shot_down`。

两段均为双方学习模型、共享真实物理世界与前向传感器限制，不是对静态脚本
目标机的视频。

常用训练/评测示例：

```bash
# 传感器 WVR 战术模型
./.venv/bin/python -m skyweave.cli wvr-tactics-train \
  --steps 98304 --bc-steps 20000 --output runs/wvr_tactics_expanded
./.venv/bin/python -m skyweave.cli wvr-tactics-eval \
  --checkpoint artifacts/ppo_wvr_tactics_v2.pt --episodes 100
./.venv/bin/python -m skyweave.cli wvr-tactics-replay \
  --checkpoint artifacts/ppo_wvr_tactics_v2.pt --seed 730000 \
  --output artifacts/videos/wvr_tactics_expanded.mp4

# BVR 选项训练、评估与回放
./.venv/bin/python -m skyweave.cli bvr-duel-train \
  --steps 102400 --bc-steps 24000 --output runs/bvr_duel_expanded
./.venv/bin/python -m skyweave.cli bvr-duel-eval \
  --checkpoint artifacts/ppo_bvr_duel_v2.pt --episodes-per-profile 24
./.venv/bin/python -m skyweave.cli bvr-duel-replay \
  --checkpoint artifacts/ppo_bvr_duel_v2.pt --no-self-play \
  --opponent-profile ace_crank --seed 30008 \
  --output artifacts/videos/bvr_duel_expanded.mp4

# 模型对模型王者联赛、头对头匹配与模型对模型回放
./.venv/bin/python -m skyweave.cli wvr-league-train \
  --initial-king-checkpoint artifacts/ppo_wvr_tactics_v2.pt \
  --generations 2 --candidates 2 --steps 16384 \
  --output runs/wvr_league_v3
./.venv/bin/python -m skyweave.cli wvr-tactics-match \
  --checkpoint-a artifacts/ppo_wvr_league_v3_king.pt \
  --checkpoint-b artifacts/ppo_wvr_tactics_v2.pt --episodes 64
./.venv/bin/python -m skyweave.cli bvr-duel-league-train \
  --initial-king-checkpoint artifacts/ppo_bvr_duel_v2.pt \
  --generations 2 --candidates 2 --iteration-steps 4096 \
  --output runs/bvr_league_v3
./.venv/bin/python -m skyweave.cli bvr-duel-match \
  --checkpoint-a artifacts/ppo_bvr_league_v3_king.pt \
  --checkpoint-b artifacts/ppo_bvr_duel_v2.pt --episodes 64
./.venv/bin/python -m skyweave.cli wvr-tactics-replay \
  --checkpoint artifacts/ppo_wvr_tactics_v2.pt \
  --opponent-checkpoint artifacts/ppo_wvr_league_v3_king.pt \
  --seed 700005 --output artifacts/videos/wvr_league_v3_vs_initial.mp4
./.venv/bin/python -m skyweave.cli bvr-duel-replay \
  --checkpoint artifacts/ppo_bvr_league_v3_king.pt \
  --opponent-checkpoint artifacts/ppo_bvr_duel_v2.pt --seed 800022 \
  --output artifacts/videos/bvr_league_v3_vs_initial.mp4

# 4v4 共享战场
./.venv/bin/python -m skyweave.cli bvr-team-eval \
  --checkpoint artifacts/ppo_bvr_team4v4.pt --episodes 48
```

## 当前产物怎么认

> **生成产物不进入 Git。** `artifacts/` 与 `runs/` 都被 `.gitignore` 忽略；
> 模型权重、评测 JSON、MP4、截图、交互 HTML 和训练日志只保存在本地。
> 仓库只包含源码、配置、测试、脚本和文档；下文 `artifacts/...` 路径表示本地
> 生成/下载位置，不在远端仓库中。

正式产物只放在 `artifacts/` 根目录、`artifacts/videos/` 和
`artifacts/viewer/`；未被引用或已淘汰的历史权重移到 `artifacts/archive/`。

当前最重要的状态：

| 模块 | 当前有效/参考产物 | 状态 |
|---|---|---|
| BVR 联赛王者 | `artifacts/ppo_bvr_league_v3_king.pt` | 模型对模型联赛冠军；对初始王 v2 64 场 8-8 持平、超时 26.6%、融合 48.4%；视频 `videos/bvr_league_v3_vs_initial.mp4` |
| BVR 行为候选 | `artifacts/ppo_bvr_duel_v2.pt` | 新 82维契约；直接胜 22.9%、支持比 32.4%、箔条 0.773/发射；阵亡 6.25%；联赛初始王 |
| BVR 旧契约参考 | `artifacts/ppo_bvr_duel_league_rwr_king.pt` 等 | **81 维旧契约，新加载器不兼容** |
| WVR 联赛王者 | `artifacts/ppo_wvr_league_v3_king.pt` | 0025 历史冠军。0026 配对复测对 v2 为 22 胜、10 负、32 超时，有明显方向差异。旧视频 `videos/wvr_league_v3_vs_initial.mp4` |
| WVR 行为候选 | `artifacts/ppo_wvr_tactics_v2.pt` | 新 59维/9选项；标准胜 55% 超时 45%，防御开局胜 98%；联赛初始王 |
| WVR 旧 FOV 基线 | `artifacts/ppo_wvr_fov_tactics_v1.pt` | **54维/8选项旧契约，新加载器不兼容** |
| WVR 旧王者 | `artifacts/ppo_wvr_sensor.pt` 等 | **360° 视觉下训练，FOV 后成绩失效** |
| 4v4 研究模型 | `artifacts/ppo_bvr_team4v4.pt` | 共享八机世界；依赖延迟安全罩，FOV 修正后仍需重测/重训 |
| FFA 特权基线 | `artifacts/ppo_ffa_residual.pt` | 多机研究基线，不是受限传感器部署权重 |

完整清单、输入维度和废弃原因见
[模型登记表](docs/operations/model-registry.md)。

## 工程结构

```text
skyweave/                  # 安装包
  core/                    # 世界、FDM、导弹、传感器、BVR/WVR/FFA 环境
  training/                # PPO、BC/DAgger、选项策略、硬对手课程
  evaluation/              # 双机 Pilot、配对评估与独立验证实验
  replay/                  # 3D/交互复盘记录与渲染
  cli.py                   # 命令行入口
artifacts/                 # 正式模型、评测 JSON、视频、观看器
  archive/                 # 已淘汰/未引用历史产物
docs/                      # 架构、训练、实验与运维文档
  experiments/             # 按时间编号的实验与负结果
  research/                # 研究纲领与专题记录
  operations/              # 目录、模型登记、清理与文档索引
  history/                 # 旧版长 README
configs/                   # 可复现训练配置
tests/                     # 单元与集成测试
runs/                      # 被 .gitignore 忽略的本地训练输出
scripts/                   # 清理等维护脚本
```

目录职责、命名规则、产物生命周期见
[工程结构与维护](docs/operations/project-layout.md)。

## 文档入口

- [战斗机飞行员智能研究纲领](docs/research/roadmap.md)
- [独立复验与固定阈值](docs/experiments/0038-order-transfer.md)
- [记忆与分类层诊断](docs/experiments/0037-order-readout.md)
- [观察窗口与错误持续时间](docs/experiments/0036-order-windows.md)
- [静默位置与首次错误](docs/experiments/0035-order-timing.md)
- [收令、恢复与静默期错误](docs/experiments/0034-order-recovery.md)
- [持续学习与旧科目复测](docs/experiments/0033-order-retention.md)
- [指令状态分类与记忆对照](docs/experiments/0032-order-state-probe.md)
- [跨改令目视记录](docs/experiments/0031-visual-order-recall.md)
- [连续改令与两种评分口径](docs/experiments/0030-flight-orders.md)
- [WVR 目视记忆与滤波误差](docs/experiments/0029-visual-memory.md)
- [WVR 观测版本与旋转复测](docs/experiments/0028-wvr-observations.md)
- [双机 Pilot 接口与 WVR 方向差异](docs/experiments/0027-wvr-pilot.md)
- [同场换边与航向改令验证](docs/experiments/0026-validation.md)
- [文档索引](docs/operations/documentation-index.md)
- [当前架构](docs/architecture.md)
- [训练协议](docs/training.md)
- [复盘系统](docs/replay.md)
- [模型登记表](docs/operations/model-registry.md)
- [工程结构与清理](docs/operations/project-layout.md)
- [模型对模型王者联赛](docs/experiments/0025-model-vs-model-king-league.md)
- [战术行为修正与重训](docs/experiments/0024-tactical-behavior-v2.md)
- [FOV 非全知修正](docs/experiments/0023-forward-cone-non-omniscience.md)
- [多场景强对手池](docs/experiments/0022-multiscenario-hard-pools.md)
- [BVR/WVR 战术重训](docs/experiments/0019-tactical-bvr-wvr-retrain.md)
- [SARH 连续照射与联赛](docs/experiments/0017-pd-radar-sarh-league.md)
- [旧版完整历史 README](docs/history/legacy-readme.md)

## 许可

Apache-2.0，见 [LICENSE](LICENSE)。
