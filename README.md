# Skyweave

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
> 当前 WVR 只有 FOV 重训基线 `artifacts/ppo_wvr_fov_tactics_v1.pt`，还没有通过
> 公平硬对手循环赛的最终王者；旧 WVR 权重只保留为历史/迁移参考。完整说明见
> [FOV 非全知修正](docs/experiments/0023-forward-cone-non-omniscience.md)。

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

常用训练/评测示例：

```bash
# 传感器 WVR 战术模型
./.venv/bin/python -m skyweave.cli wvr-tactics-train \
  --steps 12288 --bc-steps 12000 --output runs/wvr_tactics
./.venv/bin/python -m skyweave.cli wvr-tactics-eval \
  --checkpoint artifacts/ppo_wvr_fov_tactics_v1.pt --episodes 100

# BVR 自博弈与评估
./.venv/bin/python -m skyweave.cli bvr-duel-selfplay-train \
  --steps 16384 --bc-steps 16000 --output runs/bvr_duel
./.venv/bin/python -m skyweave.cli bvr-duel-eval \
  --checkpoint artifacts/ppo_bvr_tactical.pt --episodes-per-profile 24

# 4v4 共享战场
./.venv/bin/python -m skyweave.cli bvr-team-eval \
  --checkpoint artifacts/ppo_bvr_team4v4.pt --episodes 48
```

## 当前产物怎么认

正式产物只放在 `artifacts/` 根目录、`artifacts/videos/` 和
`artifacts/viewer/`；未被引用或已淘汰的历史权重移到 `artifacts/archive/`。

当前最重要的状态：

| 模块 | 当前有效/参考产物 | 状态 |
|---|---|---|
| BVR 1v1 硬对抗 | `artifacts/ppo_bvr_duel_league_rwr_king.pt` | 对当前 BVR 挑战者 4:2，暂列对比王 |
| BVR 战术候选 | `artifacts/ppo_bvr_tactical.pt` | 519 个持续发射告警步中 92.1% notch；硬对抗 2:4 未夺冠 |
| WVR FOV 基线 | `artifacts/ppo_wvr_fov_tactics_v1.pt` | 非全知重训起点；尚未通过硬对手循环赛 |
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
  replay/                  # 3D/交互复盘记录与渲染
  cli.py                   # 命令行入口
artifacts/                 # 正式模型、评测 JSON、视频、观看器
  archive/                 # 已淘汰/未引用历史产物
docs/                      # 架构、训练、实验与运维文档
  experiments/             # 按时间编号的实验与负结果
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

- [文档索引](docs/operations/documentation-index.md)
- [当前架构](docs/architecture.md)
- [训练协议](docs/training.md)
- [复盘系统](docs/replay.md)
- [模型登记表](docs/operations/model-registry.md)
- [工程结构与清理](docs/operations/project-layout.md)
- [最新 FOV 非全知修正](docs/experiments/0023-forward-cone-non-omniscience.md)
- [多场景强对手池](docs/experiments/0022-multiscenario-hard-pools.md)
- [BVR/WVR 战术重训](docs/experiments/0019-tactical-bvr-wvr-retrain.md)
- [SARH 连续照射与联赛](docs/experiments/0017-pd-radar-sarh-league.md)
- [旧版完整历史 README](docs/history/legacy-readme.md)

## 许可

Apache-2.0，见 [LICENSE](LICENSE)。
