# Skyweave

Skyweave 是一个研究模拟飞行员的 Python 平台。它把飞行动力学、机上传感器、战术决策和回放记录放在同一套仿真中，用于研究飞行员如何执行连续指令、参与空中对抗和团队协作。

[当前进度与待办](TODO.md) · [研究纲领](docs/research/roadmap.md) · [实验索引](docs/operations/documentation-index.md) · [模型登记](docs/operations/model-registry.md)

## 快速开始

所有命令都在仓库根目录运行。支持 Python 3.11 至 3.13。首次使用可用 Conda 创建项目环境，已有环境可跳过创建步骤。

```bash
conda create -p ./.venv python=3.12 pip -y
.venv/bin/python -m pip install -e ".[all]"
```

### 运行一次仿真

下面的演示无需模型权重。每个决策步会打印所选技能、目标和判断依据。

```bash
.venv/bin/python -m skyweave.cli list-skills
.venv/bin/python -m skyweave.cli demo --scenario wvr --steps 8
```

### 检查连续改令

在运动学和 JSBSim 两个后端执行七项单项或组合机动、即时与延迟改令、取消保持、迟到旧令和重置检查。结果写入 `runs/validation/0039/tracking.json`。默认 `--jsbsim-controller legacy` 重现 0039；传入 `v2` 运行 0040 的持续跟踪修复。[0040 实验记录](docs/experiments/0040-controller-repair.md)列出新旧内环的稳定、持续保持与评分对照。

```bash
.venv/bin/python -m skyweave.cli validate-order-tracking --backend both --jsbsim-controller v2
```

### 复算最新研究结果

只需 Python 3.11+ 标准库，无需安装项目依赖或下载权重。脚本从仓库内的逐步记录复算 4,800 条状态、58 条消息事件、40 次命令评估和 4 个保持窗口。

```bash
python3 docs/research/0040-controller/check.py
```

### 查看命令与运行测试

```bash
.venv/bin/python -m skyweave.cli --help
.venv/bin/python -m pytest --tb=short --show-capture=no
```

## 当前进展

| 研究方向 | 已验证的结果 | 仍需验证 |
|---|---|---|
| 连续改令 | [0039](docs/experiments/0039-closed-loop-tracking.md) 暴露 JSBSim 持续漂出；[0040](docs/experiments/0040-controller-repair.md) 新 `v2` 七项机动持续稳定、取消保持通过，延迟日程 3/4 条稳定。 | [0041 计划](TODO.md)用未参与调参的新日程独立复核，并接入连续架次；参数调优日程不能当作留出验证。 |
| 指令记忆 | [0038 独立复验](docs/research/0038-transfer/report.pdf)中，20 个新模型里有 2 个在末步只答“无任务”。这 2 个都未通过完整读出和跨时间检查。 | 离线分类无法证明闭环能力。确定的任务状态继续由显式规则维护。 |
| 视距内对抗（WVR） | [换边与旋转复测](docs/experiments/0026-validation.md)发现获胜阵营受开局朝向影响。[双机 Pilot](docs/experiments/0027-wvr-pilot.md) 已用于冻结策略的评估和回放。 | [v4 目视记忆](docs/experiments/0029-visual-memory.md)的闭环表现待测。旧联赛成绩仅供历史参考。 |
| 超视距对抗（BVR）与团队 | 已有双机对抗、[跨阶段交接原型](docs/experiments/0012-bvr-wvr-handoff.md)和 [4v4 共享战场](docs/experiments/0018-rwr-tiers-and-team-bvr.md)。 | 跨阶段连续性与团队局部观测仍需独立复测。 |

**视场限制**　默认视觉要求目标在可见距离内，且目标方向与机头的夹角不超过 60°。目标转出视场后停止更新视觉测量。早期 360° 视觉下的胜率不适用于当前规则。详见[前向视场修正](docs/experiments/0023-forward-cone-non-omniscience.md)。

## 训练、回放与档案

[常用命令](docs/operations/commands.md)包含从头训练、评估、生成视频和使用已有权重进行对局的示例。加载旧模型前请核对[观测维度和选项版本](docs/operations/model-registry.md)。

| 位置 | 内容 | 获取方式 |
|---|---|---|
| `docs/research/` | 中文报告、逐题数据和独立复算脚本 | 随仓库提供 |
| `runs/` | 训练输出、权重、逐步记录和本地验证报告 | 运行对应实验生成 |
| `artifacts/` | 筛选保留的模型、评测、视频和交互回放 | 本地归档，仓库不分发 |

## 开发文档

- [架构与决策流程](docs/architecture.md) · [训练协议](docs/training.md) · [复盘系统](docs/replay.md)
- [工程结构与维护](docs/operations/project-layout.md) · [历史 README](docs/history/legacy-readme.md)

## 许可

[Apache-2.0](LICENSE)
