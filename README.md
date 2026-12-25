# Skyweave

Skyweave 的核心目标是训练并交付一个真正能打的空战 AI 飞行员：完成 WVR 近距狗斗、BVR 远距交战、从 BVR 连续进入 WVR，并在验证合法接口后接入《战争雷霆》与真人对抗。仿真、传感器、控制和实验报告都服务于这个目标。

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

### 跑飞行课、WVR/BVR 与连续架次

规则飞行员不依赖学习权重，会依次完成基本飞行控制、WVR 狗斗、BVR 交战和 BVR→WVR 连续架次，并为每一项写出 `flight.json` 与可离线打开的 `replay.html`。传入 `--policy ppo` 可让真实 WVR/BVR 权重进入相同课程；需要完整 PyTorch 环境。

```bash
.venv/bin/python -m skyweave.cli pilot-lessons --policy rules --opponent rules --output runs/pilot/lessons
.venv/bin/python -m skyweave.cli pilot-lessons --policy ppo --opponent rules --output runs/pilot/ppo_vs_rules
.venv/bin/python -m skyweave.cli pilot --policy ppo --opponent rules --seed 42 --start visual --output runs/pilot/live_demo
.venv/bin/python -m skyweave.cli pilot-video --policy ppo --opponent rules --seed 0 --output runs/pilot/videos/ppo_sortie.mp4
```

### 检查连续改令

在运动学和 JSBSim 两个后端执行留出日程的七项新机动、即时与延迟改令、取消保持、迟到旧令和重置检查。`JSBSimF16FDM` 默认使用 `v3`，修正了 `v2` 读错垂直速度属性造成的持续越界；代价是收敛较慢。[0042 实验记录](docs/experiments/0042-altitude-feedback.md)列出根因、持续稳定与连续改令权衡。

```bash
.venv/bin/python -m skyweave.cli validate-order-generalization --backend both --jsbsim-controller v3
```

### 复算最新研究结果

只需 Python 3.11+ 标准库，无需安装项目依赖或下载权重。脚本从仓库内的逐步记录复算 4,800 条状态、58 条消息事件、40 次命令评估和 4 个保持窗口。

```bash
python3 docs/research/0042-feedback/check.py
```

### 查看命令与运行测试

```bash
.venv/bin/python -m skyweave.cli --help
.venv/bin/python -m pytest --tb=short --show-capture=no
```

## 空战 AI 主线进展

| 研究方向 | 已验证的结果 | 仍需验证 |
|---|---|---|
| 视距内狗斗（WVR） | 连续 BFM 新主候选 `ppo_wvr_bfm_sensor_v3.pt` 使用 46 维局部传感器观测/3 维连续动作和偏置提前量跟踪。独立 320 局为 152 胜、48 负、45 互毁、75 超时（胜率 47.5%），193 局在 90 秒内解决；同种子 v2 为 115 胜、14 负、45 互毁、146 超时。 | 提高对防护型规则的稳定胜率与交换比，加入镜像/自博弈对手，继续验证复杂机动和不同初始能量。 |
| 超视距交战（BVR） | 新主候选 `ppo_bvr_local_v2.pt` 使用 80 维局部观测、4 倍发射类示范权重。两套独立固定种子共 288 局：84 胜、10 负、102 转 WVR、92 超时；直接胜率 29.2%，旧王者为 16.7%，命中率 31.0% 对 22.8%。 | 对 aggressive 的直接胜率仍只有 15.3%，继续做对手专项和模型对模型联赛；视频验证为 `runs/pilot/videos/07_bvr_local_v2_win.mp4`。 |
| 统一飞行 Pilot | `airman.py`、`sortie.py` 已串起 BVR→WVR、连续状态和回放。20 个标准随机种子对规则机：连续链使用本地 BVR v1 + 连续 WVR v3 为 9 胜、6 负、1 互毁、4 超时，旧 BVR 组合为 7 胜、10 负、3 超时。种子 42 的四课为控制稳定、WVR 143 秒胜、BVR 167 秒互毁、交接后超时。 | 纯 BVR v2 单独更强但交接后几何使连续链仅 6 胜，因此组合仍保留 v1；下一步针对真实 BVR 交接状态训练 WVR。 |
| 战争雷霆部署 | 尚未接入；需要合法的外部接口、观测与控制适配、延迟和反作弊边界确认。 | 先做接口可行性验证，再离线对齐、联机测试和真人对抗；当前不宣称已部署。 |
| 支撑研究：控制与指令 | 0039–0042 建立并修复连续改令闭环；0030–0038 研究了指令状态与记忆。 | 这些是支持层，0043 纯控制器研究与更多分类器暂停，只有阻塞 AI 训练/部署时再做。 |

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
