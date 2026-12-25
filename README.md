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
| 视距内狗斗（WVR） | 连续 BFM `ppo_wvr_bfm_sensor_v3.pt` 现部署 185 m/s 低速降舵与 2600 m 拉起包线保护。标准 320 局从 152 胜、48 负、45 互毁、75 超时改善到 **176 胜、9 负、45 互毁、90 超时**；胜率 55.0%、阵亡率 2.8%。 | 保护仍使 ACE/Yo-Yo 胜局低于裸策略，继续做动态阈值、镜像、自博弈和交接状态训练。 |
| 超视距交战（BVR） | 新主候选 `ppo_bvr_local_v3.pt` 由 v2 经两轮 DAgger 得到。两套独立固定种子共 288 局：**88 胜、5 负、101 转 WVR、94 超时**；直接胜率 30.6%、阵亡率 1.7%、命中率 32.5%。对 aggressive 从 v2 的 11 胜升到 21 胜。 | 纯 BVR 继续提高对 drag/defensive 的直接击杀；v3 的交接状态分布使完整连续架次超时增多，需要扩充 WVR 交接训练后再统一。 |
| 统一飞行 Pilot | BVR 交接后的 WVR 使用 300 秒预算与 185 m/s / 2600 m 包线保护。100 个标准随机种子对规则机，连续链 BVR v2 + 连续 WVR v3 达到 **55 胜、25 负、15 互毁、5 超时**（55% 胜、25% 负、95% 分出结果），其中 14 次 BVR 击杀、41 次交接后 WVR 击杀。纯 BVR DAgger v3 虽然纯阶段更强，但完整链只取得 34 胜、27 超时，因此 `bfm` 仍保留 v2。四项飞行课全部蓝胜。 | 继续降低对强能量对手的 WVR 超时，并用 DAgger v3 的真实交接状态扩充 WVR 训练；纯 BVR 与连续链暂时按门控分派不同 BVR 专家。 |
| 授权外部部署接口 | 已确认战争雷霆没有可合规直接接管实时对战的外部控制接口。已实现回环 `pilot-bridge`：Bearer 密钥、鲜度/序号/维度校验、并发锁、TTL 保持失效和 BVR/WVR 动作响应，实际模型烟测与回环 HTTP 测试通过。 | 真实接入仍需 Gaijin 明确授权和稳定观测/控制接口；先做获授权数据源的观测归一化、离线回放对齐、延迟/丢包测试，再真人评测。当前不宣称已接入战争雷霆。 |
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
