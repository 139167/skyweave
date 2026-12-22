# Skyweave 研究交接与待办

**0038 已完成，0039 尚未开始。** 先运行 `git status -sb` 确认工作区，再按下方清单继续。环境安装和基础演示见 [README](README.md)。

长期目标是在仿真中研究能持续学习、连续执行动态任务并与团队协作的战斗机 AI 飞行员。空中对抗是主课，基本操纵是必修。超过人类专家仍是待验证的假设。[研究纲领](docs/research/roadmap.md) · [实验索引](docs/operations/documentation-index.md) · [模型登记](docs/operations/model-registry.md)

## 下一步 · 0039 连续改令后的闭环操纵基线

- [ ] 从 [0030 双后端实验](docs/experiments/0030-flight-orders.md) 出发，先固定航向、高度、速度的单项与组合改令日程、对照、稳定判据和未稳定时的记录方式。
- [ ] 分开记录发布到收令、收令到执行、执行到稳定的时间。比较即时与延迟组，检查取消后保持、迟到旧令和下一架次重置。机上目标与发布方目标分开评分。
- [ ] 补边界测试、逐步记录和独立复算，按后端报告失败情形。先建立已知指令基线，新技能学习和团队表现另测。

从 [FlightOrders](skyweave/core/orders.py) 和[闭环验证](skyweave/evaluation/orders.py)入手。以下命令复跑 0030 基线，结果另存到指定路径，便于与 0039 对照。

```bash
.venv/bin/python -m skyweave.cli validate-orders --backend both --output runs/validation/0039/baseline-0030.json
```

当前无阻塞。工作区另有未提交的 Pilot、架次和回放草稿，未纳入 0038，接手时先核对当前状态。

## 已完成与研究决定

- [x] 0026–0029 已有换边、旋转、Pilot 接口及局部观测检查。旧联赛成绩仅供历史参考，v4 目视记忆的闭环效果待测。
- [x] 0030–0034 已验证动态改令、取消和跨改令记忆，建立冻结权重复测。**确定的任务状态继续由显式规则维护**。离线分类成绩不能说明闭环飞行能力。
- [x] 0035–0036 已做静默位置配对和 [512 步复测](docs/experiments/0036-order-windows.md)。20 个新种子未复现预设的方向反转。
- [x] 0037 的[末条配对诊断](docs/experiments/0037-order-readout.md)发现，5 个末步只答一类的模型中，1 个仅调阈值就能在留出历史上全对。答案相同不能证明记忆丢失。
- [x] 0038 已[预先提交协议](docs/experiments/0038-transfer-protocol.md)，按 0033 原参数训练 107300–107319，复核 80 份权重。完成跨时间检查、71,680 条观测的独立复算和逐步回放。[实验记录](docs/experiments/0038-order-transfer.md) · [中文报告](docs/research/0038-transfer/report.pdf) · 研究提交 `980fe4a`，216 项测试通过。

**0038 未复现 0037 的完整读出个例。** 20 个模型中有 2 个在末步只答“无任务”。用最近类中心重新判卷，二者分别答对 192/256 和 252/256 对。固定第 96 步阈值后，二者在第 256 和 512 步都答对 0 对。18 个对照中 17 个通过跨时间检查。暂缓扩展离线读出方法，保留显式任务状态。

## 后续计划 · 尚未排期

- [ ] 校验自研传感器和飞行动力学近似，记录参考数据、偏差与适用范围。
- [ ] 以已知指令基线为起点，分别考核技能组合、新技能学习与旧能力保持。
- [ ] 独立复测 WVR、BVR、跨阶段连续性和 4v4 局部观测，分别记录个体与团队表现。
- [ ] 有独立复现、基线和文献依据后再整理正式论文。War Thunder 与人类专家评测留到后期，届时核实授权范围。

## 每轮交接

在仓库根目录运行。第一条只需 Python 3.11+ 标准库，第二条需要 `runs/validation/0038/` 中的本机档案，缺失时按 [0038 复查步骤](docs/experiments/0038-order-transfer.md)重建。本机部分 `.venv` 文件为云端占位符，若测试导入卡住且临时依赖仍在，可先执行 `export PYTHONPATH=.:/private/tmp/skyweave-0027-deps:/private/tmp/skyweave-0027-math`。

```bash
python3 docs/research/0038-transfer/check.py
.venv/bin/python -m skyweave.cli audit-transfer --check
.venv/bin/python -m pytest --tb=short --show-capture=no
git diff --check
```

- 中文沟通。按阶段小步提交并推送 `origin/main`。本机连接 GitHub 前执行 `export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897 all_proxy=socks5://127.0.0.1:7897`。
- 只暂存本次相关文件。保留已有草稿 `docs/research/heading-revisions/`、`output/`。`runs/` 和 `artifacts/` 只在本地，复算所需的精简数据和脚本放在 `docs/research/`。
- 收尾时更新本页的接手点、勾选项、最近结果、阻塞和下一步。旧细节移到编号实验，保持本页简短。核对 `git status -sb` 和 `git rev-parse HEAD origin/main`。
