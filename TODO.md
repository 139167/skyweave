# Skyweave 研究交接与待办

**0039 已完成，0040 尚未开始。** 先运行 `git status -sb` 确认工作区，再按下方清单继续。环境安装和基础演示见 [README](README.md)。

长期目标是在仿真中研究能持续学习、连续执行动态任务并与团队协作的战斗机 AI 飞行员。空中对抗是主课，基本操纵是必修。超过人类专家仍是待验证的假设。[研究纲领](docs/research/roadmap.md) · [实验索引](docs/operations/documentation-index.md) · [模型登记](docs/operations/model-registry.md)

## 下一步 · 0040 JSBSim 持续跟踪与取消保持

- [ ] 从 [0039 基线](docs/experiments/0039-closed-loop-tracking.md) 出发，先提交修改 JSBSim 内环前的协议：保留原七项机动、连续日程、容差与取消窗口，另行固定“持续保持到结束”的判据。
- [ ] 修复或重调 JSBSim 俯仰、油门和协调转弯回路，使高度、速度、组合机动与取消保持进入容差后不再快速漂出；不要降低 3DoF 或隐藏失败试飞。
- [ ] 用同一日程复跑旧、新控制器，分开报告首次进入容差、持续保持、取消漂移和机上/发布方评分。把通过的已知指令基线接入连续架次草稿前先完成独立复算与回归。

从 [JSBSim 内环](skyweave/core/fdm/jsbsim_f16.py) 与[跟踪评估](skyweave/evaluation/tracking.py)入手。以下命令可重放当前失败基线：

```bash
.venv/bin/python -m skyweave.cli validate-order-tracking --backend both
```

当前无阻塞。工作区另有未提交的 Pilot、架次和回放草稿，未纳入 0039，接手时先核对当前状态。

## 已完成与研究决定

- [x] 0026–0029 已有换边、旋转、Pilot 接口及局部观测检查。旧联赛成绩仅供历史参考，v4 目视记忆的闭环效果待测。
- [x] 0030–0034 已验证动态改令、取消和跨改令记忆，建立冻结权重复测。**确定的任务状态继续由显式规则维护**。离线分类成绩不能说明闭环飞行能力。
- [x] 0035–0036 已做静默位置配对和 [512 步复测](docs/experiments/0036-order-windows.md)。20 个新种子未复现预设的方向反转。
- [x] 0037 的[末条配对诊断](docs/experiments/0037-order-readout.md)发现，5 个末步只答一类的模型中，1 个仅调阈值就能在留出历史上全对。答案相同不能证明记忆丢失。
- [x] 0038 已[预先提交协议](docs/experiments/0038-transfer-protocol.md)，按 0033 原参数训练 107300–107319，复核 80 份权重。完成跨时间检查、71,680 条观测的独立复算和逐步回放。[实验记录](docs/experiments/0038-order-transfer.md) · [中文报告](docs/research/0038-transfer/report.pdf) · 研究提交 `980fe4a`，216 项测试通过。
- [x] 0039 已[预先提交闭环协议](docs/experiments/0039-closed-loop-protocol.md)，在 3DoF 与 JSBSim 上完成七项机动、即时/延迟/清理日程、取消保持与重置检查，留存 4,800 条逐步观测和独立复算。[实验记录](docs/experiments/0039-closed-loop-tracking.md) · [中文报告](docs/research/0039-tracking/report.pdf)。

**0038 未复现 0037 的完整读出个例。** 20 个模型中有 2 个在末步只答“无任务”。用最近类中心重新判卷，二者分别答对 192/256 和 252/256 对。固定第 96 步阈值后，二者在第 256 和 512 步都答对 0 对。18 个对照中 17 个通过跨时间检查。暂缓扩展离线读出方法，保留显式任务状态。

**0039 显示闭环缺口集中在 JSBSim 内环。** 3DoF 七项机动和延迟日程全部首次稳定，两次取消保持无漂移。JSBSim 五项机动只短暂达到四采样点判据，随后 0.5 至 2 秒重新漂出；高度加速度和三维组合到 120 秒未稳定。延迟日程四条生效指令均未稳定，取消后高度漂移约 250 至 274 m。3DoF 属于限幅运动学模型，不能替代六自由度品质验证。

## 后续计划 · 尚未排期

- [ ] 校验自研传感器和飞行动力学近似，记录参考数据、偏差与适用范围。
- [ ] 以已知指令基线为起点，分别考核技能组合、新技能学习与旧能力保持。
- [ ] 独立复测 WVR、BVR、跨阶段连续性和 4v4 局部观测，分别记录个体与团队表现。
- [ ] 有独立复现、基线和文献依据后再整理正式论文。War Thunder 与人类专家评测留到后期，届时核实授权范围。

## 每轮交接

在仓库根目录运行。第一条只需 Python 3.11+ 标准库；第二条重放当前闭环基线，需要 JSBSim。本机部分 `.venv` 的 Torch 文件为云端占位符，本轮完成指令与跟踪定向测试；恢复依赖后再跑全套。

```bash
python3 docs/research/0039-tracking/check.py
.venv/bin/python -m skyweave.cli validate-order-tracking --backend both
.venv/bin/python -m pytest tests/test_tracking.py tests/test_orders.py tests/test_order_validation.py --tb=short --show-capture=no
git diff --check
```

- 中文沟通。按阶段小步提交并推送 `origin/main`。本机连接 GitHub 前执行 `export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897 all_proxy=socks5://127.0.0.1:7897`。
- 只暂存本次相关文件。保留已有草稿 `docs/research/heading-revisions/`、`output/`。`runs/` 和 `artifacts/` 只在本地，复算所需的精简数据和脚本放在 `docs/research/`。
- 收尾时更新本页的接手点、勾选项、最近结果、阻塞和下一步。旧细节移到编号实验，保持本页简短。核对 `git status -sb` 和 `git rev-parse HEAD origin/main`。
