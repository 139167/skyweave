# Skyweave 研究交接与待办

**0037 已完成，0038 尚未开始。** 下次可直接说「读根目录 TODO.md，按下一步继续，完成后更新交接」。先看本页和 `git status -sb`，按需打开链接。

长期目标是在仿真中研究能持续学习、连续执行动态任务并与团队协作的战斗机 AI 飞行员。空中对抗是主课，基本操纵是必修。超过人类专家仍是待验证的假设。[研究纲领](docs/research/roadmap.md) · [实验索引](docs/operations/documentation-index.md) · [模型登记](docs/operations/model-registry.md)

## 当前结论

- [x] 0026–0029 已有换边、旋转、Pilot 接口及局部观测检查。旧联赛成绩仅供历史参考，v4 目视记忆的闭环效果待测。
- [x] 0030–0034 已验证动态改令、取消和跨改令记忆，建立冻结权重复测。**确定的任务状态继续由显式规则维护**。离线分类成绩不能说明闭环飞行能力。
- [x] 0035–0036 已做静默位置配对和 [512 步复测](docs/experiments/0036-order-windows.md)。20 个新种子未复现预设的方向反转。
- [x] 0037 已[预先提交协议](docs/experiments/0037-readout-protocol.md)，冻结 20 个模型，完成末条消息配对、按历史分组的读出检查、独立复算和精度回放。[实验记录](docs/experiments/0037-order-readout.md) · [中文报告](docs/research/0037-readout/report.pdf) · 研究提交 `2f1dac6`，213 项测试通过。

**答案相同不能证明记忆丢失。** 第 512 步只答一类的 5 个模型中，只有 106312 通过预设的最近类中心检查，仅调阈值也能在留出历史上答对 256 对。106319 有 12 对单精度状态完全相同，双精度回放出现微小差异，原判断仍相同。其余 15 个对照模型全对。暂不更换记忆结构。逐时点拟合不能证明一个固定阈值能跨时间使用。

## 下一步 · 0038 独立复验与跨时间检查

- [ ] 先在 `docs/experiments/` 写并提交协议，再生成预留种子 107300–107319。固定主要判据、无末步单类模型时的处理、阈值拟合时点和考试窗口，禁止用考试标签挑阈值。
- [ ] 用 0033 原参数独立训练新组。复用 0037 的末条配对和按历史分折方法，保留全部模型。复测末步读出，分开报告原分类层、逐时点拟合和一次拟合后跨时间使用的结果。
- [ ] 补测试和独立复算，留存逐题记录、负面结果和中文 TeX、PDF。根据新组证据再决定是否继续研究读出方法。

代码入口：[诊断](skyweave/evaluation/readout.py) · [权重加载](skyweave/evaluation/retention.py) · [逐步回放](docs/research/0037-readout/replay.py)。本轮无阻塞。本机档案在 `runs/validation/0036/new/` 和 `runs/validation/0037/diagnosis.json`，缺失时按 0036、0037 记录重建。

## 后续计划 · 尚未排期

- [ ] 校验自研传感器和飞行动力学近似，记录参考数据、偏差与适用范围。
- [ ] 补齐基础操纵和改令后的闭环评估，分开考核已知指令、技能组合、新技能学习与旧能力保持。
- [ ] 独立复测 WVR、BVR、跨阶段连续性和 4v4 局部观测，分别记录个体与团队表现。
- [ ] 有独立复现、基线和文献依据后再整理正式论文。War Thunder 与人类专家评测留到后期，届时核实授权范围。

## 每轮交接

在仓库根目录运行。第一条只需 Python 3.11+ 标准库，第二条需要本机档案。本机部分 `.venv` 文件为云端占位符，若测试导入卡住且临时依赖仍在，可先执行 `export PYTHONPATH=.:/private/tmp/skyweave-0027-deps:/private/tmp/skyweave-0027-math`。

```bash
python3 docs/research/0037-readout/check.py
.venv/bin/python -m skyweave.cli audit-readout --output runs/validation/0037/diagnosis.json --check
.venv/bin/python -m pytest --tb=short --show-capture=no
git diff --check
```

- 中文沟通。按阶段小步提交并推送 `origin/main`。本机连接 GitHub 前执行 `export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897 all_proxy=socks5://127.0.0.1:7897`。
- 只暂存本次相关文件。保留已有草稿 `docs/research/heading-revisions/`、`output/`。`runs/` 和 `artifacts/` 只在本地，复算所需的精简数据和脚本放在 `docs/research/`。
- 收尾时更新本页的接手点、勾选项、最近结果、阻塞和下一步。旧细节移到编号实验，保持本页简短。核对 `git status -sb` 和 `git rev-parse HEAD origin/main`。
