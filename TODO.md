# Skyweave 研究交接与待办

**0036 已完成，0037 尚未开始。** 下次可直接说「读根目录 TODO.md，按下一步继续，完成后更新交接」。先看本页和 `git status -sb`，按需打开链接。

长期目标是在仿真中研究能持续学习、连续执行动态任务并与团队协作的战斗机 AI 飞行员。空中对抗是主课，基本操纵是必修。超过人类专家仍是待验证的假设。[研究纲领](docs/research/roadmap.md) · [实验索引](docs/operations/documentation-index.md) · [模型登记](docs/operations/model-registry.md)

## 当前结论

- [x] 0026–0029 已有换边、旋转、Pilot 接口及局部观测检查。旧联赛成绩仅供历史参考，v4 目视记忆的闭环效果待测。
- [x] 0030–0034 已验证动态改令、取消和跨改令记忆，建立冻结权重复测。**确定的任务状态继续由显式规则维护**。离线分类成绩不能说明闭环飞行能力。
- [x] 0035–0036 已做静默位置配对和 512 步复测。[0036 记录](docs/experiments/0036-order-windows.md) · [报告](docs/research/0036-windows/report.pdf) · 研究提交 `46afa05`，当时 209 项测试通过。

0036 新组联合训练的 20 个种子未复现预设的第 96、105 步方向反转。末步有 4 个模型一律答“无任务”（106306、106312、106313、106315），1 个一律答“有任务”（106319），其余 15 个全对。**输出相同能否说明内部信息已丢失，仍未确定。**

## 下一步 · 0037 记忆与分类层诊断

- [ ] 先在 `docs/experiments/` 写并提交 0037 协议，固定问题、对照、时间点、判据和数据划分。0036 已看过的模型用于诊断，独立验证另留新样本。
- [ ] 冻结 0036 权重。构造仅第七条消息不同的配对，固定前六条和全部间隔。对比 GRU 隐状态、原分类层分数和最终判断，保留全部 20 个种子作对照。
- [ ] 若另训分类器检查信息能否读出，按历史分组隔离训练和考试。读出失败本身不足以证明信息消失。列出支持、反驳和无法区分两种解释的结果。
- [ ] 补测试和独立复算，保存逐题记录、负面结果、中文 TeX 与 PDF。写明局限，再决定是否需要更换记忆方法。

代码入口：[试卷与时序](skyweave/evaluation/windows.py) · [权重加载与复核](skyweave/evaluation/retention.py) · [模型](skyweave/training/retention.py) · [逐步回放](docs/research/0036-windows/replay.py)。本机新组档案在 `runs/validation/0036/new/retention.json` 和同目录 NPZ。缺失时按 0036 记录重建。

## 后续计划 · 尚未排期

- [ ] 校验自研传感器和飞行动力学近似，记录参考数据、偏差与适用范围。
- [ ] 补齐基础操纵和改令后的闭环评估，分开考核已知指令、技能组合、新技能学习与旧能力保持。
- [ ] 独立复测 WVR、BVR、跨阶段连续性和 4v4 局部观测，分别记录个体与团队表现。
- [ ] 有独立复现、基线和文献依据后再整理正式论文。War Thunder 与人类专家评测留到后期，届时核实授权范围。

## 每轮交接

在仓库根目录运行。第一条只需 Python 3.11+ 标准库，第二条需要本机档案。本机部分 `.venv` 文件为云端占位符，若测试导入卡住且临时依赖仍在，可先执行 `export PYTHONPATH=.:/private/tmp/skyweave-0027-deps:/private/tmp/skyweave-0027-math`。

```bash
python3 docs/research/0036-windows/check.py
.venv/bin/python -m skyweave.cli audit-windows --check
.venv/bin/python -m pytest --tb=short --show-capture=no
git diff --check
```

- 中文沟通。按阶段小步提交并推送 `origin/main`。本机连接 GitHub 前执行 `export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897 all_proxy=socks5://127.0.0.1:7897`。
- 只暂存本次相关文件。保留已有草稿 `docs/research/heading-revisions/`、`output/`。`runs/` 和 `artifacts/` 只在本地，复算所需的精简数据和脚本放在 `docs/research/`。
- 收尾时更新本页的接手点、勾选项、最近结果、阻塞和下一步。旧细节移到编号实验，保持本页简短。核对 `git status -sb` 和 `git rev-parse HEAD origin/main`。
