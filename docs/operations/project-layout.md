# 工程结构与维护规范

## 目录职责

| 路径 | 职责 | 是否提交 |
|---|---|---|
| `skyweave/core/` | 飞机/导弹/传感器/概念/世界与 Gym 环境 | 是 |
| `skyweave/training/` | PPO、BC/DAgger、策略网络、课程与硬对手训练 | 是 |
| `skyweave/evaluation/` | 双机 Pilot 适配、独立评估协议、航向实验与配对统计 | 是 |
| `skyweave/replay/` | 回合记录、视频渲染、离线交互观看器 | 是 |
| `skyweave/cli.py` | 统一命令行入口 | 是 |
| `artifacts/` | 当前可交付模型、评测 JSON、视频、观看器 | **否，本地生成** |
| `artifacts/archive/` | 已淘汰或未被引用的历史产物 | **否，本地归档** |
| `docs/experiments/` | 按 `NNNN-topic.md` 递增的实验、结果和负结论 | 是 |
| `docs/research/` | 研究计划、专题记录与复现材料 | 是 |
| `docs/operations/` | 目录、模型登记、清理和文档维护 | 是 |
| `configs/` | 可复现的连续/FFA PPO 配置 | 是 |
| `tests/` | 单元与集成测试 | 是 |
| `runs/` | 本地训练输出与日志 | 否，`.gitignore` |
| `.venv/` | 本地 Python 环境 | 否 |

## 产物生命周期

1. 实验进行中：训练输出写到 `runs/<experiment>/`，不提交。
2. 评测通过并准备本地交付：模型/JSON/视频复制到 `artifacts/`，并在
   [model-registry.md](model-registry.md) 登记用途、维度、评测和状态。
3. 新候选失败：保留评测 JSON 和实验文档，不覆盖冠军权重。
4. 模型被替代且没有当前入口引用：移到 `artifacts/archive/`，不要继续堆在
   `artifacts/` 根目录。
5. 传感器协议改变（如全知→FOV、主动弹→SARH）时，旧权重明确标记失效，
   不能沿用旧胜率。

`artifacts/`、`runs/`、`*.pt`、`*.mp4` 等生成产物不在 Git 跟踪范围内。
文档中的产物路径用于本地复现，不是远端仓库文件链接。

正式模型文件名遵循：

```text
ppo_<mission>_<variant>[_<version>].pt
<mission>_<experiment>_eval.json
```

交互产物统一放：

```text
artifacts/videos/<name>.mp4 + .png
artifacts/viewer/<name>.html
```

## `runs/` 保留规则

`runs/` 是本地证据，不是发布目录。清理时至少保留：

- `docs/` 明确引用的运行目录；
- 当前正式模型最后一次训练的 `summary.json`/`metrics.jsonl`；
- 正在准备晋升的候选。

已被 `artifacts/` 正式模型替代的早期探索目录可删除。当前仓库已将历史探索
`runs/` 从约 82 MB 精简到约 17 MB，只保留文档引用与当前迭代记录。

## 清理命令

安全清理缓存和空临时目录：

```bash
./scripts/clean_workspace.sh
```

该脚本只删除：

- Python `__pycache__` / `*.pyc`；
- `.pytest_cache`；
- `.DS_Store`；
- `runs/` 下的空目录和 `runs/test_3d.*`；

不会删除本地 `artifacts/`、`.venv/`、源码或文档。

不要默认执行 `rm -rf runs`，因为那会删除本地训练曲线和未提交的候选证据。

## 文档规则

- 顶层 `README.md` 只做入口、当前状态和快速命令；
- 历史长篇过程放 `docs/experiments/`，不要继续膨胀根 README；
- 正结论与负结论都要写，尤其是被拒绝的 checkpoint；
- 每个实验至少记录：环境规则、对手、训练步数、评测种子/局数、胜负/阵亡/
  超时、行为指标、产物路径和已知缺陷；
- 涉及“胜率”必须写清对手和是否公平传感器环境。自博弈、对规则机、对学习
  模型红蓝换边的指标不能混用。
