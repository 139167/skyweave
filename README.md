# skyweave

Interpretable multi-task air combat simulation and multi-agent decision platform.

## 当前进度

`v0.1` 先打通一条最小垂直切片：

- 统一的飞机状态、场景和飞行动力学后端接口
- 3DoF 运动学后端（快速推演和单测）与 JSBSim F-16 6DoF 后端
- 显式战术概念层：距离、闭合速度、进入角、目标方位角、能量高度、燃油、告警等
- 5 个可解释技能专家：`CRUISE`、`BVR`、`WVR`、`DEFENSIVE`、`EMERGENCY`
- 规则 Router：每次选择都记录规则命中、阈值、依据概念和生效约束
- JSONL 决策日志与 1v1 `Gymnasium` 环境接口

## 环境

依赖由项目内的 `.venv`（Miniconda / Python 3.12）管理，不安装到系统 Python：

```bash
conda create -p ./.venv python=3.12 pip -y
./.venv/bin/python -m pip install -e ".[all]" \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 运行

运动学快速演示：

```bash
./.venv/bin/python -m skyweave.cli demo --scenario wvr --backend kinematic --steps 8
```

JSBSim 6DoF 演示：

```bash
./.venv/bin/python -m skyweave.cli demo --scenario wvr --backend jsbsim --steps 2
```

保存完整决策 trace：

```bash
./.venv/bin/python -m skyweave.cli demo --scenario bvr --trace runs/bvr_trace.jsonl
```

运行测试：

```bash
./.venv/bin/pytest
```

## 结构

```text
skyweave/
  core/        状态、几何、概念层、技能/Router、飞行动力学与环境
  cli.py       可运行的演示入口
docs/
  architecture.md
tests/
```

更完整的分层、可解释性和训练路线见 [docs/architecture.md](docs/architecture.md)。

## 下一阶段

1. 用 PPO 在 `AirCombatEnv` 上训练 WVR 机炮专家，并对规则对手和自博弈基线做评测。
2. 把 BVR 雷达、导弹包线、RWR 和防御机动从占位概念升级为独立传感器/武器模块。
3. 训练可解释 Router，对比规则 Router、监督预热和 Options/分层 RL。
4. 扩展 2v2、僚机、预警机和防空/电子战代理。
