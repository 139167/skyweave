# 文档索引

## 总览

- [项目 README](../../README.md)
- [架构说明](../architecture.md)
- [训练协议](../training.md)
- [复盘系统](../replay.md)
- [工程结构与维护](project-layout.md)
- [模型与评测登记表](model-registry.md)

## 当前有效结论

按时间从新到旧：

1. [0025 模型对模型王者联赛](../experiments/0025-model-vs-model-king-league.md)
   取消静态目标训练/评测：WVR/BVR 挑战者只对战冻结王者模型，循环赛选王，
   冠军成为下一轮王者；WVR/BVR 联赛结果、王者归档与负结果。
2. [0024 受感知限制的战术行为修正与重训](../experiments/0024-tactical-behavior-v2.md)
   WVR 搜索/记忆/承诺与防御开局修正；BVR 门限、BEAM/NOTCH 区分、
   单包箔条与导弹支持；v2 候选指标与负结果；旧契约权重不兼容。
3. [0023 前向视场与非全知修正](../experiments/0023-forward-cone-non-omniscience.md)
   60° 前向视觉、视场外无反应、目标丢失扫描；旧 WVR 胜率失效。
4. [0022 多场景与多强对手池](../experiments/0022-multiscenario-hard-pools.md)
   WVR 七类开局与多对手池；BVR 七类几何课程失败候选。
5. [0021 冻结强王进化](../experiments/0021-hard-opponent-evolution.md)
   WVR hard_v2 8:6 原王；第二代循环淘汰；BVR 挑战者失败。
6. [0020 难对手交叉联赛与演示](../experiments/0020-hard-opponent-leagues-and-demos.md)
   公平 WVR 对战环境与旧模型循环赛。
7. [0019 战术 BVR/WVR 重训](../experiments/0019-tactical-bvr-wvr-retrain.md)
8. [0018 RWR 三级告警与 4v4](../experiments/0018-rwr-tiers-and-team-bvr.md)
9. [0017 PD 雷达、严格 SARH、2弹与联赛](../experiments/0017-pd-radar-sarh-league.md)

## 历史研究

- [0016 BVR 选项自博弈](../experiments/0016-bvr-duel-options-selfplay.md)
- [0015 半主动 SARH 重训](../experiments/0015-semi-active-sarh-retrain.md)
- [0014 雷达页内容研究](../experiments/0014-radar-page-content-research.md)
- [0013 传感器去上帝视角](../experiments/0013-sensor-no-god-view.md)
- [0012 BVR→WVR 交接](../experiments/0012-bvr-wvr-handoff.md)
- [0011 BVR 导弹切片](../experiments/0011-bvr-missile.md)
- [0008–0010 FFA/WVR 混战](../experiments/0008-ffa-wvr.md)
- [0001–0007 WVR 早期路线](../experiments/0001-wvr-ppo.md)

旧版冗长 README 保存在 [history/legacy-readme.md](../history/legacy-readme.md)，
只用于追溯历史命令和结果，不是当前模型状态入口。
