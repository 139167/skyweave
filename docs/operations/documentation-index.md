# 文档索引

## 总览

- [项目 README](../../README.md)
- [当前进度、下一步与研究交接](../../TODO.md)
- [战斗机飞行员智能研究纲领](../research/roadmap.md)
- [架构说明](../architecture.md)
- [训练、评估与回放命令](commands.md)
- [训练协议](../training.md)
- [复盘系统](../replay.md)
- [工程结构与维护](project-layout.md)
- [模型与评测登记表](model-registry.md)
- [《战争雷霆》合法边界与授权外部 Pilot Bridge](war-thunder-interface.md)

## 实验记录与适用范围

按时间从新到旧排列。传感器或初始化规则变更后，早期结果只适用于当时的实验条件。当前权重兼容性见[模型登记表](model-registry.md)。

> **当前首要目标是可实战空战 AI。** 以下编号实验是支撑性技术档案，优先级与下一步见 [TODO](../../TODO.md)，主线模型与连续 Pilot 的进展见 [README](../../README.md)。

1. [0042 垂直速度反馈修复](../experiments/0042-altitude-feedback.md) · [中文研究报告](../research/0042-feedback/report.pdf)
   JSBSim v3 接通有效垂直速度；0041 开发复核与 0039 回归均持续稳定和保持通过，但收敛变慢。
2. [0041 留出日程独立复核](../experiments/0041-generalization.md) · [中文研究报告](../research/0041-generalization/report.pdf)
   新目标、新时刻暴露 v2 持续跟踪 6/7 与最后一条连续指令未稳定。
3. [0040 持续跟踪修复](../experiments/0040-controller-repair.md) · [中文研究报告](../research/0040-controller/report.pdf)
   JSBSim v2 在公开 0039 日程上实现七项持续稳定和取消保持；记录三条连续指令稳定与版本 3 被打断。
4. [0039 连续改令后的闭环操纵基线](../experiments/0039-closed-loop-tracking.md) · [中文研究报告](../research/0039-tracking/report.pdf)
   固定七项机动与连续改令日程，比较 3DoF 和 JSBSim 的首次稳定、持续跟踪与取消保持。
5. [0038 独立复验与固定阈值](../experiments/0038-order-transfer.md) · [中文研究报告](../research/0038-transfer/report.pdf)
   新训练 20 个种子，复核末步读出和固定阈值在四个后续时点的表现。
6. [0037 记忆与分类层诊断](../experiments/0037-order-readout.md) · [中文研究报告](../research/0037-readout/report.pdf)
   冻结 20 个联合训练模型，逐题比较隐状态、原分类分数和留出历史上的两种读出方法。
7. [0036 观察窗口与错误持续时间](../experiments/0036-order-windows.md) · [中文研究报告](../research/0036-windows/report.pdf)
   在 20 个新种子上复核方向反转，记录 512 步内的错误区间和恢复情况。
8. [0035 静默位置与首次错误](../experiments/0035-order-timing.md) · [中文研究报告](../research/0035-timing/report.pdf)
   用 10 个新种子复核等时长配对，保留逐题数据、TeX 源文件和独立复算脚本。
9. [0034 收令、恢复与静默期错误](../experiments/0034-order-recovery.md)
   冻结 52 份权重，检查 2,048 条长序列上的即时错误、恢复时间和延迟错误。
10. [0033 持续学习与旧科目复测](../experiments/0033-order-retention.md)
   13 个种子比较三种训练方法，保存学习前后的权重，并复核消息生效当步的错误。
11. [0032 指令状态分类与记忆对照](../experiments/0032-order-state-probe.md)
   成对比较当前帧、四帧、GRU、逐步清空的 GRU 和显式规则。
12. [0031 跨改令目视记录](../experiments/0031-visual-order-recall.md)
   双后端对照目视丢失时的历史保留、过期和改令清空。
13. [0030 连续改令与两种评分口径](../experiments/0030-flight-orders.md)
   两个后端复现指令延迟、取消与乱序，分开考核机上跟踪误差和发布方目标误差。
14. [0029 目视记忆与滤波误差](../experiments/0029-visual-memory.md)
   可选 v4 保留丢失接触时的本机状态，分别测量滤波误差和噪声影响。
15. [0028 WVR 观测版本与旋转复测](../experiments/0028-wvr-observations.md)
   新增 57 维可选观测，在固定控制下检验旋转一致性与连续接触时长。原有权重仍用 59 维输入。
16. [0027 双机 Pilot 接口与 WVR 方向差异](../experiments/0027-wvr-pilot.md)
   双机评估与回放共用 Pilot 接口。固定控制后，旧模型的请求仍对绝对航向敏感。
17. [0026 同场换边与航向改令验证](../experiments/0026-validation.md)
   WVR 初始化修正、同权重旋转对照、BVR 独立配对评估及跨后端改令误差。0025 的 WVR 成绩仅作历史记录。
18. [0025 模型对模型王者联赛](../experiments/0025-model-vs-model-king-league.md)
   取消静态目标训练/评测：WVR/BVR 挑战者只对战冻结王者模型，循环赛选王，
   冠军成为下一轮王者；WVR/BVR 联赛结果、王者归档与负结果。
19. [0024 受感知限制的战术行为修正与重训](../experiments/0024-tactical-behavior-v2.md)
   WVR 搜索/记忆/承诺与防御开局修正；BVR 门限、BEAM/NOTCH 区分、
   单包箔条与导弹支持；v2 候选指标与负结果；旧契约权重不兼容。
20. [0023 前向视场与非全知修正](../experiments/0023-forward-cone-non-omniscience.md)
   60° 前向视觉、视场外无反应、目标丢失扫描；旧 WVR 胜率失效。
21. [0022 多场景与多强对手池](../experiments/0022-multiscenario-hard-pools.md)
   WVR 七类开局与多对手池；BVR 七类几何课程失败候选。
22. [0021 冻结强王进化](../experiments/0021-hard-opponent-evolution.md)
   WVR hard_v2 8:6 原王；第二代循环淘汰；BVR 挑战者失败。
23. [0020 难对手交叉联赛与演示](../experiments/0020-hard-opponent-leagues-and-demos.md)
   公平 WVR 对战环境与旧模型循环赛。
24. [0019 战术 BVR/WVR 重训](../experiments/0019-tactical-bvr-wvr-retrain.md)
25. [0018 RWR 三级告警与 4v4](../experiments/0018-rwr-tiers-and-team-bvr.md)
26. [0017 PD 雷达、严格 SARH、2弹与联赛](../experiments/0017-pd-radar-sarh-league.md)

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
