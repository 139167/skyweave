# 0042　接上真正的垂直速度，漂移消失但收敛变慢

[中文研究报告](../research/0042-feedback/report.pdf) · [TeX 源文件](../research/0042-feedback/report.tex) · [协议](0042-altitude-feedback-protocol.md)

**根因是读错了 JSBSim 属性。** 0041 诊断中，`velocities/vd-fps` 在 JSBSim 1.3.3 F-16 模型始终返回 0.0；有效向上垂直速度属性是 `velocities/h-dot-fps`（或 `-velocities/v-down-fps`）。因此 `v2` 的高度航迹角回授和俯仰率配合长期看不到真实爬升/下降率。新 `v3` 只把这个读数换成 `velocities/h-dot-fps * FT_TO_M`，其余增益、积分和限幅与 `v2` 相同。

`v3` 把 0041 开发复核的持续通过数从 `v2` 的 6/7 提高到 7/7，0039 原日程回归也保持 7/7 持续稳定和 2/2 取消保持。代价是高度相关机动首次稳定显著变慢：0041 的 `climb_only` 从 16.0 s 增到 57.0 s，0041 连续日程稳定条数由 3/4 降到 2/4，0039 连续日程由 3/4 降到 1/4。0041 已用于诊断，所以 `v3` 仍不算独立泛化通过。

## 根因读数

同一下降状态逐物理子步读取：

- `velocities/vd-fps` = 0.0；
- `velocities/h-dot-fps` = −61.51 ft/s，约 −18.75 m/s；
- `velocities/v-down-fps` = +61.51 ft/s。

`v2` 计算 `climb_rate_mps = -velocities/vd-fps * FT_TO_M`，始终为零。旧 `legacy` 同样使用该属性。`v3` 改为 `velocities/h-dot-fps * FT_TO_M`，向上升为正；旧 `v2` 路径保留为显式版本。`JSBSimF16FDM` 默认改用 `v3`。

## 0041 开发复核：v2 对 v3

| 新机动 | v2 首次 s | v2 后续离开点 | v3 首次 s | v3 后续离开点 | v3 末误差 ° / m / m/s |
|---|---:|---:|---:|---:|---|
| heading_left | 15.0 | 0 | 14.5 | 0 | 0.00 / 1.1 / −0.16 |
| climb_only | 16.0 | 0 | 57.0 | 0 | 0.00 / 33.1 / −1.40 |
| decel_only | 11.0 | 0 | 10.5 | 0 | 0.00 / 8.6 / −0.43 |
| heading_altitude_climb | 17.0 | 0 | 35.5 | 0 | 0.00 / 38.5 / −2.04 |
| heading_speed_left | 14.5 | 0 | 14.0 | 0 | 0.00 / 5.9 / +0.03 |
| descent_accel | 10.5 | **23** | 24.5 | **0** | −0.01 / 8.9 / +0.03 |
| heading_climb_decel | 17.5 | 0 | 41.5 | 0 | 0.18 / 14.1 / −1.55 |

`descent_accel` 从“首次稳定后下坠越界 23 点”变为稳定后不再离开容差；高度相关机动的收敛变慢。两套后端都完成七项；3DoF 时间与容差结论不变。

## 0039 回归

`v3` 在原七项上全部持续稳定：航向 9.5 s、高度 54.0 s、速度 9.0 s、航向加高度 38.5 s、航向加速度 11.0 s、高度加速度 35.5 s、三维组合 35.5 s；稳定后离开点均为 0，末误差都在容差内。两次取消后的 10 s 保持通过。

延迟日程却只有版本 8 在 95.0 s 前稳定，版本 1、3、5 都在稳定前被打断；`v2` 当时为版本 1、5、8 稳定。0041 连续日程中 `v3` 为 84.0 s、117.5 s 两条稳定，版本 1、3 被打断；`v2` 为三条稳定、版本 7 未稳定。延迟与清理状态一致，下一架次重跑一致。

## 评分与权衡

| 延迟组 v3 MAE：° / m / m/s | 机上全部步 | 同 200 步机上 | 同 200 步发布方 | 版本不同步 |
|---|---|---|---|---:|
| 0041 新日程 | 33.93 / 132.28 / 2.47 | 40.67 / 156.58 / 2.80 | 71.18 / 251.09 / 4.07 | 37 |
| 0039 回归 | 13.81 / 94.43 / 3.39 | 16.49 / 110.04 / 3.89 | 30.12 / 98.94 / 3.97 | 33 |

有效反馈消除了已知持续越界，但原有外环增益是按“读数为零时的直接俯仰行为”调出的；接上真实航迹角后，高度回路成为真正的级联控制，时间常数明显变长。因此当前结果说明根因已修，不说明参数已最优或已经泛化。

## 决定与下一步

保留 `v3` 为修复候选和默认 JSBSim 内环，不把 0041 开发集当作独立通过。下一步 0043 先提交另一组未参与本轮的新日程验证 `v3`；若连续改令所需时间仍不足，则在新的版本中重新调外环高度增益、航迹角阻尼和限幅，并用更新的一组目标确认。不要在本轮报告里把“更慢但更稳”写成全面胜出。

## 记录与复查

- `9d06799` 固定只改垂直速度来源的协议；`8eb85ea` 增加 `v3` 与控制器选项、更新测试；`4e7be08` 保存[0041 开发复核](../research/0042-feedback/heldout/manifest.json)与[0039 回归](../research/0042-feedback/regression/manifest.json)的逐步记录和独立复算。
- 22 项指令、跟踪、JSBSim 与留出日程测试通过。0039/0040/0041 历史版本复现保持；0042 两套档案共 9,600 条状态通过标准库复算和双后端重放。包含 Torch 的全套测试仍受本机 `.venv` 云端占位符限制。

在仓库根目录运行：

```bash
python3 docs/research/0042-feedback/check.py
.venv/bin/python -m skyweave.cli validate-order-generalization --backend both --jsbsim-controller v3
.venv/bin/python -m skyweave.cli validate-order-tracking --backend both --jsbsim-controller v3
PYTHONPATH=. .venv/bin/python docs/research/0042-feedback/replay.py
```
