# 0021 — 冻结强王对手的 PPO 进化与循环淘汰

## WVR 第一轮挑战者

不再让新模型打规则目标机，而是把 `ppo_wvr_sensor.pt` 冻结为强王：

- 挑战者以王的三维动作作为基础输出；
- 只训练读取 21 维战术上下文的零初始化残差头；
- 奖励含势函数、对王终局胜负、偏离王动作惩罚和动作平滑；
- 红蓝视角交替训练，12,288 步。

第一轮候选
`runs/wvr_hard_challenger_v1/checkpoints/best.pt` 保存为
[ppo_wvr_sensor_hard_v2.pt](../../artifacts/ppo_wvr_sensor_hard_v2.pt)。

64 场公平传感器复核：

| 对抗 | 胜 | 负 | 超时 | 互毁 |
|---|---:|---:|---:|---:|
| hard_v2 vs 原传感器王 | **8** | 6 | 50 | 0 |
| hard_v2 vs 旧 smooth | **11** | 6 | 47 | 0 |

这是实际正净胜场的挑战者，不是打规则机刷出来的。双方机炮命中率约 50%，
说明提升不是靠低质量扫射。

## WVR 第二轮与非传递循环

把 hard_v2 冻结成新王，再训练第二代零残差挑战者 hard_v3。64 场结果：

- hard_v3 vs hard_v2：**6:5**；
- hard_v3 vs 原传感器王：**1:11**；
- 原传感器王 vs hard_v2：6:8。

形成明显的非传递循环。按三方总胜场/负场：

| 模型 | 胜 | 负 | 净胜 |
|---|---:|---:|---:|
| 原 `ppo_wvr_sensor.pt` | 17 | 9 | **+8** |
| hard_v2 | 13 | 12 | +1 |
| hard_v3 | 7 | 16 | −9 |

因此 hard_v3 不晋升；hard_v2 保留为“正面对原王有优势”的专门候选，但综合
循环赛王者仍保留原传感器模型。这个过程证明不能用“刚赢一场就换王”，下一轮
必须同时采样原王和 hard_v2 的多对手课程。

结果：[wvr_hard_challenger_eval.json](../../artifacts/wvr_hard_challenger_eval.json)、
[wvr_hard_challenger_v2_eval.json](../../artifacts/wvr_hard_challenger_v2_eval.json)。

## BVR 冻结旧王微调

从 `ppo_bvr_tactical.pt` 初始化，以旧 RWR 王为冻结对手做 8,192 步 PPO。
64 场复核：

- 挑战者对旧 RWR 王：1 直接胜、7 直接负；
- 挑战者对初始战术模型：4 胜、9 负；
- 挑战者没有通过淘汰，旧 RWR 王继续保留。

结果：[bvr_hard_challenger_eval.json](../../artifacts/bvr_hard_challenger_eval.json)。

## 新演示

- [WVR hard_v2 挑战者](../../artifacts/videos/wvr_hard_challenger.mp4)：
  seed 1,000,000，传感器机炮 57.5 s 命中。对手为内置反应式规则目标机；
  对旧学习王的 8:6 结果以上表为准。
- 之前两段 BVR 视频仍为新战术模型直接对抗旧 RWR 王：
  [seed 990007](../../artifacts/videos/bvr_crossplay_hard.mp4)、
  [seed 990054](../../artifacts/videos/bvr_hard_match_2.mp4)。
