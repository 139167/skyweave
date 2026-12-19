# skyweave

Interpretable multi-task air combat simulation and multi-agent decision platform.

## 当前进度

当前版本已打通第一条完整训练垂直切片：

- 统一的飞机状态、场景和飞行动力学后端接口
- 3DoF 运动学后端（快速推演和单测）与 JSBSim F-16 6DoF 后端
- 显式战术概念层：距离、闭合速度、进入角、目标方位角、能量高度、燃油、告警等
- 5 个可解释技能专家：`CRUISE`、`BVR`、`WVR`、`DEFENSIVE`、`EMERGENCY`
- 规则 Router：每次选择都记录规则命中、阈值、依据概念和生效约束
- JSONL 决策日志与 1v1 `Gymnasium` 环境接口
- 可复现的 WVR 机炮 PPO 训练：规则行为克隆预热、critic 预热、规则动作正则、checkpoint 与指标日志
- 统一评测：PPO、规则专家、随机策略在同一随机场景集上的对比
- 对头交汇后才激活交战的 WVR 场景，红方具备随机破转与反打反制
- 3D 仿真复盘视频：透视场景、3D 轨迹、高度桩、机炮包线球、HUD 和 MP4 输出
- 能量损耗与机炮弹道：高 G 转弯掉速，子弹继承机速、TOF/散布/有限弹药和提前量开火条件
- 3D 控制动作：航向、航迹角和速度，蓝红双方共享同一机炮与反杀判定
- WVR 战术：角点速度管理、防御破转、高 Yo-Yo、150 m 最小射程和提前量跟踪奖励
- DAgger 训练优化：在线聚合策略访问状态上的规则教师标签，并自动保存最佳 checkpoint
- 动作历史与平滑约束：观测包含上一控制量，奖励惩罚相邻步大幅抖动
- 4 机各自为战 FFA：独立目标、独立威胁、独立奖励、对头交汇、第三方抢攻和目标锁定
- 68 维可解释混战观测：1v1 基础特征 + 有符号炮口向量 + LOS 角速度 + 第三方威胁槽位 + 飞行指引杆量
- combat / win-focused 两套奖励：后者让最后存活显著高于换命，近距无射击解僵持持续扣分
- 冻结 1v1 BFM 主干 + FFA 残差头：保持 90% 的 WVR 能力，同时学习多人态势修正
- 对手联赛与自博弈接口：支持多历史快照 + 规则混合、4 机共享策略 fleet self-play（含死亡 mask）和近距残局课程
- 多目标管理与控制消融：nearest/vulnerable/third-party/energy 目标策略，以及 heading/rate 控制模式
- 1v1 BVR 导弹垂直切片：3D 飞机运动、半主动 SARH boost/sustain/drag 与比例导引、载机雷达持续照射/数据链、无自主导引头、RWR 告警、有限导弹/干扰弹
- BVR 可解释动作与奖励：4 维动作 `[航向增量, 航迹角增量, 速度增量, 武器指令]`，导弹发射/干扰弹/拒绝原因、告警、断锁与规避奖励逐项记录
- BVR 规则基线、BC/DAgger 预热和 PPO 训练入口；进入 10 km 目视范围且无未决导弹时记录 `wvr_transition`，供后续接入 WVR 策略
- BVR→WVR 端到端分层空战：真实飞机状态注入、88 维专家联合观测、可解释阶段路由、统一 full-game 终局奖励与三组 100 局整场评测
- 无上帝视角传感器层：有限扫描/概率检测/噪声/外推的机载雷达、只给强度与粗方位的 RWR、噪声视觉航迹；策略输入中移除目标真值与来袭弹精确制导状态

## 环境

依赖由项目内的 `.venv`（Miniconda / Python 3.12）管理，不安装到系统 Python：

```bash
conda create -p ./.venv python=3.12 pip -y
# macOS 上 Miniconda 可能给 .venv 打 hidden 标志，导致 .pth 被 Python 3.12.13 跳过
chflags -R nohidden .venv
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

训练 WVR 机炮基线：

```bash
./.venv/bin/python -m skyweave.cli train \
  --config configs/ppo_wvr_smooth_50k_seed0.json \
  --output runs/ppo_wvr_smooth_50k
```

评测已提交的基线模型：

```bash
./.venv/bin/python -m skyweave.cli eval \
  --checkpoint artifacts/ppo_wvr_smooth_best.pt \
  --episodes 100 \
  --seed 20000
```

生成真实对局的复盘视频：

```bash
./.venv/bin/python -m skyweave.cli replay \
  --policy ppo \
  --checkpoint artifacts/ppo_wvr_smooth_best.pt \
  --scenario wvr \
  --backend kinematic \
  --randomize \
  --seed 10011 \
  --fps 20 \
  --output artifacts/videos/wvr_smooth_3d.mp4 \
  --poster artifacts/videos/wvr_smooth_3d.png
```

当前示例复盘：[wvr_smooth_3d.mp4](../../artifacts/videos/wvr_smooth_3d.mp4)。

训练 4 机 FFA 残差策略：

```bash
./.venv/bin/python -m skyweave.cli ffa-train \
  --config configs/ppo_ffa_winreward_mixed_40k_seed50.json \
  --init-checkpoint artifacts/ppo_ffa_0008_baseline.pt \
  --residual \
  --selfplay-fraction 0 \
  --duel-fraction 0 \
  --control-mode heading \
  --target-selection-mode nearest \
  --reward-mode win \
  --opponent-min-g 5.5 \
  --opponent-max-g 7.0 \
  --output runs/ffa_ppo
```

评测已提交的 FFA 模型：

```bash
./.venv/bin/python -m skyweave.cli ffa-eval \
  --checkpoint artifacts/ppo_ffa_residual.pt \
  --episodes 100 \
  --seed 10000 \
  --n-agents 4
```

在 240 秒、2 Hz 的公平 7g 设置下，通用残差模型在 2/3/4 机混战中的胜率为
100% / 53% / 51.0%（4 机三组 100 局平均，公平份额 25%）；对 5.5–6.5g 异构
对手为 59% / 1.49 击杀 / 5% 阵亡。公平 7g 专精版在四机三组 100 局中平均
**54.0%**。详细设置、奖励公式、正向/负向消融见
[0009-wvr-ffa-v2-win-reward.md](../../docs/experiments/0009-wvr-ffa-v2-win-reward.md)
与 [0008-ffa-wvr.md](../../docs/experiments/0008-ffa-wvr.md)，评测汇总见
[ffa_eval.json](../../artifacts/ffa_eval.json)。4 机 3D 复盘见
[ffa_residual_3d.mp4](../../artifacts/videos/ffa_residual_3d.mp4)。

多快照 league 版保存为 [ppo_ffa_league.pt](../../artifacts/ppo_ffa_league.pt)：
3 机公平 7g 胜率 57%、4 机公平 7g 平均 52.3%，但异构对手 51% 且阵亡率较高，
因此作为可选模型保留，默认仍使用通用版。设计与负向结论见
[0010-ffa-snapshot-league.md](../../docs/experiments/0010-ffa-snapshot-league.md)。

训练 1v1 BVR 导弹策略（规则教师 BC/DAgger 预热后 PPO）：

```bash
./.venv/bin/python -m skyweave.cli bvr-train \
  --config configs/ppo_bvr_40k_seed0.json \
  --output runs/bvr_ppo_40k
```

评测 BVR checkpoint 并与规则/随机基线对比：

```bash
./.venv/bin/python -m skyweave.cli bvr-eval \
  --checkpoint artifacts/ppo_bvr_missile.pt \
  --episodes 100 \
  --seed 20000
```

BVR 模型假设、53 维特权观测、奖励分项与局限见
[docs/experiments/0011-bvr-missile.md](../../docs/experiments/0011-bvr-missile.md)。
早期主动雷达弹 40k BC/DAgger+PPO 模型保留为
[ppo_bvr_missile.pt](../../artifacts/ppo_bvr_missile.pt)：
三组 100 局平均胜率 **35.3%**（规则教师 21.3%、随机 10.7%），导弹命中率
**28.3%**，但阵亡率 34.3%（规则 26.7%），属于“更积极的 BVR 策略”而不是
全面占优模型。逐 seed 汇总见 [bvr_eval.json](../../artifacts/bvr_eval.json)。

真实 BVR 对局 3D 复盘见
[bvr_missile_3d.mp4](../../artifacts/videos/bvr_missile_3d.mp4)：seed 20028，时长
161 s，训练策略在 4 次发射、6 次 chaff 诱骗后取得 1 次命中并击毁红方。重渲染：

```bash
./.venv/bin/python -m skyweave.cli bvr-replay \
  --checkpoint artifacts/ppo_bvr_missile.pt \
  --seed 20028 --fps 10 \
  --output artifacts/videos/bvr_missile_3d.mp4 \
  --poster artifacts/videos/bvr_missile_3d.png
```

按载机选择只看机载传感器的复盘：

```bash
./.venv/bin/python -m skyweave.cli bvr-replay \
  --checkpoint artifacts/ppo_bvr_sensor.pt \
  --seed 20006 --view-aircraft blue \
  --output artifacts/videos/bvr_sensor_blue.mp4 \
  --poster artifacts/videos/bvr_sensor_blue.png
```

把 `blue` 改为 `red` 可在同一场真实对局中切换为红方雷达/RWR 视角。示例：
[蓝方传感器视角](../../artifacts/videos/bvr_sensor_blue.mp4)、
[红方传感器视角](../../artifacts/videos/bvr_sensor_red.mp4)。画面只显示所选载机的
雷达估计、RWR 和本机遥测，不绘制目标真值或对手内部事件。

带选择按钮的离线交互观看器：

```bash
./.venv/bin/python -m skyweave.cli bvr-viewer \
  --checkpoint artifacts/ppo_bvr_sensor.pt \
  --seed 20006 \
  --output artifacts/viewer/bvr_interactive.html
```

打开 [bvr_interactive.html](../../artifacts/viewer/bvr_interactive.html) 后可切换
`全局 / 载机视角 / 载机传感器`、蓝/红载机、播放暂停、倍速和时间轴。传感器页
已按 DCS F/A-18C RDR ATTK 与 JF-17 KLJ-7 文档改成 B-scope 内容：距离/ATA 轴、
TWS/LOCK、trackfile、目标 Mach/高度/Vc/高差/航迹角、LAR、估计误差，以及明确
标为 N/A 的 bars/PRF/MSI。资料核对与模型缺口见
[0014-radar-page-content-research.md](../../docs/experiments/0014-radar-page-content-research.md)。

BVR→WVR 完整空战链默认 BVR 模型为
[ppo_bvr_continuation.pt](../../artifacts/ppo_bvr_continuation.pt)：半主动 SARH 必须
由载机雷达持续照射，重新标定导弹参数/照射与浪费惩罚，并使用武器维加权 BC、
五轮 DAgger、执行器低通与强教师正则后训练。三组 100 局整场评测中，学习
SARH BVR+冻结 WVR 胜率 **97.7%**、阵亡 0%、互毁 0%、超时 2.3%，平均回报
187.15；规则 SARH BVR+WVR 为 97.0% / 0% / 0% / 3.0%，回报 186.35。
行为审计显示大幅反转从 133 次/局降到 0.03、武器切换从 21 次降到 2.1、
无意义 chaff 从 8.67 包降到 0。旧主动弹
模型保留为 `*_active_radar.pt` 备份。完整参数、奖励和训练/拒绝结果见
[0015-semi-active-sarh-retrain.md](../../docs/experiments/0015-semi-active-sarh-retrain.md)，
逐 seed 结果见 [a2a_eval.json](../../artifacts/a2a_eval.json)。

纯 BVR 可解释战术选项与双边自博弈模型为
[ppo_bvr_duel_selfplay.pt](../../artifacts/ppo_bvr_duel_selfplay.pt)。红蓝双方都使用
各自机载观测选择 `PRESS / LAUNCH / CRANK / BEAM / NOTCH / DRAG`，不再把红方
固定在规则脚本上。独立 96 场纯 BVR 评测中，双方都至少发射一次的比例为
**85.4%**，双方导弹都进入连续照射阶段的比例为 **85.4%**，BVR 直接决策率
**35.4%**（蓝 14.6% / 红 20.8%），WVR 汇合率 9.4%，超时率 52.1%；模型和
局限见 [0016-bvr-duel-options-selfplay.md](../../docs/experiments/0016-bvr-duel-options-selfplay.md)。
双边对杀复盘见
[bvr_duel_selfplay.mp4](../../artifacts/videos/bvr_duel_selfplay.mp4) 与
[bvr_duel_selfplay.html](../../artifacts/viewer/bvr_duel_selfplay.html)。

传感器与 SARH 进一步收紧后，现役联赛王者为
[ppo_bvr_duel_league.pt](../../artifacts/ppo_bvr_duel_league.pt)：6 区块 PD 扫描、
STT 0.5 s 重访、3-9 凹口 1.5 s 脱锁、低空下视地面杂波、照射中断永久转弹道、
每机仅 2 枚中距弹，以及“存活方已绝对安全”才结算。两代“两候选对练→胜者
为王→王者初始化下一代挑战者”的迭代、96 场指标与新物理复盘见
[0017-pd-radar-sarh-league.md](../../docs/experiments/0017-pd-radar-sarh-league.md)、
[bvr_duel_league.mp4](../../artifacts/videos/bvr_duel_league.mp4) 和
[bvr_duel_league.html](../../artifacts/viewer/bvr_duel_league.html)。

三级 RWR（SCAN / LOCK / LAUNCH）与多机联合版本：

- 收到扫描或锁定告警不强制转向；发射告警保留 1 秒反应窗口后才进入
  notch/beam/crank-support，近距自动释放箔条；
- 新 1v1 联赛王者为
  [ppo_bvr_duel_league_rwr_king.pt](../../artifacts/ppo_bvr_duel_league_rwr_king.pt)，
  64 场双方发射/连续照射率均 98.4%，每架每局约 9.4 包箔条，见
  [bvr_duel_rwr_eval.json](../../artifacts/bvr_duel_rwr_eval.json)；
- 真正共享八机战场的 4v4 模型为
  [ppo_bvr_team4v4.pt](../../artifacts/ppo_bvr_team4v4.pt)，延迟安全罩部署下
  48 场蓝/红胜率 2.1%/14.6%，双方各命中约 2.0/2.4 架/局、每机约 7.8 包箔条；
  持续发射告警下执行 notch 而非继续 crank 直飞，
  详见 [bvr_team4v4_eval.json](../../artifacts/bvr_team4v4_eval.json)；
- 4v4 交互复盘：[bvr_team4v4.html](../../artifacts/viewer/bvr_team4v4.html)；
  1v1 新 RWR 复盘：[bvr_duel_rwr.mp4](../../artifacts/videos/bvr_duel_rwr.mp4)、
  [bvr_duel_rwr.html](../../artifacts/viewer/bvr_duel_rwr.html)。

完整设计、负向候选与迭代记录见
[0018-rwr-tiers-and-team-bvr.md](../../docs/experiments/0018-rwr-tiers-and-team-bvr.md)。

可解释战术版 1v1 模型：

- BVR：[ppo_bvr_tactical.pt](../../artifacts/ppo_bvr_tactical.pt)，64 场原始自博弈
  直接决策率 23.4%、双方发射/连续照射 59.4%、蓝/红命中率 21.1%/18.4%，
  519 个持续发射告警步中 92.1% 执行 notch，16 场释放 177 包箔条；
- WVR：[ppo_wvr_tactical_moe.pt](../../artifacts/ppo_wvr_tactical_moe.pt)，传感器
  战术门控 + 连续 BFM 专家；100 场胜率 81%、0 阵亡、平均能量差从旧模型
  −223 m 改善到 −136 m，六点防御开局 BREAK 响应 100%；
- 数据：[bvr_tactical_eval.json](../../artifacts/bvr_tactical_eval.json)、
  [wvr_tactical_moe_eval.json](../../artifacts/wvr_tactical_moe_eval.json)；
- 训练、课程、负向结果与行为审计见
  [0019-tactical-bvr-wvr-retrain.md](../../docs/experiments/0019-tactical-bvr-wvr-retrain.md)。

难对手直接交叉联赛（红蓝换边）与演示：

- WVR 公平传感器循环赛中，新战术 MoE 对旧传感器王 0:10、对旧 smooth 0:10，
  旧传感器王以 10:3 赢旧 smooth，暂保持王者；
- BVR 新战术对旧 RWR 王为 2:4 直接胜，旧王暂时保住王者；
- 记录见 [wvr_hard_league_eval.json](../../artifacts/wvr_hard_league_eval.json)、
  [bvr_hard_league_eval.json](../../artifacts/bvr_hard_league_eval.json) 和
  [0020-hard-opponent-leagues-and-demos.md](../../docs/experiments/0020-hard-opponent-leagues-and-demos.md)；
- 演示：[WVR MoE](../../artifacts/videos/wvr_tactical_moe.mp4)、
  [WVR High Yo-Yo](../../artifacts/videos/wvr_high_yoyo.mp4)、
  [BVR 新战术 vs 旧王](../../artifacts/videos/bvr_crossplay_hard.mp4)、
  [BVR 2 弹硬对抗](../../artifacts/videos/bvr_hard_match_2.mp4)。

冻结强王后的进化结果：

- WVR hard_v2 残差挑战者 64 场对原传感器王 **8:6**、对旧 smooth **11:6**；
- 第二代 hard_v3 虽 6:5 赢 hard_v2，却 1:11 输原王，形成循环；按三方循环
  总净胜，原传感器王 +8、hard_v2 +1、hard_v3 −9，原王保留，hard_v2 保留为
  专门克制候选；
- BVR 对旧 RWR 王的 8,192 步硬对手挑战者仅 1:7，直接淘汰；
- 逐轮记录见 [0021-hard-opponent-evolution.md](../../docs/experiments/0021-hard-opponent-evolution.md)，
  新 WVR 挑战者演示：
  [wvr_hard_challenger.mp4](../../artifacts/videos/wvr_hard_challenger.mp4)。

多场景、多对手池课程见
[0022-multiscenario-hard-pools.md](../../docs/experiments/0022-multiscenario-hard-pools.md)：

- WVR pool_v4 对原王 8:5、对旧 smooth 7:1，但对 hard_v2 3:8，保留候选；
  hard_v2 以综合 27胜15负成为当前 WVR 综合王；
- 六类场景专项暴露低能量恢复全超时、对头点距全互毁等短板；
- BVR 对旧王 + 初始战术对手池、多几何开局训练 12,288 步后最佳净胜仍为
  0，最终 −3，旧 RWR 王继续保留；
- 数据：[wvr_pool_v4_eval.json](../../artifacts/wvr_pool_v4_eval.json)、
  [bvr_hard_pool_eval.json](../../artifacts/bvr_hard_pool_eval.json)。

非全知感知修正：

- WVR/BVR 视觉都必须满足前向 **60°** 与视觉距离，六点后方不再产生视觉测量；
- WVR 机炮阶段无独立 RWR 时不再回退到全局几何告警；
- 红方 `ReactiveTargetPolicy` 只对自身视觉锥内目标反应；
- 目标丢失后只保留最后目视方位并主动扫描，不保留目标后续真值；
- FOV 修正后旧 WVR 胜率全部失效；重训基线
  [ppo_wvr_fov_tactics_v1.pt](../../artifacts/ppo_wvr_fov_tactics_v1.pt) 对规则机
  54.2%、0 阵亡，但公平传感器对战仍 95%+ 超时，暂不晋升；
- 详细结果见
  [0023-forward-cone-non-omniscience.md](../../docs/experiments/0023-forward-cone-non-omniscience.md)
  与 [wvr_fov_tactics_eval.json](../../artifacts/wvr_fov_tactics_eval.json)。

无上帝视角版本已接入同一条 SARH BVR→WVR 链：策略只看雷达估计航迹、RWR
告警/粗方位和视觉估计，命中裁判才使用真值。传感器 WVR 独立评测 100 局为
76%；传感器 SARH 整链三组 100 局为 **57.7%** 胜、31.3% 阵亡、8.3% 互毁、
2.7% 超时，平均回报 86.11；传感器规则教师为 49.7% / 35.0% / 12.0% / 3.3%，
回报 66.34。学习模型已稳定超过规则教师，较旧主动弹传感器版胜率 +8.4、阵亡
-9.0、超时 -7.3、回报 +43.3。模型与结果见
`artifacts/ppo_bvr_sensor.pt`、`artifacts/ppo_wvr_sensor.pt`、
[a2a_sensor_eval.json](../../artifacts/a2a_sensor_eval.json)，设计与负向结论见
[0013-sensor-no-god-view.md](../../docs/experiments/0013-sensor-no-god-view.md)。

## 结构

```text
skyweave/
  core/        状态、几何、概念层、技能/Router、飞行动力学与环境
  replay/      回合记录、插值渲染和 ffmpeg 视频编码
  training/    PPO、行为克隆、checkpoint 和统一评测
  cli.py       可运行的演示入口
docs/
  architecture.md
  replay.md
  experiments/
tests/
```

更完整的分层、可解释性和训练路线见 [docs/architecture.md](../../docs/architecture.md)。

WVR PPO 训练协议见 [docs/training.md](../../docs/training.md)，首个历史实验见 [docs/experiments/0001-wvr-ppo.md](../../docs/experiments/0001-wvr-ppo.md)。

复盘视频说明见 [docs/replay.md](../../docs/replay.md)，JSBSim 6DoF 初步迁移检查见 [docs/experiments/0002-6dof-transfer-check.md](../../docs/experiments/0002-6dof-transfer-check.md)。

上一阶段“对头交汇+红方反制”实验见 [docs/experiments/0003-merge-reactive-red-3d.md](../../docs/experiments/0003-merge-reactive-red-3d.md)。

“能量损耗+机炮弹道+FPA”实验见 [docs/experiments/0004-energy-ballistics-fpa.md](../../docs/experiments/0004-energy-ballistics-fpa.md)。

上一阶段 WVR BFM 真实感实验见 [docs/experiments/0005-wvr-bfm-realism.md](../../docs/experiments/0005-wvr-bfm-realism.md)。

上一阶段 DAgger 策略优化实验见 [docs/experiments/0006-dagger-policy-optimization.md](../../docs/experiments/0006-dagger-policy-optimization.md)。

动作历史与平滑约束实验见 [docs/experiments/0007-wvr-action-history-smoothing.md](../../docs/experiments/0007-wvr-action-history-smoothing.md)：平滑策略三 3 种子平均成功率 90.0%，规则教师 89.3%，已略微超过教师；仍未完成 6DoF 重训与传感器观测替换。

WVR/BFM v2 实验见 [docs/experiments/0009-wvr-ffa-v2-win-reward.md](../../docs/experiments/0009-wvr-ffa-v2-win-reward.md)：68 维混战观测、win-focused 奖励、真实 fleet self-play 接口与 checkpoint 自动扩展；通用版 4 机公平 7g 平均 51.0%、异构对手 59%，7g 专精版公平 7g 54.0%（公平份额 25%）。

多快照 league 实验见 [docs/experiments/0010-ffa-snapshot-league.md](../../docs/experiments/0010-ffa-snapshot-league.md)：用通用版、7g 专精版和 0008 基线初始化对手池，训练中滚动追加历史快照；3 机提升到 57%，4 机公平 7g 52.3%，但异构鲁棒性下降，说明固定规则族上的 WVR 微调边际收益已接近平台。

## 下一阶段

1. 在 JSBSim F-16 6DoF 上验证 WVR 训练/评测闭环，并比较 3DoF 与 6DoF 的策略迁移。
2. 改进传感器估计层（多模型滤波、传感器域随机化、RWR 多威胁关联、半主动照射/发射告警），缩小无上帝视角与特权性能的差距。
3. 训练可解释 Router，对比规则 Router、监督预热和 Options/分层 RL。
4. 扩展 2v2、僚机、预警机和防空/电子战代理。
