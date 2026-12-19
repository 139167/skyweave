# 0024 — 受感知限制的 WVR/BVR 战术行为修正与重训

目标：让策略在非全知传感器条件下表现为可信的空战行为——丢失目标后
主动搜索并重新捕获、获得射击机会并能转化为命中、只在真实告警下防御、
发射后尽可能保持雷达照射支持导弹；不把超时或刷箔条当作收益来源。这是
行为可信度目标，不宣称完整战斗真实性。

## 先冻结诚实基线

在修改任何环境契约之前，用旧代码评估旧 FOV WVR 与旧 BVR RWR 王并保存
复现视频：

- WVR `artifacts/baseline_wvr_fov_v1_eval.json`（32 场）：胜 43.75%、
  阵亡 6.25%、超时 50%；机炮解算步占比 4.94%；82 发射 14 命中；
  选项 LEAD 55.4% / PURE 39.4% / CLIMB 5.2%；视频在 74.5 s 阵亡，
  终局选项 PURE_PURSUIT。
- BVR `artifacts/baseline_bvr_rwr_king_eval.json`（64 场）：直接胜
  21.9%、阵亡 1.6%、融合 21.9%、超时 54.7%；每局发射 1.91、命中 14、
  PK 11.5%、浪费 0.59、照射丢失 1.53；支持比 22.3%；箔条 0.52/局；
  PRESS 68.4% / CRANK 30.5%，BEAM/NOTCH 几乎为 0。
- 视频：`baseline_wvr_fov_v1.mp4`、`baseline_bvr_rwr_king.mp4`。
  旧权重与下述新契约不兼容，这是唯一有效的改动前后对比。

## WVR：搜索、记忆、承诺与交战压力

文件：`skyweave/core/wvr_tactics.py`、`wvr_versus.py`、
`training/wvr_tactics.py`、`training/wvr_hard.py`、`replay/wvr_tactics.py`。

- 选项扩展为 9 个，新增 `SEARCH`；观测 59 维：54 基础特征 + 丢失时间、
  最后目视方位误差、方位有效位、航迹年龄 + 9 个上一选项位。
- 无接触时释放旧选项中的“丢失追踪转向”，环境强制归一化为 `SEARCH`，
  只能通过前向 60° 视觉锥重新捕获；`PURE` 不再静默搜索。扫描按时间/
  航向做扇扫。最近目视方位只记录最后可见方位，不泄漏后续真值。
- 统一状态初始化 `_init_tactical_state`，供 `reset()` 与
  `wvr_versus.py` / 回放中的 `object.__new__` 适配器共用。
- 最短保持 2 个决策步，新机炮威胁或重新捕获可抢占；提高切换代价。
- 奖励：胜 +160、阵亡/坠地 −160、超时 −160（超时按任务失败处理）、
  互毁 −60；追踪/角度/能量塑形仅在传感器航迹存在时生效；仅对真实
  传感器机炮解算给每步小奖励；每次丢失后首次重新捕获给一次性小奖励。
- 教师：无接触必选 `SEARCH`；有接触按几何规则，绝不选 `SEARCH`。
- 防御开局距离由 1300 m 调整为 3000 m：1300 m 在前向视场下红方 0.5 s
  内即开火命中，属于不可恢复几何；3000 m 下教师可先搜索再捕获并获胜。
- `threat_break_response_rate` 等审计指标加入评测输出；超时不再记正分。

训练与结果：

- Pilot `runs/wvr_tactics_pilot`（种子 601，BC 16k + PPO 至 49,152）：
  100 场 `artifacts/wvr_tactics_pilot_eval.json`：胜 55%、阵亡 0%、
  超时 45%；机炮解算步占比 5.87%；284 发射 55 命中（19.4%）；
  重新捕获率 100%、平均延迟 9.29 s；首次解算中位 57.5 s，63/100 场
  出现解算；首射前阵亡 0；选项 LEAD 73.2% / PURE 14.1% / SEARCH 12.6%。
- 扩展 `runs/wvr_tactics_expanded`（种子 602，BC 20k + PPO 至 98,304），
  候选归档 `artifacts/ppo_wvr_tactics_v2.pt`：
  - 标准 100 场 `artifacts/wvr_tactics_expanded_eval.json`：与 pilot
    相同（胜 55%、阵亡 0%、超时 45%、解算步 5.87%、19.4% 命中率、
    重新捕获率 100%）。
  - 防御开局 50 场 `artifacts/wvr_tactics_expanded_defensive_eval.json`：
    胜 98%、阵亡 0%、超时 2%；威胁破转响应率 100%；首次解算中位 29 s，
    50/50 出现解算；180 发射 49 命中（27.2%）；重新捕获率 95.2%、
    延迟 10.33 s；选项 LEAD 56.3% / SEARCH 38.2% / CLIMB 3.5% /
    HIGH_YOYO 2.0% / BREAK 极小。
  - 视频：`artifacts/videos/wvr_tactics_expanded.mp4`（种子 730000，
    45.5 s 机炮命中）。

负结果：标准开局超时仍 45%（受规则目标机行为与教师上限影响）；
标准开局从不选择 BREAK（无防御压力的持续追击场景）；搜索期速度约
234–264 m/s，仍高于最佳能量区间。未晋升为“王者”。

## BVR：正确门限、区分机动、纪律化防御与支持

文件：`skyweave/core/bvr_duel.py`、`training/bvr_duel.py`。

- 所有发射路径统一使用 `launch_dlz_threshold`，删除 `_option_to_action`
  中硬编码 0.55。低于门限不可能发射。
- BEAM：不降高、保速，转向威胁正切；NOTCH：在 2500 m 以上加入下降，
  进入地杂波，且只有 NOTCH 允许释放箔条。测试按飞行命令区分二者。
- 箔条改为独立资格判断 `_chaff_release_ready`：RWR 发射告警、发射年龄
  0.5–15 s、告警强度 ≥0.60、NOTCH 选项、冷却结束、余弹可用；每次发射
  告警只释放一包（记录已用发射年龄），代价计入奖励；不读取真实导引头
  状态。
- 观测仅新增机载可观测信息 `duel_own_missile_age_norm`（己方导弹年龄），
  共 82 维；不暴露来袭导弹真值距离/时间。
- 安全罩在告警下允许 BEAM 或 NOTCH，缺省防守改为 BEAM，不再强制 NOTCH。
- 教师：在威胁更急迫前优先保持己方 SARH 照射与支持；仅在箔条资格
  满足时选 NOTCH 释放一包，否则粘滞 BEAM；删除“持续告警即死守 NOTCH”。
- 奖励：超时 −250（不优于阵亡）、阵亡 −250、胜 +300；己方导弹受照射
  支持时给限幅每步奖励，可避免的照射丢失额外受罚；发射本身不奖励；
  保留浪费导弹与诱饵计分；`_checkpoint_score` 对超时记负分。
- 评测输出新增：发射与 DLZ 质量、每真实发射箔条数、告警下
  NOTCH/BEAM/CRANK 占比、己方导弹受支持飞行占比、各对手分档结果。

训练与结果：

- Pilot v1（`runs/bvr_duel_pilot`，种子 701，40,960 步）暴露缺陷：
  96 场告警下 NOTCH 87.3%/BEAM 0%，箔条 1.51 包/发射。定位为安全罩
  强制 NOTCH、教师粘滞 NOTCH、箔条每冷却即放；修正上述三处。
- Pilot v2（种子 702，61,440 步，BC 24,000）：
  `artifacts/bvr_duel_pilot_v2_eval.json`：直接胜 20.8%、阵亡 4.2%、
  融合 41.7%、超时 33.3%；PK 25.3%；箔条 0.785/发射；支持比 25.0%；
  告警下 NOTCH 3.2%/BEAM 78.6%/CRANK 14.6%。视频
  `bvr_duel_pilot_v2.mp4`（174 s，转 WVR）。
- 扩展（`runs/bvr_duel_expanded`，种子 703，102,400 步，BC 24,000），
  最佳候选归档 `artifacts/ppo_bvr_duel_v2.pt`：
  - `artifacts/bvr_duel_expanded_best_eval.json`（96 场，四档各 24）：
    直接胜 22.9%、阵亡 6.25%、融合 37.5%、超时 33.3%；每局发射 0.78、
    命中 22、PK 29.3%、浪费 0.125、照射丢失 0.531；箔条 0.604/局、
    0.773/发射；支持比 32.4%；雷达锁定 85.8%；告警下 NOTCH 4.0% /
    BEAM 84.8% / CRANK 7.5%；平均发射 DLZ 质量 0.909；PRESS_DRY 80.9% /
    CRANK 12.1% / BEAM 6.1% / LAUNCH 0.6%。
    分档直接胜/超时/阵亡：ace_crank 8.3%/50%/8.3%；aggressive
    29.2%/25%/16.7%；defensive 29.2%/16.7%/0%；drag 25%/41.7%/0%。
  - 同批最终权重 `artifacts/bvr_duel_expanded_final_eval.json`：
    直接胜 17.7%、阵亡 2.1%、融合 42.7%、超时 37.5%、PK 24.3%、
    支持比 26.2%、箔条 1.086/发射、NOTCH 3.2%/BEAM 78.8%。
  - 视频：`artifacts/videos/bvr_duel_expanded.mp4`（种子 30008，
    ace_crank 规则对手，174 s，转 WVR）。

负结果：直接胜率仍仅约 18–23%，融合与超时仍偏高；扩展最佳阵亡 6.25%
高于基线 1.6%（pilot v2 为 4.2%），属于支持照射与防守取向带来的代价；
DRAG 选项从未使用；BVR 候选未获准替换任何“王者”。

## 检查点契约

- WVR 战术/MoE/残差检查点记录并校验观测名、选项名与 schema 版本；
  BVR 选项检查点同样校验观测名与选项名，加载不匹配名称时直接拒绝。
- WVR 残差策略按特征名选择冻结王者的 33 个基础特征，不再按位置切片。
- 旧 54 维/8 选项 WVR 与 81 维 BVR 权重显式不兼容新加载器，不提供兼容层。

## 测试与复现命令

新增/更新：`tests/test_wvr_tactics.py`、`tests/test_bvr_duel.py` 覆盖
无接触不追踪且只能视觉重捕获、PURE 不静默搜索、保持与威胁抢占、
超时不优于阵亡、BVR 门限、BEAM/NOTCH 命令不同、箔条告警/冷却/单包约束、
安全罩允许 BEAM、教师支援优先与不读取来袭真值、名称校验、残差按名选特征、
WVR 防御开局可搜索重建接触、回放适配器初始化。全量 `pytest`：
114 passed。

```bash
PYTHONPATH=. ./.venv/bin/pytest
PYTHONPATH=. ./.venv/bin/python -m skyweave.cli wvr-tactics-eval \
  --checkpoint artifacts/ppo_wvr_tactics_v2.pt --episodes 100 \
  --output artifacts/wvr_tactics_expanded_eval.json
PYTHONPATH=. ./.venv/bin/python -m skyweave.cli wvr-tactics-eval \
  --checkpoint artifacts/ppo_wvr_tactics_v2.pt --episodes 50 \
  --start-kind defensive \
  --output artifacts/wvr_tactics_expanded_defensive_eval.json
PYTHONPATH=. ./.venv/bin/python -m skyweave.cli wvr-tactics-replay \
  --checkpoint artifacts/ppo_wvr_tactics_v2.pt --seed 730000 \
  --output artifacts/videos/wvr_tactics_expanded.mp4 \
  --poster artifacts/videos/wvr_tactics_expanded.png
PYTHONPATH=. ./.venv/bin/python -m skyweave.cli bvr-duel-eval \
  --checkpoint artifacts/ppo_bvr_duel_v2.pt --episodes-per-profile 24 \
  --output artifacts/bvr_duel_expanded_best_eval.json
PYTHONPATH=. ./.venv/bin/python -m skyweave.cli bvr-duel-replay \
  --checkpoint artifacts/ppo_bvr_duel_v2.pt --no-self-play \
  --opponent-profile ace_crank --seed 30008 \
  --output artifacts/videos/bvr_duel_expanded.mp4 \
  --poster artifacts/videos/bvr_duel_expanded.png
```
