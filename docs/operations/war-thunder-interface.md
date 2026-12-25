# 《战争雷霆》与授权外部 Pilot Bridge

更新于 2026-12-25。本页记录部署边界的可行性核对和已经实现的传输层。当前结论是：**没有可合规直接接管《战争雷霆》实时对战的外部控制接口，Skyweave 尚未接入游戏，也没有进行真人联机评测。**

## 官方边界核对

- 战争雷霆客户端可在本机回环/局域网提供 `127.0.0.1:8111` 本地服务。官方论坛讨论指出其部分字段取决于客户端选择的遥测，载具与模式之间并不保证一致，武器和弹药状态也未必存在可依赖的通用字段。[Why don't we have an API for War Thunder?](https://forum.warthunder.com/t/why-dont-we-have-an-api-for-war-thunder/90815/46)、[Weapon and ammunition info in localhost](https://forum.warthunder.com/t/weapon-and-ammunition-info-in-localhost/345655/2)
- 官方社区讨论明确提醒，处理游戏画面信息可能被视为作弊，并建议只使用官方本地接口。[官方论坛本地 API 讨论](https://forum.warthunder.com/t/why-dont-we-have-an-api-for-war-thunder/90815/41?page=3)
- Gaijin 服务条款禁止使用软件自动化游戏过程、修改游戏或绕过反作弊，也限制未获授权的第三方软件与连接。[Gaijin Terms of Service](https://legal.gaijin.net/en/termsofservice)

由此确定三条硬约束：

1. 不读取游戏内存、不识别或处理屏幕画面、不注入鼠标键盘、不修改网络包、不绕过反作弊。
2. 本地 8111 遥测即使可读，也不能据此假定允许闭环自动驾驶或与真人公平竞技。
3. 真实联机自动战斗必须取得 Gaijin 明确授权的测试能力或由获授权方提供外部观测与控制接口。没有授权时，模型只运行在 Skyweave 仿真、回放或合法外部测试环境中。

## 已实现的 Pilot Bridge

`skyweave/interface/bridge.py` 与 CLI `pilot-bridge` 提供授权外部数据源到现有 `Airman` 的传输和安全边界：

- 仅绑定 `127.0.0.1`，没有远程监听模式。
- `POST /v1/decide` 要求 `Authorization: Bearer ...`，令牌从环境变量读取，不写入日志；`GET /healthz` 只返回就绪状态。
- 请求大小上限 16 KiB，JSON 数字必须有限，观测维度必须与当前 BVR/WVR 专家的 schema 一致。
- 每个请求带 `session_id`、严格递增 `seq`、`sent_monotonic_s` 和 `mission_time_s`。过旧、未来偏差、重复序号和乱序包分别拒绝，HTTP 状态为 408 或 409。
- 新 `session_id` 会重置 Airman。并发请求由互斥锁串行化，只有完整校验和命令提交成功后才推进序号。
- 响应带 `ttl_s=0.5` 与 `expires_monotonic_s`，并明确给出过期失效动作 `hold`、`[0,0,0]`，避免通信中断后继续使用旧控制量。
- BVR 返回 9 选项之一，WVR 返回 3 维连续动作，外部人工向量/保持命令可附带版本化 `commands`，响应含回执。

请求核心字段：

```json
{
  "schema": "skyweave.pilot-bridge.v1",
  "session_id": "sortie-001",
  "seq": 42,
  "sent_monotonic_s": 123.45,
  "mission_time_s": 21.0,
  "phase": "wvr",
  "own": {
    "position_ned_m": [0, 0, -7000],
    "velocity_ned_mps": [250, 0, 0],
    "roll_rad": 0.1,
    "pitch_rad": 0.0,
    "yaw_rad": 0.2
  },
  "observation": [0.0]
}
```

示例里的 `observation` 只是形状示意。BVR 局部专家需要 80 维 `bvr_local_v1` 观测，WVR v3 需要 46 维连续局部观测。外部适配器只能使用已获授权的本机仪表和传感器估计填充这些向量，不得用目标真值、内存读取或屏幕识别替代。

## 已验证范围

- `tests/test_bridge.py` 覆盖 BVR 选项、WVR 连续动作、人工向量命令与回执、会话重置、Bearer 鉴权、过期/乱序/维度错误拒绝，以及真实回环 HTTP 请求。
- 使用实际 `make_airman("bfm")` 权重和本机状态调用 Bridge 时，零观测烟测可返回 BVR `CRANK_SUPPORT_L` 选项与 WVR 连续动作，证明检查点和桥的事件类型已接通。该烟测不代表有效游戏遥测或真人对抗成绩。

## 尚缺的真实部署条件

- 获授权的外部控制通道和书面使用范围。
- 可稳定取得的实时本机姿态/速度、雷达/目视航迹、RWR、武器与反制状态。战争雷霆本地 8111 当前不提供足以复现 Skyweave BVR 传感器契约的通用敌方航迹字段，也不能作为未授权控制通道。
- 座舱到策略的观测归一化、策略指令到获授权控制器的语义映射、端到端延迟与丢包实测。
- 在离线回放对齐后，先获授权测试环境、再真人评测。

在这五项完成前，`pilot-bridge` 是供合法外部数据源使用的部署接口，不是战争雷霆外挂，也不能被描述为已接入游戏。
