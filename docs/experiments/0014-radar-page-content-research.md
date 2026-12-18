# 实验 0014：按 F/A-18C / JF-17 传感器文档重构雷达页内容

## 修正原因

前一版只把画面做成绿色方形，但仍是“以本机为中心的平面位置地图”，纵轴不是
距离、横轴不是相对方位，也没有 track file、L&S、目标高度/Mach、闭合率、
高差、航迹角、LAR 等雷达页语义。用户指出后，重新按 DCS 文档核对 F/A-18C
`RDR ATTK` 与 JF-17 `KLJ-7` 的信息组织。

## 资料核对

本轮非涉密研究只参考公开的 DCS 模拟手册与操作说明：

1. Digital Combat Simulator, *DCS F/A-18C Early Access Guide*：
   - RWS/TWS 是 B-scope；纵轴距离、横轴相对方位；
   - RWS 有方位扫描、bar、PRF（MED/HI/INTL）、TDC 光标处覆盖高度上下界；
   - TWS 最多显示 10 个 trackfile，并保留 raw hits；HAFU 带 aspect stem，
     L&S/DT2 以及最多 8 个排序目标；
   - L&S/DT2/光标目标显示 Mach、高度、闭合率、高差、目标航迹和发射区。
2. Hoggit DCS Wiki, *F/A-18C — A/A RDR ATTK Format*：
   - 距离档 5–120 NM，侧边刻度约为量程的 25%；
   - 方位扫描、1/2/4/6 bars、PRF HI/MED/INTL；
   - L&S 的 Vc、与天线仰角游标关联的高度差、地面航迹和 Launch Zone。
3. FlyAndWire, *JF-17: KLJ-7 Radar Overview*：
   - 明确区分空对空 B-scope（距离/相对方位）与空对地 PPI；
   - KLJ-7 方位 ±15°/±30°/±60°、1–4 bars；TWS 有独立扫描组合；
   - 距离档 10/20/40/80 NM，右侧量程刻度和遮挡；
   - HI/MED/AUTO PRF；左侧 elevation strobe；光标处实时高度上下界；
   - 雷达页底部显示本机速度与高度。
4. FlyAndWire *DCS JF-17 Flight Manual*：
   - TWS 最多 10 个 trackfile；
   - notch/超出扫描阈值时可进入最多 8 秒 MEM；
   - 三角符号给目标运动方向，可同时攻击两个目标。
5. DCS JF-17 操作说明：
   - INTC 主模式下传感器页面在 A/A Radar、SMS、HSD 间切换；
   - HSD 显示数据链目标、雷达扫描锥和 SD-10 射程；RWR 是独立接收机页面。

## 映射到 Skyweave

当前模拟是通用 3DoF 飞机和通用脉冲多普勒雷达，不应伪装成 APG-73 或 KLJ-7
的完整复刻。页面只显示模型真正拥有的数据，并明确标出缺失项：

| 文档语义 | Skyweave 当前内容 |
|---|---|
| A/A B-scope | 横轴 ATA ±60°，纵轴距离 0–120 km，本机符号在零距离/零方位 |
| 雷达模式 | 通用 TWS / track-while-scan；有锁定航迹时标 `TWS/LOCK` |
| 距离档 | 120 km / 65 NM |
| 方位扫描 | ±60° |
| bars / PRF / 仰角条 | **未建模，显示 N/A**，不伪造 |
| scan / coast | 2.0 s / 3.0 s，来自实际 `SensorConfig` |
| trackfile | 当前单目标模型 `TRACK FILE 1/10`，显示 LOCKED/TWS/MEMORY |
| 目标数据 | 估计距离 NM/km、ATA、高度 KFT/km、Mach、Vc kt、高差、地面航迹、目标角 |
| 航迹质量 | source、age、quality、位置/速度 σ |
| LAR | 使用模型的 5–60 km + 角度 + radar lock 包线显示 IN ENVELOPE / NO SOLUTION |
| L&S / DT2 / HAFU / MSI | 当前只有单目标锁定航迹；DT2、IFF HAFU、外部 MSI donor **未建模** |
| RWR | 通用 RWR 告警/粗方位/强度，作为外围告警与侧栏显示，不冒充 ALR-400 页面 |
| HSD / 数据链网络 | 当前无多机数据链态势页，明确显示 `MSI OFFBOARD: NONE — not modeled` |

## 交互观看器

新增离线单文件 HTML，不需要服务器：

```bash
./.venv/bin/python -m skyweave.cli bvr-viewer \
  --checkpoint artifacts/ppo_bvr_sensor.pt \
  --seed 20006 \
  --output artifacts/viewer/bvr_interactive.html
```

页面顶部按钮：

- `全局`：全局真值调试视角；
- `载机视角`：跟随所选载机的用户旁观相机；
- `载机传感器`：只显示该机的机载传感器/航迹估计；
- `蓝方载机 / 红方载机`：切换观察对象；
- 播放/暂停、0.5×/1×/2×、时间轴。

也支持 URL 固定初始状态，便于分享：

```text
bvr_interactive.html?view=sensor&aircraft=red&t=19.5&paused=1
```

快捷键：`1/2/3` 切全局/载机/传感器，`Q/E` 切蓝/红，`Space` 播放暂停。

实现：`skyweave/replay/bvr_interactive.py`；入口：CLI `bvr-viewer`。
预览图：

- `artifacts/viewer/bvr_view_global.png`
- `artifacts/viewer/bvr_view_aircraft.png`
- `artifacts/viewer/bvr_view_sensor.png`

## 后续模型缺口

页面已经把“未建模”与“已估计”分开，下一步若继续贴近 DCS，需要模型本身先增加：

1. RWS / LTWS / TWS / STT 模式状态机；
2. 可设置的方位/bar/PRF/仰角扫描体积，而非单一 ±60° 锁定锥；
3. 多目标 trackfile、raw hit、track quality/age-out、MEM、rank、L&S/DT2；
4. IFF/HAFU 与外部数据链 donor/MSI；
5. 独立 RWR 页、HSD 数据链页、导弹 LAR/DLZ 计算。

在这些模型存在前，界面会继续显示 N/A，而不是用 UI 假装系统已经具备。
