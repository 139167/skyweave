# 0035　静默的位置如何影响记忆？

[中文研究报告](../research/0035-timing/report.pdf) · [TeX 源文件](../research/0035-timing/report.tex) · [事先固定的协议](0035-timing-protocol.md)

**移动静默后，新组联合训练模型的延迟错误从 245/2,560 增至 256/2,560。增量仅来自 105301。** 其余九个种子的净差为零，其中 105306 有 128 对两侧都错。观察窗口内有无错误和首次错误的时刻应分别保留。

两侧依次读相同的七条消息，最后一条到达时刻相同。左侧开头静默 137 步，末两条消息紧邻。右侧在开头保留 9 步，把其余 128 步放到末两条消息之间。前六条消息之间的静默在同一对里保持一致。第七条到达时，两侧都必须答对才能进入延迟比较。新组联合训练没有因此排除配对。

| 组别 | 联合训练配对数 | 仅左错 | 仅右错 | 两侧都错 | 两侧都未错 | 净增为正 / 零 / 负的种子数 |
|---|---:|---:|---:|---:|---:|---:|
| 旧主档案 | 768 | 0 | 64 | 0 | 704 | 1 / 2 / 0 |
| 旧复测档案 | 2,560 | 0 | 15 | 0 | 2,545 | 1 / 9 / 0 |
| 新组 | 2,560 | 0 | 11 | 245 | 2,304 | 1 / 9 / 0 |

按事先固定的第 128 步指标，净增方向与假设相符，但跨种子证据有限。只延长开头没有让新组联合训练的出错题数增加。把 15 步静默从开头分到前五个间隔也出现净增 11 对，不能认定末次间隔有独特作用。

**事后检查。** 新组主比较截至第 96 步累计出错数为左 44、右 0。第 104 步为左 104、右 76，第 105 步为左 105、右 166。观察截止时间会改变差异方向。这些时间点是看过数据后选取的。另将 105301 联合训练分支的 `1112211` 逐步输入，前六条相邻。左侧一直答对，右侧从第 111 步错到第 128 步。首次错误表本身不记录恢复过程。

下一轮可在新样本上预先固定多个时间窗，记录每题错误持续时长和恢复次数。本轮只判断离线事件状态，没有改变现有飞行策略。

## 研究痕迹

1. `fe7d34c` 在训练新组前固定假设、六种对照、种子和判定规则。旧组用于回归，权重与部分试题已经在 [0034](0034-order-recovery.md) 中观察过。
2. `6026cd6` 加入 `audit-timing` 和测试。沿用 [0033](0033-order-retention.md) 原训练参数，新组 105300–105309 从头训练两次，档案逐字节一致。23 个种子、92 份权重全部复核，合计 94,208 条答题记录。与 0034 共有的 26,624 条按种子、阶段、类别和间隔核对，即时与延迟错误计数一致。
3. `246cf76` 保存[逐题首次错误](../research/0035-timing/first.csv)、[配对计数](../research/0035-timing/pairs.csv)、[来源与权重摘要](../research/0035-timing/sources.csv)、[图表数据](../research/0035-timing/curve.csv)以及导出、复算脚本。逐题表的列名用 1 表示生效、2 表示取消，空单元格表示窗口内未错，0 表示收令当步就错。配对表的 earlier、same、later 只统计两侧均发生延迟错误的题，以右侧相对左侧的首次出错时刻为准。

## 从仓库复查

只需 Python 标准库即可从逐题记录复算 552 行配对计数和 129 个曲线点。报告使用 TeX Live 2025 的 XeLaTeX、ctex、Fandol 和 pgfplots。图 2 直接读取同目录的 CSV。

```bash
python3 docs/research/0035-timing/check.py
mkdir -p runs/validation/0035/tex
out="$PWD/runs/validation/0035/tex"
(cd docs/research/0035-timing && latexmk -xelatex -outdir="$out" report.tex)
```

## 从权重复跑

在仓库根目录运行。先按 0033 生成两份旧档案。新组已有档案时跳过训练。评分文件已存在时保留 `--check` 复核，首次运行才写入。完整权重和本地 JSON 仍留在 `runs/`。本次使用 Python 3.12.13、PyTorch 2.15.0、NumPy 2.5.5，换环境时可能无法逐字节复现。

```bash
set -e
py=.venv/bin/python
base=runs/validation/0035
if test ! -f "$base/new/retention.json"; then
  "$py" -m skyweave.cli probe-retention --seed 105300 --runs 10 --output "$base/new/retention.json"
fi
for group in main extra new; do
  case "$group" in
    main) src=runs/validation/0033 ;;
    extra) src=runs/validation/0033/extra ;;
    new) src="$base/new" ;;
  esac
  target="$base/$group/timing.json"
  if test ! -f "$target"; then
    "$py" -m skyweave.cli audit-timing "$src/retention.json" --output "$target"
  fi
  "$py" -m skyweave.cli audit-timing "$src/retention.json" --output "$target" --check
done
dir=docs/research/0035-timing
"$py" "$dir/export.py" --out "$base/export"
for file in first pairs curve sources; do
  cmp "$dir/$file.csv" "$base/export/$file.csv"
done
```
