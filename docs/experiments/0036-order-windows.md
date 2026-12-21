# 0036　错误从何时开始，持续了多久？

[中文研究报告](../research/0036-windows/report.pdf) · [TeX 源文件](../research/0036-windows/report.tex) · [预先固定的协议](0036-windows-protocol.md)

**新组没有复现预期的方向反转。** [0035](0035-order-timing.md) 在看到曲线后选出的两个时点，本轮在训练前固定。对相同的七条消息，右侧将左侧开头的 128 步静默移到末两条消息之间。第七条到达时记为第 0 步，之后只输入静默。表中差值是右侧减左侧的累计出错题数，一道题只要在截止步内错过一次就计入。

| 联合训练组 | 配对数 | 第 24 步 | 第 96 步 | 第 105 步 | 第 128 步 | 第 256 步 | 第 512 步 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧组 105300–105309 | 2,560 | 0 | −44 | +61 | +11 | 0 | 0 |
| 新组 106300–106319 | 5,120 | +51 | +70 | +72 | +95 | −5 | 0 |

主判断要求新组联合训练的差值在第 96 步为负、第 105 步为正。20 个新种子中也没有一个单独满足这两个条件。直接微调分支汇总为 −11 和 +33，排除了 23 对即时错误，属于次要比较。

新组联合训练两侧没有即时错误。到第 512 步，两侧都在相同的 640 对题上出错，分别累计错了 220,906 和 235,512 步。每侧各 640 段错误都持续到末步，窗口内未观察到恢复或再次出错。观察结束时尚未恢复的错误段只能给出持续时长的下界。

**事后检查。** 种子 106306、106312、106313、106315 的联合训练模型在末步对这批题一律判断为无任务，106319 一律判断为有任务。其余 15 个模型全部答对。将新组联合训练的 10,240 条序列去掉补齐部分后逐步输入，全部 513 个评分时点与批量记录一致。这只能说明输出趋同。下一步可用末条消息不同、其余输入相同的序列检验内部状态是否仍保留区别。这里没有验证闭环飞行能力。

## 可追溯记录

- `7bf0880` 在训练前固定主判断和六个观察窗口。沿用 [0033](0033-order-retention.md) 的训练参数和 [0035 的移动末次间隔对照](0035-timing-protocol.md)。
- `fa26a0b` 增加 `audit-windows` 和边界测试。两组共 120 份权重通过档案复核。每个阶段各 256 对，共 61,440 条序列。
- `dae2641` 保存[逐题区间](../research/0036-windows/episodes.csv)、[窗口表](../research/0036-windows/windows.csv)、[持续时间](../research/0036-windows/duration.csv)、[累计曲线](../research/0036-windows/curve.csv)、[权重与档案摘要](../research/0036-windows/sources.csv)。使用 [check.py](../research/0036-windows/check.py) 复核旧组 20,480 条序列截至第 128 步的首次错误，以及两组共 720 行窗口统计、240 行持续时间统计和 513 个曲线点。

逐题区间表中，1 表示生效，2 表示取消，七位列名按消息顺序排列。空白表示全程正确，`96-512` 表示从第 96 步连续错到第 512 步，多个区间用空格分开。原始区间保留第 0 步错误，只要一侧当步出错，后续统计即排除整对。持续时间表的 `censored` 是末步尚未恢复的题数，`relapses` 是恢复后再次出错的题数。

## 复查与重跑

在仓库根目录用 Python 3.11 或更新版本的标准库复算。编译报告需 XeLaTeX、ctex、Fandol 和 pgfplots，图 1 直接读取同目录的曲线表。

```bash
python3 docs/research/0036-windows/check.py
mkdir -p runs/validation/0036/tex
out="$PWD/runs/validation/0036/tex"
(cd docs/research/0036-windows && latexmk -xelatex -outdir="$out" report.tex)
```

如需从权重复跑，先按 0035 生成 105300–105309 的档案。以下命令只在缺少新组档案时训练，已有报告仅重新判卷。原始 NPZ 和 JSON 留在本地。逐字节比较依赖环境，本次使用 Python 3.12.13、PyTorch 2.15.0、NumPy 2.5.5。

```bash
set -e
py=.venv/bin/python
base=runs/validation/0036
dir=docs/research/0036-windows
if test ! -f "$base/new/retention.json"; then
  "$py" -m skyweave.cli probe-retention --seed 106300 --runs 20 --output "$base/new/retention.json"
fi
for group in old new; do
  source_file="$base/new/retention.json"
  if test "$group" = old; then source_file=runs/validation/0035/new/retention.json; fi
  target="$base/$group/windows.json"
  if test ! -f "$target"; then
    "$py" -m skyweave.cli audit-windows "$source_file" --output "$target"
  fi
  "$py" -m skyweave.cli audit-windows "$source_file" --output "$target" --check
done
"$py" "$dir/export.py" --out "$base/export"
for file in episodes duration windows sources; do
  cmp "$dir/$file.csv" "$base/export/$file.csv"
done
PYTHONPATH=. "$py" "$dir/replay.py"
```
