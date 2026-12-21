# 0038　一次校准能维持多久？

[中文研究报告](../research/0038-transfer/report.pdf) · [TeX 源文件](../research/0038-transfer/report.tex) · [训练前提交的协议](0038-transfer-protocol.md)

**本轮没有复现 0037 的完整读出个例。** 20 个新种子里，107317、107318 两个联合训练模型在第 512 步将全部 512 题判为无任务，无一模型全判有任务。两个目标模型用最近类中心都未答对全部 256 对，主要复验通过数为 **0/2**。固定第 96 步阈值后，两者也都没有在四个考试时点全对，跨时间通过数为 **0/2**。仅有两个目标模型，不能据此估算一般成功率。

## 保留全部模型

沿用 [0033](0033-order-retention.md) 的训练参数和 [0037](0037-readout-protocol.md) 的试卷。107300–107319 分别训练，独立性来自新种子。每对仅改变第七条消息，生效、取消各一题，两题都对才算一对。按前六条中取消次数的奇偶分两折，同历史下所有时序和末条变体同折。每次用另一折校准，独立判留出折的单题，交换后合并。

原分数为有任务减无任务的 logit。原分类层以零为阈值，当步阈值取训练折两类分数均值的中点，最近类中心按训练折的两类隐状态均值和欧氏距离判分。后两种每个时点重新拟合。固定阈值只取第 96 步的训练折中点。平局均判无任务。下表各列为第 512 步答对的对数，每个模型满分 256。

| 模型 | 组别 | 原分类层 | 当步阈值 | 最近类中心 | 固定阈值 |
|---|---|---:|---:|---:|---:|
| 107317 | 全无任务 | 0 | 192 | 192 | 0 |
| 107318 | 全无任务 | 0 | 252 | 252 | 0 |
| 107305 | 对照 | 245 | 245 | 247 | 245 |
| 其余 17 个，每个 | 对照 | 256 | 256 | 256 | 256 |

目标组没有末步当步阈值全对者，该子组内跨时间通过数记为不可评估。107305 的原答案有两类，11 对原判断相同，按协议留在对照组。全组 20 个模型在第 0 和第 24 步的三种当步判断都全对。

## 冻结第 96 步阈值

四个考试时点都要达到 256 对。表内各格按「固定阈值 / 当步阈值」列出。没有使用考试标签选择阈值或时点。

| 模型 | 第 105 步 | 第 128 步 | 第 256 步 | 第 512 步 |
|---|---:|---:|---:|---:|
| 107317 | 240 / 197 | 256 / 192 | 0 / 192 | 0 / 192 |
| 107318 | 192 / 192 | 192 / 192 | 0 / 252 | 0 / 252 |
| 107305 | 256 / 256 | 256 / 256 | 256 / 256 | 245 / 245 |
| 其余 17 个，每个 | 256 / 256 | 256 / 256 | 256 / 256 | 256 / 256 |

**事后解释。** 107317 在第 128 步用固定阈值全对，到末步两折最高分分别约为 −10.456 和 −10.461，均低于对应的 −9.842 和 −9.825。107318 两折末步最高分都约为 −11.268，也低于 −5.274 和 −5.253。所有题都落在固定阈值的同一侧。两模型末步每一对内，生效分都高于取消分，16 维隐状态均有差别。配对内排序正确仍不足以保证独立判断全对。

**决定。** 暂缓扩展离线读出方法，保留显式任务状态。回到 0030 连续改令闭环基线，分开考核送达、执行和稳定时间。本次未证明信息消失，未测闭环飞行，也没有变更策略或联赛排名。

## 记录和复查

- `f24521d` 在生成权重前固定协议。`fb6cbdb` 增加 [audit-transfer](../../skyweave/evaluation/transfer.py) 和[边界测试](../../tests/test_transfer.py)。原 0037 报告重新判卷一致。
- `3a6a20f` 保存[档案摘要和两折阈值](../research/0038-transfer/manifest.json)、[逐题记录](../research/0038-transfer/observations.csv.xz)和[分时点汇总](../research/0038-transfer/summary.csv)。阈值依次对应留出偶数折、奇数折。逐题表中 prefix 是前六条，last 取 1 生效、2 取消。state_hex 为 16 个小端 float32，logit0、logit1 是原输出，后四列为判断，1 表示有任务。fixed 在非考试点留空。
- [独立复算](../research/0038-transfer/check.py)只需 Python 3.11+ 标准库，重建分组和预测，核对 71,680 条观测、40 个阈值、140 行统计和主判据。[逐步回放](../research/0038-transfer/replay.py)另从本地档案核对 80 份权重摘要，独立构造未补齐的序列，全部状态和原分数差一致。

从仓库根目录复算与编译。绘图直接读取 summary.csv，需 XeLaTeX、ctex、Fandol、pgfplots、pgfplotstable 和 latexmk。

```bash
dir=docs/research/0038-transfer
python3 "$dir/check.py"
out="$PWD/runs/validation/0038/tex"
mkdir -p "$out"
(cd "$dir" && latexmk -xelatex -outdir="$out" report.tex)
```

本地档案不存在时按以下命令重建。逐字节比较依赖原环境，本次为 Python 3.12.13、PyTorch 2.15.0、NumPy 2.5.5，CPU 单精度前向、双精度统计。

```bash
set -e
py=.venv/bin/python
base=runs/validation/0038
dir=docs/research/0038-transfer
if test ! -f "$base/retention.json"; then
  "$py" -m skyweave.cli probe-retention --seed 107300 --runs 20 --output "$base/retention.json"
fi
if test ! -f "$base/transfer.json"; then
  "$py" -m skyweave.cli audit-transfer
fi
"$py" -m skyweave.cli audit-transfer --check
python3 "$dir/export.py" --out "$base/export"
for file in manifest.json summary.csv observations.csv.xz; do
  cmp "$dir/$file" "$base/export/$file"
done
PYTHONPATH=".:${PYTHONPATH:-}" "$py" "$dir/replay.py"
```
