# 0037　同样的答案，意味着忘记了吗？

[中文研究报告](../research/0037-readout/report.pdf) · [TeX 源文件](../research/0037-readout/report.tex) · [预先提交的协议](0037-readout-protocol.md)

**只看答案无法判断内部信息是否丢失。** [0036](0036-order-windows.md) 有五个联合训练模型在第 512 步各自只给一种答案。固定其他输入，只改变第七条消息，五个模型均不能用原分类层答对一整对。用预设的最近类中心方法从当步 GRU 状态读出末条消息，**1/5 个模型通过 256 对全对的主判据**。这个模型只调阈值也能全对。其他四个都没有通过。

## 末步逐模型结果

| 种子 | 原判断 | 状态相同 | 原分数相同 | 生效分更高 | 只调阈值答对 | 最近中心答对 |
|---|---|---:|---:|---:|---:|---:|
| 106306 | 全无 | 0 | 0 | 250 | 154 | 192 |
| 106312 | 全无 | 0 | 0 | 256 | 256 | 256 |
| 106313 | 全无 | 0 | 0 | 256 | 252 | 252 |
| 106315 | 全无 | 0 | 0 | 252 | 221 | 192 |
| 106319 | 全有 | 12 | 13 | 239 | 101 | 101 |

每格计对数，分母 256。原分数为有任务减无任务的 logit。前六条中取消次数的奇偶决定两折，同一历史的全部时序和末条变体同折。每个模型、每个时点分别用一折拟合，在另一折独立判断单题，再交换。两题都对才计一对。第 0 步所有模型、全部七个时点的其余 15 个对照模型，三种方法都答对 256 对。

- **原阈值可以解释部分错误。** 106312 原分数全部为负，训练折估计的阈值能在留出历史上分开两类。106306 在第 96 步原判断已全部相同，最近类中心仍能答对 256 对，到末步降至 192 对。逐时点重新拟合不能证明一套固定参数可跨时点使用。
- **状态相同时存在硬限制。** 106319 的 12 对在本次 CPU 单精度前向中 16 个坐标逐一相等。任何只看该状态的确定性分类器都不能同时答对。另有一对状态不同、原分数相同。
- **读出失败不能证明遗忘。** 106315 在末步只调阈值比最近类中心多答对 29 对。状态仍有差别时，这些方法无法排除微弱残留、非线性编码或跨历史泛化困难。

## 事后检查

1. 计算全卷最低生效分数减最高取消分数。106312 为 +2.82656，106313 为 +0.02359，另三个为负。106313 存在全对的阈值，但借助了考试标签，保留原有 252 对的留出成绩。
2. 将 106319 的同一份权重转为双精度，从零状态重新计算。上述 12 对末步距离均变为正，范围约 3.39 × 10⁻⁸ 至 2.04 × 10⁻⁷，原判断仍全为有任务。精度影响相等判据。这里没有证明双精度能稳健恢复记忆。

这是已看过的离线分类器上的诊断。保持现有记忆结构，继续由显式规则维护确定的任务状态。预留 107300–107319 复验，单独考察固定阈值能否跨时间泛化。没有改动飞行策略、闭环评测或联赛排名。

## 留档与复查

- `52646ec` 在查阅配对状态前固定协议。`0b81198` 实现 [audit-readout](../../skyweave/evaluation/readout.py) 和[边界测试](../../tests/test_readout.py)。复核 0036 新组全部 80 份权重和分数，仅取 20 个联合训练模型做诊断，[来源摘要](../research/0036-windows/sources.csv) 中对应 new / rehearsal。
- `162cf43` 保存[逐题记录](../research/0037-readout/observations.csv.xz)、[逐模型汇总](../research/0037-readout/summary.csv)、[五模型曲线](../research/0037-readout/curve.csv)与[双精度检查](../research/0037-readout/precision.csv)。逐题表用 XZ 压缩。prefix 是前六条，last 是末条，1 表示生效，2 表示取消。state_hex 按 16 个小端 float32 编码，logit0 和 logit1 保留原值，末三列是各方法的判断，1 表示有任务。
- [独立复算](../research/0037-readout/check.py)用 Python 3.11+ 标准库从逐题记录重算两折预测、140 行统计和图 1，对照 0036 区间逐题核验 71,680 条判断，检查双精度表对应的 12 对。[逐步回放](../research/0037-readout/replay.py)另用本地权重重建未补齐的序列，核对全部状态和原分数差，重跑双精度检查。

在仓库根目录执行。编译报告需 XeLaTeX、ctex、Fandol、pgfplots 和 latexmk。

```bash
dir=docs/research/0037-readout
python3 "$dir/check.py"
out="$PWD/runs/validation/0037/tex"
mkdir -p "$out"
(cd "$dir" && latexmk -xelatex -outdir="$out" report.tex)
```

如需从权重复跑，缺少档案时先按 0036 重建新组。逐字节比较依赖原环境，本次使用 Python 3.12.13、PyTorch 2.15.0、NumPy 2.5.5。导出脚本会核对 0036 的档案和权重摘要。

```bash
set -e
py=.venv/bin/python
dir=docs/research/0037-readout
base=runs/validation/0037
if test ! -f "$base/diagnosis.json"; then
  "$py" -m skyweave.cli audit-readout --output "$base/diagnosis.json"
fi
"$py" -m skyweave.cli audit-readout --output "$base/diagnosis.json" --check
python3 "$dir/export.py" --out "$base/export"
PYTHONPATH=".:${PYTHONPATH:-}" "$py" "$dir/replay.py" > "$base/export/precision.csv"
for file in summary.csv curve.csv observations.csv.xz precision.csv; do
  cmp "$dir/$file" "$base/export/$file"
done
```
