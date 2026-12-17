from pathlib import Path
import csv,numpy as np
root=Path(__file__).resolve().parent
out=root/'results'
def rows(name):return list(csv.DictReader(open(out/name)))
focus=rows('focus.csv')
errors=rows('errors.csv')
pairs=rows('paired.csv')
lines=['# PushT 第五块受控消融','',
'官方提交 f0907464299f29a19844fdcae835f8a47749e5d9，原版 Direct 推理。RTX 5070 Laptop GPU，E1 PushT 权重，起点和种子 0、1、42 均沿用原版复验。每个起点运行四次，50 步预算，成功即停止计分。','',
'两组第 1 步均规划 5 块。前 20 步执行相同的四块。沿用组执行原计划第五块，重算组在第 21 步读取新观测并执行新计划第一块。两侧用各自观测与实际执行的最近 5 步动作更新历史。主实验在第 26 步共同重规划，敏感性实验在第 26、31、36、41、46 步共同重规划。','',
'已验证两组前 20 步的动作和状态一致，前 25 步分别复现原 RH 5 和 RH 4，主实验沿用组完整复现 RH 5。独立按状态重算首次成功步。联合位置误差为推杆和 T 块两个位置误差的平方和开根号，同一步要求联合位置 < 20 且角度误差 < 20°。','',
'| 共同规划间隔 | 种子 | 重算成功 | 沿用成功 | 仅重算成功 | 仅沿用成功 | 都成功 | 都失败 |','|---|---|---:|---:|---:|---:|---:|---:|']
for r in rows('summary.csv'):
 lines.append('| '+' | '.join(r[k] for k in 'period seed refresh keep refresh_only keep_only both neither'.split())+' |')
lines+=['','## 之前的八个翻转回合','','数字是首次成功步，× 代表未成功。RH 4 原先在第 21、41 步重规划，RH 5 原先在第 26 步重规划。','',
'| 行号 | 原 RH 4 | 原 RH 5 | 主实验重算 | 主实验沿用 | 每 5 步重算组 | 每 5 步沿用组 |','|---|---:|---:|---:|---:|---:|---:|']
for r in focus:
 lines.append('| '+r['row']+' | '+' | '.join(r[k] if int(r[k]) else '×' for k in 'rh4 rh5 refresh25 keep25 refresh5 keep5'.split())+' |')
lines+=['','## 主实验逐例误差','','位置和角度按此顺序列出。成功时记录首次成功步，失败时列出两种误差相对各自阈值的最大值最小的那一步。该步用于诊断，不改变判分。','',
'| 行号 | 组别 | 第 25 步位置 / 角度 | 诊断步 | 位置 / 角度 | 推杆误差 | T 块误差 |','|---|---|---|---:|---|---:|---:|']
for r in focus:
 for arm,label in [('refresh25','重算'),('keep25','沿用')]:
    ee=[e for e in errors if e['row']==r['row'] and e['arm']==arm]
    def fmt(e):return f"{float(e['joint']):.2f} / {float(e['angle']):.2f}°"
    v=ee[-1] if int(r[arm]) else min(ee,key=lambda e:max(float(e['joint']),float(e['angle'])))
    lines.append(f"| {r['row']} | {label} | {fmt(ee[24]) if len(ee)>=25 else '已成功'} | {v['step']} | {fmt(v)} | {float(v['agent']):.2f} | {float(v['block']):.2f} |")
lines+=['','[完整配对表](results/paired.csv) · [逐步误差](results/errors.csv) · [分种子汇总](results/summary.csv)','',
'配对表中 0 表示未成功，其他数值为首次成功步。refresh 表示第 21 步重算，keep 表示沿用，后缀 25 或 5 为第 26 步起的规划间隔。delta21 表示第 21 步指令位移差的模，单位为仿真坐标。']
(root/'REPORT.md').write_text('\n'.join(lines)+'\n')
with (root/'REPORT.md').open('a') as f:
    f.write("""
## 如何解释结果

87 个起点在前 20 步成功。剩余 213 个起点中，重算组和沿用组在主实验最终分别成功 171 和 172 次。第 25 步结束时，全体累计成功 222 和 215 次。此时只有重算成功的 8 例里，沿用组随后追回 7 例。只有沿用成功的 1 例中，重算组随后也达标。早期优势主要体现为更快完成。

主实验最终成功率 86.00% 和 86.33%，仅重算成功 2 例，仅沿用成功 3 例，双侧精确 McNemar 检验 p=1.00。每 5 步共同规划时两组均为 86.33%，仅各自成功 3 例。配对分歧数量较小，不能据此证明两种策略等效。

两种后续节奏下，363829 和 1946720 始终受益于重算。前者推杆靠近目标，后者在共同规划前已完成。1200684 和 429182 始终受益于沿用。429182 的重算组在第 25 步两项误差反而更低，但第 34 步只有沿用组同时过线，说明第 25 步误差不足以预测结局。

1774503 在主实验重算后角度未达标，改用密集规划则双方都失败。94122 和 754352 在主实验双方均失败，后者位置仅差约 0.07。密集规划下前者仅重算成功，后者双方都成功。1920109 主实验双方都成功，密集规划下仅沿用成功。八例来自先前的翻转筛选，整体效应以 300 个起点为准。

复现时在 bench/fifth 执行 ./run.sh，再执行 ../../env/bin/python analyze.py 和 ../../env/bin/python report.py。依赖本地原版复验数据及完整 PushT 环境。
""")
