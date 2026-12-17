from pathlib import Path
import csv
base=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((base/f'results/{name}.csv').open()))
S,F,C,G,D=map(read,['summary','focus','checks','geometry','vs_h1'])
def show(n):return str(n) if int(n) else '×'
def get(row,p):return sorted([r for r in F if r['row']==str(row) and r['period']==str(p)],key=lambda v:int(v['h']))
def fmt(x):return f"{float(x):.2f}"
def sign(x):return f"{float(x):+.2f}"
def frac(a,b):return f"{a}/{b}"
lines=['# PushT 双分支多步反事实预测','',
'使用官方 [INTACT-JEPA f090746](https://github.com/zju3dv/INTACT-JEPA/tree/f0907464299f29a19844fdcae835f8a47749e5d9)，PushT E1 seed3072 权重。NVIDIA GeForce RTX 5070 Laptop GPU。每个条件均为种子 0、1、42，各 100 个相同起点。共 3,000 个闭环仿真回合，独立起点仍为 300 个。','',
'## 实验定义','',
'1. 起点后第 25 步的专家图像作为目标。初始 Direct 规划 5 块，每块 5 个二维动作。87 个回合在第 20 步内成功，其余 213 个起点进入选支。','2. 依据第 20 步实际图像和最近 5 步的真实动作生成重算计划。候选分别为初始计划第五块、重算计划第一块。H=1 直接调用原版 get_cost；H>1 把候选作为 prefix_actions 交给原版 get_action，分别得到 H−1 个续块。两侧不读取第 20 步之后的仿真状态。','3. 对两条完整序列调用官方 get_cost，代价为预测终点与目标图像特征的平方欧氏距离。预测收益 Δ = 沿用代价 − 重算代价，Δ>0 重算，否则沿用。上游模型与推理函数均未修改，双分支选择由外部评测脚本实现。','4. 每个 H 只实际执行所选的 5 步，之后再次读取观测。主实验第 26 步重新规划后执行到底，密集反馈在第 26、31、36、41、46 步重新规划。H 改变的是预测长度。预测终点分别为第 25、30、35、40、45 步。仿真上限为 50 步。','',
'## 如何读表','',
'最终选对只在第 50 步两分支一成一败时计数，分母在同一反馈节奏中固定。终点选对按第 20+5H 步前是否成功评估，各列分母可能不同。更快选对只统计完成步不同的起点，未完成记 51。闭环成功率取在线决策后实际仿真结果，包含提前成功的 87 例。所有收益标签来自此前相同起点的配对消融。','',
'时间单位为毫秒。预热后逐条回放实际访问的输入，B=1、CUDA 同步、含模型调用与张量传输。第 21 步时间为 213 次选支中位数，包括生成新的 5 块计划、预测续块和两候选评分。每回合累计推理取 300 个起点的均值，含初始规划与后续规划。排除图像预处理、仿真、额外核验及写盘。H>1 需要追加一次带前缀的官方调用；这些数字取决于当前实现，未做编码缓存优化。','']
for p,title in [('25','主实验'),('5','密集反馈')]:
 lines+=['### '+title,'','| H | 选重算 | 最终选对 | 终点选对 | 更快选对 | 25 步内成功 | 闭环成功 | 成功率 | 选支中位数 | 回合均值 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in S:
    if r['period']==p and r['seed']=='all':
        vals=[r['h'],r['refresh'],frac(r['correct'],r['decisive']),frac(r['correct_endpoint'],r['decisive_endpoint']),frac(r['faster_correct'],r['faster_n']),r['by25'],r['success'],fmt(r['sr'])+'%',fmt(r['decision_median_ms']),fmt(r['episode_mean_ms'])]
        lines.append('| '+' | '.join(vals)+' |')
 lines+=['']
lines+=['## 八例逐档预测收益','',
'正值选重算，负值选沿用。右侧四列是两种反馈节奏下分别强制沿用或重算时的首次成功步，× 表示失败。','',
'| 行号 | H1 | H2 | H3 | H4 | H5 | 主沿用 | 主重算 | 密沿用 | 密重算 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for row in dict.fromkeys(r['row'] for r in F):
 a=get(row,25);b=get(row,5)
 lines.append('| '+' | '.join([row]+[sign(x['gain']) for x in a]+[show(x[y]) for x in (a[0],b[0]) for y in ('k','r')])+' |')
lines+=['','### 两个重点回合的在线结果','','| 行号 | H | 沿用代价 | 重算代价 | 决策 | 主实验成功步 | 密集成功步 |','|---|---|---:|---:|---|---:|---:|']
for row in [429182,1774503]:
 for a,b in zip(get(row,25),get(row,5)):
    lines.append('| '+' | '.join([str(row),a['h'],fmt(a['keep_cost']),fmt(a['refresh_cost']),'重算' if a['choice']=='refresh' else '沿用',show(a['actual']),show(b['actual'])])+' |')
lines+=['','## 核验和限制','',
'逐一验证输入摘要、种子、前 20 步动作与状态、首块和各长度续块的一致性。独立根据状态重算成功，要求同一步联合位置误差 < 20 且角度误差 < 20°。H1 代价与上一轮逐元素一致。','',
f"单样本回放与批量决策不一致 {sum(int(x['b1_mismatch']) for x in C)} 次。在线相对相应受控分支，成败变化 {sum(int(x['success_mismatch']) for x in C)} 次，首次成功步变化 {sum(int(x['step_mismatch']) for x in C)} 次。",'',
'这些数据衡量的是一个预测分数在特定闭环策略下的决策价值。模型想象中的续块与真实反馈产生的后续动作可能不同。第 25 步后即使预测终点代价低，也不保证曾经或最终触发成功。不同 H 并非独立样本。8 例是先前按 RH 4/5 翻转选出的案例，不代表总体。','',
'在本目录依次执行 ./run.sh、../../env/bin/python analyze.py、../../env/bin/python report.py。依赖本地原版复验和此前的两分支实验文件。运行器会跳过已保存的组。','',
'[分组汇总](results/summary.csv) · [八例各分支](results/focus.csv) · [与 H1 配对比较](results/vs_h1.csv) · [逐步物理误差](results/errors.csv) · [逐次计时](results/calls.csv) · [核验](results/checks.csv)']
if (base/'findings.md').exists():lines[2:2]=[(base/'findings.md').read_text(),'']
(base/'REPORT.md').write_text('\n'.join(lines)+'\n')
