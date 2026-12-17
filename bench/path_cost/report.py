from pathlib import Path
import csv
base=Path(__file__).resolve().parent
def get(name):return list(csv.DictReader(open(base/'results'/f'{name}.csv')))
data=get('summary')
M={'terminal':'终点','minimum':'最小路径','sum':'累积','discount':'折扣累积'}
lines=['# PushT 反事实 Rollout 路径代价比较','',
'在指定四种规则中，H=4 的终点代价和最小路径代价均保留原有最高成功率。H=5 的累积及折扣累积代价救回 1200684，却丢掉 429182。四种规则在 H=5 都比 H=4 终点少成功一例。','',
'## 评测方法','',
'使用官方原版 INTACT-JEPA 留存的逐块代价和双分支闭环轨迹，随机种子 0、1、42，每个种子 100 个起点。没有新生成动作或重新仿真。前 20 步已完成 87 例，213 例参与第 21 步的决策，成功率分母为 300。独立起点只有 300 个。','',
'对每条分支分别计算预测代价。dₜ 是第 t 个预测块终点与目标特征的平方欧氏距离。终点取 d_H，最小路径取 min(d₁,…,d_H)，累积取 Σdₜ，折扣累积取 Σ0.9^(t−1)dₜ。γ=0.9 为本次选定的主参数。每条序列从第一块预测开始，不计第 20 步本身。沿用代价减重算代价为正时重算，否则沿用。只执行所选首块，之后两侧分别依据真实观测和动作历史反馈。','',
'准确率只纳入第 50 步前一成一败的配对起点。两支都成功或都失败时不能判定哪个分支的最终二元收益更好。主实验有 256 个双成功、39 个双失败，密集反馈有 256 个双成功、38 个双失败。因此两种节奏的成功数均为 256 加选对数。闭环结果是按所选分支查得的离线估计。','']
for period,title in [('25','主实验，第 26 步规划后执行到底'),('5','密集反馈，从第 26 步起每 5 步规划')]:
 lines+=['## '+title,'','每格为选对数 / 成败有差异的回合数，以及闭环成功率。','','| H | 终点 | 最小路径 | 累积 | 折扣累积 |','|---|---:|---:|---:|---:|']
 for h in '12345':
    cells=[]
    for m in M:
        r,=[x for x in data if (x['period'],x['h'],x['method'])==(period,h,m)]
        cells.append(f"{r['correct']}/{r['decisive']} · {float(r['sr']):.2f}%")
    lines.append('| '+h+' | '+' | '.join(cells)+' |')
 lines+=['']
lines+=['## 两个相互冲突的例子','','两例都只有沿用能成功。正值偏好重算，负值偏好沿用。下表为每一个预测点的代价差，未作累计。','','| 行号 | 第 25 步 | 第 30 步 | 第 35 步 | 第 40 步 | 第 45 步 |','|---|---:|---:|---:|---:|---:|']
for row in ['1200684','429182']:
 lines.append('| '+row+' | '+' | '.join(f"{float(r['gain']):+.2f}" for r in get('paths') if r['row']==row)+' |')
lines+=['','1200684 沿用会在第 33 步成功。H=5 时沿用最小代价 90.64，重算最小代价 78.78，因此取最小值仍错。预测的第五点把重算分支估得很接近目标。累积和折扣累积保留前四点优势，均纠正此例。','',
'429182 沿用会在第 34 步成功。前两步偏好重算太强，后面三个点的优势不足以逆转累积排名。对于 0≤γ≤1，折扣后前两个正项中的第一项已达 39.76，后三个负项绝对值之和最多 19.56，所以调整常规折扣系数不能纠正此例。','',
'### H=5 的八例预测收益','','| 行号 | 终点 | 最小路径 | 累积 | 折扣累积 | 主实验沿用 / 重算成功步 | 密集沿用 / 重算成功步 |','|---|---:|---:|---:|---:|---|---|']
focus=get('focus')
def show(t):return t if int(t) else '×'
for row in dict.fromkeys(x['row'] for x in focus):
 a=[x for x in focus if x['row']==row and x['h']=='5']
 vals=[f"{float(next(x for x in a if x['method']==m)['gain']):+.2f}" for m in M]
 for p in ['25','5']:
    d=next(x for x in a if x['period']==p)
    vals.append(show(d['keep_step'])+' / '+show(d['refresh_step']))
 lines.append('| '+row+' | '+' | '.join(vals)+' |')
lines+=['','## 事后探索，需独立验证','','另扫描各个尾部窗口长度。在 H=4 和 H=5 下，最后两点的平均代价都能复现主实验 261/300 和密集反馈 262/300。H=5 时 1200684 的代价差为 −1.84，429182 为 −9.39。这是看过失败案例后选择的规则，不能视为独立测试，也没有超过更短的 H=4 终点评分。','',
'## 验证与复现','','已按位置和角度阈值独立核对首次成功步，验证 30 组预测输入、各 Horizon 的路径前缀及两种反馈节奏的一致性。四种规则的 12,000 条离线选择已用独立的配对表交叉核对，终点规则逐条复现此前 3,000 条在线记录。','',
'在本目录用 ../../env/bin/python analyze.py 和 ../../env/bin/python report.py 依次运行，依赖上级目录 horizon 和 fifth 的已有数据。','',
'[汇总](results/summary.csv) · [逐回合](results/episodes.csv) · [八例](results/focus.csv) · [路径](results/paths.csv) · [折扣系数](results/sensitivity.csv) · [事后窗口](results/exploratory_windows.csv)']
(base/'REPORT.md').write_text('\n'.join(lines)+'\n')
