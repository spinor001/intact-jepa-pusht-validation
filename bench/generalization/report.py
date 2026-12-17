from pathlib import Path
import csv
root=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((root/'results'/f'{name}.csv').open()))
methods={'rh5':'官方 RH=5','min3':'H3 最小路径','terminal4':'H4 终点','mean4':'H4 末两步均值','terminal5':'H5 终点','mean5':'H5 末两步均值','refresh':'强制重算对照'}
s=read('summary');d=read('decisive');checks=read('checks');comparisons=read('comparisons')
m=s[0]
lines=['# PushT 新起点验证：末端窗口能否泛化','',
'上游 [INTACT-JEPA f090746](https://github.com/zju3dv/INTACT-JEPA/tree/f0907464299f29a19844fdcae835f8a47749e5d9)，预训练权重 intact_goal_pusht_s3072_p77_v1/weights_epoch_1.pt，NVIDIA GeForce RTX 5070 Laptop GPU。保留官方模型和权重。双分支由外部控制器比较，只有基线是原版 RH=5 Direct 策略。','']
if (root/'findings.md').exists():lines.extend([(root/'findings.md').read_text(),''])
lines+=['## 预先固定的评测方法','',
'从同一份 pusht_expert_train.h5 抽样。原 300 个起点所在的 299 条轨迹以及示例序列 0 整条排除。固定 NumPy 抽样种子 20261217。对候选轨迹随机排列，再从每条轨迹均匀取一个可到达目标的起点。若从历史起始至目标帧的任一姿态（推杆 xy、物体 xy、角度精确匹配）与排除集或已选窗口重复，就放弃该候选。剔除 58 个候选后得到 1,000 个不同轨迹的窗口。新起点未用于策略选型；这不保证预训练时未见数据，也不检验跨任务泛化。','',
'10 批各 100 个起点，种子 101～110，同一起点在每组使用相同的初始观测、历史动作、目标与仿真种子。目标取专家轨迹中起点后第 25 步，预算 50 步。只在联合位置误差 < 20 且角度误差 < 20° 的同一步成功。每种策略均实际运行。六种待比较策略加一组强制重算对照，共 7,000 回合，独立起点为 1,000 个。','',
'所有策略先执行同一计划前 20 步。RH=5 沿用第五块，强制重算组在第 21 步规划。其他策略用真实观测和最近五步动作产生新计划，在原第五块和新首块之间选择。分别将两块提供给官方 get_action 的 prefix_actions 参数，生成余下 H−1 块。使用官方 rollout 求各块终点到目标特征的平方距离，取路径最小值、终点或最后两点均值。分数低者胜，平局沿用。实际执行所选首块后，所有未完成回合在第 26 步统一重规划一次并执行到底。与原主实验对齐。','',
f"第 20 步后仍运行 {m['live']} 个起点。配对标签来自 RH=5 与强制重算两组，均成功 {m['both']}，均失败 {m['neither']}，仅沿用成功 {m['keep_only']}，仅重算成功 {m['refresh_only']}。主准确率仅在这 {m['decisive']} 个成败分歧的起点上计算。基线按始终选沿用的命中率列示，没有调用分支评分。",'',
'## 闭环结果与计时','','| 策略 | 成功 | 成功率 | 最终选对 | 准确率 | 选重算 | 25 步成功 | 决策中位 ms | 平均每回合 ms |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
def fmt(x):return f'{float(x):.2f}' if x else '—'
for r in s:
 lines.append(f"| {methods[r['method']]} | {r['success']} | {fmt(r['sr_pct'])}% | {r['correct']}/{r['decisive']} | {fmt(r['acc_pct'])}% | {r['choose_refresh']} | {r['by25']} | {fmt(r.get('gate_med'))} | {fmt(r.get('mean_ms'))} |")
lines+=['','决策时间包括第 21 步的新计划生成、两条预测路径、打分与选支，未选重算时也会付出这部分开销。累计时间含初始 Direct 推理、决策和存活至第 26 步后的规划。仿真完成后用真实输入逐条 B=1 回放、预热、前后 CUDA 同步。各候选策略在每个输入上的顺序随机化；对同一起点、相同步骤且图像、目标和动作历史字节完全一致的 Direct 调用，共享一次实测耗时。不含 CPU 图像预处理、环境仿真、磁盘操作。额外对照不参与计时。','',
'## 按起点配对比较','','正值表示前者更好。区间按 1,000 个起点成对自助抽样 50,000 次估计，p 值取双侧精确 McNemar 检验，均为探索性比较，未做多重比较校正。','',
'| 策略 / 参照 | 决策不同 | 赢 | 输 | 差值（百分点） | 95% 区间 | p |','|---|---:|---:|---:|---:|---:|---:|']
for r in comparisons:
 lines.append(f"| {methods[r['strategy']]} / {methods[r['reference']]} | {r['different']} | {r['wins']} | {r['losses']} | {fmt(r['diff_pp'])} | [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | {float(r['p_exact']):.4f} |")
lines+=['','## 能改变成败的起点','','数字为首次成功步，× 为 50 步内失败。前两列对照给出哪条分支可以成功。','',
'| 行号 | 沿用 | 重算 | H3 最小 | H4 终点 | H4 均值 | H5 终点 | H5 均值 |','|---|---|---|---|---|---|---|---|']
for r in d:
 lines.append('| '+r['row']+' | '+' | '.join(r[k] if int(r[k]) else '×' for k in ['keep','refresh']+[k+'_step' for k in list(methods)[1:-1]])+' |')
lines+=['','## 核验与复现','',
'逐项核验了数据集的起点、目标帧和历史动作。所有策略的前 20 步动作、状态及对应分支前 25 步均一致，所有回合均按实际状态重新判分。'+f"与选中分支的固定对照相比，首次成功步不同 {sum(int(r['steps_changed']) for r in checks)} 次，成败不同 {sum(int(r['success_changed']) for r in checks)} 次。单样本回放与批量选支不同 {sum(int(r.get('b1_diff') or 0) for r in checks)} 次。",'',
'在本目录使用 ../../env/bin/python sample.py 复核抽样，./run.sh 运行仿真，../../env/bin/python verify_inputs.py 复核输入，./timing.sh 计时，最后用 ../../env/bin/python 依次运行 audit.py --timed、differences.py、chart.py 和 report.py 汇总。已保存的仿真和计时组会跳过。','',
'[冻结协议](protocol.txt) · [抽样清单](results/cases.csv) · [汇总](results/summary.csv) · [配对比较](results/comparisons.csv) · [逐回合](results/episodes.csv) · [分歧回合](results/decisive.csv) · [逐次耗时](results/calls.csv)']
(root/'REPORT.md').write_text('\n'.join(lines)+'\n')
