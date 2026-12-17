from pathlib import Path
import csv,json
import numpy as np
base=Path(__file__).resolve().parent
out=base/'results'
def read(n):return list(csv.DictReader(open(out/f'{n}.csv')))
S={v['method']:v for v in read('summary')}
E=read('episodes');D=read('decisive');C=read('checks')
thresholds=json.load(open(base/'thresholds.json'))
labels=['官方 RH=5','始终重算','全量 H=5','Q25 保守','Q50 中间','Q75 激进']
a=S['terminal5'];q=S['q50']
L=['# 按需触发 H=5 双分支预测','',
f"**Q50 保留了全量 H=5 的全部 897 个成功起点。** 718 个有效决策中跳过 405 次（56.4%），平均每回合模型耗时从 {float(a['episode_mean']):.2f} ms 降至 {float(q['episode_mean']):.2f} ms（节省 {float(q['save_pct']):.1f}%）。Q25 是提前指定的保守主方案，Q50 是本次三档中保持全部成功回合且平均耗时最低的方案。尚未在另一批全新起点上验证这一选型。",'',
'## 规则与样本','',
'同一 RTX 5070 Laptop GPU，原版 INTACT-JEPA f0907464299f29a19844fdcae835f8a47749e5d9，原 PushT E1 seed3072 权重。控制代码位于模型仓库外，不修改网络参数或官方推理代码。','',
'固定使用之前验证的 1,000 个不同轨迹起点与种子 101～110。每种阈值实际闭环仿真 1,000 回合。官方 RH=5、强制重算和全量 H=5 的对照轨迹来自上一轮相同起点，六组耗时在本轮重新测量。','',
'1. 第 1 步生成五块，读出并保存目标特征。执行前四块。282 个回合在 20 步内完成，不计触发。','2. 对剩余 718 例，编码实际观测，使用原版动作编码器和预测器向前预测原计划第五块，分数为预测终点与目标特征的平方欧氏距离。只计算这一条单块预测，没有生成新计划。','3. 分数不超过阈值就直接沿用；严格超过时，生成重算候选，再按原版双分支实验的 H=5 终点代价比较，选择代价低的一侧。每次触发代表一次完整的两候选比较，不是最终选择重算的次数。','4. 第 26 步两侧各用实际观测与执行历史重新规划，最多运行 50 步。成功要求同一步联合位置误差 < 20 且角度误差 < 20°。','',
'阈值取旧 300 例中 213 个有效起点的沿用代价分位数，分别为 '+ '、'.join(f'{k.upper()} = {v:.5f}' for k,v in thresholds.items())+'。分位数来自旧样本，实际触发率由新样本决定。已在实验前固定规则、清单及阈值。','',
'## 成功率与计算开销','','| 方案 | 成功 | 成功率 | 双分支触发 | 最终选重算 | 第 25 步已成功 | 平均 ms/回合 | P95 ms/回合 | 比全量节省 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for label,r in zip(labels,S.values()):
    L.append(f"| {label} | {r['success']} | {float(r['sr']):.1f}% | {r['trigger']} | {r['refresh']} | {r['by25']} | {float(r['episode_mean']):.2f} | {float(r['episode_p95']):.2f} | {float(r['save_pct']):.1f}% |")
L+=['','## 跳过完整预测会影响哪些回合','','| 方案 | 跳过次数 | 跳过后成功 | 与全量相比更早 / 相同 / 更晚或失败 | 仅判断中位 ms | 判断并触发中位 ms |','|---|---:|---:|---|---:|---:|']
for m in thresholds:
    rows=[r for r in E if r['method']==m and r['eligible']=='True' and r['rollout']=='False']
    x,y=[np.array([int(v[k]) or 51 for v in rows]) for k in ('step','full_step')]
    L.append(f"| {m.upper()} | {len(x)} | {(x<51).sum()} | {(x<y).sum()} / {(x==y).sum()} / {(x>y).sum()} | {float(S[m]['skipped_median']):.2f} | {float(S[m]['triggered_median']):.2f} |")
L+=['','Q50 跳过的 405 例中，386 例在第 25 步内已经达标，400 例最终成功。与全量 H=5 对照，成功集合相同，但部分回合的完成步数不同。','',
'在这 1,000 例中，只有 17 个起点会因选支改变最终成败。Q25 和 Q50 对这 17 例全部触发，保留了全量的 15 个正确选择与 2 个错误选择。Q75 跳过了 1941653，分数 32.15 低于其阈值 44.56，错失重算后第 29 步达标的机会。1712255 与 464905 则是全量策略本来就未解决的回合。','',
'样本内零新增失败并不证明总体等效，也未规定非劣效界值。只有少量成败分歧回合，仍应验证更多起点。减少触发主要改善平均耗时；触发时仍需先判断再完整比较。延迟敏感的使用场景还应看 P95。','',
'## 计时和核验','',
'仿真完成后，对哈希核验过的实际输入在 GPU 上单样本回放。预热并在调用前后同步 CUDA，打乱各策略在第 21 步的计时顺序。包括初始 Direct 规划、目标缓存、判断、触发时的完整 H=5 和未结束时的第 26 步规划。相同的 Direct 调用共享实测值。排除图像预处理、环境与读写。除原始对照外，双分支和门控为外部选支实验。','',
'独立核算成败和首次成功步。风险分数与此前 H=5 沿用序列第一步预测代价一致。'+ '，'.join(f'{name}差异 {sum(int(r[k]) for r in C)} 次' for name,k in [('受控分支成败','success_diff'),('首次成功步','steps_diff'),('已触发分支选择','triggered_choice_diff'),('单样本触发','b1_gate'),('单样本选择','b1_choice')])+'。','',
'在本目录可依次运行 ./run.sh、./timing.sh、../../env/bin/python audit.py --timed 和 ../../env/bin/python report.py。依赖原版环境、受控实验与上次泛化评估的输入缓存。已有结果按批次断点续跑。','',
'[冻结规则](protocol.txt) · [汇总](results/summary.csv) · [分歧起点](results/decisive.csv) · [全部回合](results/episodes.csv) · [逐次计时](results/calls.csv) · [一致性](results/checks.csv)']
(base/'REPORT.md').write_text('\n'.join(L)+'\n')
