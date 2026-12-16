"""Compare two independent runs of the upstream planner."""
import csv
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parent
ref = out.parent / 'results'
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

for f in ['cases.csv', 'normalization.json']:
    assert (ref/f).read_bytes() == (out/f).read_bytes()
cases = rows(out/'cases.csv')
assert len(cases)==300
expected = {f'{s}-{h}-original.npz' for s in [0,1,42] for h in range(1,6)}
assert {p.name for p in out.glob('*.npz')} == expected
summary = rows(out/'summary.csv')
assert len(summary)==5
lines = ['# PushT 原版复验', '', 'NVIDIA GeForce RTX 5070 Laptop GPU，种子 0、1、42，每个种子 100 个起点。每个 RH 最多执行 50 步。', '',
'| RH | 成功回合 | 成功率 | 与上次成败不同 | 单次中位数 ms | 每回合平均累计 ms |',
'|---:|---:|---:|---:|---:|---:|']
calls = 0
for h in range(1,6):
    success = 0
    times = []
    for s in [0,1,42]:
        f = f'{s}-{h}-original.npz'
        with np.load(ref/f) as x, np.load(out/f) as y:
            for k in ['rows','identity','sim_seed','initial','commands','states','steps','ok','solver_calls']:
                np.testing.assert_array_equal(x[k],y[k],err_msg=f+' '+k)
            success += int(y['ok'].sum())
            t = y['single_ms']
            times.extend(t[np.isfinite(t)])
    calls += len(times)
    item, = [r for r in summary if int(r['rh'])==h]
    assert success == int(item['success']) and int(item['n'])==300
    assert np.isclose(np.median(times),float(item['single_median_ms']))
    assert np.isclose(sum(times)/300,float(item['single_ms_per_ep']))
    lines.append(f'| {h} | {success}/300 | {success/3:.2f}% | 0 | {np.median(times):.2f} | {sum(times)/300:.2f} |')
lines += ['', '15 组共 1,500 回合。逐项核对了数据行、初始状态、仿真种子、动作、状态轨迹、成功步、成败和规划次数，全部与上次原版一致。', '',
f'耗时来自本次 {calls:,} 次单样本规划回放，不含环境仿真与图像预处理。每回合耗时按实际规划次数累计后取平均。']
report='\n'.join(lines)+'\n'
(out/'REPORT.md').write_text(report)
print(report)
flags={}
for h in range(1,6):
    flags[h]=np.concatenate([np.load(out/f'{s}-{h}-original.npz')['ok'] for s in [0,1,42]])
with (out/'REPORT.md').open('a') as f:
    print('\n| RH 变化 | 成功转失败 | 失败转成功 |\n|---|---:|---:|',file=f)
    for h in range(2,6):
        a,b=flags[h-1],flags[h]
        line=f'| {h-1} → {h} | {(a & ~b).sum()} | {(~a & b).sum()} |'
        print(line)
        print(line,file=f)
