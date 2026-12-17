"""Identify window-induced switches and decompose last-two-block scores."""
from pathlib import Path
import numpy as np,csv
root=Path(__file__).resolve().parent
out=root/'results'
records=[]
for seed in range(101,111):
    k,r=[dict(np.load(out/f'{seed}-{m}.npz')) for m in ('rh5','refresh')]
    for h in (4,5):
        t,a=[dict(np.load(out/f'{seed}-{m}{h}.npz')) for m in ('terminal','mean')]
        for j,i in enumerate(a['index']):
            delta=a['curve'][j,0]-a['curve'][j,1]
            g=a['cost'][j,0]-a['cost'][j,1]
            assert (delta[-1]>0)==(t['cost'][j,0]>t['cost'][j,1])
            if (g>0)==(delta[-1]>0):continue
            records.append(dict(h=h,seed=seed,row=a['rows'][i],keep=k['steps'][i],refresh=r['steps'][i],
                penultimate_gain=delta[-2],last_gain=delta[-1],mean_gain=g,
                terminal_step=t['steps'][i],mean_step=a['steps'][i],changed_outcome=t['ok'][i]!=a['ok'][i]))
with (out/'window_switches.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
for h in (4,5):
    v=[r for r in records if r['h']==h]
    print(h,len(v),[x['row'] for x in v if x['changed_outcome']])
    print('both successful',sum(x['keep']>0 and x['refresh']>0 for x in v),'both failed',sum(not x['keep'] and not x['refresh'] for x in v))
