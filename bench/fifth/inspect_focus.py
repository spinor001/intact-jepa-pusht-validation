from pathlib import Path
import numpy as np
exec(Path('analyze.py').read_text().split('records=[]')[0])
for s in [0,1,42]:
 a,b=[read(ref/f'{s}-{h}-original.npz') for h in [4,5]]
 for i in np.where(a['ok']!=b['ok'])[0]:
    print('row',a['rows'][i])
    for label in ['rh4','refresh','keep']:
        f=out/f'{s}-25-{label}.npz'
        if label!='rh4' and not f.exists():continue
        z=a if label=='rh4' else read(f)
        n=z['steps'][i] or 50
        e=z['e'][:n,i]
        k=24+e[24:,:2].max(1).argmin() if n>=25 else n-1
        print(label,z['steps'][i],e[min(24,n-1),:2].round(2),k+1,e[k].round(2),'min pos',e[:,0].min().round(2))
