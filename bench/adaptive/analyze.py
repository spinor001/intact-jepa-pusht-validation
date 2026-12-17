from pathlib import Path
import numpy as np,csv
from scipy.stats import binomtest
root=Path(__file__).resolve().parent
out=root/'results'
base=root.parent/'fifth/results'
focus={int(r['row']) for r in csv.DictReader(open(base/'focus.csv'))}
records=[];summary=[]
def save(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for p in [25,5]:
    allrows=[]
    for s in [0,1,42]:
        d=dict(np.load(out/f'{s}-{p}.npz'))
        k,r=[dict(np.load(base/f'{s}-{p}-{src}.npz')) for src in ['keep','refresh']]
        for z in [k,r]:
            for key in ['rows','initial','identity','sim_seed']:
                np.testing.assert_array_equal(d[key],z[key])
            for key in ['commands','states']:
                np.testing.assert_array_equal(d[key][:20],z[key][:20])
        live=d['live'];m=d['refresh'];e=d['score']
        np.testing.assert_allclose(np.linalg.norm(d['pred']-d['actual'],axis=1)[live],e[live],rtol=1e-5)
        assert np.array_equal(m,live&(e>np.median(e[live])))
        diff=d['states']-d['initial'][None,:,-7:]
        ang=abs(diff[:,:,4])
        hit=(np.linalg.norm(diff[:,:,:4],axis=2)<20)&(np.minimum(ang,2*np.pi-ang)<np.pi/9)
        np.testing.assert_array_equal(np.where(hit.any(0),hit.argmax(0)+1,0),d['steps'])
        for key in ['commands','states']:
            truth=np.where(m[None,:,None],r[key],k[key])
            print(p,s,key,'max diff',np.nanmax(abs(d[key]-truth)))
        if p==5:
            first=np.load(out/f'{s}-25.npz')
            np.testing.assert_array_equal(first['refresh'],m)
            np.testing.assert_array_equal(first['states'][:25],d['states'][:25])
        for i,row in enumerate(d['rows']):
            allrows.append(dict(period=p,seed=s,row=int(row),live=int(live[i]),error=float(e[i]) if live[i] else '',threshold=float(d['threshold']),refresh=int(m[i]),keep_step=int(k['steps'][i]),refresh_step=int(r['steps'][i]),adaptive_step=int(d['steps'][i])))
    for row in allrows:
        t=np.median([v['error'] for v in allrows if v['seed']!=row['seed'] and v['live']])
        row['heldout_threshold']=t
        row['heldout_refresh']=int(row['live'] and row['error']>t)
        row['heldout_step']=row['refresh_step'] if row['heldout_refresh'] else row['keep_step']
        if row['row'] in focus:print('focus',row['row'],round(row['error'],3),round(row['threshold'],3),row['refresh'],row['keep_step'],row['refresh_step'],row['adaptive_step'],row['heldout_step'])
    a,k,r,h=[np.array([v[src+'_step'] for v in allrows]) for src in ['adaptive','keep','refresh','heldout']]
    m=np.array([v['refresh'] for v in allrows],bool)
    print('selected step deviations',sum(a!=np.where(m,r,k)))
    for label,x,n in [('keep',k,0),('refresh',r,213),('adaptive',a,m.sum()),('heldout_offline',h,sum(v['heldout_refresh'] for v in allrows))]:
        win=sum((x>0)&(k==0));loss=sum((x==0)&(k>0))
        info=dict(period=p,method=label,replans21=n,by25=sum((x>0)&(x<=25)),success=sum(x>0),gain=win,loss=loss,p=binomtest(win,win+loss).pvalue if win+loss else 1.)
        summary.append(info);print(info)
    records.extend(allrows)
save('paired.csv',records)
save('focus.csv',[r for r in records if r['row'] in focus])
save('summary.csv',summary)
curve=[]
for p in [25,5]:
    rows=[r for r in records if r['period']==p]
    for t in [-np.inf]+sorted(set(r['error'] for r in rows if r['live'])):
        choice=[r['live'] and r['error']>t for r in rows]
        steps=[r['refresh_step' if use else 'keep_step'] for r,use in zip(rows,choice)]
        curve.append(dict(period=p,threshold=t,replans=sum(choice),success=sum(v>0 for v in steps)))
    possible=sum(bool(r['keep_step'] or r['refresh_step']) for r in rows)
    print('offline best, oracle',p,max((r['success'],-r['replans']) for r in curve if r['period']==p),possible)
save('thresholds.csv',curve)
