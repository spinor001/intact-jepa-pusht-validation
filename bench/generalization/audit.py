from pathlib import Path
import numpy as np,csv,sys,json
from scipy.stats import binomtest
from itertools import combinations
base=Path(__file__).resolve().parent
out=base/'results'
def read(p):return list(csv.DictReader(open(p)))
def write(n,rows):
    with open(out/f'{n}.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
methods=['rh5','min3','terminal4','mean4','terminal5','mean5']
names=methods+['refresh']
cases=read(out/'cases.csv')
old=read(base.parent/'horizon/results/cases.csv')
assert len(cases)==len({x['episode'] for x in cases})==len({x['row'] for x in cases})==1000
assert {x['episode'] for x in cases}.isdisjoint(x['episode'] for x in old)
norm=json.loads((out/'normalization.json').read_text())
eq=np.testing.assert_array_equal
close=np.testing.assert_allclose
partial='--partial' in sys.argv;timed='--timed' in sys.argv
records=[];checks=[];calls=[];n_calls=0
def load(path):
    with np.load(path) as z:return dict(z)
def evaluate(z):
    v=z['states']-z['initial'][None,:,-7:]
    ang=abs(v[:,:,4])
    hit=(np.linalg.norm(v[:,:,:4],axis=2)<20)&(np.minimum(ang,2*np.pi-ang)<np.pi/9)
    eq(z['steps'],np.where(hit.any(0),hit.argmax(0)+1,0));eq(z['ok'],hit.any(0))
for seed in range(101,111):
    if partial and not all((out/f'{seed}-{m}.npz').exists() for m in names):continue
    if partial and timed and not (out/f'{seed}-latency.npz').exists():continue
    d={m:load(out/f'{seed}-{m}.npz') for m in names}
    k,r=d['rh5'],d['refresh']
    idx=np.flatnonzero((k['steps']==0)|(k['steps']>20))
    live=np.isin(np.arange(100),idx)
    if timed:
        tm=load(out/f'{seed}-latency.npz')
        eq(tm['rows'],k['rows']);eq(tm['methods'],methods)
        n_calls+=int(tm['n_direct'])+len(idx)*5
    meta=[v for v in cases if int(v['seed'])==seed]
    for j,m in enumerate(names):
        z=d[m];evaluate(z)
        for key,attr in [('row','rows'),('sim_seed','sim_seed')]:
            eq(z[attr],[int(row[key]) for row in meta])
        for key in ['initial','identity','original']:eq(z[key],k[key])
        for key in ['states','commands']:eq(z[key][:20],k[key][:20])
        eq(z['hashes'][0],k['hashes'][0])
        eq(live,(z['steps']==0)|(z['steps']>20))
        eq(z['plan_steps'],[1,26] if m=='rh5' else [1,21,26])
        if m!='rh5':eq(z['hashes'][1],r['hashes'][1])
        pick=live.copy() if m=='refresh' else np.zeros(100,bool)
        delta=np.full(100,np.nan)
        if m in methods[1:]:
            eq(z['index'],idx)
            eq(z['seq'][:,0,0],k['original'][idx])
            eq(z['seq'][:,1,0],r['fresh'])
            h=int(m[-1]);curve=z['curve']
            assert np.isfinite(curve).all() and curve.shape==(len(idx),2,h)
            close(curve,d['terminal5']['curve'][:,:,:h],rtol=1e-5,atol=1e-4)
            close(z['seq'],d['terminal5']['seq'][:,:,:h],atol=2e-6)
            cost=curve.min(-1) if m=='min3' else (curve[:,:,-2]+curve[:,:,-1])/2 if m.startswith('mean') else curve[:,:,-1]
            eq(cost,z['cost'])
            delta[idx]=cost[:,0]-cost[:,1];pick=delta>0
        expected=np.where(pick,r['steps'],k['steps'])
        for key in ['states','commands']:
            eq(z[key][:25],np.where(pick[None,:,None],r[key][:25],k[key][:25]))
        check=dict(seed=seed,method=m,steps_changed=int((expected!=z['steps']).sum()),success_changed=int(((expected>0)!=z['ok']).sum()))
        if timed and m!='refresh':
            l=tm['lat'][j]
            eq(np.isfinite(l[0]),np.ones(100,bool))
            eq(np.isfinite(l[1]),live&(m!='rh5'))
            eq(np.isfinite(l[2]),(z['steps']==0)|(z['steps']>25))
            check['b1_diff']=int((tm['b1'][j,idx]!=pick[idx]).sum()) if m!='rh5' else 0
            for a,i in zip(*np.where(np.isfinite(l))):
                calls.append(dict(seed=seed,method=m,row=int(z['rows'][i]),step=[1,21,26][a],ms=l[a,i]))
        elif timed:check['b1_diff']=''
        checks.append(check)
        for i,row in enumerate(z['rows']):
            rec=dict(seed=seed,row=int(row),episode=meta[i]['episode'],start=meta[i]['start'],method=m,active=bool(live[i]),gain=delta[i] if np.isfinite(delta[i]) else '',choice='early' if not live[i] else 'refresh' if pick[i] else 'keep',keep=int(k['steps'][i]),refresh=int(r['steps'][i]),predicted=int(expected[i]),actual=int(z['steps'][i]))
            if timed and m!='refresh':
                rec.update(episode_ms=np.nansum(l[:,i]),decision_ms=l[1,i] if np.isfinite(l[1,i]) else '')
            elif timed:rec.update(episode_ms='',decision_ms='')
            records.append(rec)
    print(seed,'live',len(idx),'decisive',(k['ok']!=r['ok']).sum(),'success',*[int(d[m]['ok'].sum()) for m in names])
if not records:sys.exit()
if not partial:assert len(records)==7000
def group(m,s='all'):
    return [v for v in records if v['method']==m and (s=='all' or v['seed']==s)]
def stats(m,s='all'):
    rows=group(m,s)
    k,r,p,y=[np.array([x[n] for x in rows]) for n in ('keep','refresh','predicted','actual')]
    def acc(t):
        win=lambda a:(a>0)&(a<=t)
        mask=win(k)!=win(r)
        return int((win(p)&mask).sum()),int(mask.sum())
    a,n=acc(50);b,l=acc(25)
    ci=binomtest(a,n).proportion_ci() if n else None
    kk,rr,pp=[np.where(x>0,x,51) for x in (k,r,p)]
    info=dict(method=m,seed=s,n=len(rows),live=sum(x['active'] for x in rows),choose_refresh=sum(x['choice']=='refresh' for x in rows),
       correct=a,decisive=n,acc_pct=100*a/n if n else '',acc_low=ci.low if ci else '',acc_high=ci.high if ci else '',
       correct25=b,n25=l,faster=int(((kk!=rr)&(pp==np.minimum(kk,rr))).sum()),faster_n=int((kk!=rr).sum()),
       keep_only=int(((k>0)&(r==0)).sum()),refresh_only=int(((r>0)&(k==0)).sum()),both=int(((r>0)&(k>0)).sum()),neither=int(((r==0)&(k==0)).sum()),
       by25=int(((y>0)&(y<=25)).sum()),success=int((y>0).sum()),sr_pct=100*(y>0).mean(),use26=int(((y>25)|(y==0)).sum()))
    if timed:
        gate=[v['decision_ms'] for v in rows if v['decision_ms']!='']
        ts=[v['episode_ms'] for v in rows if v['episode_ms']!='']
        info.update(gate_med=np.median(gate) if gate else '',gate_p95=np.percentile(gate,95) if gate else '',mean_ms=np.mean(ts) if ts else '',median_ms=np.median(ts) if ts else '',p95_ms=np.percentile(ts,95) if ts else '')
    return info
totals=[stats(m) for m in names]
for info in totals:
    print(info['method'],info['correct'],info['decisive'],info['success'],info.get('mean_ms',''))
print('consistency',sum(x['steps_changed'] for x in checks),sum(x['success_changed'] for x in checks),'unique timing calls',n_calls)
if partial:sys.exit()
comparisons=[]
for m,b in [('mean4','terminal4'),('mean5','terminal5'),('mean5','terminal4'),('mean5','mean4')]+[(m,'rh5') for m in methods[1:]]:
    x=group(m);y=group(b)
    eq([v['row'] for v in x],[v['row'] for v in y])
    w=[u['row'] for u,v in zip(x,y) if u['actual'] and not v['actual']]
    l=[v['row'] for u,v in zip(x,y) if v['actual'] and not u['actual']]
    delta=np.array([int(u['actual']>0)-int(v['actual']>0) for u,v in zip(x,y)])
    # Paired nonparametric bootstrap via sufficient counts (loss,tie,win).
    draws=np.random.default_rng(20261217).multinomial(len(delta),np.bincount(delta+1,minlength=3)/len(delta),size=50000)
    ci=np.percentile(100*(draws[:,2]-draws[:,0])/len(delta),[2.5,97.5])
    comparisons.append(dict(strategy=m,reference=b,different=sum(u['choice']!=v['choice'] for u,v in zip(x,y)),wins=len(w),losses=len(l),
        diff_pp=100*delta.mean(),ci_low=ci[0],ci_high=ci[1],p_exact=binomtest(len(w),len(w)+len(l)).pvalue if w or l else 1.,
        won_rows=' '.join(map(str,w)),lost_rows=' '.join(map(str,l))))
changed=[]
for i,z in enumerate(group('rh5')):
    if bool(z['keep'])==bool(z['refresh']):continue
    row={k:z[k] for k in ['row','episode','seed','start','keep','refresh']}
    for m in methods[1:]:
        rec=group(m)[i]
        row[m]=rec['choice'];row[m+'_gain']=rec['gain'];row[m+'_step']=rec['actual']
    changed.append(row)
write('decisive',changed);write('comparisons',comparisons);write('summary',totals)
write('batches',[stats(m,s) for m in names for s in range(101,111)])
write('episodes',records);write('checks',checks)
if timed:write('calls',calls)
