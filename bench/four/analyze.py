"""Audit the paired interventions, timing coverage, and first successful steps."""
from pathlib import Path
import csv,json,sys
import numpy as np
from scipy.stats import binomtest
root=Path(__file__).resolve().parent
out=root/'results'
ref=root.parent/'fifth/results'
previous=root.parent/'adaptive/results'
methods=['prediction','goal','intent','action']
seeds=[0,1,42]
periods=[25,5]
def load(p):return dict(np.load(p))
def read(p):return list(csv.DictReader(p.open()))
def save(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
cases=read(out/'cases.csv')
focus={int(r['row']) for r in read(ref/'focus.csv')}
assert len(focus)==8 and len(set(r['row'] for r in cases))==300
for f in ['cases.csv','normalization.json']:
    assert (out/f).read_bytes()==(ref/f).read_bytes()
scale=json.loads((out/'normalization.json').read_text())['scale']
eq=np.testing.assert_array_equal
records=[];traces=[];timing=[];checks=[]
def audit(s,p,m):
    d=load(out/f'{s}-{p}-{m}.npz')
    k,r=[load(ref/f'{s}-{p}-{arm}.npz') for arm in ['keep','refresh']]
    rows=[x for x in cases if int(x['seed'])==s]
    for field,attr in [('row','rows'),('sim_seed','sim_seed')]:
        eq(d[attr],[int(x[field]) for x in rows])
    for arm in (k,r):
        for key in ('initial','identity','rows','sim_seed'):eq(d[key],arm[key])
        for key in ('commands','states'):eq(d[key][:20],arm[key][:20])
    delta=d['states']-d['initial'][None,:,-7:]
    angle=np.abs(delta[:,:,4])
    e=np.stack([np.linalg.norm(delta[:,:,:4],axis=2),np.rad2deg(np.minimum(angle,2*np.pi-angle)),np.linalg.norm(delta[:,:,:2],axis=2),np.linalg.norm(delta[:,:,2:4],axis=2)],axis=2)
    hit=(e[:,:,:2]<20).all(2)
    step=d['steps'];live=d['live'];mask=d['refresh'];score=d['score']
    eq(hit.any(0),d['ok']);eq(step,np.where(hit.any(0),hit.argmax(0)+1,0))
    eq(live,(step==0)|(step>20))
    eq(live,np.isfinite(score));eq(mask,score>d['threshold'])
    np.testing.assert_allclose(np.median(score[live]),d['threshold'],rtol=1e-6)
    assert mask.sum()==live.sum()//2
    if m=='prediction':
        b=load(previous/f'{s}-{p}.npz')
        eq(mask,b['refresh']);eq(step,b['steps'])
        np.testing.assert_allclose(score[live],b['score'][live],rtol=1e-5)
    if m=='action':
        delta_u=(k['commands'][20:25]-r['commands'][20:25])/scale
        valid=live&np.isfinite(delta_u).all((0,2))
        check=np.linalg.norm(delta_u[:,valid].transpose(1,0,2).reshape(valid.sum(),10),axis=1)
        np.testing.assert_allclose(check,score[valid],rtol=0.0001,atol=0.0001)
    if p==5:
        other=load(out/f'{s}-25-{m}.npz')
        eq(other['score'],score);eq(other['refresh'],mask);eq(other['states'][:25],d['states'][:25])
    selected=np.where(mask,r['steps'],k['steps'])
    metrics=dict(seed=s,period=p,method=m,step_diffs=int((selected!=step).sum()),outcome_diffs=int(((selected>0)!=(step>0)).sum()))
    for key in ['commands','states']:
        diff=d[key]-np.where(mask[None,:,None],r[key],k[key])
        metrics[key+'_max']=np.nanmax(abs(diff))
    checks.append(metrics)
    lat=d['lat'];schedule=[1,21]+list(range(26,51,p));eq(d['plan_steps'],schedule)
    assert lat.shape==(len(schedule)+1,100)
    assert (lat[np.isfinite(lat)]>0).all()
    for j,t in enumerate(schedule+[0]):
        valid=live if t==0 else mask if t==21 else (step==0)|(step>=t)
        eq(np.isfinite(lat[j]),valid)
        for i in np.flatnonzero(valid):
            timing.append(dict(seed=s,period=p,method=m,row=int(d['rows'][i]),event='judge' if t==0 else 'plan',step=t or 21,ms=lat[j,i]))
    for i,row in enumerate(d['rows']):
        records.append(dict(period=p,method=m,seed=s,row=int(row),focus=int(row in focus),live=int(live[i]),
          score=score[i] if live[i] else '',threshold=float(d['threshold']),refresh=int(mask[i]),keep_step=int(k['steps'][i]),refresh_step=int(r['steps'][i]),
          step=int(step[i]),replans=int(np.isfinite(lat[1:-1,i]).sum()),judge_ms=lat[-1,i] if live[i] else '',total_ms=np.nansum(lat[:,i])))
        if row in focus:
            for t,v in enumerate(e[:step[i] or 50,i]):
                traces.append(dict(period=p,method=m,seed=s,row=int(row),step=t+1,joint=v[0],angle_deg=v[1],agent=v[2],block=v[3]))
    print(s,p,m,'ok',d['ok'].sum(),'by25',sum((step>0)&(step<=25)),'replans',np.isfinite(lat[1:-1]).sum(),'mean',round(np.nansum(lat)/100,2),'step deviations',metrics['step_diffs'])
for s in seeds:
    for p in periods:
        for m in methods:
            if '--partial' in sys.argv and not (out/f'{s}-{p}-{m}.npz').exists():continue
            audit(s,p,m)
if '--partial' in sys.argv:sys.exit()
assert len(records)==2400
summary=[]
def select(arr,p,m,s):
    return [r for r in arr if r['period']==p and r['method']==m and (s=='all' or r['seed']==s)]
for p in periods:
 for m in methods:
    for s in seeds+['all']:
        rr=select(records,p,m,s)
        calls=select(timing,p,m,s)
        n=len(rr)
        judge=[c['ms'] for c in calls if c['event']=='judge']
        plan=[c['ms'] for c in calls if c['event']=='plan']
        total=[r['total_ms'] for r in rr]
        assert np.isclose(sum(total),sum(judge)+sum(plan))
        assert len(plan)==n+sum(r['replans'] for r in rr)
        better=sum(r['step']>0 and not r['keep_step'] for r in rr)
        worse=sum(not r['step'] and r['keep_step']>0 for r in rr)
        successes=sum(r['step']>0 for r in rr)
        row=dict(period=p,method=m,seed=s,n=n,active=len(judge),refresh=sum(r['refresh'] for r in rr),later=len(plan)-n-sum(r['refresh'] for r in rr),replans=len(plan)-n,plans=len(plan),
             by25=sum(0<r['step']<=25 for r in rr),success=successes,sr=100*successes/n,win_vs_keep=better,loss_vs_keep=worse,
             judge_median_ms=np.median(judge),judge_mean_ms=np.mean(judge),plan_median_ms=np.median(plan),plan_mean_ms=np.mean(plan),
             total_mean_ms=np.mean(total),total_p95_ms=np.percentile(total,95),total_ms=sum(total))
        summary.append(row)
        if s=='all':print(row)
pairs=[]
for p in periods:
 for i,m in enumerate(methods):
    a=select(records,p,m,'all')
    for other in methods[i+1:]:
        b=select(records,p,other,'all')
        eq([t['row'] for t in a],[t['row'] for t in b])
        win=sum(x['step']>0 and not y['step'] for x,y in zip(a,b))
        loss=sum(y['step']>0 and not x['step'] for x,y in zip(a,b))
        pairs.append(dict(period=p,a=m,b=other,different_decisions=sum(x['refresh']!=y['refresh'] for x,y in zip(a,b)),a_only=win,b_only=loss,p_exact=binomtest(win,win+loss).pvalue if win+loss else 1.))
for name,arr in [('summary',summary),('pairs',pairs),('checks',checks),('episodes',records),('focus',[r for r in records if r['focus']]),('errors',traces),('calls',timing)]:save(name+'.csv',arr)
