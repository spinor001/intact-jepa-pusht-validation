from pathlib import Path
import csv,json,sys,numpy as np
from scipy.stats import binomtest
base=Path(__file__).resolve().parent
out=base/'results';ref=base.parent/'generalization/results'
thresholds=json.load(open(base/'thresholds.json'))
names=['rh5','refresh','terminal5']+list(thresholds)
timed='--timed' in sys.argv; partial='--partial' in sys.argv
def read(path):return list(csv.DictReader(path.open()))
def write(name,rows):
    with open(out/f'{name}.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def load(path):
    with np.load(path) as f:return dict(f)
cases=read(out/'cases.csv')
assert (out/'cases.csv').read_bytes()==(ref/'cases.csv').read_bytes()
eq=np.testing.assert_array_equal
records=[];checks=[];calls=[];n_calls=0
for s in range(101,111):
    if partial and (not all((out/f'{s}-{m}.npz').exists() for m in thresholds) or (timed and not (out/f'{s}-latency.npz').exists())):continue
    data={m:load((out if m in thresholds else ref)/f'{s}-{m}.npz') for m in names}
    k,r,h=[data[m] for m in names[:3]]
    ix=h['index'];live=np.isin(np.arange(100),ix)
    if timed:
        tm=load(out/f'{s}-latency.npz');eq(tm['names'],names);eq(tm['rows'],h['rows']);n_calls+=int(tm['n_calls'])
    meta=[v for v in cases if int(v['seed'])==s]
    for j,m in enumerate(names):
        z=data[m]
        eq(z['rows'],[int(v['row']) for v in meta])
        eq(z['sim_seed'],[int(v['sim_seed']) for v in meta])
        for key in ['original','initial','identity']:eq(z[key],k[key])
        for key in ['commands','states']:eq(z[key][:20],k[key][:20])
        delta=z['states']-z['initial'][None,:,-7:]
        a=abs(delta[:,:,4]);hit=(np.linalg.norm(delta[:,:,:4],axis=-1)<20)&(np.minimum(a,2*np.pi-a)<np.pi/9)
        eq(z['steps'],np.where(hit.any(0),hit.argmax(0)+1,0));eq(z['ok'],hit.any(0))
        eq(live,(z['steps']==0)|(z['steps']>20))
        risk=np.full(100,np.nan);risk[ix]=data['q25']['risk']
        fire=np.zeros(100,bool);pick=np.zeros(100,bool)
        if m in thresholds:
            eq(z['index'],ix);eq(z['risk'],risk[ix]);eq(z['hashes'][:2],h['hashes'][:2])
            np.testing.assert_allclose(z['risk'],h['curve'][:,0,0],rtol=1e-4,atol=1e-4)
            fire=risk>thresholds[m];eq(np.flatnonzero(fire),z['trigger'])
            eq(np.isfinite(z['cost']).all(1),fire[ix])
            pick[ix]=z['cost'][:,1]<z['cost'][:,0]
        if m=='terminal5':
            fire=live
            pick[ix]=h['cost'][:,1]<h['cost'][:,0]
        if m=='refresh':pick=live
        expected=np.where(pick,r['steps'],k['steps'])
        hpick=np.zeros(100,bool);hpick[ix]=h['cost'][:,1]<h['cost'][:,0]
        for key in ['commands','states']:
            truth=np.where(pick[None,:,None],r[key],k[key])
            mask=np.arange(25)[:,None]<np.where(z['steps']>0,z['steps'],50)
            diff=np.max(abs(z[key][:25][mask]-truth[:25][mask]))
            if key=='commands':action_diff=diff
        ck=dict(seed=s,method=m,act_max_diff=action_diff,steps_diff=int((expected!=z['steps']).sum()),success_diff=int(((expected>0)!=z['ok']).sum()),triggered_choice_diff=int(((pick!=hpick)&fire).sum()),b1_gate='',b1_choice='')
        if timed:
            l=tm['lat'][j]
            eq(np.isfinite(l[0]),np.ones(100,bool));eq(np.isfinite(l[1]),live&(m!='rh5'))
            eq(np.isfinite(l[2]),(z['steps']==0)|(z['steps']>25))
            assert np.all(l[np.isfinite(l)]>0)
            ck['b1_gate']=int((fire!=tm['fired'][j]).sum())
            ck['b1_choice']=int((pick!=tm['pick'][j]).sum())
            for t,i in zip(*np.where(np.isfinite(l))):
                calls.append(dict(seed=s,method=m,row=z['rows'][i],step=[1,21,26][t],ms=l[t,i]))
        checks.append(ck)
        for i,row in enumerate(z['rows']):
            rec=dict(seed=s,row=int(row),method=m,eligible=bool(live[i]),risk=risk[i] if live[i] else '',rollout=bool(fire[i]),
                refresh=bool(pick[i]),keep_step=int(k['steps'][i]),refresh_step=int(r['steps'][i]),full_step=int(h['steps'][i]),step=int(z['steps'][i]))
            if timed:rec.update(ms=np.nansum(l[:,i]),decision_ms=l[1,i] if np.isfinite(l[1,i]) else '')
            records.append(rec)
if not records:sys.exit()
if not partial:assert len(records)==6000
def select(m):return [v for v in records if v['method']==m]
def med(values):return np.median(values) if values else ''
def summarize(m):
    rows=select(m);k,r,h,v=[np.array([x[n] for x in rows]) for n in ['keep_step','refresh_step','full_step','step']]
    win=int(((v>0)&(h==0)).sum());loss=int(((h>0)&(v==0)).sum())
    missing=[x['row'] for x in rows if x['full_step'] and not x['step']]
    dec=(k>0)!=(r>0)
    active=sum(x['eligible'] for x in rows)
    fire=sum(x['rollout'] for x in rows)
    info=dict(method=m,n=len(rows),eligible=active,trigger=fire,trigger_pct=100*fire/active,refresh=sum(x['refresh'] for x in rows),
        by25=int(((v>0)&(v<=25)).sum()),success=int((v>0).sum()),sr=100*(v>0).mean(),decisive=int(dec.sum()),correct=int((dec&(v>0)).sum()),
        win=win,loss=loss,lost_rows=' '.join(map(str,missing)),p_exact=binomtest(win,win+loss).pvalue if win+loss else 1.)
    if timed:
        t=[x['ms'] for x in rows];f=[x['ms'] for x in select('terminal5')]
        gate=[x['decision_ms'] for x in rows if x['eligible'] and m!='rh5']
        info.update(episode_mean=np.mean(t),episode_median=np.median(t),episode_p95=np.percentile(t,95),decision_median=med(gate),
           triggered_median=med([x['decision_ms'] for x in rows if x['rollout']]),
           skipped_median=med([x['decision_ms'] for x in rows if x['eligible'] and not x['rollout'] and m in thresholds]),
           save_pct=100*(1-np.mean(t)/np.mean(f)))
    return info
summary=[summarize(m) for m in names]
for v in summary:print(v['method'],v['n'],v['eligible'],v['trigger'],v['refresh'],v['success'],v['loss'],v['lost_rows'],round(v.get('episode_mean',0),2))
print('verification',*[sum(int(v[key] or 0) for v in checks) for key in ['steps_diff','success_diff','triggered_choice_diff','b1_gate','b1_choice']],'unique calls',n_calls)
if partial:sys.exit()
write('summary',summary);write('episodes',records);write('checks',checks)
if timed:write('calls',calls)
changed=[]
for i,u in enumerate(select('terminal5')):
    if bool(u['keep_step'])==bool(u['refresh_step']):continue
    v={key:u[key] for key in ('seed','row','risk','keep_step','refresh_step','full_step')}
    for m in thresholds:
        x=select(m)[i];v[m+'_trigger']=x['rollout'];v[m+'_step']=x['step']
    changed.append(v)
write('decisive',changed)
