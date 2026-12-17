"""Verify trajectories and compare model ranking to paired interventional outcomes."""
from pathlib import Path
import sys,csv
import numpy as np
from scipy.stats import binomtest,spearmanr
root=Path(__file__).resolve().parent
out=root/'results'
prior=root.parent/'branch_value/results'
pair=root.parent/'fifth/results'
def read(p):return list(csv.DictReader(p.open()))
def save(name,data):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
def load(p):
    with np.load(p) as f:return dict(f)
def verify(d):
    diff=d['states']-d['initial'][None,:,-7:]
    ang=abs(diff[:,:,4])
    hit=(np.linalg.norm(diff[:,:,:4],axis=2)<20)&(np.minimum(ang,2*np.pi-ang)<np.pi/9)
    eq(hit.any(0),d['ok'])
    eq(np.where(hit.any(0),hit.argmax(0)+1,0),d['steps'])
    return np.stack((np.linalg.norm(diff[:,:,:4],axis=2),np.rad2deg(np.minimum(ang,2*np.pi-ang))),axis=-1)
eq=np.testing.assert_array_equal
seeds=[0,1,42];periods=[25,5];horizons=range(1,6)
records=[];calls=[];checks=[];detail=[]
focus=[int(x['row']) for x in read(prior/'focus.csv')]
assert len(focus)==8
for f in ['cases.csv','normalization.json']:
    assert (out/f).read_bytes()==(prior/f).read_bytes()==(pair/f).read_bytes()
assert len(set(x['row'] for x in read(out/'cases.csv')))==300
partial='--partial' in sys.argv
for s in seeds:
    one=load(prior/f'{s}-refresh.npz')
    for p in periods:
        k,r=[load(pair/f'{s}-{p}-{a}.npz') for a in ('keep','refresh')]
        ek,er=verify(k),verify(r)
        for h in horizons:
            path=out/f'{s}-{p}-{h}.npz'
            if partial and not path.exists():continue
            d=load(path)
            verify(d)
            ix=d['index'];lat=d['lat'];steps=d['steps']
            for z in [k,r]:
                for key in ('rows','sim_seed','initial','identity'):eq(d[key],z[key])
                for key in ['commands','states']:eq(d[key][:20],z[key][:20])
            eq(ix,np.flatnonzero((steps>20)|(steps==0)))
            eq(ix,one['index']);eq(d['seq'][:,:,0],one['block'])
            assert d['seq'].shape==(len(ix),2,h,10)
            np.testing.assert_allclose(d['curve'][:,:,0],one['cost'],rtol=1e-5,atol=1e-4)
            eq(d['curve'][:,:,-1],d['cost'])
            if h==1:eq(d['cost'],one['cost'])
            last=out/f'{s}-{p}-5.npz'
            if last.exists():
                full=load(last)
                np.testing.assert_allclose(d['seq'],full['seq'][:,:,:h],atol=2e-6)
                np.testing.assert_allclose(d['cost'],full['curve'][:,:,h-1],rtol=1e-5,atol=1e-4)
            if p==5:
                other=load(out/f'{s}-25-{h}.npz')
                eq(d['cost'],other['cost']);eq(d['states'][:25],other['states'][:25])
            pick=np.zeros(100,bool)
            pick[ix]=d['cost'][:,1]<d['cost'][:,0]
            expected=np.where(pick,r['steps'],k['steps'])
            for key in ['states','commands']:
                truth=np.where(pick[None,:,None],r[key],k[key])
                eq(d[key][:25],truth[:25])
            schedule=[1,21]+list(range(26,51,p))
            eq(d['plan_steps'],schedule)
            assert lat.shape==(len(schedule),100) and np.all(lat[np.isfinite(lat)]>0)
            for j,t in enumerate(schedule):
                valid=(steps==0)|(steps>=t)
                eq(np.isfinite(lat[j]),valid)
                for i in np.flatnonzero(valid):
                    calls.append(dict(seed=s,period=p,h=h,row=d['rows'][i],step=t,ms=lat[j,i]))
            checks.append(dict(seed=s,period=p,h=h,b1_mismatch=(d['single_choice'][ix]!=pick[ix]).sum(),step_mismatch=(steps!=expected).sum(),success_mismatch=((steps>0)!=(expected>0)).sum()))
            lookup={i:j for j,i in enumerate(ix)}
            for i,row in enumerate(d['rows']):
                active=i in lookup
                ck,cr=map(float,d['cost'][lookup[i]]) if active else (None,None)
                rec=dict(seed=s,period=p,h=h,row=int(row),focus=row in focus,active=active,keep_cost=ck,refresh_cost=cr,gain=ck-cr if active else None,
                    choice=('refresh' if pick[i] else 'keep') if active else 'early',k=int(k['steps'][i]),r=int(r['steps'][i]),selected=int(expected[i]),actual=int(steps[i]),
                    decision_ms=lat[1,i] if active else None,episode_ms=np.nansum(lat[:,i]))
                records.append(rec)
                if row in focus and h==1:
                    for label,z,e in [('keep',k,ek),('refresh',r,er)]:
                        for t in range(21,(z['steps'][i] or 50)+1):
                            detail.append(dict(row=row,period=p,branch=label,step=t,pos=e[t-1,i,0],angle_deg=e[t-1,i,1]))
            print('verified',s,p,h,'success',sum(steps>0),'refresh',pick.sum(),'ms',round(np.nanmedian(lat[1]),2),'drift',list(checks[-1].values())[-3:])
if partial:sys.exit()
assert len(records)==3000
summary=[];deltas=[]
def metrics(a,b,choice):
    diff=(a!=b)
    return int(((choice==np.maximum(a,b))&diff).sum()),int(diff.sum())
for p in periods:
    for h in horizons:
        hh=[v for v in records if v['period']==p and v['h']==h]
        for s in ['all']+seeds:
            rr=[v for v in hh if s=='all' or v['seed']==s]
            keep,refresh,chosen,actual=[np.array([v[col] for v in rr]) for col in ['k','r','selected','actual']]
            def win(x,limit):return (x>0)&(x<=limit)
            def decisive(limit):return metrics(*[win(x,limit) for x in [keep,refresh,chosen]])
            c,n=decisive(50);c25,n25=decisive(25);ce,ne=decisive(20+5*h)
            a,b,v=[np.where(x==0,51,x) for x in [keep,refresh,chosen]]
            early=int(((v==np.minimum(a,b))&(a!=b)).sum())
            eps=[x['episode_ms'] for x in rr]
            costs=[x['decision_ms'] for x in rr if x['active']]
            assert len(rr)==(300 if s=='all' else 100)
            if s=='all':
                assert len(costs)==213 and n==(5 if p==25 else 6)
            improved=sum((actual>0)&(keep==0));lost=sum((actual==0)&(keep>0))
            stats=dict(period=p,h=h,seed=s,n=len(rr),active=len(costs),refresh=sum(x['choice']=='refresh' for x in rr),
                correct=c,decisive=n,correct25=c25,decisive25=n25,correct_endpoint=ce,decisive_endpoint=ne,
                faster_correct=early,faster_n=int((a!=b).sum()),by25=win(actual,25).sum(),success=(actual>0).sum(),sr=(actual>0).mean()*100,
                gain_keep=improved,loss_keep=lost,p_vs_keep=binomtest(improved,improved+lost).pvalue if improved+lost else 1.,
                decision_median_ms=np.median(costs),decision_mean_ms=np.mean(costs),decision_p95_ms=np.percentile(costs,95),episode_mean_ms=np.mean(eps),episode_p95_ms=np.percentile(eps,95))
            summary.append(stats)
            if s=='all':
                print(p,h,stats['refresh'],f'{c}/{n}',f'{ce}/{ne}',early,stats['by25'],stats['success'],*[round(float(stats[key]),2) for key in ['decision_median_ms','episode_mean_ms']])
                base=[x for x in records if x['period']==p and x['h']==1]
                eq([x['row'] for x in base],[x['row'] for x in rr])
                better=sum(x['actual']>0 and not y['actual'] for x,y in zip(rr,base))
                worse=sum(y['actual']>0 and not x['actual'] for x,y in zip(rr,base))
                deltas.append(dict(period=p,h=h,different=sum(x['choice']!=y['choice'] for x,y in zip(rr,base)),won=better,lost=worse,p=binomtest(better,better+worse).pvalue if better+worse else 1.))
save('summary.csv',summary);save('episodes.csv',records);save('checks.csv',checks);save('calls.csv',calls)
save('focus.csv',[v for v in records if v['focus']]);save('errors.csv',detail);save('vs_h1.csv',deltas)
for row in focus:
    print(row,[(x['h'],round(x['gain'],3),x['actual']) for x in records if x['period']==25 and x['row']==row])
# Secondary evaluation: realized geometry at the matching future step, conditional on both arms still active.
rank=[]
for p in periods:
    for h in horizons:
        t=20+5*h; gain=[];y=[]
        for s in seeds:
            err=[]
            for src in ('keep','refresh'):
                traj=load(pair/f'{s}-{p}-{src}.npz')
                err.append(verify(traj)[t-1])
            cohort=[x for x in records if x['seed']==s and x['period']==p and x['h']==h]
            eq(traj['rows'],[x['row'] for x in cohort])
            for i,x in enumerate(cohort):
                if (0<x['k']<=t) or (0<x['r']<=t):continue
                gain.append(x['gain'])
                y.append(err[0][i]-err[1][i])
        for j,label in enumerate(['position','angle']):
            a=np.asarray(gain);b=np.asarray(y)[:,j];valid=abs(b)>1e-6
            rank.append(dict(period=p,h=h,step=t,metric=label,eligible=len(a),n=int(valid.sum()),correct=int(((a*b>0)&valid).sum()),rho=spearmanr(a,b).statistic))
save('geometry.csv',rank)
