"""Offline paired replay. Positive keep minus refresh selects refresh."""
import numpy as np
import csv
from pathlib import Path
root=Path(__file__).resolve().parent
base=root.parent/'horizon/results'
paired=root.parent/'fifth/results'
out=root/'results'
out.mkdir(exist_ok=True)
eq=np.testing.assert_array_equal
def read(p):return list(csv.DictReader(p.open()))
def save(name,rows):
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
cases=read(base/'cases.csv')
assert (base/'cases.csv').read_bytes()==(paired/'cases.csv').read_bytes()
ids=np.array([int(c['row']) for c in cases])
seeds=np.array([int(c['seed']) for c in cases])
assert len(np.unique(ids))==len(ids)==300
focus={int(c['row']) for c in read(paired/'focus.csv')}
assert len(focus)==8
periods=(25,5)
steps={p:np.zeros((300,2),int) for p in periods}
curves={h:np.full((300,2,h),np.nan) for h in range(1,6)}
baseline={}
for s in (0,1,42):
    ii=np.flatnonzero(seeds==s)
    for p in periods:
        for j,src in enumerate(('keep','refresh')):
            with np.load(paired/f'{s}-{p}-{src}.npz') as d:
                eq(d['rows'],ids[ii])
                eq(d['sim_seed'],[int(cases[i]['sim_seed']) for i in ii])
                diff=d['states']-d['initial'][None,:,-7:]
                ang=abs(diff[:,:,4])
                hit=(np.linalg.norm(diff[:,:,:4],axis=-1)<20)&(np.minimum(ang,2*np.pi-ang)<np.pi/9)
                eq(hit.any(0),d['ok'])
                eq(np.where(hit.any(0),hit.argmax(0)+1,0),d['steps'])
                steps[p][ii,j]=d['steps']
                identity=d['identity']
        active=(steps[p][ii]==0)|(steps[p][ii]>20)
        eq(active[:,0],active[:,1])
        for h in curves:
            with np.load(base/f'{s}-{p}-{h}.npz') as d:
                eq(d['identity'],identity);eq(d['rows'],ids[ii])
                ix=d['index'];eq(ix,np.flatnonzero(active[:,0]))
                curve=d['curve'].astype(float)
                assert np.isfinite(curve).all() and curve.shape==(len(ix),2,h)
                eq(curve[:,:,-1],d['cost'])
                if p==25:curves[h][ii[ix]]=curve
                else:eq(curves[h][ii[ix]],curve)
                baseline.setdefault((p,h),np.zeros(300,int))[ii]=d['steps']
live=np.isfinite(curves[1][:,0,0]);assert live.sum()==213
for h,x in curves.items():np.testing.assert_allclose(x,curves[5][:,:,:h],rtol=1e-5,atol=1e-4)
for p in periods:
    eq(steps[p][~live,0],steps[p][~live,1])
    assert set(ids[(steps[p][:,0]>0)!=(steps[p][:,1]>0)])<=focus
def score(x,method,gamma=.9):
    if method=='terminal':return x[:,:,-1]
    if method=='minimum':return x.min(axis=-1)
    if method=='sum':return x.sum(axis=-1)
    assert method=='discount'
    return x@(gamma**np.arange(x.shape[2]))
def evaluate(cost,p):
    take=cost[:,1]<cost[:,0]
    k,r=steps[p].T
    y=np.where(take,r,k)
    return y,take
def summarize(cost,p,h,method):
    y,take=evaluate(cost,p)
    k,r=steps[p].T
    def success(x,t):return (x>0)&(x<=t)
    def accuracy(t):
        dec=success(k,t)!=success(r,t)
        return int((success(y,t)&dec).sum()),int(dec.sum())
    a,b=accuracy(50);c,d=accuracy(20+5*h);e,f=accuracy(25)
    kk,rr,yy=[np.where(x>0,x,51) for x in (k,r,y)]
    ref=baseline[p,4]
    return dict(period=p,h=h,method=method,refresh=int(take.sum()),score_ties=int((cost[:,0]==cost[:,1]).sum()),
        correct=a,decisive=b,accuracy=100*a/b,success=int((y>0).sum()),sr=100*(y>0).mean(),by25=int(success(y,25).sum()),correct25=e,n25=f,
        endpoint_correct=c,endpoint_n=d,faster_correct=int(((kk!=rr)&(yy==np.minimum(kk,rr))).sum()),faster_n=int((kk!=rr).sum()),
        gained_vs_T4=int(((y>0)&(ref==0)).sum()),lost_vs_T4=int(((y==0)&(ref>0)).sum()),
        lost_rows=' '.join(map(str,ids[(y==0)&(ref>0)])),seed0=sum(y[seeds==0]>0),seed1=sum(y[seeds==1]>0),seed42=sum(y[seeds==42]>0))
methods=['terminal','minimum','sum','discount']
summary=[];episodes=[];sensitivity=[];paths=[]
for h,x in curves.items():
    for i in np.flatnonzero(live):
        paths.append(dict(row=ids[i],seed=seeds[i],block=h,step=20+h*5,keep=x[i,0,-1],refresh=x[i,1,-1],gain=x[i,0,-1]-x[i,1,-1]))
    for m in methods:
        cost=score(x,m)
        if h==1:eq(cost,x[:,:,0])
        if m=='discount':np.testing.assert_allclose(cost, sum(x[:,:,t]*(.9**t) for t in range(h)))
        for p in periods:
            y,take=evaluate(cost,p)
            if m=='terminal':eq(y,baseline[p,h])
            info=summarize(cost,p,h,m);summary.append(info)
            print(p,h,m,info['correct'],info['success'],info['by25'],info['faster_correct'],info['refresh'],info['lost_rows'])
            for i,row in enumerate(ids):
                episodes.append(dict(period=p,h=h,method=m,seed=seeds[i],row=row,focus=row in focus,active=live[i],
                    keep_cost=cost[i,0] if live[i] else '',refresh_cost=cost[i,1] if live[i] else '',gain=cost[i,0]-cost[i,1] if live[i] else '',
                    choice=('refresh' if take[i] else 'keep') if live[i] else 'early',keep_step=steps[p][i,0],refresh_step=steps[p][i,1],selected_step=y[i]))
    for gamma in (.5,.7,.8,.85,.9,.95,.99,1.):
        cost=score(x,'discount',gamma)
        if gamma==1.:np.testing.assert_allclose(cost,score(x,'sum'))
        for p in periods:sensitivity.append(dict(gamma=gamma,**summarize(cost,p,h,'discount')))
for name,data in [('summary',summary),('episodes',episodes),('focus',[r for r in episodes if r['focus']]),('sensitivity',sensitivity),('paths',paths)]:save(name,data)
# Exploratory only: selected after reviewing the errors. Include every suffix length.
extra=[];detail=[]
for h,x in curves.items():
    for length in range(1,h+1):
        cost=x[:,:,-length:].mean(axis=-1)
        for p in periods:
            info=summarize(cost,p,h,'tail_mean')
            extra.append(dict(window=length,**info))
            if length==2 and h in (4,5):
                y,take=evaluate(cost,p)
                print('posthoc',p,h,info)
                for i in np.flatnonzero(live):
                    detail.append(dict(period=p,h=h,row=ids[i],gain=cost[i,0]-cost[i,1],choice='refresh' if take[i] else 'keep',step=y[i]))
save('exploratory_windows',extra);save('exploratory_tail2',detail)
# Validate against stored paired episode labels by an independent keyed join.
previous={(int(r['period']),int(r['h']),int(r['row'])):r for r in read(base/'episodes.csv')}
for t in episodes:
    v=previous[t['period'],t['h'],t['row']]
    assert t['keep_step']==int(v['k']) and t['refresh_step']==int(v['r'])
    assert t['selected_step']==int(v['r' if t['choice']=='refresh' else 'k'])
    if t['method']=='terminal':assert t['choice']==v['choice'] and t['selected_step']==int(v['actual'])
for p in periods:
    for h in curves:
        for method in methods:
            tmp=[r for r in episodes if (r['period'],r['h'],r['method'])==(p,h,method)]
            ss=next(v for v in summary if (v['period'],v['h'],v['method'])==(p,h,method))
            assert len(tmp)==300 and sum(bool(t['selected_step']) for t in tmp)==ss['success']
            assert sum(t['selected_step']>0 and (bool(t['keep_step'])!=bool(t['refresh_step'])) for t in tmp)==ss['correct']
print('Verified 12000 offline selections including 3000 previously simulated terminal cases.')
