from pathlib import Path
import numpy as np,csv,json
from scipy.stats import spearmanr,binomtest
root=Path(__file__).resolve().parent
out=root/'results'
prior=root.parent/'fifth/results'
def read(p):return list(csv.DictReader(open(p)))
def save(name,L):
    with open(out/name,'w') as f:
        w=csv.DictWriter(f,fieldnames=L[0]);w.writeheader();w.writerows(L)
eq=np.testing.assert_array_equal
norm=json.loads((out/'normalization.json').read_text())
assert (out/'cases.csv').read_bytes()==(prior/'cases.csv').read_bytes()
focus={int(r['row']) for r in read(prior/'focus.csv')}
def load(path):
    d=dict(np.load(path))
    q=d['states']-d['initial'][None,:,-7:]
    a=abs(q[:,:,4])
    e=np.stack([np.linalg.norm(q[:,:,:4],axis=-1),np.degrees(np.minimum(a,2*np.pi-a))],-1)
    hit=(e<20).all(-1)
    eq(d['steps'],np.where(hit.any(0),hit.argmax(0)+1,0));eq(d['ok'],hit.any(0))
    d['err']=e
    return d
records=[]
for s in [0,1,42]:
    k,r=[load(out/f'{s}-{src}.npz') for src in ['keep','refresh']]
    ix=r['index']
    for z,src,j in [(k,'keep',0),(r,'refresh',1)]:
        prev=load(prior/f'{s}-25-{src}.npz')
        for key in ['rows','initial','identity','sim_seed','commands','states','steps']:eq(z[key],prev[key])
        eq(ix,np.flatnonzero((z['steps']==0)|(z['steps']>20)))
        actions=r['block'][:,j].reshape(-1,5,2)*norm['scale']+norm['mean']
        real=z['commands'][20:25,ix].transpose(1,0,2)
        ok=np.isfinite(real)
        np.testing.assert_allclose(real[ok],actions[ok],atol=2e-6)
        hist=(z['commands'][15:20,ix].transpose(1,0,2)-norm['mean'])/norm['scale']
        np.testing.assert_allclose(r['act20'].reshape(-1,5,2),hist,atol=2e-6)
        fast=load(prior/f'{s}-5-{src}.npz')
        eq(fast['rows'],z['rows']);eq(fast['states'][:25],z['states'][:25])
        z['dense']=fast['steps']
        z['latent']=np.sum((z['observed'][ix]-r['goal'])**2,axis=-1)
    for key in ['commands','states']:eq(k[key][:20],r[key][:20])
    np.testing.assert_allclose(r['cost'],((r['pred']-r['goal'][:,None])**2).sum(-1),rtol=1e-5)
    for i,row in enumerate(r['rows']):
        t=dict(seed=s,row=int(row),focus=int(row in focus),active=int(i in ix),keep_cost='',refresh_cost='',gain='',choice='early',keep_latent='',refresh_latent='',keep_pos='',keep_angle='',refresh_pos='',refresh_angle='')
        if i in ix:
            j=np.flatnonzero(ix==i)[0]
            a,b=map(float,r['cost'][j])
            t.update(keep_cost=a,refresh_cost=b,gain=a-b,choice='refresh' if b<a else 'keep')
            for z,src in [(k,'keep'),(r,'refresh')]:
                if not 0<z['steps'][i]<=25:
                    t[src+'_latent']=float(z['latent'][j])
                    t[src+'_pos'],t[src+'_angle']=z['err'][24,i]
        for name,key in [('main','steps'),('dense','dense')]:
            for z,src in [(k,'keep'),(r,'refresh')]:t[name+'_'+src]=int(z[key][i])
            t[name+'_selected']=int((r if t['choice']=='refresh' else k)[key][i])
        records.append(t)
assert len(records)==len(set(t['row'] for t in records))==300
active=[t for t in records if t['active']]
assert len(active)==213
save('paired.csv',records);save('focus.csv',[t for t in records if t['focus']])
print('replan',sum(t['choice']=='refresh' for t in active),'cost ties',sum(t['gain']==0 for t in active))
summary=[]
for name,limit in [('main',25),('main',50),('dense',50)]:
    for seed in ['all',0,1,42]:
        subset=[t for t in records if seed=='all' or t['seed']==seed]
        k,r,v=[np.array([0<t[name+'_'+src]<=limit for t in subset]) for src in ['keep','refresh','selected']]
        correct=int((v&(k!=r)).sum());n=int((k!=r).sum())
        wins=int((v&~k).sum());losses=int((~v&k).sum())
        line=dict(regime=name,cutoff=limit,seed=seed,n_rows=len(k),replans=sum(t['choice']=='refresh' for t in subset),
            keep=k.sum(),refresh=r.sum(),selected=v.sum(),oracle=(k|r).sum(),keep_only=(k&~r).sum(),refresh_only=(r&~k).sum(),correct=correct,decisive=n,
            win_keep=wins,loss_keep=losses,p_vs_keep=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)
        summary.append(line)
        print(*line.values())
        if seed=='all':print('decision cases',[(t['row'],t['choice'],int(g)) for t,f,g in zip(subset,k!=r,v) if f])
save('summary.csv',summary)
both=[t for t in active if t['keep_latent']!='' and t['refresh_latent']!='']
pred=np.array([t['gain'] for t in both])
comparisons=[]
for key in ['latent','pos','angle','joint_max']:
    def metric(t,m):
        if key=='joint_max':return max(t[m+'_pos'],t[m+'_angle'])/20
        return t[m+'_'+key]
    target=np.array([metric(t,'keep')-metric(t,'refresh') for t in both])
    valid=target!=0
    n=int(valid.sum());win=int(((pred*target)>0).sum())
    stat=spearmanr(pred,target)
    line=dict(metric=key,both=len(both),nonties=n,correct=win,accuracy=win/n,rho=stat.statistic,always_keep=int((target<0).sum()),always_refresh=int((target>0).sum()))
    print(*line.values());comparisons.append(line)
save('short.csv',comparisons)
for t in records:
    if t['focus']:print(t['row'],*[round(float(t[k]),3) if t[k]!='' else '-' for k in ['keep_cost','refresh_cost','gain','keep_latent','refresh_latent']],t['choice'],t['main_selected'],t['dense_selected'])
# Earlier success as secondary endpoint. Failure receives budget+1.
speed=[]
for label,limit in [('main',25),('main',50),('dense',50)]:
    def penalized(key):
        return np.array([v if 0<v<=limit else limit+1 for v in (t[label+'_'+key] for t in active)])
    k,r,v=map(penalized,['keep','refresh','selected'])
    informative=k!=r
    line=dict(label=label,limit=limit,n=int(informative.sum()),correct=int(((v==np.minimum(k,r))&informative).sum()),always_keep=int((k<r).sum()),always_refresh=int((r<k).sum()),ties=int((k==r).sum()),rho=spearmanr([t['gain'] for t in active],k-r).statistic)
    speed.append(line);print(line)
save('speed.csv',speed)
