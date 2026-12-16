import sys, csv, numpy as np
from pathlib import Path
base=Path(__file__).resolve().parent
out=base/(sys.argv[1] if len(sys.argv)>1 else 'results')
def write(fn,lines):
    with (out/fn).open('w') as f:
        w=csv.DictWriter(f,fieldnames=lines[0]);w.writeheader();w.writerows(lines)
assert (out/'cases.csv').read_bytes()==(base/'results/cases.csv').read_bytes()
assert (out/'normalization.json').read_bytes()==(base/'results/normalization.json').read_bytes()
cases=list(csv.DictReader((out/'cases.csv').open()))
seeds=[0,1,42]
batches=[];calls=[];details=[];summary=[]
for h in range(1,6):
    name='original'
    for s in seeds:
        fn=f'{s}-{h}-{name}.npz'
        with np.load(out/fn) as z:
            steps=np.where(z['ok'],z['steps'],50)
            b=z['batch_ms'];lat=z['single_ms']
            assert lat.shape==(len(b),100) and np.all(np.isfinite(b)) and (b>0).all()
            count=(steps+5*h-1)//(5*h)
            assert np.array_equal(np.isfinite(lat),np.arange(len(b))[:,None]<count[None,:])
            assert np.all(lat[np.isfinite(lat)]>0)
            goal=z['initial'][None,:,-7:]
            state=z['states']
            distance=np.linalg.norm(state[:,:,:4]-goal[:,:,:4],axis=-1)
            angle=np.abs(state[:,:,4]-goal[:,:,4])
            hit=(distance<20)&(np.minimum(angle,2*np.pi-angle)<np.pi/9)
            assert np.array_equal(np.where(hit.any(0),hit.argmax(0)+1,0),z['steps'])
            assert np.array_equal(hit.any(0),z['ok'])
            rows=[r for r in cases if int(r['seed'])==s]
            for key,field in [('rows','row'),('sim_seed','sim_seed')]:
                assert z[key].tolist()==[int(r[field]) for r in rows]
            ids=z['rows']
            for i,v in enumerate(b):
                batches.append(dict(rh=h,model=name,seed=s,call=i+1,active=int(np.isfinite(lat[i]).sum()),ms=v))
                for j in np.flatnonzero(np.isfinite(lat[i])):
                    calls.append(dict(rh=h,model=name,seed=s,row=ids[j],step_before=i*5*h,ms=lat[i,j]))
            for j in range(100):
                details.append(dict(rh=h,model=name,seed=s,row=ids[j],success=int(z['ok'][j]),steps=steps[j],
                                    calls=count[j],ms=np.nansum(lat[:,j])))
    for seed in [*seeds,'all']:
        def select(arr):
            return [x for x in arr if x['rh']==h and x['model']==name and (seed=='all' or x['seed']==seed)]
        d=select(details);t=select(calls);bat=select(batches)
        assert len(t)==sum(x['calls'] for x in d)==sum(x['active'] for x in bat)
        vals=[v['ms'] for v in t]; n=len(d)
        assert np.isclose(sum(vals),sum(x['ms'] for x in d))
        summary.append(dict(rh=h,model=name,seed=seed,n=n,success=sum(x['success'] for x in d),
                    sr_pct=round(np.mean([x['success'] for x in d])*100,3),calls=len(t),calls_per_ep=len(t)/n,
                    single_median_ms=np.median(vals),single_p95_ms=np.percentile(vals,95),single_mean_ms=np.mean(vals),
                    single_ms_per_ep=sum(vals)/n,batch_calls=len(bat),batch_median_ms=np.median([x['ms'] for x in bat]),
                    batch_total_ms=sum(x['ms'] for x in bat),amortized_ms_per_ep=sum(x['ms'] for x in bat)/n))
write('timing.csv',summary);write('batch_calls.csv',batches);write('single_calls.csv',calls);write('episodes.csv',details)
write('summary.csv',[r for r in summary if r['seed']=='all'])
print('verified trajectories, timing coverage and totals',len(details),len(calls),len(batches))
for r in summary:
    if r['seed']=='all':print(' '.join(str(round(float(v),3)) if type(v)!=str else v for v in r.values()))
