"""Synchronized batch-one replay on real inputs, reuse identical Direct calls by exact input SHA."""
from experiment import *
import gc
net=c.build(c.jepa.JEPA,'cuda')
names=[m for m in METHODS if m!='refresh']
keys=['pixels','goal','action']
def one(info,i):
    return {k:info[k][i:i+1] for k in keys}
def digest(x):
    return c.digest(*(x[k].numpy() for k in keys))
def direct(x):
    return net.get_action(x,horizon=5).cpu()
def measure(fn,*args):
    torch.cuda.synchronize()
    t=time.perf_counter_ns()
    z=fn(*args)
    torch.cuda.synchronize()
    return z,(time.perf_counter_ns()-t)/1e6
@torch.inference_mode()
def time_group(seed):
    data={m:dict(np.load(out/f'{seed}-{m}.npz')) for m in METHODS}
    obs={m:torch.load(HERE/'inputs'/f'{seed}-{m}.pt',map_location='cpu',weights_only=True) for m in METHODS}
    first=obs['rh5'][1];gate=obs['refresh'][21]
    old=torch.from_numpy(data['rh5']['original'])
    active=data['min3']['index']
    for m,d in data.items():
        for t,sha in zip(d['plan_steps'],d['hashes']):
            x=first if t==1 else gate if t==21 else obs[m][26]
            assert digest(x)==sha
    lat=np.full((len(names),3,100),np.nan)
    b1=np.full((len(names),100),-1)
    rng=np.random.default_rng(seed+20261217)
    for _ in range(5):direct(one(first,0))
    for m in names[1:]:
        for _ in range(2):decide(net,one(gate,0),old[active[:1]],m)
    for i in range(100):
        _,lat[:,0,i]=measure(direct,one(first,i))
    for j,i in enumerate(active):
        x=one(gate,j)
        for mi in rng.permutation(np.arange(1,len(names))):
            m=names[mi]
            res,lat[mi,1,i]=measure(decide,net,x,old[i:i+1],m)
            b1[mi,i]=int(res[1][0,1]<res[1][0,0])
    # Every unique step-26 observation and history receives a timed call.
    times={}
    for mi in rng.permutation(len(names)):
        m=names[mi];steps=data[m]['steps'];inp=obs[m][26]
        live=np.flatnonzero((steps==0)|(steps>=26))
        assert len(live)==len(inp['pixels'])
        for j,i in enumerate(live):
            x=one(inp,j);key=(i,digest(x))
            if key not in times:_,times[key]=measure(direct,x)
            lat[mi,2,i]=times[key]
    assert np.all(lat[np.isfinite(lat)]>0)
    print(time.strftime('%T'),seed,'timed',100+5*len(active)+len(times),'calls',np.round(np.nansum(lat,(1,2))/100,2),flush=True)
    return dict(methods=names,rows=data['rh5']['rows'],lat=lat,b1=b1,n_direct=100+len(times))
with sdpa_kernel_context('math'):
    for seed in range(101,111):
        path=out/f'{seed}-latency.npz'
        if path.exists():continue
        d=time_group(seed)
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**d)
        os.replace(tmp,path)
        gc.collect()
