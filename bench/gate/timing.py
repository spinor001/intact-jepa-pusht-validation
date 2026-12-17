"""B=1 interleaved full decisions on hash-verified inputs, without simulator contention."""
from experiment import *
import gc
net=c.build(c.jepa.JEPA,'cuda')
names=['rh5','refresh','terminal5']+METHODS
keys=['pixels','goal','action']
def one(x,i):return {k:x[k][i:i+1] for k in keys}
def digest(x):return c.digest(*(x[k].numpy() for k in keys))
def direct(x):return net.get_action(x,horizon=5).cpu()
def first_cached(x):return cached_goal(net,lambda:direct(x))
def measure(fn,*args):
    torch.cuda.synchronize()
    t=time.perf_counter_ns()
    z=fn(*args)
    torch.cuda.synchronize()
    return z,(time.perf_counter_ns()-t)/1e6
def route(m,x,block,g):
    if m=='refresh':return direct(x),False,None
    if m in METHODS and risk(net,x,block,g)[0]<=thresholds[m]:
        return block,False,None
    a,cost,_,_=decide(net,x,block,'terminal5')
    return a,True,cost
@torch.inference_mode()
def group(s):
    data={};obs={}
    for m in names:
        folder=out if m in METHODS else refdir
        data[m]=dict(np.load(folder/f'{s}-{m}.npz'))
        obs[m]=torch.load(folder.parent/'inputs'/f'{s}-{m}.pt',map_location='cpu',weights_only=True)
    init=obs['rh5'][1];mid=obs['refresh'][21]
    for m,d in data.items():
        for t,h in zip(d['plan_steps'],d['hashes']):
            x=init if t==1 else mid if t==21 else obs[m][26]
            assert digest(x)==h
    active=data['terminal5']['index']
    block=torch.from_numpy(data['rh5']['original'])
    lat=np.full((len(names),3,100),np.nan)
    fired=np.zeros((len(names),100),bool)
    pick=np.zeros_like(fired)
    rng=np.random.default_rng(640+s)
    for _ in range(4):_,g=first_cached(one(init,0))
    for _ in range(3):route('terminal5',one(mid,0),block[active[:1]],g)
    gs=[]
    for i in range(100):
        x=one(init,i)
        for cached in rng.permutation(2):
            if cached:
                (_,g),lat[3:,0,i]=measure(first_cached,x)
            else:_,lat[:3,0,i]=measure(direct,x)
        gs.append(g)
    for j,i in enumerate(active):
        x=one(mid,j)
        for mi in rng.permutation(np.arange(1,len(names))):
            m=names[mi]
            res,lat[mi,1,i]=measure(route,m,x,block[i:i+1],gs[i])
            fired[mi,i]=res[1]
            pick[mi,i]=m=='refresh' or (res[1] and bool(res[2][0,1]<res[2][0,0]))
    times={}
    for mi in rng.permutation(len(names)):
        m=names[mi];steps=data[m]['steps'];inp=obs[m][26]
        live=np.flatnonzero((steps==0)|(steps>=26))
        assert len(live)==len(inp['pixels'])
        for j,i in enumerate(live):
            x=one(inp,j);key=(i,digest(x))
            if key not in times:_,times[key]=measure(direct,x)
            lat[mi,2,i]=times[key]
    print(time.strftime('%T'),s,'episode',np.round(np.nansum(lat,(1,2))/100,2), 'triggered',fired.sum(1),flush=True)
    return dict(names=names,lat=lat,fired=fired,pick=pick,rows=data['rh5']['rows'],n_calls=200+5*len(active)+len(times))
with sdpa_kernel_context('math'):
    for s in range(101,111):
        path=out/f'{s}-latency.npz'
        if path.exists():continue
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**group(s))
        os.replace(tmp,path)
        gc.collect()
