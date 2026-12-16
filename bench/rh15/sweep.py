"""SWM closed loop + batch-one re-timing of every visited planner input."""
import sys, time, csv, json, os
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import simulator as c
import numpy as np
import torch
from simulator import DirectSolver
old=HERE/'results'
out=HERE/(sys.argv[1] if len(sys.argv)>1 else 'repeat')
assert out.resolve().parent==HERE and out.resolve()!=old.resolve()
out.mkdir(exist_ok=True)
torch.set_num_threads(2); c.cv2.setNumThreads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.use_deterministic_algorithms(True)
print('device',torch.cuda.get_device_name(),torch.__version__,flush=True)
clock=time.perf_counter_ns

def measure(fn):
    torch.cuda.synchronize()
    t=clock();ret=fn();torch.cuda.synchronize()
    return ret,(clock()-t)/1e6

class Timed(DirectSolver):
    def solve(self,info_dict,init_action=None):
        call=super().solve
        selfref.append(self)
        if not history:
            for _ in range(2):call(info_dict,init_action)
            self.timing_history.clear()
        res,ms=measure(lambda:call(info_dict,init_action))
        assert res['actions'].shape==(len(info_dict['pixels']),5,10)
        history.append((info_dict,ms))
        return res
c.DirectSolver=Timed

def slice_one(info,i):
    return {k:v[i:i+1] if isinstance(v,(np.ndarray,list,torch.Tensor)) else v for k,v in info.items()}

@torch.inference_mode()
def single(solver,steps,rh):
    # Time identical planner code path including copies, excluding preprocessing and simulation.
    def call(inp):return DirectSolver.solve(solver,inp)
    for _ in range(12):call(slice_one(history[0][0],0))
    lat=np.full((len(history),100),np.nan)
    for j,(info,ms) in enumerate(history):
        live=np.flatnonzero((steps==0)|(steps>5*rh*j))
        assert len(live)==len(info['pixels']), (len(live),len(info['pixels']))
        for i,slot in enumerate(live):
            one=slice_one(info,i)
            ret,lat[j,slot]=measure(lambda:call(one))
            assert ret['actions'].shape==(1,5,10) and torch.isfinite(ret['actions']).all()
    return lat

ds=c.swm.data.HDF5Dataset(path=c.BASE/'data/pusht_expert_train.h5',keys_to_cache=['state','proprio','action','episode_idx','step_idx'])
stats={}
for col in ['action','proprio','state']:
    x=ds.get_col_data(col); x=x[~np.isnan(x).any(1)]
    stats[col]=c.StandardScaler().fit(x)
    if col!='action':stats['goal_'+col]=stats[col]
norm=json.loads((old/'normalization.json').read_text())
assert np.array_equal(stats['action'].mean_,norm['mean']) and np.array_equal(stats['action'].scale_,norm['scale'])
stats['action']=c.BlockStandardScaler(stats['action'])
model=c.build(c.jepa.JEPA,'cuda')
for f in ('cases.csv','normalization.json'):
    (out/f).write_bytes((old/f).read_bytes())
manifest=list(csv.DictReader((old/'cases.csv').open()))
assert len(manifest)==300
history=[];selfref=[]
for si,seed in enumerate(c.SEEDS):
    if os.getenv('ONLY_SEED') and seed!=int(os.environ['ONLY_SEED']): continue
    rows=[r for r in manifest if int(r['seed'])==seed]
    ep,start,idx=[np.array([int(r[k]) for r in rows]) for k in ['episode','start','row']]
    assert np.array_equal(ds.offsets[ep]+start,idx)
    h0=c.build_initial_history(ds,ep.tolist(),start.tolist(),5)
    identity=np.load(old/f'{seed}-1-original.npz')['identity']
    for ri,rh in enumerate([[3,4,1,5,2],[4,2,5,3,1],[5,1,3,2,4]][si]):
        if os.getenv('ONLY_RH') and rh!=int(os.environ['ONLY_RH']): continue
        file=out/f'{seed}-{rh}-original.npz'
        if file.exists():
            with np.load(file) as cached:
                assert cached['identity']==identity and np.array_equal(cached['rows'],idx) and cached['single_ms'].shape[1]==100
            continue
        history.clear();selfref.clear()
        t=time.time()
        data=c.run(ds,stats,ep,start,h0,seed,rh,model)
        sim_time=time.time()-t
        assert data['identity']==identity
        assert np.array_equal(data['sim_seed'],[int(r['sim_seed']) for r in rows])
        assert data['solver_calls']==len(history)
        with np.load(old/file.name) as before:
            for key in ['commands','states','steps','initial','ok']:
                np.testing.assert_array_equal(data[key],before[key],err_msg=f'{file} {key}')
        with c.sdpa_kernel_context('math'):
            lat=single(selfref[0],data['steps'],rh)
        tmp=file.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**data,rows=idx,single_ms=lat,batch_ms=[ms for _,ms in history],sim_seconds=sim_time)
        os.replace(tmp,file)
        print(time.strftime('%T'),seed,rh,'success',int(data['ok'].sum()),'batch calls',len(history),'single calls',np.isfinite(lat).sum(),'B1 median',round(np.nanmedian(lat),3),'elapsed',round(time.time()-t,1),flush=True)
print('COMPLETE',torch.cuda.max_memory_allocated()/2**20,'MiB')
