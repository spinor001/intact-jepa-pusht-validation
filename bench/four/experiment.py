"""Four predeclared median gates for the original PushT planner."""
import sys, time, csv, json, os
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import simulator as c
import numpy as np
import torch
from simulator import DirectSolver

from simulator import LoggedWorld,swm,T,StatefulActionHistoryPolicy,CALLS,sdpa_kernel_context
import random
old=HERE.parent/'rh15/recheck-20261216-213931'
out=HERE/'results'
out.mkdir(exist_ok=True)
torch.set_num_threads(2); c.cv2.setNumThreads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.use_deterministic_algorithms(True)
print('device',torch.cuda.get_device_name(),torch.__version__,flush=True)

def timed(fn):
    torch.cuda.synchronize()
    start=time.perf_counter_ns()
    val=fn()
    torch.cuda.synchronize()
    return val,(time.perf_counter_ns()-start)*1e-6

def subset(x,idx):
    return {k:v[idx] for k,v in x.items() if k in ['pixels','goal','action']}

def initial(solver,info,kind):
    net=solver.model
    cache={}
    hooks=[]
    def capture(name,at):
        count=0
        def read(mod,inputs,y):
            nonlocal count
            count+=1
            if count==at:
                cache[name]=y.reshape(len(info['pixels']),-1,y.shape[-1])[:,-1].clone()
        return read
    if kind in ['prediction','intent']:
        hooks.append(net.pred_proj.register_forward_hook(capture('pred',4)))
    if kind!='prediction':
        hooks.append(net.projector.register_forward_hook(capture('goal',2)))
    try:
        result=DirectSolver.solve(solver,info)
    finally:
        for hook in hooks:hook.remove()
    if kind=='action':cache['old']=result['actions'][:,4].cuda()
    return result,cache

def score(net,info,cache,kind):
    z=net.encode({'pixels':info['pixels'].cuda()})['emb'][:,-1]
    if kind=='prediction':v=(cache['pred']-z).norm(dim=-1)
    elif kind=='goal':v=(cache['goal']-z).norm(dim=-1)
    elif kind=='intent':
        old=net.goal_intent(cache['pred'],cache['goal'],1)
        new=net.goal_intent(z,cache['goal'],5)
        v=1-torch.nn.functional.cosine_similarity(old,new,dim=-1)
    elif kind=='action':
        intent=net.goal_intent(z,cache['goal'],5)
        prev=net.action_encoder(info['action'].cuda()[:,-1:])[:,-1]
        mean=net.intent_actor.action_mean(z,intent,prev)
        v=(cache['old']-mean).norm(dim=-1)
    return v.cpu().numpy()

class Meter(DirectSolver):
    def solve(self,info_dict,init_action=None):
        info=subset(info_dict,slice(None))
        if not self.calls:
            (res,self.cache),ms=timed(lambda:initial(self,info,kind))
        else:
            res,ms=timed(lambda:DirectSolver.solve(self,info))
        self.calls.append((info,ms))
        return res

class Scheduled(StatefulActionHistoryPolicy):
    def __init__(self,policy,history,schedule):
        super().__init__(policy,history)
        self.schedule=schedule
        self.t=0
        self.inputs={}
        self.seen=[]
        self.policy.solver.calls=[]
    def get_action(self,info_dict,**kwargs):
        self.t+=1
        solver=self.policy.solver
        if self.t==21:
            self.live=~np.asarray(info_dict['terminated'],dtype=bool).reshape(-1)
            ix=np.flatnonzero(self.live)
            hist=np.concatenate((self.history[:,1:],np.asarray(info_dict['action'],dtype=np.float32).reshape(len(self.history),-1,2)[:,-1:]),axis=1)
            probe=self.policy._prepare_info(dict(pixels=info_dict['pixels'][ix],action=hist[ix].reshape(len(ix),1,10)))
            self.probe=probe
            cache={k:v[ix] for k,v in solver.cache.items()}
            vals,self.probe_ms=timed(lambda:score(solver.model,probe,cache,kind))
            assert np.isfinite(vals).all()
            self.score=np.full(len(self.live),np.nan)
            self.score[ix]=vals
            self.threshold=np.median(vals)
            self.mask=self.score>self.threshold
            for i in np.flatnonzero(self.mask):self.policy._action_buffer[i].clear()
        elif self.t in self.schedule:
            for queue in self.policy._action_buffer:queue.clear()
        before=len(solver.calls)
        a=super().get_action(info_dict,**kwargs)
        if len(solver.calls)>before:
            self.seen.append(self.t)
            if self.t>1:self.inputs[self.t]=self.history.copy()
        if self.t==21:
            for key in ['pixels','action']:
                torch.testing.assert_close(self.probe[key][self.mask[self.live]],solver.calls[-1][0][key],rtol=0,atol=0)
        return a

@torch.inference_mode()
def replay(policy,solver,steps):
    with sdpa_kernel_context('math'):
        first=solver.calls[0][0]
        single=subset(first,slice(0,1))
        for _ in range(6):
            _,cache=initial(solver,single,kind)
            score(solver.model,single,cache,kind)
        lat=np.full((len(policy.schedule)+1,len(steps)),np.nan)
        for j,(t,(info,ms)) in enumerate(zip(policy.schedule,solver.calls)):
            ix=np.flatnonzero(policy.mask if t==21 else ((steps==0)|(steps>=t)))
            assert len(ix)==len(info['pixels'])
            for i,slot in enumerate(ix):
                x=subset(info,slice(i,i+1))
                if t==1:
                    (_,cache),lat[j,slot]=timed(lambda:initial(solver,x,kind))
                    if policy.live[slot]:
                        q=int(policy.live[:slot].sum())
                        probe=subset(policy.probe,slice(q,q+1))
                        _,lat[-1,slot]=timed(lambda:score(solver.model,probe,cache,kind))
                else:
                    _,lat[j,slot]=timed(lambda:DirectSolver.solve(solver,x))
        return lat

def run(ds,stats,ep,start,history,seed,schedule,model):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    w=LoggedWorld(env_name='swm/PushT-v1',num_envs=len(ep),max_episode_steps=100,image_shape=(224,224))
    w.seeds=[seed*1000+i for i in range(len(ep))]
    plan=swm.PlanConfig(horizon=5,receding_horizon=5,action_block=5)
    transform=T.Compose([T.ToImage(),T.ToDtype(torch.float32,scale=True),
        T.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225]),T.Resize(size=224)])
    solver=Meter(model=model,batch_size=1,num_samples=1,var_scale=0.,n_steps=0,topk=1,device='cuda',seed=seed)
    policy=swm.policy.WorldModelPolicy(solver=solver,config=plan,process=dict(stats),
        transform={'pixels':transform,'goal':transform})
    w.set_policy(Scheduled(policy,history,schedule))
    try:
        with torch.inference_mode(),sdpa_kernel_context("math"):
            m=w.evaluate(dataset=ds,episodes_idx=ep.tolist(),start_steps=start.tolist(),
                         goal_offset=25,eval_budget=50,callables=CALLS,video=None)
        hits=np.stack(w.hits); actions=np.stack(w.commands)
        ok=m['episode_successes'].astype(bool)
        assert np.array_equal(hits.any(0),ok) and np.array_equal(w.envs.seeds,w.seeds)
        steps=np.where(ok,hits.argmax(0)+1,0)
        active=np.arange(len(hits))[:,None]<np.where(ok,steps,50)
        assert np.isfinite(actions[active]).all() and (ok.all() or len(hits)==50)
        assert len(solver.timing_history)==len(schedule)
        assert w.policy.seen==list(schedule)
        for t,hist in w.policy.inputs.items():
            live=w.policy.mask if t==21 else ((steps==0)|(steps>=t))
            np.testing.assert_array_equal(hist[live],actions[t-6:t-1,live].transpose(1,0,2))
        
        assert np.array_equal(w.policy.live,(steps==0)|(steps>20))
        print('simulation',seed,kind,schedule,ok.sum(),flush=True)
        lat=replay(w.policy,solver,steps)
        return dict(lat=lat,batch=[ms for _,ms in solver.calls]+[w.policy.probe_ms],
                    live=w.policy.live,score=w.policy.score,threshold=w.policy.threshold,refresh=w.policy.mask,ok=ok,steps=steps,commands=actions,initial=w.initial,states=np.stack(w.states),
                    identity=w.identity,plan_steps=schedule,history26=w.policy.inputs[26],sim_seed=w.seeds)
    finally:
        w.close()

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
for si,seed in enumerate(c.SEEDS):
    rows=[r for r in manifest if int(r['seed'])==seed]
    ep,start,idx=[np.array([int(r[k]) for r in rows]) for k in ['episode','start','row']]
    assert np.array_equal(ds.offsets[ep]+start,idx)
    h0=c.build_initial_history(ds,ep.tolist(),start.tolist(),5)
    identity=np.load(old/f'{seed}-1-original.npz')['identity']
    for period in (25,5):
        methods=['prediction','goal','intent','action']
        assert model.intent_mode=='goal_displacement' and not model.predict_residual
        for kind in methods[si:]+methods[:si]:
            path=out/f'{seed}-{period}-{kind}.npz'
            if path.exists():continue
            schedule=[1,21]+list(range(26,51,period))
            data=run(ds,stats,ep,start,h0,seed,schedule,model)
            assert data['identity']==identity
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**data,rows=idx)
            os.replace(tmp,path)
            print('done',seed,period,kind,'success',data['ok'].sum(),'refresh',data['refresh'].sum(),'ms',np.nansum(data['lat'])/100,flush=True)
