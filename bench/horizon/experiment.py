"""Counterfactual prefixes scored with unmodified upstream JEPA APIs."""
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

def decide(net,info,old_block,h):
    # At t=21 compute the usual 5-block refresh plan once. Only its first block is eligible.
    x={k:info[k].cuda() for k in ('pixels','goal','action')}
    fresh=net.get_action(x,horizon=5)
    n=len(fresh)
    first=torch.stack((old_block.cuda(),fresh[:,0]),1)[:,:,None]
    seq=first
    if h>1:
        doubled={k:v.repeat_interleave(2,dim=0) for k,v in x.items()}
        tail=net.get_action(doubled,horizon=h-1,prefix_actions=first.reshape(2*n,1,10))
        seq=torch.cat((first,tail.reshape(n,2,h-1,10)),dim=2)
    ctx={k:x[k][:,None].expand(-1,2,-1,-1,-1,-1) for k in ('pixels','goal')}
    cost=net.get_cost(ctx,seq)
    pick=cost[:,1]<cost[:,0]
    plan=fresh.clone()
    plan[:,0]=torch.where(pick[:,None],fresh[:,0],first[:,0,0])
    # Remaining slots are discarded at t=26 before execution.
    return plan.cpu(),cost,seq,ctx

class Capture(DirectSolver):
    def solve(self,info_dict,init_action=None):
        x={k:info_dict[k] for k in ('pixels','goal','action')}
        self.calls.append(x)
        if self.t!=21:
            res=super().solve(info_dict,init_action)
            if self.t==1:self.original=res['actions'][:,4].clone()
            return res
        self.kept=self.original[self.active]
        plan,cost,seq,ctx=decide(self.model,x,self.kept,H)
        assert torch.isfinite(cost).all()
        goal=self.model._encode_goal({'goal':ctx['goal'][:,0]})
        pred=self.model.rollout(dict(ctx),seq)['predicted_emb'][:,:,1:]
        allcost=(pred-goal[:,None,None]).square().sum(-1)
        torch.testing.assert_close(cost,allcost[:,:,-1])
        self.scores=dict(index=np.flatnonzero(self.active),seq=seq.cpu().numpy(),
                         cost=cost.cpu().numpy(),curve=allcost.cpu().numpy())
        return dict(actions=plan)

@torch.inference_mode()
def replay(solver,steps,schedule):
    lat=np.full((len(schedule),len(steps)),np.nan)
    choice=np.full(len(steps),-1)
    with sdpa_kernel_context('math'):
        for j,(t,inp) in enumerate(zip(schedule,solver.calls)):
            ix=np.flatnonzero((steps==0)|(steps>=t))
            assert len(ix)==len(inp['pixels'])
            def call(i):
                x={k:v[i:i+1] for k,v in inp.items()}
                if t==21:return decide(solver.model,x,solver.kept[i:i+1],H)
                return DirectSolver.solve(solver,x)
            for _ in range(4):call(0)
            for i,slot in enumerate(ix):
                torch.cuda.synchronize()
                start=time.perf_counter_ns()
                res=call(i)
                torch.cuda.synchronize()
                lat[j,slot]=(time.perf_counter_ns()-start)*1e-6
                if t==21:choice[slot]=int(res[1][0,1]<res[1][0,0])
    return lat,choice

class Scheduled(StatefulActionHistoryPolicy):
    """Expire the cached plan at exogenous decision times only."""
    def __init__(self,policy,history,schedule):
        super().__init__(policy,history)
        self.schedule=schedule
        self.t=0
        self.inputs={}
        self.seen=[]
        self.policy.solver.calls=[]
    def get_action(self,info_dict,**kwargs):
        self.t+=1
        if self.t in self.schedule:
            for queue in self.policy._action_buffer:
                queue.clear()
        self.policy.solver.t=self.t
        self.policy.solver.active=~np.asarray(info_dict['terminated'],dtype=bool).reshape(-1)
        before=len(self.policy.solver.calls)
        a=super().get_action(info_dict,**kwargs)
        if len(self.policy.solver.calls)>before:
            self.seen.append(self.t)
            if self.t>1:self.inputs[self.t]=self.history.copy()
        return a

def run(ds,stats,ep,start,history,seed,schedule,model):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    w=LoggedWorld(env_name='swm/PushT-v1',num_envs=len(ep),max_episode_steps=100,image_shape=(224,224))
    w.seeds=[seed*1000+i for i in range(len(ep))]
    plan=swm.PlanConfig(horizon=5,receding_horizon=5,action_block=5)
    transform=T.Compose([T.ToImage(),T.ToDtype(torch.float32,scale=True),
        T.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225]),T.Resize(size=224)])
    solver=Capture(model=model,batch_size=1,num_samples=1,var_scale=0.,n_steps=0,topk=1,device='cuda',seed=seed)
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
        assert len(solver.calls)==len(schedule)
        assert w.policy.seen==list(schedule)
        for t,hist in w.policy.inputs.items():
            live=(steps==0)|(steps>=t)
            np.testing.assert_array_equal(hist[live],actions[t-6:t-1,live].transpose(1,0,2))
        
        lat,choice=replay(solver,steps,schedule)
        return dict(lat=lat,single_choice=choice,**solver.scores,ok=ok,steps=steps,commands=actions,initial=w.initial,states=np.stack(w.states),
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
    assert model.intent_mode=='goal_displacement'
    for period in (25,5):
        for H in [[1,3,5,2,4],[4,2,1,5,3],[5,4,3,2,1]][si]:
            path=out/f'{seed}-{period}-{H}.npz'
            if path.exists():continue
            schedule=[1,21]+list(range(26,51,period))
            data=run(ds,stats,ep,start,h0,seed,schedule,model)
            assert data['identity']==identity
            ref=np.load(HERE.parent/f'branch_value/results/{seed}-refresh.npz')
            eq=np.testing.assert_array_equal
            for key in ['initial','sim_seed','identity','index']:eq(data[key],ref[key])
            for key in ['commands','states']:eq(data[key][:20],ref[key][:20])
            eq(idx,ref['rows'])
            eq(data['seq'][:,:,0],ref['block'])
            np.testing.assert_allclose(data['curve'][:,:,0],ref['cost'],rtol=1e-5,atol=1e-4)
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**data,rows=idx)
            os.replace(tmp,path)
            print(time.strftime('%T'),'DONE',seed,period,H,'success',data['ok'].sum(),'ms',round(np.nansum(data['lat'])/100,2),flush=True)
