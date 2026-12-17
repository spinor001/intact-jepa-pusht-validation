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

refdir=HERE.parent/'generalization/results'
thresholds=json.loads((HERE/'thresholds.json').read_text())
METHODS=list(thresholds)

def cached_goal(net,fn):
    values=[]
    def capture(mod,inputs,y):
        values.append(y)
    hook=net.projector.register_forward_hook(capture)
    try: result=fn()
    finally: hook.remove()
    assert len(values)==2
    return result,values[1]

def risk(net,info,block,goal):
    obs=net.encode({'pixels':info['pixels'].cuda()})['emb']
    assert obs.shape[1]==1 and not net.predict_residual
    pred=net.predict(obs,net.action_encoder(block.cuda()[:,None]))[:,-1]
    return (pred-goal).square().sum(-1).cpu().numpy()

def decide(net,info,old_block,method):
    h=int(method[-1])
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
    goal=net._encode_goal({'goal':x['goal']})
    pred=net.rollout(dict(ctx),seq)['predicted_emb'][:,:,1:]
    curve=(pred-goal[:,None,None]).square().sum(-1)
    if method=='min3':cost=curve.amin(-1)
    elif method.startswith('terminal'):cost=curve[:,:,-1]
    elif method.startswith('mean'):cost=curve[:,:,-2:].mean(-1)
    else:raise ValueError(method)
    pick=cost[:,1]<cost[:,0]
    plan=fresh.clone()
    plan[:,0]=torch.where(pick[:,None],fresh[:,0],first[:,0,0])
    # Remaining slots are discarded at t=26 before execution.
    return plan.cpu(),cost,seq,curve

class Capture(DirectSolver):
    def solve(self,info_dict,init_action=None):
        x={k:info_dict[k] for k in ('pixels','goal','action')}
        self.calls.append(x)
        if self.t==1:
            res,self.goal=cached_goal(self.model,lambda:DirectSolver.solve(self,info_dict,init_action))
            self.original=res['actions'][:,4].clone()
            return res
        if self.t!=21:return super().solve(info_dict,init_action)
        idx=np.flatnonzero(self.active)
        block=self.original[idx]
        score=risk(self.model,x,block,self.goal[idx])
        assert np.isfinite(score).all()
        run=np.flatnonzero(score>thresholds[method])
        # Only the first block can be used before the mandatory step-26 replan.
        plan=block[:,None].expand(-1,5,-1).clone()
        costs=np.full((len(idx),2),np.nan)
        if len(run):
            selected,cost,seq,curve=decide(self.model,{k:v[run] for k,v in x.items()},block[run],'terminal5')
            torch.testing.assert_close(curve[:,0,0],torch.as_tensor(score[run],device='cuda'),rtol=1e-4,atol=1e-4)
            costs[run]=cost.cpu().numpy()
            plan[run]=selected
        self.scores=dict(index=idx,risk=score,trigger=idx[run],cost=costs)
        return dict(actions=plan)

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
        
        # Store exact CPU model inputs for a subsequent isolated single-GPU timing run.
        cache={}
        hashes=[]
        for t,info in zip(schedule,solver.calls):
            hashes.append(c.digest(*(info[key].numpy() for key in ('pixels','goal','action'))))
            if t==26:
                cache[t]=info
        tmp=HERE/'inputs'/f'{seed}-{method}.tmp'
        torch.save(cache,tmp)
        os.replace(tmp,tmp.with_suffix('.pt'))
        return dict(original=solver.original.numpy(),hashes=hashes,
                    **getattr(solver,'scores',{}),ok=ok,steps=steps,commands=actions,initial=w.initial,states=np.stack(w.states),
                    identity=w.identity,plan_steps=schedule,history26=w.policy.inputs[26],sim_seed=w.seeds)
    finally:
        w.close()

if __name__!="__main__": pass
else:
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

    manifest=list(csv.DictReader((out/'cases.csv').open()))
    assert len(manifest)==1000
    worker,workers=map(int,sys.argv[1:3])
    for si,seed in enumerate(range(101,111)):
        rows=[r for r in manifest if int(r['seed'])==seed]
        ep,start,idx=[np.array([int(r[k]) for r in rows]) for k in ['episode','start','row']]
        assert np.array_equal(ds.offsets[ep]+start,idx)
        h0=c.build_initial_history(ds,ep.tolist(),start.tolist(),5)
        for mi,method in enumerate(METHODS):
            if (si*len(METHODS)+mi)%workers!=worker:continue
            path=out/f'{seed}-{method}.npz'
            if path.exists():continue
            schedule=[1,21,26]
            data=run(ds,stats,ep,start,h0,seed,schedule,model)
            with np.load(refdir/f'{seed}-terminal5.npz') as ref:
                for k in ['index','original','initial','identity','sim_seed']:np.testing.assert_array_equal(data[k],ref[k])
                np.testing.assert_array_equal(data['hashes'][:2],ref['hashes'][:2])
                np.testing.assert_allclose(data['risk'],ref['curve'][:,0,0],rtol=1e-4,atol=1e-4)
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**data,rows=idx)
            os.replace(tmp,path)
            print(time.strftime('%T'),'DONE',seed,method,'success',data['ok'].sum(),flush=True)
