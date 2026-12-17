"""Adaptive fifth block using the fourth forecast from the original solver."""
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

class Scheduled(StatefulActionHistoryPolicy):
    """Expire the cached plan at exogenous decision times only."""
    def __init__(self,policy,history,schedule):
        super().__init__(policy,history)
        self.schedule=schedule
        self.t=0
        self.inputs={}
        self.seen=[]
    def get_action(self,info_dict,**kwargs):
        self.t+=1
        net=self.policy.solver.model
        if self.t==1:
            assert not net.predict_residual
            self.pred=[]
            def capture(layer,inputs,y):
                self.pred.append(y.reshape(len(self.history),-1,y.shape[-1])[:,-1].clone())
            hook=net.pred_proj.register_forward_hook(capture)
        if self.t==21:
            self.live=~np.asarray(info_dict['terminated'],dtype=bool).reshape(-1)
            pixels=self.policy._prepare_info({'pixels':info_dict['pixels']})['pixels']
            self.actual=net.encode({'pixels':pixels.cuda()})['emb'][:,-1]
            self.score=(self.pred[3]-self.actual).norm(dim=-1).cpu().numpy()
            self.threshold=np.median(self.score[self.live])
            self.mask=self.live & (self.score>self.threshold)
            for i in np.flatnonzero(self.mask):
                self.policy._action_buffer[i].clear()
        elif self.t in self.schedule:
            for queue in self.policy._action_buffer:
                queue.clear()
        before=len(self.policy.solver.timing_history)
        a=super().get_action(info_dict,**kwargs)
        if self.t==1:
            hook.remove()
            assert len(self.pred)==5
        if len(self.policy.solver.timing_history)>before:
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
    solver=DirectSolver(model=model,batch_size=1,num_samples=1,var_scale=0.,n_steps=0,topk=1,device='cuda',seed=seed)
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
            live=(steps==0)|(steps>=t)
            np.testing.assert_array_equal(hist[live],actions[t-6:t-1,live].transpose(1,0,2))
        
        assert np.array_equal(w.policy.live,(steps==0)|(steps>20))
        return dict(pred=w.policy.pred[3].cpu().numpy(),actual=w.policy.actual.cpu().numpy(),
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
        schedule=[1,21]+list(range(26,51,period))
        data=run(ds,stats,ep,start,h0,seed,schedule,model)
        assert data['identity']==identity
        np.savez_compressed(out/f'{seed}-{period}.npz',**data,rows=idx)
        print(seed,period,'active',data['live'].sum(),'threshold',data['threshold'],'refresh',data['refresh'].sum(),'success',data['ok'].sum(),flush=True)
