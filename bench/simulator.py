"""INTACT Direct benchmark using SWM 0.1.0 World.evaluate on PushT-v1."""
from pathlib import Path
import argparse, hashlib, os, sys, time, json, random, csv
BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
import numpy as np
import torch, cv2
import stable_worldmodel as swm
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import v2 as T
from pusht_model import build, jepa
from history_policy import build_initial_history, BlockStandardScaler, StatefulActionHistoryPolicy
from direct_solver import DirectSolver
from sdpa_policy import sdpa_kernel_context
from omegaconf import OmegaConf
from loguru import logger
logger.remove()
cfg=OmegaConf.load(BASE.parent/'INTACT-JEPA/config/eval/pusht.yaml')
CALLS=OmegaConf.to_container(cfg.eval.callables,resolve=True)
SEEDS=(0,1,42)
def digest(*arr):
    h=hashlib.sha256()
    for v in arr:h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()

class LoggedWorld(swm.World):
    def reset(self,seed=None,options=None):
        super().reset(seed=self.seeds,options=options)
        self.commands=[]
        self.hits=[]
        self.states=[]
    def _get_actions(self):
        if not self.commands:
            sims=[e.unwrapped for e in self.envs.envs]
            self.initial=np.array([np.r_[s._get_obs(),s.block.velocity.x,s.block.velocity.y,s.block.angular_velocity,s.goal_state] for s in sims])
            self.identity=digest(self.initial,self.infos['pixels'],self.infos['goal'],self.policy.history,self.envs.seeds)
        a=super()._get_actions()
        self.commands.append(a.copy())
        return a
    def _run(self,*args,on_step=None,**kwargs):
        def trace(world):
            self.hits.append(world.terminateds.copy())
            self.states.append(np.stack([e.unwrapped._get_obs() for e in world.envs.envs]))
            on_step(world)
        return super()._run(*args,on_step=trace,**kwargs)

def run(ds,stats,ep,start,history,seed,rh,model):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    w=LoggedWorld(env_name='swm/PushT-v1',num_envs=len(ep),max_episode_steps=100,image_shape=(224,224))
    w.seeds=[seed*1000+i for i in range(len(ep))]
    plan=swm.PlanConfig(horizon=5,receding_horizon=rh,action_block=5)
    transform=T.Compose([T.ToImage(),T.ToDtype(torch.float32,scale=True),
        T.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225]),T.Resize(size=224)])
    solver=DirectSolver(model=model,batch_size=1,num_samples=1,var_scale=0.,n_steps=0,topk=1,device='cuda',seed=seed)
    policy=swm.policy.WorldModelPolicy(solver=solver,config=plan,process=dict(stats),
        transform={'pixels':transform,'goal':transform})
    w.set_policy(StatefulActionHistoryPolicy(policy,history))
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
        assert len(solver.timing_history)==(len(hits)+rh*5-1)//(rh*5)
        return dict(ok=ok,steps=steps,commands=actions,initial=w.initial,states=np.stack(w.states),
                    identity=w.identity,solver_calls=len(solver.timing_history),sim_seed=w.seeds)
    finally:
        w.close()

