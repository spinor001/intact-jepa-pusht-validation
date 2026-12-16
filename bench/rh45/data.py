from pathlib import Path
import numpy as np,csv
base=Path(__file__).resolve().parent
src=base.parent/'rh15/recheck-20261216-213931'
cases=list(csv.DictReader(open(src/'cases.csv')))
pairs=[]
for seed in [0,1,42]:
 a,b=[dict(np.load(src/f'{seed}-{h}-original.npz')) for h in [4,5]]
 assert np.array_equal(a['initial'],b['initial']) and np.array_equal(a['rows'],b['rows'])
 for i in np.flatnonzero(a['ok']!=b['ok']):
    row=int(a['rows'][i]); p=[]
    for z in [a,b]:
        n=int(z['steps'][i]) or 50
        st=np.vstack([z['initial'][i,:7],z['states'][:n,i]])
        goal=z['initial'][i,-7:]
        d=st-goal
        ang=np.abs(np.rad2deg(d[:,4]));ang=np.minimum(ang,360-ang)
        err=np.stack([np.linalg.norm(d[:,:4],axis=1),ang,np.linalg.norm(d[:,:2],axis=1),np.linalg.norm(d[:,2:4],axis=1)],1)
        cmd=z['commands'][:n,i]
        hits=np.where((err[1:,:2]<20).all(1))[0]+1
        assert (hits[0] if len(hits) else 0)==z['steps'][i]
        p.append((st,cmd,goal,err,bool(z['ok'][i])))
    assert np.array_equal(p[0][0][:21],p[1][0][:21]) and np.array_equal(p[0][1][:20],p[1][1][:20])
    pairs.append((row,seed,p))
assert len(pairs)==8
