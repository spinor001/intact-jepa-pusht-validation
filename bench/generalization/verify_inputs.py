"""Independent HDF5 checks on the frozen cases, including goal frames and raw history."""
from pathlib import Path
import hashlib,csv,h5py,hdf5plugin
import numpy as np
root=Path(__file__).resolve().parent
out=root/'results'
cases=list(csv.DictReader((out/'cases.csv').open()))
old=list(csv.DictReader((root.parent/'horizon/results/cases.csv').open()))
def digest(*xs):
    h=hashlib.sha256()
    for x in xs:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()
with h5py.File(root.parent/'data/pusht_expert_train.h5') as f:
    ep=f['episode_idx'][:];t=f['step_idx'][:];state=f['state'][:];action=f['action'][:]
    seen=set(map(tuple,state[np.isin(ep,[0]+[int(v['episode']) for v in old]),:5]))
    for seed in range(101,111):
        r=[v for v in cases if int(v['seed'])==seed]
        idx=np.array([int(v['row']) for v in r])
        eq=np.testing.assert_array_equal
        eq(ep[idx],[int(v['episode']) for v in r])
        eq(t[idx],[int(v['start']) for v in r])
        eq(ep[idx+25],ep[idx]);eq(t[idx+25],t[idx]+25)
        history=np.zeros((100,5,2),np.float32)
        for i,j in enumerate(idx):
            h=min(5,int(t[j]))
            if h:history[i,-h:]=np.nan_to_num(action[j-h:j])
            segment=set(map(tuple,state[j-h:j+26,:5]))
            assert not seen.intersection(segment)
            seen.update(segment)
        if (out/f'{seed}-rh5.npz').exists():
            d=np.load(out/f'{seed}-rh5.npz')
            eq(d['initial'][:,-7:],state[idx+25])
            start,goal=[np.stack([f['pixels'][j+offset] for j in idx])[:,None] for offset in (0,25)]
            assert digest(d['initial'],start,goal,history,d['sim_seed'])==d['identity']
            print(seed,'verified')
