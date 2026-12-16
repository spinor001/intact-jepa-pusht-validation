"""Check sampling against the official HDF5 rows and recompute normalization and identity."""
from pathlib import Path
import h5py,hdf5plugin,numpy as np,csv,hashlib,json
from sklearn.preprocessing import StandardScaler
import sys;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from simulator import digest
root=Path(__file__).resolve().parent
out=root/(sys.argv[1] if len(sys.argv)>1 else 'results')
cases=list(csv.DictReader(open(out/'cases.csv')))
with h5py.File(root.parent/'data/pusht_expert_train.h5','r') as f:
    action=f['action'][:]
    scaler=StandardScaler().fit(action[~np.isnan(action).any(axis=1)])
    norm=json.loads((out/'normalization.json').read_text())
    assert np.allclose(scaler.mean_,norm['mean']) and np.allclose(scaler.scale_,norm['scale'])
    eps=f['episode_idx'][:];ts=f['step_idx'][:]
    last=np.zeros(eps.max()+1,dtype=int)
    np.maximum.at(last,eps,ts)
    eligible=np.nonzero(ts+25<=last[eps])[0]
    for seed in [0,1,42]:
        selected=np.sort(eligible[np.random.default_rng(seed).choice(len(eligible)-1,100,replace=False)])
        rows=[row for row in cases if int(row['seed'])==seed]
        assert selected.tolist()==[int(v['row']) for v in rows]
        history=np.zeros((100,5,2),np.float32)
        for i,r in enumerate(selected):
            length=min(5,int(ts[r]))
            if length:history[i,-length:]=np.nan_to_num(action[r-length:r])
        pix=f["pixels"];frames=np.stack([pix[r] for r in selected])[:,None];goal=np.stack([pix[r+25] for r in selected])[:,None]
        goals=f['state'][selected+25]
        for rh in [1,2,3,4,5]:
            d=np.load(out/f'{seed}-{rh}-original.npz')
            assert np.array_equal(d['initial'][:,-7:],goals)
            assert digest(d['initial'],frames,goal,history,d['sim_seed'])==d['identity']
        print(seed,'OK: official sample, start/goal pixels, target state, history, seeds')
