from pathlib import Path
import numpy as np,csv,h5py,hdf5plugin,io,hashlib
root=Path(__file__).resolve().parent
old=list(csv.DictReader(open(root.parent/'horizon/results/cases.csv')))
exclude={int(r['episode']) for r in old}
exclude.add(0) # demo
with h5py.File(root.parent/'data/pusht_expert_train.h5') as f:
    ep=f['episode_idx'][:];t=f['step_idx'][:]
    ids,offset,length=np.unique(ep,return_index=True,return_counts=True)
    ok=(length>=26)&~np.isin(ids,list(exclude))
    rng=np.random.default_rng(20261217)
    states=f['state'][:]
    seen=set(map(tuple,states[np.isin(ep,list(exclude)),:5]))
    # Reject any shared observed pose over the entire history-to-goal segment.
    selected=[];start=[];rejected=0
    for i in rng.permutation(np.flatnonzero(ok)):
        a=rng.integers(0,length[i]-25)
        segment=set(map(tuple,states[offset[i]+max(a-5,0):offset[i]+a+26,:5]))
        if not seen.isdisjoint(segment):
            rejected+=1
            continue
        seen.update(segment)
        selected.append(i);start.append(a)
        if len(selected)==1000:break
    print('duplicate-pose windows rejected',rejected)
    start=np.array(start)
    idx=offset[selected]+start
    eq=np.testing.assert_array_equal
    eq(ep[idx+25],ids[selected]);eq(t[idx+25],start+25)
    eq(ep[idx],ids[selected]);eq(t[idx],start)
    assert not set(ep[idx])&exclude and len(set(ep[idx]))==1000
    states=f['state'][:]
    assert len(np.unique(states[idx,:5],axis=0))==1000
    old_idx=[int(x['row']) for x in old]
    assert not set(map(tuple,states[idx,:5])) & set(map(tuple,states[old_idx,:5]))
    text=io.StringIO()
    w=csv.writer(text,lineterminator='\n');w.writerow(['seed','slot','sim_seed','row','episode','start','goal'])
    for batch in range(10):
        seed=101+batch
        for i,r in enumerate(sorted(idx[batch*100:(batch+1)*100])):
            w.writerow([seed,i,seed*1000+i,r,ep[r],t[r],t[r]+25])
    path=root/'results/cases.csv'
    if path.exists():assert path.read_text()==text.getvalue()
    else:path.write_text(text.getvalue())
    print(ok.sum(),'eligible;',len(set(ep[idx])),'unique; sha256',hashlib.sha256(path.read_bytes()).hexdigest())
