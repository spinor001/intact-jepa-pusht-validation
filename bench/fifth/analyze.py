from pathlib import Path
import csv,numpy as np
from scipy.stats import binomtest
here=Path(__file__).resolve().parent
ref=here.parent/'rh15/recheck-20261216-213931'
out=here/'results'
cases=list(csv.DictReader(open(out/'cases.csv')))
assert (out/'cases.csv').read_bytes()==(ref/'cases.csv').read_bytes()
def read(f):
    z=dict(np.load(f))
    d=z['states']-z['initial'][None,:,-7:]
    a=np.abs(d[:,:,4])
    e=np.stack([np.linalg.norm(d[:,:,:4],axis=2),np.rad2deg(np.minimum(a,2*np.pi-a)),np.linalg.norm(d[:,:,:2],axis=2),np.linalg.norm(d[:,:,2:4],axis=2)],axis=-1)
    hit=(e[:,:,:2]<20).all(2)
    np.testing.assert_array_equal(np.where(hit.any(0),hit.argmax(0)+1,0),z['steps'])
    np.testing.assert_array_equal(hit.any(0),z['ok'])
    z['e']=e
    return z
def write(name,rows):
    with open(out/name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
records=[];detail=[]
for s in [0,1,42]:
    a,b=[read(ref/f'{s}-{h}-original.npz') for h in (4,5)]
    meta=[r for r in cases if int(r['seed'])==s]
    zs=dict(rh4=a,rh5=b)
    for p in (25,5):
        for src,baseline in [('keep',b),('refresh',a)]:
            z=read(out/f'{s}-{p}-{src}.npz')
            zs[src+str(p)]=z
            for key in ['rows','sim_seed','initial','identity']:
                np.testing.assert_array_equal(z[key],b[key])
            for key in ['commands','states']:
                np.testing.assert_array_equal(z[key][:20],b[key][:20])
                np.testing.assert_array_equal(z[key][:25],baseline[key][:25])
                if p==25 and src=='keep':np.testing.assert_array_equal(z[key],b[key])
            live=(z['steps']==0)|(z['steps']>25)
            np.testing.assert_array_equal(z['history26'][live],z['commands'][20:25,live].transpose(1,0,2))
            assert z['plan_steps'].tolist()==[1]+([21] if src=='refresh' else [])+list(range(26,51,p))
    for i,r in enumerate(meta):
        assert int(r['row'])==a['rows'][i] and int(r['sim_seed'])==a['sim_seed'][i]
        row=dict(seed=s,row=r['row'],episode=r['episode'],start=r['start'])
        row.update({k:int(v['steps'][i]) for k,v in zs.items()})
        active=not 0<row['rh5']<=20
        row['active']=int(active)
        if active:
            row['delta21']=float(100*np.linalg.norm(a['commands'][20,i]-b['commands'][20,i]))
            assert row['delta21']>0
        else:row['delta21']=''
        records.append(row)
        if bool(row['rh4'])!=bool(row['rh5']) or any(bool(row['keep'+p])!=bool(row['refresh'+p]) for p in ['25','5']):
            for k,z in zs.items():
                for j,e in enumerate(z['e'][:row[k] or 50,i]):
                    detail.append(dict(row=r['row'],seed=s,arm=k,step=j+1,joint=e[0],angle=e[1],agent=e[2],block=e[3]))
write('paired.csv',records);write('errors.csv',detail)
focus=[r for r in records if bool(r['rh4'])!=bool(r['rh5'])]
assert len(focus)==8
write('focus.csv',focus)
print('focus',list(focus[0]))
for r in focus:print(*r.values())
summary=[]
for p in ('25','5'):
 for seed in [0,1,42,'all']:
    rows=[r for r in records if seed=='all' or seed==r['seed']]
    a,b=[np.array([r[src+p] for r in rows]) for src in ['refresh','keep']]
    x=(a>0)&(b==0);y=(b>0)&(a==0)
    pv=binomtest(int(x.sum()),int((x|y).sum())).pvalue if (x|y).any() else 1.
    def by(q,t):return int(((q>0)&(q<=t)).sum())
    line=dict(period=p,seed=seed,n=len(a),before=by(a,20),refresh25=by(a,25),keep25=by(b,25),refresh=by(a,50),keep=by(b,50),refresh_only=x.sum(),keep_only=y.sum(),both=((a>0)&(b>0)).sum(),neither=((a==0)&(b==0)).sum(),p_exact=pv)
    print(*line.values());summary.append(line)
    if seed=='all':
        print('flips',[(r['row'],r['refresh'+p],r['keep'+p]) for i,r in enumerate(rows) if (x|y)[i]])
write('summary.csv',summary)
