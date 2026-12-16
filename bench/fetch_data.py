"""Resume exact HF ranges, verify the published LFS SHA-256, stream into zstd."""
import concurrent.futures as cf, subprocess as sp, hashlib, os, time
from pathlib import Path
os.chdir(Path(__file__).parent)
url='https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst'
sha='7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318'
size=64*1024**2
total=13136247974
folder=Path('data/parts')
folder.mkdir(parents=True,exist_ok=True)
def get(i):
    p=folder/f'{i:04}'
    end=min(total,(i+1)*size)
    width=end-i*size
    if p.exists() and p.stat().st_size==width:return p
    tmp=p.with_suffix('.tmp')
    if not tmp.exists() and p.with_suffix('.aux').exists():os.replace(p.with_suffix('.aux'),tmp)
    for k in range(30):
        length=tmp.stat().st_size if tmp.exists() else 0
        assert length<=width
        if length==width:break
        with tmp.open('ab') as out:
            r=sp.run(['curl','-fsSL','--connect-timeout','15','--max-time','85','--speed-limit','180000','--speed-time','16',
                      '--range',f'{i*size+length}-{end-1}',url],stdout=out,stderr=sp.PIPE)
        if r.returncode and tmp.stat().st_size==length:time.sleep(min(k+1,10))
    assert tmp.stat().st_size==width, i
    os.replace(tmp,p)
    print(time.strftime('%T'),p,flush=True)
    return p
if __name__=='__main__':
    with cf.ThreadPoolExecutor(12) as pool:
        paths=list(pool.map(get,range((total+size-1)//size)))
    h=hashlib.sha256()
    for p in paths:h.update(p.read_bytes())
    print(h.hexdigest(),flush=True)
    if h.hexdigest()!=sha:raise ValueError('compressed SHA-256 mismatch')
    with open('data/pusht_expert_train.h5.tmp','wb') as f:
        with sp.Popen(['zstd','-dc'],stdin=sp.PIPE,stdout=f) as proc:
            for p in paths:proc.stdin.write(p.read_bytes())
            proc.stdin.close()
            if proc.wait()!=0:raise RuntimeError("zstd")
    os.replace('data/pusht_expert_train.h5.tmp','data/pusht_expert_train.h5')
    print(time.strftime('%T'),'READY',flush=True)
