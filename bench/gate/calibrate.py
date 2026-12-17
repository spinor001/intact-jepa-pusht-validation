from pathlib import Path
import csv,numpy as np,json
root=Path(__file__).resolve().parent
src=root.parent/'branch_value/results/paired.csv'
old=list(csv.DictReader(src.open()))
new=list(csv.DictReader((root.parent/'generalization/results/cases.csv').open()))
assert len(old)==300 and len(new)==1000 and set(r['row'] for r in old).isdisjoint(r['row'] for r in new)
x=[float(r['keep_cost']) for r in old if r['active']=='1']
assert len(x)==213
d={'q'+str(q):float(np.percentile(x,q)) for q in [25,50,75]}
p=root/'thresholds.json'
if p.exists():assert json.loads(p.read_text())==d
else:p.write_text(json.dumps(d,indent=2))
print(d)
