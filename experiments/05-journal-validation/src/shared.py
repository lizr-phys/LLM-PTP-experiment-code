"""Use only verified run directories; each report has a list of evidence hashes."""
import csv, hashlib, json, os, math, statistics, sys, platform
from pathlib import Path
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
U=HERE.parent
T=Path(os.environ.get('PAISE_TOP',U.parents[1]))
O=T/'results/reproduction-active-output-20261117'
R=T/'results/ablation-reviewer-atu-only-20261119/v2/runtime'
C=R/'results/controlled-platform-20261126.Sn2p8A'
H=R/'results/system-horizontal-hbm2-20261201.yKiMFG'
F=T/'results/ablation-scenarios-20261118'
V=T/'results/r2c2-stability-scale-v3-20261030'
G=T/'results/scheduling-native-20261123-7pudSb'
D=U/'analysis'
HZ=1200000000000
US=HZ//1000000
MS=HZ//1000
sources={}
def sha(p):
    with Path(p).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
def src(p):
    p=Path(p)
    if p not in sources:sources[p]=sha(p)
    return p
def read(p):return json.loads(src(p).read_text())
def table(p):
    with src(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def dump(name,v):
    (D/name).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def write(name,rows):
    assert rows
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f, list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def receipt(name):
    dump(name+'-evidence.json',dict(inputs={str(k.relative_to(T) if k.is_relative_to(T) else k):v for k,v in sources.items()},
        python=platform.python_version(),tick_hz=HZ,sources={p.name:sha(p) for p in sorted(HERE.glob('*.py')) if p.name in ('shared.py',Path(sys.argv[0]).name)}))
def complete(p):
    assert read(p/'execution.json')['exit_code']==0,p
    return read(p/'result.json')
def pct(a,b):return (a-b)*100/a
def quantile(a,q):
    return sorted(a)[max(0,math.ceil(q*len(a))-1)]
def groups(rows,*keys):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k] for k in keys)].append(r)
    return out
def events(p):
    out=defaultdict(Counter)
    for q in table(p/'operators.csv'):
        if q['phase']=='decode':
            out[int(q['token']),int(q['layer'])][q['name']]+=int(q['duration_ticks'])
    return out
def pathcost(v,op):
    prefix=('as.','kv.k.') if op=='AS' else ('av.','kv.v.')
    return sum(t for key,t in v.items() if key.startswith(prefix) and not key.endswith(('.placement','.feedback')))
