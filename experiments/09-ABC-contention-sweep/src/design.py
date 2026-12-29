"""Fixed workload, layout and placement. The only treatment is return-lane fan-out."""
import csv,hashlib,json,itertools
from pathlib import Path
Z=Path(__file__).resolve().parents[1]
T=Z.parents[1];D=Z/'analysis';R=Z/'results';K=Z/'checks'
Q=Z.parent/'abc-joint-20261215'; E=Z.parent/'trace-abc-20261215'
MS=1200000000
ARMS=('000','100','110','101','111')
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,obj):
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2);f.write('\n')
def save(name,rows):
    assert rows
    with (D/(name+'.csv')).open('x',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
def shard(n):
    assert 0<=n<=16
    if not n:return []
    units,r=divmod(8*2**30//32,n)
    size=[(units+(i<r))*32 for i in range(n)]
    assert sum(size)==8*2**30 and all(i%32==0 for i in size)
    assert len(set(service(t) for t in size))==1
    return size
def service(i):return (i*3+1279)//1280*1000
def name(n,code):return f'p{n:02d}-ABC{code}'
def folder(n,code):
    if n in (0,16):return (E if not n else Q)/'results'/('ABC'+code)
    return R/name(n,code)
def reduction(off,on):return (off-on)*100/off
