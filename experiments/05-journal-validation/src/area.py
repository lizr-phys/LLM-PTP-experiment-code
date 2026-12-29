"""CACTI standalone tiled RAM proxy. No wiring/arbiter outside the tile."""
from shared import *
import re,subprocess,resource
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
binary=src(U/'build/area/cacti')
base=src(U/'build/area/cache.cfg').read_text()
target=U/'results/area';target.mkdir(exist_ok=True)
def run(ports):
    tag=f'tile-32KiB-p{ports}'
    cfg=target/(tag+'.cfg')
    settings={'size (bytes)':'32768','block size (bytes)':'32','associativity':'1','read-write port':str(ports),'technology (u)':'0.032',
      'cache type':'"ram"','output/input bus width':'256','Add ECC':'- "false"','Print input parameters':'- "true"'}
    s=base
    for key,v in settings.items():
        s,n=re.subn('^-'+re.escape(key)+r'\s.*$','-'+key+' '+v,s,flags=re.M)
        assert n==1,(key,n)
    cfg.write_text(s)
    p=subprocess.run([binary,'-infile',cfg.name],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=target,timeout=480)
    out=target/(tag+'.txt');out.write_bytes(p.stdout)
    (target/(tag+'.exit')).write_text(str(p.returncode)+'\n')
    assert p.returncode==0
    s=p.stdout.decode()
    def value(label):
        x=re.search(re.escape(label)+r'\s*([\d\.\-eE+]+)',s)
        assert x,label
        f=float(x[1]);assert math.isfinite(f) and f>0
        return f
    area=value('Data array: Area (mm2):')
    latency=value('Access time (ns):');cycle=value('Cycle time (ns):')
    return dict(node_nm=32,tile_KiB=32,word_bits=256,read_write_ports=ports,tile_area_mm2=area,
        access_ns=latency,cycle_ns=cycle,min_access_cycles_at_1p2GHz=math.ceil(latency*1.2),
        min_issue_cycles_at_1p2GHz=math.ceil(cycle*1.2),dual_288KiB_tables_area_mm2_excl_routing=18*area)
rows=[]
for n in (1,2,4):
    row=run(n)
    print(row,flush=True);rows.append(row)
write('A-cacti.csv',rows);receipt('area')
