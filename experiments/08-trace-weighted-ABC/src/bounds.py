"""Upper bound on any feedback coefficient at the observed primary concurrency.
This is a necessary-condition check only for the cost table and policy in sim.py.
"""
import csv,gzip,json,math
from collections import defaultdict
from share import D,Z,save
R=Z/'results'
def bound():
    timing=json.loads((R/'timing.json').read_text())
    result=[]
    for model in ('gpt2_small','llama2_7b'):
        byshape=defaultdict(list)
        for side in ('code','conv'):
            with gzip.open(R/'requests'/f'primary-{model}-{side}.csv.gz','rt',newline='') as f:
                for x in csv.DictReader(f):
                    if int(x['on_pim'])+int(x['switched']):
                        byshape[int(x['b']),int(x['c'])].append(x)
        for (b,c),items in sorted(byshape.items()):
            data=timing[f'{model}-{b}-{c}-1024']
            p=data['forecast'];u=data['score']
            assert p>0 and u>0
            threshold=1+u/p
            longest=max(int(s['steps']) for s in items)
            peak=max(int(s['peak']) for s in items)
            # An atomic packet with p peers can only wait p times its native cost.
            # A sample ending at the final step cannot influence the earlier decisions.
            upper=max([1.]+[(data['before_return']+data['mirror']+ret*(1+peak)+red)/p
                    for _,_,_,ret,red in data['terms'][:longest-1]])
            limited=bool(upper<threshold)
            if limited:assert all(int(v['switched'])==0 for v in items)
            result.append(dict(model=model,b=b,c=c,support=len(items),max_steps=longest,
                   highest_peer_count=peak,observed_reroutes=sum(int(x['switched'])>0 for x in items),
                   prior_ticks=p,incentive_ticks=u,switch_eta=threshold,eta_upper_bound=upper,
                   precludes_switch=limited))
    return result
if __name__=='__main__':
    rows=bound();save('switch-bound.csv',rows)
    for v in rows:
        print(v['model'],v['b'],v['c'],v['support'],v['highest_peer_count'],v['eta_upper_bound'],v['switch_eta'],v['precludes_switch'])
