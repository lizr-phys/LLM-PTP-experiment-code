"""Install already qualified GPU/PIM placements as immutable token-indexed tables."""
import hashlib
import json
from pathlib import Path

from admission import NAMES


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate(executor, context, steps, source, destination):
    menus=[]
    tokens=[]
    for j in range(steps):
        executor.next_token(j,context)
        decision=tuple(tuple(executor.plan[layer][name] for name in NAMES.values())
                       for layer in range(executor.spec.layers))
        if decision not in menus:
            menus.append(decision)
        tokens.append(menus.index(decision))
    data=dict(model=executor.spec.name,batch=executor.batch,context=context,
              steps=steps,capacity=executor.capacity,source_sha256=fingerprint(source),
              menus=menus,tokens=tokens)
    with Path(destination).open("x") as output:
        json.dump(data,output,indent=2)
        output.write("\n")


def prepare(executor, context, steps, source, filename):
    """Check that a cached timing menu can be used without changing the workload."""
    data=json.loads(filename.read_text())
    validity=(executor.spec.name,executor.batch,context,steps,executor.capacity,
              fingerprint(source))
    keys=("model","batch","context","steps","capacity","source_sha256")
    if tuple(data[key] for key in keys)!=validity:
        raise ValueError("Prepared placements do not match the capacity and calibration")
    if len(data["tokens"])!=steps:
        raise ValueError("Prepared placements miss output tasks")
    names=tuple(NAMES.values())
    routes=[]
    for menu in data["menus"]:
        if len(menu)!=executor.spec.layers:
            raise ValueError("Prepared plan does not span all layers")
        table={}
        for layer,state in enumerate(menu):
            table[layer]=dict(zip(names,state,strict=True))
            for name,route in table[layer].items():
                if route not in ("pim","gpu") or (route=="pim" and not executor.resident[layer][name]):
                    raise ValueError("Prepared PIM path is unavailable")
        routes.append(table)
    try:
        if min(data["tokens"])<0:
            raise ValueError("Negative token route index")
        return tuple(routes[index] for index in data["tokens"])
    except IndexError as error:
        raise ValueError("Prepared token refers to a missing path") from error
