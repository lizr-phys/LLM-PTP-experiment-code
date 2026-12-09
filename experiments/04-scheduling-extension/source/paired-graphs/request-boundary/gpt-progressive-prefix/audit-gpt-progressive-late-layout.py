"""Qualify a late frozen-KV placement while a prior layer remains resident."""
from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
from runpy import run_path

import numpy as np

HERE = Path(__file__).resolve().parent
GPT = run_path(str(HERE / "run-gpt-long-request.py"))
BASE = GPT["BASE"]
FROZEN = BASE["prefix"]
NAMES = BASE["NAMES"]
Backend = BASE["StudyBackend"] if "StudyBackend" in BASE else FROZEN.StudyBackend
Statistics = BASE["Statistics"]


class ProgressivePrefix(FROZEN.FrozenKVExecutor):
    def __init__(self, *args, profiles, **kwargs):
        super().__init__(*args, **kwargs)
        self.capacity = {name: p.capacity for name, p in zip(NAMES.values(), profiles, strict=True)}
        self.resident = {layer: dict.fromkeys(NAMES.values(), False) for layer in range(self.spec.layers)}
        self.active_layers = 0

    def install_next(self, cache, count):
        """Copy only the original immutable prefix, even after decode advanced."""
        end = self.active_layers+count
        length = self.prefix_tokens
        if not 0 < count or end > self.spec.layers or cache.length < length:
            raise ValueError("Invalid late layout request")
        if any(p < length for p in self.capacity.values()):
            raise ValueError("Frozen prefix cannot fit")
        self.set_phase("initialization")
        start = self.backend.now()
        first = len(self.stats.events)
        items = self.batch*self.spec.heads
        d = self.spec.head_dim
        for layer in range(self.active_layers,end):
            layouts = {}
            for op, name in NAMES.items():
                cap = self.capacity[name]
                layout = FROZEN.layout_for(op,self.spec,self.hw,self.batch,cap)
                if op == "AS":
                    dense = np.zeros((items,cap,d),dtype=np.float16)
                    dense[:,:length] = cache.k[layer,...,:length,:].reshape(items,length,d)
                else:
                    dense = np.zeros((items,d,cap),dtype=np.float16)
                    dense[:,:,:length] = cache.v[layer,...,:length,:].reshape(items,length,d).transpose(0,2,1)
                layout.pack(dense)
                cost = self.hw.dla(items*length*d*2, layout.image.size, layout.physical_bytes)
                self.stats.gpu(name+".pack", "dla", layer, cost)
                self.io_event(name+".load", "transfer", layer,
                              lambda: self.backend.load(f"{layer}.{name}",layout),kind="load")
                self.stats.gpu(name+".map", "atu_setup", layer, self.atu.install_cost([layout]))
                layouts[layer,name] = layout
            self.layouts.update(layouts)
            self.resident[layer] = dict.fromkeys(NAMES.values(), True)
        self.active_layers = end
        return BASE["core"]["check_timeline"](self.stats.events[first:],start,self.backend.now())


def main(out):
    spec = replace(BASE["SPECS"]["gpt2_small"],layers=2)
    B,C = GPT["BATCH"],GPT["CONTEXT"]
    cap = C+GPT["STEPS"]-1
    configuration = GPT["read"](FROZEN.full.BASELINE)
    hw = BASE["Hardware"](BASE["HARDWARE"])
    cache = BASE["KVCache"](spec,B,cap)
    rng = np.random.default_rng(94313)
    for a in (cache.k,cache.v):
        a[...] = (rng.standard_normal(a.shape,dtype=np.float32)*.125).astype(np.float16)
    prefix = C-1
    cache.length = prefix
    ATU = configuration["atu_parameters"]
    priors = BASE["read_profiles"](BASE["KNOWN"]/"native-gpt")[(spec.name,B,C)][512]
    profiles = tuple(priors[op] for op in NAMES)
    if sum(p.rows for p in profiles)*spec.layers > hw.pim["data_rows"]:
        raise ValueError("Late validator exceeded the physical resident rows")
    runtime = HERE/"fast-host-build/libpaise_study.so"
    backend = Backend(hw,BASE["ROOT"],runtime)
    stats = Statistics(backend)
    exe = ProgressivePrefix(spec,hw,backend,stats,"paise",B,prefix,"as_av",cap,
                            frontend="atu_forward",output_path="active",atu_parameters=ATU,
                            verify_pim=True,profiles=profiles,prefix_tokens=prefix,read_only=NAMES.values())
    key = FROZEN.full.digest(cache.k[...,:prefix,:],cache.v[...,:prefix,:])
    steps = []
    install = []
    try:
        install.append(dict(step=1, phases=exe.install_next(cache,1)))
        first_layouts = {name:exe.layouts[0,name] for name in NAMES.values()}
        for t,layer in ((0,0),(6,1),(6,0)):
            live = C+t
            cache.length = live-1
            if t == 6 and layer == 1:
                install.append(dict(step=t+1, phases=exe.install_next(cache,1)))
                if any(exe.layouts[0,name] is not lay for name,lay in first_layouts.items()):
                    raise ValueError("Late admission replaced a live layer")
            stats.events.clear()
            exe.next_token(t,C)
            published = exe.plan[layer]
            if t == 0 and set(exe.plan[1].values()) != {"gpu"}:
                raise ValueError("Uninstalled layer was used")
            if set(published.values()) != {"pim"}:
                raise ValueError("The checked layer is not active")
            dims = (B,spec.heads,1,spec.head_dim)
            q = (rng.standard_normal(dims,dtype=np.float32)*.125).astype(np.float16)
            k = cache.k[layer,...,:live,:]
            v = cache.v[layer,...,:live,:]
            k_new, v_new = k[..., -1:, :], v[..., -1:, :]
            begin = backend.now()
            before = exe.pim_reference_checks
            exe.kv_update(layer,k_new,v_new,live-1,cache)
            score = exe.scores(layer,k,q)
            prob = FROZEN.softmax((score.astype(np.float32)/np.sqrt(spec.head_dim)).astype(np.float16),
                                  np.ones((1,1,1,live),bool))
            value = exe.values(layer,v,prob)
            if (exe.pim_reference_checks-before != 2 or not np.isfinite(value).all()
                    or any(row["name"].startswith(("kv.k.","kv.v.")) for row in stats.events)):
                raise ValueError("Late prefix did not satisfy the unchanged numerical and mirror contract")
            steps.append(dict(step=t+1, layer=layer, context=live, native_checks=2,
                              phases=BASE["core"]["check_timeline"](stats.events,begin,backend.now())))
        if FROZEN.full.digest(cache.k[...,:prefix,:],cache.v[...,:prefix,:]) != key:
            raise ValueError("Installation changed a frozen canonical prefix")
    finally:
        backend.close()
    for row in install:
        row["install_ticks"] = sum(row["phases"].values())
    result = dict(status="passed",scope="Two real native layers using earlier and later frozen-prefix installation",
                  seed=94313,batch=B,initial_context=C,active_layers=2,steps=steps,
                  installs=install,native_queries=sum(r["native_checks"] for r in steps),
                  tick_hz=hw.tick_hz,backend_sha256=GPT["digest"](runtime),
                  source_sha256=GPT["digest"](Path(__file__)),
                  canonical_immutable_prefix_sha256=key,
                  old_sampled_layout_budget_ticks=GPT["measure_probes"](HERE/"gpt-c512-r64")[0])
    out.parent.mkdir(exist_ok=True)
    with out.open("x") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
