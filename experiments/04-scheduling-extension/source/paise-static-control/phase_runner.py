"""Matched gem5 test of a delayed queue signal for a known, temporary GPU wait."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path("/home/lizr/projects/PAISE")
BASE=ROOT/"results/scheduling-live-20261120"
sys.path.insert(0,str(BASE))
import attention_live as harness
from evaluate import Hardware, OPS, Policy, get_setup, penalty_targets, rows_at

START,END=4,12


class PhaseAttention(harness.AttentionRun):
    def step(self,index,choose=None,observe=None):
        self.gpu_penalties=self.args.hot_wait if START<=index<END else self.args.cold_wait
        return super().step(index,choose,observe)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("original","delayed_signal"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    run=parser.parse_args()
    run.output.mkdir(parents=True,exist_ok=False)
    args=SimpleNamespace(model="gpt2_small",batch=1,context=128,capacity=128,
                         growth=False,steps=16,warmup=True,seed=9071)
    hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    train=BASE/"gpt2-b1-c128/calibration.csv"
    cal=rows_at(train)
    args.cold_wait=dict.fromkeys(OPS,0)
    args.hot_wait=penalty_targets(args,cal,.75,"AS")
    args.gpu_penalties=args.cold_wait
    spec,cold,priors=get_setup(hw,args,cal,args.steps,args.cold_wait)
    _,hot,_=get_setup(hw,args,cal,args.steps,args.hot_wait)
    upper={}
    for row in cal:
        key=row["layer"],row["operator"]
        upper[key]=max(upper.get(key,0),1.20*row["actual_ticks"])
    config=dict(vars(args),arm=run.arm,hot_start_step_zero_based=START,hot_end_excluded=END,
                signal_delay_steps=1,calibration=str(train),
                cold_prior_bias=0.,gpu_signal="injected queue-state telemetry, available one step later")
    (run.output/"transition-config.json").write_text(json.dumps(config,indent=2)+"\n")
    harness.AttentionRun=PhaseAttention
    harness.install(ROOT,BASE/"dla-cache",run.output/"dla-cache-audit.json")
    backend=harness.Gem5Backend(hw,ROOT)

    def controller(block):
        ema=Policy("paper_ema",hw,spec,args.batch,args.context,args.capacity,cold,priors,0.,50)
        paise=Policy("paise",hw,spec,args.batch,args.context,args.capacity,cold,priors,0.,50)
        assert all(paise.choose(l,o,0,cold[o][0])[0]==ema.choose(l,o,0,cold[o][0])[0]=="gpu"
                   for l,o in upper)
        def choose(layer,op,step,context,gpu):
            del context,gpu
            signal=START<=step-1<END
            if run.arm=="delayed_signal" and signal and upper[layer,op]<hot[op][step]:
                return "pim",0,False
            return ema.choose(layer,op,step,cold[op][step])[0],0,False
        # This controlled comparison models device time. Both GPU baseline
        # controllers have no PIM observations under their original estimates.
        return choose,None,lambda: dict(control_in_timing=False,bias=0.)

    harness.run_arm(args,hw,backend,run.arm,args.seed,args.steps,run.output,controller)
    backend.dump_stats()


if __name__ in ("__main__","__m5_main__"):
    main()
