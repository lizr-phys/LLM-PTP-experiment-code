"""Fixed-placement control with21 online shadow EMA states on fresh PIM work."""
import atexit,argparse,csv,json,math,os,site,statistics,sys
from pathlib import Path
import m5
root=Path(__file__).resolve().parents[2]
site.addsitedir("/home/lizr/software/venvs/research-base/lib/python3.14/site-packages")
sys.path[:0]=[str(root/"src"),str(root/"tests"),str(root/"scripts")]
from dla_profile_cache import install
install(root,os.environ["PAISE_DLA_PROFILE_CACHE"],Path(m5.options.outdir)/"dla-cache-audit.json")
from paise.r2c2_feedback import EMAFeedback
from paise.r2c2_closedloop import AttentionBlock,run
from paise.r2c2_grid import dump,sha
p=argparse.ArgumentParser(add_help=False)
for name in ("reference","output","mode"):p.add_argument("--"+name,required=True)
p.add_argument("--samples",type=int,required=True);p.add_argument("--bias",type=float,required=True)
a,_=p.parse_known_args(sys.argv[1:])
if a.mode!="fixed" or a.samples!=80 or a.bias!=-.99:raise ValueError("Control protocol mismatch")
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
if (out/"shadow-feedback.csv").exists():raise ValueError("Never overwrite online shadow observations")
reference=json.loads(Path(a.reference).read_text())
if reference["status"]!="passed":raise ValueError("Unqualified reference")
lambdas=[i/100 for i in range(70,91)]
states={(op,l):EMAFeedback(l,8,1.) for op in ("AS","AV") for l in lambdas}
pred={op:reference["means_ticks"][op]*(1+a.bias) for op in ("AS","AV")}
mean_step=statistics.fmean(int(x["total_ticks"]) for x in csv.DictReader((Path(a.reference).parent/"steps.csv").open()))
theory=[]
for op,l in states:
    first=max(1,math.ceil(math.log(.01/abs(a.bias))/math.log(l)-1e-12));confirmed=first+7
    theory.append(dict(operator=op,lambda_value=l,ideal_confirmed_update=confirmed,
        ideal_confirmed_observation=confirmed+7,ideal_confirmed_elapsed_ticks=(confirmed+7)*mean_step,
        predicted_ticks=pred[op],reference_ticks=reference["means_ticks"][op]))
dump(out/"shadow-theory-before-sampling.json",dict(
    mode="fixed PIM placement; paired online EMA states never drive placement",
    registered_before_formal_sampling=True,reference_sha256=sha(a.reference),samples=80,
    lambdas=lambdas,window=8,hold=8,epsilon=.01,bias=a.bias,theory=theory,
    observation_order="Complete AS+AV fragment, then update each shadow state once"))
handle=(out/"shadow-feedback.csv").open("w",newline="")
fields=["operator","lambda_value","observation","update","eta_before","eta_after",
        "predicted_ticks","reference_ticks","relative_error_signed","update_sim_tick"]
writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
original=AttentionBlock.step
completed=0
def step(self,index,context,resources):
    global completed
    rows,detail=original(self,index,context,resources)
    if index>0:
        for row in rows:
            if row["resource"]!="pim":raise ValueError("Control must actually execute every PIM task")
            op=row["operator"]
            for l in lambdas:
                state=states[op,l];before=state.eta
                state.observe(row["actual_ticks"],pred[op])
                writer.writerow(dict(operator=op,lambda_value=l,observation=index,update=state.updates,
                    eta_before=before,eta_after=state.eta,predicted_ticks=pred[op],
                    reference_ticks=reference["means_ticks"][op],
                    relative_error_signed=state.eta*pred[op]/reference["means_ticks"][op]-1,
                    update_sim_tick=self.backend.now()))
        completed=index
        if index%8==0:handle.flush()
    return rows,detail
AttentionBlock.step=step
def finish():
    handle.flush();handle.close()
    dump(out/"shadow-summary.json",dict(completed_observations=completed,samples=80,
        online_states=len(states),shared_actual_stream=True,not_independent_hardware_replicates=True,
        actual_placement="fixed PIM",shadow_state_count_is_not_process_count=True))
atexit.register(finish)
run(sys.argv[1:])
