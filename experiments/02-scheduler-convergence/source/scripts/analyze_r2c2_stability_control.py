#!/usr/bin/env python3
"""Independent audit of actual fixed-PIM controls and21 paired online estimators."""
import argparse,csv,datetime as dt,json,math,sys
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]
import numpy as np
from paise.r2c2_grid import sha,dump,write_csv
from analyze_r2c2_closedloop import EMAFeedback
def read(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def analyze(out,partial=False):
    plan=json.loads((out/"plan.json").read_text())
    state=json.loads((out/"study.json").read_text())
    if not partial and state["status"]!="passed":raise ValueError("Control not complete")
    provenance=json.loads((out/"provenance-before.json").read_text())
    if not partial:
        for n,h in provenance["guard"].items():
            if sha(ROOT/n)!=h:raise ValueError("Control runtime changed")
    prereg=read(out/"theory-preregistered.csv")
    theory={(int(r["batch"]),int(r["context"]),r["operator"],float(r["lambda_value"])):r for r in prereg}
    results=[];audit=[];used_cache={};processes=0;checks=0
    for case in plan["cases"]:
        cell=out/"cases"/case["name"]
        if not (cell/"result.json").exists():
            if partial:continue
            raise ValueError("Missing control")
        receipt=json.loads((cell/"execution.json").read_text())
        r=json.loads((cell/"result.json").read_text())
        if receipt.get("exit_code")!=0:
            if partial:continue
            raise ValueError("Incomplete control receipt")
        files=("result.json","observations.csv","steps.csv","events.jsonl","shadow-feedback.csv",
               "shadow-summary.json","shadow-theory-before-sampling.json")
        for f in files:
            expected=receipt["result_sha256"] if f=="result.json" else receipt[f.replace(".","_")+"_sha256"]
            if sha(cell/f)!=expected:raise ValueError("Changed control evidence")
        if r["status"]!="passed" or r["checks"].get("pim_bitwise")!=176 or r["checks"].get("gpu_numerical",0):
            raise ValueError("Numeric/PIM selection gate")
        eq=json.loads((cell/"prefix-equivalence.json").read_text())
        if eq["status"]!="passed" or not all(eq["checks"].values()):raise ValueError("Control altered execution")
        ca=cell/"m5out/dla-cache-audit.json"
        if sha(ca)!=receipt["dla_cache_audit_sha256"]:raise ValueError("Cache audit")
        directory=Path(receipt["environment"]["PAISE_DLA_PROFILE_CACHE"])
        for key,h in json.loads(ca.read_text())["files"].items():used_cache[str(directory/(key+".json"))]=h
        before=json.loads((cell/"shadow-theory-before-sampling.json").read_text())
        reference=Path(receipt["argv"][receipt["argv"].index("--reference")+1])
        if sha(reference)!=r["reference_sha256"] or sha(reference)!=before["reference_sha256"]:raise ValueError("Reference mismatch")
        cal=json.loads(reference.read_text());calstep=read(reference.parent/"steps.csv")
        mean_step=float(np.mean([int(x["total_ticks"]) for x in calstep]))
        forecast_file=out/"period-forecasts"/(case["name"]+".json")
        forecast=json.loads(forecast_file.read_text())
        if forecast["predictor_source_sha256"]!=sha(ROOT/forecast.get("predictor_source_path","scripts/predict_r2c2_stability_period.py")):raise ValueError("Period predictor changed")
        if forecast["reference_sha256"]!=sha(reference):raise ValueError("Period forecast reference changed")
        if forecast["calibration_observations_sha256"]!=sha(reference.parent/"observations.csv") or forecast["calibration_steps_sha256"]!=sha(reference.parent/"steps.csv"):raise ValueError("Period calibration raw changed")
        if dt.datetime.fromisoformat(forecast["registered_at"])>=dt.datetime.fromisoformat(receipt["started_at"]):raise ValueError("Period forecast not registered before execution")
        forecasts={(x["operator"],x["lambda_value"]):x for x in forecast["predictions"]}
        trajectories={(x["operator"],x["lambda_value"],x["observation"]):x for x in forecast["trajectories"]}
        raw=read(cell/"observations.csv");steps=read(cell/"steps.csv")
        if len(raw)!=160 or len(steps)!=80 or any(x["resource"]!="pim" for x in raw):raise ValueError("Missing PIM samples")
        if sum(int(x["total_ticks"]) for x in steps)!=r["formal_ticks"]:raise ValueError("Step sum")
        with (cell/"events.jsonl").open() as f:origin=json.loads(next(f))["start_tick"]
        shadow=read(cell/"shadow-feedback.csv")
        if len(shadow)!=80*42:raise ValueError("Shadow row coverage")
        groups=defaultdict(list)
        for x in shadow:groups[x["operator"],float(x["lambda_value"])].append(x)
        if len(groups)!=42:raise ValueError("Shadow state coverage")
        original={(int(x["step"]),x["operator"]):x for x in raw}
        cumulative=np.cumsum([int(x["total_ticks"]) for x in steps])
        for (op,lam),rows in groups.items():
            if [int(x["observation"]) for x in rows]!=list(range(1,81)):raise ValueError("Observer order")
            fb=EMAFeedback(lam,8,1.);max_residual=0.;streak=0;confirmed=None;start=None;errors=[]
            for row in rows:
                i=int(row["observation"]);actual=int(original[i,op]["actual_ticks"])
                pred=float(row["predicted_ticks"]);mu=float(row["reference_ticks"])
                if pred!=mu*(1+plan["bias"]) or mu!=cal["means_ticks"][op]:raise ValueError("Control normalization")
                max_residual=max(max_residual,abs(fb.eta-float(row["eta_before"])))
                fb.observe(actual,pred)
                max_residual=max(max_residual,abs(fb.eta-float(row["eta_after"])))
                if fb.updates!=int(row["update"]):raise ValueError("Wrong observer count")
                if int(row["update_sim_tick"])-origin!=cumulative[i-1]:raise ValueError("Observer time")
                e=abs(float(row["relative_error_signed"]));errors.append(e)
                max_residual=max(max_residual,abs((fb.eta*pred/mu-1)-float(row["relative_error_signed"])))
                if fb.updates:
                    streak=streak+1 if e<=.01+1e-12 else 0
                    if confirmed is None and streak>=8:confirmed=fb.updates;start=i-7
            if max_residual>1e-10:raise ValueError("Independent EMA audit")
            key=case["batch"],case["context"],op,lam;t=theory[key]
            ideal=int(t["ideal_confirmed_update"]);obs=int(t["ideal_confirmed_observation"])
            actual_obs=None if confirmed is None else confirmed+7
            actual_time=None if actual_obs is None else int(cumulative[actual_obs-1])
            rows_start=None if actual_obs is None else actual_obs-8
            sustained=False if rows_start is None else all(e<=.01+1e-12 for e in errors[rows_start:])
            result=dict(batch=case["batch"],context=case["context"],capacity=1024,seed=7,
                operator=op,lambda_value=lam,bias=-.99,ideal_confirmed_update=ideal,
                actual_confirmed_update=confirmed,update_difference=None if confirmed is None else confirmed-ideal,
                ideal_confirmed_observation=obs,actual_confirmed_observation=actual_obs,
                censored=confirmed is None,sustained_to_end=sustained,
                later_out_of_bound_count=0 if actual_obs is None else sum(e>.01+1e-12 for e in errors[actual_obs:]),
                eligible_updates=fb.updates,last16_pass_fraction=float(np.mean(np.array(errors[-16:])<=.01+1e-12)),
                ideal_elapsed_ticks=obs*mean_step,actual_elapsed_ticks=actual_time,
                ideal_elapsed_ms=obs*mean_step/1.2e9,
                actual_elapsed_ms=None if actual_time is None else actual_time/1.2e9,
                max_closed_form_residual=max_residual,reference_path=str(reference))
            periodic=forecasts.get((op,lam));period_residual=None
            if periodic is not None:
                period_residual=max(abs(float(x["eta_after"])-trajectories[op,lam,int(x["observation"])]["eta_after"]) for x in rows)
            result.update(period_forecast_available=periodic is not None,
                period_predicted_confirmed_update=None if periodic is None else periodic["predicted_confirmed_update"],
                period_update_difference=None if periodic is None or confirmed is None or periodic["predicted_confirmed_update"] is None else confirmed-periodic["predicted_confirmed_update"],
                period_confirmation_matches=None if periodic is None else confirmed==periodic["predicted_confirmed_update"],
                period_max_eta_forecast_error=period_residual,
                period_predicted_elapsed_ms=None if periodic is None or periodic["predicted_elapsed_ticks"] is None else periodic["predicted_elapsed_ticks"]/r["tick_hz"]*1000,
                period_forecast_sha256=sha(forecast_file),period_registered_before_execution=True)
            results.append(result)
        processes+=1;checks+=r["checks"]["pim_bitwise"]
        audit.append(dict(case=case["name"],actual_process=True,formal_PIM_executions=160,
            paired_online_states=42,shadow_rows=len(shadow),physical_prefix_byte_identical=True))
    for file,h in used_cache.items():
        if sha(file)!=h:raise ValueError("Used profile changed")
    derived=out/("preview" if partial else "derived");derived.mkdir(exist_ok=True)
    results.sort(key=lambda r:(r["context"],r["operator"],r["batch"],r["lambda_value"]))
    write_csv(derived/"stability-theory-comparison.csv",results);write_csv(derived/"process-audit.csv",audit)
    report=dict(status="partial" if partial else "passed",generated_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        analysis_source_sha256=sha(Path(__file__)),closed_form_source_sha256=sha(ROOT/"scripts/analyze_r2c2_closedloop.py"),
        actual_processes=processes,planned_processes=len(plan["cases"]),operator_endpoints=len(results),planned_endpoints=42*len(plan["cases"]),
        confirmed_endpoints=sum(r["actual_confirmed_update"] is not None for r in results),
        censored_endpoints=sum(r["censored"] for r in results),sustained_to_end=sum(r["sustained_to_end"] for r in results),
        max_abs_update_difference=max((abs(r["update_difference"]) for r in results if r["update_difference"] is not None),default=None),
        independent_closed_form_max_residual=max((r["max_closed_form_residual"] for r in results),default=0),
        pim_bitwise_checks_including_warmup=checks,paired_online_states_not_independent_processes=True,
        actual_placement="fixed PIM",feedback_hardware_cost_included=False,
        period_forecast_endpoints=sum(x["period_forecast_available"] for x in results),
        period_confirmation_mismatches=sum(x["period_confirmation_matches"] is False for x in results),
        period_forecast_max_eta_error=max((x["period_max_eta_forecast_error"] for x in results if x["period_max_eta_forecast_error"] is not None),default=None))
    plots(derived,results)
    lines=["# Fixed-PIM convergence at larger batches and longer contexts","",
      f"Completed {processes}/{len(plan['cases'])} PIM processes covering {len(results)}/{42*len(plan['cases'])} operator and lambda endpoints.",
      f"Of these, {report['confirmed_endpoints']} reached confirmation, {report['censored_endpoints']} remained unconfirmed and {report['sustained_to_end']} stayed within tolerance to the end.",
      f"Maximum closed-form residual {report['independent_closed_form_max_residual']:.3g}. "
      f"The run included {checks} bitwise PIM checks with warm-up.","",
      "Each process executes 80 fixed-shape AS/AV segments and updates 21 lambda states after every completed segment."
      "These states share a disturbance history. The 252 observations come from shared process runs.",
      "Confirmation requires eight updates within 1% of an independent reference, with r=8, 99% initial underestimation and "
      "KV capacity 1024. Theoretical counts were fixed before sampling. Missing or unconfirmed values remain blank.",
      "Simulated time runs from the first evaluation sample to the end of the confirmation segment, including KV maintenance, AS, scaling, softmax and AV. "
      "Initialization and eight warm-ups appear separately. Host filtering time is excluded.",
      "The first 32 steps of every process match the original fixed policy byte for byte. The observer preserved physical execution.",
      "This study isolates estimator convergence. The main experiments cover closed-loop performance.",
      "","| B | C | Operator | λ | Predicted update | Observed update | Predicted ms | Observed ms |",
      "|---:|---:|---|---:|---:|---:|---:|---:|"]
    display_context=max((r["context"] for r in results),default=1024)
    for r in results:
        if r["context"]==display_context and r["lambda_value"]==.8:
            k="NR" if r["censored"] else str(r["actual_confirmed_update"])
            elapsed="NR" if r["actual_elapsed_ms"] is None else f"{r['actual_elapsed_ms']:.6f}"
            lines.append(f"|{r['batch']}|{r['context']}|{r['operator']}|0.8|{r['ideal_confirmed_update']}|{k}|{r['ideal_elapsed_ms']:.6f}|{elapsed}|")
    lines+=["","## Independent period prediction and smoothing","",
      f"Independent calibration supplied period predictions for {report['period_forecast_endpoints']} endpoints. "
      f"Confirmation counts differed for {report['period_confirmation_mismatches']} endpoints. Maximum η difference, {report['period_forecast_max_eta_error']}.",
      "Only the calibration history informed the period estimate recorded before each target run. Prediction assumes a stable period and post-warm-up phase.",
      "The CSV separates ideal counts, independent period predictions and algebraic reconstruction using observed disturbances.",
      "All 21 online λ states from 0.70 to 0.90 in steps of 0.01 are plotted. PCHIP lines guide the eye."
      "Confirmation counts are integers. Interpolation adds no samples and stops at unconfirmed regions."]
    (derived/"results.md").write_text("\n".join(lines)+"\n")
    dump(derived/"analysis.json",report);return report

def plots(out,rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    from matplotlib.lines import Line2D
    from matplotlib.colors import Normalize
    from scipy.interpolate import PchipInterpolator
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    matplotlib.rcParams.update({"font.family":"DejaVu Sans","font.size":7,"axes.spines.top":False,
        "axes.spines.right":False,"svg.fonttype":"none","pdf.fonttype":42,"legend.frameon":False})
    if not rows:return
    colors={4:"#3F6D9A",8:"#B66045",16:"#707B55",32:"#8B6F9B"};exports=[];qa=[]
    def save(fig,name):
        fig.canvas.draw()
        for ext in ("png","svg","pdf"):
            f=out/(name+"."+ext);fig.savefig(f,dpi=300)
            exports.append(dict(path=f.name,sha256=sha(f),bytes=f.stat().st_size))
        from matplotlib.text import Text
        canvas=fig.bbox;renderer=fig.canvas.get_renderer();outside=[];undrawn=set()
        for ax in fig.axes:
            for axis in [ax.xaxis,ax.yaxis]+([ax.zaxis] if hasattr(ax,"zaxis") else []):
                lower,upper=sorted(axis.get_view_interval())
                for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                    if not lower<=tick.get_loc()<=upper:undrawn.update((id(tick.label1),id(tick.label2)))
        for item in fig.findobj(match=Text):
            if id(item) in undrawn or not item.get_visible() or not item.get_text():continue
            box=item.get_window_extent(renderer)
            if box.x0<canvas.x0-2 or box.y0<canvas.y0-2 or box.x1>canvas.x1+2 or box.y1>canvas.y1+2:outside.append(item.get_text())
        qa.append(dict(figure=name,rendered=True,text_outside_canvas=outside))
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(7.1,4.4),layout="constrained",sharex=True,sharey=True)
    for i,op in enumerate(("AS","AV")):
        for j,c in enumerate((128,512,1024)):
            ax=axes[i,j]
            subset=[r for r in rows if r["operator"]==op and r["context"]==c]
            for b in (4,8,16,32):
                r=[x for x in subset if x["batch"]==b]
                if not r:continue
                ax.plot([x["lambda_value"] for x in r],
                    [np.nan if x["actual_confirmed_update"] is None else x["actual_confirmed_update"] for x in r],
                    ".",color=colors[b],ms=3,label=f"B={b}")
                blocks=[];block=[]
                for row in r:
                    if row["actual_confirmed_update"] is None:
                        if block:blocks.append(block);block=[]
                    else:block.append(row)
                if block:blocks.append(block)
                for block in blocks:
                    if len(block)<2:continue
                    xx=np.linspace(block[0]["lambda_value"],block[-1]["lambda_value"],160)
                    yy=PchipInterpolator([v["lambda_value"] for v in block],[v["actual_confirmed_update"] for v in block])(xx)
                    ax.plot(xx,yy,color=colors[b],lw=.8)
                forecast=[x for x in r if x["period_forecast_available"]]
                ax.plot([x["lambda_value"] for x in forecast],
                    [np.nan if x["period_predicted_confirmed_update"] is None else x["period_predicted_confirmed_update"] for x in forecast],
                    "o",mfc="white",mec=colors[b],mew=.5,ms=3,zorder=1)
            unique={x["lambda_value"]:x["ideal_confirmed_update"] for x in subset}
            ax.plot(sorted(unique),[unique[x] for x in sorted(unique)],color=".25",ls="--",lw=1,label="ideal theory")
            nr=sum(x["censored"] for x in subset)
            ax.set(title=f"{op}, C={c} (NR={nr})",xticks=[.7,.8,.9])
            if i==1:ax.set_xlabel("Lambda")
            if j==0:ax.set_ylabel("Confirmed EMA updates")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=5,fontsize=6)
    fig.suptitle("Fixed PIM placement: actual online estimates and ideal theory\nDots: sampled; lines: PCHIP guide; hollow: periodic forecast; dashed: ideal",fontsize=9)
    save(fig,"stability-lambda-batch-context")
    # A separate3D surface for each operator retains both raw grid points and
    # the ideal wireframe. Quads touching censored/missing points are omitted.
    for op in ("AS","AV"):
        fig=plt.figure(figsize=(7.1,3.0))
        finite=[r["actual_confirmed_update"] for r in rows if r["operator"]==op and not r["censored"]]
        norm=Normalize(vmin=min(finite) if finite else 20,vmax=max(finite) if finite and max(finite)>min(finite) else 73)
        cmap=plt.get_cmap("viridis")
        for j,c in enumerate((128,512,1024)):
            ax=fig.add_subplot(1,3,j+1,projection="3d")
            data={(r["batch"],r["lambda_value"]):r for r in rows if r["operator"]==op and r["context"]==c}
            lambdas=[i/100 for i in range(70,91)];batches=(4,8,16,32)
            z=np.full((4,21),np.nan);ideal=np.full((4,21),np.nan)
            for i,b in enumerate(batches):
                for k,l in enumerate(lambdas):
                    r=data.get((b,l))
                    if r is None:continue
                    if not r["censored"]:z[i,k]=r["actual_confirmed_update"]
                    ideal[i,k]=r["ideal_confirmed_update"]
            xx,yy=np.meshgrid(lambdas,np.arange(4))
            vertices=[];faces=[]
            for i in range(3):
                for k in range(20):
                    v=[(xx[a,b],yy[a,b],z[a,b]) for a,b in ((i,k),(i,k+1),(i+1,k+1),(i+1,k))]
                    if all(np.isfinite(p[2]) for p in v):
                        vertices.append(v);faces.append(cmap(norm(np.mean([p[2] for p in v]))))
            if vertices:ax.add_collection3d(Poly3DCollection(vertices,facecolors=faces,alpha=.65,edgecolors="none"))
            good=np.isfinite(z);ax.scatter(xx[good],yy[good],z[good],s=3,color=".2",depthshade=False)
            ax.plot_wireframe(xx,yy,ideal,rstride=1,cstride=4,color=".4",linewidth=.5)
            ax.set(xlim=(.7,.9),ylim=(0,3),zlim=(10,75),xticks=[.7,.8,.9],
                yticks=range(4),yticklabels=batches,xlabel="Lambda",ylabel="Batch (log2)",zlabel="")
            ax.tick_params(labelsize=5,pad=0);ax.xaxis.label.set_size(6);ax.yaxis.label.set_size(6);ax.zaxis.label.set_size(6)
            ax.xaxis.labelpad=0;ax.yaxis.labelpad=0;ax.zaxis.labelpad=0
            ax.view_init(elev=26,azim=-135);ax.set_title(f"C={c}; NR={sum(r['censored'] for r in data.values())}",fontsize=7,pad=0)
        fig.suptitle(f"{op}: measured-grid surface and ideal wireframe\nNo surface spans missing or unconfirmed points",fontsize=9,y=.98)
        fig.text(.012,.5,"Confirmed EMA updates (z)",rotation=90,va="center",fontsize=7)
        fig.subplots_adjust(left=.06,right=.98,bottom=.15,top=.82,wspace=.05)
        save(fig,"stability-3d-"+op.lower())
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.8),layout="constrained",sharey=True)
    cc={128:"#3F6D9A",512:"#B66045",1024:"#707B55"}
    for j,op in enumerate(("AS","AV")):
        for c in (128,512,1024):
            r=sorted([r for r in rows if r["operator"]==op and r["context"]==c and r["lambda_value"]==.8],key=lambda x:x["batch"])
            if not r:continue
            x=[a["batch"] for a in r]
            axes[j].plot(x,[a["actual_elapsed_ms"] for a in r],"o-",color=cc[c],ms=3,lw=1,label=f"C={c} actual")
            axes[j].plot(x,[a["ideal_elapsed_ms"] for a in r],"--",color=cc[c],lw=.8)
        axes[j].set(xscale="log",xticks=[4,8,16,32],xticklabels=[4,8,16,32],xlabel="Batch",title=op)
        axes[j].xaxis.set_minor_locator(NullLocator())
        axes[j].legend(fontsize=6)
    axes[0].set_ylabel("Simulated time to confirmation (ms)")
    fig.suptitle("Lambda0.8: updates and elapsed time are separate metrics\nSolid: actual; dashed: independent reference-based prediction",fontsize=9)
    save(fig,"stability-simulated-time")
    dump(out/"figure-exports.json",exports);dump(out/"layout-qa.json",qa)
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--partial",action="store_true")
    a=p.parse_args();out=Path(a.output).resolve()
    if not out.is_relative_to(ROOT/"results"):raise ValueError("Project results only")
    print(json.dumps(analyze(out,a.partial),indent=2))
if __name__=="__main__":main()
