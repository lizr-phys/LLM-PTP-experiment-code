#!/usr/bin/env python3
"""Summarize the actual M3 layout pairs; never fabricate a missing LLM-PTP arm."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.motivation import read_json,dump_json,write_csv,sha
from paise.layout import Layout,ColumnSequentialLayout
from paise.layout_diagnostic import BalancedKLayout,BalancedVLayout,valid_histogram
from paise.paper import aquabolt_address,decode_aquabolt
from paise.model import SPECS
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--study-dir",default="results/m3-layout-b2-20261023")
 p.add_argument("--refresh",action="store_true",help="Rebuild derived analysis only; raw simulations stay read-only")
 a=p.parse_args();study=(ROOT/a.study_dir).resolve()
 state=read_json(study/"study.json")
 if state["status"]!="paired_simulations_completed":raise RuntimeError("Paired simulations not complete")
 out=study/"analysis";out.mkdir(exist_ok=a.refresh)
 batches=sorted(map(int,state["pairs"]))
 model=state["config"].get("model","gpt2_small");spec=SPECS[model]
 first_source=read_json(Path(state["sources"][str(batches[0])])/"result.json")
 contexts=list(state["config"]["contexts"]);capacity=first_source["pim_kv_capacity"]
 input_length=first_source["input_length"];output_length=first_source["output_length"]
 channels=first_source["hardware"]["pim"]["channels"]
 bandwidth=first_source["hardware"]["gpu"]["memory_bandwidth_GBs"]
 link_bandwidth=first_source["hardware"]["gpu"]["gpu_pim_bandwidth_GBs"]
 continuous_index=next(i for i,v in enumerate(contexts) if v>=input_length)
 display_model="GPT-2" if model=="gpt2_small" else "Llama2-7B (untrained)"
 footer=f"{display_model} | {spec.layers} layers | FP16 | GPU {bandwidth} GB/s | KV capacity {capacity} | seed 7"
 phase_caption="Shaded: continuous decode; checkpoints spaced categorically" if continuous_index else "All checkpoints: continuous decode; checkpoints spaced categorically"
 positions=[0,31,64,511,512,514] if model=="gpt2_small" else [0,31,64,127,128,130]
 rows=[];groups=[];sources=[];request_checks=[];histograms={};examples=[]
 for batch in batches:
  for layout,label in [("default","PAISE (original default)"),("balanced","Project diagnostic reference")]:
   path=Path(state["pairs"][str(batch)][layout]);result=read_json(path/"result.json")
   if not (result["independent_fp16_bitwise_passed"] and result["all_requests_nonzero_and_updated"] and result["batch"]==batch):
    raise ValueError("Numerical/request validation did not pass")
   execution="reused" if batch in state.get("reused_batches",[]) else "executed"
   proofs=list(csv.DictReader((path/"request-proof.csv").open()))
   if len(proofs)!=len(contexts)*spec.layers*batch or {int(x["request"]) for x in proofs}!=set(range(batch)):
    raise ValueError("Incomplete request participation evidence")
   if not all(x["canonical_kv_written"]=="True" and all(int(x[k])>0 for k in ["new_k_nonzero","new_v_nonzero","q_nonzero","prob_nonzero"]) for x in proofs):
    raise ValueError("Missing actual nonzero request or update")
   request_checks.append(dict(batch=batch,layout=layout,rows=len(proofs),passed=True))
   groups.append(dict(batch=batch,layout=layout,label=label,model=spec.name,layers=spec.layers,
      source=state["sources"][str(batch)],input_length=input_length,output_length=output_length,
      kv_capacity=capacity,seed=7,gpu_GBs=bandwidth,gpu_pim_GBs=link_bandwidth,
      checkpoints="/".join(map(str,contexts)),status=execution))
   sources.append(dict(batch=batch,layout=layout,directory=str(path),
      result_sha256=sha(path/"result.json"),checkpoint_sha256=sha(path/"checkpoints.csv"),
      source_capture_sha256=result["source_capture_sha256"],
      source_numerical_sha256=result["source_numerical_sha256"]))
   for m in result["measurements"]:
    hz=m["tick_hz"];ms=lambda key:m[key]/hz*1000
    split=[m[k] for k in ["other_gpu_ticks","canonical_kv_ticks","standalone_prepare_ticks",
       "output_reduction_ticks","kv_merge_ticks","transfer_ticks","pim_kernel_ticks","synchronization_ticks"]]
    if sum(split)!=m["trace_conditioned_token_ticks"]:raise ValueError("Cost split fails timeline")
    row=dict(batch=batch,layout=layout,layout_source=label,execution_status=execution,context=m["context_length"],
       source_phase=m["causal_source_phase"],continuous_decode=m["continuous_decode_member"],
       k_peak_mean=m["k_valid_byte_imbalance"],v_peak_mean=m["v_valid_byte_imbalance"],
       k_active_banks=m["k_active_banks"],v_active_banks=m["v_active_banks"],
       k_valid_bytes=m["k_valid_kv_bytes"],v_valid_bytes=m["v_valid_kv_bytes"],
       pim_service_ms=ms("pim_service_ticks"),pim_kernel_ms=ms("pim_kernel_ticks"),
       prepare_ms=ms("standalone_prepare_ticks"),output_reduction_ms=ms("output_reduction_ticks"),
       kv_merge_ms=ms("kv_merge_ticks"),kv_update_transfer_ms=ms("kv_update_transfer_ticks"),
       all_transfer_ms=ms("transfer_ticks"),sync_ms=ms("synchronization_ticks"),
       canonical_kv_ms=ms("canonical_kv_ticks"),other_gpu_ms=ms("other_gpu_ticks"),
       initialization_excluded_ms=ms("initialization_ticks_excluded"),
       full_layer_step_ms=ms("trace_conditioned_token_ticks"),
       fp16_reference_passed=True,request_count=batch)
    rows.append(row)
   kcls,vcls=(Layout,ColumnSequentialLayout) if layout=="default" else (BalancedKLayout,BalancedVLayout)
   kk=kcls(batch*spec.heads,capacity,spec.head_dim,channels,4);vv=vcls(batch*spec.heads,spec.head_dim,capacity,channels,1)
   raw_banks=list(csv.DictReader((path/"banks.csv").open()))
   for kind,obj in [("k",kk),("v",vv)]:
    for context in contexts:
     hist=np.zeros(1024,np.int64)
     subset=[z for z in raw_banks if z["kind"]==kind and int(z["context_length"])==context]
     if len(subset)!=1024:raise ValueError("Missing raw bank records")
     for z in subset:hist[int(z["channel"])*16+int(z["bank"])]=int(z["valid_kv_bytes"])
     measure=next(z for z in result["measurements"] if z["context_length"]==context)
     if int(hist.sum())!=measure[kind+"_valid_kv_bytes"] or int(np.count_nonzero(hist))!=measure[kind+"_active_banks"]:
      raise ValueError("Bank CSV and checkpoint JSON differ")
     histograms[(batch,layout,kind,context)]=hist
    for request in range(batch):
     for head in sorted(set([0,1,3,4,8,11,spec.heads-1])):
      matrix=request*spec.heads+head
      for position in positions:
       for dim in sorted(set([0,4,min(63,spec.head_dim-1),min(64,spec.head_dim-1),spec.head_dim-1])):
        pr=int(obj.row_index(matrix,position)) if kind=="k" else int(obj.block_rows(matrix,position//256,dim))
        pc=int(obj.col_index(matrix,dim)) if kind=="k" else position%256
        local=pr%(64*64);channel=local//64;pu=(local%64)//8;cc=pc//16
        column=pr//4096*(obj.physical_cols//256)*64+(cc//8//2)*64+(local%8)*8+cc%8
        bank=(pu//2)*4+(pu%2)*2+(cc//8)%2
        base=0 if kind=="k" else kk.span_rows
        row=base+column//32;col=column%32;offset=(pc%16)*2
        addr=aquabolt_address(channel,0,bank,row,col,offset)
        if decode_aquabolt(addr)!=dict(channel=channel,rank=0,bank=bank,row=row,column=col,offset=offset):
         raise ValueError("Mapping example roundtrip differs")
        examples.append(dict(batch=batch,layout=layout,kind=kind,layer=0,request=request,
          head=head,matrix_index=matrix,position=position,dim=dim,
          physical_image_row=pr,physical_image_col=pc,channel=channel,bank=bank,
          bankgroup=bank//4,pu=bank//2,dram_row=row,dram_column=col,byte_offset=offset,address_hex=hex(addr)))
 write_csv(out/"checkpoints.csv",rows);write_csv(out/"groups.csv",groups)
 write_csv(out/"address-examples.csv",examples)
 equal=[]
 for batch in batches:
  for kind in ["k","v"]:
   for context in contexts:
    x=histograms[(batch,"default",kind,context)];y=histograms[(batch,"balanced",kind,context)]
    equal.append(dict(batch=batch,kind=kind,context=context,
       exact_bank_histogram_equal=bool(np.array_equal(x,y)),
       bank_load_multiset_equal=bool(np.array_equal(np.sort(x),np.sort(y))),
       default_active=int(np.count_nonzero(x)),reference_active=int(np.count_nonzero(y))))
 write_csv(out/"histogram-equality.csv",equal)
 summary_rows=[dict(batch=x["batch"],layout="PAISE (original default)" if x["layout"]=="default" else "Project diagnostic reference",kv_length=x["context"],
   run_status="Verified and reused" if x["execution_status"]=="reused" else "Measured in this run",source_phase="Prefill snapshot" if x["source_phase"]=="prefill" else "Continuous decoding",k_peak_to_mean=x["k_peak_mean"],v_peak_to_mean=x["v_peak_mean"],
   active_k_banks=x["k_active_banks"],active_v_banks=x["v_active_banks"],
   pim_service_ms=x["pim_service_ms"],pim_kernel_ms=x["pim_kernel_ms"],
   standalone_preparation_ms=x["prepare_ms"],output_reduction_ms=x["output_reduction_ms"],
   kv_merge_ms=x["kv_merge_ms"],kv_update_transfer_ms=x["kv_update_transfer_ms"],
   total_transfer_ms=x["all_transfer_ms"],synchronization_ms=x["sync_ms"],
   **{f"step_{spec.layers}_layers_ms":x["full_layer_step_ms"]},independent_fp16_check_passed=True) for x in rows]
 write_csv(out/"M3-layout-and-bank-summary.csv",summary_rows)
 means=[]
 for batch in batches:
  for layout in ["default","balanced"]:
   selected=[x for x in rows if x["batch"]==batch and x["layout"]==layout and x["continuous_decode"]]
   means.append(dict(batch=batch,layout=layout,**{k:float(np.mean([x[k] for x in selected]))
       for k in ["full_layer_step_ms","pim_service_ms","pim_kernel_ms","prepare_ms",
       "output_reduction_ms","kv_merge_ms","all_transfer_ms","sync_ms","canonical_kv_ms","other_gpu_ms"]}))
 write_csv(out/"continuous-decode-means.csv",means)
 contract=dict(question="How does batch "+"/".join(map(str,batches))+" change overlap and full-step cost?",
    evidence=f"Actual full-{spec.layers}-layer trace-conditioned PIM replays; all requests and checkpoints independently checked",
    archetype="quantitative grid",backend="Python matplotlib",n="One deterministic seed7 run per group; no statistical error bars",
    exports=["PNG","PDF","SVG"],units="ms and bytes; active banks out of1024; peak/mean includes idle banks",
    phase=phase_caption,
    integrity="No jitter/curve offsets; overlapping curves are retained; LLM-PTP arm deferred")
 dump_json(out/"figure-contract.json",contract)
 plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Liberation Sans","DejaVu Sans"],
    "font.size":8,"axes.labelsize":9,"axes.titlesize":10,"axes.spines.top":False,
    "axes.spines.right":False,"axes.linewidth":.7,"pdf.fonttype":42,"svg.fonttype":"none",
    "legend.frameon":False,"savefig.dpi":220})
 def save(fig,name):
  for ext in ["png","pdf","svg"]:fig.savefig(out/(name+"."+ext),bbox_inches="tight",facecolor="white")
  plt.close(fig)
 def draw(fields,labels,name):
  fig,axes=plt.subplots(3,len(batches),figsize=(4.1*len(batches),7.2),sharex=True,layout="constrained",squeeze=False)
  for col,batch in enumerate(batches):
   for row,(field,ylabel) in enumerate(zip(fields,labels)):
    ax=axes[row,col];ax.axvspan(continuous_index-.5,len(contexts)-.5,color="#e9edf1",alpha=.65,zorder=0)
    for layout,label,color,style,marker in [
       ("default","PAISE (original default)","#285f91","-","o"),
       ("balanced","Project diagnostic reference","#bd7136","--","x")]:
     ys=[x[field] for x in rows if x["batch"]==batch and x["layout"]==layout]
     ax.plot(range(len(contexts)),ys,label=label,color=color,linestyle=style,marker=marker,
       markersize=4,markerfacecolor="white",linewidth=1.25,markeredgewidth=1)
    ax.set_ylabel(ylabel);ax.grid(axis="y",color="#e2e5e9",linewidth=.6);ax.set_axisbelow(True)
    if row==0:ax.set_title(f"Batch = {batch}",loc="left",fontweight="bold")
    if row==2:ax.set_xticks(range(len(contexts)),[str(v) for v in contexts],rotation=45);ax.set_xlabel("KV checkpoint (tokens)")
  handles,labels_=axes[0,0].get_legend_handles_labels()
  fig.legend(handles,labels_,loc="outside upper center",ncols=2)
  fig.supxlabel(footer+"\n"+phase_caption,fontsize=7)
  save(fig,name)
 draw(["k_peak_mean","v_peak_mean","full_layer_step_ms"],
      ["K valid bytes: peak / mean","V valid bytes: peak / mean",f"Full {spec.layers}-layer step (ms)"],"m3-layout-batch")
 draw(["k_active_banks","v_active_banks","pim_service_ms"],
      ["K active banks (of 1024)","V active banks (of 1024)","PIM service (ms)"],"m3-bank-service")
 fig,ax=plt.subplots(figsize=(3.7*len(batches),3.6),layout="constrained")
 keys=["other_gpu_ms","canonical_kv_ms","prepare_ms","output_reduction_ms","kv_merge_ms","all_transfer_ms","pim_kernel_ms","sync_ms"]
 labels=["Other GPU","Canonical KV","Preparation","Reduction","KV merge","Transfer","PIM kernel","Sync"]
 colors=["#bac3cc","#81939f","#76a7cb","#cd8665","#d3b963","#809d89","#6f7fa2","#b5a3b5"]
 bottoms=np.zeros(len(means))
 for key,label,color in zip(keys,labels,colors):
  vals=np.array([x[key] for x in means]);ax.bar(range(len(means)),vals,bottom=bottoms,label=label,color=color,width=.6);bottoms+=vals
 ax.set_xticks(range(len(means)),[f'B{x["batch"]}\n'+("PAISE" if x["layout"]=="default" else "Diagnostic") for x in means])
 ax.set_ylabel(f"Mean {spec.layers}-layer step (ms)");ax.set_title(f"Continuous decode only: KV lengths {input_length}-{input_length+output_length-1}",loc="left")
 fig.legend(ncols=4,loc="outside upper center",fontsize=7)
 fig.supxlabel(footer,fontsize=7)
 save(fig,"m3-step-costs")
 reuse=[]
 if model=="gpt2_small":
  old=ROOT/"results/motivation-20261021-v2/gpt2-s512"
  for layout in ["default","balanced"]:
   prev=read_json(old/("m3_"+layout)/"result.json")
   cur=read_json(Path(state["pairs"]["1"][layout])/"result.json")
   reuse.append(dict(layout=layout,old_B1_step_ticks_equal=[
       x["trace_conditioned_token_ticks"]==y["trace_conditioned_token_ticks"] for x,y in zip(prev["measurements"],cur["measurements"])]))
 summary=dict(status="completed_authorized_two_layout_scope",model=spec.name,input_source_kind=first_source.get("source_kind","physical_full_model"),rows=len(rows),groups=groups,
   source_files=sources,request_checks=request_checks,old_B1_comparison=reuse,
   llm_ptp="Deferred by direct user instruction; no invented mapping, ATU latency or migration result",
   caveats=["trace-conditioned replay, not new autoregressive generation",
       "GPU duration is declared resource model; PIM uses actual backend transactions",
       "valid bank counts are address-derived; not bank busy cycles",
       "init and diagnostic clock-alignment gaps excluded and separately recorded",
       "full reserved geometry scanned; no early-stop or padding skip optimization"],
   continuous_means=means,histogram_equality=equal)
 dump_json(out/"summary.json",summary)
 print(json.dumps(dict(status=summary["status"],rows=len(rows),continuous_means=means,
    old_B1_comparison=reuse,request_checks=request_checks),indent=2))
if __name__=="__main__":main()
