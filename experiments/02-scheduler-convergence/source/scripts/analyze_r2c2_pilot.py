#!/usr/bin/env python3
"""Analyze actual PIM samples and explicitly labeled controlled-bias EMA replays."""
import argparse,csv,hashlib,json,math,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.r2c2_feedback import EMAFeedback,ideal_updates,stable_span
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,rows):
    if not rows:return
    with Path(p).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)]+
                     ["| "+" | ".join(str(x) for x in r)+" |" for r in rows])
def sample_rows(p):
    with p.open() as f:
        return [{k:(v if k in ("phase","operator","numerical_bitwise_passed") else int(v))
                 for k,v in row.items()} for row in csv.DictReader(f)]

def main():
    p=argparse.ArgumentParser();p.add_argument("--study-dir",required=True);a=p.parse_args()
    study_dir=Path(a.study_dir).resolve();state=read(study_dir/"study.json");plan=read(study_dir/"plan.json")
    out=study_dir/"analysis";out.mkdir(exist_ok=True)
    streams={};latency=[];provenance=[];results=[];summaries=[];trajectories=[]
    for job in state["cases"]:
        case=Path(job["directory"])
        if job["status"]!="passed":continue
        result=read(case/"result.json");results.append(result);rows=sample_rows(case/"samples.csv")
        if not result["all_checks_bitwise"]:raise ValueError("Failed numerical evidence")
        provenance.append({"path":str(case/"samples.csv"),"sha256":sha(case/"samples.csv"),
                           "result_sha256":sha(case/"result.json"),"execution_sha256":sha(case/"execution.json")})
        for op in ("AS","AV"):
            ref=[r for r in rows if r["phase"]=="reference" and r["operator"]==op]
            obs=[r for r in rows if r["phase"]=="sample" and r["operator"]==op]
            key=(job["batch"],job["context"],op);streams[key]=(ref,obs,result)
            hz=result["tick_hz"];svc=[r["pim_service_ticks"] for r in obs]
            total=[r["operator_ticks"] for r in obs];kern=[r["pim_kernel_ticks"] for r in obs]
            latency.append({"batch":key[0],"context":key[1],"operator":op,"layer":0,"samples":len(obs),
               "pim_service_mean_us":statistics.mean(svc)/hz*1e6,
               "pim_kernel_mean_us":statistics.mean(kern)/hz*1e6,
               "operator_mean_us":statistics.mean(total)/hz*1e6,
               "dla_resource_model_mean_us":statistics.mean([r["dla_resource_model_ticks"] for r in obs])/hz*1e6,
               "gpu_resource_model_us":obs[0]["gpu_resource_model_ticks"]/hz*1e6,
               "pim_service_cv_percent":statistics.stdev(svc)/statistics.mean(svc)*100,
               "operator_cv_percent":statistics.stdev(total)/statistics.mean(total)*100,
               "reference_service_us":statistics.mean([r["pim_service_ticks"] for r in ref])/hz*1e6})
            for metric in ("pim_service_ticks","operator_ticks"):
                reference=statistics.mean([r[metric] for r in ref])
                for target in (.8,1.0,1.2,1.5,2.0):
                    predicted=reference/target
                    for lam in (.7,.8,.9):
                        for window in (1,4,8):
                            feedback=EMAFeedback(lam,window);series=[]
                            for n,row in enumerate(obs,1):
                                eta=feedback.observe(row[metric],predicted)
                                entry={"batch":key[0],"context":key[1],"operator":op,"metric":metric,
                                       "target_ratio_controlled":target,"lambda":lam,"window":window,
                                       "observation":n,"update":feedback.updates,"eta":eta,
                                       "actual_ticks":row[metric],"controlled_prediction_ticks":predicted,
                                       "observed_ratio":row[metric]/predicted,
                                       "absolute_error_to_independent_reference":abs(eta-target)}
                                series.append(entry);trajectories.append(entry)
                            stable=stable_span(series,target,.01,8)
                            relative=stable_span(series,target,.01*target,8)
                            ideal=ideal_updates(lam,target,.01)
                            summaries.append({"batch":key[0],"context":key[1],"operator":op,"metric":metric,
                              "target_ratio_controlled":target,"lambda":lam,"window":window,
                              "absolute_tolerance":.01,"hold_updates":8,
                              "ideal_noiseless_updates":ideal,
                              "ideal_noiseless_first_observation":window+ideal-1 if ideal else 0,
                              **stable,"relative_1pct_first_update":relative["first_update"],
                              "final_eta":feedback.eta,"final_absolute_error":abs(feedback.eta-target),
                              "empirical_sample_ratio_mean":statistics.mean([r[metric]/predicted for r in obs]),
                              "stabilized_in_observation_budget":stable["first_update"] is not None,
                              "prediction_bias_is_controlled":True})
    transitions=[]
    for batch in (1,2):
        for op in ("AS","AV"):
            if (batch,128,op) not in streams or (batch,512,op) not in streams:continue
            ref1,old,result=streams[(batch,128,op)];ref2,new,_=streams[(batch,512,op)]
            for metric in ("pim_service_ticks","operator_ticks"):
                base=statistics.mean([r[metric] for r in ref1])
                target=statistics.mean([r[metric] for r in ref2])/base
                for lam in (.7,.8,.9):
                    f=EMAFeedback(lam,4)
                    for row in old:f.observe(row[metric],base)
                    before=f.eta;series=[];old_updates=f.updates
                    for n,row in enumerate(new,1):
                        eta=f.observe(row[metric],base)
                        series.append({"eta":eta,"update":f.updates-old_updates,"observation":n})
                    found=stable_span(series,target,.01*target,8)
                    transitions.append({"batch":batch,"operator":op,"metric":metric,"lambda":lam,"window":4,
                         "old_context":128,"new_context":512,"independent_new_ratio":target,
                         "eta_before_transition":before,**found,"final_eta":f.eta,
                         "scope":"piecewise replay of separately measured fixed contexts, not continuous generation"})
    write(out/"latency.csv",latency);write(out/"convergence.csv",summaries)
    write(out/"eta-traces.csv",trajectories);write(out/"context-transition.csv",transitions)
    full=state["status"]=="collection_completed" and len(results)==4 and state.get("core_unchanged",False)
    top={"status":"completed_mechanism_pilot" if full else "partial_mechanism_pilot",
         "case_count":len(results),"numerical_bitwise_checks":sum(r["independent_fp16_checks"] for r in results),
         "latency_streams":len(latency),"feedback_replay_configurations":len(summaries),
         "actual_samples_per_operator":plan["controls"]["samples"],
         "replay_is_not_additional_simulator_execution":True,
         "hold_updates":8,"main_tolerance":"absolute eta error <=0.01, relative 1% also exported",
         "scope":"one layer, AS/AV only; actual PIM service plus declared GPU/DLA model",
         "no_full_llm_ptp_implementation":True,"no_end_to_end_speedup_claim":True,
         "no_fig7_causal_claim":True,"core_unchanged":state.get("core_unchanged"),
         "wall_seconds":state["wall_seconds"],"git_head":plan["git_head"],
         "latency":latency,"provenance":provenance,
         "coverage":"B1/B2 x fixed context128/512; one deterministic captured input per point",
         "initialization_excluded_and_separately_recorded":True}
    dump(out/"summary.json",top)
    lines=["# R2C2 首轮补实验结果","",
      "日期：2026-10-24。该轮已经实际运行 gem5/PIMSimulator；不是整套 LLM-PTP 的端到端复现。",
      "GPU 和 DLA 时间沿用现有资源模型，PIM 服务/内核时间来自真实后端事务。EMA 的预测偏差为明确受控参数。",
      "",f"状态：{top['status']}。完成 {len(results)} 个参数点、{len(latency)} 条 AS/AV 延迟流，逐次独立 FP16 校验 {top['numerical_bitwise_checks']} 次。",
      f"采集墙钟 {state['wall_seconds']:.1f} 秒；基线核心文件哈希保持一致：{state.get('core_unchanged')}。",
      "","## 1. 实际测得的延迟","",
      "均为 GPT2 第0层全12个heads，固定上下文、KV预留1024、PAISE既有布局；一轮只运行AS/AV注意力块。每组排除4次warmup，用随后8次建立独立参考，再采64次。重复同一捕获输入，不把64次重放称为64个自回归token。",
      "PIM服务包括内核、传输/读回和实际等待；算子总耗时另含资源模型计费的输入/输出处理，排除KV更新和初始化。初始化与KV更新已执行并另存，不因未计入该列而消失。",
      "",table(["B","当前上下文","算子","PIM服务/µs","算子总耗时/µs","GPU资源估计/µs","PIM服务CV/%"],
         [(r["batch"],r["context"],r["operator"],f'{r["pim_service_mean_us"]:.4f}',
           f'{r["operator_mean_us"]:.4f}',f'{r["gpu_resource_model_us"]:.4f}',
           f'{r["pim_service_cv_percent"]:.4f}') for r in latency]),
      "","## 2. η 的收敛回放","",
      "参考服务时间取采样前独立的8次测量均值。设置静态预测=该参考时间/q，q为0.8、1.0、1.2、1.5、2.0；只改预测值，不修改实际延迟或伪造等待。所有配置共用同一批实际样本。",
      "扫描λ=0.7/0.8/0.9和窗口r=1/4/8。每完成一个匹配任务滑动更新，初始η=1；主判据为|η−q|≤0.01并连续8次更新满足。表中报稳定区间的起始更新数，确认发生在之后第7次更新。另导出相对参考值1%的判据。",
      "固定q、无噪声时：η_n=q+(1−q)λ^n。表中以q=1.5、r=1、PIM服务流为代表，实测流的波动可使结果与理想值不同。",
      "",table(["λ","无噪声理论更新数","8条流稳定起点范围","在预算内稳定的流数"],[
          (lam,ideal_updates(lam,1.5,.01),
           (str(min(v))+"–"+str(max(v))) if v else "未达到",f"{len(v)}/8")
          for lam in (.7,.8,.9)
          for v in [[r["first_update"] for r in summaries if r["metric"]=="pim_service_ticks"
                     and r["target_ratio_controlled"]==1.5 and r["window"]==1 and r["lambda"]==lam
                     and r["first_update"] is not None]]]),
      "","## 3. 上下文变化的诊断","",
      "以下将已测S128流和S512流分段拼接，保持预测值取S128参考。它是离散工作点的EMA回放，不是连续生成或在线迁移。r=4、λ=0.8，阈值为新参考比值的1%，连续8次满足。",
      "",table(["B","算子","观测量","S512/S128参考比","变化后稳定起点/次"],[
          (r["batch"],r["operator"],r["metric"],f'{r["independent_new_ratio"]:.5f}',
           r["first_observation"] if r["first_observation"] is not None else "未达到")
          for r in transitions if r["lambda"]==.8]),
      "","## 4. 当前结论的边界","",
      "- 能用本轮数据判断EMA在受控误差和实际PIM波动下多久稳定，并观察两个batch、两个上下文工作点的成本变化。",
      "- 原PIM内核扫描固定KV预留空间；有效上下文变长不必按比例增加PIM内核工作量。GPU/DLA随形状变化的成本需与PIM核时间分开解释。",
      "- 没有ATU、Active/Shadow、新布局、实际动态放置或新增完整模型生成，因此不输出LLM-PTP加速比，也不证明Fig.7下降由收敛造成。",
      "- λ和r的硬件实现开销未模拟；回放更新在分析端执行，不能称为已量化调度器硬件成本。",
      "- 一组确定性捕获输入无统计总体置信区间；更多层、更多种子、B4以上、Llama和4K以上仍未验证。",
      "","## 5. 数据入口","",
      "- latency.csv：每个工作点的延迟与波动。",
      "- convergence.csv：全部受控误差、λ、窗口的收敛统计；空值表示预算内未稳定。",
      "- eta-traces.csv：每次观测/更新的η、预测值与实际比值。",
      "- context-transition.csv：分段上下文变化回放。",
      "- summary.json：来源哈希、完成范围和汇总。",
      "- 各参数点的samples.csv、operators.csv、result.json、stdout.log、execution.json和memory.json：原始样本、独占事件、数值校验与运行证据。"]
    (out/"初步结果.md").write_text("\n".join(lines)+"\n")
    print("R2C2_ANALYSIS",json.dumps({k:top[k] for k in ("status","case_count","numerical_bitwise_checks","feedback_replay_configurations","wall_seconds")}),flush=True)
    return 0 if full else 1
if __name__=="__main__":raise SystemExit(main())
