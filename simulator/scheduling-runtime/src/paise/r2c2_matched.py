"""Matched PAISE/online/stop experiments on the unchanged attention backend."""
import argparse,csv,json,math,time
from pathlib import Path
from types import SimpleNamespace
from .r2c2_feedback import EMAFeedback
from .r2c2_epsilon import StopState

class OnlineController:
    """Initial GPU choices may request bounded PIM probes as useful normal work."""
    def __init__(self,prediction,gpu,policy,epsilon,max_probes=64):
        if policy not in ('online','online_freeze','probe_freeze'):raise ValueError('policy')
        self.policy=policy;self.prediction=dict(prediction);self.gpu=dict(gpu)
        self.states={op:StopState('observed',epsilon) for op in prediction}
        self.frozen={op:False for op in prediction}
        self.pending={op:policy=='probe_freeze' and prediction[op]>=gpu[op] for op in prediction}
        self.confirmed={op:None for op in prediction};self.probes={op:0 for op in prediction}
        self.max_probes=max_probes;self.calls=0
    def choose(self):
        result={}
        for op,p in self.prediction.items():
            result[op]='pim' if self.pending[op] or self.states[op].feedback.eta*p<self.gpu[op] else 'gpu'
        return result
    def observe(self,op,resource,actual,step):
        if resource!='pim' or self.frozen[op]:return
        state=self.states[op]
        self.calls+=1
        if self.pending[op]:self.probes[op]+=1
        if self.policy=='online':
            state.feedback.observe(actual,self.prediction[op])
        else:
            state.observe(actual,self.prediction[op]) # no reference mean or injected bias
            if state.ready():
                self.frozen[op]=True;self.pending[op]=False;self.confirmed[op]=step
            elif self.probes[op]>=self.max_probes:
                self.pending[op]=False # finish useful tasks; do not pretend confirmation
    def report(self):
        return {op:dict(eta=s.feedback.eta,observations=s.feedback.observations,
             updates=s.feedback.updates,bound=s.bound,interval=s.interval,
             frozen=self.frozen[op],confirmed_step=self.confirmed[op],
             initial_GPU_probe_count=self.probes[op],probe_budget_exhausted=self.probes[op]>=self.max_probes and not self.frozen[op])
             for op,s in self.states.items()}

def controlled_components(reference_full,reference_dla,bias):
    if bias<=-1 or reference_full<=reference_dla or reference_dla<0:raise ValueError('invalid cost components')
    return (1+bias)*(reference_full-reference_dla),(1+bias)*reference_dla

def paper_plans(block,hw,cal,reference_rows,bias,horizons,initialization_events):
    from .scheduler import StaticScheduler
    from .layout import Layout,ColumnSequentialLayout
    from .model import SPECS
    from .r2c2_closedloop import NAMES
    plans={}
    for horizon in sorted(set(horizons)):
        spec=SimpleNamespace(layers=SPECS['gpt2_small'].layers,heads=12,max_sequence=block.context+horizon)
        scheduler=StaticScheduler(spec,hw,block.context,block.b)
        decisions=[];inputs=[]
        for op,name in NAMES.items():
            layout=Layout(block.b*12,block.capacity,64,hw.pim['channels'],4) if op=='AS' else ColumnSequentialLayout(block.b*12,64,block.capacity,hw.pim['channels'],1)
            live=block.ex.layouts[(0,name)]
            if (layout.physical_rows,layout.physical_cols)!=(live.physical_rows,live.physical_cols):raise ValueError('planner geometry')
            full=(1+bias)*block.prediction_base(op,block.context,cal)
            data=[x for x in reference_rows if x['operator']==op]
            measured_dla=sum(int(x['dla_ticks']) for x in data)/len(data)
            # Apply a full-cost stress consistently to both positive components.
            # Unlike the earlier +20% wrapper, this is valid also at -99%.
            service,dla=controlled_components(cal['means_ticks'][op],measured_dla,bias)
            if service<=0:raise ValueError('nonpositive predicted PIM service')
            load=sum(e['duration_ticks'] for e in initialization_events if e['name'].startswith(name+'.initial_store'))
            source=(block.context-1)*block.b*12*64*2
            gpu=block.gpu_cost(op,block.context).upper_ticks
            decision=scheduler.decide(name,layout,gpu,service,load,source,dla)
            expected=spec.layers*(horizon*(gpu-full)-decision.init_ticks)
            if abs(expected-decision.incentive_ticks)>max(1e-5,abs(expected)*1e-12):raise ValueError('Algorithm1 normalization')
            decisions.append(decision)
            inputs.append(dict(operator=op,full_prediction_ticks=full,predicted_service_ticks=service,
                predicted_DLA_ticks=dla,reference_full_ticks=cal['means_ticks'][op],reference_DLA_ticks=measured_dla,
                gpu_ticks=gpu,actual_initial_store_ticks=load,initial_pack_estimate_ticks=decision.init_ticks-load))
        plans[str(horizon)]=dict(allocation=scheduler.allocate(decisions),inputs=inputs,
            horizon=horizon,source='StaticScheduler.decide -> paper.algorithm1 -> allocate',
            coefficient_scope='shared controlled full-cost model; not original author empirical coefficients',
            normalization='u/d=H*(G-full_prediction)-initialization',physical_capacity=block.capacity)
    return plans

def run(argv):
    from .hardware import Hardware
    from .statistics import Statistics
    from .r2c2_closedloop import AttentionBlock,OPS,NAMES
    from .r2c2_grid import sha,dump
    p=argparse.ArgumentParser()
    for n in ('root','input','output','reference'):p.add_argument('--'+n,required=True)
    p.add_argument('--policy',choices=('paper','online','online_freeze','probe_freeze'),required=True)
    for n in ('batch','context','seed','samples'):p.add_argument('--'+n,type=int,required=True)
    p.add_argument('--capacity',type=int,default=1024);p.add_argument('--bias',type=float,required=True)
    p.add_argument('--epsilon',type=float,default=.2);p.add_argument('--max-probes',type=int,default=64)
    a=p.parse_args(argv);root=Path(a.root);out=Path(a.output)
    if a.bias<=-1 or not 0<a.epsilon<1 or a.samples<1:raise ValueError('parameters')
    if out.exists() and (out/'observations.csv').exists():raise ValueError('never overwrite evidence')
    out.mkdir(parents=True,exist_ok=True)
    hw=Hardware(root/'configs/hardware/gpu_trace_512.json');cal=json.loads(Path(a.reference).read_text())
    if cal['status']!='passed' or (cal['batch'],cal['context'],cal['capacity'])!=(a.batch,a.context,a.capacity):raise ValueError('reference geometry')
    if cal['hardware_sha256']!=sha(hw.path):raise ValueError('reference hardware')
    with (Path(a.reference).parent/'observations.csv').open() as f:reference_rows=list(csv.DictReader(f))
    started=time.monotonic();init_events=[];record=Statistics.record
    def tap(stats,*args,**kwargs):
        e=record(stats,*args,**kwargs)
        if e['phase']=='initialization':init_events.append(dict(e))
        return e
    Statistics.record=tap
    try:block=AttentionBlock(root,Path(a.input),hw,a.batch,a.context,a.capacity)
    finally:Statistics.record=record
    post_init=block.backend.now()
    if sum(x['duration_ticks'] for x in init_events)!=block.init_ticks:raise ValueError('initialization')
    prediction={op:(1+a.bias)*block.prediction_base(op,a.context,cal) for op in OPS}
    gpu={op:block.gpu_cost(op,a.context).upper_ticks for op in OPS}
    controller=OnlineController(prediction,gpu,'online' if a.policy=='paper' else a.policy,a.epsilon,a.max_probes)
    plans=paper_plans(block,hw,cal,reference_rows,a.bias,[32,64,128,a.samples],init_events)
    chosen={op:plans[str(a.samples)]['allocation']['plan'][0][name] for op,name in NAMES.items()}
    dump(out/'paper-decisions.json',dict(actual_plan_used=a.policy=='paper',actual_horizon=a.samples,
        plans=plans,actual_static_resources=chosen,common_resident_KV=True,
        original_author_coefficients_available=False,predictor_split='same stress factor applied to service and runtime DLA'))
    dump(out/'theory-before-sampling.json',dict(registered_before_warmup=True,policy=a.policy,
        bias=a.bias,epsilon=a.epsilon,normal_task_count=a.samples,extra_calibration_count=0,
        initial_prediction=prediction,gpu=gpu,
        stopping='past observed window means only; envelope coverage is a stationarity assumption',
        probe_trigger='only initially GPU-selected operators in probe_freeze',
        probing_is_useful_normal_work_not_extra_fragments=True,max_probes_per_operator=a.max_probes,
        feedback_hardware_time_included=False))
    for i in range(8):block.step(i-8,a.context,{op:'pim' for op in OPS})
    post_warm=block.backend.now();counts={op:{} for op in OPS};steps=[];events=[]
    fields=['phase','stage_step','operator','resource','context','actual_ticks','gpu_cost_ticks','prediction_base',
        'eta_before','eta_after','relative_reference_error','bound','streak','updates','observations',
        'frozen','initial_GPU_probe_pending','dla_ticks','pim_compute_ticks','transfer_ticks','sync_ticks','gpu_compute_ticks']
    with (out/'observations.csv').open('w',newline='') as of,(out/'steps.csv').open('w',newline='') as sf,(out/'events.jsonl').open('w') as ef:
        ow=csv.DictWriter(of,fieldnames=fields);ow.writeheader();sw=None
        for i in range(1,a.samples+1):
            before={op:s.feedback.eta for op,s in controller.states.items()}
            resources=chosen if a.policy=='paper' else controller.choose()
            rr,step=block.step(i,a.context,resources)
            for row in rr:
                op=row['operator']
                if a.policy!='paper':controller.observe(op,row['resource'],row['actual_ticks'],i)
                state=controller.states[op];counts[op][row['resource']]=counts[op].get(row['resource'],0)+1
                ow.writerow(dict(phase='evaluation',stage_step=i,**row,prediction_base=prediction[op],
                    eta_before=before[op],eta_after=state.feedback.eta,
                    relative_reference_error=state.feedback.eta*prediction[op]/cal['means_ticks'][op]-1,
                    bound=state.bound,streak=state.streak,updates=state.feedback.updates,
                    observations=state.feedback.observations,frozen=controller.frozen[op],
                    initial_GPU_probe_pending=controller.pending[op]))
            step.update(phase='evaluation',stage_step=i);steps.append(step)
            if sw is None:sw=csv.DictWriter(sf,fieldnames=list(step));sw.writeheader()
            sw.writerow(step)
            for e in block.stats.events:ef.write(json.dumps(dict(e,experiment_phase='evaluation',stage_step=i))+'\n')
            if i%8==0 or i==a.samples:
                of.flush();sf.flush();ef.flush()
                dump(out/'progress.json',dict(completed=i,planned=a.samples,policy=a.policy,wall_seconds=time.monotonic()-started))
                print('MATCHED_PROGRESS',a.policy,a.batch,a.context,i,a.samples,round(time.monotonic()-started,1),flush=True)
    total=block.backend.now();formal=total-post_warm
    if formal!=sum(x['total_ticks'] for x in steps):raise ValueError('formal sum')
    report=dict(status='passed',policy='paise_paper_static' if a.policy=='paper' else a.policy,
        batch=a.batch,context=a.context,capacity=a.capacity,seed=a.seed,samples=a.samples,bias=a.bias,epsilon=a.epsilon,
        tick_hz=hw.tick_hz,startup_other_ticks=post_init-block.init_ticks,initialization_ticks=block.init_ticks,
        warmup_ticks=post_warm-post_init,calibration_ticks=0,calibration_observations=0,evaluation_ticks=formal,
        total_ticks=total,exclusive_sum_ticks=(post_init-block.init_ticks)+block.init_ticks+(post_warm-post_init)+formal,
        checks=dict(block.checks),resources=counts,feedback_observe_calls=controller.calls,controller=controller.report(),
        hardware_sha256=sha(hw.path),input_sha256=sha(a.input),reference_sha256=sha(a.reference),
        actual_PIM_executed=True,feedback_hardware_ticks_included=False,
        reference_is_independent_training_timing_model=True,reference_seed=cal['seed'],
        source_scope='pretrained GPT2 layer0 fixed-context attention fragment; not full model tokens',
        gpu_timing='same architectural512GB/s model',normal_probes_counted_once_as_useful_work=True,
        wall_seconds=time.monotonic()-started)
    if report['total_ticks']!=report['exclusive_sum_ticks']:raise ValueError('exclusive total')
    block.backend.dump_stats();dump(out/'result.json',report)
    print('MATCHED_FINISHED',a.policy,report['resources'],total,flush=True)
