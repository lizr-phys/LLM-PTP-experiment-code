"""Fixed-AS+AV activation diagnostic; not a static-PAISE scheduling baseline."""
from .ablation_pilot import PilotExecutor
class FixedPimExecutor(PilotExecutor):
    def choose(self,layer,name,context):
        inp,out,service=self.prepare_transforms(name,context)
        predicted=inp.upper_ticks+out.upper_ticks+service
        gpu=self.gpu_attention_cost(name,context).upper_ticks
        self.stats.gpu(name+".decision","scheduler",layer,self.hw.cost(32,8,8,1,descriptor=False))
        return "pim",predicted,gpu,1.0

