import ast,json,math,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_r2c2_closedloop as base
class PeriodPolicy(unittest.TestCase):
 def check(self,as_cycle,av_cycle,expected,attempted=None):
  with tempfile.TemporaryDirectory(prefix='reference-policy-unit-',dir=ROOT/'.work') as name:
   out=Path(name);cell=out/'synthetic';cell.mkdir()
   with (cell/'observations.csv').open('w',newline='') as f:
    w=base.csv.DictWriter(f,fieldnames=['operator','actual_ticks']);w.writeheader()
    for i in range(40):
     for op,cycle in [('AS',as_cycle),('AV',av_cycle)]:w.writerow(dict(operator=op,actual_ticks=cycle[i%len(cycle)]))
   node=next(n for n in ast.walk(ast.parse((ROOT/'scripts/run_r2c2_closedloop_resources.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='aligned_design')
   scope=dict(base=base,math=math,out=out,key='synthetic-unit',attempted=attempted or set(),queue=[40,160,1280])
   exec(compile(ast.Module(body=[node],type_ignores=[]),'<period-policy-unit>','exec'),scope)
   actual=scope['aligned_design'](cell,{})
   self.assertEqual(actual,expected)
   if expected:
    meta=json.loads(next((out/'period-calibration-plans').glob('*.json')).read_text())
    quarter=meta['target_quarter_length']
    for cycle in (as_cycle,av_cycle):
     means=[sum(cycle[(offset+i)%len(cycle)] for i in range(quarter))/quarter for offset in range(len(cycle))]
     self.assertEqual(max(means),min(means))
 def test_seven_and_constant(self):self.check(list(range(1,8)),[5],56)
 def test_lcm_independent_phase(self):self.check(list(range(1,8)),list(range(1,6)),140)
 def test_nonperiodic(self):self.check(list(range(1,41)),list(range(41,81)),None)
 def test_insufficient_repetitions(self):self.check(list(range(1,15)),list(range(1,15)),None)
 def test_no_repeat_failed_design(self):self.check(list(range(1,8)),[5],None,{56})
if __name__=='__main__':unittest.main()
