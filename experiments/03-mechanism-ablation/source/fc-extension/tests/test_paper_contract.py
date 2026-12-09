"""Independent paper-equation arithmetic and Fig13 bit-position fixtures."""
import random,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.paper import PaperCoefficients,algorithm1,aquabolt_address,decode_aquabolt
from paise.paper import attention_experiment_plan
from paise.layout import Layout,ColumnSequentialLayout
from paise.hardware import Hardware
from paise.model import SPECS

class PaperContract(unittest.TestCase):
    def test_equation_fc(self):
        # Hand calculation: .5*10*2*8 - .25*8 - .125*(16-8) =77.
        c=PaperCoefficients(.5,.125,.25,"synthetic algebra fixture only")
        r=algorithm1("projection",2,4,4,4,2,12,10,20,c)
        self.assertEqual(r["incentive"],77)
        self.assertEqual(r["resource"],"pim")
    def test_equation_attention(self):
        # .5*10*2*3*(8/2) - .25*(8/2) - .125*(16-8/2)=117.5.
        c=PaperCoefficients(.5,.125,.25,"synthetic algebra fixture only")
        r=algorithm1("attention_scores",2,4,4,4,2,3,10,20,c)
        self.assertEqual(r["incentive"],117.5)
        self.assertEqual(r["source_line"],22)
    def test_no_incentive_stays_gpu(self):
        c=PaperCoefficients(0,0,0,"synthetic boundary fixture")
        self.assertEqual(algorithm1("qkv",2,4,4,4,2,12,10,20,c)["resource"],"gpu")
        with self.assertRaises(ValueError):PaperCoefficients(1,0,0,"")
        self.assertEqual(algorithm1("qkv",2,4,4,4,2,12,20,20,c)["resource"],"gpu")
    def test_fig13_individual_bits(self):
        # Golden physical positions read from the figure, not from the encoder.
        cases=[("rank",1,34),("row",1,20),("row",8192,33),
               ("channel",1,6),("channel",2,8),("channel",32,12),
               ("bank",1,13),("bank",2,16),("bank",4,14),("bank",8,15),
               ("column",1,5),("column",2,7),("column",4,17),("column",16,19),
               ("offset",1,0),("offset",16,4)]
        for name,value,bit in cases:
            fields=dict(channel=0,rank=0,bank=0,row=0,column=0,offset=0)
            fields[name]=value
            self.assertEqual(aquabolt_address(**fields),1<<bit)
    def test_round_trip(self):
        rng=random.Random(7)
        for _ in range(4096):
            values=dict(channel=rng.randrange(64),rank=rng.randrange(2),
                        bank=rng.randrange(16),row=rng.randrange(16384),
                        column=rng.randrange(32),offset=rng.randrange(32))
            self.assertEqual(decode_aquabolt(aquabolt_address(**values)),values)
    def test_explicit_paper_arm(self):
        spec=SPECS["gpt2_small"];hw=Hardware(ROOT/"configs/hardware/baseline.json")
        layouts={"qkv":Layout(1,2304,768,64,1),
                 "attention_scores":Layout(12,1024,64,64,4),
                 "attention_values":ColumnSequentialLayout(12,64,1024,64,1)}
        for policy,names in [("as_only",{"attention_scores"}),
                             ("as_av",{"attention_scores","attention_values"})]:
            result=attention_experiment_plan(spec,hw,layouts,policy)
            for layer in result["plan"].values():
                self.assertEqual({k for k,v in layer.items() if v=="pim"},names)
            self.assertFalse(result["paper_hardware_matched"])

if __name__=="__main__":unittest.main()
