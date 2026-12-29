"""Safetensors parser rejects malformed layout; paper geometry remains reversible."""
import json,struct,sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from paise.pretrained import SafeTensorFile,pretokenize
class ReaderTests(unittest.TestCase):
 def test_known_tensor(self):
  with tempfile.TemporaryDirectory(dir=ROOT/".work") as d:
   path=Path(d)/"tiny.safetensors"
   h=json.dumps({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}).encode()
   path.write_bytes(struct.pack("<Q",len(h))+h+struct.pack("<ffff",1.,-2.,3.,4.))
   np.testing.assert_array_equal(SafeTensorFile(path).get("w"),[[1,-2],[3,4]])
 def test_bad_offsets(self):
  with tempfile.TemporaryDirectory(dir=ROOT/".work") as d:
   path=Path(d)/"bad.safetensors"
   h=json.dumps({"w":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}).encode()
   path.write_bytes(struct.pack("<Q",len(h))+h+bytes(8))
   with self.assertRaises(ValueError):SafeTensorFile(path)
 def test_pretoken_pattern(self):
  self.assertEqual(pretokenize("I'm  ready\n next"),["I","'m"," "," ready","\n"," next"])
  self.assertEqual(pretokenize("\u4f60\u597d \uff11\uff12 café!"),["\u4f60\u597d"," \uff11\uff12"," café","!"])
if __name__=="__main__":unittest.main()
