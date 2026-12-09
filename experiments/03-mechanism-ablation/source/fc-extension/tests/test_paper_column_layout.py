"""Paper-capacity invariant and independent column-fold numerical reference."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from paise.layout import Layout,ColumnSequentialLayout
class ColumnLayoutTests(unittest.TestCase):
 def test_paper_unit_capacity(self):
  one=ColumnSequentialLayout(16,64,1024,64,1)
  batch4=ColumnSequentialLayout(48,64,1024,64,1)
  self.assertEqual((one.physical_rows,one.physical_cols),(4096,256))
  self.assertEqual((batch4.physical_rows,batch4.physical_cols),(3*4096,256))
  self.assertEqual(batch4.image.size,48*64*1024)
 def test_pack_update_reduce(self):
  rng=np.random.default_rng(7)
  layout=ColumnSequentialLayout(3,65,520,64,1)
  data=rng.integers(-3,4,(3,65,520)).astype(np.float16)/128
  query=rng.integers(-2,3,(3,520)).astype(np.float16)/8
  layout.pack(data)
  np.testing.assert_array_equal(layout.unpack(),data)
  for position in [15,16,255,256,511,519]:
   new=rng.integers(-3,4,(3,65)).astype(np.float16)/128
   words,masks,payload=layout.v_update(position,new);data[:,:,position]=new
   self.assertEqual(len(words),3*65)
   self.assertTrue(all(mask!=65535 for mask in masks))
   np.testing.assert_array_equal(layout.unpack(),data)
  row_inputs=np.repeat(layout.inputs(query),64,axis=0).astype(np.float32)
  partial=np.zeros((layout.physical_rows,16),np.float16)
  for lane in range(16):
   partial[:,lane]=(layout.image[:,lane::16].astype(np.float32)*row_inputs[:,lane::16]).sum(axis=1)
  got=layout.reduce(partial.view(np.uint16))
  expected=np.einsum("mrc,mc->mr",data.astype(np.float32),query.astype(np.float32))
  np.testing.assert_allclose(got,expected,rtol=0,atol=.001)
if __name__=="__main__":unittest.main()
