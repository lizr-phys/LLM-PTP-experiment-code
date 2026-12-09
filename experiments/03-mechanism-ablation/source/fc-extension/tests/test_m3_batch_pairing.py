"""B2 ownership and nonzero update reversibility for the existing M3 layouts."""
import unittest
import numpy as np
from paise.layout import Layout,ColumnSequentialLayout
from paise.layout_diagnostic import BalancedKLayout,BalancedVLayout,valid_histogram
class M3BatchTests(unittest.TestCase):
 def test_both_requests_have_independent_nonzero_KV_updates(self):
  for cls,kind in [(Layout,"k"),(BalancedKLayout,"k"),(ColumnSequentialLayout,"v"),(BalancedVLayout,"v")]:
   shape=(24,1024,64) if kind=="k" else (24,64,1024)
   l=cls(*shape,64,4 if kind=="k" else 1)
   values=(np.arange(24*64).reshape(24,64)%29+1).astype(np.float16)
   for position in [31,255,512,514]:
    words,masks,data=(l.k_update(position,values) if kind=="k" else l.v_update(position,values))
    self.assertEqual(len(words),len(set(words)))
    restored=l.unpack()
    got=restored[:,position,:] if kind=="k" else restored[:,:,position]
    np.testing.assert_array_equal(got,values)
    self.assertTrue(np.count_nonzero(got[:12]) and np.count_nonzero(got[12:]))
 def test_address_histogram_counts_both_requests_and_retains_bytes(self):
  for cls,kind in [(Layout,"k"),(BalancedKLayout,"k"),(ColumnSequentialLayout,"v"),(BalancedVLayout,"v")]:
   shape=(24,1024,64) if kind=="k" else (24,64,1024)
   l=cls(*shape,64,4 if kind=="k" else 1)
   hist=valid_histogram(l,kind,515)
   self.assertEqual(int(hist.sum()),2*12*515*64*2)
   self.assertGreater(np.count_nonzero(hist),0)
if __name__=="__main__":unittest.main()
