"""Same batch, initial context and KV capacity in both decoder shapes. Keep all other points."""
import sys,importlib.util
from pathlib import Path
PAIRED=[('llama2_7b',b,c,1024) for b in (1,4) for c in (128,512)]
def collect(items):
    path=Path(__file__).resolve().with_name('coverage.py')
    sp=importlib.util.spec_from_file_location('aux_coverage',path)
    module=importlib.util.module_from_spec(sp);sp.loader.exec_module(module)
    module.ADDITIONAL=items
    module.run()
if __name__=='__main__':
    collect(PAIRED if len(sys.argv)==1 else {'one':PAIRED[-1:],'two':PAIRED[:3]}[sys.argv[1]])
