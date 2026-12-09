"""Run via gem5.opt; functional NumPy comes from the existing reference environment."""
import site,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
site.addsitedir("/home/lizr/software/venvs/research-base/lib/python3.14/site-packages")
sys.path.insert(0,str(root/"src"))
from paise.experiment import main
main(sys.argv[1:])
