import site,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
site.addsitedir("/home/lizr/software/venvs/research-base/lib/python3.14/site-packages")
sys.path[:0]=[str(root/"src"),str(root/"tests")]
from paise.r2c2_closedloop import run
run(sys.argv[1:])
