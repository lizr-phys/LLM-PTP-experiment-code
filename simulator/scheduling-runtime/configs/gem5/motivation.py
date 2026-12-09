"""Additional offline experiments; uses the unchanged existing PIM bridge."""
import site,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
site.addsitedir("/home/lizr/software/venvs/research-base/lib/python3.14/site-packages")
sys.path.insert(0,str(root/"src"));sys.path.insert(0,str(root/"tests"))
from paise.motivation_worker import main
main(sys.argv[1:])
