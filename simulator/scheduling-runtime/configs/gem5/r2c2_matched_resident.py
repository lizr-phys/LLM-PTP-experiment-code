import site,sys,os
from pathlib import Path
import m5
root=Path(__file__).resolve().parents[2]
site.addsitedir("/home/lizr/software/venvs/research-base/lib/python3.14/site-packages")
sys.path[:0]=[str(root/"src"),str(root/"tests"),str(root/"scripts")]
from dla_profile_cache import install
install(root,os.environ["PAISE_DLA_PROFILE_CACHE"],Path(m5.options.outdir)/"dla-cache-audit.json")
from paise.r2c2_matched_resident import run
run(sys.argv[1:])
