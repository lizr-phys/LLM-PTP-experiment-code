"""Install only the two hash-matched public inputs already present on Windows."""
import sys,hashlib,gzip,base64,io,tarfile
from pathlib import Path
from csv import DictReader
ROOT=Path.home()/'data/azure-llm-trace-2023'
SOURCES={'code':('54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6',8819),
         'conv':('2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8',19366)}
def filename(tag):return f'AzureLLMInferenceTrace_{tag}.csv'
def raw(tag):
    p=ROOT/filename(tag)
    x=p.read_bytes()
    assert hashlib.sha256(x).hexdigest()==SOURCES[tag][0]
    return x
if __name__=='__main__':
    if '--install' in sys.argv:
        data=base64.b64decode(sys.stdin.buffer.read())
        with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as tar:
            parts={k:tar.extractfile(filename(k)).read() for k in SOURCES}
            assert len(tar.getmembers())==2
        assert all(hashlib.sha256(parts[k]).hexdigest()==v[0] for k,v in SOURCES.items())
        ROOT.mkdir(parents=False,exist_ok=True)
        for k,data in parts.items():
            p=ROOT/filename(k)
            if not p.exists():
                with p.open('xb') as f:f.write(data)
    for k in SOURCES:
        data=raw(k)
        assert len(list(DictReader(io.StringIO(data.decode()))))==SOURCES[k][1]
        print(k,len(data),hashlib.sha256(data).hexdigest())
