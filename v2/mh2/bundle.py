"""Return completed jobs and CPU packets, without logs containing commands or secrets."""
from __future__ import annotations
import hashlib,io,json,os,re,sys,tarfile
from pathlib import Path,PurePosixPath
from .common import *

SAFE_FILES={'job.json','started.json','ready.json','cmd.json','effective.json','batches.jsonl',
            'samples.jsonl','checks.jsonl','cleanup.json','index.json','client.log','manifest.json','engine.txt'}
def name_ok(s):
    return bool(re.fullmatch(r'[a-z0-9-]{2,80}',s))

def cleaned_engine(p):
    result=[]
    for t in p.read_text(errors='replace').splitlines():
        if not re.search(r'load(ing|ed) (model|weights)|attention backend|available kv|kv cache size|cache is disabled|total_num_tokens=|capture cuda|graph capture|exception|error|failed|traceback|chunked prefill|prefix caching|initialized|unsupported|warning|throughput|server started|application startup|server is up|CUDA out of memory',t,re.I): continue
        if re.search(r'auth|key|https?:|password|secret|credential|prompt:|headers|HF_TOKEN|[0-9a-f]{32}\.',t,re.I):continue
        t=re.sub(r'\x1b\[[0-9;]*m','',t)
        t=re.sub(r'GPU-[0-9a-fA-F-]{36}|/(home|mnt|data)/[^ ]+','<local>',t)
        result.append(t[:450])
    return ('\n'.join(result[-400:])+'\n').encode()

def source(root):
    assert root.parent in (Path('runs'),Path('packets')) and name_ok(root.name) and not root.is_symlink()
    if root.parent==Path('runs'):
        assert (root/'cleanup.json').is_file()
    else:assert (root/'index.json').is_file()
    for p in sorted(root.iterdir()):
        if p.is_symlink() or not p.is_file():continue
        if p.name in SAFE_FILES or (root.parent==Path('packets') and re.fullmatch('[a-z0-9-]+[.]json[.]gz',p.name)):
            yield p.name,p.read_bytes()
        if p.name=='engine.raw':yield 'engine.txt',cleaned_engine(p)

def pack(roots,stream):
    with tarfile.open(fileobj=stream,mode='w|gz') as tf:
        def send(name,b):
            item=tarfile.TarInfo(str(name))
            item.size=len(b)
            item.mode=0o600
            tf.addfile(item,io.BytesIO(b))
        for root in roots:
            manifest={}
            for fname,raw in source(root):
                if b'Bearer ' in raw or re.search(rb'[a-f0-9]{32}[.][a-zA-Z0-9_-]{12,}',raw):raise ValueError('unsafe file')
                manifest[fname]=digest(raw)
                send(root/fname,raw)
            send(root/'receipt.json',encoded(manifest)+b'\n')

def unpack(stream,roots,dest):
    names={str(r):{} for r in roots}
    with tarfile.open(fileobj=stream,mode='r|gz') as tf:
        for item in tf:
            p=Path(item.name)
            assert (item.isfile() and str(p.parent) in names and item.size<150_000_000
                    and (p.name in SAFE_FILES or p.name=='receipt.json' or re.fullmatch('[a-z0-9-]+[.]json[.]gz',p.name)))
            raw=tf.extractfile(item).read()
            assert len(raw)==item.size
            d=names[str(p.parent)]
            assert p.name not in d
            d[p.name]=raw
    for k,d in names.items():
        receipt=json.loads(d['receipt.json'])
        assert receipt=={n:digest(b) for n,b in d.items() if n!='receipt.json'}
        path=dest/k
        path.mkdir(exist_ok=True,parents=True,mode=0o700)
        for n,b in d.items():
            if (path/n).exists():
                assert (path/n).read_bytes()==b
            else:
                with (path/n).open('xb') as f:f.write(b)
        print(k,len(receipt),sum(len(b) for b in d.values()),digest(receipt)[:12],flush=True)

if __name__=='__main__':
    os.umask(0o077)
    which=sys.argv[1]
    paths=[Path(p) for p in sys.argv[2:]]
    assert all(p.parent in (Path('packets'),Path('runs')) and name_ok(p.name) for p in paths)
    if which=='pack':pack(paths,sys.stdout.buffer)
    elif which=='unpack':unpack(sys.stdin.buffer,paths,Path('night'))
    else:sys.exit(2)
