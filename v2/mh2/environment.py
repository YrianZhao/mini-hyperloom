"""CPU-only fingerprint. Keep package and model identity, never host or credentials."""
from __future__ import annotations
import importlib.metadata as md
import os,sys,platform,shutil
from pathlib import Path
from .common import *
from .fetch import check
def info(engine):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    versions={p.metadata['Name'].lower():p.version for p in md.distributions() if p.metadata.get('Name')}
    module='sglang' if engine=='s' else 'vllm'
    assert versions[module]==VERSIONS[engine],module
    manifest=dict(engine=engine,python=platform.python_version(),kernel=platform.release(),
            platform=platform.machine(),packages=versions,nvcc=bool(shutil.which('nvcc')),
            dev_shm_gb=round(shutil.disk_usage('/dev/shm').total/2**30,2))
    for package in ('vllm','torch','sglang','transformers','sglang-kernel','sgl-kernel','nvidia-ml-py','aiohttp','tokenizers'):
        if package in versions:print(package,versions[package])
    receipt=Path('logs')/('env-'+engine+'.json')
    if receipt.exists():assert read(receipt)==manifest
    else:write(receipt,manifest)
    print('manifest',len(versions),digest(manifest),flush=True)
def verify(size):
    spec=read('night/weights/'+size+'.json')
    assert spec['name']==MODEL[size]
    p=Path('models')/spec['name']
    progress={}
    expected=set(spec['files'])
    for f,r in sorted(spec['files'].items()):
        assert (p/f).is_file() and check(p/f,r),f
        progress[f]=r['sha256']
        print(f,'ok',flush=True)
    assert {x.name for x in p.glob('*.safetensors')}=={x for x in expected if x.endswith('.safetensors')}
    assert set(read(p/'model.safetensors.index.json')['weight_map'].values())=={x for x in expected if x.endswith('.safetensors')}
    manifest=dict(name=spec['name'],revision=spec['revision'],manifest=digest(spec),files=progress)
    receipt=Path('logs')/('weights-'+size+'.json')
    if receipt.exists():assert read(receipt)==manifest
    else:write(receipt,manifest)
    print('verified',len(progress),spec['name'],flush=True)
if __name__=='__main__':
    assert len(sys.argv)==3
    cmd,val=sys.argv[1:]
    if cmd=='verify':verify(val)
    elif cmd=='env':info(val)
    else:sys.exit(1)
