"""Pilot only. Private copy for UUID-aware NVML lookup in vLLM 0.10.2."""
from pathlib import Path
import shutil,sys,os,importlib.metadata
from .common import digest,write

if __name__=='__main__':
    assert importlib.metadata.version('vllm')=='0.10.2'
    base=Path.cwd()
    package=Path(importlib.metadata.distribution('vllm').locate_file('vllm')).resolve()
    dest=base/'overlay'/'vllm'
    assert not dest.exists() and not dest.parent.is_symlink()
    shutil.copytree(package,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    f=dest/'platforms/interface.py'
    text=f.read_text()
    old='            return int(physical_device_id)'
    assert text.count(old)==1
    new='''            if physical_device_id.startswith("GPU-"):
                import subprocess as _sp
                _ids = _sp.check_output(["nvidia-smi", "--query-gpu=uuid",
                        "--format=csv,noheader"], text=True, timeout=4).splitlines()
                if _ids != [physical_device_id] or device_id != 0:
                    raise RuntimeError("Unverified mapping to NVML index")
                return 0
''' + old
    f.write_text(text.replace(old,new))
    assert (package/'platforms/interface.py').read_text()==text
    data=dict(original=digest(text.encode()),private=digest(f.read_bytes()))
    write(base/'logs/legacy.json',data)
    print(data)
