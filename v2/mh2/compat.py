"""Provision isolated module trees with UUID-aware physical-index lookups.

The Python wheels and the user's pre-existing environments stay untouched.
Correctness requires a single visible GPU which is also the sole system GPU.
"""
from __future__ import annotations
import importlib.metadata as md
from pathlib import Path
import textwrap,sys,shutil,os
from .common import digest,read,write,VERSIONS

def setup(engine):
    assert engine in ('s','v')
    version=VERSIONS[engine]
    name='sglang' if engine=='s' else 'vllm'
    dist=md.distribution(name)
    assert dist.version==version
    root=Path.cwd()
    src=Path(dist.locate_file(name)).resolve()
    dest=root/('compat-'+engine)/name
    assert src.is_relative_to((root/('env'+engine)).resolve())
    assert not dest.parent.is_symlink()
    if engine=='v':
        rel='platforms/interface.py'
        code='return int(physical_device_id)'
        reference='physical_device_id'
        logical='device_id'
    else:
        rel='srt/utils/common.py'
        code='return int(device_list[device_idx])'
        reference='device_list[device_idx]'
        logical='device_idx'
    text=(src/rel).read_text()
    matches=[x for x in text.splitlines() if x.strip()==code]
    if len(matches)!=1:raise RuntimeError('wheel differs from expected release')
    old=matches[0]
    indent=old[:len(old)-len(old.lstrip())]
    adapt=f'''if str({reference}).startswith("GPU-"):
    if {logical} != 0 or os.environ.get("CUDA_VISIBLE_DEVICES") != {reference}:
        raise RuntimeError("unexpected CUDA mask")
    import subprocess as _sp
    _ids = _sp.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                           text=True, timeout=4).splitlines()
    if _ids != [{reference}]:
        raise RuntimeError("NVML and CUDA devices differ")
    return 0
'''
    updated=text.replace(old,textwrap.indent(adapt,indent)+old)
    compile(updated,rel,'exec')
    if not dest.exists():
        shutil.copytree(src,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        (dest/rel).write_text(updated)
    assert (dest/rel).read_text()==updated and (src/rel).read_text()==text
    rec=dict(engine=engine,version=version,file=rel,installed=digest(text.encode()),adapted=digest(updated.encode()))
    receipt=root/'logs'/('compat-'+engine+'.json')
    if receipt.exists():assert read(receipt)==rec
    else:write(receipt,rec)
    print(rec,flush=True)
if __name__=='__main__':setup(sys.argv[1])
