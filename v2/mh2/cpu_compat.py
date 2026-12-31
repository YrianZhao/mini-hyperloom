"""Strictly scoped vLLM 0.20.2 CPU-only teardown fix, in an isolated copy."""
from __future__ import annotations
from pathlib import Path
import importlib.metadata as md,os,shutil
from .common import read,write,digest
NAME='v1/worker/gpu_model_runner.py'
RELEASE='0.20.2+cpu'
ORIGINAL='d71f4eb4547717a26a893d46d1dcb877731f9f5cba1de2f65376d24a6f95221f'
def adapt(source):
    assert digest(source.encode())==ORIGINAL
    start=source.index('    def _cleanup_profiling_kv_cache(self) -> None:')
    end=source.index('\n    @',start)
    method=source[start:end]
    for func in ('synchronize','empty_cache'):
        line=f'        torch.accelerator.{func}()'
        assert method.count(line)==1
        method=method.replace(line,"        if torch.device(self.device).type != 'cpu':\n    "+line)
    modified=source[:start]+method+source[end:]
    compile(modified,NAME,'exec')
    return modified
def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and md.version('torch')=='2.11.0+cpu'
    assert md.version('vllm')==RELEASE
    original=Path(md.distribution('vllm').locate_file('vllm')).resolve()
    assert original.is_relative_to(Path('envc').resolve())
    target=Path('compat-c')/'vllm'
    old=(original/NAME).read_text();new=adapt(old)
    if not target.exists():
        shutil.copytree(original,target,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        (target/NAME).write_text(new)
    assert (target/NAME).read_text()==new and (original/NAME).read_text()==old
    record=dict(file=NAME,engine='vllm-cpu',version=RELEASE,installed=ORIGINAL,adapted=digest(new.encode()),
            method='_cleanup_profiling_kv_cache',changed=['torch.accelerator.synchronize','torch.accelerator.empty_cache'])
    f=Path('logs/compat-c.json')
    if f.exists():assert read(f)==record
    else:write(f,record)
    print('private CPU shutdown fix',digest(record),flush=True)
if __name__=='__main__':prepare()
