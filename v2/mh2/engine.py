"""Local-only engine entrypoints and resolved argument receipts."""
from __future__ import annotations
import os,sys,runpy,importlib.metadata
from pathlib import Path
from .common import MODEL,PROFILES,read,write

def capture_v(out):
    from vllm.engine.arg_utils import EngineArgs
    original=EngineArgs.create_engine_config
    def record(self,*args,**kwargs):
        cfg=original(self,*args,**kwargs)
        s=cfg.scheduler_config
        c=cfg.cache_config
        m=cfg.model_config
        p=cfg.parallel_config
        write(out/'effective.json',dict(backend='vllm',tp=p.tensor_parallel_size,dtype=str(m.dtype),
              maxlen=m.max_model_len,seq=s.max_num_seqs,prefill=s.max_num_batched_tokens,
              chunked=getattr(s,'chunked_prefill_enabled',getattr(s,'enable_chunked_prefill',None)),
              eager=m.enforce_eager,cache=c.enable_prefix_caching,fraction=c.gpu_memory_utilization,
              block_size=c.block_size,version=importlib.metadata.version('vllm')))
        return cfg
    EngineArgs.create_engine_config=record

def capture_s(out):
    from sglang.srt.server_args import ServerArgs
    original=ServerArgs.__post_init__
    def record(self,*args,**kwargs):
        original(self,*args,**kwargs)
        self.api_key=os.environ['VLLM_API_KEY']
        write(out/'effective.json',dict(backend='sglang',tp=self.tp_size,dtype=str(self.dtype),
               maxlen=self.context_length,seq=self.max_running_requests,prefill=self.chunked_prefill_size,
               eager=self.disable_cuda_graph,cache=not self.disable_radix_cache,fraction=self.mem_fraction_static,
               attention_backend=self.attention_backend,page_size=self.page_size,
               no_piecewise=self.disable_piecewise_cuda_graph,cache_report=self.enable_cache_report,
               version=importlib.metadata.version('sglang')))
    ServerArgs.__post_init__=record

def options(job,port):
    e=job['engine']
    model=str((Path('models')/MODEL[job['size']]).absolute())
    seq,pref,cache=PROFILES[job['profile']]
    common=['--host','127.0.0.1','--port',str(port),'--served-model-name','pilot',
            '--dtype','bfloat16']
    if e in ('p','v'):
        mod='vllm.entrypoints.openai.api_server'
        args=common+['--model',model,'--max-model-len','5120','--enforce-eager','--generation-config','vllm',
             '--gpu-memory-utilization','0.70','--max-num-seqs',str(seq),'--max-num-batched-tokens',str(pref),
             '--enable-chunked-prefill','--disable-uvicorn-access-log',
             '--enable-prefix-caching' if cache else '--no-enable-prefix-caching']
        if e=='v':args+=['--attention-backend','FLASH_ATTN','--enable-prompt-tokens-details']
    elif e=='s':
        mod='sglang.launch_server'
        args=common+['--model-path',model,'--context-length','5120','--disable-cuda-graph',
              '--mem-fraction-static','0.70','--max-running-requests',str(seq),'--chunked-prefill-size',str(pref),
              '--attention-backend','triton','--sampling-backend','pytorch','--enable-metrics',
              '--enable-cache-report','--disable-piecewise-cuda-graph']
        if not cache:args+=['--disable-radix-cache']
    else:raise ValueError('invalid engine')
    return mod,args

def main():
    out=Path(os.environ['MH2_OUT'])
    job=read(out/'job.json')
    mod,args=options(job,os.environ['MH2_PORT'])
    write(out/'cmd.json',dict(module=mod,options=[x if not x.startswith('/') else Path(x).name for x in args]))
    if job['engine']=='s':capture_s(out)
    else:capture_v(out)
    sys.argv=[mod]+args
    runpy.run_module(mod,run_name='__main__',alter_sys=True)

if __name__=='__main__':main()
