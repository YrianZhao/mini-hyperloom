"""Offline CPU-only vLLM entry, same item order and synchronous delivery contract."""
from __future__ import annotations
import importlib.metadata as md,os,time
from .common import *
from .host_pack import entries,ordering
from .workload import read_pack

def produce(j):
    if j['kind']=='probe':
        b=read_pack(Path('packets/smoke17/id-smoke-901.json.gz'))
        assert j['batch']==digest(b)
        return [b['requests'][:1],b['requests'][1:3]]
    assert j['kind']=='actual'
    if j.get('catalog')=='fresh17':
        from .fresh_pack import worker_inputs
        return worker_inputs(j)
    if j.get('catalog')=='stress17':
        from .stress_design import worker_inputs
        return worker_inputs(j)
    folder=Path('packets/host17')
    assert digest(read(folder/'index.json'))==j['index_sha']
    rows=entries(folder,j['split'],j['seed'])
    groups=[entries(folder,'warm',2001)]+[[rows[i] for i in z] for z in ordering(rows,j['config'])]
    assert digest([[x['h'] for x in group] for group in groups])==j['ordered']
    return groups
def dispatch():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ.get('SGLANG_USE_CPU_ENGINE') is None
    assert len(os.sched_getaffinity(0))==3 and os.nice(0)>=10
    out=Path(os.environ['MH2_OUT']);j=read(out/'job.json')
    assert j['tag']==out.name and j['worker']=='v'
    assert md.version('vllm')==VERSIONS['v']+'+cpu'
    import torch
    torch.set_num_threads(3)
    assert not torch.cuda.is_available() and torch.version.cuda is None
    from vllm.platforms import current_platform
    assert current_platform.is_cpu()
    from vllm import LLM,SamplingParams
    groups=produce(j)
    v=j.get('config',dict(seqs=8,chunk=1024,cache=1,cap=2))
    assert v['seqs']==8 and v['cap'] in (2,4,6) and v['chunk'] in (256,1024) and v['cache'] in (0,1)
    assert j.get('size','17') in ('17','8')
    model=MODEL[j.get('size','17')]
    args=dict(model=str((Path('models')/model).absolute()),dtype='float32',tensor_parallel_size=1,
            max_model_len=2048,max_num_seqs=v['seqs'],enable_prefix_caching=bool(v['cache']),
            max_num_batched_tokens=v['chunk'],enable_chunked_prefill=True,generation_config='vllm',
            block_size=32,num_gpu_blocks_override=256,kv_cache_memory_bytes=2*2**30,
            enforce_eager=True,disable_custom_all_reduce=True,disable_log_stats=True,seed=1901)
    start=stamp()
    eng=LLM(**args)
    try:
        cfg=eng.llm_engine.vllm_config
        m=cfg.model_config;c=cfg.cache_config;s=cfg.scheduler_config
        report=dict(device=str(cfg.device_config.device_type),model=model,dtype=str(m.dtype),
            tp_size=cfg.parallel_config.tensor_parallel_size,context_length=m.max_model_len,
            version=md.version('vllm'),torch=torch.__version__,workers=len(os.sched_getaffinity(0)),
            max_running_requests=s.max_num_seqs,batched_tokens=s.max_num_batched_tokens,
            chunked=s.enable_chunked_prefill,block_size=c.block_size,blocks=c.num_gpu_blocks_override,
            cache=c.enable_prefix_caching,enforce_eager=m.enforce_eager,async_schedule=s.async_scheduling,
            backend='cpu',threads=torch.get_num_threads())
        write(out/'settings.json',report)
        assert report['dtype']=='torch.float32' and report['device']=='cpu' and report['tp_size']==1
        assert report['batched_tokens']==v['chunk'] and report['max_running_requests']==v['seqs']
        assert report['cache']==bool(v['cache']) and report['block_size']==32 and report['blocks']==256
        assert report['chunked'] and report['enforce_eager'] and not report['async_schedule']
        sp=SamplingParams(temperature=0,max_tokens=16)
        begun=stamp()
        print('ready',round(begun-start,2),flush=True)
        for i,qs in enumerate(groups):
            t0=stamp()
            reply=eng.generate([{'prompt_token_ids':q['ids']} for q in qs],sampling_params=sp,use_tqdm=False)
            t1=stamp()
            assert len(reply)==len(qs)
            items=[]
            for req,x in zip(qs,reply):
                assert list(x.prompt_token_ids)==req['ids'] and x.finished and len(x.outputs)==1
                answer=x.outputs[0]
                items.append(dict(slot=req.get('slot'),id=req['id'],h=req['h'],truth=req['truth'],text=answer.text,
                        ids=list(answer.token_ids),stop=dict(type=answer.finish_reason),prompt=len(x.prompt_token_ids),
                        out=len(answer.token_ids),cached=x.num_cached_tokens))
            row(out/'groups.jsonl',dict(index=i,begin=t0,end=t1,items=items))
            print('test',i,len(items),'elapsed',round(t1-t0,3),flush=True)
        assert not torch.cuda.is_initialized()
        write(out/'completed.json',dict(load=start,ready=begun,last=stamp(),cuda=False))
    finally:
        eng.llm_engine.engine_core.shutdown()
if __name__=='__main__':dispatch()
