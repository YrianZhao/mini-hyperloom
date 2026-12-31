"""Small Qwen3 CPU forward pass. Runs under host_guard only, no public server."""
from __future__ import annotations
import os,time,importlib.metadata as md
from pathlib import Path
from .common import *
from .workload import read_pack

def dispatch():
    assert os.environ['SGLANG_USE_CPU_ENGINE']=='1' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert len(os.sched_getaffinity(0))==3 and os.nice(0)>=10
    out=Path(os.environ['MH2_OUT']);j=read(out/'job.json')
    assert j['tag']==out.name and j['kind'] in ('probe','actual')
    assert md.version('sglang')==VERSIONS['s']
    import torch
    torch.set_num_threads(3)
    assert not torch.cuda.is_available()
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.server_args import ServerArgs
    port=int(os.environ['MH2_PORT'])
    assert j.get('size','17') in ('17','8')
    model=MODEL[j.get('size','17')]
    cfg=dict(model_path=str((Path('models')/model).absolute()),dtype='float32',device='cpu',
        attention_backend='torch_native',sampling_backend='pytorch',tp_size=1,context_length=2048,
        max_running_requests=4,max_total_tokens=8192,mem_fraction_static=.40,chunked_prefill_size=512,
        enable_cache_report=True,disable_radix_cache=False,disable_cuda_graph=True,
        disable_piecewise_cuda_graph=True,disable_overlap_schedule=True,log_level='warning',
        skip_server_warmup=True,nccl_port=port,dist_init_addr='127.0.0.1:'+str(port),host='127.0.0.1')
    if j['tag']=='host8diag':
        assert j['kind']=='probe' and j['size']=='8' and j['static']==.68
        cfg.update(mem_fraction_static=j['static'])
    if j['kind']=='actual':
        pt=j['config']
        assert pt['seqs']==8 and pt['chunk'] in (256,1024)
        assert pt['cap'] in (2,4,6) and pt['cache'] in (0,1)
        cfg.update(max_running_requests=pt['seqs'],chunked_prefill_size=pt['chunk'],disable_radix_cache=not pt['cache'])
    args=ServerArgs(**cfg)
    actual={k:getattr(args,k) for k in cfg if k not in ('model_path','dist_init_addr','host','nccl_port')}
    actual.update(model=model,version=md.version('sglang'),torch=torch.__version__,workers=len(os.sched_getaffinity(0)))
    write(out/'settings.json',actual)
    assert actual['device']=='cpu' and actual['attention_backend']=='torch_native'
    if j['kind']=='probe':
        work=Path('packets/smoke17')
        b=read_pack(work/'id-smoke-901.json.gz')
        assert digest(b)==j['batch']
        groups=[[b['requests'][idx] for idx in z] for z in [[0],[1,2]]]
    else:
        from .host_pack import entries,ordering
        assert all(actual[k]==cfg[k] for k in ('max_running_requests','disable_radix_cache','chunked_prefill_size','dtype'))
        if j.get('catalog')=='fresh17':
            from .fresh_pack import worker_inputs
            groups=worker_inputs(j)
        elif j.get('catalog')=='stress17':
            from .stress_design import worker_inputs
            groups=worker_inputs(j)
        else:
            folder=Path('packets/host17')
            assert digest(read(folder/'index.json'))==j['index_sha']
            rows=entries(folder,j['split'],j['seed'])
            groups=[entries(folder,'warm',2001)]+[[rows[i] for i in z] for z in ordering(rows,pt)]
        assert digest([[r['h'] for r in g] for g in groups])==j['ordered']

    start=stamp()
    with Engine(server_args=args) as eng:
        begun=stamp()
        print('ready',round(begun-start,2),flush=True)
        for i,qs in enumerate(groups):
            t0=stamp()
            reply=eng.generate(input_ids=[q['ids'] for q in qs],
                               sampling_params=dict(temperature=0,max_new_tokens=16))
            t1=stamp()
            if isinstance(reply,dict):reply=[reply]
            assert len(reply)==len(qs)
            items=[]
            for req,x in zip(qs,reply):
                info=x['meta_info']
                items.append(dict(slot=req.get('slot'),id=req['id'],h=req['h'],truth=req['truth'],text=x['text'],ids=x.get('output_ids'),
                    stop=info.get('finish_reason'),prompt=info.get('prompt_tokens'),out=info.get('completion_tokens'),
                    cached=info.get('cached_tokens')))
            row(out/'groups.jsonl',dict(index=i,begin=t0,end=t1,items=items))
            print('test',i,len(items),'elapsed',round(t1-t0,3),flush=True)
        assert not torch.cuda.is_initialized()
        write(out/'completed.json',dict(load=start,ready=begun,last=stamp(),cuda=False))
if __name__=='__main__':dispatch()
