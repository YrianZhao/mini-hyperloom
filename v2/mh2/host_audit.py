"""CPU receipt, input lineage, critical path and priority checks."""
from __future__ import annotations
from collections import Counter
from statistics import mean,stdev
from .host_design import *
from .lineage import versions
from .measure import lines,export,check_receipt
from .workload import read_pack
from .inventory import local

def result(tag):
    d=BASE/'host'/tag
    doc=read(d/'hash.json')
    assert all(Path(f).name==f and not (d/f).is_symlink() for f in doc['files'])
    assert digest({k:(d/k).read_text() for k in doc['files']})==doc['sha256']
    j=read(d/'job.json')
    assert j==read(BASE/'plans'/(tag+'.json')) and j['tag']==tag
    rec=read(d/'receipt.json')
    assert rec['worker']==tag and rec['cleanup']['remaining']==0 and rec.get('port_closed',True)
    assert rec['end']<GPU_STOP and (rec.get('after') or {}).get('t',0)<TERMINATE
    vcpu=j.get('worker')=='v'
    large=j.get('size')=='8'
    if large and 'begin' in rec:
        assert j['weight_spec']==digest(read(BASE/'weights/8.json')) and j['timeout']==890
        assert rec['weight_record']==digest(read(BASE/'env/primary-weights-8.json')) and rec['reserve']==49
    info=dict(tag=tag,engine='v' if vcpu else 's',kind=j['kind'],ok=rec['ok'],begin=rec.get('begin'),end=rec['end'],
        entered=rec['entered'],source=doc['sha256'],port_closed=rec.get('port_closed'),remaining=0,
        elapsed=rec['end']-rec.get('begin',rec['end']),pressure=rec.get('error'),seed=j.get('seed'),split=j.get('split'),
        cid=j.get('cid'),config=j.get('config'))
    info['size']=j.get('size','17')
    if 'begin' in rec and rec['ok']:
        audit=rec.get('exceptions')
        if audit is None:
            scan=read(BASE/'env/primary-host-scan.json')[tag]
            assert scan['receipt']==digest(rec) and len(scan['log'])==64
            audit=scan['exceptions']
        assert len(audit)==3
        if tag=='hostvprobe1':
            assert audit['Traceback (most recent call last):']==audit['RuntimeError: Cannot access accelerator device']==1
        else:assert not any(audit.values())
        info['traceback_count']=audit['Traceback (most recent call last):']
    if vcpu and tag=='hostvprobe1':
        info['exit_warning']='worker shutdown attempted accelerator synchronization on a CPU-only build'
    elif vcpu and 'begin' in rec:
        assert rec['adaptation']==read(BASE/'env/primary-compat-c.json')
        info['compat_hash']=rec['adaptation']['adapted']
    if 'begin' in rec:
        code=versions()
        assert all(v in code[k] for k,v in rec['source'].items())
        assert len(rec['cpus'])==3 and rec['port_closed']
        samples=lines(d/'pressure.jsonl')
        assert min(samples[i]['t']-samples[i-1]['t'] for i in (1,2))>=9.99
        assert all(x['cpus']>=12 and x['available_gib']>=(49 if large else 32) and x['load']<=x['cpus']*.54 and not x.get('other_compute') for x in samples[:4])
        assert samples[3]['t']<=rec['begin']<samples[3]['t']+2
        if rec['ok']:
            assert not any(x['available_gib']<16 or x['load']>.83*x['cpus'] or x.get('other_compute') for x in samples)
            info.update(min_available=min(x['available_gib'] for x in samples),max_load=max(x['load'] for x in samples))
    if not rec['ok']:return info,[]
    assert rec['exit']==0 and rec['end']-rec['begin']<j['timeout']+1
    settings=read(d/'settings.json')
    required=dict(workers=3,device='cpu',model=MODEL[j.get('size','17')],tp_size=1,context_length=2048)
    if vcpu:required.update(dtype='torch.float32',block_size=32,blocks=256,chunked=True,
            enforce_eager=True,async_schedule=False,backend='cpu',version=VERSIONS['v']+'+cpu')
    else:required.update(attention_backend='torch_native',dtype='float32',disable_cuda_graph=True,
            disable_overlap_schedule=True,disable_piecewise_cuda_graph=True,max_total_tokens=8192,version=VERSIONS['s'])
    if tag=='host8diag':
        assert large and not vcpu and j['kind']=='probe' and j['static']==.68
        required['mem_fraction_static']=.68
    elif large and not vcpu:
        required['mem_fraction_static']=.40
    for k,v in required.items():assert settings[k]==v
    ended=read(d/'completed.json')
    assert rec['begin']<ended['load']<ended['ready']<ended['last']<rec['end'] and not ended['cuda']
    info.update(startup=ended['ready']-rec['begin'],version=settings['version'],model=settings['model'])
    groups=lines(d/'groups.jsonl')
    measured=j['kind']=='actual'
    if measured:
        stress=j.get('catalog')=='stress17'
        fresh=j.get('catalog')=='fresh17'
        if fresh:
            from .fresh_pack import create,inputs
            expected=create('v' if vcpu else 's',j['condition'],j['cid'])
            assert {'fresh_pack','host_design'}<=set(rec['source'])
        elif stress:
            from .stress_design import create,inputs
            expected=create('v' if vcpu else 's',tag,j['split'],j['seed'],j['cid'])
            assert {'stress_design','stress_pack','host_design'}<=set(rec['source'])
        else:expected=construct(tag,j['split'],j['seed'],j['cid'])
        if vcpu:expected=dict(expected,worker='v')
        if large:
            assert not stress and j['split']=='test'
            expected=dict(expected,size='8',timeout=890,weight_spec=digest(read(BASE/'weights/8.json')))
        assert j==expected
        cfg=j['config']
        assert settings['max_running_requests']==cfg['seqs']
        if vcpu:
            assert settings['batched_tokens']==cfg['chunk'] and settings['cache']==bool(cfg['cache'])
        else:
            assert settings['chunked_prefill_size']==cfg['chunk'] and settings['disable_radix_cache']==(not cfg['cache'])
        if fresh:batches=inputs(BASE/'packets',j['condition'],cfg)
        elif stress:batches=inputs(BASE/'packets',j['split'],j['seed'],cfg)
        else:
            src=entries(DATA,j['split'],j['seed'])
            batches=[entries(DATA,'warm',2001)]+[[src[i] for i in idx] for idx in ordering(src,cfg)]
    else:
        b=read_pack(BASE/'packets'/'smoke17'/'id-smoke-901.json.gz')
        assert digest(b)==j['batch']
        batches=[b['requests'][:1],b['requests'][1:3]]
    assert len(groups)==len(batches)
    last=ended['ready'];out=[]
    origin=groups[int(measured)]['begin']
    for i,(r,batch) in enumerate(zip(groups,batches)):
        assert i==r['index'] and last<=r['begin']<r['end']<=ended['last']
        last=r['end']
        assert len(batch)==len(r['items'])
        for q,x in zip(batch,r['items']):
            assert x.get('slot')==q.get('slot') and x['id']==q['id'] and x['h']==q['h']==digest(q['ids'])
            assert q['truth']==x['truth'] and x['prompt']==len(q['ids'])
            assert x['cached'] is None or 0<=x['cached']<x['prompt']
            assert x['out']==len(x['ids']) and 1<=x['out']<=16
            correct=x['text'].strip()==q['truth'] and x['stop'].get('type')=='stop'
            warm=measured and i==0
            out.append(dict(tag=tag,warm=warm,group=i,position=len(out),slot=q.get('slot'),kind=q['kind'],
                     prompt=x['prompt'],generated=x['out'],cached=x['cached'],correct=correct,code=q['truth'],
                     answer=x['text'],h=q['h'],elapsed=r['end']-r['begin'],delivery=None if warm else r['end']-origin))
    actual=[x for x in out if not x['warm']]
    info.update(n=len(actual),correct=sum(x['correct'] for x in actual),warm=len(out)-len(actual),wall=last-origin,
            hit=sum(x['cached'] for x in actual)/sum(x['prompt'] for x in actual)
                if all(x['cached'] is not None for x in actual) else None)
    if measured:
        assert Counter(x['kind'] for x in actual)=={'S':4,'P':8}
        info.update(urgent=max(x['delivery'] for x in actual if x['kind']=='S'),
                    ordinary=max(x['delivery'] for x in actual if x['kind']=='P'))
    return info,out

def resolve(tag):
    subs=workspace('v' if tag.startswith('hostv') else 's')/'substitutions.json'
    mapping=read(subs) if subs.exists() else {}
    return mapping.get(tag,tag)
def get(tag):
    real=resolve(tag)
    i,rows=result(real)
    if real!=tag:assert dict(read(BASE/'plans'/(real+'.json')),tag=tag)==read(BASE/'plans'/(tag+'.json'))
    assert i['ok'] and i['kind']=='actual'
    return i,[x for x in rows if not x['warm']]
def calibrate(e='s'):
    cal=[get(prefix(e)+'cal'+str(seed))[0] for seed in STAGE['cal']]
    assert all(x['cid']=='B' and x['n']==12 and x['correct']==12 for x in cal)
    wall=max(x['wall'] for x in cal)
    return dict(S=math.ceil(.8*wall),P=math.ceil(1.1*wall),sigma=stdev(12/x['wall'] for x in cal),
                calibration=[x['tag'] for x in cal],wall=[x['wall'] for x in cal])
def score(tag,limits):
    x,rows=get(tag)
    timely=sum(r['correct'] and r['delivery']<=limits[r['kind']] for r in rows)
    tail=max(x['urgent']/limits['S'],x['ordinary']/limits['P'])
    return dict(tag=x['tag'],cid=x['cid'],correct=x['correct'],timely=timely,wall=x['wall'],urgent=x['urgent'],
             ordinary=x['ordinary'],cache=x['hit'],ok=timely==12,G=timely/x['wall'],max_tail=tail,begin=x['begin'],end=x['end'])
def summarize():
    records=[];items=[]
    for f in sorted((BASE/'host').glob('*/hash.json')):
        r,v=result(f.parent.name)
        records.append(r);items.extend(v)
    records.sort(key=lambda x:x['entered'])
    for a,b in zip(records,records[1:]):assert a['end']<=b['entered']
    summary=dict(launched=sum(x['begin'] is not None for x in records),verified=sum(x['ok'] for x in records),
         formal=sum(x['kind']=='actual' and x['ok'] for x in records),exit_warnings=sum(bool(x.get('traceback_count')) for x in records),
         formal_requests=sum(x.get('n',0) for x in records if x['kind']=='actual'),
         probe=sum(x['kind']=='probe' and x['ok'] for x in records),submitted=sum(x.get('n',0) for x in records),
         warm=sum(x.get('warm',0) for x in records),worker_s=sum(x['elapsed'] for x in records),
         measured_s=sum(x.get('wall',0) for x in records),capacity_cores=3)
    for e in ('s','v'):
        rs=[x for x in records if x['engine']==e and x['kind']=='actual' and x['ok']]
        summary[e]=dict(cold_starts=len(rs),worker_s=sum(x['elapsed'] for x in rs),
              timed_s=sum(x['wall'] for x in rs),n=sum(x['n'] for x in rs),correct=sum(x['correct'] for x in rs))
    export(BASE/'report/host_runs.csv',records)
    export(BASE/'report/host_requests.csv',items)
    write(BASE/'report/host_usage.json',summary)
    print('CPU forward passes',len(records),'verified records',summary['verified'],'requests',summary['submitted'])
    return summary

if __name__=='__main__':summarize()
