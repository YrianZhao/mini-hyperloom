"""Offline recomputation from local, digest-verified packets and request logs."""
from __future__ import annotations
import csv,json,math,statistics as stats
from collections import Counter,defaultdict
from pathlib import Path
from .common import *
from .workload import read_pack
from .client import verify_effective

ROOT=Path('night')
def lines(p):
    if not Path(p).exists():return []
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def check_receipt(d):
    receipt=read(d/'receipt.json')
    for name,h in receipt.items():
        assert Path(name).name==name and not (d/name).is_symlink()
        assert digest((d/name).read_bytes())==h,(d.name,name)
    return digest(receipt)
def export(path,rows):
    if not rows:return
    p=Path(path)
    p.parent.mkdir(exist_ok=True,parents=True)
    names=list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,names)
        w.writeheader()
        for r in rows:
            w.writerow({k:(encoded(v).decode() if isinstance(v,(list,dict,tuple)) else v) for k,v in r.items()})

def check_batch(b,packet):
    assert b['batch_sha']==digest(packet)
    n=packet['n']
    assert b['n']==n==len(b['rows'])==len(packet['requests'])
    assert sorted(x['pos'] for x in b['rows'])==list(range(n))
    assert b['name']==packet['name'] and b['kind']==packet['kind']
    assert (b['cap'],b['policy'])==client_spec(b['kind'],b['q'])
    events=[]
    for i,(r,expected) in enumerate(zip(b['rows'],packet['requests'],strict=True)):
        for k in ('id','group','offset','kind','max_tokens','truth','h'):
            assert r[k]==expected[k],(b['name'],k)
        assert i==r['id']
        assert r['h']==digest(expected['ids'])
        assert r['input_len']==len(expected['ids'])==r['usage']['prompt_tokens']
        assert 0<r['usage']['completion_tokens']<=r['max_tokens']
        assert not r['error'] and r['correct']==(r['text'].strip()==r['truth'] and r['finish']=='stop')
        assert 0<=r['offset']<=r['sent']+1e-6 and r['sent']<=r['done']<=b['wall']+1e-6
        if r['first'] is not None:assert r['sent']<=r['first']<=r['done']
        events.extend([(r['sent'],1),(r['done'],-1)])
    outstanding=0
    for _,delta in sorted(events):
        outstanding+=delta
        assert 0<=outstanding<=b['cap']
    assert not outstanding
    if b['policy']=='fifo':assert all(r['id']==r['pos'] for r in b['rows'])
    assert b['wall']>0 and abs((b['end']-b['launched'])-b['wall'])<.25
    return True

def recheck(path,full=True,*,accounting_only=False):
    p=Path(path)
    source=check_receipt(p)
    c=read(p/'cleanup.json')
    j=read(p/'job.json')
    assert c['label']==j['run']==p.name
    checks=lines(p/'checks.jsonl')
    if 'start' in c:
        assert [x['phase'] for x in checks[:4]]==['idle1','idle2','idle3','launch']
        assert all(x['device']==c['device'] and x['identity'] for x in checks)
        for x in checks[:4]:
            assert x['all_empty'] and x['compute_empty'] and x['used']<=16 and x['util']==0
        assert min(checks[i]['time']-checks[i-1]['time'] for i in (1,2))>=9.99
        gap=c['start']-checks[3]['time']
        if accounting_only and gap>2:
            # Reconcile the actual GPU time for the named excluded attempt only.
            assert read(ROOT/'plans/invalid-launch.json')[p.name]==round(gap,4)
        else:
            assert -.01<=gap<=2
        assert c['freed']<TERMINATE
        assert c['release']['processes']['remaining']==0 and c['release']['port_closed']
    if not c['ok']:return c,[]
    assert c['release']['clean'] and checks[-1]['phase']=='after' and checks[-1]['used']<=16
    assert checks[-1]['all_empty'] and checks[-1]['compute_empty']
    trace=lines(p/'samples.jsonl')
    assert trace and not any(x['external'] for x in trace)
    assert c['monitor']['peak_mib']<=.92*checks[-1]['total']
    assert c['ended']<=GPU_STOP
    verify_effective(j,read(p/'effective.json'))
    root=ROOT/'packets'/j['catalog']
    index=read(root/'index.json')
    assert digest(index)==j['index_sha']
    catalog={r['name']:r for r in index['batches']}
    batches=lines(p/'batches.jsonl')
    assert len(batches)==len(j['batches'])
    assert len(set(b['name'] for b in batches))==len(batches)
    for b,s in zip(batches,j['batches'],strict=True):
        assert (b['name'],b['q'])==(s['name'],s['q'])
        assert c['start']<=b['launched']<=b['end']<=c['ended']+.01
        assert b['batch_sha']==catalog[s['name']]['digest'] and b['run']==c['label']
        if full:check_batch(b,read_pack(root/(b['name']+'.json.gz')))
    return c,batches

def metric_delta(batch,metric):
    a,b=batch['metrics_before'],batch['metrics_after']
    if metric in b and b[metric]>=a.get(metric,0):return b[metric]-a.get(metric,0)
    return None

def summarise(batch,limits=None):
    rows=batch['rows'];wall=batch['wall'];n=len(rows)
    if not n or n!=batch['n']:raise ValueError('missing observations')
    e2e=lambda r:1000*(r['done']-r['offset'])
    queue=[1000*(r['sent']-r['offset']) for r in rows]
    first=[1000*(r['first']-r['offset']) for r in rows if r['first'] is not None]
    tpot=[1000*(r['done']-r['first'])/(r['usage']['completion_tokens']-1) for r in rows
          if r['first'] is not None and r['usage']['completion_tokens']>1]
    output=sum(r['usage']['completion_tokens'] for r in rows)
    inp=sum(r['input_len'] for r in rows)
    bad=[r['id'] for r in rows if not r['correct']]
    correct=n-len(bad)
    groups={}
    for t in sorted({r['kind'] for r in rows}):
        items=[r for r in rows if r['kind']==t]
        groups[t]=dict(n=len(items),p95=percentile([e2e(r) for r in items]),slowest=max(map(e2e,items)),
                       correct=sum(r['correct'] for r in items),truncated=sum(r['finish']=='length' for r in items),
                       timeouts=sum(r['error'] is not None for r in items))
    hits=metric_delta(batch,'vllm:prefix_cache_hits_total')
    queries=metric_delta(batch,'vllm:prefix_cache_queries_total')
    cached=[(r['usage'].get('prompt_tokens_details') or {}).get('cached_tokens') for r in rows]
    hit_source=None;hit_ratio=None
    if all(c is not None for c in cached):
        hit_source='usage';hit_ratio=sum(cached)/inp
    elif hits is not None and queries:
        hit_source='metrics_vllm';hit_ratio=hits/queries
    r=dict(n=n,wall_s=wall,rps=n/wall,correct=correct,correct_rps=correct/wall,bad=bad,
          in_tok=inp,out_tok=output,out_tps=output/wall,p95=percentile(list(map(e2e,rows))),
          ttft_p95=percentile(first),queue_p95=percentile(queue),tpot_p95=percentile(tpot),
          groups=groups,hit_ratio=hit_ratio,hit_source=hit_source,
          truncated=sum(x['finish']=='length' for x in rows),errors=sum(x['error'] is not None for x in rows),
          preempts=metric_delta(batch,'vllm:num_preemptions_total'))
    if limits:
        timely=sum(x['correct'] and e2e(x)<=limits[x['kind']] for x in rows)
        r.update(timely=timely,G=timely/wall)
    return r

def inspect(tags):
    for tag in tags:
        p=ROOT/'runs'/tag
        c,bs=recheck(p)
        print(tag,c['ok'],c.get('error',''),c.get('release',{}).get('runtime'))
        for b in bs:
            s=summarise(b)
            print(b['name'],s['correct'],s['n'],round(s['wall_s'],3),round(s['correct_rps'],1),
                  {k:round(v['p95']) for k,v in s['groups'].items()},s['hit_ratio'],s['truncated'])

if __name__=='__main__':
    import sys
    inspect(sys.argv[1:])
