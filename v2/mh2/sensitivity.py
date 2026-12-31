"""Predefined output-cap sensitivity check. Original rows stay untouched."""
from __future__ import annotations
import argparse,fcntl,itertools,os,signal,sys,time,threading
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from statistics import mean,median
from .agent_run import Span,ROOT,valid
from .common import *
from .arc_audit import official_input,ref,usage,analyse
from .arc_run import credits,marks,load,OUT
from .zhipu import save,invoke,key,ts,MODELS
from .measure import export
from .design import persist

LIMITS=(3600,7200)
FILE=ROOT/'api'/'sensitivity.jsonl'
PROTOCOL=ROOT/'plans'/'sensitivity.json'

def schedule(cs):
    order=[c['id'] for c in cs]
    rng('cap-questions-v1').shuffle(order)
    jobs=[]
    for cid in order:
        group=[(cid,m,cap) for m,cap in itertools.product(MODELS,LIMITS)]
        rng('cap-v1',cid).shuffle(group)
        jobs+=group
    assert len(set(jobs))==len(jobs)==492
    return jobs

def identity(r):
    return (r['case'],r['model'],r['max_tokens'])

def verify_row(r,case):
    assert r.get('actual') in (None,r['model'])
    assert r['case']==case['id'] and r['max_tokens'] in LIMITS and r['model'] in MODELS
    assert r['effort']=='high' and r['prompt_sha256']==case['prompt_sha256']
    assert official_input(r,case['messages'])==r['input_hash']
    if valid(r):
        u=usage(r)
        assert u['total']==u['prompt']+u['completion']
    return valid(r)

def run(a):
    assert 1<=a.workers<=3 and 1<=a.cap<=1300
    cs=ref()
    data={c['id']:c for c in cs}
    jobs=schedule(cs)
    original=load(OUT)
    assert len(set((r['case'],r['model'],r['effort']) for r in original if valid(r)))==738
    persist(PROTOCOL,dict(reference=digest(original),conditions=[list(q) for q in jobs]))
    lock=threading.Lock();done=set();counts=Counter()
    raw=load(FILE)
    for r in raw:
        k=identity(r)
        assert k not in done
        counts[k]+=1
        if verify_row(r,data[k[0]]):done.add(k)
    span=Span(a,sum(credits(r) or 0 for r in raw))
    token=key()
    def perform(job):
        if job in done:return 'cached'
        cid,m,cap=job
        c=data[cid]
        while counts[job]<3:
            if time.time()+192>=span.until or not span.reserve():return 'paused'
            r=invoke(token,m,'high',c['messages'],limit=cap,timeout=180,deadline=span.until)
            obj=dict(case=cid,prompt_sha256=c['prompt_sha256'],**r)
            with lock:
                save(FILE,obj)
                span.close(r);counts[job]+=1
                if verify_row(obj,c):return 'ok'
            if not span.stop:time.sleep(4*counts[job])
        return 'exhausted'
    signal.alarm(max(1,int(span.until-time.time())))
    print(ts(),'new cap check',len(jobs),'previous',len(done),flush=True)
    results=Counter()
    with ThreadPoolExecutor(a.workers) as pool:
        futures=[pool.submit(perform,j) for j in jobs]
        for f in as_completed(futures):
            try:results[f.result()]+=1
            except Exception:
                span.stop=True
                for x in futures:x.cancel()
                raise
    print(ts(),dict(results),span.calls,round(span.total,4),flush=True)

def audit(strict=True):
    cs=ref()
    orig=analyse(final=False)
    plan=read(PROTOCOL)
    assert plan['conditions']==[list(j) for j in schedule(cs)]
    assert plan['reference']==digest(load(OUT))
    bank={c['id']:c for c in cs};by={}
    for i,r in enumerate(load(FILE),1):
        cid,m,cap=k=identity(r)
        c=bank[cid]
        assert k not in by
        if verify_row(r,c):
            by[k]=dict(case=cid,base=cid.split('-')[0],kind=c['kind'],model=m,cap=cap,line=i,
                 finish=r['finish'],**marks(c,r),**usage(r))
    if strict:assert set(by)==set(schedule(cs))
    details=[];summary=[];cross=[]
    retained=[c['id'] for c in cs if all((c['id'],m,l) in by for m,l in itertools.product(MODELS,LIMITS))]
    paired=[k for k in retained if k.split('-')[0]+'-'+str(1-int(k[-1])) in retained]
    if not paired:raise ValueError('no complete question blocks')
    for m in MODELS:
        sel=[]
        for cid in paired:
            a,b=by[cid,m,3600],by[cid,m,7200]
            old=orig[cid,m,'high']
            row=dict(case=cid,model=m,kind=a['kind'],old_line=old['line'],short_line=a['line'],long_line=b['line'],
             old=int(old['exact']),new_short=int(a['exact']),new_long=int(b['exact']),
             old_cut=int(old['finish']=='length'),short_cut=int(a['finish']=='length'),long_cut=int(b['finish']=='length'),
             delta=int(b['exact'])-int(a['exact']),retest=int(a['exact'])-int(old['exact']),
             cost_gap=b['est_credits']-a['est_credits'],output_gap=b['completion']-a['completion'])
            details.append(row);sel.append(row)
        cluster=defaultdict(list)
        for row in sel:cluster[row['case'].split('-')[0]].append(row)
        diff=[sum(x['delta'] for x in pair) for pair in cluster.values()]
        cross.append(dict(model=m,bases=len(diff),better=sum(d>0 for d in diff),same=diff.count(0),
               worse=sum(d<0 for d in diff),corrected=sum(x['delta']>0 for x in sel),lost=sum(x['delta']<0 for x in sel),
               delta_total=sum(diff),retest_delta=sum(x['retest'] for x in sel),original_to_retest_flips=sum(abs(x['retest']) for x in sel),
               cut_to_right=sum(x['short_cut'] and x['new_long'] for x in sel),
               added_completion=sum(x['output_gap'] for x in sel),estimated_extra=sum(x['cost_gap'] for x in sel)))
        for label,limit in [('original',3600),('repeat',3600),('larger',7200)]:
            get=lambda cid:orig[cid,m,'high'] if label=='original' else by[cid,m,limit]
            rows=[get(cid) for cid in paired]
            both=sum(all(get(k+'-'+str(i))['exact'] for i in range(2)) for k in cluster)
            summary.append(dict(model=m,study=label,cap=limit,n=len(rows),exact=sum(r['exact'] for r in rows),
               both=both,best=sum(r['best'] for r in rows),truncated=sum(r['finish']=='length' for r in rows),
               avg_completion=mean(r['completion'] for r in rows),avg_seconds=mean(r['seconds'] for r in rows),
               cost=sum(r['est_credits'] for r in rows),tokens=sum(r['total'] for r in rows)))
    for name,rows in [('responses',list(by.values())),('summary',summary),('per_item',details),('pairs',cross)]:
        export(ROOT/'report'/('cap_'+name+'.csv'),rows)
    print('new calls',len(by),'common',len(paired))
    for row in summary:print(*(row[x] for x in ('model','study','exact','both','truncated')))
    return summary,cross

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--audit',action='store_true')
    p.add_argument('--until',type=int,default=API_STOP)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--cap',type=float,default=720)
    args=p.parse_args()
    if args.audit:audit()
    else:
        with FILE.with_suffix('.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args)
