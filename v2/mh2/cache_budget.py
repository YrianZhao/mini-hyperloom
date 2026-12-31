"""Do not continue a censored session. Match only the initial message of a fixed subset."""
from __future__ import annotations
import argparse,fcntl,itertools,os,signal,time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
from statistics import mean
from .agent_run import ROOT,load,valid,ts,key,save,invoke,persist,MODELS,credits
from .cache_agent import action,logpath,messages,TOOL
from .cache_reference import data
from .arc_audit import official_input,usage
from .common import *
from .measure import export

TARGET=ROOT/'api'/'cache_budget.jsonl'
SPEC=ROOT/'plans'/'cache_budget.json'
CAPS=(4800,12000)
def tags():
    return [f'{e}{seed}c{3840 if (seed%2==1)==(e=="v") else 5376}' for seed in range(1901,1905) for e in ('v','s')]
def order():
    groups=tags();rng('cache-budget-v1').shuffle(groups)
    result=[]
    for t in groups:
        q=list(itertools.product([t],MODELS,CAPS))
        rng('cache-budget-v1',t).shuffle(q)
        result.extend(q)
    assert len(set(result))==len(result)==48
    return result
def source(tag,m):
    journal=logpath(tag,m,'high','adaptive')
    assert journal.with_suffix('.frozen.json').exists()
    raw=load(journal)
    assert read(journal.with_suffix('.frozen.json'))['history']==digest(raw)
    return next(x['response'] for x in raw if x['step']==1 and valid(x['response']))
def request(case):return messages(case,'adaptive',[])
def verify(job,case,x):
    tag,m,c=job
    r=x['response']
    assert tag==x['tag'] and m==r['model'] and c==r['max_tokens'] and r['effort']=='high'
    assert r.get('actual') in (None,m) and official_input(r,request(case),TOOL)==r['input_hash']
    if c==4800:assert r['input_hash']==source(tag,m)['input_hash']
    if valid(r):
        assert action(r,[])==x['action']
        return True
    return False
def protocol(db):
    assert read(ROOT/'plans/no-delay.json')['complete_blocks']==0
    proof={}
    for t in tags():
        proof[t]={}
        for m in MODELS:
            r=source(t,m)
            assert r['finish']=='length' and r['input_hash']==official_input(r,request(db[t]),TOOL)
            proof[t][m]=digest(r)
    return dict(jobs=[list(j) for j in order()],original=proof,timeout=270,tables={t:digest(db[t]) for t in tags()})
def recover(db):
    raw=load(TARGET)
    allowed=set(order())
    complete={};attempts=Counter()
    for x in raw:
        r=x['response']
        j=x['tag'],r['model'],r['max_tokens']
        assert j in allowed and j not in complete
        attempts[j]+=1
        assert attempts[j]<=3
        if verify(j,db[j[0]],x):complete[j]=r
    return complete,attempts,raw
def run(a):
    assert 1<=a.workers<=3 and 0<a.cap<=800
    end=min(API_STOP,a.until)
    if time.time()+285>=end:raise TimeoutError('not enough time')
    signal.signal(signal.SIGALRM,lambda *_:os._exit(94))
    signal.alarm(max(1,int(end-time.time())))
    db=data()
    persist(SPEC,protocol(db))
    complete,attempts,raw=recover(db)
    spent=sum(credits(x['response']) or 0 for x in raw)
    credential=key()
    print(ts(),'prior',len(complete),round(spent,1),flush=True)
    def one(j):
        tag,m,c=j
        r=invoke(credential,m,'high',request(db[tag]),tools=TOOL,limit=c,timeout=270,deadline=end)
        x=dict(tag=tag,response=r,recorded=ts())
        if valid(r):x['action']=action(r,[])
        return x
    with ThreadPoolExecutor(a.workers) as pool:
        while len(complete)<48:
            left=[j for j in order() if j not in complete]
            if time.time()+285>=end or (ROOT/'ops/STOP_API').exists():break
            next_jobs=left[:a.workers]
            if any(attempts[j]>=3 for j in next_jobs) or spent+16*len(next_jobs)>a.cap:break
            stop=False;wait=0
            for j,x in zip(next_jobs,pool.map(one,next_jobs)):
                save(TARGET,x)
                attempts[j]+=1
                spent+=credits(x['response']) or 0
                if verify(j,db[j[0]],x):complete[j]=x['response']
                else:
                    status=x['response'].get('status')
                    print('provider',status,flush=True)
                    stop|=status is not None and status<500
                    wait=max(wait,4*attempts[j])
            if not len(complete)%6:print(ts(),'done',len(complete),'est',round(spent,3),flush=True)
            if stop:break
            if wait:time.sleep(wait)
    print(ts(),'matched',len(complete),round(spent,3),flush=True)
def audit(strict=True):
    db=data()
    assert protocol(db)==read(SPEC)
    complete,attempts,raw=recover(db)
    if strict:assert len(complete)==48
    episodes=[];stats=[];diffs=[]
    for t in tags():
        c=db[t];hits=c['hits']
        for m in MODELS:
            for name,r in [('original',source(t,m)),('repeat',complete.get((t,m,4800))),('larger',complete.get((t,m,12000)))]:
                if not r:continue
                a=action(r,[])
                delta=sum(hits[a['code']])-sum(hits['0000']) if a['valid'] else None
                episodes.append(dict(tag=t,seed=c['seed'],engine=c['engine'],capacity=c['capacity'],model=m,
                   treatment=name,max_tokens=r['max_tokens'],input_hash=r['input_hash'],finish=r['finish'],
                   **a,raw_delta=delta,retained=max(0,delta or 0),**usage(r)))
    for m in MODELS:
        partner={}
        for name in ('original','repeat','larger'):
            xs=[r for r in episodes if r['model']==m and r['treatment']==name]
            partner[name]={x['tag']:x for x in xs}
            if xs:stats.append(dict(model=m,treatment=name,n=len(xs),
                   valid=sum(x['valid'] for x in xs),length=sum(x['finish']=='length' for x in xs),
                   improved=sum(x['retained']>0 for x in xs),avg_gain=mean(x['retained'] for x in xs),
                   **{k:sum(x[k] or 0 for x in xs) for k in ('total','completion','reasoning','seconds','est_credits')}))
        for x,y in (('larger','repeat'),('repeat','original')):
            for seed in range(1901,1905):
                use=[t for t in tags() if db[t]['seed']==seed and t in partner[x] and t in partner[y]]
                if len(use)!=2:continue
                diffs.append(dict(model=m,seed=seed,left=x,right=y,
                   **{k:mean(partner[x][t][k]-partner[y][t][k] for t in use)
                      for k in ('valid','retained','total','seconds','est_credits')}))
    for title,rows in (('first',episodes),('summary',stats),('seed_pairs',diffs)):
        export(ROOT/'report'/('cache_budget_'+title+'.csv'),rows)
    print('budget',len(complete),'of 48',len(raw),'physical attempts')
    return stats
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--cap',type=float,default=435)
    p.add_argument('--until',type=int,default=API_STOP)
    p.add_argument('--audit',action='store_true')
    a=p.parse_args()
    if a.audit:audit()
    else:
        with TARGET.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(a)
