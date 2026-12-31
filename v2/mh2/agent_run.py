"""Run a finite paired agent matrix locally. One append-only journal per session."""
from __future__ import annotations
import argparse,fcntl,json,os,random,re,signal,sys,threading,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from .common import API_STOP,digest,read,rng,stamp
from .zhipu import key,invoke,save,ts,MODELS,LEVELS
from .arc_run import credits,load
from .episode import Episode,TASKS
from .agency import Session,MODES
from .design import persist

ROOT=Path('night')
def source(tag):
    if tag in ('fixture','fixture2','fixture3','fixture4','fixture5'):
        from .fixture import fake_bank
        b=fake_bank()
        if tag!='fixture':b['meta']['tag']='synthetic'+tag
        return b
    assert re.fullmatch('[a-z0-9-]{2,36}',tag)
    return read(ROOT/'search'/(tag+'.json'))
def episode_of(bank,task):
    return Episode(bank,task,budget=2 if bank['meta']['tag'].startswith('synthetic') else None)
def logfile(tag,task,m,l,mode):
    assert tag=='fixture' or re.fullmatch('[a-z0-9-]{2,36}',tag)
    assert task in TASKS and m in MODELS and l in LEVELS and mode in MODES
    return ROOT/'api'/'agent'/tag/f'{task}_{m}_{l}_{mode}.jsonl'
def valid(r):
    return r.get('status')==200 and r.get('actual')==r['model'] and 'error' not in r
def restore(ep,mode,log,model,effort):
    session=Session(ep,mode)
    bad=0
    for line in log:
        r=line['response']
        assert line['episode']==ep.key and line['mode']==mode
        assert r['model']==model and r['effort']==effort and line['step']==len(session.moves)+1
        if r.get('actual') not in (None,model):raise ValueError('model identity drift')
        if not valid(r):bad+=1;continue
        action=session.advance(r)
        assert line['action']==action
        bad=0
    return session,bad

def receipt(session,log):
    return dict(episode=session.ep.key,offer_sha=digest(session.ep.offer().encode()),
                decisions=session.brief(),frozen=log[-1]['recorded'],trajectory=digest(log),
                session_calls=len(log))
def arrange(tags,tasks,levels,models,modes):
    # Matched cells are contiguous, no cross-session messages. Randomize within each block.
    items=[]
    for mode in modes:
        for difficulty in levels:
            ordered=[(tag,task) for tag in tags for task in tasks]
            rng('blocks',mode,difficulty).shuffle(ordered)
            for tag,task in ordered:
                group=[(tag,task,m,eff,mode) for eff in difficulty.split('+') for m in models]
                rng('cells',tag,task,difficulty,mode).shuffle(group)
                items+=group
    return items

class Span:
    def __init__(self,args,total):
        self.lock=threading.Lock()
        self.until=min(API_STOP,args.until)
        self.cap=args.cap;self.total=total
        self.reserved=0;self.calls=0;self.stop=False
        self.deadline=time.monotonic()+max(self.until-time.time(),0)
    def allowed(self):
        if self.stop or time.time()+140>=self.until or time.monotonic()+140>=self.deadline:return False
        return not (ROOT/'ops'/'STOP_API').exists()
    def reserve(self):
        with self.lock:
            if not self.allowed() or self.total+self.reserved+5>self.cap:return False
            self.reserved+=5
            return True
    def close(self,r):
        with self.lock:
            self.reserved-=5;self.total+=credits(r) or 0
            self.calls+=1
            if self.calls%12==0:
                print(ts(),'calls',self.calls,'est',round(self.total,2),flush=True)
            if not valid(r):
                print(ts(),'provider',r.get('status'),r.get('error'),flush=True)
                if r.get('status') in (400,401,403,404,405,409,413,422,429) or r.get('actual') not in (None,r['model']):
                    self.stop=True
def run_one(cred,ep,job,span,limit=2400):
    tag,task,m,l,mode=job
    path=logfile(*job)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log=load(path)
        session,bad=restore(ep,mode,log,m,l)
        if bad>=3:return 'exhausted'
        previously_done=session.done
        while not session.done:
            if not span.reserve():return 'paused'
            stage,msgs,tools=session.prepare()
            response=invoke(cred,m,l,msgs,tools=tools,limit=limit,timeout=129,deadline=span.until)
            entry=dict(episode=ep.key,step=len(session.moves)+1,mode=mode,response=response,recorded=ts())
            if valid(response):
                entry['action']=session.advance(response)
            save(path,entry)
            span.close(response)
            log.append(entry)
            if not valid(response):
                bad+=1
                if span.stop:return 'provider'
                if bad>=3:return 'exhausted'
                if span.allowed():time.sleep(3*bad)
            else:bad=0
        persist(path.with_suffix('.frozen.json'),receipt(session,log))
        return 'cached' if previously_done else 'complete'

def main(a):
    assert 0<a.cap<=16000 and 250<=a.limit<=5000 and 1<=a.workers<=3
    os.umask(0o077)
    cred=key()
    banks={tag:source(tag) for tag in a.tags}
    tasks={(tag,task):episode_of(bank,task) for tag,bank in banks.items() for task in a.tasks}
    jobs=arrange(a.tags,a.tasks,a.levels,a.models,a.modes)
    assert len(jobs)==len(set(jobs))
    already=sum(credits(x['response']) or 0 for j in jobs for x in load(logfile(*j)))
    span=Span(a,already)
    print(ts(),'plan',len(jobs),'est already',round(already,2),'safety stop',span.until,flush=True)
    outcomes=Counter()
    previous=signal.getsignal(signal.SIGALRM)
    def stop(sig,frame):os._exit(94)
    signal.signal(signal.SIGALRM,stop)
    signal.alarm(max(1,int(span.until-time.time())))
    try:
        with ThreadPoolExecutor(a.workers) as pool:
            futures={pool.submit(run_one,cred,tasks[j[:2]],j,span,a.limit):j for j in jobs}
            for fut in as_completed(futures):
                try:outcomes[fut.result()]+=1
                except Exception:
                    span.stop=True
                    for x in futures:x.cancel()
                    raise
    finally:
        signal.alarm(0);signal.signal(signal.SIGALRM,previous)
    print(ts(),'end',dict(outcomes),'calls',span.calls,'est',round(span.total,2),flush=True)
if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--tags',nargs='+',required=True)
    pa.add_argument('--tasks',nargs='+',choices=TASKS,required=True)
    pa.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    pa.add_argument('--levels',nargs='+',choices=['low','high','max','low+max','low+high+max'],default=['high'])
    pa.add_argument('--modes',nargs='+',choices=MODES,default=['adaptive'])
    pa.add_argument('--cap',type=float,required=True)
    pa.add_argument('--until',type=int,default=API_STOP)
    pa.add_argument('--workers',type=int,default=2)
    pa.add_argument('--limit',type=int,default=2400)
    main(pa.parse_args())
