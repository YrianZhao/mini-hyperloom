"""Post-hoc replay of a frozen submission point, no engine access and no tuning feedback."""
from __future__ import annotations
import argparse,fcntl,itertools,os,signal,time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from .stress_run import setup,journal,Session
from .agency import classify,schema,SYS
from .episode import pack
from .common import API_STOP,digest,encoded,read,rng
from .measure import ROOT,lines
from .design import persist
from .arc_audit import official_input,usage
from .agent_run import valid
from .zhipu import invoke,key,save,ts,MODELS,LEVELS

DOC=ROOT/'plans/24-同一证据只换最终决策者.md'
PLAN=ROOT/'plans/terminal.json'
FILE=ROOT/'api/terminal.jsonl'
FROZEN=ROOT/'api/terminal.frozen.json'
CANDIDATES=('C10','C15','C29')
DEADLINE=1798581000  # 05:50 local
AMOUNT=150
LIMIT=4800
BATCH=3

def schedule():
    block=[]
    for rep in range(3):
        order=['H','M']
        rng('submit-control',rep).shuffle(order)
        block.extend((k,rep+1) for k in order)
    order=[p for p in itertools.permutations(CANDIDATES)]
    rng('submit-order').shuffle(order)
    block.extend(('-'.join(p),1) for p in order)
    jobs=[]
    for i,(variant,rep) in enumerate(block):
        cond=list(itertools.product(MODELS,LEVELS))
        rng('submit-conditions',i).shuffle(cond)
        jobs.extend(dict(block=i+1,variant=variant,rep=rep,model=m,effort=l) for m,l in cond)
    assert len(jobs)==108
    return jobs

def evidence(ep):
    out={}
    for name,effort in [('H','high'),('M','max')]:
        actor=f'glm-5.4_{effort}_adaptive'
        session=Session(ep)
        for stage in range(1,4):
            r=lines(journal('v',actor,stage))[-1]['response']
            assert valid(r) and session.advance(r)['valid']
        stage,msg,tools=session.prepare()
        assert stage=='submit' and sorted(session.seen)==list(CANDIDATES)
        final=lines(journal('v',actor,4))[-1]['response']
        assert final['model']=='glm-5.4' and final['effort']==effort and final['max_tokens']==LIMIT
        assert official_input(final,msg,tools)==final['input_hash']
        out[name]=(msg,tools,list(session.seen))
    assert out['H'][2]!=out['M'][2]
    for order in itertools.permutations(CANDIDATES):
        option=list(order)
        system=SYS+'本次只做最后提交。请控制推理在约400个token内，直接调用工具。'
        data=pack([ep.visible[k] for k in order])
        text=ep.offer()+'\n三次测量均已完成。已测结果 '+data+'\n调用 submit。只可提交 '+','.join(['B']+option)+'。'
        out['-'.join(order)]=([dict(role='system',content=system),dict(role='user',content=text)],
                              schema(ep,option,'submit'),option)
    assert len(out)==len({digest(q[:2]) for q in out.values()})==8
    return out

def plan(ep,conditions):
    # No test inputs, scores or post-hoc labels are included in any message.
    assert LIMIT==ep.meta['token_max'] and DEADLINE<API_STOP
    assert all(len(encoded(q[:2]))<=9800 for q in conditions.values())
    return dict(doc=digest(DOC.read_bytes()),schedule=schedule(),common={name:digest(q[:2]) for name,q in conditions.items()},
                sources={cid:ep.rows[cid] for cid in ('B',*CANDIDATES)},max_tokens=LIMIT,amount=AMOUNT,deadline=DEADLINE)
def draw(row,conditions):
    j=row['job'];r=row['response'];meta,tools,seq=conditions[j['variant']]
    assert r['max_tokens']==LIMIT and r['model']==j['model'] and r['effort']==j['effort']
    assert row['evidence']==digest([meta,tools])
    assert r['input_hash']==official_input(r,meta,tools)
    start=datetime.fromisoformat(r['utc']).timestamp()
    recorded=datetime.fromisoformat(row['recorded']).timestamp()
    assert start+r['seconds']<=recorded+.08 and recorded<DEADLINE+1
    fees=usage(r)
    ok=valid(r) and fees['est_credits'] is not None and fees['total'] is not None
    if not ok:return dict(ok=False,chosen=None,valid=False,reason='provider',**fees)
    assert fees['est_credits']<10
    verdict=classify(r,'submit',CANDIDATES,seq,3)
    return dict(ok=True,chosen=verdict.get('proposal','B'),valid=verdict['valid'],reason=verdict['reason'],**fees)

def freeze(raw,reason):
    return dict(plan=digest(read(PLAN)),raw=digest(raw),count=len(raw),last=max((r['recorded'] for r in raw),default=None),
                status=reason)
def run(ep,conditions):
    assert read(PLAN)==plan(ep,conditions) and not FILE.exists() and not FROZEN.exists()
    assert time.time()+150<DEADLINE
    signal.signal(signal.SIGALRM,lambda *_:os._exit(94))
    signal.alarm(int(DEADLINE-time.time()))
    credential=key()
    tasks=schedule();spent=0.
    def ask(job):
        msg,tools,_=conditions[job['variant']]
        r=invoke(credential,job['model'],job['effort'],msg,limit=LIMIT,timeout=130,tools=tools,deadline=DEADLINE)
        return dict(job=job,recorded=ts(),response=r,evidence=digest([msg,tools]))
    reason='complete'
    with ThreadPoolExecutor(BATCH) as pool:
        for i in range(0,len(tasks),BATCH):
            if time.time()+150>=DEADLINE or (ROOT/'ops/STOP_API').exists():
                reason='deadline_or_stop';break
            if spent+BATCH*10>AMOUNT:
                reason='budget';break
            ok=True
            for item in pool.map(ask,tasks[i:i+BATCH]):
                save(FILE,item)
                detail=draw(item,conditions)
                spent+=detail['est_credits'] or 0.
                ok &= detail['ok']
            print('processed',i+BATCH,'of',len(tasks),'estimated credits',round(spent,3),flush=True)
            if not ok:
                reason='provider';break
    results=lines(FILE)
    persist(FROZEN,freeze(results,reason))
    print('end',reason,len(results),ts(),flush=True)
    signal.alarm(0)
def main():
    os.umask(0o077)
    if not __debug__:raise SystemExit('requires assertions')
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('plan','run'))
    a=p.parse_args()
    ep=setup('v',3)
    contexts=evidence(ep)
    if a.action=='plan':
        doc=persist(PLAN,plan(ep,contexts))
        print('fixed cases',len(contexts),'requests',len(doc['schedule']),digest(doc))
        print('orders',[(k,v[-1],len(encoded(v[:2]))) for k,v in contexts.items()])
    else:
        with FILE.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(ep,contexts)
if __name__=='__main__':main()
