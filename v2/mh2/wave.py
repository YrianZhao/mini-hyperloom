"""Commit one order at a time. The next message contains only already delivered hits."""
from __future__ import annotations
import argparse,fcntl,os,signal,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from .agent_run import ROOT,Span,key,credits,valid,invoke,load,save,ts,persist,MODELS,LEVELS
from .cache_cpu import COST,ORDERS,expense,LIMIT,SEEDS,LEGAL
from .cache_reference import data
from .agency import function,enum
from .arc_audit import official_input
from .episode import pack
from .common import *

CAP=4800
STAGES=('trial','rest')
PLAN=ROOT/'plans'/'wave.json'
def order(s,digit):
    assert len(s)==6
    return ''.join(s[int(k)-1] for k in ORDERS[int(digit)])
def choices(prefix):
    assert len(prefix)<4 and all(x in '01234567' for x in prefix) and expense(prefix)<=LIMIT
    return [str(k) for k,n in enumerate(COST) if expense(prefix)+n<=LIMIT]
def record(case,prefix):
    return case['hits'][prefix.ljust(4,'0')][:6*len(prefix)]
def verify_tree(case):
    assert sorted(case['hits'])==LEGAL
    seen={};count=0
    for code,trace in case['hits'].items():
        assert len(trace)==24
        for i in range(4):
            u=code[:i];assert code[i] in choices(u)
            assert seen.setdefault(u,trace[:6*i])==trace[:6*i]==record(case,u)
            count+=1
    assert sum(len(choices(p)) for p in seen)==len(seen)+len(LEGAL)-1
    return dict(nodes=len(seen),edges=len(seen)+len(LEGAL)-1,checks=count,leaves=len(LEGAL))
def instruct(case,prefix):
    i=len(prefix);digits=choices(prefix)
    x=case['waves']
    done=record(case,prefix)
    history=[[order(x[k],digit),done[6*k:6*k+6]] for k,digit in enumerate(prefix)]
    menu=[[digit,order(x[i],digit),COST[int(digit)]] for digit in digits]
    future=x[i+1] if i<3 else '无'
    engine='vLLM，16 token 分块回收' if case['engine']=='v' else 'SGLang，按前缀树叶子回收'
    msgs=[
      dict(role='system',content='你是实时调度员。只决定本波。用约300个token做快速判断，立即调用一次dispatch工具，不解释，不枚举未来。'),
      dict(role='user',content=(
        f'第{i+1}/4波。缓存为{engine}，容量{case["capacity"]} token。每波六条串行，波间保留最近使用的缓存。'
        '每个字母是一条1536 token的请求，同字母共享约1500 token的文档。'
        '希望四波的总命中token多，平手优先少花延后成本。'
        '通常本波前几个字母靠近上一波末尾的相同字母，就有机会复用。'
        '过去的选择不能改。下一波可能重排。'
        f'\n已执行的每波[顺序,逐条命中] {pack(history)}'
        f'\n剩余延后成本预算 {LIMIT-expense(prefix)}。下面都是可执行的。'
        f'\n本波各选项[编号,实际顺序,花费] {pack(menu)}'
        f'\n下一波原序 {future}。只选本波的一个编号。'))]
    tools=[function('dispatch','立即执行本波顺序。只提交编号。',dict(id=enum(digits)))]
    return msgs,tools
def select(response,prefix):
    def bad(reason):return dict(digit='0',valid=False,reason=reason)
    calls=response.get('tools') or []
    if response.get('finish') not in ('stop','tool_calls'):return bad('finish')
    if len(calls)!=1 or not calls[0].get('id') or calls[0]['function']['name']!='dispatch':return bad('tool')
    try:args=json.loads(calls[0]['function']['arguments'])
    except (ValueError,TypeError,KeyError):return bad('json')
    if not isinstance(args,dict) or set(args)!={'id'} or args['id'] not in choices(prefix):return bad('choice')
    return dict(valid=True,reason='ok',digit=args['id'])
def jobs(cases,level,stage):
    assert level in LEVELS and stage in STAGES
    pairs=[]
    for seed in (SEEDS[:1] if stage=='trial' else SEEDS[1:]):
        tags=sorted(t for t,c in cases.items() if c['seed']==seed)
        assert len(tags)==4
        rng('wave',level,seed).shuffle(tags)
        for t in tags:
            block=[(t,m,level) for m in MODELS]
            rng('wave',t,level).shuffle(block)
            pairs+=block
    return pairs
def manifest(cases):
    return json.loads(encoded(dict(cases={k:digest(v) for k,v in cases.items()},limit=CAP,
      tree={k:verify_tree(v) for k,v in cases.items()},pilot=12,call_order={l:{g:jobs(cases,l,g) for g in STAGES} for l in LEVELS},
      first={k:digest(instruct(v,'')) for k,v in cases.items()})))
def path(job):
    tag,m,level=job
    assert m in MODELS and level in LEVELS and tag.isalnum()
    return ROOT/'api'/'wave'/tag/(m+'_'+level+'.jsonl')
def rebuild(case,job,log):
    t,m,level=job
    prefix='';errors=0;actions=[]
    for x in log:
        assert x['tag']==t and x['step']==len(prefix)+1 and x['prefix']==prefix
        r=x['response']
        assert r['model']==m and r['effort']==level and r['max_tokens']==CAP and r.get('actual') in (None,m)
        assert r['input_hash']==official_input(r,*instruct(case,prefix))
        if not valid(r):errors+=1;continue
        a=select(r,prefix)
        assert x['action']==a
        actions.append((prefix,a,r));prefix+=a['digit'];errors=0
    return prefix,actions,errors
def finish(case,job,log):
    prefix,actions,errors=rebuild(case,job,log)
    assert prefix in LEGAL and not errors
    return dict(code=prefix,legal=sum(a['valid'] for p,a,r in actions),log=digest(log),end=log[-1]['recorded'],table=digest(case))
def check_trial(cases,level):
    records={}
    for j in jobs(cases,level,'trial'):
        p=path(j)
        record=finish(cases[j[0]],j,load(p))
        assert record==read(p.with_suffix('.frozen.json'))
        records['/'.join(j)]=record
    n=sum(r['legal'] for r in records.values())
    return dict(level=level,legal=n,attempts=48,proceed=n>=12,proof=digest(records))
def flag(level,stage):
    return ROOT/'plans'/f'wave-{level}-{stage}.json'
def scope(cases,level,stage):
    assert stage in STAGES and level in LEVELS
    trial=check_trial(cases,level) if stage=='rest' else None
    if trial:assert trial['proceed']
    return dict(level=level,stage=stage,trial=trial,plan=digest(read(PLAN)))
def one(credential,span,case,job):
    tag,m,level=job
    p=path(job);p.parent.mkdir(parents=True,exist_ok=True)
    with p.with_suffix('.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log=load(p)
        prefix,actions,errors=rebuild(case,job,log)
        existed=len(prefix)==4
        while len(prefix)<4:
            if errors>=3 or not span.reserve():return 'paused'
            msgs,tools=instruct(case,prefix)
            r=invoke(credential,m,level,msgs,tools=tools,limit=CAP,timeout=129,deadline=span.until)
            x=dict(tag=tag,step=len(prefix)+1,prefix=prefix,response=r,recorded=ts())
            if valid(r):x['action']=select(r,prefix)
            save(p,x);log.append(x);span.close(r)
            if valid(r):prefix+=x['action']['digit'];errors=0
            else:
                errors+=1
                if span.allowed():time.sleep(3*errors)
        persist(p.with_suffix('.frozen.json'),finish(case,job,log))
        return 'cached' if existed else 'frozen'
def execute(a,cases):
    assert 1<=a.workers<=3 and 0<a.cap<=1400 and not (ROOT/'ops/STOP_API').exists()
    assert time.time()+145<min(API_STOP,a.until)
    signal.signal(signal.SIGALRM,lambda *_:os._exit(94))
    signal.alarm(max(1,int(min(API_STOP,a.until)-time.time())))
    persist(flag(a.level,a.stage),scope(cases,a.level,a.stage))
    runs=jobs(cases,a.level,a.stage)
    span=Span(a,sum(credits(x['response']) or 0 for j in runs for x in load(path(j))))
    secret=key()
    print(ts(),'planned',len(runs),'prior',round(span.total,2),flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        state=Counter()
        for seed in SEEDS:
            q=[pool.submit(one,secret,span,cases[j[0]],j) for j in runs if cases[j[0]]['seed']==seed]
            try:
                for f in as_completed(q):state[f.result()]+=1
            except Exception:
                span.stop=True
                for f in q:f.cancel()
                raise
            if q and state['paused']:break
    print(ts(),dict(state),round(span.total,3),flush=True)
    if a.stage=='trial' and not state['paused']:print(check_trial(cases,a.level),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--plan',action='store_true')
    p.add_argument('--level',choices=LEVELS,default='high')
    p.add_argument('--stage',choices=STAGES,default='trial')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--cap',type=float,default=450)
    p.add_argument('--until',type=int,default=API_STOP)
    a=p.parse_args()
    cases=data()
    print('wave',digest(persist(PLAN,manifest(cases))),flush=True)
    if not a.plan:execute(a,cases)
