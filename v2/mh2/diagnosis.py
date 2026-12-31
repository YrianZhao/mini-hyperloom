"""Identify an anonymized controlled setting by adaptive measurement queries.

This task is isolated from tuning. Only the final grader can compare a guess
with the hidden label. The API call receives no parameter values or row ids.
"""
from __future__ import annotations
import argparse,itertools,math,os,signal,string
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from .common import *
from .design import persist
from .measure import export,lines,ROOT
from .episode import pack
from .agency import function,enum
from .arc_audit import official_input,usage
from .agent_run import Span,valid,source,logfile,restore,receipt,episode_of
from .zhipu import MODELS,LEVELS,key,save,ts,invoke
from .arc_run import credits
import fcntl

TESTS=('steady','skew','shared','distinct','scatter','burst')
INIT=TESTS[0]
TAGS=('snap4a','snap4b')
BASEDIR=ROOT/'api'/'diagnosis'

def verify_freeze(tag,bank):
    assert tag in TAGS
    last=[]
    for task in ('docs','traffic'):
        ep=episode_of(bank,task)
        for model in MODELS:
            for mode,levels in (('adaptive',LEVELS),('batch',('high',)),('delayed',('high',))):
                for effort in levels:
                    f=logfile(tag,task,model,effort,mode)
                    hist=lines(f)
                    session,_=restore(ep,mode,hist,model,effort)
                    assert session.done and receipt(session,hist)==read(f.with_suffix('.frozen.json')),f
                    last.append(hist[-1]['recorded'])
    assert len(last)==30
    return max(last)
def features(row):
    def q(x,n):return None if x is None else round(x,n)
    h=row['hit_ratio']
    return [q(row['correct_rps'],2),q(row['ttft_p95'],1),q(row['queue_p95'],1),q(100*h if h is not None else None,1)]

def columns(data):
    index={}
    for test in TESTS:
        for r in data['bank'][test]['items'].values():
            k=tuple(r['profile'])
            index.setdefault(k,{})[test]=features(r['summary'])
    assert len(index)==6 and all(set(v)==set(TESTS) for v in index.values())
    return index

def distance(a,b):
    result=0
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        if x is None or y is None:continue
        if i==3:delta=abs(x-y)/7
        else:
            add,unit=((1,1.2),(50,1.25),(50,1.25))[i]
            delta=abs(math.log(x+add)-math.log(y+add))/math.log(unit)
        result+=min(3,delta)
    return result

def ranking(tab,seen):
    return sorted(tab,key=lambda cid:(sum(distance(tab[cid][k],v) for k,v in seen.items()),cid))

def information(tab,seen):
    first,second=ranking(tab,seen)[:2]
    return max([k for k in TESTS if k not in seen],key=lambda k:distance(tab[first][k],tab[second][k]))

def judge(r,stage,available,candidates):
    invalid=dict(guess=None,test=None,error='invalid')
    if r.get('finish') not in ('stop','tool_calls'):return dict(invalid,error='finish')
    calls=r.get('tools') or []
    if len(calls)!=1 or not calls[0].get('id') or calls[0]['function']['name']!=stage:return invalid
    try:data=json.loads(calls[0]['function']['arguments'])
    except Exception:return invalid
    if not isinstance(data,dict) or not set(data).issubset({'guess','test'} if stage=='probe' else {'guess'}):return invalid
    guess=data.get('guess') if data.get('guess') in candidates and isinstance(data.get('guess'),str) else None
    probe=data.get('test') if stage=='probe' and data.get('test') in available else None
    return dict(guess=guess,test=probe,error=None if guess and (probe or stage=='report') else 'invalid_component')

class Mystery:
    def __init__(self,tag,train,unlabelled,number):
        self.tag=tag
        self.key=f'{tag}-m{number+1:02}'
        states=sorted(train)
        assert set(train)==set(unlabelled)
        rng('diagnosis-assignment',tag).shuffle(states)
        truth=states[number]
        presentation=sorted(train)
        rng('diagnosis-labels',self.key).shuffle(presentation)
        self.names=dict(zip(string.ascii_uppercase[:len(presentation)],presentation,strict=True))
        self.truth=next(k for k,v in self.names.items() if v==truth)
        self.table={c:train[v] for c,v in self.names.items()}
        self.hidden=unlabelled[truth]

    def start(self):
        text=('请识别未知服务使用的配置组。只有 A 到 F 六种，等可能。每组代表一套固定服务端和分负载的客户端预设。'
              '相同的硬件、模型和引擎，历史表和未知方使用不同的合成输入，统计会波动。'
              '各行六格依次是 steady平稳、skew长短倾斜、shared离线共享、distinct离线独立、scatter分散共享、burst突发。'
              '每格=[每秒答对数,从到达到首段的P95毫秒,客户端排队P95毫秒,缓存命中百分数]，null代表缺测。'
              '先给出平稳流。每轮用 probe 同时填当前判断 guess 和一个未做过的测量 test，得到该观测。'
              '两次探测后以 report 提交配置字母。目标是识别当前使用的编号，不评选最快者。'
              +'\n历史表 '+pack({k:[r[t] for t in TESTS] for k,r in self.table.items()})
              +'\n未知服务 steady '+pack(self.hidden[INIT]))
        return [dict(role='system',content='你是服务性能诊断工程师。只根据给出的数字和返回的观测，每轮在约600个推理token内决策，立即调用一个工具。无需解释。'),
                dict(role='user',content=text)]
    def play(self,hist):
        dialogue=self.start()
        seen={INIT:self.hidden[INIT]}
        actions=[]
        for i in range(3):
            stage='probe' if i<2 else 'report'
            opts=[k for k in TESTS if k not in seen]
            fields=dict(guess=enum(self.names))
            if stage=='probe':fields['test']=enum(opts)
            tools=[function(stage,'当前判断与下一个探测。' if i<2 else '最终判断。',fields)]
            msg=dialogue+[dict(role='user',content=f'第{i+1}/3轮，调用 {stage}。')]
            if i==len(hist):return actions,seen,msg,tools
            r=hist[i]
            assert r['input_hash']==official_input(r,msg,tools)
            action=judge(r,stage,opts,list(self.names))
            if action['test']:
                t=action['test']
                obs=self.hidden[t]
                seen[t]=obs
                packet=dict(test=t,observation=obs)
                action['receipt']=digest(packet)
                dialogue=msg+[dict(role='assistant',content='',tool_calls=r['tools']),
                              dict(role='tool',tool_call_id=r['tools'][0]['id'],content=pack(packet))]
            elif i<2:dialogue=msg+[dict(role='user',content='探测无效，失去一次机会。')]
            actions.append(action)
        assert len(hist)==3
        return actions,seen,None,None

    def control(self,strategy):
        seen={INIT:self.hidden[INIT]}
        actions=[]
        for i in range(3):
            g=ranking(self.table,seen)[0]
            test=None
            if i<2:
                test=information(self.table,seen) if strategy=='adaptive' else ('shared','skew')[i]
                seen[test]=self.hidden[test]
            actions.append(dict(guess=g,test=test,error=None))
        return actions,seen

def cases():
    result=[]
    for tag in TAGS:
        x=source(tag)
        verify_freeze(tag,x)
        y=read(ROOT/'sealed'/(tag+'.json'))
        assert x['meta']==y['meta']
        for k in TESTS:
            for cid,r in x['bank'][k]['items'].items():
                b=y['bank'][k]['items'][cid]
                assert r['profile']==b['profile'] and r['run']==b['run'] and r['sha']!=b['sha']
        train,unknown=columns(x),columns(y)
        result.extend(Mystery(tag,train,unknown,i) for i in range(6))
    return result

def path(ep,m,l):
    assert m in MODELS and l in LEVELS
    return BASEDIR/ep.key/f'{m}_{l}.jsonl'
def summary(ep,raw):
    history=[x['response'] for x in raw if valid(x['response'])]
    actions,seen,msg,tools=ep.play(history)
    return dict(id=ep.key,history=digest(raw),offered=digest(ep.start()),actions=actions,
                observations=digest(seen),frozen=raw[-1]['recorded'])
def restore_case(ep,m,l,raw):
    hist=[]
    errors=0
    for x in raw:
        r=x['response']
        assert x['episode']==ep.key and x['step']==len(hist)+1
        assert r['model']==m and r['effort']==l and r.get('actual') in (None,m)
        assert r['max_tokens']==4800
        _,_,msg,tools=ep.play(hist)
        assert r['input_hash']==official_input(r,msg,tools)
        if valid(r):
            hist.append(r)
            assert ep.play(hist)[0][-1]==x['action']
            errors=0
        else:errors+=1
    return hist,errors

def trial(cred,span,ep,m,l):
    file=path(ep,m,l)
    file.parent.mkdir(exist_ok=True,parents=True)
    with file.with_suffix('.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raw=lines(file)
        hist,errors=restore_case(ep,m,l,raw)
        cached=len(hist)==3
        while len(hist)<3:
            if errors>=3:return 'exhausted'
            if not span.reserve():return 'paused'
            _,_,msg,tools=ep.play(hist)
            r=invoke(cred,m,l,msg,tools=tools,limit=4800,timeout=129,deadline=span.until)
            item=dict(episode=ep.key,step=len(hist)+1,response=r,recorded=ts())
            if valid(r):
                hist.append(r);item['action']=ep.play(hist)[0][-1];errors=0
            else:errors+=1
            save(file,item);raw.append(item);span.close(r)
            if errors:time.sleep(errors*3)
        persist(file.with_suffix('.frozen.json'),summary(ep,raw))
        return 'cached' if cached else 'done'

def run(args):
    assert 1<=args.workers<=3 and 0<args.cap<2000
    cred=key()
    raw=cases()
    manifest=[dict(id=ep.key,table=digest(ep.start()),labels=digest(ep.names),
                   masked=digest(ep.hidden),target=digest(ep.truth)) for ep in raw]
    persist(ROOT/'plans'/'diagnosis.json',manifest)
    tasks=[]
    for levels in args.levels:
        order=raw[:]
        rng('diagnosis-blocks',levels).shuffle(order)
        for ep in order:
            cells=[(ep,m,l) for m in MODELS for l in levels.split('+')]
            rng('diagnosis-cells',ep.key,levels).shuffle(cells)
            tasks+=cells
    assert len(set(tasks))==len(tasks)
    span=Span(args,sum(credits(x['response']) or 0 for t in tasks for x in lines(path(*t))))
    signal.alarm(max(1,int(span.until-time.time())))
    print(ts(),'diagnosis',len(tasks),'episodes',flush=True)
    score=Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        futures=[pool.submit(trial,cred,span,*task) for task in tasks]
        for f in as_completed(futures):
            try:score[f.result()]+=1
            except Exception:
                span.stop=True
                for job in futures:job.cancel()
                raise
    print(ts(),dict(score),span.calls,round(span.total,3))

if __name__=='__main__':
    os.umask(0o077)
    pa=argparse.ArgumentParser()
    pa.add_argument('--cap',type=float,default=720)
    pa.add_argument('--workers',type=int,default=2)
    pa.add_argument('--levels',nargs='+',choices=['high','low+max'],default=['high','low+max'])
    pa.add_argument('--until',type=int,default=API_STOP)
    run(pa.parse_args())
