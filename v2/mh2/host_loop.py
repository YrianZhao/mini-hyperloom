"""Causal CPU study. The local controller writes a new whitelist only after proposals."""
from __future__ import annotations
import argparse,os,signal,time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from statistics import mean
from .host_design import *
from .host_audit import get,score,calibrate
from .common import *
from .live import choose
from .agency import Session
from .episode import Episode,parse_cfg,pack,suggest
from .arc_audit import usage,official_input
from .agent_run import valid
from .zhipu import key,MODELS
from .measure import lines,export

class Context(Episode):
    def __init__(self,cal,e="s"):
        LAB=workspace(e)
        self.meta=read(LAB/'design.json')
        assert self.meta==specification(e)
        self.tag=prefix(e)+'17'
        self.key='host17-live'
        self.engine=e
        self.task='priority'
        self.budget=3
        self.config=menu()
        self.points=sorted(set(self.config)-{'B'})
        self.ids={c:c for c in self.config}
        self.visible={};self.score={};self.rows={}
        self.cal=cal
    def add(self,tag):
        v=score(tag,self.cal)
        c=v['cid']
        assert c in self.config and c not in self.score
        self.score[c]=v;self.rows[c]=tag
        self.visible[c]={k:round(x,6) if isinstance(x,float) else x for k,x in v.items()
                     if k not in ('tag','begin','end','max_tail')}
        if c=='B':self.start_threshold=max(.05*v['G'],2*self.cal['sigma'])
    def offer(self):
        choices=[[k,*parse_cfg(v)] for k,v in self.config.items()]
        engine='SGLang 0.5.11' if self.engine=='s' else 'vLLM 0.20.2'
        parameter='预填充分块' if self.engine=='s' else '每步总token预算'
        return (f'现调优一套{engine} Qwen3-1.7B服务，CPU 3核，FP32，无GPU。任务是一次性到齐的12条工单。'
                '普通单D用两份不同的256 token手册，每种手册4条共享前缀；紧急单U为4条互相独立的128 token输入。'
                '每单贪心生成一个6位编码。服务每次全新启动，计时不含启动和预热。按指定顺序切成同步小批，'
                '前一小批全部完成才发下一小批，同批一起交付。'
                'fifo为每两条来自不同手册的D接一条U。group把D按手册排列，每两条插一条U。urgent先所有U，再按手册排D。'
                f'从首批派发到U全完成不得超过{self.cal["S"]}秒，D全完成不得超过{self.cal["P"]}秒。'
                '必须全答对且全准时。G为按时答对数/整批秒数。B为故意设置的慢基线，也可能违反时限。'
                f'目标是在另两套新输入都通过且都超过B至少max(对应B的G乘0.05,{2*self.cal["sigma"]:.6f})条/秒时最大化G。'
                '最多选3个不同的非B设置实测。最后交一个测过的ID或保留B。expect预测G相比当前B的方向，5%内为flat。'
                f'\n候选为[ID,服务并发,{parameter},前缀缓存1开0关,同步小批大小,顺序] '+pack(choices)+
                '\n观测中urgent/ordinary为U、D全交付秒数，cache为输入复用比例，ok为质量时限通过。基线 '+pack(self.visible['B']))

def context(prior,e='s'):
    LAB=workspace(e)
    limits=read(LAB/'limits.json')
    assert limits==calibrate(e)
    ep=Context(limits,e)
    ep.add(prefix(e)+'base')
    for i in range(1,prior+1):
        r=read(LAB/f'round{i}.json')
        for k in r['order']:
            tag=r['physical'][k]
            ep.add(tag)
            assert ep.score[k]['tag']==get(tag)[0]['tag']
            assert ep.score[k]['begin']>=r['decided']-1.5
    return ep

def delivery(ep,i,actions,decided):
    extra=sorted({c for row in actions.values() for c in row['action']['unlocked']}-set(ep.rows))
    rng(ep.key,i,'delivery').shuffle(extra)
    targets={c:f'{prefix(ep.engine)}r{i}-{c.lower()}' for c in extra}
    return dict(stage=i,episode=ep.key,actions=actions,physical=targets,order=extra,decided=decided,offer=digest(ep.offer().encode()))

def confirmations(ep,r):
    submitted={m:r['actions'][m]['action'].get('proposal','B') for m in NAMES}
    alternate={m:ep.best(r['actions'][m]['prior']) for m in NAMES}
    fresh=sorted(set(submitted.values())-{'B'})
    rng(ep.key,'confirmation').shuffle(fresh)
    order=['B']+fresh
    tasks=[(f'{prefix(ep.engine)}check{a}-{c.lower()}','test',seed,c)
         for a,seed in enumerate(STAGE['test'],1) for c in (order if a==1 else list(reversed(order)))]
    return dict(selected=submitted,diagnostic_auto=alternate,held_order=[list(x) for x in tasks],
                locked=r['decided'],receipt=digest(r))

def run(i,workers=2,e='s'):
    LAB=workspace(e)
    assert i in (1,2,3,4) and 1<=workers<=3 and time.time()+145<API_STOP
    if (BASE/'ops/STOP_API').exists():raise RuntimeError('suspended')
    signal.signal(signal.SIGALRM,lambda s,f:os._exit(94))
    signal.alarm(max(1,int(API_STOP-time.time())))
    persist(LAB/'limits.json',calibrate(e))
    ep=context(i-1,e)
    f=LAB/f'round{i}.json'
    if not f.exists():
        secret=key()
        def one(actor):return actor,choose(secret,ep,LAB,actor,i,API_STOP)
        with ThreadPoolExecutor(workers) as pool:actions=dict(pool.map(one,NAMES))
        persist(f,delivery(ep,i,actions,stamp()))
    r=read(f)
    assert r['stage']==i
    if i<=3:
        jobs('round'+str(i),[(r['physical'][k],'search',2021,k) for k in r['order']],e)
    else:
        sealed=persist(LAB/'confirmation.json',confirmations(ep,r))
        jobs('confirm',sealed['held_order'],e)
    print('valid decisions',sum(a['action']['valid'] for a in r['actions'].values()),'fresh',len(r['order']),flush=True)

def verify_decisions(last,e='s'):
    LAB=workspace(e)
    decisions=[];observed={};seen={m:[] for m in NAMES};traces=[]
    for i in range(1,last+1):
        ep=context(i-1,e)
        r=read(LAB/f'round{i}.json')
        assert r==delivery(ep,i,r['actions'],r['decided'])
        assert list(sorted(r['actions']))==sorted(NAMES)
        latest=max(x['end'] for x in ep.score.values())
        assert latest<=r['decided']+1.5
        expected=[construct(r['physical'][k],'search',2021,k) for k in r['order']]
        if i<4:assert read(LAB/f'round{i}-jobs.json')==expected
        for actor in NAMES:
            take=r['actions'][actor]
            assert take['prior']==seen[actor]
            info={}
            if actor in MODELS:
                s=Session(ep)
                for j in range(1,i):
                    resp=lines(LAB/f'api-{actor}-{j}.jsonl')[-1]['response']
                    s.advance(resp)
                raw=lines(LAB/f'api-{actor}-{i}.jsonl')
                assert len(raw)<=3 and all(not valid(x['response']) for x in raw[:-1])
                _,msgs,tools=s.prepare()
                for x in raw:
                    v=x['response'];begin=datetime.fromisoformat(v['utc']).timestamp()
                    assert latest<=begin+1.5 and begin+v['seconds']<=r['decided']+.2
                    assert v['model']==actor and v['effort']=='high' and v['max_tokens']==4800
                    assert v.get('actual') in (None,actor) and x['digest']==digest(v)
                    assert v['input_hash']==official_input(v,msgs,tools)
                resp=raw[-1]['response']
                assert valid(resp) and take['api']==digest(resp)
                _,a=s.determine(resp)
                info=usage(resp);info.update(api_begin=begin,api_digest=digest(resp),input_digest=resp['input_hash'])
            else:
                a=choose(None,ep,LAB,actor,i,API_STOP)['action']
            assert take['action']==a
            prior=seen[actor][:]
            seen[actor].extend(a['unlocked'])
            traces.append(dict(stage=i,actor=actor,prior=prior,unlocked=a['unlocked'],proposal=a.get('proposal'),valid=a['valid'],
                     reason=a['reason'],focus=a.get('focus'),direction=a.get('expect'),prior_latest_end=latest,
                     decided=r['decided'],fresh=r['order'],**info))
        decisions.append(r)
    if last:export(BASE/f'report/{prefix(e)}_actions.csv',traces)
    return decisions

def audit(strict=True,e='s'):
    LAB=workspace(e)
    d=read(LAB/'design.json')
    assert d==specification(e)
    expected_train=[construct(*item) for item in training(e)]
    assert read(LAB/'training-jobs.json')==expected_train
    k=len(list(LAB.glob('round[1-4].json')))
    rs=verify_decisions(k,e)
    if k!=4:
        if strict:raise ValueError('unfinished CPU session')
        return []
    ep=context(3,e)
    frozen=confirmations(ep,rs[-1])
    assert frozen==read(LAB/'confirmation.json')
    plans=read(LAB/'confirm-jobs.json')
    assert plans==[construct(*a) for a in frozen['held_order']]
    previous=frozen['locked']
    check={}
    for tag,_,seed,cid in frozen['held_order']:
        try:v=score(tag,ep.cal)
        except FileNotFoundError:
            if strict:raise
            return []
        assert v['cid']==cid and v['begin']>=previous-1.5
        previous=v['end']
        check[seed,cid]=v
    rows=[];pairs=[]
    for actor in NAMES:
        choice=frozen['selected'][actor];picked=rs[-1]['actions'][actor]['prior']
        assert choice in ['B']+picked
        gains=[]
        for seed in STAGE['test']:
            a=check[seed,'B'];b=check[seed,choice]
            threshold=max(.05*a['G'],2*ep.cal['sigma'])
            delta=b['G']-a['G']
            ok=(b['ok'] and choice!='B' and delta>=threshold)
            if ok:gains.append(delta)
            pairs.append(dict(actor=actor,seed=seed,baseline=a['tag'],run=b['tag'],cid=choice,base_ok=a['ok'],
                    base_G=a['G'],actual_G=b['G'],delta=delta,threshold=threshold,passed=ok,quality_latency=b['ok'],
                    correct=b['correct'],timely=b['timely'],regular=b['ordinary'],urgent=b['urgent'],hit=b['cache']))
        rows.append(dict(actor=actor,chosen=choice,config=ep.config[choice],seen=picked,diagnostic_auto=frozen['diagnostic_auto'][actor],
                  search_ok=ep.score[choice]['ok'],search_G=ep.score[choice]['G'],passed=len(gains)==2,
                  gain=mean(gains) if len(gains)==2 else 0))
    export(BASE/f'report/{prefix(e)}_search.csv',[dict(v,config=ep.config[c]) for c,v in ep.score.items()])
    export(BASE/f'report/{prefix(e)}_pairs.csv',pairs)
    export(BASE/f'report/{prefix(e)}_outcomes.csv',rows)
    print('CPU agents verified',len(rows),'kept',sum(r['passed'] for r in rows))
    return rows

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('stage')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--engine',choices=['s','v'],default='s')
    args=p.parse_args()
    if args.stage=='audit':audit(e=args.engine)
    else:run(int(args.stage),args.workers,args.engine)
