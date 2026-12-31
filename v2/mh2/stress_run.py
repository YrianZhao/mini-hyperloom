"""Same input and 36 candidates per engine. No SSH or open-ended tools."""
from __future__ import annotations
import argparse,signal,time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from .stress_design import *
from .host_audit import score,get,calibrate
from .agency import Session
from .episode import Episode,parse_cfg,pack,suggest
from .agent_run import valid
from .arc_audit import official_input
from .measure import lines
from .zhipu import invoke,key,save,ts

class Group(Episode):
    def __init__(self,d):
        self.engine=d['engine'];self.meta=d
        self.tag='stress'+self.engine
        self.key='stress17-shift'
        self.task='urgent'
        self.config=menu()
        assert self.config==d['menu']
        self.ids={k:k for k in self.config}
        self.points=sorted(set(self.ids)-{'B'})
        self.cal=d['limits'];self.budget=d['budget']
        self.score={};self.visible={};self.rows={}
    def add(self,tag):
        r=score(tag,self.cal)
        cid=r['cid']
        assert cid not in self.rows and cid in self.ids
        self.rows[cid]=tag;self.score[cid]=r
        self.visible[cid]={k:round(v,6) if isinstance(v,float) else v for k,v in r.items()
                    if k not in ('tag','begin','end','max_tail')}
    def offer(self):
        name='SGLang 0.5.11' if self.engine=='s' else 'vLLM 0.20.2'
        chunk='预填充分块' if self.engine=='s' else '每步总token预算'
        return (f'你在为{ name }调参。Qwen3-1.7B、三核CPU、FP32、贪心生成六位编码。'
            '12条工单一起到达。U为4条紧急单，输入各128 token；D为8条普通单，输入各256 token，'
            '分为两组。搜索数据中每组四单共享同一份手册前缀。'
            '复验有两套全新输入，第一套仍是每组四单共享，第二套分组标签保留但所有手册相互独立。'
            '所有数据使用同一配置。每次测量全新服务，先独立预热，计时不含启动和预热。'
            '按队列次序切成同步小批，同小批的全部工单完成时才同时交付，然后才发下一批。'
            'fifo按两份不同组D接一条U重复；group将D按组排列，每两条D接一条U；urgent先做全部U，再按组做D。'
            f'从首批发出到U全部交付不超过{self.cal["S"]}秒，D不超过{self.cal["P"]}秒。全部必须答对且准时。'
            'G等于按时答对条数除以总秒数。B为欠佳的当前配置，可能超时。'
            f'目标为使两次复验G相对各自B的平均增量最大。任一次未全达标或增量不到max(该次B的G乘0.05,{2*self.cal["sigma"]:.6f})，'
            '两次保留收益都算0。最多试3个不同的非B设置，最后只能交已试编号或B。expect是预测当前搜索批G相对B的方向。'
            '\n候选[编号,并行上限,'+chunk+',前缀缓存1开0关,小批大小,顺序] '+
            pack([[k,*parse_cfg(v)] for k,v in self.config.items()])+
            '\n观测的urgent与ordinary为U、D各自最迟完成秒数，cache为复用比例，ok为全部准时正确。已知 '+pack(self.visible['B']))

def setup(e,prior):
    folder=area(e)
    d=read(folder/'design.json')
    assert d==design(e,calibrate(e))
    ep=Group(d)
    ep.add(label(e)+'base')
    for i in range(1,prior+1):
        r=read(folder/f'round{i}.json')
        for c in r['order']:
            tag=r['physical'][c]
            ep.add(tag)
            assert ep.rows[c]==tag and ep.score[c]['begin']>=r['decided']-1.5
    return ep
def journal(e,actor,i):
    assert actor in CONDITIONS and 1<=i<=4
    return area(e)/f'api-{actor}-{i}.jsonl'
def actors(i):
    a=list(ACTORS)
    rng('stress-actors',i).shuffle(a)
    return a
def delivery(ep,i,actions,decided):
    assert set(actions)==set(ACTORS)
    unique=sorted({c for take in actions.values() for c in take['action']['unlocked']}-set(ep.rows))
    rng('stress-cold',i).shuffle(unique)
    physical={c:label(ep.engine)+f'r{i}-'+c.lower() for c in unique}
    return dict(stage=i,decided=decided,order=unique,physical=physical,actions=actions,offer=digest(ep.offer().encode()))
def confirmation(ep,r):
    picks={k:r['actions'][k]['action'].get('proposal','B') for k in ACTORS}
    auto={k:ep.best(r['actions'][k]['prior']) for k in ACTORS}
    chosen=sorted((set(picks.values())|set(auto.values()))-{'B'})
    rng('stress-hold').shuffle(chosen)
    order=['B']+chosen
    held=[[label(ep.engine)+f'check{i}-'+c.lower(),'test',seed,c] for i,seed in enumerate(STAGE['test'],1)
       for c in (order if i==1 else list(reversed(order)))]
    return dict(selected=picks,auto=auto,held_order=held,locked=r['decided'],receipt=digest(r))
def jobs_for(ep,i,decision):
    assert i<=3
    return [[decision['physical'][c],'search',2111,c] for c in decision['order']]

def observe(ep,actor,i,token=None,replay=False):
    e=ep.engine
    if actor in TRAD:
        rnd=rng(ep.key,'non-model',actor)
        prior=[]
        for k in range(1,i):
            point=suggest(ep,actor,prior,rnd)
            val=read(area(e)/f'round{k}.json')['actions'][actor]
            assert val['action']['unlocked']==[point] and val['prior']==prior
            prior.append(point)
        a=dict(valid=True,unlocked=[],reason='ok')
        if i==4:a['proposal']=ep.best(prior)
        else:a['unlocked'].append(suggest(ep,actor,prior,rnd))
        return dict(prior=prior,action=a)
    model,level,mode=CONDITIONS[actor]
    state=Session(ep,mode)
    for k in range(1,i):
        t=read(area(e)/f'round{k}.json')['actions'][actor]
        r=lines(journal(e,actor,k))[-1]['response']
        assert t['api']==digest(r) and t['prior']==state.seen
        assert state.determine(r)[1]==t['action']
        state.advance(r)
    path=journal(e,actor,i)
    stored=lines(path)
    stage,msgs,tools=state.prepare()
    assert stage==('submit' if i==4 else 'measure')
    if not replay and (not stored or not valid(stored[-1]['response'])):
        assert token and len(stored)<3 and time.time()+145<API_STOP
        assert not (BASE/'ops/STOP_API').exists()
        if any(x['response'].get('actual') not in (None,model) for x in stored):
            raise RuntimeError('different provider model')
        r=invoke(token,model,level,msgs,limit=ep.meta['token_max'],tools=tools,timeout=130,deadline=API_STOP)
        save(path,dict(response=r,digest=digest(r),recorded=ts(),stage=i))
        stored=lines(path)
    assert 1<=len(stored)<=3 and all(not valid(x['response']) for x in stored[:-1])
    latest=max(v['end'] for v in ep.score.values())
    for x in stored:
        r=x['response']
        assert x['stage']==i and x['digest']==digest(r) and r['model']==model and r['effort']==level
        assert r['max_tokens']==ep.meta['token_max'] and r.get('actual') in (None,model)
        assert official_input(r,msgs,tools)==r['input_hash']
        begin=datetime.fromisoformat(r['utc']).timestamp()
        assert latest<=begin+1.5 and begin+r['seconds']<API_STOP+1
        assert begin+r['seconds']<=datetime.fromisoformat(x['recorded']).timestamp()+.05
    if not valid(r):raise RuntimeError(f"provider interruption {r.get('status')}")
    prior=list(state.seen)
    # Current observations do not exist yet. Only prior steps can be advanced.
    _,action=state.determine(r)
    return dict(prior=prior,api=digest(r),action=action)

def run(e,i,workers):
    assert i in (1,2,3,4) and 1<=workers<=3
    assert time.time()+145<API_STOP and not (BASE/'ops/STOP_API').exists()
    signal.signal(signal.SIGALRM,lambda *_:os._exit(94))
    signal.alarm(max(1,int(API_STOP-time.time())))
    ep=setup(e,i-1)
    file=area(e)/f'round{i}.json'
    if not file.exists():
        credential=key()
        order=actors(i)
        def one(actor):return actor,observe(ep,actor,i,token=credential)
        # Bounded batches. A platform failure prevents start of the next batch.
        actions={}
        with ThreadPoolExecutor(workers) as pool:
            for k in range(0,len(order),workers):
                actions.update(pool.map(one,order[k:k+workers]))
        persist(file,delivery(ep,i,actions,stamp()))
    r=read(file)
    assert r==delivery(ep,i,r['actions'],r['decided'])
    if i<=3:
        emit(e,'round'+str(i),jobs_for(ep,i,r))
    else:
        frozen=persist(area(e)/'confirmation.json',confirmation(ep,r))
        emit(e,'confirm',frozen['held_order'])
    print('valid decisions',sum(v['action']['valid'] for v in r['actions'].values()),'fresh',len(r['order']))

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('engine',choices=('s','v'))
    p.add_argument('stage',choices=('init','1','2','3','4','audit'))
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    if a.stage=='init':initialize(a.engine,calibrate(a.engine))
    elif a.stage=='audit':
        from .stress_audit import audit
        audit(a.engine)
    else:run(a.engine,int(a.stage),a.workers)
