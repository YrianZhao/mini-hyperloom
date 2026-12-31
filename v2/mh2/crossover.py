"""Paired replay without and with a measured summary from another engine.

The controller only opens the first two discovery rounds. A separate module
resolves the second sample of inputs after the journals are frozen.
"""
from __future__ import annotations
import argparse,fcntl,itertools,os,signal,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from . import agent_run as runner
from .agency import Session
from .arc_audit import official_input
from .common import API_STOP,read,rng,digest
from .design import persist
from .episode import Episode,parse_cfg,pack
from .host_design import BASE,menu
from .host_loop import context
from .zhipu import invoke,key,MODELS,ts,save

POOL=('C01','C06','C09','C15','C24','C29','C33','C34')
POINTS=tuple('K'+str(i) for i in range(1,9))
PLANS=BASE/'plans'
JOURNALS=BASE/'api'/'crossover'/'priority'
TOKEN_MAX=4800
PHASES={'primary':(('high',False),('high',True)), 'effort':(('low',False),('max',False))}

def rename(turn):
    assert 0<=turn<8
    codes=list(POOL)
    rng('transfer-2021-menu').shuffle(codes)
    return {'B':'B',**dict(zip(POINTS,codes[turn:]+codes[:turn],strict=True))}

def inputs():
    a=context(2,'v');b=context(2,'s')
    assert set(a.rows)&set(b.rows)==set(POOL)|{'B'}
    for code in ('B',*POOL):
        left,right=[read(BASE/'plans'/(ep.rows[code]+'.json')) for ep in (a,b)]
        for k in ('ordered','cid','seed','config','split','index_sha'):assert left[k]==right[k]
        assert left['split']=='search' and left['seed']==2021
        assert a.config[code]==b.config[code]==menu()[code]
    return a,b

def source_ranking(src):
    order=sorted(POOL,key=lambda c:(-src.score[c]['G'],c))
    ok=[c for c in order if src.score[c]['ok']]
    bad=[c for c in order if not src.score[c]['ok']]
    assert len(ok)>=2
    return ok,bad

def summary(src):
    ok,bad=source_ranking(src)
    vals=[]
    for c in ['B']+ok[:3]+bad[:1]:
        r=src.score[c]
        vals.append([list(parse_cfg(src.config[c])),r['ok'],round(r['G'],6),round(r['G']/src.score['B']['G']-1,5),
               round(r['urgent'],3),round(r['ordinary'],3),round(r['cache'],5) if r['cache'] is not None else None])
    cal=src.cal
    return (f'源经验取自 vLLM 0.20.2 CPU，相同模型、输入和发单规则。源时限 U {cal["S"]} 秒、D {cal["P"]} 秒。'
         '源中第二项是每步总token预算，目标则为预填充分块。调度和缓存实现、时限均可不同。'
         '以下按基线、G最高的至多三个达标项、G最高的至多一个未达标项排列。'
         '每行是[参数数组,达标,G,相对基线增幅,U秒,D秒,缓存复用比例]。只供参考，须按目标实测决定。\n'+pack(vals))

class Transfer(Episode):
    def __init__(self,src,target,turn,hint):
        self.tag='cpu-transfer'
        self.key=f'swap-{turn}-'+('vllm' if hint else 'plain')
        self.ids=rename(turn)
        self.points=list(POINTS)
        self.config={a:target.config[c] for a,c in self.ids.items()}
        self.cal=target.cal
        self.score={a:target.score[c] for a,c in self.ids.items()}
        self.visible={}
        for a,c in self.ids.items():
            self.visible[a]=dict(id=a,**{k:v for k,v in target.visible[c].items() if k!='cid'})
            assert not {'tag','begin','end','run','cid','max_tail'}&set(self.visible[a])
        self.budget=2
        self.hint=summary(src) if hint else None
        self.latest=max(r['end'] for ep in (src,target) for r in ep.score.values())
    def offer(self):
        opts=[[a,*parse_cfg(c)] for a,c in self.config.items()]
        return ('目标是调好 SGLang 0.5.11 上的 Qwen3-1.7B，CPU三核FP32，按给定输入贪心提取六位编码。'
           '一次到齐12条，U是4条紧急独立工单，每条128 token。D是8条普通工单，每条256 token，两本手册各四条共享前缀。'
           '按顺序切成同步小批，每小批一起完成才交付，然后发下一批。fifo反复两条不同手册的D接一条U；'
           'group将D按手册排列，每两条D接一条U；urgent先全部U、再把D按手册排列。'
           f'从第一批发出起，U和D最晚各{self.cal["S"]}秒和{self.cal["P"]}秒，全部要准时答对。'
           'G为按时答对数/整批秒数。启动和一次预热不计时。尽量提高G，B可能已超时。'
           f'换两套同分布输入后仍要全部按时答对且各比各自B的G至少多max(0.05乘该批B的G,{2*self.cal["sigma"]:.6f})。'
           '只可测两项不同非B设置，再提交其中一项或退回B。expect指本次测量G相对当前B的变化方向。'
           '候选是[编号,并发上限,预填充分块,前缀缓存开1关0,小批大小,顺序]\n'+pack(opts)+
           '\nurgent与ordinary为U和D各自最后交付秒数，cache为复用比例。ok代表全部正确准时。目标基线 '+pack(self.visible['B'])+
           ('\n'+self.hint if self.hint else ''))

def jobs(phase):
    blocks=list(range(8))
    rng('swap-blocks',phase).shuffle(blocks)
    queue=[]
    for turn in blocks:
        group=[(turn,m,l,h) for m in MODELS for l,h in PHASES[phase]]
        rng('swap-rows',phase,turn).shuffle(group)
        queue.extend(group)
    assert len(queue)==len(set(queue))==48
    return queue
def path(j):
    turn,m,l,h=j
    return JOURNALS/f'{turn}_{m}_{l}_{int(h)}.jsonl'
def spec_file(phase):return PLANS/f'crossover-{phase}.json'
def design(src,target,phase):
    return dict(version=1,plan=digest((PLANS/'20-跨框架经验与换名重复.md').read_bytes()),offer=summary(src),
          tables={e.engine:{c:digest(e.score[c]) for c in ('B',*POOL)} for e in (src,target)},
          cal={e.engine:e.cal for e in (src,target)},layout=[rename(i) for i in range(8)],limit=TOKEN_MAX,
          steps=3,jobs=[list(j) for j in jobs(phase)],deadline=API_STOP)

def recover(ep,j,raw):
    _,m,l,_=j
    session=Session(ep);bad=0;latest=ep.latest-1.5
    for row in raw:
        v=row['response']
        stage,msg,tools=session.prepare()
        assert row['episode']==ep.key and row['step']==len(session.moves)+1 and row['stage']==stage
        assert v['model']==m and v['effort']==l and v['max_tokens']==TOKEN_MAX
        assert v.get('actual') in (None,m) and v['input_hash']==official_input(v,msg,tools)
        start=datetime.fromisoformat(v['utc']).timestamp()
        end=datetime.fromisoformat(row['recorded']).timestamp()
        assert latest<=start and start+v['seconds']<=end+.1 and end<API_STOP+1
        latest=end
        if runner.valid(v):
            assert row['action']==session.advance(v);bad=0
        else:
            bad+=1
            assert bad<=3 and 'action' not in row
    return session,bad

def work(secret,src,target,j,span):
    t,m,l,h=j
    ep=Transfer(src,target,t,h)
    f=path(j)
    log=runner.load(f)
    s,bad=recover(ep,j,log)
    while not s.done:
        if bad>=3 or not span.reserve():return False
        stage,msg,tools=s.prepare()
        r=invoke(secret,m,l,msg,tools=tools,limit=TOKEN_MAX,timeout=129,deadline=span.until)
        entry=dict(episode=ep.key,step=len(s.moves)+1,response=r,stage=stage,recorded=ts())
        if runner.valid(r):
            entry['action']=s.advance(r);bad=0
        else:bad+=1
        save(f,entry)
        log.append(entry)
        span.close(r)
        if bad and span.allowed():time.sleep(3*bad)
    persist(f.with_suffix('.frozen.json'),runner.receipt(s,log))
    return True

def run(a):
    assert 1<=a.workers<=3 and 0<a.cap<=950 and time.time()+150<min(API_STOP,a.until)
    signal.signal(signal.SIGALRM,lambda *_:os._exit(94))
    signal.alarm(max(1,int(min(a.until,API_STOP)-time.time())))
    src,target=inputs()
    if a.phase=='effort':
        assert read(spec_file('primary'))==design(src,target,'primary')
        for j in jobs('primary'):
            ep=Transfer(src,target,j[0],j[-1]);raw=runner.load(path(j))
            s,bad=recover(ep,j,raw)
            assert s.done and runner.receipt(s,raw)==read(path(j).with_suffix('.frozen.json'))
    queue=jobs(a.phase)
    persist(spec_file(a.phase),design(src,target,a.phase))
    estimate=sum(runner.credits(v['response']) or 0 for j in queue for v in runner.load(path(j)))
    span=runner.Span(a,estimate)
    secret=key()
    print(ts(),'prior estimate',round(estimate,3),flush=True)
    def do(j):return work(secret,src,target,j,span)
    with ThreadPoolExecutor(a.workers) as pool:
        for k in range(0,len(queue),a.workers):
            if not all(list(pool.map(do,queue[k:k+a.workers]))):break
    print(ts(),'frozen',sum(path(j).with_suffix('.frozen.json').exists() for j in queue),'est',round(span.total,3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=tuple(PHASES))
    p.add_argument('--until',type=int,default=API_STOP)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--cap',type=float,default=440)
    a=p.parse_args()
    os.umask(0o077)
    JOURNALS.mkdir(parents=True,exist_ok=True)
    with (JOURNALS/'controller.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)
