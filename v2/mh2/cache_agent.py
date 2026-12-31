"""Local GLM decision sessions. No remote service, hidden plan scores or oracle in prompts."""
from __future__ import annotations
import argparse,fcntl,os,re,signal,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from .cache_cpu import COST,LIMIT,ORDERS,LEGAL,expense
from .cache_reference import data
from .agency import function
from .agent_run import valid,Span,load,credits,key,ts,invoke,save,persist,MODELS,LEVELS,ROOT
from .arc_audit import official_input
from .episode import pack
from .common import *
MODES=('adaptive','delayed')
ALLOWED=MODES+('guided',)
GUIDE=('这是先试后改的搜索任务。不要枚举，不要心算总命中，也不需要先求全局最优。'
       '第一步只看一个相邻波次边界，用直觉选择能让相同文档位置靠近的一次局部调整，其余位置用原序。'
       '立即调用工具测量。后续每次只考虑一个局部改动。即使没有把握，也先提交一个合规且未测的计划。')
STEPS=4
LIMIT_TOKENS=4800
TOOL=[function('test_order','在空缓存上测试指定排程。传入含前导零的四位数字字符串。',dict(code={'type':'string'}))]

def message(case,mode):
    name='vLLM BlockPool，块长16，分块回收，释放时尾块先进入淘汰队列' if case['engine']=='v' else 'SGLang RadixCache，按 token 匹配，LRU 逐叶驱逐'
    when=('每轮告诉你每个请求的实际命中。可据此修改下一轮。' if mode!='delayed' else
          '本轮只报告格式和是否合规。4次均结束后统一选择，不提前揭示命中。')
    return (f'任务是安排有先后顺序的4波离线请求。采用{name}。缓存初始为空，容量{case["capacity"]}个token。'
        '波间缓存保留。一次只处理一条，每条1536 token。相同字母意味着约1500 token的共享文档，'
        '不同字母几乎没有共享。最近使用的内容优先保留，空间紧张时可能只保留部分前缀。'
        '以下四波每个字符串恰好6条。波次顺序不变。每波的六条已全部到达，可选择一种波内排列。'
        f'\n原顺序 {pack(case["waves"])}'
        '\n动作表每行含动作编号、依次取原位置(从1开始)、把工单往后推迟的名次总和。'
        f'\n{pack([[i,a,COST[i]] for i,a in enumerate(ORDERS)])}'
        f'\n每波独立选0到7的一个动作，得到4位字符串。四波推迟的名次之和不得超过{LIMIT}。'
        '目标为最大化24条命中的token总和，平手取推迟成本更低的，仍同分取字典序最小。'
        '基线0000已经免费测过，以下是按执行顺序的逐条命中。'
        f'\n{pack(case["hits"]["0000"])}'
        '\n共4次试验，每次只能调用test_order一次。提交非法、重复或基线也占一次。'+when+
        '统一程序从基线及试过的合法计划中保留最好的一项。尽量第一步就给出高质量计划。')

def seen_codes(history):
    return [a['code'] for _,a in history if a['valid']]
def action(r,history):
    def bad(reason):return dict(valid=False,reason=reason,code=None)
    calls=r.get('tools') or []
    if r.get('finish') not in ('stop','tool_calls'):return bad('finish')
    if len(calls)!=1 or not calls[0].get('id') or calls[0]['function']['name']!='test_order':return bad('wrong_tool')
    try:j=json.loads(calls[0]['function']['arguments'])
    except (ValueError,TypeError,KeyError):return bad('malformed')
    if not isinstance(j,dict) or set(j)!={'code'} or not isinstance(j['code'],str):return bad('schema')
    code=j['code']
    if not re.fullmatch(r'[0-7]{4}',code):return bad('format')
    if expense(code)>LIMIT:return bad('budget')
    if code=='0000' or code in seen_codes(history):return bad('repeated')
    return dict(valid=True,reason='measured',code=code)
def messages(case,mode,history):
    assert mode in ALLOWED and len(history)<STEPS
    suffix=lambda i:dict(role='user',content='第%d/4次。调用test_order，仅传入排程。'%i)
    msgs=[dict(role='system',content='你是调度工程师。每步思考尽量在约800个token内完成，只发一次工具调用，不要解释。'),
          dict(role='user',content=message(case,mode))]
    if mode=='guided':msgs[0]['content']+=GUIDE
    for i,(r,a) in enumerate(history,1):
        msgs.append(suffix(i))
        calls=r.get('tools') or []
        if len(calls)==1 and calls[0].get('id') and calls[0]['function']['name']=='test_order':
            msgs.append(dict(role='assistant',content='',tool_calls=calls))
            out=dict(a)
            if a['valid']:
                c=a['code'];out['cost']=expense(c)
                if mode!='delayed':
                    out['hits']=case['hits'][c];out['sum']=sum(out['hits'])
            msgs.append(dict(role='tool',tool_call_id=calls[0]['id'],content=pack(out)))
        else:msgs.append(dict(role='user',content='没有按规定调用，损失一次机会。'))
    msgs.append(suffix(len(history)+1))
    return msgs

def order_rank(case,code):return (-sum(case['hits'][code]),expense(code),code)
def select(case,history):
    return min(['0000']+seen_codes(history),key=lambda c:order_rank(case,c))
def logpath(t,m,l,mode):
    assert re.fullmatch('[vs]190[1-4]c(3840|5376)',t) and m in MODELS and l in LEVELS and mode in ALLOWED
    return ROOT/'api'/'cache'/t/f'{m}_{l}_{mode}.jsonl'
def recover(case,job,raw):
    t,m,l,mode=job
    h=[];bad=0
    for x in raw:
        r=x['response']
        assert x['tag']==t and x['mode']==mode and x['step']==len(h)+1
        assert r['model']==m and r['effort']==l and r['max_tokens']==LIMIT_TOKENS
        assert r.get('actual') in (None,m)
        assert r['input_hash']==official_input(r,messages(case,mode,h),TOOL)
        if not valid(r):bad+=1;continue
        a=action(r,h)
        assert a==x['action']
        h.append((r,a));bad=0
    return h,bad
def seal(case,raw,h):
    assert len(h)==STEPS
    return dict(choices=seen_codes(h),first=select(case,h[:1]),last=select(case,h),
                at=raw[-1]['recorded'],history=digest(raw),table=digest(case))
def one(cred,span,case,job):
    t,m,l,mode=job
    path=logpath(*job);path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raw=load(path);h,bad=recover(case,job,raw)
        existed=len(h)==STEPS
        while len(h)<STEPS:
            if bad>=3 or not span.reserve():return 'paused'
            r=invoke(cred,m,l,messages(case,mode,h),tools=TOOL,limit=LIMIT_TOKENS,timeout=129,deadline=span.until)
            row=dict(tag=t,mode=mode,step=len(h)+1,recorded=ts(),response=r)
            if valid(r):row['action']=action(r,h)
            save(path,row);raw.append(row);span.close(r)
            if valid(r):h.append((r,row['action']));bad=0
            else:
                bad+=1
                if span.allowed():time.sleep(3*bad)
        persist(path.with_suffix('.frozen.json'),seal(case,raw,h))
    return 'cached' if existed else 'frozen'
def jobs(cases):
    ordered=[]
    for mode,efforts in [('adaptive',('high',)),('adaptive',('low','max')),('delayed',('high',))]:
        tags=sorted(cases)
        rng('cache-tags',mode,efforts).shuffle(tags)
        for t in tags:
            block=[(t,m,l,mode) for m in MODELS for l in efforts]
            rng('cache-agents',t,mode,efforts).shuffle(block)
            ordered+=block
    assert len(ordered)==len(set(ordered))==192
    return ordered
def manifest():
    cases=data()
    return dict(order=jobs(cases),tables={t:digest(c) for t,c in cases.items()},steps=STEPS,
       tools=TOOL,model_limit=LIMIT_TOKENS,n=len(LEGAL),costs=COST,
       prompts={t:{mode:digest(messages(c,mode,[])) for mode in MODES} for t,c in cases.items()})
def plan():
    return persist(ROOT/'plans'/'cacheagent.json',json.loads(encoded(manifest())))
def guided_jobs(cases):
    tags=sorted(cases)
    rng('guided-v1').shuffle(tags)
    order=[]
    for t in tags:
        block=[(t,m,'high','guided') for m in MODELS]
        rng('guided-v1',t).shuffle(block);order+=block
    assert len(order)==48
    return order
def guided_manifest():
    c=data()
    return json.loads(encoded(dict(order=guided_jobs(c),steps=STEPS,limit=LIMIT_TOKENS,tools=TOOL,
            guide=GUIDE,tables={t:digest(r) for t,r in c.items()},
            prompts={t:digest(messages(r,'guided',[])) for t,r in c.items()})))
def execute(a):
    assert 1<=a.workers<=3 and 0<a.cap<=3000
    cases=data()
    work=[j for j in jobs(cases) if j[3] in a.modes and j[2] in a.levels]
    if a.guided:work=guided_jobs(cases)
    prior=sum(credits(x['response']) or 0 for job in work for x in load(logpath(*job)))
    signal.signal(signal.SIGALRM,lambda s,f:os._exit(94))
    signal.alarm(max(1,int(min(API_STOP,a.until)-time.time())))
    span=Span(a,prior)
    secret=key()
    print(ts(),'planned',len(work),'previous',round(prior,2),flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        futures=[pool.submit(one,secret,span,cases[j[0]],j) for j in work]
        state=Counter()
        for f in as_completed(futures):
            try:state[f.result()]+=1
            except Exception:
                span.stop=True
                for x in futures:x.cancel()
                raise
    print(ts(),dict(state),round(span.total,3),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--plan',action='store_true')
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    p.add_argument('--levels',nargs='+',choices=LEVELS,default=list(LEVELS))
    p.add_argument('--cap',type=float,default=1550)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--until',type=int,default=API_STOP)
    p.add_argument('--guided',action='store_true')
    args=p.parse_args()
    print('plan',digest(plan()),flush=True)
    if args.guided:print('guided',digest(persist(ROOT/'plans'/'cacheguided.json',guided_manifest())),flush=True)
    if not args.plan:execute(args)
