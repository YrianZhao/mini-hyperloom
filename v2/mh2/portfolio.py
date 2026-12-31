"""Choose a six-workload deployment using only complete physical cells.

This is a counterfactual serial replay. It assumes no interference between jobs.
The budget buys plan-verification calls, not an extra GPU measurement.
"""
from __future__ import annotations
import itertools,json,math,sys,time,argparse,os,signal,fcntl
from concurrent.futures import ThreadPoolExecutor,as_completed
from fractions import Fraction
from .common import *
from .episode import pack
from .agency import function
from .agent_run import source,valid,Span,persist,ROOT
from .arc_audit import official_input
from .arc_run import credits,load
from .zhipu import save,invoke,key,ts,MODELS,LEVELS

OFF=('skew','shared','distinct')
ON=('scatter','steady','burst')
BUSINESS=OFF+ON
REF=('0000','0000')
def codes(profiles):
    return ['0000']+[''.join(str(v) for v in (p,)+x) for p in profiles for x in itertools.product(range(1,5),repeat=3)]

def stats(record,meta):
    s=record['summary']
    ratio=max(u['p95']/meta['limits'][k] for k,u in s['groups'].items())
    # Positive excess values cannot round down to 10000 and become eligible.
    return [s['timely'],max(1,round(s['wall_s']*1000)),math.ceil(ratio*10000),
            int(any(x!='tail' for x in record['decision']['violations']))]

def choose_better(x,y):
    if y is None:return True
    if not x['ok']:return False
    left=x['timely']*y['ms'];right=y['timely']*x['ms']
    return left>right or (left==right and tuple(x['codes'])<tuple(y['codes']))

class Field:
    def __init__(self,bank,regime='shifts'):
        if regime not in ('one','shifts'):raise ValueError(regime)
        self.regime=regime
        self.tag=bank['meta']['tag']
        self.bins={}
        self.raw={}
        for k in BUSINESS:
            v=bank['bank'][k]
            self.bins[k]={tuple(r['profile']):stats(r,v) for r in v['items'].values()}
            self.raw[k]={tuple(r['profile']):r['summary'] for r in v['items'].values()}
        shared=set.intersection(*(set(v) for v in self.bins.values()))
        assert (0,0) in shared
        self.profiles=[p for p in range(1,7) if all((p,q) in shared for q in range(1,5))]
        assert len(self.profiles)>=2
        self.codes=codes(self.profiles)
        self.options=({c:self.half(c,OFF) for c in self.codes},{c:self.half(c,ON) for c in self.codes})
        self.size=len(self.codes)**2 if regime=='shifts' else 1+len(self.profiles)*64**2
    def half(self,code,kinds):
        errors=[];timely=0;ms=0
        p=int(code[0])
        for k,ch in zip(kinds,code[1:],strict=True):
            n,w,ratio,bad=self.bins[k][p,int(ch)]
            if ratio>10000:errors.append(k+'.latency')
            if bad:errors.append(k+'.quality')
            timely+=n;ms+=w
        return timely,ms,errors
    def evaluate(self,plan):
        rejected=dict(ok=False,reason=['format'],codes=None,G=None)
        if not isinstance(plan,(list,tuple)) or len(plan)!=2:return rejected
        a,b=plan
        if not all(isinstance(c,str) for c in plan) or a not in self.options[0] or b not in self.options[1]:
            return rejected
        if self.regime=='one' and a[0]!=b[0]:return dict(rejected,reason=['different_server'])
        ta,wa,fa=self.options[0][a];tb,wb,fb=self.options[1][b]
        return dict(ok=not (fa or fb),reason=fa+fb,codes=[a,b],timely=ta+tb,ms=wa+wb,G=1000*(ta+tb)/(wa+wb))
    def best(self,plans,allow_ref=True):
        chosen=None
        for p in ([REF] if allow_ref else [])+list(plans):
            z=self.evaluate(p)
            if z['ok'] and choose_better(z,chosen):chosen=z
        return chosen or self.evaluate(REF)
    def oracle(self):
        # Exhaustive pairing of feasible halves with exact integer comparisons.
        valid=0;best=None
        for a,(ta,wa,fa) in self.options[0].items():
            if fa:continue
            for b,(tb,wb,fb) in self.options[1].items():
                if fb or self.regime=='one' and a[0]!=b[0]:continue
                valid+=1
                if best is None or (ta+tb)*best['ms']>best['timely']*(wa+wb):
                    best=self.evaluate((a,b))
        return dict(size=self.size,valid=valid,best=best)
    def physical(self,plan):
        check=self.evaluate(plan)
        if check['codes'] is None:return None
        timely=0;elapsed=0
        for code,ks in zip(plan,(OFF,ON),strict=True):
            for k,ch in zip(ks,code[1:],strict=True):
                r=self.raw[k][int(code[0]),int(ch)]
                timely+=r['timely'];elapsed+=r['wall_s']
        return timely/elapsed

    def describe(self):
        rule=('离线和在线必须使用同一个服务档，两个代码首位相同。' if self.regime=='one' else
              '离线班次和在线班次可各用一个服务档，允许不同。')
        text=('有6批已测工单，按批独立、依次执行，不计冷启动。离线的3批按顺序为 skew、shared、distinct；'
              '在线依次为 scatter、steady、burst。每批可单独配置客户端动作。'+rule+
              f'总表支持{self.size}种计划。目标是在全部6批达标时，最大化六项按时答对数的总和除以六项耗时总和。'
              '不能直接平均速率。耗时单位毫秒，按表中的整数为准。'
              '每条记录是[按时答对数,耗时,最大分组P95相对时限的万分比,质量失败标记]。'
              '每批都必须第3项≤10000、第4项=0。'
              '每个班次提交4位数字字符串。首位为服务档，后3位依次对应3个任务选择的动作序号1到4。'
              '例如1324表示服务档1和动作3、2、4。不切换用特殊基线代码0000。'
              '每个服务档内按对应的3个任务分别给出4种动作的数据，基线每个任务只有一个动作。')
        data={}
        for p in [0]+self.profiles:
            data[p]=[[self.bins[k][p,q] for q in (range(1,5) if p else [0])] for k in BUSINESS]
        return text+'\n服务档 → 固定顺序六批 → 动作行。\n'+pack(data)
    def inputs(self,history):
        hints=('你是服务配置决策 Agent。只用表内数据。每一步只调用一次 check_plan，两个参数必须为四位字符串，禁止解释。'
               '共3次校验，最后由验证器保留你试过的合格计划中有效吞吐最高的一份（包括基线）。先尝试一个高质量选择，再利用反馈改进。每步尽量在约800个推理token内决定。')
        messages=[dict(role='system',content=hints),dict(role='user',content=self.describe())]
        for i,(response,outcome) in enumerate(history,1):
            messages.append(dict(role='user',content=f'第{i}/3次。调用 check_plan。'))
            calls=response.get('tools') or []
            if len(calls)==1 and calls[0]['function']['name']=='check_plan' and calls[0].get('id'):
                messages.append(dict(role='assistant',content='',tool_calls=calls))
                feedback={k:outcome.get(k) for k in ('codes','ok','reason','timely','ms')}
                feedback['G']=round(outcome['G'],5) if outcome['G'] is not None else None
                messages.append(dict(role='tool',tool_call_id=calls[0]['id'],content=pack(feedback)))
            else:messages.append(dict(role='user',content='未正确调用，损失一次机会。'))
        messages.append(dict(role='user',content=f'第{len(history)+1}/3次。调用 check_plan。'))
        tools=[function('check_plan','校验离线与在线计划。两个字符串长度均为4。',dict(offline=dict(type='string'),online=dict(type='string')))]
        return messages,tools
    def answer(self,r):
        calls=r.get('tools') or []
        plan=None
        if r.get('finish') in ('stop','tool_calls') and len(calls)==1 and calls[0]['function']['name']=='check_plan' and calls[0].get('id'):
            try:
                a=json.loads(calls[0]['function']['arguments'])
                if isinstance(a,dict) and set(a)=={'offline','online'}:plan=[a['offline'],a['online']]
            except (ValueError,TypeError):pass
        return self.evaluate(plan)

def pathname(tag,regime,m,l):
    assert tag.isalnum() and regime in ('one','shifts','pair','free') and m in MODELS and l in LEVELS
    folder='portfolio' if regime in ('one','shifts') else 'triage'
    return ROOT/'api'/folder/tag/f'{regime}_{m}_{l}.jsonl'

def replay(field,hist,m,l):
    done=[];bad=0
    for row in hist:
        r=row['response']
        assert r['model']==m and r['effort']==l and row['stage']==len(done)+1
        assert r.get('actual') in (None,m) and row['task']==field.tag+'-'+field.regime
        msgs,tools=field.inputs(done)
        assert r['input_hash']==official_input(r,msgs,tools)
        if not valid(r):
            bad+=1;continue
        bad=0
        assert row['observed']==field.answer(r)
        done.append((r,row['observed']))
    return done,bad
def seal(field,hist,done):
    assert len(done)==3
    selected=field.best([s['codes'] for _,s in done])
    first=field.best([done[0][1]['codes']])
    return dict(recorded=hist[-1]['recorded'],offer=digest(field.describe().encode()),
                first=first,selected=selected,receipt=digest(hist))

def propose(sec,span,field,combo):
    tag,regime,m,l=combo
    file=pathname(*combo)
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hist=load(file)
        done,bad=replay(field,hist,m,l)
        existed=len(done)==3
        while len(done)<3:
            if bad>=3 or span.stop or not span.reserve():return 'paused'
            messages,tools=field.inputs(done)
            r=invoke(sec,m,l,messages,tools=tools,limit=4800,timeout=129,deadline=span.until)
            row=dict(task=tag+'-'+regime,response=r,stage=len(done)+1,recorded=ts())
            if valid(r):row['observed']=field.answer(r)
            save(file,row);hist.append(row)
            span.close(r)
            if valid(r):done.append((r,row['observed']));bad=0
            else:
                bad+=1
                if span.allowed():time.sleep(3*bad)
        persist(file.with_suffix('.frozen.json'),seal(field,hist,done))
        return 'cached' if existed else 'frozen'

def launch(a,field_type=Field):
    from collections import Counter
    assert 1<=a.workers<=3 and 0<a.cap<=6000
    sec=key()
    fields={(tag,x):field_type(source(tag),x) for tag in a.tags for x in a.regimes}
    jobs=[]
    for group in a.levels:
        for tag,x in fields:
            cells=[(tag,x,m,l) for m in MODELS for l in group.split('+')]
            rng(tag,x,group).shuffle(cells);jobs+=cells
    assert len(set(jobs))==len(jobs)
    total=sum(credits(z['response']) or 0 for c in jobs for z in load(pathname(*c)))
    span=Span(a,total)
    signal.signal(signal.SIGALRM,lambda s,f:os._exit(94))
    signal.alarm(max(1,int(min(API_STOP,a.until)-time.time())))
    print(ts(),len(jobs),'planned',flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        work=[pool.submit(propose,sec,span,fields[c[:2]],c) for c in jobs]
        results=Counter()
        for f in as_completed(work):
            try:results[f.result()]+=1
            except Exception:
                span.stop=True
                for w in work:w.cancel()
                raise
    print(ts(),dict(results),round(span.total,3),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--tags',nargs='+',required=True)
    p.add_argument('--regimes',nargs='+',choices=('one','shifts'),default=['shifts'])
    p.add_argument('--cap',type=float,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--levels',nargs='+',choices=('high','low','max','low+max','low+high+max'),default=['high'])
    p.add_argument('--until',type=int,default=API_STOP)
    launch(p.parse_args())
