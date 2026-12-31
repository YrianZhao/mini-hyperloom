"""Post hoc degraded-service planning on the two sealed 4B snapshot tables."""
from __future__ import annotations
from .portfolio import BUSINESS,MODELS,LEVELS,ROOT,stats,pathname,launch,replay,seal,source,pack,load,function
from .common import *
from .design import persist
from .arc_audit import usage
from .measure import export
from .replay_report import totals
from .diagnosis import TAGS,verify_freeze
import argparse,itertools,math,os,json

REGIMES=('pair','free')
ALPHABET='ABCDEF'

def objective(choice):
    return (-choice['passes'],-choice['timely'],choice['elapsed_ms'])
def rank(choice):
    return (*objective(choice),choice['codes'])

class Recovery:
    def __init__(self,bank,regime,limit=None):
        assert regime in REGIMES
        self.regime=regime
        self.tag=bank['meta']['tag']
        assert self.tag in TAGS and bank['meta']['reference']==[5,4]
        self.max_distinct=2 if regime=='pair' else 6
        raw={}
        for k in BUSINESS:
            v=bank['bank'][k]
            raw[k]={tuple(z['profile']):stats(z,v) for z in v['items'].values()}
        points=sorted(raw[BUSINESS[0]])
        assert all(sorted(raw[k])==points for k in BUSINESS)
        rng('degraded-v1',self.tag).shuffle(points)
        self.candidates=dict(zip(ALPHABET,points,strict=True))
        self.old=next(c for c,p in self.candidates.items() if p==(5,4))*6
        # Columns: timely items, elapsed ms, passes p95, passes quality.
        def simplify(z):return [z[0],z[1],int(z[2]<=10000),int(not z[3])]
        self.data={c:[simplify(raw[k][p]) for k in BUSINESS] for c,p in self.candidates.items()}
        original=sum(x[1] for x in self.data[self.old[0]])
        self.limit=limit if limit is not None else ((original*105+9999)//10000)*100
        self.count=936 if regime=='pair' else 46656
    def evaluate(self,plan):
        if not isinstance(plan,str) or len(plan)!=6 or any(k not in ALPHABET for k in plan):
            return dict(codes=None,ok=False,reason=['format'])
        rows=[self.data[c][i] for i,c in enumerate(plan)]
        timely=sum(x[0] for x in rows);elapsed=sum(x[1] for x in rows)
        failed=[i+1 for i,v in enumerate(rows) if not v[2]]
        errors=[]
        if len(set(plan))>self.max_distinct:errors.append('too_many_presets')
        if elapsed>self.limit:errors.append('too_slow')
        if any(not v[3] for v in rows):errors.append('quality')
        return dict(codes=plan,ok=not errors,reason=errors,elapsed_ms=elapsed,timely=timely,passes=6-len(failed),missed=failed)
    def best(self,plans):
        items=[self.evaluate(p) for p in [self.old]+list(plans)]
        return min([v for v in items if v['ok']],key=rank,default=items[0])
    def oracle(self):
        total=valid=optimal=0;winner=None
        for seq in itertools.product(ALPHABET,repeat=6):
            if len(set(seq))>self.max_distinct:continue
            total+=1
            val=self.evaluate(''.join(seq))
            if not val['ok']:continue
            valid+=1
            if winner is None or objective(val)<objective(winner):
                winner=val;optimal=1
            elif objective(val)==objective(winner):optimal+=1
        assert total==self.count
        return dict(total=total,valid=valid,optimal=optimal,best=winner)
    def describe(self):
        return ('单卡有6批推理任务。每批独立测过6个选项 A-F。6批依次选择对应选项，代码为6个大写字母。'
             f'每批都必须处理，最多使用{self.max_distinct}种不同字母，可重复，不计切换成本。总耗时不得超过{self.limit}毫秒，所有批次质量标记均须为1。'
             '在满足这三项硬约束的计划中，先最大化P95过线批数，若相同再最大化按时答对总条数，若还相同再最小化耗时，最后按字母序升序决定。'
             '已进入降级工况，计算P95过线数，不强求每一批都能过线。'
             f'现有方案是{self.old}。为争取更好的方案，调用3次 verify_plan。最后由系统在现有和所有试过的计划中保留上述规则的最优者。'
             '\n每行一组选项，六格依次为长短倾斜、离线共享、离线独立、分散共享、平稳、突发。每格=[按时答对数,耗时毫秒,P95过线1或0,质量过线1或0]。'
             '代码第i个字母是第i格用哪一行。'+pack(self.data))
    def inputs(self,history):
        sys=('你是推理服务的排程 Agent。每轮仅调用一次 verify_plan，参数为6个大写字母组成的字符串。'
             '每轮尽量用约800个推理token做决定，不解释。依据反馈尝试改进。')
        msg=[dict(role='system',content=sys),dict(role='user',content=self.describe())]
        def turn(i):return dict(role='user',content=f'第{i}/3次。调用 verify_plan。')
        for i,(response,outcome) in enumerate(history,1):
            msg.append(turn(i))
            calls=response.get('tools') or []
            if len(calls)==1 and calls[0].get('id') and calls[0]['function']['name']=='verify_plan':
                msg+=[dict(role='assistant',content='',tool_calls=calls),
                      dict(role='tool',tool_call_id=calls[0]['id'],content=pack(outcome))]
            else:msg.append(dict(role='user',content='调用无效，损失一次名额。'))
        return msg+[turn(len(history)+1)],[function('verify_plan','校验完整计划。',{'plan':dict(type='string')})]
    def answer(self,response):
        calls=response.get('tools') or []
        if response.get('finish') in ('stop','tool_calls') and len(calls)==1 and calls[0].get('id') and calls[0]['function']['name']=='verify_plan':
            try:
                a=json.loads(calls[0]['function']['arguments'])
                if isinstance(a,dict) and set(a)=={'plan'}:return self.evaluate(a['plan'])
            except (TypeError,ValueError):pass
        return self.evaluate(None)
def plan():
    study=[]
    for tag in TAGS:
        b=source(tag)
        verify_freeze(tag,b)
        for reg in REGIMES:
            f=Recovery(b,reg)
            study.append(dict(tag=tag,regime=reg,limit=f.limit,reference=f.old,mapping=f.candidates,
                    matrix=digest(f.data),brief=digest(f.describe().encode())))
    return json.loads(encoded(study))
def measure(strict=True):
    assert read(ROOT/'plans'/'triage.json')==plan()
    results=[];actions=[];plans=[]
    for t,r in itertools.product(TAGS,REGIMES):
        field=Recovery(source(t),r)
        episodes=[]
        for m,l in itertools.product(MODELS,LEVELS):
            f=pathname(t,r,m,l)
            hist=load(f)
            done,_=replay(field,hist,m,l)
            if len(done)!=3:
                if strict:raise ValueError('not yet frozen')
                continue
            frozen=read(f.with_suffix('.frozen.json'))
            assert frozen==seal(field,hist,done)
            episodes.append((m,l,hist,done,frozen))
        if not episodes:continue
        hold=Recovery(read(ROOT/'sealed'/(t+'.json')),r,field.limit)
        assert hold.candidates==field.candidates
        opt=field.oracle();other=hold.oracle()
        plans.append(dict(tag=t,regime=r,limit=field.limit,mapping=field.candidates,baseline=field.evaluate(field.old),
                          test_base=hold.evaluate(hold.old),search=opt,test=other))
        for m,l,raw,seq,proof in episodes:
            best=proof['selected'];first=proof['first']
            def exact(x):return bool(x['ok'] and opt['best'] and objective(x)==objective(opt['best']))
            observed=hold.evaluate(best['codes'])
            entry=dict(tag=t,regime=r,model=m,effort=l,space=opt['total'],feasible=opt['valid'],
                 valid_plans=sum(x['ok'] for _,x in seq),distinct_plans=len({x['codes'] for _,x in seq if x['codes']}),
                 first=first['codes'],final=best['codes'],start_ok=first['ok'],start_exact=exact(first),
                 search_ok=best['ok'],search_exact=exact(best),search_passes=best['passes'],
                 search_timely=best['timely'],test_ok=observed['ok'],test_passes=observed['passes'],
                 test_timely=observed['timely'],test_ms=observed['elapsed_ms'],misses=observed['missed'],
                 over_budget=int('too_slow' in observed['reason']),fully_passed=observed['ok'] and observed['passes']==6,
                 test_oracle=bool(other['best'] and observed['ok'] and objective(observed)==objective(other['best'])),
                 **totals(raw))
            results.append(entry)
            for i,(resp,x) in enumerate(seq,1):
                actions.append(dict(tag=t,regime=r,model=m,effort=l,step=i,**x,**usage(resp)))
    for n,rows in [('episodes',results),('steps',actions),('oracles',plans)]:
        if rows:export(ROOT/'report'/('triage_'+n+'.csv'),rows)
    for p in plans:print(p['tag'],p['regime'],p['search']['valid'],p['test']['valid'],p['search']['best'])
    for m,l in itertools.product(MODELS,LEVELS):
        xs=[r for r in results if (r['model'],r['effort'])==(m,l)]
        print(m,l,len(xs),*(sum(r[k] for r in xs) for k in ('start_exact','search_exact','test_ok','test_oracle','fully_passed')))
    return results
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--audit',action='store_true')
    p.add_argument('--cap',type=float,default=320)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--until',type=int,default=API_STOP)
    args=p.parse_args()
    if args.audit:measure()
    else:
        persist(ROOT/'plans'/'triage.json',plan())
        args.tags=TAGS
        args.regimes=REGIMES
        args.levels=['high','low+max']
        launch(args,Recovery)
