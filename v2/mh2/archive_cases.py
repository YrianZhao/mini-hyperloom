"""Blinded audit of decisions from historical measurements. No engine called here."""
import csv,hashlib,json,itertools,random
from collections import defaultdict
from pathlib import Path
BASE=Path(__file__).resolve().parents[2]/'audit/data'
def read(name):
    with (BASE/f'{name}.csv').open(encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def selection(rows,score):
    eligible={k:score(v) for k,v in rows.items() if score(v) is not None}
    best=min(eligible,key=lambda x:(-eligible[x],x)) if eligible else 'NONE'
    return dict(best=best,passed=sorted(eligible))

def solve(c):
    t=c['kind'];p=c['constraints']
    def sc(a):
        if t=='quality':
            # [correct, timely, seconds, p95]
            if all(x*100>=p['acc']*512 and ms<=p['tail'] for x,_,_,ms in a):
                return min(y/s for _,y,s,_ in a)
        if t=='schedule':
            if all(y*100>=p['timely']*256 and ms<=p['tail'] for y,ms,_,_ in a):
                return min(y/s for y,_,s,_ in a)
        if t=='prefix':
            if all(ms<=p['tail'] and hit>=p['hit'] for _,ms,hit in a):
                return min(r for r,_,_ in a)
        if t=='arrival':
            # input rows in arbitrary order. Rate monotonically increasing in sorted view.
            if all(acc*100>=p['acc']*64 and timely*100>=p['timely']*64 and ms<=p['tail']
                   for _,acc,timely,_,ms in a):return a[0][0]
        if t=='gate':
            # Per-pair, no averaging away any individual run
            if all(t1*100>=t0*(100+p['gain']) and mixed1*100>=mixed0*(100-p['drop'])
                   and ms1*100<=ms0*(100+p['delay']) and len(set(w1)-set(w0))<=p['new']
                   for t0,t1,mixed0,mixed1,ms0,ms1,w0,w1 in a):
                return min(z[1]/z[0] for z in a)
        if t=='rank':
            if all(cor*100>=512*p['acc'] and first*100>=512*p['timely'] for cor,first,_,_ in a):
                return min(first/s for _,first,s,_ in a)
    ans=selection(c['table'],sc)
    if t=='arrival' and p['continuous']:
        allowed=[]
        for key,value in sorted(c['table'].items(),key=lambda kv:kv[1][0][0]):
            if key not in ans['passed']:break
            allowed.append(key)
        ans={'best':allowed[-1] if allowed else 'NONE','passed':sorted(allowed)}
    return ans

def prompt(c):
    p=c['constraints'];t=c['kind']
    if t=='quality':
        brief=f"每个设置各两轮，每轮512条。每行为[答对数,其中{p['ddl']}ms内答对数,批耗时秒,P95毫秒]。每轮正确率均≥{p['acc']}%且每轮P95均≤{p['tail']}毫秒才合格。合格中选两轮中较差的每秒按时答对数最大的。"
    if t=='schedule':
        brief=f"每种并发各两轮，每轮256条，每行为[{p['ddl']}ms内答对数,P95毫秒,批耗时秒,总吞吐条每秒]。每轮按时答对率均≥{p['timely']}%且每轮P95均≤{p['tail']}毫秒才合格。合格中选两轮中较差的每秒按时答对数最大的。"
    if t=='prefix':
        brief=f"每种排队方法有两轮。每行为[每秒答对数,P95毫秒,被复用输入token百分数（缓存关闭时记0）]。每轮P95均≤{p['tail']}毫秒且每轮命中百分数均≥{p['hit']}才合格。合格中选两轮中较差的每秒答对数最大的。"
    if t=='arrival':
        prefix=('从最低到最高只保留连续合格档。一旦遇到未过线的低档，更高档全部不合格。' if p['continuous'] else '逐档独立判断，可跨过未合格的较低档。')
        brief=f"每种定速各两轮，每轮64条。每行为[目标速率,答对数,从计划到达计500ms内答对数,仅计HTTP的500ms内答对数,端到端P95毫秒]。每一轮都要正确率≥{p['acc']}%、从计划到达计的按时答对率≥{p['timely']}%、端到端P95≤{p['tail']}毫秒。{prefix}选合格的最高速率。"
    if t=='rank':
        brief=f"每个提示与执行组合有两轮，每轮512条，每行为[答对数,其中{p['ddl']}ms内答对数,批耗时秒,P95毫秒]。每轮答对率均≥{p['acc']}%且每轮按时答对率均≥{p['timely']}%才合格。合格中选两轮中较差的每秒按时答对数最大的。P95仅供参考。"
    if t=='gate':
        brief=f"各候选有两对独立测量，每行为[基线主吞吐,候选主吞吐,基线混合吞吐,候选混合吞吐,基线混合P95,候选混合P95,基线错题ID列表,候选错题ID列表]。每对都必须主吞吐相对基线提升至少{p['gain']}%，混合吞吐最多相对下降{p['drop']}%，混合P95最多相对增大{p['delay']}%，候选新增错题最多{p['new']}道（本对候选错且基线答对的ID，不能抵消）。选两对中较小的主吞吐相对增幅最大的合格候选。"
    return [{'role':'system','content':'你是推理性能验收工程师。只用题目给定的观测和判据，所有不等式含边界。精确计算，不提前舍入。不调用外部工具。'},
            {'role':'user','content':brief+'\n'+json.dumps(c['table'],ensure_ascii=False,separators=(',',':'))+
             '\n只返回一个JSON对象，包含两个键。best是一个最佳候选代号，无合格者用字符串NONE。passed是所有合格代号组成的数组（空则[]）。并列时选字母靠前者。无需解释。'}]

def build():
    batches=list(read('batches'))
    req=defaultdict(list)
    for q in read('requests'):
        if q['correct']=='1':req[q['batch']].append(float(q['latency_ms']))
    faults=defaultdict(list)
    for q in read('probes'):
        if q['field']=='answers' and q['split']=='fresh' and q['strict']=='0':
            faults[q['run']].append(int(q['idx']))
    def d(x):return round(float(x),3)
    def hit(b,ddl):return sum(v<=ddl for v in req[b['batch']])
    res=[]
    def add(typ,cons,items):
        assert all(len(obs)==2 for obs in items.values())
        res.append(dict(kind=typ,constraints=cons,table=items))
    for ddl,acc,tail in [(200,80,400),(200,85,400),(200,95,350),(250,99,250),(300,99,220),(200,95,800)]:
        table=defaultdict(list)
        for b in batches:
            group=b['run'][:3]
            if 'E11'<=group<='E15':
                table[group].append([int(b['correct']),hit(b,ddl),float(b['accounted_s']),d(b['p95_ms'])])
        add('quality',dict(ddl=ddl,acc=acc,tail=tail),table)
    for study in ['E20','E21']:
        for ddl,timely,tail in [(200,90,490),(200,95,450),(260,92,460),(160,99,160)]:
            rows=defaultdict(list)
            for b in batches:
                if b['run'].startswith(study) and b['bank']=='search':
                    rows[study+'-'+b['load']].append([hit(b,ddl),d(b['p95_ms']),float(b['accounted_s']),d(b['rps'])])
            add('schedule',dict(ddl=ddl,timely=timely,tail=tail),rows)
    for study in ['E16','E17']:
        for tail,hmin in [(820,0),(520,35),(400,27),(760,68)]:
            rows=defaultdict(list)
            for b in batches:
                if b['run'].startswith(study):
                    rows[study+'-'+b['visit'][0]].append([d(b['correct_rps']),d(b['p95_ms']),round(100*float(b['hit_share'] or 0),3)])
            add('prefix',dict(tail=tail,hit=hmin),rows)
    for study in ['E31','E32']:
        for continuous,tail,timely in [(True,500,95),(False,500,95),(True,800,85),(False,800,98)]:
            rows=defaultdict(list)
            for b in batches:
                if b['run'].startswith(study) and b['bank'].startswith('fit'):
                    rows[study+'-'+b['rate']].append([int(b['rate']),int(b['correct']),int(b['timely_correct']),int(b['http_only_timely']),d(b['p95_ms'])])
            add('arrival',dict(continuous=continuous,acc=97,timely=timely,tail=tail),rows)
    runs={r['run']:r for r in read('runs')}
    for acc,timely,ddl in [(82,75,200),(82,80,120),(90,85,150),(94,80,400)]:
        rows=defaultdict(list)
        for b in batches:
            if b['run'].startswith('E19'):
                rows['E19-'+runs[b['run']]['setting']+b['load']].append([int(b['correct']),hit(b,ddl),float(b['accounted_s']),d(b['p95_ms'])])
        add('rank',dict(ddl=ddl,acc=acc,timely=timely),rows)
    for study in ('E04','E05','E06','E07','E08','E09','E10'):
        rows=defaultdict(list)
        def get(v,l):return next(b for b in batches if b['run'].startswith(study) and b['visit']==v and b['load']==l)
        for c in 'BC':
            for k in '12':
                a,b,a2,b2=get('A'+k,'main'),get(c+k,'main'),get('A'+k,'mixed'),get(c+k,'mixed')
                rows[study+'-'+c].append([d(z['tps']) for z in (a,b,a2,b2)]+[d(z['p95_ms']) for z in (a2,b2)]+[sorted(faults[z['run']]) for z in (a,b)])
        add('gate',dict(gain=1,drop=5,delay=10,new=0),rows)
    return res

def make():
    res=[]
    for i,original in enumerate(build()):
        for perm in range(2):
            r=random.Random(179855+681*i)
            labels=list('ABCDEFGH')[:len(original['table'])];r.shuffle(labels)
            if perm:labels=labels[1:]+labels[:1]
            mapper=dict(zip(labels,original['table']))
            rows={label:original['table'][mapper[label]] for label in sorted(labels)}
            case=dict(original,id=f'arc{i+1:02}-{perm}',table=rows,map=mapper)
            case['gold']=solve(case)
            case['messages']=prompt(case)
            case['prompt_sha256']=digest(case['messages'])
            res.append(case)
    return res

if __name__=='__main__':
    from collections import Counter
    cases=make()
    assert len(cases)==82
    for a,b in zip(cases[::2],cases[1::2]):
        assert {a['map'][k] for k in a['gold']['passed']}=={b['map'][k] for k in b['gold']['passed']}
    print(Counter((a['kind'],len(a['gold']['passed'])) for a in cases[::2]))
    out=Path('night/plans/arc.json')
    raw=json.dumps(cases,indent=2,ensure_ascii=False)+'\n'
    if out.exists():assert out.read_text()==raw
    else:out.write_text(raw)
    print(len(cases),digest(cases),sum(len(str(a['messages'])) for a in cases)//len(cases))
