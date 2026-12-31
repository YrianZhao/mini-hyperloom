"""Exact continuation values on the 888-leaf decision tree. No new API traffic."""
from __future__ import annotations
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from statistics import mean
from .cache_scores import proxy
from .wave import choices, COST, MODELS, LEVELS, LEGAL, ROOT, instruct, digest
from .measure import export

def values(case):
    """For a committed prefix, compute total hits if each policy takes over."""
    leaves={k:sum(case['hits'][k]) for k in LEGAL}
    uniform={k:Fraction(h) for k,h in leaves.items()}
    greedy=leaves.copy()
    for k in range(3,-1,-1):
        for u in sorted({z[:k] for z in leaves}):
            digits=choices(u)
            uniform[u]=sum(uniform[u+d] for d in digits)/len(digits)
            def key(d):
                return -proxy(case['waves'],u+d,case['capacity']),COST[int(d)],d
            greedy[u]=greedy[u+min(digits,key=key)]
    return {'uniform':uniform,'greedy':greedy}

def contributions(steps,table):
    totals={}
    detail=[]
    assert [r['step'] for r in steps]==[1,2,3,4]
    code=''
    for i,r in enumerate(steps,1):
        assert r['previous']==code and (r['valid'] or r['choice']=='0')
        new=code+r['choice']
        free=len(choices(code))>1
        assert len(choices(code))==r['allowed'] and r['choice'] in choices(code)
        record=dict(step=i,prefix=code,choice=r['choice'],valid=r['valid'],reason=r['reason'],free=free)
        for label,vals in table.items():
            a,b=vals[code],vals[new]
            if not free:assert b==a
            record[label]=float(b-a)
            record[label+'_exact']=str(b-a)
        detail.append(record)
        code=new
    for label,vals in table.items():
        gap=vals[code]-vals['']
        share={}
        for flag,key in [(True,'valid'),(False,'fallback')]:
            share[key]=sum(Fraction(x[label+'_exact']) for x in detail if x['valid']==flag)
        assert share['valid']+share['fallback']==gap
        totals.update({label+'_'+k:float(v) for k,v in share.items()})
        totals[label+'_total']=float(gap)
    return totals,detail

def comparisons(rows):
    result=[]
    for level in LEVELS:
        for a,b in combinations(MODELS,2):
            left={x['tag']:x for x in rows if x['model']==b and x['effort']==level}
            right={x['tag']:x for x in rows if x['model']==a and x['effort']==level}
            seeds=defaultdict(list)
            for tag in sorted(set(left)&set(right)):
                seeds[left[tag]['seed']].append(tag)
            seeds={seed:ts for seed,ts in seeds.items() if len(ts)==4}
            if not seeds:continue
            tags=[t for ts in seeds.values() for t in ts]
            def diff(field):return mean(left[t][field]-right[t][field] for t in tags)
            delta={i:mean(left[t]['gain']-right[t]['gain'] for t in ts) for i,ts in seeds.items()}
            leave={i:mean(x for j,x in delta.items() if j!=i) for i in seeds} if len(seeds)>1 else {}
            out=dict(effort=level,left=b,right=a,seeds=len(seeds),cases=len(tags),gain_gap=diff('gain'),
                     by_seed=delta,leave_one_out=leave,low=min(leave.values(),default=None),high=max(leave.values(),default=None))
            for k in ('uniform','greedy'):
                x,y=diff(k+'_valid'),diff(k+'_fallback')
                assert abs(x+y-out['gain_gap'])<1e-7
                out[k+'_valid']=x
                out[k+'_fallback']=y
            result.append(out)
    return result

def common_steps(allsteps):
    output=[];cases=defaultdict(dict)
    for r in allsteps:
        cases[r['effort'],r['tag'],r['step']][r['model']]=r
    for (l,t,i),models in sorted(cases.items()):
        for a,b in combinations(MODELS,2):
            if a not in models or b not in models:continue
            x,y=models[b],models[a]
            if x['prefix']!=y['prefix']:continue
            assert x['prompt']==y['prompt'] and x['free']==y['free']
            output.append(dict(tag=t,step=i,effort=l,left=b,right=a,seed=x['seed'],prefix=x['prefix'],prompt=x['prompt'],
                free=x['free'],both_valid=x['valid'] and y['valid'],either_valid=x['valid'] or y['valid'],
                valid_left=x['valid'],valid_right=y['valid'],choice_left=x['choice'],choice_right=y['choice'],
                same=x['choice']==y['choice'],uniform_delta=x['uniform']-y['uniform'],greedy_delta=x['greedy']-y['greedy']))
    return output

def execute(cases,refs,ep,moves):
    index=defaultdict(list)
    for r in moves:index[r['tag'],r['model'],r['effort']].append(r)
    policies={t:values(c) for t,c in cases.items()}
    for t,table in policies.items():
        b=refs[t]
        assert table['uniform']['']==Fraction(b['random_exact'])+b['fifo']
        assert table['greedy']['']==b['greedy_gain']+b['fifo']
    episodes=[];steps=[]
    for row in ep:
        t=row['tag'];m=row['model'];l=row['effort']
        meta=dict(tag=t,model=m,effort=l,engine=row['engine'],seed=row['seed'],capacity=row['capacity'])
        totals,detail=contributions(index[t,m,l],policies[t])
        assert abs(totals['uniform_total']-row['vs_random'])<1e-7
        assert totals['greedy_total']==row['vs_greedy']
        episodes.append(dict(**meta,code=row['code'],gain=row['gain'],**totals))
        for v in detail:
            steps.append(dict(**meta,**v,prompt=digest(instruct(cases[t],v['prefix']))))
    paired=comparisons(episodes)
    common=common_steps(steps)
    for label,rows in [('account',episodes),('contribution',steps),('difference',paired),('same_state',common)]:
        export(ROOT/'report'/f'wave_{label}.csv',rows)
    return paired
