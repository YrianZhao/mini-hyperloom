"""Paired sensitivity checks. No confidence intervals from reused measurements."""
from itertools import combinations,product
from statistics import mean
from math import isclose
from blocks import MAIN
from decisions import MAIN as TASKS
from mh2.zhipu import MODELS,LEVELS
from mh2.measure import export
from contrasts import project,part

def pair(a,b):
    assert a['tag']==b['tag'] and a['task']==b['task']
    assert a['oracle']==b['oracle'] and a['baseline']==b['baseline']
    assert a['mode']==b['mode']=='adaptive' and a['budget']==b['budget']==6
    d=a['kept']-b['kept']
    discovery=a['best_seen']-b['best_seen']
    submission=(b['best_seen']-b['kept'])-(a['best_seen']-a['kept'])
    assert isclose(d,discovery+submission,abs_tol=1e-12)
    return dict(gap=d,best_gap=discovery,submission_advantage=submission,
                common_selector=a['auto_kept']-b['auto_kept'],
                same_config=a['point']==b['point'],opportunity=a['oracle']>0,
                wins=d>0,ties=d==0,losses=d<0,sign=int(d>0)-int(d<0))

def order_status(signs):
    assert len(signs)==3 and set(signs)<={-1,0,1}
    s=set(signs)
    if len(s)==1:return {-1:'always_behind',0:'always_tie',1:'always_ahead'}[signs[0]]
    if 1 in s and -1 in s:return 'reverses'
    return 'ahead_or_tie' if 1 in s else 'behind_or_tie'

def analyze(trials,out,strict):
    ix=project(trials)
    pairings=[('model',m,'high',n,'high') for n,m in combinations(MODELS,2)]
    pairings+=[('effort',m,u,m,v) for m in MODELS for v,u in combinations(LEVELS,2)]
    data=[];orders=[];stats=[]
    for family,m,l,n,h in pairings:
        ids=dict(family=family,a=m,level_a=l,b=n,level_b=h)
        original=[]
        for tag,task in product(MAIN,TASKS):
            k=dict(block=tag,seed=tag[-1],engine=tag[0],task=task,group=part(task))
            r=[]
            for label in (('','m2','m3') if family=='model' else ('',)):
                a=ix.get((tag+label,task,m,l,'adaptive'))
                b=ix.get((tag+label,task,n,h,'adaptive'))
                if not (a and b):
                    if strict:raise AssertionError((k,label,ids))
                    continue
                t=dict(**ids,**k,order=label or 'original',**pair(a,b))
                r.append(t);data.append(t)
                if not label:original.append(t)
            if len(r)==3:
                assert len({x['opportunity'] for x in r})==1
                signs=[x['sign'] for x in r]
                orders.append(dict(**ids,**k,opportunity=r[0]['opportunity'],signs=signs,
                                   gaps=[x['gap'] for x in r],status=order_status(signs)))
        if len(original)!=16:continue
        for name in ('all','block','seed','engine','group','omit'):
            for member in (['all'] if name=='all' else MAIN if name=='omit' else sorted({x[name] for x in original})):
                if name=='omit':g=[x for x in original if x['block']!=member]
                elif name=='all':g=original
                else:g=[x for x in original if x[name]==member]
                d={attr:mean(x[attr] for x in g) for attr in ('gap','best_gap','submission_advantage','common_selector')}
                counts={attr:sum(x[attr] for x in g) for attr in ('wins','ties','losses','opportunity','same_config')}
                assert counts['wins']+counts['ties']+counts['losses']==len(g)
                stats.append(dict(**ids,view=name,value=member,n=len(g),**d,**counts))
    if strict:
        assert len(orders)==48 and len(data)==288 and len(stats)==180
    for key,rows in [('sensitivity',stats),('pair_details',data),('order_effects',orders)]:
        if rows:export(out/(key+'.csv'),rows)
    return stats,orders
