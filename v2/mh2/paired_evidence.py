"""Paired task-level effects with shared empirical resampling of whole input groups (23)."""
from __future__ import annotations
import csv
from collections import defaultdict
from itertools import product,combinations
from math import ceil
from random import Random
from statistics import mean
from .measure import ROOT,export
from .zhipu import LEVELS,MODELS

REPORT=ROOT/'report'
MEASURES=('score','valid','cut','tokens','completion','credits','seconds')

def records(name):
    with (REPORT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def samples(groups):
    assert groups>=2
    if groups<=5:
        return list(product(range(groups),repeat=groups))
    rng=Random(20261230)
    return [tuple(rng.randrange(groups) for _ in range(groups)) for _ in range(20000)]

def effects(levels):
    """Return linear paired comparisons. All positive and negative weights balance."""
    for a,b in combinations(MODELS,2):
        for l in levels:
            yield 'model',b,a,l,'',[(b,l,1),(a,l,-1)]
    for low,high in combinations(levels,2):
        for a in MODELS:
            yield 'level',a,'',high,low,[(a,high,1),(a,low,-1)]
        for a,b in combinations(MODELS,2):
            yield 'interaction',b,a,high,low,[(b,high,1),(b,low,-1),(a,high,-1),(a,low,1)]

def resample(totals,sizes,draws):
    assert len(sizes)==len(totals)>1 and min(sizes)>0 and draws
    n=sum(sizes);s=sum(totals)
    removed=[(s-a)/(n-b) for a,b in zip(totals,sizes)]
    # Every draw uses the same group indices for every side of a contrast.
    est=sorted(sum(totals[i] for i in pick)/sum(sizes[i] for i in pick) for pick in draws)
    return dict(score=s/n,equal_group=mean(a/b for a,b in zip(totals,sizes)),
            positive=sum(x>0 for x in totals),tie=totals.count(0),negative=sum(x<0 for x in totals),
            omit_min=min(removed),omit_max=max(removed),draws=len(draws),
            p025=est[ceil(.025*len(est))-1],p975=est[ceil(.975*len(est))-1])

def historical():
    ref=records('archive_base_detail')
    groups={v['base']:v['source'] for v in ref}
    unique=set(groups.values())
    ids=[s for group in unique for s in group.split('+')]
    assert len(unique)==15 and len(groups)==41 and len(ids)==len(set(ids))
    trials=defaultdict(dict)
    for v in records('archive_responses'):
        base,suffix=v['case'].split('-')
        k=(base,v['model'],v['effort'])
        assert suffix in ('0','1') and suffix not in trials[k]
        trials[k][suffix]=v
    data={}
    for d in ref:
        b,m,l=k=d['base'],d['model'],d['effort']
        assert groups[b]==d['source'] and len(trials[k])==2
        pair=list(trials[k].values())
        assert mean(float(r['exact']=='True') for r in pair)==float(d['strict'])
        assert sum(r['finish']=='length' for r in pair)==int(d['length'])
        assert k not in data
        data[k]=dict(group=groups[b],score=float(d['strict']),valid=mean(int(r['valid']=='True') for r in pair),
                     cut=int(d['length'])/2,tokens=int(d['total'])/2,completion=int(d['completion'])/2,
                     credits=float(d['cost'])/2,seconds=float(d['seconds'])/2)
    assert set(data)==set(trials)
    return data

def waves():
    data={}
    for r in records('wave_episodes'):
        if r['effort']=='high':
            assert r['seed']=='1901'
            continue
        k=r['tag'],r['model'],r['effort']
        assert k not in data and int(r['calls'])==4 and int(r['usage_missing'])==0
        data[k]=dict(group=r['seed'],score=int(r['gain']),valid=int(r['valid']),cut=int(r['truncated']),
            tokens=int(r['total']),completion=int(r['completion']),credits=float(r['est_credits']),seconds=float(r['seconds']))
    assert len(data)==96
    return data

def contrasts(task,data,levels):
    item_ids=sorted({x[0] for x in data})
    assert set(data)==set(product(item_ids,MODELS,levels))
    groups=defaultdict(list)
    for i in item_ids:
        g,={data[i,m,l]['group'] for m,l in product(MODELS,levels)}
        groups[g].append(i)
    ids=sorted(groups)
    draws=samples(len(ids))
    sizes=[len(groups[g]) for g in ids]
    details=[];report=[]
    for kind,left,right,upper,lower,weights in effects(levels):
        assert sum(w for _,_,w in weights)==0
        meta=dict(task=task,effect=kind,left=left,right=right,level=upper,ref=lower)
        by=[]
        for group in ids:
            members=groups[group]
            z={field:sum(sum(w*data[i,m,l][field] for m,l,w in weights) for i in members) for field in MEASURES}
            by.append(z)
            details.append(dict(**meta,group=group,n=len(members),**{k:v/len(members) for k,v in z.items()}))
        score=resample([r['score'] for r in by],sizes,draws)
        avg={f:sum(x[f] for x in by)/sum(sizes) for f in MEASURES if f!='score'}
        report.append(dict(**meta,items=sum(sizes),groups=len(ids),**score,**avg))
    return report,details

def audit():
    rows=[];details=[]
    for topic,data,levels in [('archive',historical(),LEVELS),('wave',waves(),('low','max'))]:
        a,b=contrasts(topic,data,levels)
        rows.extend(a);details.extend(b)
    assert len(rows)==39 and len(details)==27*15+12*4
    export(REPORT/'paired_effects.csv',rows)
    export(REPORT/'paired_groups.csv',details)
    print('paired effects',len(rows),'group contributions',len(details))
    return rows
if __name__=='__main__':audit()
