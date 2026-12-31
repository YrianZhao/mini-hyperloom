"""Descriptive paired contrasts and cost by native question, not by request."""
from __future__ import annotations
from statistics import mean
from collections import defaultdict
from itertools import combinations,product
from pathlib import Path
from .arc_audit import analyse,ref,unlabel,MODELS,LEVELS
from .measure import export

def score(rows):
    cases=ref()
    pairs=[]
    table={}
    for m,l in product(MODELS,LEVELS):
        by={}
        for i in range(0,len(cases),2):
            a,b=cases[i:i+2]
            x,y=[rows[(z['id'],m,l)] for z in (a,b)]
            base=a['id'].split('-')[0]
            keys=tuple(sorted(set(v[:3] for v in a['map'].values())))
            assert a['kind']==b['kind'] and unlabel(a,a['gold'])==unlabel(b,b['gold'])
            primary=[x,y]
            count=lambda key:sum(item[key] for item in primary)
            item=dict(model=m,effort=l,base=base,source='+'.join(keys),kind=a['kind'],size=len(a['table']),
                      feasible=len(a['gold']['passed']),strict=count('exact')/2,best=count('best')/2,
                      stable=int(x['unlabelled'] is not None and x['unlabelled']==y['unlabelled']),
                      both=int(x['exact'] and y['exact']),length=sum(z['finish']=='length' for z in primary),
                      completion=count('completion'),reasoning=count('reasoning'),seconds=count('seconds'),
                      total=count('total'),cost=count('est_credits'))
            by[base]=item
        table[m,l]=by
    for left,right in combinations(table,2):
        if left[0]!=right[0] and left[1]!=right[1]:continue
        a,b=table[left],table[right]
        assert set(a)==set(b)
        gap=lambda metric:mean(a[i][metric]-b[i][metric] for i in a)
        bucket=defaultdict(list);source=defaultdict(list)
        for i in a:
            bucket[a[i]['kind']].append(i)
            source[a[i]['source']].append(i)
        def effect(indices):
            return mean(a[i]['strict']-b[i]['strict'] for i in indices)
        won=sum(a[i]['strict']>b[i]['strict'] for i in a)
        lost=sum(a[i]['strict']<b[i]['strict'] for i in a)
        without=[effect([key for key in a if key not in v]) for v in source.values()]
        pairs.append(dict(axis='effort' if left[0]==right[0] else 'model',left=' '.join(left),right=' '.join(right),
                   bases=len(a),wins=won,ties=len(a)-won-lost,losses=lost,strict_gap=gap('strict'),
                   robust_gap=gap('both'),best_gap=gap('best'),label_consistency_gap=gap('stable'),
                   macro_task_gap=mean(map(effect,bucket.values())),macro_source_gap=mean(map(effect,source.values())),
                   sources=len(source),drop_one_source_min=min(without),drop_one_source_max=max(without),
                   avg_output_gap=gap('completion')/2,avg_cost_gap=gap('cost')/2,
                   avg_seconds_gap=gap('seconds')/2,avg_total_gap=gap('total')/2))
    return [row for z in table.values() for row in z.values()],pairs

def execute(strict=True):
    rows=analyse(final=False)
    assert len(rows)==738
    bases,pairs=score(rows)
    assert len(bases)==369 and len(pairs)==18
    exp=Path('night/report')
    export(exp/'archive_base_detail.csv',bases)
    export(exp/'archive_pairs.csv',pairs)
    first=[]
    for m,l in product(MODELS,LEVELS):
        subset=[r for (i,model,level),r in rows.items() if (model,level)==(m,l) and i.endswith('-0')]
        assert len(subset)==41
        first.append(dict(model=m,effort=l,n=len(subset),correct=sum(x['exact'] for x in subset),
             best=sum(x['best'] for x in subset),length=sum(x['finish']=='length' for x in subset),
             avg_out=round(mean(x['completion'] for x in subset),2)))
    export(exp/'archive_first_permutation.csv',first)
    errors=[]
    for (c,m,l),r in rows.items():
        if r['exact']:continue
        reason=('length' if r['finish']=='length' else 'format' if not r['valid'] else
                'set_only' if r['best'] else 'choice_only' if r['passed'] else 'choice_and_set')
        errors.append(dict(model=m,effort=l,case=c,line=r['line'],kind=r['kind'],reason=reason,
                           expected=r['reference'],response=r['response'],output=r['completion']))
    if errors:export(exp/'archive_errors.csv',errors)
    print('native questions',len(bases)//9,'within-source groups',pairs[0]['sources'],'misses',len(errors))
    return bases,pairs

if __name__=='__main__':execute()
