"""Post-hoc multi-objective check. Never pool gains across different deadlines."""
from __future__ import annotations
import csv,math
from itertools import permutations
from .measure import ROOT,export
from .stress_design import ACTORS,TRAD,CONDITIONS
from .host_design import NAMES,prefix
from .cpu_paths import display_name

R=ROOT/'report'
COSTS=('credits','tokens','wait_s')
def rows(name):
    with (R/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def checked_jobs():
    data=[r for r in rows('api_usage') if r['group'] in ('cpu_live','cpu_stress')]
    ledger={r['path']:r for r in data}
    assert len(ledger)==len(data)==120 and all(r['valid_response']=='1' for r in data)
    assert len({r['receipt_hash'] for r in data})==120
    result={}
    for task in ('priority','shift'):
        stress=task=='shift'
        for e in ('s','v'):
            tag='stress_'+e if stress else prefix(e)
            folder='stress/'+e if stress else tag+'live'
            if stress:
                records=[r for r in rows(tag+'/stability') if r['offset']=='0']
                check={r['actor']:r for r in records}
                assert len(records)==len(check)==len(ACTORS)
            points=rows(tag+'_path')
            actors=ACTORS if stress else NAMES
            assert len(points)==4*len(actors)
            for method in actors:
                path=[r for r in points if r['actor']==method]
                assert [r['step'] for r in path]==list('1234')
                r=path[-1]
                assert r['engine']==e and r['task']==task
                actor=method if stress or method in TRAD else method+'_high_adaptive'
                receipts=[]
                if method not in TRAD:
                    model,level,_=CONDITIONS[actor]
                    for i in range(1,5):
                        line=ledger.pop(f'{folder}/api-{method}-{i}.jsonl')
                        assert (line['model'],line['effort'])==(model,level)
                        receipts.append(line)
                tokens=sum(int(q['total']) for q in receipts)
                cost=math.fsum(float(q['est_credits']) for q in receipts)
                sec=math.fsum(float(q['seconds']) for q in receipts)
                assert int(r['total_tokens'])==tokens and math.isclose(float(r['estimated_credits']),cost)
                assert math.isclose(float(r['API_s']),sec)
                first=float(r['confirmed_gain'])
                assert (first>0)==(r['confirmed']=='True') and first>=0
                repeat=None
                if stress:
                    pair=check[actor]
                    assert pair['cid']==r['proposed'] and math.isclose(first,float(pair['first_gain']))
                    repeat=float(pair['repeat_gain'])
                    assert (repeat>0)==(pair['passed_repeat']=='True') and repeat>=0
                result[task+'_'+e,actor]=dict(cid=r['proposed'],first=first,repeat=repeat,requests=len(receipts),
                        tokens=tokens,credits=cost,wait_s=sec,trials=int(r['distinct_measured']),
                        isolated_worker_s=float(r['isolated_worker_s']))
    assert len(result)==42 and not ledger
    return result

def dominates(a,b,dims,cost):
    """Strict Pareto dominance in the given frame. Equal vectors are retained."""
    assert dims and cost not in dims
    assert all(math.isfinite(r[k]) and r[k]>=0 for r in (a,b) for k in [*dims,cost])
    return (a[cost]<=b[cost] and all(a[k]>=b[k] for k in dims)
            and (a[cost]<b[cost] or any(a[k]>b[k] for k in dims)))

def compare(scope,version,dims,entries):
    assert len({r['actor'] for r in entries})==len(entries)
    pairs=[]
    for a,b in permutations(entries,2):
        equal=[k for k in dims if a[k]==b[k]]
        better=[k for k in dims if a[k]>b[k]]
        worse=[k for k in dims if a[k]<b[k]]
        pairs.append(dict(scope=scope,version=version,left=a['actor'],right=b['actor'],
            better=better,same=equal,worse=worse,
            **{k+'_diff':a[k]-b[k] for k in COSTS},
            **{k+'_dominates':dominates(a,b,dims,k) for k in COSTS}))
    for b in entries:
        for k in COSTS:
            rivals=[r['left'] for r in pairs if r['right']==b['actor'] and r[k+'_dominates']]
            b[k+'_alternatives']=rivals
            b[k+'_frontier']=not rivals
    assert all(any(b[k+'_frontier'] for b in entries) for k in COSTS)
    return pairs

def audit():
    data=checked_jobs()
    summary=[];pairs=[]
    for scope in ('four','shift'):
        dims=['shift_s','shift_v']
        if scope=='four':dims=['priority_s','priority_v']+dims
        methods=[m for m in ACTORS if all((k,m) in data for k in dims)]
        assert len(methods)==(6 if scope=='four' else 15)
        for phase in ('first','repeat'):
            entries=[]
            for m in methods:
                physical=[data[k,m] for k in dims]
                outcome={k:data[k,m][phase if k.startswith('shift') else 'first'] for k in dims}
                item=dict(scope=scope,version=phase,actor=m,method=' '.join(display_name(m).split()),
                        **outcome,**{k+'_choice':data[k,m]['cid'] for k in dims},
                        **{n:sum(q[n] for q in physical) for n in ('requests','trials','isolated_worker_s',*COSTS)})
                assert item['requests']==(0 if m in TRAD else 4*len(dims))
                entries.append(item)
            pairs+=compare(scope,phase,dims,entries)
            summary+=entries
    assert len(summary)==42 and len(pairs)==480
    export(R/'field_cost.csv',summary)
    export(R/'field_pairs.csv',pairs)
    print('field comparison',len(summary),'rows',len(pairs),'ordered pairs')
    return summary
if __name__=='__main__':audit()
