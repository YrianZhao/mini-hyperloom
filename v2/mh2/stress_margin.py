"""Freeze the configuration. Vary only the deadline, then optionally repeat in reverse."""
from __future__ import annotations
import argparse,math
from statistics import mean
from . import stress_design as sd
from . import stress_audit as sa
from .common import GPU_STOP,digest,read,stamp
from .host_audit import get,resolve
from .measure import export
from .design import persist

SHIFT=range(-3,4)
SEEDS=sd.STAGE['test']
BASE=sd.BASE

def mirrored(e,jobs):
    assert len({(j['seed'],j['cid']) for j in jobs})==len(jobs)
    out=[]
    for j in reversed(jobs):
        name=sd.label(e)+f"repeat-{j['seed']}-"+j['cid'].lower()
        new=sd.create(e,name,'test',j['seed'],j['cid'])
        assert new==dict(j,tag=name)
        out.append(new)
    return out

def read_all(e,plans):
    data={};prev=0
    for j in plans:
        assert j==sd.create(e,j['tag'],'test',j['seed'],j['cid'])
        info,rows=get(j['tag'])
        assert prev<=info['begin'] and info['cid']==j['cid'] and info['seed']==j['seed'] and info['engine']==e
        assert info['correct']==sum(x['correct'] for x in rows)
        rec=read(BASE/'host'/info['tag']/'receipt.json')
        k=j['seed'],j['cid']
        assert k not in data
        data[k]=(info,rows,rec)
        prev=info['end']
    return data

def measured(info,rows,limits):
    n=sum(x['correct'] and x['delivery']<=limits[x['kind']] for x in rows)
    return dict(tag=info['tag'],timely=n,G=n/info['wall'],ok=n==12,cache=info['hit'],**{k:info[k] for k in
         ('correct','urgent','ordinary','wall')})

def boundary(data,limits,choices):
    # Trigger depends only on actual submissions, excluding the reference and diagnostic picks.
    return any(abs(info[k]-limits[a])<=1 for (_,cid),(info,_,_) in data.items()
               if cid!='B' and cid in choices for k,a in [('urgent','S'),('ordinary','P')])

def grid(e,data,limits,version,selected,automatic):
    configs=sorted(set(selected.values())|set(automatic.values())|{'B'})
    assert set(data)=={(s,c) for s in SEEDS for c in configs}
    points=[];details=[]
    for offset in SHIFT:
        cal=dict(limits,S=limits['S']+offset)
        table={k:measured(v[0],v[1],cal) for k,v in data.items()}
        for cid in configs:
            rows,ok,gain=sa.evaluate(table,cal,cid)
            owners=[m for m in sd.ACTORS if selected.get(m)==cid]
            details.extend(dict(engine=e,version=version,offset=offset,S=cal['S'],P=cal['P'],**r) for r in rows)
            points.append(dict(engine=e,version=version,offset=offset,S=cal['S'],P=cal['P'],cid=cid,owners=owners,
                           shared_pass=rows[0]['passed'],distinct_pass=rows[1]['passed'],passed=ok,gain=gain,
                           urgent_margin=cal['S']-max(x['urgent'] for x in rows),
                           ordinary_margin=cal['P']-max(x['ordinary'] for x in rows),
                           timely=[r['timely'] for r in rows],B_timely=[r['B_timely'] for r in rows],
                           unfiltered=mean(r['delta'] for r in rows)))
    return points,details

def batch(e):
    d=sd.area(e)
    limits=read(d/'design.json')['limits']
    order=read(d/'confirm-jobs.json')
    frozen=read(d/'confirmation.json')
    assert order==[sd.create(e,*q) for q in frozen['held_order']]
    assert frozen['receipt']==digest(read(d/'round4.json'))
    data=read_all(e,order)
    elapsed=sum(rec['end']-rec['entered'] for _,_,rec in data.values())
    secs=math.ceil(1.5*elapsed+300)
    spec=dict(engine=e,plans=digest(order),choices=digest(frozen),limits=limits,
          trigger=boundary(data,limits,set(frozen['selected'].values())),seconds_reserved=secs,
          evidence={q['tag']:digest(read(BASE/'host'/resolve(q['tag'])/'hash.json')) for q in order})
    return spec,order,data,frozen

def prepare(e):
    spec,old,data,frozen=batch(e)
    now=stamp()
    print(e,'trigger',spec['trigger'],'seconds reserved',spec['seconds_reserved'],'remaining to CPU stop',int(GPU_STOP-now))
    if not spec['trigger']:return
    # Preserve the larger model's preflight window. This cannot initiate a job.
    assert now+spec['seconds_reserved']+1000<GPU_STOP
    for y in ('s','v'):
        assert len(sa.audit(y))==len(sd.ACTORS)
    from .crossover import inputs
    from .crossover_audit import validation
    assert len(validation(inputs()[1],True))==9
    jobs=mirrored(e,old)
    d=sd.area(e)
    persist(d/'repeat-spec.json',spec)
    for j in jobs:persist(BASE/'plans'/(j['tag']+'.json'),j)
    persist(d/'repeat-jobs.json',jobs)
    print('planned',len(jobs))

def actors_by_repeat(points,chosen,auto):
    # Both versions retain their own B. No new selection is made at an alternative deadline.
    by={(v['version'],v['cid'],v['offset']):v for v in points}
    assert len(points)==len(by) and set(chosen)==set(auto)
    out=[]
    for actor,cid in chosen.items():
        selector=auto[actor]
        for off in SHIFT:
            a,b=[by[stage,cid,off] for stage in ('first','repeat')]
            assert a['S']==b['S'] and a['P']==b['P']
            item=dict(engine=a['engine'],actor=actor,cid=cid,automatic=selector,offset=off,S=a['S'],P=a['P'],
                      passed_first=a['passed'],passed_repeat=b['passed'],both=a['passed'] and b['passed'],
                      changed=a['passed']!=b['passed'],first_gain=a['gain'],repeat_gain=b['gain'])
            for stage in ('first','repeat'):
                item['auto_gain_'+stage]=by[stage,selector,off]['gain']
                item['submit_minus_auto_'+stage]=by[stage,cid,off]['gain']-by[stage,selector,off]['gain']
            out.append(item)
    return out

def check(e,original,strict=True):
    if not original:return []
    d=sd.area(e)
    spec,old,data,frozen=batch(e)
    points,details=grid(e,data,spec['limits'],'first',frozen['selected'],frozen['auto'])
    by_id={x['cid']:x for x in points if x['offset']==0}
    for m in original:
        for c,win,g in [('chosen','passed','gain'),('auto','auto_passed','auto_gain')]:
            x=by_id[m[c]]
            assert x['passed']==m[win] and abs(x['gain']-m[g])<1e-9
    paired=[]
    if (d/'repeat-spec.json').exists():
        assert read(d/'repeat-spec.json')==spec and spec['trigger']
        new=mirrored(e,old)
        assert new==read(d/'repeat-jobs.json')
        missing=[j['tag'] for j in new if not (BASE/'host'/resolve(j['tag'])/'hash.json').exists()]
        if missing and strict:raise ValueError('repeat still pending '+str(missing))
        if not missing:
            rerun=read_all(e,new)
            assert max(x[0]['end'] for x in data.values())<min(x[0]['begin'] for x in rerun.values())
            for k,(info,rows,rec) in data.items():
                info2,rows2,rec2=rerun[k]
                for prop in ('cpus',):assert rec2[prop]==rec[prop]
                assert all(info[q]==info2[q] for q in ('version','size','engine','config','n'))
                assert all(a[q]==b[q] for a,b in zip(rows,rows2,strict=True) for q in ('slot','group','code','h','kind'))
                paired.append(dict(engine=e,seed=k[0],cid=k[1],first=info['tag'],second=info2['tag'],
                        **{phase+'_'+q:t[q] for q in ('urgent','ordinary','wall','correct','hit')
                            for phase,t in [('first',info),('second',info2)]}))
            second,extra=grid(e,rerun,spec['limits'],'repeat',frozen['selected'],frozen['auto'])
            points+=second;details+=extra
    votes=actors_by_repeat(points,frozen['selected'],frozen['auto']) if paired else []
    for label,items in [('margin',points),('sweep',details),('repeat',paired),('stability',votes)]:
        export(BASE/'report'/('stress_'+e)/(label+'.csv'),items)
    print('deadline stress',e,'borderline',spec['trigger'],'physical repeats',len(paired),'duration budget',spec['seconds_reserved'])
    return points
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('engine',choices=['s','v'])
    p.add_argument('--prepare',action='store_true')
    x=p.parse_args()
    if x.prepare:prepare(x.engine)
    else:
        for r in check(x.engine,sa.audit(x.engine)):
            if r['offset'] in (-1,0,1) and r['cid']!='B':
                print(r['version'],r['S'],r['cid'],round(r['urgent_margin'],4),r['timely'],r['passed'],round(r['gain'],6))
