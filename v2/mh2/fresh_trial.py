"""Locked paired-manual test for the already-submitted decisions of study 15."""
from __future__ import annotations
import sys,math
from statistics import mean
from .common import read,digest,stamp,GPU_STOP
from .design import persist
from .host_design import BASE
from . import fresh_pack as fp
from . import stress_design as sd
from .stress_margin import read_all,measured
from .measure import export
from .host_audit import get,resolve
from .stress_audit import evaluate
from .stage import packet

D=BASE/'stress'/'fresh'
OUT=BASE/'report'/'fresh'
SEQUENCE={'s':('B','C10','C11','C15'),'v':('B','C15','C29')}
def evidence(e):
    src=sd.area(e)
    spec=read(src/'confirmation.json')
    assert spec['receipt']==digest(read(src/'round4.json'))
    assert set(spec['selected'])==set(sd.ACTORS)
    assert set(spec['selected'].values())|{'B'}==set(SEQUENCE[e])
    prior,again=[read_all(e,read(src/(x+'-jobs.json'))) for x in ('confirm','repeat')]
    limits=read(src/'design.json')['limits']
    assert (limits['S'],limits['P'])==((30,94) if e=='s' else (28,87))
    return spec,limits,prior,again

def time_estimate(engines):
    estimates=[]
    for e in engines:
        _,_,first,repeat=evidence(e)
        assert set(first)==set(repeat)
        for key in sorted(first):
            x,y=first[key][0],repeat[key][0]
            estimates.append(dict(engine=e,seed=key[0],cid=key[1],original=x['tag'],repeat=y['tag'],
                max_elapsed=max(x['elapsed'],y['elapsed'])))
    total=sum(r['max_elapsed'] for r in estimates)
    return dict(seconds=math.ceil(1.30*total+30*len(estimates)+620),workers=len(estimates),
                prior_seconds=total,examples=estimates)

def design(e):
    spec,limits,_,_=evidence(e)
    jobs=[]
    for cond,seq in zip(fp.CONDITIONS,(SEQUENCE[e],reversed(SEQUENCE[e]))):
        jobs.extend(fp.create(e,cond,c) for c in seq)
    meta=dict(engine=e,source=digest(spec),selected=spec['selected'],limits=limits,
              original_frozen=spec['locked'],index=digest(packet(fp.CATALOG)),sequence=[v['tag'] for v in jobs])
    return meta,jobs

def prepare():
    forecast=time_estimate('sv')
    assert stamp()+forecast['seconds']<GPU_STOP
    assert read(BASE/'host/host8probe/receipt.json')['ok'] is False
    assert not (BASE/'scale/s/design.json').exists()
    data={}
    for e in 'sv':
        doc,jobs=design(e)
        data[e]=doc
        for j in jobs:persist(BASE/'plans'/(j['tag']+'.json'),j)
        persist(D/(e+'-jobs.json'),jobs)
    persist(D/'basis.json',dict(forecast=forecast,design=data,registration=digest((BASE/'plans/26-同工单更换手册.md').read_bytes())))
    print('prepared',forecast['workers'],'reserve',forecast['seconds'],'left',math.floor(GPU_STOP-stamp()))

def release(e):
    meta=read(D/'basis.json')
    left=time_estimate('sv' if e=='s' else 'v')
    assert left['seconds']>=620
    if e=='v':assert all(get(q['tag'])[0]['ok'] for q in read(D/'s-jobs.json'))
    assert not (D/(e+'-release.json')).exists()
    t=stamp()
    assert t+left['seconds']<GPU_STOP
    persist(D/(e+'-release.json'),dict(t=t,basis=digest(meta),budget=left['seconds']))
    print('released design',e,'reserve',left['seconds'],'before stop',round(GPU_STOP-t))

def assess(hold,limits,cid):
    details=[]
    for condition in fp.CONDITIONS:
        r=hold[condition,cid]
        b=hold[condition,'B']
        floor=max(2*limits['sigma'],.05*b['G'])
        delta=r['G']-b['G']
        passed=cid!='B' and r['ok'] and delta>=floor
        details.append(dict(condition=condition,cid=cid,baseline=b['tag'],base_G=b['G'],base_wall=b['wall'],
                            threshold=floor,delta=delta,passed=passed,**r))
    both=all(x['passed'] for x in details)
    return details,both,mean(q['delta'] for q in details) if both else 0.

def audit(strict=True):
    basis=read(D/'basis.json')
    assert basis['registration']==digest((BASE/'plans/26-同工单更换手册.md').read_bytes())
    assert basis['forecast']==time_estimate('sv')
    _,new=fp.paired(BASE/'packets')
    old={x['h'] for x in lines_from_source()}
    assert all(x['h'] not in old for c in new for x in new[c])
    proof=[]
    for a,b in zip(new['shared'],new['distinct'],strict=True):
        tail=next((i for i,(s,t) in enumerate(zip(a['ids'][::-1],b['ids'][::-1],strict=True)) if s!=t),len(a['ids']))
        assert tail>=32 and (a['h']==b['h'])==(a['kind']=='S')
        proof.append(dict(slot=a['slot'],kind=a['kind'],code=a['truth'],group=a['group'],length=len(a['ids']),
                     shared_sha=a['h'],distinct_sha=b['h'],same_trailing_tokens=tail))
    export(OUT/'matched_inputs.csv',proof)
    byconfig=[];breakdown=[];actors=[];prior_end=0.
    for e in 'sv':
        meta,jobs=design(e)
        assert meta==basis['design'][e] and jobs==read(D/(e+'-jobs.json'))
        release_file=D/(e+'-release.json')
        if not release_file.exists():
            if strict:raise ValueError('not dispatched: '+e)
            break
        lock=read(release_file)
        assert lock['basis']==digest(basis) and lock['budget']==time_estimate('sv' if e=='s' else 'v')['seconds']
        assert lock['t']+lock['budget']<GPU_STOP and lock['t']>max(prior_end,meta['original_frozen'])
        if not strict and any(not (BASE/'host'/resolve(j['tag'])/'hash.json').exists() for j in jobs):break
        _,limits,first,again=evidence(e)
        hold={};pairs={}
        for j in jobs:
            r,q=get(j['tag'])
            assert j==read(BASE/'plans'/(j['tag']+'.json')) and r['begin']>max(prior_end,lock['t']-1.)
            prior_end=r['end']
            tag=r['tag'];cid=j['cid'];cond=j['condition']
            ref=first[2121 if cond=='shared' else 2122,cid][0]['tag']
            for f in ('settings.json','receipt.json'):
                a,b=[read(BASE/'host'/z/f) for z in (tag,ref)]
                if f=='settings.json':assert a==b
                else:assert a['cpus']==b['cpus']
            assert len(q)==12 and r['seed']==fp.SEED
            for item in q:
                k=cid,item['slot']
                tup=tuple(item[f] for f in ('code','kind','group','prompt','position'))
                assert tup==pairs.setdefault(k,tup)
            hold[cond,cid]=measured(r,q,limits)
        scores={}
        for c in SEQUENCE[e]:
            detail,both,gain=assess(hold,limits,c)
            old_scores=[]
            for raw in (first,again):
                tb={k:measured(t[0],t[1],limits) for k,t in raw.items()}
                old_scores.append(evaluate(tb,limits,c)[2])
            breakdown.extend(dict(engine=e,**x) for x in detail)
            owners=[k for k in sd.ACTORS if meta['selected'][k]==c]
            scores[c]=dict(engine=e,cid=c,observations=len(detail),first_gain=old_scores[0],repeat_gain=old_scores[1],
                        fresh_gain=gain,all_three_positive=all(x>0 for x in old_scores+[gain]),fresh_passed=both)
            byconfig.append(dict(**scores[c],owners=owners))
        actors.extend(dict(actor=m,**scores[meta['selected'][m]]) for m in sd.ACTORS)
    for name,rows in [('physical',breakdown),('configuration',byconfig),('frozen_actors',actors)]:
        export(OUT/(name+'.csv'),rows)
    if strict:assert len(breakdown)==14 and len(actors)==30
    print('fresh evidence',len(breakdown),'physical measurements',len(actors),'mapped decisions')
    return byconfig

def lines_from_source():
    from .workload import read_pack
    for group in ('stress17','host17'):
        for path in (BASE/'packets'/group).glob('*.json.gz'):
            yield from read_pack(path)['requests']

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='release':release(sys.argv[2])
    elif sys.argv[1]=='audit':audit()
    else:print(time_estimate('sv')['seconds'])
