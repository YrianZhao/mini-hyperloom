"""Build immutable packet and job manifests. No GPU command accepts API text."""
from __future__ import annotations
import json,os,re
from pathlib import Path
from .common import *
from .workload import name_of

def persist(path,payload):
    p=Path(path)
    if p.exists():
        if read(p)!=payload:raise ValueError(f'already sealed {p}')
    else:write(p,payload)
    return payload

def catalog(size,tag,layout,instances,*,warm=1):
    rows=[]
    if warm:
        rows.append(dict(kind='id',seed=warm,split='warm',n=8))
    for split,seeds in instances:
        for seed in seeds:
            for kind,(n,rate) in layout.items():
                rows.append(dict(kind=kind,seed=seed,split=split,n=n,rate=rate))
    assert len(set(name_of(b['kind'],b['split'],b['seed']) for b in rows))==len(rows)
    data=dict(size=str(size),catalog=tag,jobs=rows)
    return persist(Path('night/plans')/(tag+'.json'),data)

def job(tag,idx,engine,profile,q,*,kinds=None,select=None,timeout=600,order=1):
    assert engine in VERSIONS and profile in PROFILES and 40<=timeout<=MAX_RUN
    cat=idx['spec']['catalog']
    size=idx['spec']['size']
    assert re.fullmatch('[a-z0-9-]{2,70}',tag)
    items=[b for b in idx['batches'] if b['split']!='warm' and
           ((kinds is None or b['kind'] in kinds) and (select is None or (b['split'],b['seed']) in select))]
    if not items:raise ValueError('empty chain')
    rng(cat,'order',order).shuffle(items)
    warm=[dict(name=b['name'],q=0) for b in idx['batches'] if b['split']=='warm']
    assert len(warm)==1
    batches=warm+[dict(name=b['name'],q=q[b['kind']] if isinstance(q,dict) else q) for b in items]
    return dict(engine=engine,size=str(size),run=tag,profile=profile,timeout=timeout,
                catalog=cat,index_sha=digest(idx),batches=batches)

def chain(label,jobs):
    assert len(set(b['run'] for b in jobs))==len(jobs)
    assert len(set(b['engine'] for b in jobs))==1
    raw=dict(chain=label,jobs=jobs)
    return persist('night/jobs/'+label+'.json',raw)

def calibration(tag,index,engine,reps,timeout=440):
    tasks=[job(f'{tag}-c{i}',index,engine,0,0,select=[('cal',i)],order=432+i,timeout=timeout) for i in reps]
    return chain(tag,tasks)

def pilot4():
    layout=dict(id=(80,0),skew=(60,0),shared=(80,0),distinct=(80,0),scatter=(80,34),steady=(80,20),burst=(80,20))
    catalog(4,'pilot4cal',layout,[('cal',[41,42,43])],warm=400)
    catalog(4,'pilot4bank',layout,[('search',[51,52]),('test',[61,62])],warm=401)
if __name__=='__main__': pilot4()
