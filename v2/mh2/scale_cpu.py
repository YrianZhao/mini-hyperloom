"""Transfer the frozen 1.7B choices without re-tuning on an 8B model."""
from __future__ import annotations
import argparse
from .host_design import prefix,menu,construct,workspace,BASE
from .host_audit import result,get,resolve
from .zhipu import MODELS
from .design import persist
from .common import *
from .measure import export

OWNER=('rule',)+MODELS
def folder(e):
    assert e in ('s','v')
    return BASE/'scale'/e

def assets():
    x=read(BASE/'weights/17.json')
    y=read(BASE/'weights/8.json')
    for n,spec in (('8',y),('17',x)):
        record=read(BASE/'env'/('primary-weights-8.json' if n=='8' else 'small-weights-17.json'))
        assert record['manifest']==digest(spec)
        assert record['files']=={k:v['sha256'] for k,v in spec['files'].items()}
    matches={}
    for k in ('tokenizer.json','tokenizer_config.json','merges.txt','vocab.json'):
        assert x['files'][k]['sha256']==y['files'][k]['sha256']
        matches[k]=x['files'][k]['sha256']
    tmpl=lambda n:read(BASE/'packets'/n/'index.json')['template']
    assert tmpl('host17')==tmpl('smoke8')==tmpl('smoke17')
    return dict(model8=digest(y),model17=digest(x),common=matches,template=tmpl('host17'))

def enlarge(job,tag):
    return dict(job,tag=tag,size='8',timeout=890,weight_spec=digest(read(BASE/'weights/8.json')))
def probe(e):
    # Same short, pre-tokenized input as for version 17.
    name=prefix(e)+('probe2' if e=='v' else 'probe1')
    return enlarge(read(BASE/'plans'/(name+'.json')),prefix(e)+'8probe')
def plan(e):
    root=workspace(e)
    doc=read(root/'confirmation.json')
    assert doc['receipt']==digest(read(root/'round4.json'))
    selected={k:doc['selected'][k] for k in OWNER}
    want={'B',*selected.values()}
    items=[];jobs=[]
    for tag,split,seed,cid in doc['held_order']:
        if cid not in want:continue
        job=construct(tag,split,seed,cid)
        assert read(BASE/'plans'/(tag+'.json'))==job
        newtag=prefix(e)+'8'+tag[len(prefix(e)):]
        pairs=dict(seed=seed,cid=cid,source=tag,target=newtag)
        items.append(pairs)
        jobs.append(enlarge(job,newtag))
    assert len(items)==len(want)*2 and [x['cid'] for x in items[:len(want)]]==[x['cid'] for x in reversed(items[len(want):])]
    assert {q['seed'] for q in items}=={2031,2032}
    return dict(engine=e,assets=assets(),frozen=digest(doc),decided=doc['locked'],selected=selected,items=items),jobs

def checked_probe(e):
    run=probe(e);tag=run['tag']
    assert read(folder(e)/'probe-jobs.json')==[run]
    r,items=result(tag)
    assert r['ok'] and r['n']==r['correct']==3 and r['min_available']>=16
    return r

def prepare(e,stage):
    persist(folder(e)/'assets.json',assets())
    if stage=='probe':jobs=[probe(e)]
    else:
        assert stage=='confirm'
        p=checked_probe(e)
        meta,jobs=plan(e)
        for item in meta['items']:get(item['source'])
        persist(folder(e)/'design.json',meta)
        print('probe resource',p['min_available'],p['elapsed'])
    for j in jobs:persist(BASE/'plans'/(j['tag']+'.json'),j)
    persist(folder(e)/(stage+'-jobs.json'),jobs)
    print(stage,*[j['tag'] for j in jobs])

def direction(xs):
    if len(xs)!=2 or None in xs:return 'incomplete'
    if min(xs)>=.05-1e-12:return 'up'
    if max(xs)<=-.05+1e-12:return 'down'
    if all(abs(x)<.05 for x in xs):return 'flat'
    return 'unstable'
def ratio(b,r):
    return b['wall']/r['wall']-1 if b['correct']==r['correct']==12 else None

def audit(e,strict=True):
    root=folder(e);dst=BASE/'report'
    assert read(root/'assets.json')==assets()
    check=probe(e)
    assert read(root/'probe-jobs.json')==[check]
    target=BASE/'host'/check['tag']
    if not (target/'hash.json').exists():
        if strict:raise ValueError('missing 8B probe receipt')
        return []
    p,rows=result(check['tag'])
    if p['ok'] and p['correct']==p['n']==3:
        from .scale_budget import export_known
        export_known(e)
    if not (root/'design.json').exists():
        print('scale',e,'probe only',p['ok'],p.get('correct'))
        return []
    checked_probe(e)
    meta,jobs=plan(e)
    assert read(root/'design.json')==meta
    assert read(root/'confirm-jobs.json')==jobs
    if not strict and not all((BASE/'host'/resolve(j['tag'])/'hash.json').exists() for j in jobs):return []
    results={};observed=[];last=max(p['end'],meta['decided'])
    for x in meta['items']:
        seed=x['seed'];cid=x['cid']
        a,aa=get(x['source']);b,bb=get(x['target'])
        assert a['cid']==b['cid']==cid and a['seed']==b['seed']==seed and a['version']==b['version']
        assert a['size']=='17' and b['size']=='8'
        assert last<=b['begin']+1.5 and a['end']<=b['begin']+1.5
        last=b['end']
        for f in ('settings.json','receipt.json'):
            u,v=[read(BASE/'host'/z['tag']/f) for z in (a,b)]
            if f=='settings.json':
                assert dict(u,model=MODEL['8'])==v
            else:assert u['cpus']==v['cpus']
        assert [v['h'] for v in aa]==[v['h'] for v in bb]
        results[seed,cid,'17']=a
        results[seed,cid,'8']=b
    for x in meta['items']:
        for size in ('17','8'):
            seed=x['seed'];cid=x['cid']
            z=results[seed,cid,size];b=results[seed,'B',size]
            observed.append(dict(engine=e,size=size,seed=seed,cid=cid,configuration=menu()[cid],run=z['tag'],B=b['tag'],
                  B_s=b['wall'],seconds=z['wall'],correct=z['correct'],hit=z['hit'],urgent=z['urgent'],ordinary=z['ordinary'],
                  correct_per_s=z['correct']/z['wall'],full_rate_ratio_minus_one=ratio(b,z)))
    actors=[]
    for m,c in meta['selected'].items():
        deltas={n:[ratio(results[i,'B',n],results[i,c,n]) for i in (2031,2032)] for n in ('17','8')}
        before,after=(direction(deltas[n]) for n in ('17','8'))
        clear=before in ('flat','up','down') and after in ('flat','up','down')
        actors.append(dict(engine=e,actor=m,cid=c,small_2031=deltas['17'][0],small_2032=deltas['17'][1],
              large_2031=deltas['8'][0],large_2032=deltas['8'][1],small=before,large=after,
              stable_and_same=(before==after) if clear else None))
    export(dst/f'scale_{e}_measurements.csv',observed)
    export(dst/f'scale_{e}_transfer.csv',actors)
    print('scale verified',e,len(observed),'matched records',len(actors),'transfer decisions')
    return actors

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('engine',choices=['v','s'])
    p.add_argument('action',choices=['probe','confirm','audit'])
    args=p.parse_args()
    if args.action=='audit':audit(args.engine)
    else:prepare(args.engine,args.action)
