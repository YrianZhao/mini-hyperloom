"""Frozen extra contrasts. No use of scores to select tasks or baselines."""
import os,sys
from pathlib import Path
from mh2.measure import ROOT,check_receipt
from mh2.common import read,digest
from mh2.live import define
from mh2.design import persist,chain
from mh2.bank import gate_tuple
from mh2.episode import Episode
from blocks import MAIN,SMALL,REPLICATE,BLOCKS,PILOT
from decisions import MAIN as TASKS

MENUS=tuple(k+d for d in ('m2','m3') for k in MAIN)
CAPPED=tuple(k+'cap' for k in MAIN)
REPLAY=MAIN+REPLICATE+SMALL+PILOT+MENUS+CAPPED
LIVE=('v8live','s8live','v17live','s17live')

def view(data,suffix):
    tag=data['meta']['tag']
    assert tag in MAIN and suffix in ('m2','m3','cap')
    meta=dict(data['meta'],tag=tag+suffix)
    result={'meta':meta,'bank':data['bank']}
    if suffix=='cap':
        meta.update(budget=3,reference=[1,2])
        restricted={}
        for kind,rows in data['bank'].items():
            if kind=='id':continue
            items={tuple(r['profile']):r for r in rows['items'].values() if r['profile'][0] in (1,3,5)}
            assert len(items)==12
            base=items[1,2]['summary']
            reduced={}
            order=[(1,2)]+sorted(set(items)-{(1,2)})
            for i,key in enumerate(order):
                r=items[key]
                assert r['cfg']['seqs']<=32 and r['cfg']['chunk']==512
                d=gate_tuple(r['summary'],base,kind,rows)
                reduced['B' if not i else f'C{i:02d}']=dict(r,decision=d)
            restricted[kind]=dict(rows,items=reduced)
        result['bank']=restricted
        runs={r['run'] for b in restricted.values() for r in b['items'].values()}
        assert len(runs)==12
        meta['source']={r:meta['source'][r] for r in runs}
    return result

def make_views(tag):
    assert tag in MAIN
    for part in ('search','sealed'):
        d=read(ROOT/part/(tag+'.json'))
        for suffix in ('m2','m3','cap'):
            z=view(d,suffix)
            for task in TASKS:
                ep=Episode(z,task)
                original=Episode(d,task)
                assert len(ep.points)==(11 if suffix=='cap' else 24)
                assert ep.budget==(3 if suffix=='cap' else 6)
                assert set(ep.ids.values())<=set(original.ids.values())
                assert ep.ids!=original.ids
                if suffix!='cap':assert ep.ids['B']==original.ids['B']
                else:assert ep.ids['B']==(1,2)
            persist(ROOT/part/(tag+suffix+'.json'),z)
    print(tag,'additional aliases checked')

def register():
    check_receipt(ROOT/'packets'/'live17pack')
    protocols={}
    for e in 'vs':
        tag=e+'17live'
        pr=define(tag,'live17pack',e)
        code=tag+'begin'
        jobs=[j for token in ('cal','base') for j in read(ROOT/'jobs'/(tag+token+'.json'))['jobs']]
        q=chain(code,jobs)
        protocols[tag]=dict(design=digest(pr),begin=digest(q))
    persist(ROOT/'plans'/'35-freeze.json',dict(plan=digest((ROOT/'plans'/'35-难度与稳健性.md').read_bytes()),
            menus=list(MENUS),capped=list(CAPPED),live=protocols))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['register']:register()
    else:
        for tag in sys.argv[1:]:make_views(tag)
