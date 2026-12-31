"""Independent Python recheck. No third-party modules, model library or accelerator."""
from __future__ import annotations
import itertools
from collections import OrderedDict
from .cache_cpu import SEEDS,CAPS,CONTROL,LEGAL,trace,ordering,groups,upper,bounds,conform,expense
from .measure import ROOT,check_receipt,export
from .common import digest,read,Path,VERSIONS,API_STOP
from .design import persist

FOLDER=ROOT/'cache'
PACKET=ROOT/'packets'/'cache17'

def block_keys(seq):
    # Same block tokens with different parents must never be folded together.
    keys={}
    out=[]
    for row in seq:
        ids=row['ids'];parent=0;req=[]
        for start in range(0,len(ids),16):
            parent=keys.setdefault((parent,tuple(ids[start:start+16])),len(keys)+1)
            req.append(parent)
        out.append(req)
    return out

def blocks(keys,order,cap):
    # Independent model of the queue of released blocks. Recently returned suffixes
    # are evicted before the beginning of the same request.
    cache=OrderedDict()
    totals=[]
    for ix in order:
        current=keys[ix]
        matched=0
        for key in current[:-1]:
            if key not in cache:break
            matched+=1;del cache[key]
        totals.append(matched*16)
        while len(cache)+len(current)>cap//16:
            cache.popitem(last=False)
        cache.update((key,1) for key in reversed(current))
    return totals

def radix(lcps,order,cap):
    # Keep only internal branch and leaf endpoints. An edge is identified
    # by a representative input and absolute depth, not by its token string.
    size=0
    nodes={}  # key -> [parent, most recent access]
    found=[]
    def depth(k):return k[1] if k else 0
    for t,i in enumerate(order):
        def overlap(key):return min(lcps[i][key[0]],depth(key))
        ix=3*t
        # If the best match ends in an edge, the cache creates a split node.
        near=max(nodes,key=lambda z:(overlap(z),-depth(z)),default=None)
        hit=overlap(near) if near else 0
        found.append(hit)
        if not hit:near=None
        elif depth(near)>hit:
            branch=(i,hit)
            nodes[branch]=[nodes[near][0],ix]
            nodes[near]=[branch,ix]
            near=branch
        locked=set()
        cur=near
        while cur:
            locked.add(cur);nodes[cur][1]=ix+1;cur=nodes[cur][0]
        while size+1536-hit>cap:
            parents={x[0] for x in nodes.values()}
            leaf=min((k for k in nodes if k not in locked and k not in parents),key=lambda k:nodes[k][1])
            size-=depth(leaf)-depth(nodes[leaf][0])
            del nodes[leaf]
        nodes[(i,1536)]=[near,ix+2]
        size+=1536-hit
    return found

def label(e,seed,capacity):return f'{e}{seed}c{capacity}'
def reader(engine):
    f=FOLDER/(engine+'.json')
    result=read(f)
    assert result['engine']==engine and result['version']==VERSIONS[engine] and not result['cuda_visible']
    assert result['threads']==1 and result['begin']<result['end']<API_STOP
    assert result['index']==digest(read(PACKET/'index.json'))
    assert result['block']==(16 if engine=='v' else 1)
    assert result['code']==digest(Path('mh2/cache_cpu.py').read_bytes())
    assert len(result['modules'])>=2
    assert [(r['seed'],r['capacity']) for r in result['rows']]==list(itertools.product(SEEDS,CAPS))
    assert digest(result)==read(f.with_suffix('.receipt.json'))['sha256']
    return result
def data():
    return {label(e,r['seed'],r['capacity']):dict(r,engine=e) for e in ('s','v') for r in reader(e)['rows']}
def validate():
    check_receipt(PACKET)
    rows=[]
    for e in ('v','s'):
        header=reader(e)
        block=header['block']
        for row in header['rows']:
            cap=row['capacity'];seed=row['seed']
            src=trace(PACKET,seed)
            neg=trace(PACKET,seed,'distinct')
            assert row['waves']==groups(src)==groups(neg)
            bt,nt=bounds(src,block),bounds(neg,block)
            main,ab=(block_keys(src),block_keys(neg)) if e=='v' else (bt,nt)
            calc=blocks if e=='v' else radix
            assert sorted(row['hits'])==LEGAL and sorted(row['controls'])==sorted(CONTROL)
            for code,actual in row['hits'].items():
                idx=ordering(code)
                assert sorted(idx)==list(range(24))
                assert expense(code)==sum(max(0,i-j) for i,j in enumerate(idx))<=14
                conform(actual,code,bt,block)
                assert actual==calc(main,idx,cap),(e,seed,cap,code)
            for code,control in row['controls'].items():
                assert control['repeat']==row['hits'][code]
                assert control['large']==upper(bt,code)==calc(main,ordering(code),24*1536)
                assert max(control['distinct'])<16
                assert control['distinct']==calc(ab,ordering(code),cap)
                rows.append(dict(engine=e,seed=seed,capacity=cap,control=code,observed=sum(control['repeat']),
                     unlimited=sum(control['large']),distinct=sum(control['distinct']),
                     all_plans=len(LEGAL),matches=len(row['hits'])*24,source=header['code'],packet=header['index']))
    export(ROOT/'report'/'cache_checks.csv',rows)
    print('cache plans verified',len(rows)*len(LEGAL)//len(CONTROL),'per-request matches',len(rows)*len(LEGAL)*24//len(CONTROL))
    return rows
if __name__=='__main__':validate()
