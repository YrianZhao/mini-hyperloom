"""Small serial CPU study, isolated from GPU data and holdouts."""
from __future__ import annotations
from . import workload as w
from .common import *
from .design import persist

FOLDER='host17'
STAGE={'warm':(2001,),'cal':(2011,2012,2013),'search':(2021,),'test':(2031,2032)}
def specification():
    jobs=[dict(kind=k,n=n,seed=i,rate=0,split=s) for s,seeds in STAGE.items() for i in seeds
          for k,n in ([('id',1)] if s=='warm' else [('id',4),('shared',8)])]
    return dict(size='17',catalog=FOLDER,jobs=jobs,doc_length=256,
                adapter=digest(Path('mh2/host_pack.py').read_bytes()))
def entries(folder,split,seed):
    assert seed in STAGE[split]
    index=read(folder/'index.json')
    assert index['spec']==specification()
    def load(kind):
        name=f'{kind}-{split}-{seed}'
        raw=w.read_pack(folder/(name+'.json.gz'))
        assert digest(raw)==next(b['digest'] for b in index['batches'] if b['name']==name)
        return raw['requests']
    shorts=load('id')
    if split=='warm':return [dict(shorts[0],slot='W')]
    shared=load('shared');out=[]
    for i in range(4):
        pair=shared[i*2:i*2+2]
        assert sorted(x['group'] for x in pair)==[0,1]
        out.extend([dict(x,slot='D'+str(x['id'])) for x in pair])
        out.append(dict(shorts[i],slot='U'+str(i)))
    assert len(out)==12 and len({x['truth'] for x in out})==12
    return out
def ordering(rows,cfg):
    policy=cfg['policy']
    a=[i for i,r in enumerate(rows) if r['kind']=='S']
    b=sorted([i for i,r in enumerate(rows) if r['kind']=='P'],key=lambda i:rows[i]['group'])
    if policy=='urgent':order=a+b
    elif policy=='group':order=[j for i,s in enumerate(a) for j in (b[2*i],b[2*i+1],s)]
    elif policy=='fifo':order=list(range(len(rows)))
    else:raise ValueError('unknown policy')
    assert sorted(order)==list(range(len(rows)))
    return [order[i:i+cfg['cap']] for i in range(0,len(order),cfg['cap'])]

if __name__=='__main__':
    import sys
    spec=specification()
    if sys.argv[1]=='plan':persist('night/plans/host17.json',spec)
    else:
        assert read('night/plans/host17.json')==spec
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        old=w.LENGTH['P']
        try:
            w.LENGTH['P']=256
            w.make(spec)
        finally:w.LENGTH['P']=old
        for s,seeds in STAGE.items():
            for n in seeds:entries(Path('packets')/FOLDER,s,n)
        print('DONE')
