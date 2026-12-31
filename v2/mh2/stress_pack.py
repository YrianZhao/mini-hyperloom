"""New paired CPU inputs. Unshared manuals retain the virtual group labels."""
from __future__ import annotations
from . import workload as w
from .common import *
from .design import persist

FOLDER='stress17'
STAGE={'warm':(2101,),'search':(2111,),'test':(2121,2122)}
def manual(seed):
    return 'distinct' if seed==2122 else 'shared'
def specification():
    jobs=[dict(kind=k,n=n,seed=i,rate=0,split=s) for s,seeds in STAGE.items() for i in seeds
          for k,n in ([('id',1)] if s=='warm' else [('id',4),(manual(i),8)])]
    return dict(size='17',catalog=FOLDER,jobs=jobs,doc_length=256,
                adapter=digest(Path('mh2/stress_pack.py').read_bytes()))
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
    shared=load(manual(seed));out=[]
    assert len({tuple(r['ids'][:160]) for r in shared})==(8 if seed==2122 else 2)
    for i in range(4):
        pair=shared[i*2:i*2+2]
        assert sorted(x['group'] for x in pair)==[0,1]
        out.extend([dict(x,slot='D'+str(x['id'])) for x in pair])
        out.append(dict(shorts[i],slot='U'+str(i)))
    assert len(out)==12 and len({x['truth'] for x in out})==12
    return out

if __name__=='__main__':
    import sys
    spec=specification()
    if sys.argv[1]=='plan':persist('night/plans/stress17.json',spec)
    else:
        assert sys.argv[1]=='make' and read('night/plans/stress17.json')==spec
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        old=w.LENGTH['P']
        try:w.LENGTH['P']=256;w.make(spec)
        finally:w.LENGTH['P']=old
        for s,seeds in STAGE.items():
            for n in seeds:entries(Path('packets')/FOLDER,s,n)
        print('DONE')
