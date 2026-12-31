"""A new matched pair with common urgent prompts, ticket identifiers and answers."""
from __future__ import annotations
import sys
from . import workload as w
from .common import *
from .host_design import menu,prefix
from .host_pack import ordering
from .design import persist

CATALOG='fresh17'
CONDITIONS=('shared','distinct')
SEED=2701
def specification():
    jobs=[dict(kind=k,n=n,seed=i,rate=0,split=s) for k,n,i,s in [
        ('id',1,2700,'warm'),('id',4,SEED,'test'),('shared',8,SEED,'test'),('distinct',8,SEED,'test')]]
    return dict(size='17',catalog=CATALOG,jobs=jobs,doc_length=256,adapter=digest(Path('mh2/fresh_pack.py').read_bytes()))

def paired(base):
    d=Path(base)/CATALOG
    doc=read(d/'index.json')
    assert doc['spec']==specification()
    def get(kind,split,seed):
        key=w.name_of(kind,split,seed)
        r=w.read_pack(d/(key+'.json.gz'))
        assert digest(r)==next(a['digest'] for a in doc['batches'] if a['name']==key)
        assert all(digest(x['ids'])==x['h'] for x in r['requests'])
        return r['requests']
    warm=dict(get('id','warm',2700)[0],slot='W')
    urgent=get('id','test',SEED)
    batches={}
    for condition,expected in zip(CONDITIONS,(2,8)):
        docs=get(condition,'test',SEED)
        assert len({tuple(r['ids'][:160]) for r in docs})==expected
        assert len(docs)==8 and all(len(r['ids'])==256 for r in docs)
        inputs=[]
        for i in range(4):
            part=docs[2*i:2*i+2]
            assert sorted(x['group'] for x in part)==[0,1]
            inputs.extend([dict(x,slot='D'+str(x['id'])) for x in part])
            inputs.append(dict(urgent[i],slot='U'+str(i)))
        assert len(inputs)==12 and len({x['truth'] for x in inputs})==12
        batches[condition]=inputs
    for a,b in zip(batches['shared'],batches['distinct'],strict=True):
        assert all(a[k]==b[k] for k in ('id','truth','kind','slot','group','offset','max_tokens'))
        if a['kind']=='S':assert a==b
        else:assert a['h']!=b['h']
    return warm,batches

def inputs(base,condition,cfg):
    warm,batches=paired(base)
    q=batches[condition]
    return [[warm]]+[[q[i] for i in idx] for idx in ordering(q,cfg)]

def create(e,condition,cid,base='night/packets'):
    assert e in ('s','v') and condition in CONDITIONS
    cfg=menu()[cid]
    root=Path(base)/CATALOG
    tag=prefix(e)+'xfresh-'+condition+'-'+cid.lower()
    b=inputs(base,condition,cfg)
    return dict(**({'worker':'v'} if e=='v' else {}),tag=tag,kind='actual',timeout=480,catalog=CATALOG,
        config=cfg,cid=cid,seed=SEED,split='test',condition=condition,index_sha=digest(read(root/'index.json')),
        ordered=digest([[r['h'] for r in g] for g in b]))

def worker_inputs(j):
    assert j==create(j.get('worker','s'),j['condition'],j['cid'],'packets')
    return inputs('packets',j['condition'],j['config'])

if __name__=='__main__':
    spec=specification()
    target='night/plans/'+CATALOG+'.json'
    if sys.argv[1]=='plan':
        persist(target,spec)
    else:
        assert sys.argv[1]=='make' and spec==read(target)
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        old=w.LENGTH['P']
        try:
            w.LENGTH['P']=256
            w.make(spec)
        finally:w.LENGTH['P']=old
        warm,b=paired('packets')
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained('models/'+MODEL['17'],local_files_only=True,trust_remote_code=False)
        for a,c in zip(b['shared'],b['distinct'],strict=True):
            assert tok.decode(a['ids']).rsplit('工单',1)[1]==tok.decode(c['ids']).rsplit('工单',1)[1]
        print('matched input ready')
