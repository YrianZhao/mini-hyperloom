"""Immutable plans for small CPU trials. No GPU semantics here."""
from __future__ import annotations
import itertools,re,sys
from .host_pack import entries,ordering,STAGE
from .common import *
from .design import persist

BASE=Path('night')
LAB=BASE/'hostlive'
DATA=BASE/'packets'/'host17'
BASELINE=(256,0,2,'fifo')
NAMES=('random','rule','tpe','glm-5.3-flash','glm-5.3','glm-5.4')
def menu():
    z=list(itertools.product([256,1024],[0,1],[2,4,6],['fifo','urgent','group']))
    z.remove(BASELINE)
    rng('host','v1').shuffle(z)
    return {('B' if i==0 else 'C%02d'%i):dict(seqs=8,chunk=x[0],cache=x[1],cap=x[2],policy=x[3]) for i,x in enumerate([BASELINE]+z)}
def prefix(e):
    return {'s':'host','v':'hostv'}[e]
def workspace(e):return BASE/(prefix(e)+'live')
def specification(e='s'):
    return dict(config=menu(),methods=list(NAMES),effort='high',token_max=4800,engine=e,size='17',tag=prefix(e)+'17',
             timeout=480,budget=3,index_sha=digest(read(DATA/'index.json')),api_deadline=API_STOP)
def construct(tag,split,seed,cid):
    assert re.fullmatch('host[a-z0-9-]{2,42}',tag) and seed in STAGE[split]
    cfg=menu()[cid]
    rows=entries(DATA,split,seed)
    work=[entries(DATA,'warm',2001)]+[[rows[i] for i in z] for z in ordering(rows,cfg)]
    return dict(**({'worker':'v'} if tag.startswith('hostv') else {}),tag=tag,kind='actual',timeout=480,config=cfg,cid=cid,seed=seed,split=split,
        index_sha=digest(read(DATA/'index.json')),ordered=digest([[r['h'] for r in g] for g in work]))
def jobs(name,items,e='s'):
    LAB=workspace(e)
    orders=[construct(*x) for x in items]
    assert len({j['tag'] for j in orders})==len(items) and all(j.get('worker','s')==e for j in orders)
    for j in orders:persist(BASE/'plans'/(j['tag']+'.json'),j)
    persist(LAB/(name+'-jobs.json'),orders)
    print(name,*[r['tag'] for r in orders])
    return orders
def training(e):
    root=prefix(e)
    return [(root+'cal'+str(seed),'cal',seed,'B') for seed in STAGE['cal']]+[(root+'base','search',2021,'B')]
def define(e='s'):
    persist(workspace(e)/'design.json',specification(e))
    jobs('training',training(e),e)
if __name__=='__main__':define(sys.argv[1] if len(sys.argv)>1 else 's')
