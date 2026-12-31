"""Whitelisted CPU measurements for model-by-effort and delayed tool feedback."""
from __future__ import annotations
import re
from .common import *
from .design import persist
from .host_design import menu,prefix,BASE
from .host_pack import ordering
from .stress_pack import FOLDER,STAGE,entries

MODELS=('glm-5.3-flash','glm-5.3','glm-5.4')
LEVELS=('low','high','max')
TRAD=('random','rule','tpe')
CONDITIONS={m+'_'+l+'_'+mode:(m,l,mode) for mode in ('adaptive','delayed') for m in MODELS
            for l in (LEVELS if mode=='adaptive' else ('high',))}
ACTORS=TRAD+tuple(CONDITIONS)

def label(e):return prefix(e)+'x'
def area(e):return BASE/'stress'/e
def inputs(base,split,seed,cfg):
    folder=Path(base)/FOLDER
    raw=entries(folder,split,seed)
    return [entries(folder,'warm',2101)]+[[raw[i] for i in subs] for subs in ordering(raw,cfg)]

def worker_inputs(j):
    assert j['catalog']==FOLDER and j['kind']=='actual' and j['config']==menu()[j['cid']]
    assert j['index_sha']==digest(read(Path('packets')/FOLDER/'index.json'))
    groups=inputs('packets',j['split'],j['seed'],j['config'])
    assert digest([[r['h'] for r in g] for g in groups])==j['ordered']
    return groups

def create(e,tag,split,seed,cid):
    assert re.fullmatch(label(e)+r'[a-z0-9-]{1,35}',tag) and seed in STAGE[split]
    assert split in ('test','search')
    cfg=menu()[cid]
    groups=inputs(BASE/'packets',split,seed,cfg)
    return dict(**({'worker':'v'} if e=='v' else {}),tag=tag,kind='actual',timeout=480,catalog=FOLDER,
            config=cfg,cid=cid,seed=seed,split=split,index_sha=digest(read(BASE/'packets'/FOLDER/'index.json')),
            ordered=digest([[r['h'] for r in g] for g in groups]))
def emit(e,stage,rows):
    jobs=[create(e,*r) for r in rows]
    assert len({j['tag'] for j in jobs})==len(jobs)
    for j in jobs:persist(BASE/'plans'/(j['tag']+'.json'),j)
    persist(area(e)/(stage+'-jobs.json'),jobs)
    print(e,stage,*[j['tag'] for j in jobs],flush=True)
    return jobs
def design(e,primary):
    limits=dict(primary,S=math.ceil(.35*max(primary['wall'])))
    assert limits['P']==math.ceil(1.1*max(primary['wall']))
    return dict(actors=list(ACTORS),methods={m:list(v) for m,v in CONDITIONS.items()},engine=e,version=VERSIONS[e],
          limits=limits,budget=3,menu=menu(),catalog=FOLDER,index=digest(read(BASE/'packets'/FOLDER/'index.json')),
          model_size='17',token_max=4800,stages={a:list(b) for a,b in STAGE.items()},api_stop=API_STOP)
def base(e):
    return [(label(e)+'base','search',2111,'B')]
def initialize(e,primary):
    persist(area(e)/'design.json',design(e,primary))
    emit(e,'base',base(e))
