"""Finite live trials. Each nontrivial agent action precedes its GPU observation.

The controller sees only packets and jobs through the current stage. It emits a
static, whitelisted job manifest. The local keyed process never handles SSH.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import argparse,json,time,sys,os,signal,math
from pathlib import Path
from .common import *
from .design import chain,job,persist,calibration as cal_jobs
from .bank import map_config,calibration as estimate
from .measure import recheck,summarise,lines,export
from .episode import Episode,group_score,compact_obs,parse_cfg,suggest
from .agency import Session
from .arc_run import credits
from .arc_audit import official_input
from .agent_run import valid
from .zhipu import invoke,key,save,ts,MODELS

NAMES=('random','rule','tpe')+MODELS

class LiveEpisode(Episode):
    """Unobserved configurations have no row and no score."""
    def __init__(self,protocol,cal):
        self.meta=protocol
        self.engine=protocol['engine'];self.tag=protocol['tag']
        self.key=self.tag+'-docs';self.task='docs'
        self.components=('shared','distinct','scatter')
        self.rates=protocol['rates'];self.budget=protocol['budget']
        self.frame=cal['scenarios']
        points=[(p,q) for p in range(7) for q in range(1,7) if (p,q)!=(0,2)]
        rng('live-menu',self.key).shuffle(points)
        self.ids={'B':(0,0),**{f'C{i+1:02d}':v for i,v in enumerate(points)}}
        self.points=list(self.ids)[1:]
        self.config={k:map_config('shared',*v) for k,v in self.ids.items()}
        assert len({parse_cfg(c) for c in self.config.values()})==len(self.config)==42
        self.score={};self.visible={};self.rows={};self.origin={}
        self.device=cal['device']
    def add(self,cid,run,split='search',seed=None):
        assert cid in self.ids and cid not in self.rows
        root=Path('night/runs')/run
        c,bs=recheck(root)
        assert c['ok'] and c['device']==self.device
        j=read(root/'job.json')
        assert j['size']==self.meta['size'] and j['engine']==self.engine
        p,q=self.ids[cid]
        assert j['profile']==p and j['index_sha']==self.meta['index_sha']
        obs={}
        for b in bs:
            k,s,t=b['name'].split('-')
            if s=='warm':continue
            assert s==split and int(t)==(seed or self.meta['search_seed']) and q==b['q']
            assert k in self.components and k not in obs
            obs[k]=summarise(b,self.frame[k]['limits'])
        assert set(obs)==set(self.components)
        self.origin[cid]=dict(run=run,start=c['start'],freed=c['freed'],
                              receipt=digest(read(root/'receipt.json')),runtime=c['release']['runtime'])
        self.record(cid,obs)
    def record(self,cid,obs):
        assert cid not in self.rows
        self.rows[cid]={k:dict(summary=s) for k,s in obs.items()}
        ref={k:r['summary'] for k,r in self.rows['B'].items()}
        self.score[cid]=group_score(obs,ref,self.components,self.frame,cid=='B')
        self.visible[cid]=dict(id=cid,data={k:compact_obs(obs[k]) for k in self.components})
        if cid=='B':self.start_threshold=self.score[cid]['threshold']

def define(tag,catalog,engine,budget=3):
    assert tag.isalnum() and 1<=budget<=6
    idx=read('night/packets/'+catalog+'/index.json')
    rows=idx['batches']
    def seeds(s):return sorted(set(b['seed'] for b in rows if b['split']==s))
    cal=seeds('cal');search=seeds('search');test=seeds('test')
    assert len(cal)==3 and len(search)==1 and len(test)==2
    folder=Path('night/live')/tag
    protocol=dict(tag=tag,engine=engine,size=idx['spec']['size'],catalog=catalog,index_sha=digest(idx),
        rates={b['kind']:b['rate'] for b in rows if b['split']=='search'},cal=cal,
        search_seed=search[0],test_seeds=test,budget=budget,models=list(MODELS),
        methods=list(NAMES),effort='high',token_max=4800,timeout=480)
    persist(folder/'design.json',protocol)
    cal_jobs(tag+'cal',idx,engine,cal,timeout=protocol['timeout'])
    launch=job(tag+'-base',idx,engine,0,0,select=[('search',search[0])],order=1313,timeout=protocol['timeout'])
    chain(tag+'base',[launch])
    return protocol

def get(tag,stage):
    assert tag.isalnum()
    root=Path('night/live')/tag
    pr=read(root/'design.json')
    calfile=root/'cal.json'
    if not calfile.exists():persist(calfile,estimate([tag+'cal-c'+str(i) for i in pr['cal']]))
    cal=read(calfile)
    ep=LiveEpisode(pr,cal)
    ep.add('B',tag+'-base')
    for i in range(1,stage+1):
        dispatch=read(root/f'round{i}.json')
        for cid,run in dispatch['physical'].items():
            replacement=root/'substitutions.json'
            if replacement.exists():run=read(replacement).get(run,run)
            ep.add(cid,run)
            assert ep.origin[cid]['start']+5>dispatch['decided']
    return ep,root

def history(ep,root,actor,round_no):
    if actor in MODELS:
        session=Session(ep)
        for i in range(1,round_no):
            r=read(root/f'round{i}.json')['actions'][actor]
            raw=lines(root/f'api-{actor}-{i}.jsonl')[-1]
            assert raw['digest']==r['api'] and raw['digest']==digest(raw['response'])
            val=session.advance(raw['response'])
            assert {k:val[k] for k in r['action']}==r['action']
        return session,session.seen,None
    # RNG state is replayed without reading any future observation.
    seen=[]
    gen=rng(ep.key,'traditional',actor)
    for i in range(1,round_no):
        p=suggest(ep,actor,seen,gen)
        assert [p]==read(root/f'round{i}.json')['actions'][actor]['action']['unlocked']
        seen.append(p)
    return None,seen,gen

def choose(credential,ep,folder,actor,round_no,until):
    session,seen,gen=history(ep,folder,actor,round_no)
    stage='submit' if round_no>ep.budget else 'measure'
    if actor not in MODELS:
        if stage=='measure':
            p=suggest(ep,actor,seen,gen)
            action=dict(valid=True,unlocked=[p],reason='ok')
        else:action=dict(valid=True,proposal=ep.best(seen),unlocked=[],reason='ok')
        return dict(action=action,prior=seen)
    expected,msgs,tools=session.prepare()
    if expected!=stage:raise ValueError('stage drift')
    f=folder/f'api-{actor}-{round_no}.jsonl'
    raw=lines(f)
    if raw and any(x['response'].get('actual') not in (None,actor) for x in raw):raise ValueError('provider drift')
    if raw and valid(raw[-1]['response']):result=raw[-1]['response']
    else:
        if len(raw)>=3:raise RuntimeError('retry budget exhausted')
        if time.time()+145>until:raise TimeoutError('no time')
        result=invoke(credential,actor,ep.meta['effort'],msgs,limit=ep.meta['token_max'],tools=tools,timeout=130,deadline=until)
        save(f,dict(response=result,digest=digest(result),received=ts()))
    if not valid(result):raise RuntimeError(f'provider interruption ({result.get("status")})')
    assert result['input_hash']==official_input(result,msgs,tools)
    _,a=session.determine(result)
    return dict(action=a,api=digest(result),prior=seen)

def decide(tag,i,until,cred=None,workers=3):
    ep,folder=get(tag,i-1)
    assert i<=ep.budget+1
    file=folder/f'round{i}.json'
    if file.exists():
        r=read(file)
    else:
        cred=cred or key()
        def one(actor):return actor,choose(cred,ep,folder,actor,i,until)
        with ThreadPoolExecutor(workers) as pool:actions=dict(pool.map(one,NAMES))
        union=sorted({c for row in actions.values() for c in row['action']['unlocked']} - set(ep.rows))
        rng(ep.key,i,'delivery').shuffle(union)
        physical={cid:f'{tag}-r{i}-{cid.lower()}' for cid in union}
        r=persist(file,dict(actions=actions,physical=physical,order=union,decided=stamp(),episode=ep.key,
                         offer=digest(ep.offer().encode()),stage=i))
    index=read('night/packets/'+ep.meta['catalog']+'/index.json')
    jobs=[]
    for cid in r['order']:
        p,q=ep.ids[cid]
        jobs.append(job(r['physical'][cid],index,ep.engine,p,q,select=[('search',ep.meta['search_seed'])],
                        timeout=ep.meta['timeout'],order=1313))
    if jobs:chain(f'{tag}r{i}',jobs)
    print('round',i,'actions',{m:a['action'] for m,a in r['actions'].items()},'new trials',len(jobs))
    if i==ep.budget+1:confirm(ep,folder,index,r)
    return r

def confirm(ep,folder,index,last):
    tag=ep.tag
    selected={actor:a['action'].get('proposal','B') for actor,a in last['actions'].items()}
    choices=sorted(set(selected.values())-{'B'})
    rng(ep.key,'confirmation').shuffle(choices)
    if not choices:choices=['B']
    assert all(cid in ep.rows for cid in choices)
    # A1, B1s in randomized order, B2s in reverse order, A2.
    order=[(1,'A','B')]+[(1,'B',x) for x in choices]+[(2,'B',x) for x in reversed(choices)]+[(2,'A','B')]
    starts=[]
    for number,(pair,role,cid) in enumerate(order):
        p,q=ep.ids[cid]
        run=f'{tag}-hold-{number+1}-{role.lower()}{pair}-{cid.lower()}'
        starts.append(job(run,index,ep.engine,p,q,select=[('test',ep.meta['test_seeds'][pair-1])],
                          timeout=ep.meta['timeout'],order=1600+pair))
    persist(folder/'frozen.json',dict(selected=selected,menu=ep.ids,scores=ep.score,search=ep.origin,
        order=[list(x) for x in order],time=last['decided'],receipt=digest(last)))
    chain(tag+'hold',starts)

def verify(tag):
    folder=Path('night/live')/tag
    pr=read(folder/'design.json')
    base,folder=get(tag,pr['budget'])
    freeze=read(folder/'frozen.json')
    assert freeze['receipt']==digest(read(folder/f"round{base.budget+1}.json"))
    observed={}
    for i in range(1,base.budget+2):
        # Validate sequential dependencies with exactly the pre-round support.
        ep,_=get(tag,i-1)
        rec=read(folder/f'round{i}.json')
        assert rec['offer']==digest(ep.offer().encode())
        for m in NAMES:
            x=choose(None,ep,folder,m,i,0)
            assert x==rec['actions'][m]
            if m in MODELS:
                p=lines(folder/f'api-{m}-{i}.jsonl')[-1]
                start=datetime.fromisoformat(p['response']['utc']).timestamp()
                assert max(row['freed'] for row in ep.origin.values())<=start+5
                assert datetime.fromisoformat(p['received']).timestamp()<=rec['decided']+.1
        assert set(rec['physical'])=={x for a in rec['actions'].values() for x in a['action']['unlocked']} - set(ep.rows)
        for cid,run in rec['physical'].items():
            observed[cid]=run
    assert observed.keys()==base.origin.keys()-{'B'}
    jobs=read('night/jobs/'+tag+'hold.json')['jobs']
    test=[]
    for index,((pair,role,cid),j) in enumerate(zip(freeze['order'],jobs,strict=True)):
        p=Path('night/runs')/j['run']
        assert read(p/'job.json')==j
        c=read(p/'cleanup.json')
        assert c['start']+5>freeze['time']
        if index:assert c['start']>=prev
        prev=c['freed']
    for pair in (1,2):
        ep=LiveEpisode(pr,read(folder/'cal.json'))
        records=sorted([(role,cid,j['run']) for (number,role,cid),j in zip(freeze['order'],jobs,strict=True) if number==pair])
        for role,cid,run in records:
            if cid=='B' and role=='B':continue
            ep.add(cid,run,'test',pr['test_seeds'][pair-1])
        test.append(ep)
    detail=[]
    for m,cid in freeze['selected'].items():
        last=read(folder/f"round{base.budget+1}.json")['actions'][m]
        approved=cid!='B' and all(t.score[cid]['accepted'] for t in test)
        kept=sum(t.score[cid]['delta'] for t in test)/2 if approved else 0
        detail.append(dict(method=m,selected=cid,configuration=base.config[cid],seen=last['prior'],
                     valid=last['action']['valid'],passed=approved,keep=kept,
                     pair1=test[0].score[cid],pair2=test[1].score[cid]))
    persist(folder/'validated.json',dict(scores=[t.score for t in test],details=detail,
              reference=[t.origin for t in test],measurements=[t.visible for t in test]))
    export(folder/'comparison.csv',detail)
    print([(e['method'],e['selected'],e['passed'],round(e['keep'],3)) for e in detail])
    return detail

if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('tag')
    pa.add_argument('step')
    pa.add_argument('--until',type=int,default=API_STOP)
    args=pa.parse_args()
    os.umask(0o077)
    if args.step=='verify':verify(args.tag)
    else:
        until=min(args.until,API_STOP)
        signal.alarm(max(1,int(until-time.time())))
        decide(args.tag,int(args.step),until)
