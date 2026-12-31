"""Construct a bounded, blinded replay. Agent sees the search half only."""
from __future__ import annotations
from collections import defaultdict
import statistics,math,sys
from .common import *
from .measure import ROOT,recheck,summarise,check_receipt,lines
from .design import persist,chain,job

def calibration(tags,guard=1.1):
    strata=defaultdict(list)
    cards=set()
    for tag in tags:
        c,batches=recheck(ROOT/'runs'/tag)
        assert c['ok']
        cards.add(c['device'])
        for batch in batches:
            if '-cal-' in batch['name']:strata[batch['kind']].append(batch)
    assert len(cards)==1
    result={}
    for k,bs in strata.items():
        if len(bs)<3:raise ValueError('less than 3 calibration starts')
        assert len(set(b['name'] for b in bs))==len(bs)
        summary=[summarise(b) for b in bs]
        limits={cat:50*math.ceil(guard*max(r['groups'][cat]['p95'] for r in summary)/50) for cat in summary[0]['groups']}
        gs=[summarise(b,limits)['G'] for b in bs]
        result[k]=dict(limits=limits,sd=statistics.stdev(gs),G=gs,correct=[x['correct'] for x in summary],
                       n=summary[0]['n'],wall=[x['wall_s'] for x in summary])
    return dict(calibration=tags,device=next(iter(cards)),scenarios=result)

def action_set():
    return [(0,0)]+[(p,q) for p in range(1,7) for q in range(1,5)]
def legal(kind):
    return [(0,0),(0,1),(0,2),(0,3)] if kind=='id' else action_set()
def name_of(p,q):
    return f'p{p}q{q}'

def build_jobs(tag,cat,engine,pair,*,order=0,timeout=450,kinds=FAMILIES,points=None):
    idx=read(ROOT/'packets'/cat/'index.json')
    assert len(pair)==2 and pair[0]!=pair[1]
    todo=list(points or action_set())
    if points is None and 'id' in kinds:
        todo.extend([(0,1),(0,2),(0,3)])
    rng('run-order',order).shuffle(todo)
    jobs=[]
    for i,(p,q) in enumerate(todo):
        chosen=[k for k in kinds if (p,q) in legal(k)]
        if not chosen:continue
        jobs.append(job(tag+'-'+name_of(p,q),idx,engine,p,q,kinds=chosen,
            select=[('search',pair[0]),('test',pair[1])],timeout=timeout,order=order*100+i))
        assert len(jobs[-1]['batches'])==1+2*len(chosen)
    return chain(tag,jobs)

def gate_tuple(s,b,k,cal):
    reasons=[]
    required=.98 if k in ('id','shared','distinct','scatter') else .95
    if s['correct']/s['n']<required:reasons.append('quality')
    if s['correct']/s['n']+1e-10 < b['correct']/b['n']-.01:reasons.append('regression')
    if s['truncated'] or s['errors']:reasons.append('incomplete')
    if any(y['p95']>cal['limits'][x] for x,y in s['groups'].items()):reasons.append('tail')
    if s['groups'].get('L',{}).get('timeouts',0):reasons.append('long_loss')
    gain=s['G']-b['G']
    margin=max(.5,.05*b['G'],2*cal['sd'])
    return dict(ok=not reasons,violations=reasons,delta=gain,margin=margin,
                accepted=not reasons and gain>=margin,keep=gain if not reasons and gain>=margin else 0,
                new_wrong=sorted(set(s['bad'])-set(b['bad'])),fixed=sorted(set(b['bad'])-set(s['bad'])))

def supported(k,points):
    return [a for a in legal(k) if a in points]
def map_config(k,p,q):
    seq,chunk,cache=PROFILES[p]
    cap,policy=client_spec(k,q)
    return dict(seqs=seq,chunk=chunk,cache=int(cache),cap=cap,policy=policy)
def freeze_bank(tag,cal,chosen=None,replacements=None,*,alias=None,reference=(0,0),budget=None):
    plan=read(ROOT/'jobs'/(tag+'.json'))
    rows=defaultdict(dict)
    pair=defaultdict(set)
    engine=set();size=set();source={}
    for job0 in plan['jobs']:
        run=job0['run']
        if chosen is not None and run not in chosen:continue
        actual=(replacements or {}).get(run,run)
        d=ROOT/'runs'/actual
        meta,observations=recheck(d)
        assert meta['ok'] and meta['device']==cal['device']
        source[actual]=digest(read(d/'receipt.json'))
        job1=read(d/'job.json')
        assert dict(job1,run=run)==job0,(actual,run)
        engine.add(job1['engine']);size.add(job1['size'])
        for b in observations:
            kind,part,seed=b['name'].split('-')
            if part=='warm':continue
            assert part in ('search','test') and kind==b['kind']
            point=(job1['profile'],b['q'])
            assert point in legal(kind)
            pair[kind,part].add(b['batch_sha'])
            key=(kind,part)
            assert point not in rows[key]
            rows[key][point]=dict(run=actual,packet=b['name'],sha=b['batch_sha'],start_cost=read(d/'ready.json')['startup'],
                                  summary=summarise(b,cal['scenarios'][kind]['limits']))
    assert len(engine)==len(size)==1 and all(len(s)==1 for s in pair.values())
    index=read(ROOT/'packets'/plan['jobs'][0]['catalog']/'index.json')
    rates={x['kind']:x.get('rate',0) for x in index['batches'] if x['split']=='search'}
    meta=dict(tag=alias or tag,engine=next(iter(engine)),size=next(iter(size)),device=cal['device'],rates=rates,
              source=source,cal=digest(cal))
    if reference!=(0,0):meta['reference']=list(reference)
    if budget:meta['budget']=budget
    banks={}
    for k,part in sorted(rows):
        table=rows[k,part]
        points=supported(k,set(table))
        assert reference in table and set(table)==set(rows[k,'test'])==set(rows[k,'search'])
        assert len(points)==len(set(digest(map_config(k,*x)) for x in points))
        assert not pair[k,'test'] & pair[k,'search']
        shuffled=[x for x in points if x!=reference]
        rng('anonymous-action',tag,k).shuffle(shuffled)
        mapped={'B':reference,**{f'C{i+1:02d}':v for i,v in enumerate(shuffled)}}
        c=cal['scenarios'][k]
        base=table[reference]['summary']
        items={}
        for key,point in mapped.items():
            rec=table[point]
            score=gate_tuple(rec['summary'],base,k,c)
            items[key]=dict(**rec,decision=score,profile=list(point),cfg=map_config(k,*point))
        banks.setdefault(part,{})[k]=dict(limits=c['limits'],sd=c['sd'],items=items)
    for part,bank in banks.items():
        folder='sealed' if part=='test' else 'search'
        persist(ROOT/folder/((alias or tag)+'.json'),dict(meta=meta,bank=bank))
    return banks['search']

def summarize_search(bank):
    for k,c in sorted(bank.items()):
        items=c['items']
        good=[v for v in items.values() if v['decision']['ok']]
        passable=[v for v in items.values() if v['decision']['accepted']]
        print(k,len(items),len(good),len(passable),round(items['B']['summary']['G'],3),
              round(max([v['summary']['G'] for v in good],default=0),3))
if __name__=='__main__':
    for tag in sys.argv[1:]:
        cal=read(ROOT/'plans'/(tag+'-cal.json'))
        summarize_search(freeze_bank(tag,cal))
