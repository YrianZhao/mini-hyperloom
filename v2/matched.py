"""Descriptive comparisons for predeclared, paired physical runs and fixed decisions.

No network, no agents. The original and crossover IDs use distinct shuffles:
join on deployment coordinates, never on the displayed short code.
"""
from collections import defaultdict
from statistics import median,mean
from pathlib import Path
from functools import lru_cache
from mh2.measure import ROOT,export
from mh2.common import read,FAMILIES
from mh2.episode import Episode
from mh2.bank import legal
from blocks import MAIN,BLOCKS,PILOT,SMALL,CROSS,REPLICATE

CARD_PAIRS=(('v8a','s8ax'),('v8ax','s8a'),('v8b','s8bx'),('v8bx','s8b'),('v17a','s17a'))
METRICS=('correct_rps','p95','ttft_p95')
@lru_cache(None)
def bank(label,part='sealed'):
    assert label in BLOCKS+PILOT and part in ('search','sealed')
    z=read(ROOT/part/(label+'.json'))
    assert z['meta']['tag']==label
    return z

def points(data,kind):
    values=list(data['bank'][kind]['items'].values())
    found={tuple(r['profile']):r for r in values}
    assert len(values)==len(found) and set(found)==set(legal(kind))
    return found

def percent(s,v):
    return None if v is None or v==0 or s is None else 100*(s/v-1)

@lru_cache(None)
def started(run):
    c=read(ROOT/'runs'/run/'cleanup.json')
    assert c['ok'] and c['release']['clean']
    return c['start'],c['freed']

def comparison(vtag,stag):
    """1 row per device, workload, split and deployment. Shape 2 x (6 x 25 + 4)."""
    assert (vtag,stag) in CARD_PAIRS
    order='sv' if vtag.endswith('x') else 'vs'
    pair=vtag if order=='vs' else stag
    rows=[]
    for split in ('search','sealed'):
        v=bank(vtag,split);s=bank(stag,split)
        vm,sm=v['meta'],s['meta']
        assert vm['device']==sm['device'] and vm['size']==sm['size'] and vm['rates']==sm['rates']
        assert (vm['engine'],sm['engine'])==('v','s')
        vtime=[started(r) for r in vm['source']]
        stime=[started(r) for r in sm['source']]
        assert max(t[1] for t in (vtime if order=='vs' else stime))<min(t[0] for t in (stime if order=='vs' else vtime))
        for k in FAMILIES:
            vi,si=points(v,k),points(s,k)
            for p,q in sorted(vi):
                a,b=vi[p,q],si[p,q]
                assert a['cfg']==b['cfg'] and a['sha']==b['sha'] and a['packet']==b['packet']
                dr=dict(size=vm['size'],slot=pair,order=order,device=vm['device'],kind=k,p=p,q=q,
                        split=split,packet=a['packet'],batch_sha=a['sha'],v_run=a['run'],s_run=b['run'],**a['cfg'])
                x,y=a['summary'],b['summary']
                assert x['n']==y['n'] and x['in_tok']==y['in_tok']
                dr['n']=x['n']
                for metric in METRICS+('correct','truncated','errors','in_tok','out_tok','queue_p95','wall_s','groups'):
                    dr['v_'+metric]=x[metric];dr['s_'+metric]=y[metric]
                    if metric in METRICS:dr['pct_'+metric]=percent(y[metric],x[metric])
                rows.append(dr)
    assert len(rows)==308
    return rows

def aggregate(rows,group,metrics=METRICS):
    cases=defaultdict(list)
    for row in rows:cases[tuple(row[k] for k in group)].append(row)
    items=[]
    for key,records in sorted(cases.items()):
        n=sum(r['n'] for r in records)
        g=dict(zip(group,key))
        g.update(pairs=len(records),devices=len({r['device'] for r in records}),n_per_engine=n,
                 inputs=len({r['batch_sha'] for r in records}))
        for name in metrics:
            numbers=[r['pct_'+name] for r in records if r['pct_'+name] is not None]
            assert numbers
            g[name+'_med_pct']=median(numbers)
            g[name+'_min_pct']=min(numbers)
            g[name+'_max_pct']=max(numbers)
            g[name+'_higher']=sum(v>0 for v in numbers)
            g[name+'_pairs']=len(numbers)
        for engine in ('v','s'):
            for name in ('correct','truncated','errors'):
                g[engine+'_'+name]=sum(r[engine+'_'+name] for r in records)
            g[engine+'_pooled_rps']=g[engine+'_correct']/sum(r[engine+'_wall_s'] for r in records)
        items.append(g)
    return items

def physical(out,pairs=CARD_PAIRS):
    rows=[r for a,b in pairs for r in comparison(a,b)]
    assert len({r['device'] for r in rows})==len(pairs)
    b0=[r for r in rows if r['p']==r['q']==0]
    assert len(b0)==14*len(pairs)
    export(out/'matched_all.csv',rows)
    export(out/'matched_base.csv',b0)
    for label,chosen,key in [
        ('by_kind',b0,('size','kind','split')),
        ('order',b0,('size','order','split')),
        ('by_slot',b0,('size','slot','split')),
        ('base',b0,('size','split')),
        ('grid',rows,('size','kind','split')),
        ('grid_by_order',rows,('size','split','order'))]:
        export(out/('engine_'+label+'.csv'),aggregate(chosen,key))
    return b0,rows

@lru_cache(None)
def held(tag,task):return Episode(bank(tag),task)

def fixed_choice(r,new,transition='cross_card'):
    ep=held(r['tag'],r['task']);other=held(new,r['task'])
    if transition=='cross_card':
        assert ep.tag in MAIN and new==ep.tag+'x' and ep.meta['device']!=other.meta['device']
    elif transition=='new_seed':
        assert ep.tag in MAIN and new==ep.engine+'8c'
    else:raise ValueError('unregistered transition')
    assert ep.engine==other.engine and ep.meta['size']==other.meta['size']
    assert ep.ids['B']==other.ids['B']
    actual=ep.ids[r['id']]
    mapping={p:code for code,p in other.ids.items()}
    assert set(mapping)==set(ep.ids.values()) and len(mapping)==len(ep.ids)
    cid=mapping[actual]
    assert ep.config[r['id']]==other.config[cid]==r['selected_configuration']
    for k,x in ep.rows[r['id']].items():
        same=x['sha']==other.rows[cid][k]['sha']
        assert same==(transition=='cross_card')
    original=ep.score[r['id']];second=other.score[cid]
    assert original['keep']==r['kept'] and original['accepted']==r['accepted']
    ref=next(i for i,v in ep.ids.items() if v==(0,0))
    ref2=mapping[(0,0)]
    assert ep.config[ref]==other.config[ref2]
    assert ep.score[ref]['keep']==r['p0_keep']
    fields='tag engine task mode method effort accepted kept best_seen auto_kept valid_submit oracle id'.split()
    return dict(**{k:r[k] for k in fields},target=new,transition=transition,
                same_device=ep.meta['device']==other.meta['device'],target_code=cid,p=actual[0],q=actual[1],
                cfg=other.config[cid],confirmed=bool(original['accepted'] and second['accepted']),
                repeated_accepted=second['accepted'],repeated_kept=second['keep'],
                p0_original=ep.score[ref]['keep'],p0_repeat=other.score[ref2]['keep'],
                repeated_ok=second['ok'],repeated_delta=second['delta'],repeated_reasons=second['violations'],
                repeated_oracle=max(v['keep'] for v in other.score.values()),
                original_runs=[x['run'] for x in ep.rows[r['id']].values()],
                target_runs=[x['run'] for x in other.rows[cid].values()])

def transfer(trials,out,available=BLOCKS):
    matches=[]
    for r in trials:
        if r['tag'] not in MAIN:continue
        for mode,tgt in [('cross_card',r['tag']+'x'),('new_seed',r['engine']+'8c')]:
            if tgt in available:matches.append(fixed_choice(r,tgt,mode))
    export(out/'fixed_choice.csv',matches)
    return matches
