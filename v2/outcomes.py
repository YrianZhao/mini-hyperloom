"""Describe where retained gains were lost and the joint token/outcome counts.
Use only complete, already verified adaptive episodes and never alter a proposal.
"""
from collections import Counter
from itertools import combinations,product
from statistics import mean
from contrasts import grouped,project
from mh2.measure import export
from mh2.zhipu import MODELS,LEVELS
from decisions import MAIN as TASKS
from blocks import MAIN
from expansion import CAPPED

OUTCOMES=('unavailable','not_sampled','invalid_submit','stayed','constraints','threshold','passed')
USAGE=('total','completion','reasoning','est_credits')
BUCKETS=('more','equal','less')
RESULTS=('win','tie','loss')

def outcome(r):
    assert 0<=r['kept']<=r['best_seen']<=r['oracle']
    assert (r['kept']>0)==r['accepted']
    assert 0<=r['auto_kept']<=r['best_seen']
    if not r['oracle']:return 'unavailable'
    if not r['best_seen']:return 'not_sampled'
    if not r['valid_submit']:
        assert r['id']=='B'
        return 'invalid_submit'
    if r['id']=='B':return 'stayed'
    if not r['heldout_ok']:return 'constraints'
    return 'passed' if r['accepted'] else 'threshold'

def explain(r):
    state=outcome(r)
    assert (state=='passed')==r['accepted']
    fields=('band','tag','task','method','effort','oracle','best_seen','accepted','kept','auto_kept',
            'valid_submit','id','search_feasible','heldout_ok','reasons','invalid','truncated','usage_missing')
    return dict(**{k:r[k] for k in fields+USAGE},outcome=state,
                rescued=r['auto_kept']>0 and not r['accepted'],
                lost=r['auto_kept']==0 and r['accepted'])

def usage_pair(a,b):
    assert all(a[k]==b[k] for k in ('band','tag','task','oracle'))
    reported=not (a['usage_missing'] or b['usage_missing'])
    d=a['kept']-b['kept']
    diff={key+'_diff':a[key]-b[key] if reported else None for key in USAGE}
    tokens=diff['total_diff']
    who='unknown' if not reported else 'more' if tokens>0 else 'less' if tokens<0 else 'equal'
    return dict(tag=a['tag'],task=a['task'],opportunity=a['oracle']>0,
             reported=reported,total_comparison=who,result='win' if d>0 else 'loss' if d<0 else 'tie',
             effect=d,**diff)

def summarize_usage(rows):
    counts=Counter((x['total_comparison'],x['result']) for x in rows)
    good=[x for x in rows if x['reported']]
    missing=len(rows)-len(good)
    joint={bucket+'_'+s:counts[bucket,s] for bucket,s in product(BUCKETS,RESULTS)}
    assert sum(joint.values())+missing==len(rows)
    deltas={key+'_diff':sum(x[key+'_diff'] for x in good) if good else None for key in USAGE}
    return dict(n=len(rows),reported=len(good),missing=missing,mean_gap_all=mean(x['effect'] for x in rows),
            mean_gap_reported=mean(x['effect'] for x in good) if good else None,**deltas,**joint)

def analyze(trials,out,strict=True):
    ix=project(trials)
    states=[];groups=[];pairs=[];summaries=[]
    by_model=[(a,l,b,l) for b,a in combinations(MODELS,2) for l in LEVELS]
    by_effort=[(m,l,m,h) for m in MODELS for h,l in combinations(LEVELS,2)]
    for label,tags in [('primary',MAIN),('cap',CAPPED)]:
        for tag,task,m,l in product(tags,TASKS,MODELS,LEVELS):
            r=ix.get((tag,task,m,l,'adaptive'))
            if strict:assert r is not None
            if not r:continue
            assert r['band']==label
            states.append(explain(r))
        for m,l,n,h in by_model+by_effort:
            fields=dict(band=label,family='effort' if m==n else 'model',a=m,level_a=l,b=n,level_b=h)
            group=[]
            for tag,task in product(tags,TASKS):
                a=ix.get((tag,task,m,l,'adaptive'))
                b=ix.get((tag,task,n,h,'adaptive'))
                if not (a and b):continue
                group.append(dict(**fields,**usage_pair(a,b)))
            if len(group)!=16:continue
            pairs+=group
            summaries.append(dict(**fields,**summarize_usage(group)))
    for keys,g in grouped(states,['band','method','effort']):
        if len(g)!=16:continue
        counts=Counter(r['outcome'] for r in g)
        s=lambda k:sum(r[k] for r in g)
        assert counts['passed']+s('rescued')-s('lost')==sum(r['auto_kept']>0 for r in g)
        groups.append(dict(**keys,n=len(g),**{k:counts[k] for k in OUTCOMES},
            rescued=s('rescued'),lost=s('lost'),all_invalid_actions=s('invalid'),
            all_invalid_submits=sum(not r['valid_submit'] for r in g),all_truncations=s('truncated')))
    if strict:
        assert len(states)==288 and len(groups)==18
        assert len(pairs)==576 and len(summaries)==36
    for name,rs in (('outcomes',states),('outcome_summary',groups),('token_pairs',pairs),('token_summary',summaries)):
        if rs:export(out/(name+'.csv'),rs)
    return groups,summaries
