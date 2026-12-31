"""Separate planned costs from verified occupancy and missing-receipt scenarios."""
from __future__ import annotations
from collections import Counter
from statistics import mean,median
from .common import read,percentile,write,FAMILIES
from .measure import ROOT,export

def matrix(m):
    assert m in (2,3,9)
    cold=798+72*(m-2);batches=4872+72*(m-2);requests=1527*m
    meta=dict(conditions=m,cold_starts=cold,batches=batches,API_calls=requests)
    for name,overhead,per_batch,api,tokens in [('low',75,12,10,4000),('high',140,45,40,10000)]:
        cost=(cold*overhead+batches*per_batch)*1.15/3600
        meta[name]=dict(card_hours=round(cost,4),tokens=round(requests*tokens*1.15),
                        serial_h=round(cost+(cold*20+requests*api)*1.15/3600,4))
    return meta

def projection(gpu,batches):
    # Only use matched vLLM pilot instances. No score or hidden answer is read.
    starts=[r for r in gpu if r['ok'] and r['group']=='bank' and r['run'].startswith(('p4a-','p4b-'))]
    ids={r['run'] for r in starts}
    observed=[b for b in batches if b['split']!='warm' and b['run'] in ids]
    extras=[r['runtime_s']-sum(b['wall_s'] for b in observed if b['run']==r['run']) for r in starts]
    assert all(t>0 for t in extras)
    rows=[];pending=[];verified={r['run']:r for r in gpu}
    for group in ('p4a','p4b'):
        jobs=read(ROOT/'jobs'/(group+'.json'))['jobs']
        for j in jobs:
            rid=j['run'];known=verified.get(rid)
            kinds=Counter(b['name'].split('-')[0] for b in j['batches'] if '-warm-' not in b['name'])
            item=dict(chain=group,run=rid,receipt=bool(known),launched=known['started'] if known else None,
                  clean=known['clean'] if known else None,actual_seconds=known['runtime_s'] if known else None,
                  durations_conditional_on_execution=not known,nominal_limit_s=j['timeout'],n=sum(kinds.values()),kinds=dict(kinds))
            if not known:
                for label,stat in [('median',median),('mean',mean),('p95',percentile)]:
                    estimate=stat(extras)+sum(n*stat([x['wall_s'] for x in observed if x['kind']==k]) for k,n in sorted(kinds.items()))
                    item[label+'_s']=estimate
                pending.append(item)
            rows.append(item)
    assert len(rows)==len({x['run'] for x in rows})==56
    export(ROOT/'report/pilot_receipts.csv',rows)
    return dict(sources=len(starts),observed_batches=len(observed),missing=len(pending),
             parameters='conditional scenarios only, not proof a service started or was released',
             overhead_s=dict(median=median(extras),p95=percentile(extras)),
             batch_s=dict(median=median(x['wall_s'] for x in observed),p95=percentile([x['wall_s'] for x in observed])),
             if_all_missing_ran_hours={k:round(sum(x[k+'_s'] for x in pending)/3600,6) for k in ('median','mean','p95','nominal_limit')})
def estimate(gpu,batches):
    obj=dict(plan=[matrix(m) for m in (2,3,9)],pilot=projection(gpu,batches))
    write(ROOT/'report/budget_projection.json',obj)
    print('planned matrix and conditional occupancy',obj['pilot']['missing'],'pilot slots without receipt')
    return obj
