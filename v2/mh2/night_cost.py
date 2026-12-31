"""Count verified work, elapsed spans and the amount that can overlap separately."""
from __future__ import annotations
from collections import defaultdict
from statistics import mean,median
from .accounting import elapsed,maximum_overlap
from .common import read,write,percentile
from .measure import ROOT,export
from .inventory import local,sum_api,api_groups
from .common import API_STOP

def section(tag,j):
    if j['kind']=='probe':return 'probe'
    if j.get('size')=='8':return 'scale'
    if 'again-' in tag:return 'transfer_supplement'
    if 'repeat-' in tag:return 'stability_repeat'
    if 'terminal-' in tag:return 'terminal_supplement'
    if j.get('catalog')=='fresh17':return 'matched_manuals'
    if j.get('catalog')=='stress17':return 'stress'
    if j.get('split')=='cal':return 'calibration'
    return 'priority'

def counters():
    records=[]
    for p in sorted((ROOT/'host').glob('*/hash.json')):
        f=p.parent
        r=read(f/'receipt.json')
        j=read(f/'job.json')
        a=r['entered'];b=r.get('begin');c=r['end'];d=(r.get('after') or {}).get('t',c)
        assert a<=c<=d+.01
        if b is not None:assert a<=b<c
        records.append(dict(tag=f.name,engine=j.get('worker','s'),size=j.get('size','17'),stage=section(f.name,j),
            admitted=a,begin=b,end=c,rechecked=d,verified=int(r['ok']),started=int(b is not None),
            cpu_affinity=len(r.get('cpus',[])),worker_s=c-b if b is not None else 0.,
            preflight_s=(b if b is not None else c)-a,cleanup_s=d-c,total_s=d-a))
    return records

def aggregate(records):
    groups=defaultdict(list)
    for r in records:groups[r['stage'],r['engine'],r['size']].append(r)
    by_phase=[]
    for (stage,e,size),rows in sorted(groups.items()):
        used=[x for x in rows if x['started']]
        duration=[r['total_s'] for r in used if r['verified']]
        by_phase.append(dict(engine=e,size=size,stage=stage,receipts=len(rows),starts=len(used),
                verified=sum(r['verified'] for r in rows),
                **{k:sum(r[k] for r in rows) for k in ('worker_s','preflight_s','cleanup_s','total_s')},
                median_s=median(duration) if duration else None,p95_s=percentile(duration)))
    return by_phase

def audit(gpu,api):
    rows=counters()
    result=ROOT/'report'
    export(result/'host_time.csv',rows)
    export(result/'host_by_stage.csv',aggregate(rows))
    workers=[(r['begin'],r['end']) for r in rows if r['started']]
    presences=[(r['admitted'],r['rechecked']) for r in rows]
    calls=[(r['start'],r['start']+r['seconds']) for r in api]
    cards=[(r['begin'],r['end']) for r in gpu if r['started']]
    instruments=workers+calls+cards
    assert maximum_overlap(workers)<=1
    assert all(v['cpu_affinity']==3 for v in rows if v['started'])
    begin=min(b for b,_ in instruments);end=max(e for _,e in instruments)
    assert elapsed(instruments)<=end-begin+.001
    live=[x for x in api if x['group'] in ('cpu_live','cpu_stress')]
    assert max(e for _,e in calls)<API_STOP
    rows_api=[]
    initial=[x for x in api if x['group']!='terminal']
    final=[x for x in api if x['group']=='terminal']
    for subset,group in [('all',api),('initial',initial),('terminal',final),('cpu_decisions',live)]:
        summary=api_groups(group,['model'])
        assert sum(a['success'] for a in summary)==sum_api(group)['success']
        assert sum(a['total'] for a in summary)==sum_api(group)['total']
        rows_api.extend(dict(scope=subset,**a) for a in summary)
    export(result/'api_by_model.csv',rows_api)
    export(result/'api_by_effort.csv',api_groups(api,['effort','model']))
    info=dict(begin=local(begin),end=local(end),measured_span_s=end-begin,
              time_with_any_active_service_or_request_s=elapsed(instruments),
              gpu_card_s=sum(e-b for b,e in cards),gpu_union_s=elapsed(cards),
              cpu_worker_s=elapsed(workers),cpu_including_guards_s=elapsed(presences),
              cpu_affinity_hours=sum(v['worker_s']*v['cpu_affinity'] for v in rows)/3600,
              api_s=sum(e-b for b,e in calls),api_union_s=elapsed(calls),
              api_intersecting_cpu_workers_s=elapsed(calls)+elapsed(workers)-elapsed(calls+workers),
              api_intersecting_gpu_workers_s=elapsed(calls)+elapsed(cards)-elapsed(calls+cards),
              actual_api=sum_api(api),cpu_decision_api=sum_api(live),initial_api=sum_api(initial),terminal_api=sum_api(final),
              scope='returned receipts only, affinity is not measured CPU time, excludes preparation and missing receipts')
    write(result/'measured_time.json',info)
    return info
