"""Resource totals computed from real receipts, with allocation and overlap separated."""
from __future__ import annotations
from collections import defaultdict
from statistics import mean,median
from .inventory import ROOT,API_STOP,api_rows,export,gpu_rows,local,sum_api,sum_gpu,write
from .common import percentile

def elapsed(intervals):
    spent=0;last=0
    for begin,end in sorted(intervals):
        if end<begin:raise ValueError('negative duration')
        spent+=max(0,end-max(begin,last))
        last=max(last,end)
    return spent

def maximum_overlap(intervals):
    level=0;peak=0
    for t,change in sorted((when,q) for b,e in intervals if e>b for when,q in ((b,1),(e,-1))):
        level+=change;peak=max(peak,level)
    assert level==0
    return peak

def footprints(gpu,api,batches):
    found=[r for r in gpu if r['started']]
    accepted=[r for r in found if r['ok']]
    intervals=[(r['begin'],r['end']) for r in found]
    # Use two wall-clock timestamps to infer overlap. Duration is monotonic
    # and remains authoritative for API cost in seconds.
    calls=[(r['start'],r.get('wall_end',r['start']+r['seconds'])) for r in api]
    used=sum_gpu(gpu)
    assert abs(elapsed(intervals)-used['union_s'])<=.002
    a=elapsed(calls);g=elapsed(intervals);u=elapsed(intervals+calls)
    out=dict(gpu_card_seconds=used['card_seconds'],gpu_occupied_union_s=g,max_parallel_gpu=maximum_overlap(intervals),
          gpu_active_measurement_s=sum(r['wall_s'] for r in batches if r['split']!='warm'),
          gpu_warmup_s=sum(r['wall_s'] for r in batches if r['split']=='warm'),
          gpu_startup_s=sum(r['startup_s'] or 0 for r in accepted),
          gpu_service_failure_s=sum(r['runtime_s'] for r in found if not r['ok']),
          api_wait_sum_s=sum(r['seconds'] for r in api),api_wait_union_s=a,max_parallel_api=maximum_overlap(calls),
          api_clock_delta_s=max((abs((e-b)-r['seconds']) for (b,e),r in zip(calls,api)),default=0),
          shared_interval_s=g+a-u,any_active_s=u,eligible_request_totals=sum_api(api),
          latest_known_api_end=local(max((e for b,e in calls),default=None)),
          first_known_api_start=local(min((b for b,e in calls),default=None)))
    assert not calls or max(e for b,e in calls)<API_STOP+1
    assert out['gpu_startup_s']+out['gpu_warmup_s']+out['gpu_active_measurement_s']<used['card_seconds']+.2
    return out

def split_total(steps):
    parts=defaultdict(list)
    for x in steps:
        if x['group']=='agent':origin=x['path'].split('/')[2]
        elif x['group']=='live':origin=x['path'].split('/')[1]
        elif x['group']=='portfolio':origin=x['path'].split('/')[2]
        else:origin=x['group']
        parts[(x['group'],origin,x['model'],x['effort'])].append(x)
    rows=[]
    for (kind,origin,m,e),xs in sorted(parts.items()):
        good=[x for x in xs if x['valid_response']]
        statistics=sum_api(xs)
        lat=[x['seconds'] for x in good]
        o=[x['completion'] for x in good if x['completion'] is not None]
        stat=lambda nums,fn:round(fn(nums),4) if nums else None
        rows.append(dict(phase=kind,origin=origin,model=m,effort=e,**statistics,
                    mean_output=stat(o,mean),mean_s=stat(lat,mean),median_s=stat(lat,median),
                    p95_s=stat(lat,percentile)))
    return rows

def rates(gpu,bs):
    per_run=defaultdict(list)
    for b in bs:per_run[b['run']].append(b)
    data=defaultdict(list)
    for r in gpu:
        if not r['ok']:continue
        trials=[b for b in per_run[r['run']] if b['split']!='warm']
        warm=[b for b in per_run[r['run']] if b['split']=='warm']
        assert sum(t['n'] for t in trials)==r['timed'] and warm
        batch_seconds=sum(t['wall_s'] for t in trials)
        data[r['engine'],r['size'],r['group']].append(dict(seconds=r['runtime_s'],launch=r['startup_s'],
             prepare_recover=r['runtime_s']-batch_seconds,warm=sum(t['wall_s'] for t in warm),
             n=r['timed'],cost=batch_seconds,batches=len(trials),
             token_in=sum(t['in_tok'] for t in trials),token_out=sum(t['out_tok'] for t in trials),
             peak=r['peak_nvml_mib'],correct=sum(t['correct'] for t in trials)))
    res=[]
    for (engine,size,phase),rounds in sorted(data.items()):
        def seq(label):return [r[label] for r in rounds]
        def s(key):return sum(seq(key))
        res.append(dict(engine=engine,size=size,stage=phase,n=len(rounds),seconds=s('seconds'),
           min_s=min(seq('seconds')),median_s=median(seq('seconds')),max_s=max(seq('seconds')),
           peak_mib=max(seq('peak')),median_ready_s=median(seq('launch')),median_overhead_s=median(seq('prepare_recover')),
           timed=s('n'),raw_correct=s('correct'),timed_s=s('cost'),timed_batches=s('batches'),
           average_batch_s=s('cost')/s('batches'),input_tokens=s('token_in'),output_tokens=s('token_out')))
    return res

def execute(gpu=None,bs=None,api=None):
    if gpu is None:gpu,bs=gpu_rows(True)
    if api is None:api=api_rows(True)
    p=ROOT/'report'
    expense=split_total(api);service=rates(gpu,bs);stats=footprints(gpu,api,bs)
    export(p/'usage_by_block.csv',expense)
    export(p/'gpu_by_stage.csv',service)
    write(p/'accounting.json',stats)
    print('verified concurrency',stats['max_parallel_gpu'],'GPU',stats['max_parallel_api'],'API calls')
    print('overlap',round(stats['shared_interval_s'],1),'seconds, total client wait',round(stats['api_wait_union_s'],1))
    return stats

if __name__=='__main__':execute()
