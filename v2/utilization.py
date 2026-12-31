"""Offline GPU occupancy decomposition. No NVML access or new workload."""
from collections import defaultdict
from statistics import mean,median
from pathlib import Path
from mh2.common import read,digest,write
from mh2.measure import ROOT,lines,export
from mh2.inventory import local
from mh2.accounting import elapsed,maximum_overlap

def overlap(start,end,left,right):
    return max(0.,min(end,right)-max(start,left))

def decompose(gpu,batches,api,out):
    measured=defaultdict(list)
    for b in batches:measured[b['run']].append(b)
    items=[];intervals=defaultdict(list);admissions=defaultdict(list)
    for r in gpu:
        n=r['run']
        path=ROOT/'runs'/n
        c=read(path/'cleanup.json')
        if not r['started']:continue
        a,b=r['begin'],r['end']
        intervals[r['slot']].append((a,b))
        samples=lines(path/'samples.jsonl')
        measured_s=warm_s=0
        for z in measured[n]:
            if z['split']=='warm':warm_s+=z['wall_s']
            else:measured_s+=z['wall_s']
        start_s=r['startup_s'] or 0
        ready=a-c['entered']
        admissions[r['slot']].append((c['entered'],a))
        # Monitor samples stop when the client exits. We do not impute missing time.
        util_seconds=coverage=0
        for i,j in zip(samples,samples[1:]):
            step=j['time']-i['time']
            assert step>=0 and 0<=i['util']<=100
            if step>2:continue
            coverage+=step
            util_seconds+=step*i['util']/100
        assert coverage<=b-a+0.1 and 0<=util_seconds<=coverage+.01
        remainder=b-a-start_s-warm_s-measured_s
        assert remainder>=-.05
        items.append(dict(run=n,slot=r['slot'],group=r['group'],engine=r['engine'],size=r['size'],
            ok=r['ok'],included=r['valid'],start=local(a),freed=local(b),
            prelaunch_s=ready,card_s=b-a,load_s=start_s,warm_s=warm_s,timed_s=measured_s,
            balance_s=remainder,exit_s=b-c['ended'] if c.get('ended') else None,
            samples=len(samples),observed_s=coverage,util_integral_s=util_seconds,
            mean_util_pct=100*util_seconds/coverage if coverage else None,peak_temp=r['peak_temp'],
            active_monitor_mib=max((z['used'] for z in samples),default=None)))
    export(out/'service_time.csv',items)
    span=[i for vs in intervals.values() for i in vs]
    start=min(a for a,b in span);end=max(b for a,b in span)
    concurrent=[(r['start'],r['wall_end']) for r in api]
    lanes=[]
    for key in sorted(intervals):
        used=intervals[key]
        ts=min(i[0] for i in used);te=max(i[1] for i in used)
        occupied=elapsed(used)
        checks=elapsed(admissions[key])
        checked_in=sum(overlap(l,r,ts,te) for l,r in admissions[key])
        q=[r for r in items if r['slot']==key]
        assert abs(sum(r['card_s'] for r in q)-occupied)<.002
        assert checked_in+occupied<=te-ts+.1
        d={k:sum(r[k] for r in q) for k in ('load_s','warm_s','timed_s','balance_s','observed_s','util_integral_s')}
        lanes.append(dict(slot=key,first=local(ts),last=local(te),starts=len(used),card_hours=occupied/3600,
               span_s=te-ts,window_share=occupied/(te-ts),occupied_s=occupied,check_all_s=checks,
               check_inside_s=checked_in,gaps_inside_s=te-ts-occupied-checked_in,**d,
               peak_temp=max((r['peak_temp'] for r in q if r['peak_temp']),default=None),
               weighted_util=100*d['util_integral_s']/d['observed_s'] if d['observed_s'] else None))
    export(out/'slots.csv',lanes)
    all_starts=[start]+[l for l,r in concurrent];all_end=[end]+[r for l,r in concurrent]
    buckets=[]
    for i in range(int(min(all_starts)//900),int(max(all_end)//900)+1):
        left=i*900;right=left+900
        amounts={k:sum(overlap(l,r,left,right) for l,r in ys) for k,ys in sorted(intervals.items())}
        assert max(amounts.values())<=900.00001
        buckets.append(dict(start=local(left),end=local(right),card_s=sum(amounts.values()),
          avg_cards=sum(amounts.values())/900,api_calls=sum(left<=l<right for l,r in concurrent),
          api_wait_s=sum(overlap(l,r,left,right) for l,r in concurrent),**amounts))
    export(out/'quarter_hours.csv',buckets)
    result={k:sum(r[k] for r in items) for k in ('prelaunch_s','card_s','load_s','warm_s',
                              'timed_s','balance_s','observed_s','util_integral_s')}
    result.update(services=len(items),first=local(start),last=local(end),span_s=end-start,union_s=elapsed(span),
                  concurrent_peak=maximum_overlap(span),avg_cards=result['card_s']/(end-start),
                  observed_util_pct=100*result['util_integral_s']/result['observed_s'],
                  valid_timed_s=sum(r['timed_s'] for r in items if r['included']),
                  peak_temp=max(r['peak_temp'] for r in items if r['peak_temp'] is not None))
    assert abs(sum(r['card_s'] for r in buckets)-result['card_s'])<.005
    assert sum(r['api_calls'] for r in buckets)==len(api)
    write(out/'occupancy.json',result)
    return result
