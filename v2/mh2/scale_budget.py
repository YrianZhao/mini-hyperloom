"""Estimate occupied time from the same engine's small and large probes. Never starts jobs."""
from __future__ import annotations
import math
from .common import read
from .host_audit import get,result,resolve
from .host_design import BASE,prefix
from .measure import export
from .scale_cpu import plan,checked_probe

def allowance(times,timeout=890):
    # Startup forecasts exclude admission. Protect the final worker's individual cutoff too.
    assert times and all(math.isfinite(v) and v>0 for v in times)
    nominal=len(times)*(timeout+100)+100
    adjusted=math.ceil(1.2*sum(times)+30*len(times)+120)
    before_last=math.ceil(1.2*sum(times[:-1])+30*(len(times)-1)+(timeout+100)+120)
    return dict(workers=len(times),timeout=timeout,total_s=sum(times),largest_s=max(times),
                nominal_s=nominal,variable_s=adjusted,last_check_s=before_last,
                recommended_s=min(nominal,max(adjusted,before_last)),one_fits=max(times)<=timeout)

def forecast(e):
    probe_name=prefix(e)+('probe2' if e=='v' else 'probe1')
    small,_=result(probe_name)
    large=checked_probe(e)
    assert small['correct']==small['n']==3 and small['size']=='17'
    ratio=large['wall']/small['wall']
    items,jobs=plan(e)
    rows=[]
    for item,j in zip(items['items'],jobs,strict=True):
        entry,_=get(item['source'])
        assert entry['elapsed']>entry['startup']>0 and j['tag']==item['target']
        pred=large['startup']+(entry['elapsed']-entry['startup'])*ratio
        rows.append(dict(**item,engine=e,small_probe_wall=small['wall'],large_probe_wall=large['wall'],
                    ratio=ratio,small_elapsed=entry['elapsed'],small_startup=entry['startup'],
                    large_startup=large['startup'],prediction_s=pred))
    assert len({j['timeout'] for j in jobs})==1
    return rows,allowance([r['prediction_s'] for r in rows],jobs[0]['timeout'])

def export_known(e):
    rows,summary=forecast(e)
    for r in rows:
        tag=resolve(r['target'])
        f=BASE/'host'/tag/'receipt.json'
        if not f.exists():continue
        rec=read(f)
        r.update(received=tag,launched='begin' in rec,ok=rec['ok'])
        if 'begin' in rec:r.update(large_elapsed=rec['end']-rec['begin'])
    export(BASE/'report'/f'scale_{e}_forecast.csv',rows)
    export(BASE/'report'/f'scale_{e}_allowance.csv',[summary])
    return summary
if __name__=='__main__':
    import sys
    from .common import GPU_STOP,stamp
    e=sys.argv[1]
    assert e in ('v','s')
    rows,est=forecast(e)
    print('forecast',*[round(r['prediction_s'],1) for r in rows])
    left=math.floor(GPU_STOP-stamp())
    print(est,'remaining_s',left,'fits',est['one_fits'] and left>est['recommended_s'])
