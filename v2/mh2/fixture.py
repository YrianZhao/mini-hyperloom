"""Synthetic calibration fixture, never included in performance rankings."""
from .episode import Episode, get_components
from .bank import legal,map_config
from .common import digest

def fake_bank(seed=0):
    result={'meta':dict(tag='synthetic'+str(seed),size='8',engine='v',rates={'scatter':20,'steady':20,'burst':20}), 'bank':{}}
    for k in ('id','skew','shared','distinct','scatter','steady','burst'):
        items={}
        for i,(p,q) in enumerate(legal(k)):
            cfg=map_config(k,p,q)
            base=25 if k=='id' else 12
            rate=base+(2 if cfg['cache'] and k in ('shared','scatter') else 0)+min(cfg['cap'],16)/8+(seed+i)%4
            t=900 if i%7==5 else 470+(i%3)*15
            n=80
            good=n if i%7!=3 else 72
            timely=min(n,good) if t<550 else 60
            summary=dict(n=n,correct=good,timely=timely,wall_s=n/rate,G=rate*timely/n,p95=t,
                    groups={'S':dict(p95=t,n=n,timeouts=0,correct=good)},truncated=0,errors=0,bad=list(range(n-good)),
                    ttft_p95=310,queue_p95=50,hit_ratio=.71 if cfg['cache'] and k in ('shared','scatter') else 0.,
                    out_tok=n*8,preempts=0)
            items[f'p{p}q{q}']=dict(profile=[p,q],cfg=cfg,summary=summary,run='fake')
        result['bank'][k]=dict(items=items,limits={'S':550},sd=.1)
    return result
def fake_call(stage,**kwargs):
    from .episode import pack
    return dict(finish='tool_calls',tools=[{'id':'mock-id','type':'function',
                         'function':dict(name=stage,arguments=pack(kwargs))}])
