"""Score serial cache decisions after freezing; no API/SSH/ML frameworks."""
from __future__ import annotations
import itertools,math
from statistics import mean
from collections import defaultdict
from .cache_agent import *
from .cache_cpu import ordering,SEEDS
from .cache_reference import validate
from .measure import export
from .replay_report import totals
from .arc_audit import usage

def proxy(waves,code,cap):
    # Whole-document LRU. Does not use engine outputs.
    arrivals=''.join(waves)
    cache=[];hits=0
    for i in ordering(code):
        obj=arrivals[i]
        if obj in cache:cache.remove(obj);hits+=1
        cache.append(obj)
        if len(cache)>cap//1536:cache.pop(0)
    return hits
def random_best(gains,tries=4):
    """Exact expectation with baseline included, uniform distinct legal queries."""
    values=sorted(gains)
    d=math.comb(len(values),tries)
    assert sum(math.comb(i,tries-1) for i in range(tries-1,len(values)))==d
    return sum(max(0,values[i])*math.comb(i,tries-1) for i in range(tries-1,len(values)))/d
def baseline(t,c):
    f=lambda a:sum(c['hits'][a])
    a=f('0000')
    best=min(LEGAL,key=lambda k:order_rank(c,k))
    keep=f(best)-a
    pool=LEGAL[1:]
    approx=sorted(pool,key=lambda x:(-proxy(c['waves'],x,c['capacity']),expense(x),x))[:4]
    chosen=min(approx+['0000'],key=lambda k:order_rank(c,k))
    return dict(tag=t,engine=c['engine'],seed=c['seed'],capacity=c['capacity'],waves=c['waves'],
             fifo=a,oracle=f(best),best_code=best,opportunity=keep,n_above=sum(f(p)>a for p in pool),
             n_max=sum(f(p)==f(best) for p in LEGAL),proxy_list=approx,proxy_code=chosen,proxy_gain=f(chosen)-a,
             random_gain=random_best([f(p)-a for p in pool]))
def check_delay(cases):
    counts={}
    proof={}
    for t in sorted(cases):
        counts[t]={}
        for m in MODELS:
            j=t,m,'high','adaptive'
            path=logpath(*j)
            raw=load(path)
            h,bad=recover(cases[t],j,raw)
            end=seal(cases[t],raw,h)
            assert end==read(path.with_suffix('.frozen.json'))
            counts[t][m]=len(end['choices'])
            proof[path.name+'-'+t]=digest(raw)
    return dict(counts=counts,proof=digest(proof),complete_blocks=sum(min(row.values())>0 for row in counts.values()))

def episodes(cases,plans,strict):
    ep=[];steps=[]
    pool=jobs(cases)
    if (ROOT/'plans'/'cacheguided.json').exists():
        assert read(ROOT/'plans'/'cacheguided.json')==guided_manifest()
        pool+=guided_jobs(cases)
    skip=False
    note=ROOT/'plans'/'no-delay.json'
    if note.exists():
        assert read(note)==check_delay(cases) and read(note)['complete_blocks']==0
        skip=True
    for job in pool:
        if skip and job[-1]=='delayed':continue
        t,m,l,mode=job;path=logpath(*job)
        log=load(path);c=cases[t];p=plans[t]
        history,bad=recover(c,job,log)
        if len(history)!=STEPS or not path.with_suffix('.frozen.json').exists():
            if strict:raise ValueError('incomplete cache session '+str(path))
            continue
        end=seal(c,log,history)
        assert end==read(path.with_suffix('.frozen.json'))
        meta=dict(tag=t,engine=p['engine'],seed=p['seed'],capacity=p['capacity'],model=m,effort=l,mode=mode)
        value=lambda u:sum(c['hits'][u])
        first=value(end['first'])-p['fifo'];gain=value(end['last'])-p['fifo']
        assert 0<=first<=gain<=p['opportunity']
        ep.append(dict(**meta,offered=end['choices'],legal=len(end['choices']),first=end['first'],last=end['last'],
                first_gain=first,gain=gain,improved=int(gain>0),fifo=p['fifo'],oracle=p['oracle'],
                max_hits=int(gain==p['opportunity']),exact=int(end['last']==p['best_code']),
                fraction=gain/p['opportunity'] if p['opportunity'] else None,
                random_gap=gain-p['random_gain'],proxy_gap=gain-p['proxy_gain'],
                **totals(log)))
        for i,(r,a) in enumerate(history,1):
            k=a['code']
            steps.append(dict(**meta,step=i,**a,cost=expense(k) if k else None,measured=value(k) if k else None,
                       retained_gain=value(select(c,history[:i]))-p['fifo'],finish=r['finish'],**usage(r)))
    return ep,steps

def aggregate(ep):
    groups=defaultdict(list)
    for row in ep:
        for e in (row['engine'],'both'):
            groups[e,row['model'],row['effort'],row['mode']].append(row)
    out=[]
    for (e,m,l,mode),rr in sorted(groups.items()):
        values=lambda key:[r[key] for r in rr if r[key] is not None]
        out.append(dict(engine=e,model=m,effort=l,mode=mode,n=len(rr),seeds=len(set(values('seed'))),
                legal=sum(values('legal')),gain_from_first=mean(values('first_gain')),avg_gain=mean(values('gain')),
                avg_frac=mean(values('fraction')) if values('fraction') else None,
                avg_vs_random=mean(values('random_gap')),avg_vs_proxy=mean(values('proxy_gap')),
                **{k:sum(values(k)) for k in ('max_hits','exact','improved','calls','truncated','total','prompt',
                                      'completion','reasoning','seconds','est_credits')}))
    return out
def comparisons(ep):
    pairs=[]
    base={m:(m,'high','adaptive') for m in MODELS}
    for a,b in itertools.combinations(MODELS,2):pairs.append((base[b],base[a]))
    for a,b in itertools.combinations(MODELS,2):pairs.append(((b,'high','guided'),(a,'high','guided')))
    for m in MODELS:
        pairs.extend([(base[m],(m,'low','adaptive')),((m,'max','adaptive'),base[m]),
                      (base[m],(m,'high','delayed')),((m,'high','guided'),base[m])])
    cells=defaultdict(dict)
    for x in ep:cells[x['model'],x['effort'],x['mode']][x['tag']]=x
    out=[]
    for a,b in pairs:
        tags=sorted(cells[a].keys()&cells[b].keys())
        diffs=defaultdict(list)
        for tag in tags:
            v=cells[a][tag];w=cells[b][tag]
            diffs[v['seed']].append(v['gain']-w['gain'])
        if not diffs:continue
        means={k:mean(d) for k,d in diffs.items() if len(d)==4}
        out.append(dict(left='/'.join(a),right='/'.join(b),n=len(tags),complete_seeds=len(means),
             avg_gain_delta=mean(means.values()) if means else None,
             legal_delta=mean(cells[a][t]['legal']-cells[b][t]['legal'] for t in tags),
             paired_cost_delta=mean(cells[a][t]['est_credits']-cells[b][t]['est_credits'] for t in tags),
             win=sum(x>0 for x in means.values()),tie=sum(x==0 for x in means.values()),
             loss=sum(x<0 for x in means.values()),seed_mean_delta=means))
    return out

def audit(strict=True):
    validate()
    assert json.loads(encoded(manifest()))==read(ROOT/'plans'/'cacheagent.json')
    cases=data()
    plans={t:baseline(t,c) for t,c in cases.items()}
    ep,steps=episodes(cases,plans,strict)
    metrics=aggregate(ep)
    tables=[('baselines',list(plans.values())),('episodes',ep),('steps',steps),('aggregate',metrics),('pairs',comparisons(ep))]
    for title,rows in tables:export(ROOT/'report'/f'cache_{title}.csv',rows)
    print('cache cases',len(plans),'sessions',len(ep),'actions',len(steps))
    for row in metrics:
        if row['engine']=='both':
            print(row['model'],row['effort'],row['mode'],row['n'],round(row['avg_gain'],2),row['max_hits'])
    return ep
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true')
    audit(not p.parse_args().partial)
