"""Score committed plans and locate opportunity lost at each branch."""
from __future__ import annotations
import itertools,math
from collections import defaultdict
from fractions import Fraction
from statistics import mean
from .wave import *
from .measure import export
from .arc_audit import usage
from .replay_report import totals

def greedy(waves,capacity,ahead):
    assert ahead in (0,1)
    width=capacity//1536
    prefix=''
    for i,w in enumerate(waves):
        history=[order(v,k) for v,k in zip(waves,prefix)]
        def key(digit):
            seq=history+[order(w,digit)]+waves[i+1:i+1+ahead]
            cache=[];hits=0
            for doc in ''.join(seq):
                if doc in cache:
                    cache.remove(doc)
                    hits+=1
                cache.append(doc)
                if len(cache)>width:cache.pop(0)
            return (-hits,COST[int(digit)],digit)
        prefix+=min(choices(prefix),key=key)
    assert prefix in LEGAL
    return prefix

def chance(code):
    return Fraction(1,math.prod(len(choices(code[:i])) for i in range(4)))
def upper(case):
    limits={}
    for code,vals in case['hits'].items():
        n=sum(vals)
        for i in range(5):
            prefix=code[:i]
            limits[prefix]=max(n,limits.get(prefix,0))
    return limits
def baselines(t,c):
    tree=verify_tree(c)
    p={code:chance(code) for code in LEGAL}
    assert sum(p.values())==1
    f=lambda code:sum(c['hits'][code])
    a=f('0000')
    approx=[greedy(c['waves'],c['capacity'],i) for i in (0,1)]
    rand=sum((f(k)-a)*u for k,u in p.items())
    best=min(LEGAL,key=lambda k:(-f(k),expense(k),k))
    return dict(tag=t,engine=c['engine'],seed=c['seed'],capacity=c['capacity'],fifo=a,oracle=f(best),
          best_code=best,oracle_gain=f(best)-a,greedy_code=approx[0],greedy_gain=f(approx[0])-a,
          lookahead_code=approx[1],lookahead_gain=f(approx[1])-a,random=float(rand),random_exact=str(rand),**tree)
def audit_case(c,j,b,limits):
    t,m,l=j;p=path(j);raw=load(p)
    assert finish(c,j,raw)==read(p.with_suffix('.frozen.json'))
    code,acts,_=rebuild(c,j,raw)
    meta=dict(tag=t,engine=c['engine'],seed=c['seed'],capacity=c['capacity'],model=m,effort=l)
    rows=[]
    for i,(prefix,a,r) in enumerate(acts,1):
        new=prefix+a['digit']
        assert limits[prefix]>=limits[new]
        rows.append(dict(**meta,step=i,previous=prefix,allowed=len(choices(prefix)),choice=a['digit'],valid=a['valid'],
             reason=a['reason'],order=order(c['waves'][i-1],a['digit']),remaining=LIMIT-expense(new),
             hit=sum(record(c,new)[-6:]),before=limits[prefix],after=limits[new],
             loss=limits[prefix]-limits[new],finish=r.get('finish'),input_hash=r['input_hash'],**usage(r)))
    hits=sum(c['hits'][code]);loss=b['oracle']-hits;gain=hits-b['fifo']
    assert sum(q['hit'] for q in rows)==hits and sum(q['loss'] for q in rows)==loss
    free=[q for q in rows if q['allowed']>1]
    ep=dict(**meta,code=code,valid=sum(r['valid'] for r in rows),choices=len(free),valid_choices=sum(r['valid'] for r in free),
          cost=expense(code),hits=hits,gain=gain,optimal=int(loss==0),loss=loss,
          positive=int(gain>0),negative=int(gain<0),vs_random=gain-b['random'],vs_greedy=gain-b['greedy_gain'],
          vs_lookahead=gain-b['lookahead_gain'],**totals(raw))
    return ep,rows
def contrasts(ep):
    index=defaultdict(dict)
    for r in ep:index[r['model'],r['effort']][r['tag']]=r
    combos=[((b,l),(a,l)) for l in LEVELS for a,b in itertools.combinations(MODELS,2)]
    combos+=[((m,b),(m,a)) for m in MODELS for a,b in itertools.combinations(LEVELS,2)]
    result=[]
    for left,right in combos:
        a=index[left];b=index[right]
        tags=sorted(set(a)&set(b))
        diff=defaultdict(list)
        for t in tags:diff[a[t]['seed']].append(a[t]['gain']-b[t]['gain'])
        per_seed={i:mean(d) for i,d in diff.items() if len(d)==4}
        if not per_seed:continue
        d=list(per_seed.values())
        result.append(dict(left='/'.join(left),right='/'.join(right),blocks=len(tags),complete_seeds=len(d),deltas=per_seed,
                     mean_diff=mean(d),win=sum(v>0 for v in d),tie=sum(v==0 for v in d),loss=sum(v<0 for v in d)))
    return result
def group(ep,steps):
    sets=defaultdict(list)
    for r in ep:
        for engine in ('both',r['engine']):sets[engine,r['model'],r['effort']].append(r)
    report=[]
    for (e,m,l),rows in sorted(sets.items()):
        q=[r for r in steps if (r['engine']==e or e=='both') and r['model']==m and r['effort']==l]
        loss={f'loss{i}':mean(x['loss'] for x in q if x['step']==i) for i in range(1,5)}
        assert math.isclose(sum(loss.values()),mean(x['loss'] for x in rows))
        report.append(dict(engine=e,model=m,effort=l,n=len(rows),seeds=len({r['seed'] for r in rows}),
          **{k:mean(r[k] for r in rows) for k in ('gain','loss','vs_random','vs_greedy','vs_lookahead')},
          **loss,**{k:sum(r[k] for r in rows) for k in ('valid','choices','valid_choices','positive','negative','optimal',
                 'calls','usage_missing','total','prompt','completion','reasoning','truncated','seconds','est_credits')}))
    return report
def audit(strict=True):
    cases=data()
    assert read(PLAN)==manifest(cases)
    refs={t:baselines(t,c) for t,c in cases.items()}
    limits={t:upper(c) for t,c in cases.items()}
    allowed=set();episodes=[];moves=[];tiers=[]
    for level in ('high','low','max'):
        for stage in STAGES:
            p=flag(level,stage)
            if not p.exists():continue
            assert read(p)==scope(cases,level,stage)
            complete=0
            for j in jobs(cases,level,stage):
                allowed.add(path(j));t=j[0]
                if not path(j).with_suffix('.frozen.json').exists():
                    if strict:raise ValueError('unfinished wave trial '+str(j))
                    rebuild(cases[t],j,load(path(j)))
                    continue
                ep,rows=audit_case(cases[t],j,refs[t],limits[t])
                complete+=1;episodes.append(ep);moves+=rows
            if stage=='trial' and complete==12:
                tiers.append(dict(**check_trial(cases,level),remaining_started=flag(level,'rest').exists()))
    assert set((ROOT/'api'/'wave').glob('*/*.jsonl'))<=allowed
    for title,rows in (('reference',list(refs.values())),('tiers',tiers),('episodes',episodes),('steps',moves),
                    ('aggregate',group(episodes,moves)),('pairs',contrasts(episodes))):
        export(ROOT/'report'/('wave_'+title+'.csv'),rows)
    from . import wave_attribution
    wave_attribution.execute(cases,refs,episodes,moves)
    print('committed schedule',len(episodes),'episodes',len(moves),'decisions')
    return episodes
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    audit(not p.parse_args().partial)
