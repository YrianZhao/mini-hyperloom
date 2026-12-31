"""Exact finite-population control. No model requests and no resampling."""
from __future__ import annotations
from fractions import Fraction
from math import comb
from .common import *
from .episode import Episode,traditional
from .measure import ROOT,export
from .agent_run import source
from .replay_report import report_agent

def probabilities(ep,k):
    """Count the k-subsets for which each point would win on the search table."""
    n=len(ep.points)
    if not 1<=k<=n:raise ValueError('attempts')
    # An eligible point which would lose to B even in a singleton can never
    # win. This includes all ineligible points and handles an ineligible B.
    eligible=[p for p in ep.points if ep.best([p])==p]
    eligible.sort(key=lambda p:(-ep.score[p]['G'],ep.score[p]['max_tail'],p))
    # A subset selecting winner j includes j, skips exactly its predecessors,
    # and chooses all remaining members from later and ineligible entries.
    ways={p:comb(n-i-1,k-1) for i,p in enumerate(eligible)}
    ways['B']=comb(n-len(eligible),k)
    total=comb(n,k)
    assert sum(ways.values())==total
    return ways,total

def expectation(ep,hold,k):
    assert ep.config==hold.config
    ways,total=probabilities(ep,k)
    h=hold.score
    def mass(s):return float(sum(Fraction(c,total) for p,c in ways.items() if s(p)))
    def avg(s):return math.fsum(c/total*s(p) for p,c in ways.items())
    count=sum(h[p]['accepted'] for p in ep.points)
    hits=total-comb(len(ep.points)-count,k)
    best=max(h[p]['keep'] for p in ep.ids)
    exp=sum((Fraction(str(h[p]['keep']))*c for p,c in ways.items()),Fraction())/total
    risk=sum(c for p,c in ways.items() if h[p]['accepted'])
    assert risk<=hits and -.000001<=float(exp)<=best+.000001
    weights=[dict(id=p,subsets=ways.get(p,0),probability=ways.get(p,0)/total,
                  holdout_gain=h[p]['keep'],holdout_ok=h[p]['ok']) for p in ep.ids]
    return dict(menu=len(ep.points),budget=k,subsets=total,helpful=count,
                search_challengers=sum(ep.best([p])==p for p in ep.points),
                hit_probability=hits/total,retained_probability=risk/total,
                baseline_probability=ways['B']/total,failed_gate_probability=mass(lambda p:not h[p]['ok']),
                gain_expectation=float(exp),raw_delta_expectation=avg(lambda p:h[p]['delta']),
                oracle=best,gap=best-float(exp)),weights

def baseline(tags,folder='report',trials=None):
    if trials is None:trials=report_agent(tags)[0]
    rows=[];points=[];paired=[]
    episodes={}
    for tag in tags:
        u=source(tag)
        v=read(ROOT/'sealed'/(tag+'.json'))
        tasks=sorted({r['task'] for r in trials if r['tag']==tag})
        for task in tasks:
            ep=Episode(u,task);hold=Episode(v,task)
            lab=dict(tag=tag,task=task,engine=ep.engine,size=ep.meta['size'])
            for k in range(1,ep.budget+1):
                stat,choices=expectation(ep,hold,k)
                rows.append(dict(**lab,**stat))
                points.extend(dict(**lab,budget=k,**ch) for ch in choices)
                episodes[tag,task,k]=stat
    for r in trials:
        k=(r['tag'],r['task'],r['budget'])
        ref=episodes[k]
        assert abs(ref['hit_probability']-r['random_discovery_probability'])<1e-10
        assert ref['oracle']==r['oracle']
        paired.append(dict(**{i:r[i] for i in ('tag','engine','size','task','category','method','effort','mode','menu',
                          'budget','seen','kept','auto_kept','best_seen','accepted','oracle','total','est_credits')},
                          exact_random=ref['gain_expectation'],chance=ref['retained_probability'],
                          submission_minus_random=r['kept']-ref['gain_expectation'],
                          auto_minus_random=r['auto_kept']-ref['gain_expectation'],
                          search_loss=r['oracle']-r['best_seen'],choice_loss=r['best_seen']-r['kept'],
                          auto_choice_loss=r['best_seen']-r['auto_kept']))
    for name,data in [('uniform',rows),('uniform_winners',points),('regret',paired)]:
        if data:export(ROOT/folder/(name+'.csv'),data)
    return rows,paired

if __name__=='__main__':
    import sys
    rows,pairs=baseline(sys.argv[1:])
    print('exact control at budgets',len(rows),'contrasts',len(pairs))
