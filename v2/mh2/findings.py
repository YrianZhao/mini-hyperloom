"""Matched summaries. Keep hardware, support size and pair boundaries visible."""
from __future__ import annotations
from collections import defaultdict,Counter
from statistics import mean,median
import itertools,math,sys
from .common import *
from .measure import ROOT,export
from .replay_report import execute,paired,MODELS,LEVELS
from .agent_run import source
from .episode import Episode
from .chance import baseline
from .handoff import report

CORE=('docs','traffic','shared','burst')
def ratio(x,y):
    return x/y if y else None
def avg(v):
    a=[x for x in v if x is not None]
    return mean(a) if a else None

def cohort(rows):
    """One row per matched condition across the preset task subset."""
    assert len(set((x['tag'],x['task']) for x in rows))==len(rows)
    unique={(x['engine'],x['size']) for x in rows}
    assert len(unique)==1
    a=Counter()
    for r in rows:
        for f in ('accepted','valid_submit','base_ok','any_feasible','seen','budget','calls',
                  'truncated','correct_directions','predictions','total','completion','seconds','est_credits',
                  'attempt_errors','usage_missing'):
            a[f]+=r[f]
        assert r['oracle']+1e-7>=r['best_seen']>=r['kept'] and r['best_seen']>=r['auto_kept']
    result=dict(n=len(rows),tags=sorted(set(r['tag'] for r in rows)),tasks=sorted(set(r['task'] for r in rows)),
             opportunities=sum(r['oracle']>0 for r in rows),possible_tests=a['budget'],valid_tests=a['seen'],
             valid_submissions=a['valid_submit'],baseline_choices=sum(r['id']=='B' for r in rows),
             discovered=sum(r['best_seen']>0 for r in rows),retained=a['accepted'],
             base_failed=len(rows)-a['base_ok'],no_feasible=len(rows)-a['any_feasible'],
             found_not_kept=sum(r['best_seen']>0 and not r['accepted'] for r in rows),
             direction_hits=a['correct_directions'],predictions=a['predictions'],
             mean_gain=avg(r['kept'] for r in rows),paired_mean_relative_pct=avg(100*r['relative_gain'] if r['relative_gain'] is not None else None for r in rows),
             denominator_zero=sum(r['G_base']==0 for r in rows),mean_auto_gain=avg(r['auto_kept'] for r in rows),
             mean_seen=avg(r['best_seen'] for r in rows),mean_oracle=avg(r['oracle'] for r in rows),
             discovery_loss=avg(r['oracle']-r['best_seen'] for r in rows),
             decision_loss=avg(r['best_seen']-r['kept'] for r in rows),
             attained_fraction_if_possible=avg(r['share_oracle'] for r in rows),
             first_if_discovered=avg(r['first_pass'] for r in rows),
             average_at_5=avg(r['credit5_kept'] for r in rows),average_at_360=avg(r['gpu360_kept'] for r in rows),
             raw_worst=min(r['delta'] for r in rows),estimated_gpu_s=sum(r['gpu_est_s'] for r in rows),
             **{f:a[f] for f in ('calls','attempt_errors','truncated','total','completion','seconds','est_credits','usage_missing')})
    assert abs(result['mean_gain']+result['discovery_loss']+result['decision_loss']-result['mean_oracle'])<1e-6
    return result

def common_groups(rows):
    # A group averages an identical set of episode keys on each side.
    datasets=defaultdict(dict)
    for r in rows:
        k=r['tag'],r['task'],r['method'],r['effort'],r['mode']
        assert k not in datasets[r['engine'],r['size']]
        datasets[r['engine'],r['size']][k]=r
    summary=[]
    for (engine,size),pool in datasets.items():
        assert len({r['menu'] for r in pool.values() if r['task']!='id'})<=1
        configs=[
              ('high',[(m,'high','adaptive') for m in MODELS]+[(m,'','control') for m in ('rule','tpe','random')]),
              ('effort',[(m,l,'adaptive') for m in MODELS for l in LEVELS]),
              ('timing',[(m,'high',mode) for m in MODELS for mode in ('adaptive','delayed')]),
              ('batch',[(m,'high',mode) for m in MODELS for mode in ('adaptive','batch')]),
              ('prior_engine',[(m,'high',mode) for m in MODELS for mode in ('adaptive','transfer')]),
              ('prior_scale',[(m,'high',mode) for m in MODELS for mode in ('adaptive','scale')])]
        for family,methods in configs:
            common=set.intersection(*[{(k[0],k[1]) for k in pool if k[2:]==c} for c in methods])
            for scope,sub in [('core',CORE),('combined',('docs','traffic')),('singles',FAMILIES)]:
                complete=sorted({tag for tag,t in common if all((tag,z) in common for z in sub)})
                if not complete:continue
                for m,l,mode in methods:
                    bundle=[pool[tag,task,m,l,mode] for tag in complete for task in sub]
                    summary.append(dict(size=size,engine=engine,scope=scope,family=family,method=m,
                        effort=l,mode=mode,**cohort(bundle)))
    return summary

def explain(rows):
    groups=defaultdict(list)
    for x in paired(rows):
        groups[x['engine'],x['size'],x['family'],x['metric'],x['left'],x['right']].append(x)
    out=[]
    for k,rs in sorted(groups.items()):
        for label,inc in [('core',CORE),('joint',('docs','traffic')),('individual',FAMILIES)]:
            cells={(r['tag'],r['task']):r for r in rs}
            full=[tag for tag in sorted(set(r['tag'] for r in rs)) if all((tag,y) in cells for y in inc)]
            used=[cells[tag,t] for tag in full for t in inc]
            if not used:continue
            out.append(dict(**dict(zip(('engine','size','family','metric','left','right'),k)),scope=label,
               tags=full,n=len(used),opportunity=sum(x['oracle']>0 for x in used),win=sum(x['diff']>0 for x in used),
               tie=sum(x['diff']==0 for x in used),loss=sum(x['diff']<0 for x in used),mean_gap=mean(x['diff'] for x in used)))
    return out

def paired_cache(tags):
    rows=[]
    for tag in tags:
        for folder,split in [('search','search'),('sealed','test')]:
            data=read(ROOT/folder/(tag+'.json'))
            for name in ('shared','distinct','scatter'):
                if name not in data['bank']:continue
                frame=data['bank'][name]
                by={tuple(x['profile']):x for x in frame['items'].values()}
                for a,b in [((0,0),(4,2)),*(( (3,i),(5,i) ) for i in range(1,5))]:
                    if a not in by or b not in by:continue
                    on=by[a];off=by[b]
                    assert on['sha']==off['sha'] and on['cfg']==dict(off['cfg'],cache=1) and off['cfg']['cache']==0
                    x,y=on['summary'],off['summary']
                    rows.append(dict(tag=tag,size=data['meta']['size'],engine=data['meta']['engine'],kind=name,split=split,
                      chunk=on['cfg']['chunk'],cap=on['cfg']['cap'],policy=on['cfg']['policy'],packet=on['packet'],
                      on_run=on['run'],off_run=off['run'],on_hit=x['hit_ratio'],off_hit=y['hit_ratio'],
                      on_counter=x['hit_source'],off_counter=y['hit_source'],
                      on_raw_rps=x['correct_rps'],off_raw_rps=y['correct_rps'],on_G=x['G'],off_G=y['G'],
                      on_vs_off_correct_rps_pct=100*(x['correct_rps']/y['correct_rps']-1) if y['correct_rps'] else None,
                      on_p95=x['p95'],off_p95=y['p95'],on_quality=x['correct'],off_quality=y['correct'],
                      n=x['n'],on_gate=on['decision']['ok'],off_gate=off['decision']['ok']))
    return rows

def compare(tags,folder):
    root=ROOT/'report'/folder
    assert all(c.isalnum() or c=='-' for c in folder)
    trials,portfolios=execute(tags,'report/'+folder)
    uniform,pairs=baseline(tags,'report/'+folder,trials)
    priors=report(trials,'report/'+folder)
    grid=common_groups(trials)
    matches=explain(trials)
    cache=paired_cache(tags)
    for name,rs in [('matched',grid),('matches',matches),('cache_pairs',cache)]:
        if rs:export(root/(name+'.csv'),rs)
    print('conditions',len(grid),'paired contrasts',len(matches),'cache comparisons',len(cache),'transfer pairs',len(priors))
    return trials,grid
if __name__=='__main__':compare(sys.argv[2:],sys.argv[1])
