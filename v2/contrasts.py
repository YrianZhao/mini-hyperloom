"""Paired comparisons only. Every row is backed by a common episode, never by calls as replicates."""
from collections import defaultdict,Counter
from itertools import combinations,product
from statistics import mean,median
from functools import lru_cache
from pathlib import Path
from mh2.common import read,digest
from mh2.measure import ROOT,export
from mh2.zhipu import MODELS,LEVELS
from mh2.episode import Episode
from mh2.replay_report import report_agent,portfolio_report,paired
from mh2.chance import baseline
from mh2.portfolio import Field,REF
from mh2.agent_run import source
from mh2.agency import MODES
from blocks import MAIN,SMALL,REPLICATE,PILOT
from expansion import MENUS,CAPPED,REPLAY
from decisions import MAIN as TASKS,FOLLOW

def band(tag,task):
    if tag in MAIN:return 'primary' if task in TASKS else 'extra'
    if tag in PILOT:return 'old4'
    if tag in REPLICATE:return 'seedC'
    if tag in SMALL:return 'small'
    if tag in MENUS:return 'menu'+tag[-1]
    if tag in CAPPED:return 'cap'
    raise KeyError(tag)

def part(task):
    if task in ('docs','traffic'):return 'joint'
    if task in ('shared','burst'):return 'single'
    return 'extra'

def grouped(rows,keys):
    items=defaultdict(list)
    for r in rows:items[tuple(r[k] for k in keys)].append(r)
    for x,v in sorted(items.items()):
        yield dict(zip(keys,x)),v

def avg(values):
    data=[v for v in values if v is not None]
    return mean(data) if data else None

def rate(a,b):
    return a/b if b else None

def project(rows):
    keys=('tag','task','method','effort','mode')
    projected={}
    for r in rows:
        k=tuple(r[x] for x in keys)
        assert k not in projected
        projected[k]=r
    return projected

@lru_cache(None)
def ep(tag,task,is_test):
    d=read(ROOT/'sealed'/(tag+'.json')) if is_test else source(tag)
    return Episode(d,task)

def controls(trials,randoms):
    out=[]
    rand={(r['tag'],r['task'],r['budget']):r for r in randoms}
    for signature,rs in grouped(trials,['tag','task']):
        tag=signature['tag'];task=signature['task']
        x=ep(tag,task,False);y=ep(tag,task,True)
        assert x.ids==y.ids and x.config==y.config
        stats=rand[tag,task,x.budget]
        ids={v:k for k,v in x.ids.items()}
        assert stats['oracle']==max(t['keep'] for t in y.score.values())
        fixed={}
        for key,point in [('p0',(0,0)),('p6',(6,4))]:
            selection=ids.get(point)
            hold=y.score.get(selection,{})
            fixed.update({key+'_id':selection,key+'_keep':hold.get('keep'),key+'_pass':hold.get('accepted'),
                          key+'_ok':hold.get('ok'),key+'_raw':hold.get('G')})
        good=[k for k,r in y.score.items() if r['accepted']]
        fy=x.best(x.points)
        assert len(good)==stats['helpful']
        out.append(dict(**signature,band=band(tag,task),stratum=part(task),engine=x.engine,size=x.meta['size'],
            menu=len(x.points),budget=x.budget,baseline=x.ids['B'],base_ok=y.score['B']['ok'],
            base_fail=y.score['B']['violations'],base_g=y.score['B']['G'],threshold=y.start_threshold,
            search_valid=sum(x.score[k]['ok'] for k in x.points),search_pass=sum(x.score[k]['accepted'] for k in x.points),
            hold_valid=sum(y.score[k]['ok'] for k in y.points),good=len(good),oracle=stats['oracle'],
            best_search=x.ids[fy],best_search_retained=y.score[fy]['keep'],random_gain=stats['gain_expectation'],
            random_hit=stats['hit_probability'],random_kept=stats['retained_probability'],**fixed))
        for row in rs:
            assert row['oracle']==stats['oracle'] and row['n_good']==len(good)
            assert 0<=row['kept']<=row['best_seen']<=row['oracle']
            assert 0<=row['auto_kept']<=row['best_seen']
            assert row['valid_submit'] or (row['id']=='B' and not row['accepted'])
            row.update(band=band(tag,task),stratum=part(task),point=x.ids[row['id']],auto_point=x.ids[row['auto_id']],
                baseline=x.ids['B'],oracle_fraction=rate(row['kept'],row['oracle']),
                auto_fraction=rate(row['auto_kept'],row['oracle']),best_fraction=rate(row['best_seen'],row['oracle']),
                random_gain=stats['gain_expectation'],p0_keep=fixed['p0_keep'],p6_keep=fixed['p6_keep'],
                discovery_loss=row['oracle']-row['best_seen'],selection_loss=row['best_seen']-row['kept'])
    return out

def summarize(g):
    assert len({(r['tag'],r['task']) for r in g})==len(g)
    s=lambda k:sum(r[k] or 0 for r in g)
    a=lambda k:avg(r[k] for r in g)
    assert len({(r['method'],r['effort'],r['mode']) for r in g})==1
    # Post-hoc sensitivity only. Discard a submission when its measured search
    # constraints failed. Never change its id, full-set denominator or primary score.
    gated=[r['kept'] if r['search_feasible'] else 0 for r in g]
    return dict(n=len(g),opportunities=sum(r['oracle']>0 for r in g),found=sum(r['best_seen']>0 for r in g),
        accepted_if_search_ok=sum(x>0 for x in gated),kept_if_search_ok=mean(gated),
        accepted=s('accepted'),auto_pass=sum(r['auto_kept']>0 for r in g),kept=a('kept'),oracle=a('oracle'),
        fraction_if_opportunity=a('oracle_fraction'),auto_fraction=a('auto_fraction'),best_fraction=a('best_fraction'),
        best_seen=a('best_seen'),auto=a('auto_kept'),p0=a('p0_keep'),p6=a('p6_keep'),random=a('random_gain'),
        deployment_drop=sum(r['id']!='B' and not r['heldout_ok'] for r in g),
        baseline=sum(r['id']=='B' for r in g),bad_baseline=sum(not r['base_ok'] for r in g),
        search_loss=a('discovery_loss'),choice_loss=a('selection_loss'),valid=s('valid_submit'),
        valid_tests=s('seen'),total_slots=s('budget'),invalid=s('invalid'),predictions=s('predictions'),
        directions=s('correct_directions'),direction_acc=rate(s('correct_directions'),s('predictions')),
        credits=s('est_credits'),calls=s('calls'),tokens=s('total'),prompt=s('prompt'),completion=s('completion'),
        reasoning=s('reasoning'),cached=s('cached'),truncated=s('truncated'),attempt_errors=s('attempt_errors'),
        unknown_usage=s('usage_missing'),seconds=s('seconds'),avg_360s=a('gpu360_kept'),avg_5cr=a('credit5_kept'))

def summaries(rows):
    out=[]
    for subgroup in ([],['stratum'],['task'],['engine'],['engine','stratum']):
        keys=['band','method','mode','effort']+subgroup
        for desc,members in grouped(rows,keys):
            out.append(dict(scope='_'.join(subgroup) or 'all',**desc,**summarize(members)))
    return out

def contrasts(rows):
    """A tie in retained value may mean both failed. Preserve each pair and its opportunity."""
    data=[]
    for keys,g in grouped(rows,['band','tag','task','stratum','engine']):
        models=[r for r in g if r['method'] in MODELS]
        for u,v in combinations(models,2):
            model=u['method']!=v['method']
            intensity=u['effort']!=v['effort']
            feedback=u['mode']!=v['mode']
            if model+intensity+feedback!=1:continue
            if model:
                kind='model'
                if MODELS.index(u['method'])<MODELS.index(v['method']):u,v=v,u
            elif intensity:
                kind='intensity'
                if LEVELS.index(u['effort'])<LEVELS.index(v['effort']):u,v=v,u
            else:
                kind='feedback'
                if MODES.index(u['mode'])>MODES.index(v['mode']):u,v=v,u
            met='auto_kept' if kind=='feedback' or u['mode']=='batch' else 'kept'
            left,right=u[met],v[met]
            data.append(dict(**keys,family=kind,metric=met,model_a=u['method'],model_b=v['method'],
                effort_a=u['effort'],effort_b=v['effort'],mode_a=u['mode'],mode_b=v['mode'],
                a=left,b=right,diff=left-right,wins=left>right,losses=left<right,ties=left==right,
                opportunity=u['oracle']>0,share_gap=rate(left-right,u['oracle']),
                auto_gap=u['auto_kept']-v['auto_kept'],found_gap=u['best_seen']-v['best_seen'],
                tokens_a=u['total'],tokens_b=v['total'],cost_a=u['est_credits'],cost_b=v['est_credits']))
    table=[]
    for sig,records in grouped(data,['band','family','metric','model_a','model_b','effort_a','effort_b','mode_a','mode_b']):
        stat={k:sum(r[k] for r in records) for k in ('wins','ties','losses','opportunity','tokens_a','tokens_b','cost_a','cost_b')}
        for k in ('diff','share_gap','auto_gap','found_gap'):stat[k]=avg(r[k] for r in records)
        assert len(records)==len({(r['tag'],r['task']) for r in records})
        table.append(dict(**sig,n=len(records),**stat))
    return data,table

def robustness(trials):
    index=project(trials)
    rows=[]
    for tag,task,m in product(MAIN,TASKS,MODELS):
        found=[index.get((tag+v,task,m,'high','adaptive')) for v in ('','m2','m3')]
        if not all(found):continue
        choices=[r['point'] for r in found]
        passed=[r['accepted'] for r in found]
        assert len({r['oracle'] for r in found})==1
        rows.append(dict(tag=tag,task=task,model=m,oracle=found[0]['oracle'],choices=choices,distinct=len(set(choices)),
            accepted=passed,passes=sum(passed),kept=[r['kept'] for r in found],stable=len(set(passed))==1,
            mean_kept=mean(r['kept'] for r in found),mean_share=avg(r['oracle_fraction'] for r in found)))
    return rows
def checked_plans(actions,top,record):
    """Separate plans proposed by the model from an automatic default or a tied best."""
    assert [r['step'] for r in actions]==[1,2,3]
    options=[tuple(x['codes']) for x in actions if x['codes'] is not None]
    tried=[tuple(x['codes']) for x in actions if x['ok']]
    assert len(options)==record['legal'] and len(tried)==record['feasible']
    kept=tuple(record['selected'])
    assert kept==REF or kept in tried
    best=[]
    for x in actions:
        if not x['ok']:continue
        assert top and x['timely']*top['ms']<=top['timely']*x['ms']
        if x['timely']*top['ms']==top['timely']*x['ms']:best.append(x['step'])
    if best:assert record['optimal_score']
    if record['optimal_score'] and not best:assert kept==REF
    return dict(distinct_legal=len(set(options)),distinct_new=len(set(options)-{REF}),
            attempts_detail=[dict(codes=x['codes'],ok=x['ok'],optimal=x['step'] in best) for x in actions],
            distinct_feasible_new=len(set(tried)-{REF}),explicit_feasible=bool(tried),
            feasible_new=any(p!=REF for p in tried),selected_default=kept==REF,
            explicitly_optimal=bool(best),first_optimal_step=min(best) if best else None,
            first_optimal=1 in best,later_optimal=bool(best) and 1 not in best,
            default_only_optimal=record['optimal_score'] and not best)

def planning(tags):
    rows,moves,opts=portfolio_report(tags)
    index={}
    by_session=defaultdict(list)
    key=lambda r:(r['tag'],r['regime'],r['model'],r['effort'])
    for move in moves:by_session[key(move)].append(move)
    assert len(by_session)==len(rows)
    for z in opts:
        tag=z['tag'];regime=z['regime']
        assert z['n']=={'one':24577,'shifts':148225}[regime]
        threshold=max(.5,.05*z['base']['G'])
        oracle=z['top_test'];ref=z['base']['G']
        possible=oracle is not None and oracle['G']-ref>=threshold
        repeated=z['test_of_search_best']
        accepted=bool(repeated and repeated['ok'] and repeated['G']-ref>=threshold)
        assert not accepted or possible
        z.update(threshold=threshold,opportunity=possible,search_best_accepted=accepted,
                 search_best_kept=(repeated['G']-ref if accepted else 0),
                 max_gain=(oracle['G']-ref if oracle else None),
                 best_rate=rate(oracle['G']-ref,ref) if oracle else None)
        index[tag,regime]=z
    for r in rows:
        z=index[r['tag'],r['regime']]
        r.update(band=band(r['tag'],'docs'),opportunity=z['opportunity'],
            optimal_score=(r['opt_gap'] is not None and abs(r['opt_gap'])<1e-9),max_gain=z['max_gain'],
            base_ok=z['base']['ok'],any_search=z['valid_search']>0,
            valid_frac=z['valid_search']/z['n'],test_frac=z['valid_test']/z['n'],
            hold_passed_search_optimum=z['test_of_search_best']['ok'] if z['top_search'] else None)
        r.update(checked_plans(by_session[key(r)],z['top_search'],r))
        assert (not r['accepted']) or r['opportunity']
        assert 0<=r['feasible']<=r['legal']<=3
    roll=[]
    for values,rs in grouped(rows,['band','model','effort','regime']):
        stats={k:sum(r[k] for r in rs) for k in ['legal','feasible','calls','total','truncated','accepted','optimal_score',
               'opportunity','est_credits','search_ok','ok_test','any_search','exact_search','usage_missing',
               'distinct_legal','distinct_new','distinct_feasible_new','explicit_feasible','feasible_new',
               'selected_default','explicitly_optimal','first_optimal','later_optimal','default_only_optimal']}
        assert stats['explicitly_optimal']==stats['first_optimal']+stats['later_optimal']
        assert stats['optimal_score']==stats['explicitly_optimal']+stats['default_only_optimal']
        roll.append(dict(**values,n=len(rs),mean_gap_when_feasible=avg(r['opt_gap'] for r in rs),
            initial_keep=avg(r['first_keep'] for r in rs),final_keep=avg(r['keep'] for r in rs),
            **stats))
    return rows,moves,opts,roll

def replay(tags,out,strict=True):
    out=Path(out)
    ref=out.resolve().relative_to(ROOT.resolve())
    trials,curve,actions,refs,pending=report_agent(tags)
    if strict:assert not pending,pending[:3]
    project(trials)
    exact,paired_rows=baseline(tags,folder=ref,trials=trials)
    points=controls(trials,exact)
    pairs,pair_summary=contrasts(trials)
    scores=summaries(trials)
    stability=robustness(trials)
    portfolios,attempts,oracle,overview=planning(tags)
    for name,table in [('episodes',trials),('search_curve',curve),('actions',actions),
        ('choices',refs),('opportunities',points),('summary',scores),('paired',pairs),
        ('paired_summary',pair_summary),('stability',stability),('portfolios',portfolios),
        ('portfolio_actions',attempts),('portfolio_oracles',oracle),('portfolio_summary',overview)]:
        export(out/(name+'.csv'),table)
    return trials,points,scores,pair_summary,portfolios,oracle,stability

if __name__=='__main__':
    import sys,os
    os.umask(0o077)
    group=sys.argv[1:] or PILOT
    data=replay(group,ROOT/'report'/('pilot' if tuple(group)==PILOT else 'comparison'))
    print('trials opportunities summaries pairs plans oracles stability',[len(d) for d in data])
