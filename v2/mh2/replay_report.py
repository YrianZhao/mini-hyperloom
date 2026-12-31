"""Read-only replay of frozen actions and per-episode holdout verification."""
from __future__ import annotations
from collections import defaultdict,Counter
from statistics import mean,median
from pathlib import Path
import math,argparse,sys,itertools
from .common import *
from .episode import Episode,TASKS,traditional,group_score
from .agent_run import ROOT,logfile,source,receipt,restore,valid
from .agency import MODES
from .arc_run import load,credits
from .arc_audit import usage
from .zhipu import LEVELS,MODELS
from .measure import export
from .portfolio import Field,pathname,replay,seal,REF

CLASS={'id':'simple','skew':'skew','distinct':'docs','shared':'docs','scatter':'docs',
       'steady':'mix','burst':'mix','docs':'joint_docs','traffic':'joint_mix'}

def totals(raw):
    u=[usage(x['response']) for x in raw]
    return dict(calls=len(u),attempt_errors=sum(not valid(x['response']) for x in raw),
                truncated=sum(x['response'].get('finish')=='length' for x in raw),
                **{k:sum((x[k] or 0) for x in u) for k in usage({})},
                usage_missing=sum(x['total'] is None for x in u))

def frozen(ep,tag,task,m,l,mode):
    path=logfile(tag,task,m,l,mode)
    raw=load(path)
    session,_=restore(ep,mode,raw,m,l)
    if not session.done:return None
    assert receipt(session,raw)==read(path.with_suffix('.frozen.json'))
    return session,raw

def coverage(tags):
    for tag in tags:
        f=ROOT/'api'/'agent'/tag
        print(tag,'sessions',len(list(f.glob('*.frozen.json'))),'started',len(list(f.glob('*.jsonl'))))
def passed_curve(ep,hold,sequence):
    # Each slot contains zero or one id, including fail/duplicate attempts.
    observed=[];out=[]
    for step in sequence:
        if step:observed.append(step)
        current=ep.best(observed)
        out.append(dict(auto=current,auto_kept=hold.score[current]['keep'],search=ep.score[current]['G'],
                        seen_kept=max([hold.score[j]['keep'] for j in observed] or [0])))
    return out

def bounded(ep,hold,sequence,expenses,limit):
    used=0;count=0;seen=[]
    for point,amt in zip(sequence,expenses,strict=True):
        if amt is None or used+amt>limit:break
        used+=amt;count+=1
        if point:seen.append(point)
    x=ep.best(seen)
    return count,x,hold.score[x]['keep']

def expense(items):
    amounts=[credits(x['response']) for x in items]
    return sum(amounts) if amounts and all(v is not None for v in amounts) else None

def trial_row(ep,hold,method,level,mode,seen,proposal,raw,moves=None):
    assert ep.ids==hold.ids and ep.config==hold.config
    result=hold.outcome(seen,proposal)
    auto=ep.best(seen)
    invalid=None
    prediction=[]
    if moves:
        invalid=sum(not m['valid'] for m in moves)
        prediction=[m['expect']==m['actual_change'] for m in moves if 'actual_change' in m]
    if mode in ('adaptive','delayed','transfer','scale'):
        sequence=[(m['unlocked'] or [None])[0] for m in moves if m['stage']=='measure']
        assert [x for x in sequence if x]==seen and len(sequence)==ep.budget
        costs=[expense(x for x in raw if x['step']==i+1) for i in range(ep.budget)]
    elif mode=='batch':
        sequence=seen+[None]*(ep.budget-len(seen))
        costs=[expense(raw)]+[0]*(ep.budget-1)
    else:sequence=seen;costs=[]
    path=passed_curve(ep,hold,sequence)
    # Estimate only the startup and the relevant measured batch times per trial.
    gpu=[]
    for p in sequence:
        if not p:gpu.append(0);continue
        items=ep.rows[p]
        assert len(set(j['run'] for j in items.values()))==1
        gpu.append(next(iter(items.values()))['start_cost']+sum(v['summary']['wall_s'] for v in items.values()))
    a,x,y=bounded(ep,hold,sequence,gpu,360)
    c,h,t=bounded(ep,hold,sequence,costs,5) if raw else (None,None,None)
    base=hold.score['B']['G']
    score=hold.score[result['id']]
    count=sum(hold.score[p]['accepted'] for p in ep.points)
    chance=1-math.comb(len(ep.points)-count,ep.budget)/math.comb(len(ep.points),ep.budget)
    first=next((i+1 for i,val in enumerate(path) if val['seen_kept']>0),None)
    result['first_pass']=first
    lab=dict(tag=ep.tag,engine=ep.engine,size=ep.meta['size'],task=ep.task,category=CLASS[ep.task],
             method=method,effort=level,mode=mode)
    details=dict(**lab,budget=ep.budget,menu=len(ep.points),tested=seen,submitted=proposal,
                  invalid=invalid,correct_directions=sum(prediction),predictions=len(prediction),
                  selected_configuration=ep.config[result['id']],**result,
                  search_feasible=ep.score[result['id']]['ok'],G_base=base,G_holdout=score['G'],
                  G_search=ep.score[result['id']]['G'],margin=score['threshold'],
                  heldout_ok=score['ok'],share_oracle=result['kept']/result['oracle'] if result['oracle'] else None,
                  relative_gain=result['kept']/base if base>0 else None,n_good=count,
                  random_discovery_probability=chance,auto_id=auto,auto_kept=hold.score[auto]['keep'],
                  max_observed=path[-1]['seen_kept'],gpu_est_s=sum(gpu),
                  gpu360_steps=a,gpu360_id=x,gpu360_kept=y,credit5_steps=c,credit5_id=h,credit5_kept=t,**totals(raw))
    # 'search_ok' in the reusable outcome method refers to the scoring table.
    details.pop('search_ok',None)
    curve=[dict(**lab,step=i+1,point=sequence[i],**z) for i,z in enumerate(path)]
    return details,curve

def report_agent(tags):
    trials=[];curve=[];trace=[];references=[];incomplete=[]
    for tag in tags:
        open_data=source(tag)
        states=[]
        for task in TASKS:
            if any(k not in open_data['bank'] for k in ({'docs':('shared','distinct','scatter'),'traffic':('steady','burst')}.get(task,(task,)))):continue
            ep=Episode(open_data,task)
            modes=[]
            for m,l,mode in itertools.product(MODELS,LEVELS,MODES):
                log=logfile(tag,task,m,l,mode)
                if not log.exists():continue
                info=frozen(ep,tag,task,m,l,mode)
                if not info:
                    incomplete.append([tag,task,m,l,mode]);continue
                session,raw=info
                modes.append((m,l,mode,session,raw))
            if modes:states.append((ep,modes))
        if not states:continue
        closed=read(ROOT/'sealed'/(tag+'.json'))
        for ep,modes in states:
            hold=Episode(closed,ep.task)
            for cid,xy in ep.ids.items():
                refs={k:ep.rows[cid][k]['run'] for k in ep.components}
                references.append(dict(tag=tag,task=ep.task,id=cid,point=xy,cfg=ep.config[cid],runs=refs,
                    search_G=ep.score[cid]['G'],search_ok=ep.score[cid]['ok'],holdout_G=hold.score[cid]['G'],
                    holdout_ok=hold.score[cid]['ok'],keep=hold.score[cid]['keep'],violations=hold.score[cid]['violations'],
                    source_packets=[v['packet'] for v in ep.rows[cid].values()],
                    target_packets=[v['packet'] for v in hold.rows[cid].values()]))
            for m,l,mode,session,raw in modes:
                t,steps=trial_row(ep,hold,m,l,mode,session.seen,session.proposal,raw,session.moves)
                trials.append(t);curve+=steps
                for e in raw:
                    r=e['response'];act=e.get('action',{})
                    trace.append(dict(tag=tag,task=ep.task,model=m,effort=l,mode=mode,
                      step=e['step'],recorded=e['recorded'],api_status=r.get('status'),finish=r.get('finish'),
                      **act,**usage(r)))
            for method in ('random','rule','tpe'):
                d=traditional(ep,method)
                t,steps=trial_row(ep,hold,method,'','control',d['seen'],d['proposal'],[])
                trials.append(t);curve+=steps
    return trials,curve,trace,references,incomplete

def cell_metrics(rows):
    return dict(n=len(rows),paired_opportunities=sum(r['oracle']>0 for r in rows),
            accepted=sum(r['accepted'] for r in rows),found=sum(r['best_seen']>0 for r in rows),
            avg_kept=mean(r['kept'] for r in rows),sum_kept=sum(r['kept'] for r in rows),
            avg_gap=mean(r['regret'] for r in rows),avg_auto=mean(r['auto_kept'] for r in rows),
            valid=sum(r['valid_submit'] for r in rows),baseline=sum(r['id']=='B' for r in rows),
            avg_valid_tests=mean(r['seen'] for r in rows),bad_actions=sum(r['invalid'] or 0 for r in rows),
            cost=sum(r['est_credits'] for r in rows),tokens=sum(r['total'] for r in rows),
            truncated=sum(r['truncated'] for r in rows),wait=sum(r['seconds'] for r in rows))
def group_rows(trials):
    table=defaultdict(list)
    for r in trials:table[r['size'],r['engine'],r['category'],r['method'],r['effort'],r['mode']].append(r)
    return [dict(size=s,engine=e,category=k,method=m,effort=l,mode=mode,**cell_metrics(rows))
            for (s,e,k,m,l,mode),rows in sorted(table.items())]

def paired(trials):
    by=defaultdict(dict)
    for r in trials:
        key=(r['method'],r['effort'],r['mode'])
        by[key][r['tag'],r['task']]=r
    match=[]
    for left,right in itertools.combinations(sorted(by),2):
        mode_l,mode_r=left[-1],right[-1]
        if set((mode_l,mode_r)) & {'transfer','scale'}:
            if left[:2]!=right[:2] or 'adaptive' not in (mode_l,mode_r):continue
            metric='auto_kept';family='framework_prior' if 'transfer' in (mode_l,mode_r) else 'scale_prior'
        elif 'delayed' in (mode_l,mode_r):
            if left[:2]!=right[:2] or 'adaptive' not in (mode_l,mode_r):continue
            metric='auto_kept';family='feedback_timing'
        elif 'batch' in (mode_l,mode_r):
            if left[:2]!=right[:2]:continue
            metric='auto_kept';family='feedback'
        elif 'control' in (mode_l,mode_r):
            if mode_l==mode_r or 'high' not in (left[1],right[1]):continue
            metric='kept';family='control'
        else:
            if left[0]!=right[0] and left[1]!=right[1]:continue
            family='effort' if left[0]==right[0] else 'model'
            metric='kept'
        common=by[left].keys() & by[right].keys()
        for tag,task in sorted(common):
            a,b=by[left][tag,task],by[right][tag,task]
            match.append(dict(family=family,metric=metric,tag=tag,engine=a['engine'],size=a['size'],task=task,
                        category=a['category'],left=' '.join(left),right=' '.join(right),
                        a=a[metric],b=b[metric],diff=a[metric]-b[metric],oracle=a['oracle']))
    return match

def portfolio_report(tags):
    records=[];actions=[];optima=[]
    for tag in tags:
        for regime in ('one','shifts'):
            if not any(pathname(tag,regime,m,l).exists() for m in MODELS for l in LEVELS):continue
            field=Field(source(tag),regime)
            cells=[]
            for m,l in itertools.product(MODELS,LEVELS):
                f=pathname(tag,regime,m,l)
                hist=load(f)
                if not hist:continue
                done,bad=replay(field,hist,m,l)
                if len(done)<3:continue
                frozen=seal(field,hist,done)
                assert frozen==read(f.with_suffix('.frozen.json'))
                cells.append((m,l,hist,done,frozen))
            if not cells:continue
            hold=Field(read(ROOT/'sealed'/(tag+'.json')),regime)
            op,oh=field.oracle(),hold.oracle()
            base=hold.evaluate(REF)
            optima.append(dict(tag=tag,regime=regime,n=field.size,valid_search=op['valid'],valid_test=oh['valid'],
                     top_search=op['best'],top_test=oh['best'],base=base,test_of_search_best=hold.evaluate(op['best']['codes']) if op['best'] else None))
            for m,l,hist,done,frozen in cells:
                plan=frozen['selected']
                h=hold.evaluate(plan['codes'])
                delta=h['G']-base['G']
                ok=h['ok'] and delta>=max(.5,.05*base['G'])
                first=hold.evaluate(frozen['first']['codes'])
                first_keep=first['G']-base['G'] if first['ok'] and first['G']-base['G']>=max(.5,.05*base['G']) else 0
                item=dict(tag=tag,regime=regime,model=m,effort=l,grid=field.size,legal=sum(x[1]['codes'] is not None for x in done),
                    feasible=sum(x[1]['ok'] for x in done),initial=frozen['first']['codes'],selected=plan['codes'],
                    first_G=frozen['first']['G'],final_G=plan['G'],search_ok=plan['ok'],base=base['G'],G_test=h['G'],ok_test=h['ok'],
                    test_delta=delta,keep=delta if ok else 0,accepted=ok,first_keep=first_keep,
                    exact_search=bool(op['best'] and plan['ok'] and plan['codes']==op['best']['codes']),
                    opt_gap=op['best']['G']-plan['G'] if op['best'] and plan['ok'] else None,
                    raw_G=hold.physical(h['codes']),**totals(hist))
                records.append(item)
                for i,(r,x) in enumerate(done):
                    actions.append(dict(tag=tag,regime=regime,model=m,effort=l,step=i+1,**x,**usage(r)))
    return records,actions,optima

def execute(tags,folder='report'):
    base=ROOT/folder
    tr,cu,ai,rf,pending=report_agent(tags)
    groups=group_rows(tr)
    diffs=paired(tr)
    p,pa,po=portfolio_report(tags)
    for key,rows in [('episodes',tr),('search_curve',cu),('actions',ai),('choices',rf),
                     ('by_task',groups),('paired',diffs),('portfolios',p),('portfolio_actions',pa),('portfolio_oracles',po)]:
        export(base/(key+'.csv'),rows)
    print('episodes',len(tr),'actions',len(ai),'portfolios',len(p),'pending',len(pending))
    return tr,p
if __name__=='__main__':execute(sys.argv[1:])
