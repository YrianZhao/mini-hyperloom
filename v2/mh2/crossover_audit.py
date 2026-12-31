"""Physical validation and matched contrasts for the transfer study."""
from __future__ import annotations
import argparse,itertools
from collections import defaultdict
from statistics import mean
from datetime import datetime
from .inventory import local
from . import crossover as cx
from . import stress_design as sd
from .common import read,rng,digest
from .design import persist
from .host_audit import get,score,resolve
from .measure import export
from .replay_report import totals
from .arc_audit import usage

CHECK=(2111,2121)
ALL=('B',*cx.POOL)
PLAN=sd.area('s')/'transfer-jobs.json'
ROUTES=sd.area('s')/'transfer-map.json'
OUT=cx.BASE/'report'/'crossover'

def matched_routes():
    # Use every matching row from study 15. This map ignores outcome scores.
    d=sd.area('s')
    existing={}
    for stage in ('base','round1','round2','round3','confirm'):
        for j in read(d/f'{stage}-jobs.json'):
            assert j==sd.create('s',j['tag'],j['split'],j['seed'],j['cid'])
            if j['seed'] in CHECK and j['cid'] in ALL:
                key=j['seed'],j['cid']
                assert key not in existing
                existing[key]=j['tag']
    assert all((seed,'B') in existing for seed in CHECK)
    order=list(cx.POOL)
    rng('swap-confirm').shuffle(order)
    route=[];add=[]
    for seed in CHECK:
        codes=['B',*order] if seed==2111 else [*reversed(order),'B']
        for cid in codes:
            tag=existing.get((seed,cid))
            reused=bool(tag)
            if not tag:
                tag=f'hostxagain-{seed}-{cid.lower()}'
                add.append((tag,'search' if seed==2111 else 'test',seed,cid))
            route.append(dict(seed=seed,cid=cid,tag=tag,from_prior_run=reused))
    assert len(route)==len({r['tag'] for r in route})==18
    return route,add

def plan():
    from .stress_audit import audit as stress_audit
    assert len(stress_audit('s'))==15
    route,add=matched_routes()
    persist(ROUTES,route)
    sd.emit('s','transfer',add)
    print('shared validation records',len(route)-len(add),'new measurements',len(add))

def reward(rows,limits,c):
    a=rows['B'];b=rows[c]
    delta=b['G']-a['G']
    limit=max(.05*a['G'],2*limits['sigma'])
    ok=c!='B' and b['ok'] and delta>=limit
    return dict(accepted=ok,guard=limit,delta=delta,gain=delta if ok else 0.)

def validation(target,strict):
    if not ROUTES.exists():
        if strict:raise ValueError('missing cross-engine validation map')
        return {}
    route,add=matched_routes()
    assert route==read(ROUTES) and read(PLAN)==[sd.create('s',*v) for v in add]
    tables={i:{} for i in CHECK};physical=[]
    for q in route:
        tag=q['tag']
        if not (cx.BASE/'host'/resolve(tag)/'hash.json').exists() and not strict:continue
        i,_=get(tag)
        seed=q['seed'];cid=q['cid']
        assert i['cid']==cid and i['seed']==seed and i['config']==target.config[cid]
        assert i['size']=='17' and i['engine']=='s'
        assert read(cx.BASE/'plans'/(tag+'.json'))['catalog']=='stress17'
        tables[seed][cid]=score(tag,target.cal)
        physical.append(dict(**q,physical=i['tag'],G=tables[seed][cid]['G'],ok=tables[seed][cid]['ok'],
                timely=tables[seed][cid]['timely'],correct=i['correct'],wall=i['wall'],U=i['urgent'],D=i['ordinary']))
    if len(physical)!=18:
        if strict:raise ValueError('incomplete matched validation')
        return {}
    keep={}
    for cid in ALL:
        gains=[reward(r,target.cal,cid)['gain'] for r in tables.values()]
        keep[cid]=mean(gains) if min(gains)>0 else 0.
    for row in physical:
        row.update(reward(tables[row['seed']],target.cal,row['cid']))
        row['kept_both']=keep[row['cid']]
    export(OUT/'validation.csv',physical)
    return keep

def controls(src,target,keep):
    top=cx.source_ranking(src)[0]
    auto=lambda seq:target.best(seq)
    offers=[('source1',top[:1]),('source2',top[:2]),('cache_only',['C33']),
             ('rule',['C33','C34']),('search_oracle',list(cx.POOL))]
    gains={c:reward(target.score,target.cal,c)['gain'] for c in ALL}
    out=[];pairs=[]
    for method,seq in offers:
        selected=auto(seq) if len(seq)>1 else seq[0]
        out.append(dict(method=method,trials=len(seq),seen=seq,chosen=selected,
                        search_gain=gains[selected],validation_gain=keep.get(selected)))
    for a,b in itertools.combinations(cx.POOL,2):
        selected=auto([a,b])
        pairs.append(dict(first=a,second=b,chosen=selected,search_gain=gains[selected],
                          validation_gain=keep.get(selected)))
    assert len(pairs)==28
    out.append(dict(method='uniform2',trials=2,search_gain=mean(x['search_gain'] for x in pairs),
             validation_gain=mean(x['validation_gain'] for x in pairs) if keep else None))
    if keep:
        best=max(ALL,key=lambda c:keep[c])
        out.append(dict(method='validation_oracle',trials=len(cx.POOL),chosen=best,search_gain=gains[best],validation_gain=keep[best]))
    export(OUT/'controls.csv',out)
    export(OUT/'uniform.csv',pairs)
    export(OUT/'pool.csv',[dict(cid=c,config=target.config[c],source=src.score[c]['tag'],target=target.score[c]['tag'],
            source_G=src.score[c]['G'],source_ok=src.score[c]['ok'],target_G=target.score[c]['G'],
            target_ok=target.score[c]['ok'],search_gain=gains[c],validation_gain=keep.get(c)) for c in ALL])
    return out

def episode(src,target,keep,j,strict):
    turn,m,l,h=j
    ep=cx.Transfer(src,target,turn,h)
    f=cx.path(j)
    raw=cx.runner.load(f)
    s,bad=cx.recover(ep,j,raw)
    end=f.with_suffix('.frozen.json')
    if not s.done or not end.exists():
        if strict:raise ValueError('unfinished journal '+str(f))
        return None,[]
    assert cx.runner.receipt(s,raw)==read(end)
    base=dict(turn=turn,model=m,effort=l,hint=h)
    steps=[]
    for entry in raw:
        a=entry.get('action',{})
        r=entry['response']
        tested=[ep.ids[z] for z in a.get('unlocked',[])]
        steps.append(dict(**base,step=entry['step'],stage=entry['stage'],original=tested,
            submit=ep.ids.get(a.get('proposal')),valid=a.get('valid'),reason=a.get('reason'),
            finish=r.get('finish'),status=r.get('status'),input_hash=r['input_hash'],**usage(r)))
    def ids(k):
        return [ep.ids[c] for a in s.moves[:k] for c in a['unlocked']]
    seq=ids(2)
    first=ids(1)
    first_choice=first[0] if first else None
    best1=target.best(first);best=target.best(seq);chosen=ep.ids[s.proposal or 'B']
    assert best==ep.ids[ep.best(s.seen)] and chosen in seq+['B']
    gain=lambda c:reward(target.score,target.cal,c)['gain']
    auto=target.best(cx.POOL)
    source=cx.source_ranking(src)[0][0]
    return dict(**base,choices=seq,legal=len(seq),valid_submit=s.moves[-1]['valid'],
        first=first_choice,copied=first_choice==source,first_ok=bool(gain(best1)),
        first_gain=gain(best1),search_best=auto,optimum=gain(auto)==gain(best),auto=best,submit=chosen,
        search_gain=gain(best),submit_gain=gain(chosen),validation_gain=keep.get(best),
        submitted_validation=keep.get(chosen),**totals(raw)),steps

def summaries(ep):
    blocks=defaultdict(dict)
    for row in ep:
        key=row['model'],row['effort'],row['hint']
        assert row['turn'] not in blocks[key]
        blocks[key][row['turn']]=row
    totals=[];pairs=[];detailed=[]
    fields=('copied','first_gain','optimum','search_gain','validation_gain','submit_gain','submitted_validation',
            'total','est_credits','seconds','truncated')
    for (m,l,h),group in sorted(blocks.items()):
        data=list(group.values())
        items={f:mean(x[f] for x in data) for f in fields if all(x[f] is not None for x in data)}
        totals.append(dict(model=m,effort=l,hint=h,n=len(data),**items,
              first_pass=sum(x['first_ok'] for x in data),trials=sum(x['legal'] for x in data),
              submits=sum(x['valid_submit'] for x in data),auto_counts=dict(cx.Counter(x['auto'] for x in data)),
              first_counts=dict(cx.Counter(x['first'] or '-' for x in data))))
    edges=[]
    for m in cx.MODELS:
        edges.append(('history',(m,'high',True),(m,'high',False)))
        for a,b in itertools.combinations(('low','high','max'),2):
            edges.append(('effort',(m,b,False),(m,a,False)))
    for phase in cx.PHASES.values():
        for l,h in phase:
            for a,b in itertools.combinations(cx.MODELS,2):
                edges.append(('model',(b,l,h),(a,l,h)))
    for kind,left,right in edges:
        a,b=blocks[left],blocks[right]
        turns=sorted(set(a)&set(b))
        if not turns:continue
        def name(k):return '/'.join([k[0],k[1],'vllm' if k[2] else 'plain'])
        for f in fields:
            if any(a[t][f] is None or b[t][f] is None for t in turns):continue
            diffs=[a[t][f]-b[t][f] for t in turns]
            meta=dict(kind=kind,left=name(left),right=name(right),field=f)
            pairs.append(dict(**meta,matched=len(turns),mean_diff=mean(diffs),higher=sum(d>0 for d in diffs),
                  tied=sum(d==0 for d in diffs),lower=sum(d<0 for d in diffs)))
            detailed.extend(dict(**meta,turn=t,delta=d) for t,d in zip(turns,diffs))
    return totals,pairs,detailed

def timing():
    # A receipt may already exist but remain unavailable to the decision prompt.
    # Keep that distinct from measuring a fresh physical response after a submission.
    times={}
    for phase in cx.PHASES:
        times[phase]=max(datetime.fromisoformat(read(cx.path(j).with_suffix('.frozen.json'))['frozen']).timestamp()
                         for j in cx.jobs(phase))
    rows=[]
    for m in read(ROUTES):
        d=read(cx.BASE/'host'/resolve(m['tag'])/'receipt.json')
        entry=dict(**m,physical_begin=local(d['begin']),physical_end=local(d['end']))
        for phase,until in times.items():
            entry[phase+'_last_submission']=local(until)
            entry[phase+'_all_submitted_before_run']=until<=d['begin']
        rows.append(entry)
    assert len(rows)==18
    assert all(x['primary_all_submitted_before_run'] for x in rows)
    assert all(x['effort_all_submitted_before_run'] for x in rows if not x['from_prior_run'] or x['seed']==2121)
    export(OUT/'timing.csv',rows)
    return rows

def audit(strict=True):
    src,target=cx.inputs()
    keep=validation(target,strict)
    controls(src,target,keep)
    allowed=set();episodes=[];moves=[]
    for phase in cx.PHASES:
        if not cx.spec_file(phase).exists():continue
        assert cx.design(src,target,phase)==read(cx.spec_file(phase))
        for j in cx.jobs(phase):
            allowed.add(cx.path(j))
            result,steps=episode(src,target,keep,j,strict)
            if result is not None:
                episodes.append(result);moves.extend(steps)
    assert set(cx.JOURNALS.glob('*.jsonl'))<=allowed
    if keep and len(episodes)==96:timing()
    sums,pairs,detail=summaries(episodes)
    for label,rows in [('episodes',episodes),('steps',moves),('summary',sums),('pairs',pairs),('matched',detail)]:
        export(OUT/(label+'.csv'),rows)
    print('transfer',len(episodes),'locked episodes,',len(moves),'attempts,',len(keep),'confirmed configurations')
    return episodes
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--plan',action='store_true')
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    if a.plan:plan()
    else:audit(not a.partial)
