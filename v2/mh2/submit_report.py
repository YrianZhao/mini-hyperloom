"""Validate prompt identity before examining post-hoc choice frequencies and outcomes."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from datetime import datetime
from itertools import combinations,product
from statistics import mean
from . import submit_control as ctl
from .common import read,digest,stamp,GPU_STOP
from .measure import export,lines,ROOT
from .stress_design import area,emit,create
from .stress_audit import evaluate
from .host_audit import score,resolve

DEST=ROOT/'report/terminal'
AUX=area('v')/'terminal-jobs.json'
NEW=[(f'hostvxterminal-{s}-c10','test',s,'C10') for s in (2121,2122)]
def timeline(s):
    return datetime.fromisoformat(s).timestamp()

def replay(strict):
    ep=ctl.setup('v',3)
    evidence=ctl.evidence(ep)
    wanted=ctl.plan(ep,evidence)
    assert read(ctl.PLAN)==wanted
    raw=lines(ctl.FILE)
    assert len(raw)<=len(wanted['schedule'])
    details=[]
    for i,r in enumerate(raw):
        job=wanted['schedule'][i]
        assert r['job']==job
        ans=r['response']
        decision=ctl.draw(r,evidence)
        var=job['variant']
        order=evidence[var][2]
        cid=decision['chosen']
        position=order.index(cid)+1 if cid in order else None
        assert max(ep.score[c]['end'] for c in ('B',*order))<=timeline(ans['utc'])+1.5
        if i>=ctl.BATCH:
            k=(i//ctl.BATCH)*ctl.BATCH
            assert max(timeline(x['recorded']) for x in raw[k-ctl.BATCH:k])<=timeline(ans['utc'])+.01
        details.append(dict(line=i+1,task='history' if var in ('H','M') else 'order',**job,order=order,
                            position=position,C29_position=order.index('C29')+1,
                            evidence=r['evidence'],request=ans['input_hash'],status=ans.get('status'),
                            actual=ans.get('actual'),finish=ans.get('finish'),utc=ans['utc'],**decision))
    if not ctl.FROZEN.exists():
        if strict:raise ValueError('unfinished terminal replay')
        return ep,[],None
    end=read(ctl.FROZEN)
    assert end['status'] in ('complete','deadline_or_stop','provider','budget')
    assert end==ctl.freeze(raw,end['status'])
    assert (end['status']=='complete')==(len(raw)==108 and all(r['ok'] for r in details))
    assert sum(r['est_credits'] or 0 for r in details)<=ctl.AMOUNT
    return ep,details,end

def controls(ep):
    options=ctl.CANDIDATES
    assert all(ep.score[c]['ok'] for c in options)
    choose=max(options,key=lambda c:ep.score[c]['G'])
    assert choose==ep.best(options)
    risk=min(options,key=lambda c:(ep.score[c]['max_tail'],-ep.score[c]['G'],c))
    return [dict(cid=c,search_G=ep.score[c]['G'],min_fraction_left=1-ep.score[c]['max_tail'],
                 highest_g=c==choose,most_slack=c==risk) for c in options]

def held(ep,stop,strict):
    options={};reports=[]
    for version in ('first','repeat'):
        item=area('v')/('confirm-jobs.json' if version=='first' else 'repeat-jobs.json')
        if not item.exists():continue
        tasks=read(item)
        if not all((ROOT/'host'/resolve(j['tag'])/'hash.json').exists() for j in tasks):
            if strict:raise ValueError('paired worker still pending')
            continue
        if version=='first' and AUX.exists():
            extra=read(AUX)
            assert extra==[create('v',*j) for j in NEW]
            if all((ROOT/'host'/resolve(j['tag'])/'hash.json').exists() for j in extra):tasks+=extra
            elif strict:raise ValueError('terminal supplementary measurements still pending')
        obs={}
        for j in tasks:
            seed,c=j['seed'],j['cid']
            assert (seed,c) not in obs
            x=score(j['tag'],ep.cal)
            assert x['cid']==c
            if version=='repeat' or c=='C10':assert x['begin']>=stop-1.5
            else:assert x['end']<=stop+1.5
            obs[seed,c]=x
        for c in sorted({key[1] for key in obs}):
            rows,passed,gain=evaluate(obs,ep.cal,c)
            reports.extend(dict(version=version,supplement=c=='C10',both=passed,mean_gain=gain,**z) for z in rows)
            options[version,c]=gain
    return options,reports

def linked(rows,mapping,version):
    vals=[mapping.get((version,r['chosen'])) for r in rows]
    return mean(vals) if vals and None not in vals else None

def aggregate(rows,options):
    result=[];pairs=[];batches=defaultdict(list);by={}
    for r in rows:batches[r['block']].append(r)
    expected=set(product(ctl.MODELS,ctl.LEVELS))
    for block,vals in sorted(batches.items()):
        assert len({(v['model'],v['effort']) for v in vals})==len(vals)
        assert len({(v['evidence'],v['task'],v['variant']) for v in vals})==1
        good={(r['model'],r['effort']) for r in vals if r['ok']}==expected
        for r in vals:
            r['paired']=good
            if good:by[block,r['model'],r['effort']]=r
    for task in ('history','order'):
        active=sorted({b for (b,m,l),v in by.items() if v['task']==task})
        if not active:continue
        for m,l in product(ctl.MODELS,ctl.LEVELS):
            items=[by[b,m,l] for b in active]
            n=Counter(r['chosen'] for r in items)
            pos=Counter(r['position'] for r in items)
            assert sum(n[c] for c in ('B',*ctl.CANDIDATES))==len(items)
            cnt=lambda var:sum(r['variant']==var and r['chosen']=='C29' for r in items) if task=='history' else None
            result.append(dict(task=task,model=m,effort=l,n=len(items),valid=sum(r['valid'] for r in items),
                     cut=sum(r['finish']=='length' for r in items),**{c:n[c] for c in ('B',*ctl.CANDIDATES)},
                     C29_H=cnt('H'),C29_M=cnt('M'),**{f'position{i}':pos[i] for i in (1,2,3)},
                     mean_first=linked(items,options,'first'),mean_repeat=linked(items,options,'repeat'),
                     **{k:sum(r[k] for r in items) for k in ('total','completion','seconds','est_credits')}))
        edges=[('effort',(m,b),(m,a)) for m in ctl.MODELS for a,b in combinations(ctl.LEVELS,2)]
        edges+=[('model',(b,l),(a,l)) for l in ctl.LEVELS for a,b in combinations(ctl.MODELS,2)]
        for kind,a,b in edges:
            z=[(by[i,*a]['chosen'],by[i,*b]['chosen']) for i in active]
            ca=[(x=='C29',y=='C29') for x,y in z]
            pairs.append(dict(task=task,kind=kind,left=' '.join(a),right=' '.join(b),n=len(z),
                 only_left=ca.count((True,False)),only_right=ca.count((False,True)),
                 both=ca.count((True,True)),neither=ca.count((False,False)),same_action=sum(x==y for x,y in z)))
    return result,pairs

def audit(strict=True):
    ep,details,end=replay(strict)
    if not end or not details:return []
    options,reports=held(ep,timeline(end['last']),strict)
    results,pairs=aggregate(details,options)
    ctl_rows=controls(ep)
    for item in ctl_rows:
        for version in ('first','repeat'):item[version]=options.get((version,item['cid']))
    for k,d in [('trials',details),('effects',pairs),('summary',results),('controls',ctl_rows),('physical',reports)]:
        export(DEST/(k+'.csv'),d)
    print('terminal',end['status'],len(details),'calls, paired',sum(x['n'] for x in results),'physical',len(reports))
    return results

def prepare():
    from .stress_margin import batch,check
    from .stress_audit import audit as verify
    for e in ('s','v'):
        if batch(e)[0]['trigger']:
            assert (area(e)/'repeat-jobs.json').exists()
            check(e,verify(e))
    assert ctl.FROZEN.exists()
    assert audit()
    assert stamp()+1050+1000<GPU_STOP
    emit('v','terminal',NEW)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    if a.prepare:prepare()
    else:audit(not a.partial)
