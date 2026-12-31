"""Offline audit of causal order, information available and gated paired objectives."""
from __future__ import annotations
from collections import Counter
from itertools import combinations
from statistics import mean
from .stress_run import *
from .replay_report import totals
from .arc_audit import usage
from .measure import export
from .host_audit import resolve
from .agency import predict_label

def audit_history(e,rounds):
    d=area(e)
    assert read(d/'design.json')==design(e,calibrate(e))
    assert read(d/'base-jobs.json')==[create(e,*x) for x in base(e)]
    records=[];steps=[];history={m:[] for m in ACTORS}
    # Used only to annotate already observed feedback. Reconstructed prompts below
    # continue to be generated from the stage-specific prefixes.
    observed=setup(e,rounds-1) if rounds else None
    for i in range(1,rounds+1):
        ep=setup(e,i-1);r=read(d/f'round{i}.json')
        allmoves={m:observe(ep,m,i,replay=True) for m in ACTORS}
        assert r==delivery(ep,i,allmoves,r['decided'])
        latest=max(t['end'] for t in ep.score.values())
        assert latest<=r['decided']+1.5
        if i<=3:
            assert read(d/f'round{i}-jobs.json')==[create(e,*item) for item in jobs_for(ep,i,r)]
        for m in ACTORS:
            k=allmoves[m];a=k['action']
            assert k['prior']==history[m]
            history[m].extend(a['unlocked'])
            extra={}
            if m in CONDITIONS:
                raw=lines(journal(e,m,i))
                for x in raw:assert datetime.fromisoformat(x['recorded']).timestamp()<=r['decided']+.05
                final=raw[-1]['response'];m0,l,mode=CONDITIONS[m]
                point=next(iter(a['unlocked']),None)
                annotation={}
                if point and i<rounds:
                    annotation=dict(feedback=digest(observed.visible[point]),
                        delivered='submit' if mode=='delayed' else 'instant',
                        measured_at=observed.score[point]['begin'],source_run=observed.rows[point],
                        observed=predict_label(observed.score[point]['G'],observed.score['B']['G']))
                extra=dict(model=m0,level=l,mode=mode,api_start=final['utc'],received=raw[-1]['recorded'],
                    input_sha=final['input_hash'],response_sha=digest(final),finish=final['finish'],
                    focus=a.get('focus'),pred=a.get('expect'),**annotation,**usage(final))
            steps.append(dict(engine=e,stage=i,actor=m,prior=k['prior'],tested=a['unlocked'],
                    valid=a['valid'],reason=a['reason'],proposal=a.get('proposal'),previous_end=latest,
                    decided=r['decided'],fresh=r['order'],**extra))
        records.append(r)
    return records,steps

def evaluate(hold,limits,cid):
    all_rows=[]
    for seed in STAGE['test']:
        b=hold[seed,'B'];r=hold[seed,cid]
        threshold=max(.05*b['G'],2*limits['sigma'])
        delta=r['G']-b['G']
        ok=cid!='B' and r['ok'] and delta>=threshold
        all_rows.append(dict(seed=seed,scenario='shared' if seed==2121 else 'distinct',cid=cid,
            baseline=b['tag'],run=r['tag'],B_ok=b['ok'],B_G=b['G'],B_timely=b['timely'],B_wall=b['wall'],
            candidate_ok=r['ok'],G=r['G'],timely=r['timely'],correct=r['correct'],wall=r['wall'],
            cache=r['cache'],urgent=r['urgent'],ordinary=r['ordinary'],urgent_ok=r['urgent']<=limits['S'],
            ordinary_ok=r['ordinary']<=limits['P'],threshold=threshold,delta=delta,passed=ok))
    passed=all(x['passed'] for x in all_rows)
    return all_rows,passed,mean(x['delta'] for x in all_rows) if passed else 0.

def pairs(e,out):
    def find(m,l='high',mode='adaptive'):
        return m+'_'+l+'_'+mode
    edges=[]
    for l in LEVELS:
        for a,b in combinations(MODELS,2):edges.append(('model',find(b,l),find(a,l)))
    for m in MODELS:
        for a,b in combinations(LEVELS,2):edges.append(('effort',find(m,b),find(m,a)))
        edges.append(('feedback',find(m),find(m,'high','delayed')))
        for b in TRAD:edges.append(('control',find(m),b))
    assert len(edges)==30
    result=[]
    for kind,a,b in edges:
        left=out[a];right=out[b]
        result.append(dict(engine=e,kind=kind,left=a,right=b,chosen_left=left['chosen'],chosen_right=right['chosen'],
                **{k+'_delta':left[k]-right[k] for k in ('gain','shared_delta','distinct_delta','passed','auto_gain',
                        'valid_trials','total','completion','reasoning','truncated','est_credits','seconds')}))
    return result

def audit(e,strict=True):
    d=area(e);top=BASE/'report'/('stress_'+e)
    k=len(list(d.glob('round[1-4].json')))
    records,steps=audit_history(e,k)
    export(top/'actions.csv',steps)
    if k!=4:
        if strict:raise ValueError('unfinished stress trial')
        return []
    ep=setup(e,3);r=records[-1]
    frozen=confirmation(ep,r)
    assert frozen==read(d/'confirmation.json')
    assert read(d/'confirm-jobs.json')==[create(e,*a) for a in frozen['held_order']]
    previous=frozen['locked'];hold={}
    if not strict and any(not (BASE/'host'/resolve(t[0])/'hash.json').is_file() for t in frozen['held_order']):return []
    for tag,_,seed,cid in frozen['held_order']:
        v=score(tag,ep.cal)
        assert v['begin']>=previous-1.5 and v['cid']==cid and (seed,cid) not in hold
        hold[seed,cid]=v
        previous=v['end']
    decisions={};cases=[]
    for actor in ACTORS:
        chosen=frozen['selected'][actor];auto=frozen['auto'][actor]
        prior=r['actions'][actor]['prior']
        assert len(prior)==len(set(prior))<=3 and chosen in ['B']+prior and auto in ['B']+prior
        first,passed,gain=evaluate(hold,ep.cal,chosen)
        other,auto_passed,auto_gain=evaluate(hold,ep.cal,auto)
        for role,rows in (('submitted',first),('auto',other)):
            for row in rows:cases.append(dict(engine=e,actor=actor,selector=role,**row))
        m,l,mode=CONDITIONS.get(actor,(actor,'','control'))
        calls=[x for i in range(1,5) for x in lines(journal(e,actor,i))] if actor in CONDITIONS else []
        decisions[actor]=dict(engine=e,actor=actor,model=m,effort=l,mode=mode,seen=prior,valid_trials=len(prior),
            valid_submit=r['actions'][actor]['action']['valid'],chosen=chosen,config=ep.config[chosen],
            search_ok=ep.score[chosen]['ok'],search_G=ep.score[chosen]['G'],
            shared_delta=first[0]['delta'],distinct_delta=first[1]['delta'],
            shared_pass=first[0]['passed'],distinct_pass=first[1]['passed'],passed=passed,gain=gain,
            auto=auto,auto_passed=auto_passed,auto_gain=auto_gain,auto_minus_selected=auto_gain-gain,**totals(calls))
    export(top/'search.csv',[dict(v,config=ep.config[c]) for c,v in ep.score.items()])
    export(top/'holdout.csv',cases)
    export(top/'outcomes.csv',list(decisions.values()))
    export(top/'pairs.csv',pairs(e,decisions))
    print('paired stress',e,len(decisions),'passed',sum(q['passed'] for q in decisions.values()),'physical',len(ep.score),len(hold))
    return list(decisions.values())
