"""Recompute guesses, alternative policies, and paired model/effort contrasts."""
from __future__ import annotations
from .diagnosis import *
from .replay_report import totals
from .episode import FEATURES
from statistics import mean
from datetime import datetime

def result(ep,model,effort,moves,seen,raw):
    guess=[m['guess'] for m in moves]
    same=ranking(ep.table,seen)[0]
    truth=ep.truth
    p,q=ep.names[truth]
    def equals(i):return int(guess[i]==truth)
    def predicted(i,kind):
        if guess[i] is None:return 0
        a,b=ep.names[guess[i]]
        if kind=='cache':return int(PROFILES[p][2]==PROFILES[a][2])
        if kind=='profile':return int(p==a)
        if kind=='client':return int(q==b)
    return dict(tag=ep.tag,case=ep.key,method=model,effort=effort,target=truth,
        true_profile=p,true_client=q,guess_initial=guess[0],guess_middle=guess[1],guess_final=guess[2],
        first=equals(0),middle=equals(1),final=equals(2),valid=int(guess[2] is not None),
        probes=[a['test'] for a in moves[:2]],signals=len(seen)-1,
        invalid=sum(bool(a.get('error')) for a in moves),
        corrected=int(not equals(0) and equals(2)),lost=int(equals(0) and not equals(2)),
        cache=predicted(2,'cache'),profile=predicted(2,'profile'),client=predicted(2,'client'),
        nearest_with_same_evidence=same,nearest_correct=int(same==truth),
        full_nearest=int(ranking(ep.table,ep.hidden)[0]==truth),
        **totals(raw))

def summarize(rows):
    return dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in ('first','middle','final','valid','signals',
            'invalid','corrected','lost','cache','profile','client','nearest_correct','full_nearest',
            'calls','attempt_errors','truncated','prompt','completion','reasoning','total','est_credits','seconds')})

def execute(strict=True):
    groups=defaultdict(dict)
    tasks=cases()
    shots=[];trial=[];paired=[];causes=[]
    audit=read(ROOT/'plans'/'diagnosis.json')
    for idx,ep in enumerate(tasks):
        assert audit[idx]==dict(id=ep.key,table=digest(ep.start()),labels=digest(ep.names),
                   masked=digest(ep.hidden),target=digest(ep.truth))
        t0=verify_freeze(ep.tag,source(ep.tag))
        for m,l in itertools.product(MODELS,LEVELS):
            f=path(ep,m,l)
            raw=lines(f)
            hist,errors=restore_case(ep,m,l,raw)
            if len(hist)<3:
                if strict:raise ValueError(f'incomplete {ep.key} {m} {l}')
                continue
            assert read(f.with_suffix('.frozen.json'))==summary(ep,raw)
            assert datetime.fromisoformat(raw[0]['response']['utc'])>datetime.fromisoformat(t0)
            actions,seen,_,_=ep.play(hist)
            x=result(ep,m,l,actions,seen,raw)
            groups[m,l][ep.key]=x;trial.append(x)
            for i,a in enumerate(actions):
                s=hist[i]
                shots.append(dict(tag=ep.tag,case=ep.key,method=m,effort=l,step=i+1,**a,target=ep.truth,
                 correct=int(a['guess']==ep.truth),finish=s.get('finish'),input_hash=s['input_hash'],**usage(s)))
        for mode in ('adaptive','fixed'):
            moves,seen=ep.control(mode)
            label='nearest-'+mode
            rec=result(ep,label,'',moves,seen,[])
            groups[label,''][ep.key]=rec;trial.append(rec)
        truth=ep.names[ep.truth]
        for label,state in ep.names.items():
            for t in TESTS:
                causes.append(dict(tag=ep.tag,case=ep.key,state=label,profile=state[0],client=state[1],
                 task=t,calibration=ep.table[label][t],observation=ep.hidden[t],
                 correct=int(state==truth),distance=distance(ep.table[label][t],ep.hidden[t])))
    aggregate=[]
    for (m,l),items in sorted(groups.items()):
        stats=summarize(list(items.values()))
        assert stats['first']+stats['corrected']-stats['lost']==stats['final']
        aggregate.append(dict(method=m,effort=l,**stats))
        print(m,l,*(stats[k] for k in ('n','first','middle','final','corrected','lost','nearest_correct','total','truncated')))
    for left,right in itertools.combinations(sorted(groups),2):
        a,b=groups[left],groups[right]
        if left[1] and right[1] and left[0]!=right[0] and left[1]!=right[1]:continue
        support=sorted(set(a)&set(b))
        if not support:continue
        d=[a[k]['final']-b[k]['final'] for k in support]
        paired.append(dict(left=' '.join(left).strip(),right=' '.join(right).strip(),n=len(support),wins=d.count(1),
                        ties=d.count(0),losses=d.count(-1),margin=sum(d),rate_diff=mean(d)))
    for name,data in [('episodes',trial),('steps',shots),('aggregate',aggregate),('pairs',paired),('observations',causes)]:
        export(ROOT/'report'/('diagnosis_'+name+'.csv'),data)
    return trial,aggregate

if __name__=='__main__':execute()
