"""Recompute the historical tasks with exact rationals, score API logs once."""
from __future__ import annotations
from fractions import Fraction as F
from collections import Counter,defaultdict
from statistics import mean,median
from .common import *
from .archive_cases import make
from .arc_run import credits,decode,marks,OUT,CASES,load,plan
from .measure import export
from .zhipu import MODELS,LEVELS

def rational_ref(c):
    # Independent of archive_cases.solve(). Decimal strings are the problem data.
    p=c['constraints'];kind=c['kind']
    scores={}
    rows=c['table']
    for key,pair in rows.items():
        vals=[]
        for a in pair:
            row=[F(str(x)) if not isinstance(x,list) else x for x in a]
            if kind in ('quality','rank'):
                ok=row[0]/512>=F(p['acc'],100)
                if kind=='quality':ok &= row[3]<=p['tail']
                else:ok &= row[1]/512>=F(p['timely'],100)
                score=row[1]/row[2]
            elif kind=='prefix':
                ok=row[1]<=p['tail'] and row[2]>=p['hit']
                score=row[0]
            elif kind=='schedule':
                ok=row[0]/256>=F(p['timely'],100) and row[1]<=p['tail']
                score=row[0]/row[2]
            elif kind=='arrival':
                ok=row[1]/64>=F(p['acc'],100) and row[2]/64>=F(p['timely'],100) and row[4]<=p['tail']
                score=row[0]
            elif kind=='gate':
                t0,t1,m0,m1,s0,s1,f0,f1=row
                ok=(100*(t1/t0-1)>=p['gain'] and 100*(1-m1/m0)<=p['drop'] and
                    100*(s1/s0-1)<=p['delay'] and sum(i not in f0 for i in set(f1))<=p['new'])
                score=t1/t0-1
            else:raise ValueError('unknown task')
            if ok:vals.append(score)
        if len(vals)==2:scores[key]=min(vals)
    if kind=='arrival' and p['continuous']:
        first_fail=min([v[0][0] for k,v in rows.items() if k not in scores] or [math.inf])
        scores={k:v for k,v in scores.items() if v<first_fail}
    chosen=sorted(scores,key=lambda k:(-scores[k],k))
    return dict(best=chosen[0] if chosen else 'NONE',passed=sorted(scores))

def official_input(r,messages,tools=None):
    body=dict(model=r['model'],messages=messages,stream=False,thinking={'type':'enabled'},
              reasoning_effort=r['effort'],max_tokens=r['max_tokens'],temperature=1.0,top_p=.95)
    if tools:body.update(tools=tools,tool_choice='auto')
    return digest(json.dumps(body,ensure_ascii=False,separators=(',',':')).encode())

def usage(r):
    u=r.get('usage') or {}
    amount=credits(r)
    return dict(prompt=u.get('prompt_tokens'),completion=u.get('completion_tokens'),
           reasoning=(u.get('completion_tokens_details') or {}).get('reasoning_tokens'),
           cached=(u.get('prompt_tokens_details') or {}).get('cached_tokens'),
           total=u.get('total_tokens'),est_credits=amount,seconds=r.get('seconds'))
def ref():
    cs=read(CASES)
    assert digest(cs)=='1a83cb1b698122e18b87973c9137b1532d559adfb1bf2a5b377cb43904ce483d' and cs==make()
    for c in cs:
        assert rational_ref(c)==c['gold'],c['id']
        assert c['prompt_sha256']==digest(c['messages'])
        assert json.loads(c['messages'][-1]['content'].split('\n')[1])==c['table']
    return cs
def unlabel(c,answer):
    if answer is None:return None
    mapper=dict(c['map'],NONE='NONE')
    try:return [mapper[answer['best']],sorted(mapper[s] for s in answer['passed'])]
    except KeyError:return None
def analyse(final=True):
    cs=ref()
    bank={c['id']:c for c in cs}
    records=load(OUT)
    assert len(set(c['prompt_sha256'] for c in cs))==len(cs)
    rows={};events=[]
    for i,r in enumerate(records):
        c=bank[r['case']]
        assert r['input_hash']==official_input(r,c['messages'])
        assert r['prompt_sha256']==c['prompt_sha256']
        if r.get('actual')!=r['model'] or r.get('status')!=200:
            events.append(r);continue
        key=(r['case'],r['model'],r['effort'])
        assert key not in rows
        ans=decode(r.get('answer',''))
        grade=marks(c,r)
        assert grade['exact']==(ans==rational_ref(c))
        stats=usage(r)
        if stats['total'] is not None:
            assert stats['total']==stats['prompt']+stats['completion']
        rows[key]=dict(case=r['case'],line=i+1,kind=c['kind'],model=r['model'],effort=r['effort'],
                       finish=r['finish'],**grade,reference=c['gold'],response=ans,
                       unlabelled=unlabel(c,ans),**stats)
    print('archived',len(rows),'failed API attempts',len(events),'rational labels',len(cs))
    if final:assert set(rows)==set(plan(cs))
    else:return rows
    results=[];details=[]
    for model in MODELS:
        for level in LEVELS:
            pairs=[[rows[(c['id'],model,level)] for c in cs[i:i+2]] for i in range(0,len(cs),2)]
            overall=[x for pair in pairs for x in pair]
            def consistent(a,b):
                return a['unlabelled'] is not None and a['unlabelled']==b['unlabelled']
            for a,b in pairs:
                details.append(dict(model=model,effort=level,kind=a['kind'],base=a['case'].split('-')[0],
                                    count=int(a['exact'])+int(b['exact']),both=a['exact'] and b['exact'],
                                    stable=consistent(a,b),line0=a['line'],line1=b['line']))
            complete=lambda k:sum(x[k] for x in overall) if all(x[k] is not None for x in overall) else None
            results.append(dict(model=model,effort=level,n=len(overall),valid=complete('valid'),
                exact=complete('exact'),best=complete('best'),passed=complete('passed'),
                exact0=sum(a['exact'] for a,b in pairs),exact1=sum(b['exact'] for a,b in pairs),
                both=sum(a['exact'] and b['exact'] for a,b in pairs),stable=sum(consistent(a,b) for a,b in pairs),
                length=sum(x['finish']=='length' for x in overall),**{k:complete(k) for k in usage({})},
                median_s=round(median(r['seconds'] for r in overall),3)))
    root=Path('night/report')
    export(root/'archive_responses.csv',list(rows.values()))
    export(root/'archive_by_pair.csv',details)
    export(root/'archive_aggregate.csv',results)
    pertype=[]
    for model in MODELS:
        for level in LEVELS:
            for form in sorted(set(c['kind'] for c in cs)):
                x=[r for r in details if r['model']==model and r['effort']==level and r['kind']==form]
                pertype.append(dict(model=model,effort=level,task=form,bases=len(x),strict_correct=sum(r['count'] for r in x),
                                    both=sum(r['both'] for r in x),stable=sum(r['stable'] for r in x)))
    export(root/'archive_by_type.csv',pertype)
    for r in results:print(*(r[k] for k in ['model','effort','exact','both','stable','completion','reasoning','total','length']))
    return results
if __name__=='__main__':analyse()
