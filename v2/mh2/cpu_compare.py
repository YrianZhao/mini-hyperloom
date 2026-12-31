"""Pair only physically observed CPU rows, then check cache counts against input tokens."""
from __future__ import annotations
from . import host_audit as ha
from .host_design import BASE,menu,workspace
from .stress_design import area
from .common import *
from .measure import export

def shared(x,y):
    return next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))
def exposure(groups):
    out=[]
    past=[]
    for batch_i,b in enumerate(groups):
        for pos,q in enumerate(b):
            peers=[x for i,x in enumerate(b) if i!=pos]
            before=max([shared(q['ids'],w['ids']) for w in past]+[0])
            same=max([shared(q['ids'],w['ids']) for w in peers]+[0])
            reason='urgent' if q['kind']=='S' else 'older' if before>=160 else 'together' if same>=160 else 'single'
            if batch_i:
                out.append(dict(slot=q['slot'],h=q['h'],group=batch_i,prior_prefix=before,
                                peer_prefix=same,exposure=reason))
        past+=b
    return out
def request_proof(job):
    from .host_pack import entries,ordering
    from .stress_design import inputs
    if job.get('catalog')=='stress17':
        b=inputs(BASE/'packets',job['split'],job['seed'],job['config'])
    else:
        raw=entries(ha.DATA,job['split'],job['seed'])
        b=[entries(ha.DATA,'warm',2001)]+[[raw[i] for i in ix] for ix in ordering(raw,job['config'])]
    assert job['ordered']==digest([[r['h'] for r in g] for g in b])
    return exposure(b)

def records(e,stress):
    d=area(e) if stress else workspace(e)
    limits=read(d/'design.json')['limits'] if stress else read(d/'limits.json')
    phases=['base' if stress else 'training','round1','round2','round3','confirm']
    lookup={}
    for slot in phases:
        for job in read(d/f'{slot}-jobs.json'):
            if job['split']=='cal':continue
            t=job['tag'];i,r=ha.get(t)
            assert job['cid']==i['cid'] and job['seed']==i['seed']
            k=job['seed'],job['cid']
            assert k not in lookup
            lookup[k]=dict(job=job,info=i,rows=r,score=ha.score(t,limits))
    assert len(lookup)==len(set(lookup))
    return lookup
def entry(metrics,reference):
    b=reference['score'];s=metrics['score']
    return dict(run=s['tag'],timely=s['timely'],correct=s['correct'],ok=s['ok'],B_ok=b['ok'],G=s['G'],B_G=b['G'],
           relative=s['G']/b['G']-1 if b['G'] else None,seconds=s['wall'],hit=s['cache'],
           versus_B='up' if s['G']>b['G']*1.05 else 'down' if s['G']<b['G']*.95 else 'flat')
def pair(stress):
    s=records('s',stress);v=records('v',stress)
    coverage=[];table=[];details=[];pairs=[]
    task='shift' if stress else 'priority'
    for k in sorted(s.keys()|v.keys()):
        seed,cid=k
        head=dict(task=task,seed=seed,cid=cid)
        coverage.append(dict(**head,SGLang=k in s,vLLM=k in v))
        if k not in s or k not in v:continue
        assert s[k]['job']['ordered']==v[k]['job']['ordered']
        assert s[k]['job']['config']==v[k]['job']['config']==menu()[cid]
        x=entry(s[k],s[seed,'B']);y=entry(v[k],v[seed,'B'])
        proof=request_proof(s[k]['job']);within=[]
        assert len(proof)==len(s[k]['rows'])==len(v[k]['rows'])==12
        for row,a,b in zip(proof,s[k]['rows'],v[k]['rows']):
            for f in ('slot','h','group'):
                assert row[f]==a[f]==b[f]
            for f in ('position','kind','prompt','code'):assert a[f]==b[f]
            bound=max(row['prior_prefix'],row['peer_prefix'])
            assert all(t['cached'] is None or 0<=t['cached']<=bound for t in (a,b))
            if b['cached'] is not None:assert b['cached']%32==0
            within.append(dict(**head,**row,kind=a['kind'],upper=bound,s_cached=a['cached'],v_cached=b['cached'],
               s_correct=a['correct'],v_correct=b['correct'],s_delivery=a['delivery'],v_delivery=b['delivery']))
        def hits(group):
            sub=[i for i in within if i['exposure']==group]
            z={group+'_n':len(sub)}
            for m in ('s','v'):
                values=[r[m+'_cached'] for r in sub]
                z[m+'_'+group+'_above']=sum(value>=160 for value in values) if None not in values else None
            return z
        details.extend(within)
        table.append(dict(**head,config=menu()[cid],ordered=s[k]['job']['ordered'],same_direction=x['versus_B']==y['versus_B'],
                **{'s_'+name:w for name,w in x.items()},**{'v_'+name:w for name,w in y.items()},
                **hits('older'),**hits('together'),**hits('single')))
    for ix,a in enumerate(table):
        for b in table[ix+1:]:
            if a['seed']!=b['seed']:continue
            def compare(m):
                if not (a[m+'_ok'] and b[m+'_ok']):return 'ineligible'
                left=a[m+'_G'];right=b[m+'_G']
                return 'left' if left>1.05*right else 'right' if right>1.05*left else 'close'
            p,q=compare('s'),compare('v')
            pairs.append(dict(task=task,seed=a['seed'],left=a['cid'],right=b['cid'],s=p,v=q,
                              opposite={p,q}=={'left','right'}))
    return coverage,table,details,pairs

def execute(tasks):
    reports=[[],[],[],[]]
    for stress in tasks:
        for target,source in zip(reports,pair(stress)):target+=source
    for name,rows in zip(('coverage','matched','requests','ordering'),reports):
        export(BASE/'report'/('cross_cpu_'+name+'.csv'),rows)
    print('common CPU measurements',len(reports[1]),'requests paired',len(reports[2]))
    return reports
if __name__=='__main__':
    execute([False,True] if all((area(e)/'confirmation.json').exists() for e in ('s','v')) else [False])
