"""Audit the two independent senders from the first start of B. No account IDs."""
from collections import defaultdict,Counter
from itertools import groupby
from datetime import datetime
from mh2.agent_run import valid
from pathlib import Path
from mh2.common import read,digest
from mh2.inventory import api_rows,sum_api,local
from mh2.accounting import maximum_overlap
from mh2.measure import ROOT,export,lines
from coverage_audit import expected
from blocks import PILOT

def sender(tag):
    if tag.startswith(('s8a','v8b','s8c','s17a','s8live','v17live')):return 'B'
    if tag.startswith(('v8a','s8b','v8c','v17a','v8live','s17live')) or tag in PILOT:return 'A'
    raise ValueError('unknown block')

def plan():
    cells=expected()
    by_tag=Counter()
    bucket=Counter()
    for v in cells.values():
        tag=v['tag']
        by_tag[tag]+=v['expected']
        if tag in PILOT:continue
        pool=sender(tag)
        bucket[pool,v['model'],v['effort'],v['mode']]+=v['expected']
    assert all(bucket['A',m,l,k]==bucket['B',m,l,k] for _,m,l,k in bucket)
    assert sum(n for t,n in by_tag.items() if t not in PILOT and sender(t)=='A')==1848
    return [dict(tag=t,pool=sender(t),expected=n,preexisting=t in PILOT) for t,n in sorted(by_tag.items())]

def balance(cells,history,strict=False):
    """Count successful steps by the registered arm, including unfinished work at handoff.
    Exclude the finished 4B pilot. Retain retries in attempts and unreported token counts.
    """
    def arm(c):return c['model'],c['effort'],c['mode']
    target=Counter()
    buckets=defaultdict(list)
    for c in cells.values():
        if c['tag'] not in PILOT:
            target[arm(c),sender(c['tag'])]+=c['expected']
    for r in history:
        c=cells[r['path']]
        assert sender(c['tag'])==r['pool']
        if c['tag'] not in PILOT:buckets[arm(c),r['pool']].append(r)
    rows=[]
    for key in sorted({k for k,p in target}):
        n=target[key,'A']
        assert n==target[key,'B'] and n>0
        fields=dict(model=key[0],effort=key[1],mode=key[2],planned_per_pool=n)
        for p in 'AB':
            group=buckets[key,p]
            totals=sum_api(group)
            assert totals['success']<=n
            if strict:assert totals['success']==n
            fields.update({p+'_'+k:totals[k] for k in ('attempts','success','total','unknown_usage','est_credits','length')})
            early=sum(r['valid_response'] for r in group if r['period']=='earlier')
            fields[p+'_earlier_success']=early
            fields[p+'_dual_success']=totals['success']-early
        rows.append(fields)
    return rows

def schedule(out=None,strict=False):
    frozen=read(ROOT/'plans'/'38-allocation.json')
    assert plan()==frozen['entries']
    logs=sorted(lines(ROOT/'ops'/'decisions.jsonl'),key=lambda v:v['t'])
    cut=min(v['t'] for v in logs if v.get('pool')=='B')
    contexts=defaultdict(list)
    for v in logs:
        condition,*tags=v['cmd'].split()
        for tag in tags:
            assert v.get('pool','A')==sender(tag)
            contexts[condition,tag].append(v)
            if v['t']>=cut:assert v['workers']==1
    c=expected()
    groups=defaultdict(list)
    history=[]
    for z in sorted(api_rows(strict=strict),key=lambda r:r['start']):
        cell=c[z['path']]
        tag=cell['tag']
        phase=cell['phase']
        record=max((x for x in contexts[phase,tag] if x['t']<=z['start']+.05),key=lambda x:x['t'])
        u=sender(tag)
        assert u==record.get('pool','A')
        stage='dual' if z['start']>=cut else 'earlier'
        if stage=='dual':assert record['workers']==1
        obj=dict(**z,pool=u,period=stage,program=phase,tag=tag,spacing=record.get('spacing',0))
        groups[stage,u].append(obj)
        history.append(obj)
    # A request that started before the switchover can still be in flight.
    dual=[r for r in history if r['wall_end']>cut]
    spans=[(max(cut,r['start']),r['wall_end']) for r in dual]
    combined=maximum_overlap(spans)
    assert combined<=2
    for pool in ('A','B'):
        assert maximum_overlap([s for r,s in zip(dual,spans) if r['pool']==pool])<=1
    arms=balance(c,history,strict)
    assert sum(r['planned_per_pool'] for r in arms)==1848
    table=[]
    for (stage,pool),rows in sorted(groups.items()):
        assert all(r['wall_stamp'] for r in rows)
        spans=[(r['start'],r['wall_end']) for r in rows]
        peak=maximum_overlap(spans)
        gaps=[b['start']-a['start'] for a,b in zip(rows,rows[1:])]
        early=[b['spacing']-(b['start']-a['start']) for a,b in zip(rows,rows[1:])]
        if stage=='dual':
            assert peak<=1
            assert all(a['wall_end']<=b['start'] for a,b in zip(rows,rows[1:]))
        table.append(dict(period=stage,pool=pool,peak=peak,combined_dual_peak=combined if stage=='dual' else None,
             first=rows[0]['local'],last=rows[-1]['local'],
             max_wall_shortfall_s=round(max([0]+early),4),wall_short_over_100ms=sum(t>.100 for t in early),
             min_gap=round(min(gaps),3) if gaps else None,rate_limited=sum(r['status']==429 for r in rows),**sum_api(rows)))
    if out:
        export(out/'pools.csv',table)
        export(out/'by_sender.csv',history)
        export(out/'allocation.csv',plan())
        export(out/'balance.csv',arms)
        export(out/'cadence.csv',cadence(groups))
    return table

def cadence(groups):
    """Include the first gap after a policy change, even if the previous request used another pace."""
    records=[]
    for (period,pool),g in sorted(groups.items()):
        prev=None
        for spacing,parts in groupby(g,lambda x:x['spacing']):
            rs=list(parts)
            gaps=[]
            for r in rs:
                if prev is not None:gaps.append(r['start']-prev['start'])
                prev=r
            backoffs=[y['start']-x['wall_end'] for x,y in zip(g,g[1:]) if x['status']==429 and y in rs]
            if period=='dual':
                assert all(seconds>=299.8 for seconds in backoffs)
            records.append(dict(period=period,pool=pool,spacing=spacing,first=rs[0]['local'],last=rs[-1]['local'],
                 peak=maximum_overlap([(r['start'],r['wall_end']) for r in rs]),
                 min_gap=round(min(gaps),3) if gaps else None,
                 rate_limited=sum(r['status']==429 for r in rs),no_status=sum(r['status'] is None for r in rs),
                 cooldowns=[round(d,3) for d in backoffs],**sum_api(rs)))
    return records

if __name__=='__main__':
    plan()
    print([(r['period'],r['pool'],r['attempts'],r['success'],r['peak'],r['min_gap'],r['rate_limited']) for r in schedule()])

def interruptions(out=None,strict=False):
    """Account for transport errors separately. Enforce identical input and at most two retries."""
    cells=expected()
    cut=min(r['t'] for r in lines(ROOT/'ops'/'decisions.jsonl') if r.get('pool')=='B')
    table=[]
    exhausted={}
    for path,cell in cells.items():
        raw=lines(ROOT/path)
        count=0;pending=[]
        for idx,item in enumerate(raw,1):
            r=item['response']
            step=item.get('step',item.get('stage',1))
            assert step==count+1
            if pending:assert pending[0]['input_sha']==r['input_hash']
            assert len(pending)<3
            if valid(r):
                count+=1
                for incident in pending:
                    incident.update(disposition='recovered',resumed_line=idx,resumed_utc=r['utc'])
                pending=[]
            else:
                payload=r.get('error')
                kind=payload.get('code') if isinstance(payload,dict) else str(payload or 'identity')
                entry=dict(tag=cell['tag'],phase=cell['phase'],model=cell['model'],level=cell['effort'],
                       pool=sender(cell['tag']),period='dual' if datetime.fromisoformat(r['utc']).timestamp()>=cut else 'earlier',
                       path=path,line=idx,step=step,retry=len(pending),utc=r['utc'],status=r.get('status'),
                       reason=kind,seconds=r['seconds'],reported_usage='usage' in r,
                       input_sha=r['input_hash'],disposition='pending',resumed_line=None,resumed_utc=None)
                pending.append(entry);table.append(entry)
        if len(pending)==3:
            for x in pending:x['disposition']='exhausted'
            exhausted[path]=dict(**cell,steps=count,logged=len(raw))
        if strict:
            assert count<=cell['expected']
            assert count==cell['expected'] or path in exhausted,path
    if out:
        export(out/'api_interruptions.csv',table)
        if exhausted:export(out/'unavailable.csv',list(exhausted.values()))
    return table,exhausted
