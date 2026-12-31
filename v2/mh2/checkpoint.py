"""Per-job ledger. A missing receipt never implies a failed or idle server."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
from collections import Counter,defaultdict
from .measure import ROOT,export,read,write,check_receipt,digest,lines
from .common import stamp
from .inventory import local

def provenance():
    specs={};chains=defaultdict(list)
    for p in sorted((ROOT/'jobs').glob('*.json')):
        cfg=read(p)
        if 'run' in cfg:cfg={'chain':cfg['run'],'jobs':[cfg]}
        assert p.stem==cfg['chain']
        for job in cfg['jobs']:
            label=job['run']
            assert job==specs.setdefault(label,job)
            chains[label].append(cfg['chain'])
    seen={}
    for p in sorted((ROOT/'runs').glob('*/receipt.json')):
        check_receipt(p.parent)
        run=p.parent.name
        job=read(p.parent/'job.json')
        assert run in specs and specs[run]==job,run
        seen[run]=read(p.parent/'cleanup.json')
    rows=[]
    for run,job in specs.items():
        status=seen.get(run)
        if not status:slot='no_local_receipt'
        elif status['ok']:slot='verified_success'
        elif status.get('start'):slot='started_failure'
        else:slot='not_started'
        rows.append(dict(run=run,plans=chains[run],engine=job['engine'],size=job['size'],
                   catalog=job['catalog'],profile=job['profile'],status=slot,
                   expected_batches=len(job['batches']),timeout=job['timeout'],job_digest=digest(job),
                   observed_finish=local(status.get('finished')) if status else None,
                   release=(status.get('release') or {}).get('clean') if status else None,
                   note=status.get('error') if status else None))
    return rows

def status(out=None):
    rows=provenance()
    counters=defaultdict(Counter)
    for r in rows:
        for plan in r['plans']:counters[plan][r['status']]+=1
    blocks=[]
    for name,v in sorted(counters.items()):
        blocks.append(dict(plan=name,n=sum(v.values()),**{k:v[k] for k in ('verified_success','started_failure','not_started','no_local_receipt')}))
    episodes=[]
    for kind in ('agent','portfolio','diagnosis','triage','cache','wave','crossover'):
        for f in sorted((ROOT/'api'/kind).glob('*/*.jsonl')):
            records=lines(f)
            complete=f.with_suffix('.frozen.json').exists()
            episodes.append(dict(family=kind,catalog=f.parent.name,session=f.stem,attempts=len(records),
                    accepted_attempts=sum(bool(r['response'].get('status')==200 and r['response'].get('actual')==r['response']['model']
                        and not r['response'].get('error')) for r in records),
                    frozen=complete,journal_sha=digest(records)))
    if out:
        export(out/'queue.csv',rows)
        export(out/'queue_by_plan.csv',blocks)
        export(out/'sessions.csv',episodes)
    summary=dict(completed=sum(x['frozen'] for x in episodes),unfinished=sum(not x['frozen'] for x in episodes),local_runs=Counter(r['status'] for r in rows))
    print('evidence',dict(summary['local_runs']),'frozen sessions',summary['completed'],'unfinished',summary['unfinished'])
    return blocks,episodes

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    a=parser.parse_args()
    rows,items=status(ROOT/'report' if a.write else None)
    for r in rows:
        print(r['plan'],r['verified_success'],'of',r['n'],'missing receipt',r['no_local_receipt'])
