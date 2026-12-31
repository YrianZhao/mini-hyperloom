"""Local evidence inventory. No network. 'status' deliberately omits holdout scores."""
from __future__ import annotations
import argparse,time,os,sys
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime,timezone,timedelta
from .measure import ROOT,read,write,lines,recheck,export,summarise,check_receipt,digest
from .common import GPU_STOP,API_STOP,TERMINATE,LOCAL_STOP
from .arc_audit import usage

CN=timezone(timedelta(hours=8))
def local(epoch):return datetime.fromtimestamp(epoch,CN).strftime('%Y-%m-%d %H:%M:%S') if epoch else None

def log_files():
    for f in sorted((ROOT/'api').rglob('*.jsonl')):
        name=f.relative_to(ROOT/'api').parts
        if name[0]=='agent':family='calibration' if name[1].startswith('fixture') else 'agent'
        elif name[0]=='portfolio':family='portfolio'
        elif name[0] in ('triage','cache','wave','crossover'):family=name[0]
        elif name[0]=='diagnosis':family='diagnosis'
        else:family=f.stem
        yield family,f
    for f in sorted((ROOT/'live').glob('*/api-*.jsonl')):
        yield 'live',f
    for f in sorted((ROOT/'stress').glob('*/api-*.jsonl')):
        yield 'cpu_stress',f
    for k in ('hostlive','hostvlive'):
        for f in sorted((ROOT/k).glob('api-*.jsonl')):
            yield 'cpu_live',f
def api_rows(strict=True):
    result=[];seen=set()
    for family,f in log_files():
        for i,s in enumerate(f.read_text().splitlines(),1):
            if not s.strip():continue
            try:line=__import__('json').loads(s)
            except ValueError:
                if strict:raise
                continue
            r=line.get('response',line)
            if not isinstance(r,dict) or 'model' not in r:raise ValueError(f)
            u=usage(r)
            good=r.get('status')==200 and r.get('actual')==r['model'] and not r.get('error')
            id_hash=digest(str(r['receipt']).encode()) if r.get('receipt') else None
            repeated=id_hash in seen and id_hash is not None
            seen.add(id_hash)
            start=datetime.fromisoformat(r['utc']).timestamp()
            saved=line.get('recorded') or line.get('received')
            wall_end=datetime.fromisoformat(saved).timestamp() if saved else start+(u.get('seconds') or 0)
            if strict:
                assert start<=wall_end<API_STOP+1
                if good and u['total'] is not None:
                    assert u['total']==u['prompt']+u['completion']
                    assert (u['reasoning'] or 0)<=u['completion']
            result.append(dict(group=family,path=str(f.relative_to(ROOT)),line=i,local=local(start),
                  model=r['model'],actual=r.get('actual'),effort=r['effort'],step=line.get('step') or line.get('stage'),
                  status=r.get('status'),valid_response=int(good),finish=r.get('finish'),
                  tools=len(r.get('tools') or []),limit=r['max_tokens'],receipt_hash=id_hash,duplicate_receipt=repeated,
                  start=start,wall_end=wall_end,wall_stamp=bool(saved),**u))
    return result
def sum_api(rows):
    return dict(attempts=len(rows),success=sum(v['valid_response'] for v in rows),
        length=sum(v['finish']=='length' for v in rows),unknown_usage=sum(v['total'] is None for v in rows),
        duplicates=sum(v['duplicate_receipt'] for v in rows),
        **{k:round(sum(x[k] or 0 for x in rows),4) for k in ('total','prompt','completion','reasoning','cached','est_credits','seconds')})
def api_groups(rows,keys):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    return [{**dict(zip(keys,k)),**sum_api(v)} for k,v in sorted(groups.items())]
def group_of(tag):
    if tag.startswith('smoke') or 'probe-try' in tag or '-smoke' in tag:return 'smoke'
    if 'cal' in tag:return 'calibration'
    if 'live' in tag:return 'live'
    if tag.startswith('bridge'):return 'bridge'
    return 'bank'

def gpu_rows(full=False):
    index=[];all_batches=[]
    dirs=sorted(p.parent for p in (ROOT/'runs').glob('*/receipt.json'))
    if full:
        for d in (ROOT/'packets').glob('*/receipt.json'):check_receipt(d.parent)
    for p in dirs:
        if full:c,bs=recheck(p,True,accounting_only=True)
        else:
            c=read(p/'cleanup.json')
            bs=lines(p/'batches.jsonl') if c['ok'] else []
        job=read(p/'job.json')
        rel=c['release']
        started=bool(c.get('start'))
        rows=lines(p/'checks.jsonl')
        gpu=c.get('device')
        phases=Counter(x['phase'] for x in rows)
        check_count=sum(phases[k] for k in ['idle1','idle2','idle3','launch'])
        resp=read(p/'ready.json') if (p/'ready.json').exists() else {}
        stats=dict(run=p.name,group=group_of(p.name),engine=job['engine'],size=job['size'],
                   catalog=job['catalog'],card=gpu,profile=job['profile'],received=local(c['entered']),
                   started=int(started),started_at=local(c.get('start')),freed_at=local(c.get('freed')),
                   runtime_s=rel.get('runtime',0),startup_s=resp.get('startup'),ready_checks=check_count,
                   launch_mem=next((x['used'] for x in rows if x['phase']=='launch'),None),
                   last_mem=rows[-1]['used'] if rows else None,clean=rel.get('clean'),port_closed=rel.get('port_closed'),
                   own_remaining=rel.get('processes',{}).get('remaining'),forced=rel.get('processes',{}).get('forced'),
                   peak_nvml_mib=(c.get('monitor') or {}).get('peak_mib'),ok=int(c['ok']),error=c.get('error'),
                   batches=len(bs),expected=len(job['batches']),warm=0,timed=0,
                   source=digest(read(p/'receipt.json')),begin=c.get('start'),end=c.get('freed'))
        if started and full:
            assert c['start']+job['timeout']<GPU_STOP and c['freed']<TERMINATE
        for b in bs:
            kind,part,seed=b['name'].split('-')
            stats['warm' if part=='warm' else 'timed']+=b['n']
            if full:
                record=dict(run=p.name,size=job['size'],engine=job['engine'],profile=job['profile'],
                      client=b['q'],batch=b['name'],kind=kind,split=part,seed=seed,cap=b['cap'],
                      policy=b['policy'],origin=b['batch_sha'],delivered=local(b['launched']))
                all_batches.append(dict(**record,**summarise(b)))
        index.append(stats)
    return sorted(index,key=lambda r:r['received']),all_batches
def sum_gpu(rows):
    cards=sorted(set(r['card'] for r in rows if r['started']))
    cost=sum(x['runtime_s'] for x in rows)
    intervals=sorted((r['begin'],r['end']) for r in rows if r['begin'] is not None and r['end'])
    for card in cards:
        ordered=sorted((r['begin'],r['end']) for r in rows if r['card']==card and r['begin'])
        assert all(a[1]<=b[0] for a,b in zip(ordered,ordered[1:]))
    wall=0;last=0
    for a,b in intervals:
        wall+=max(0,b-max(a,last));last=max(b,last)
    return dict(records=len(rows),starts=len(intervals),good=sum(x['ok'] for x in rows),
                good_clean=sum(x['clean'] is True for x in rows),skipped=sum(not r['started'] for r in rows),
                failures=sum(r['started'] and not r['ok'] for r in rows),
                timed=sum(x['timed'] for x in rows),warm=sum(x['warm'] for x in rows),
                batches=sum(x['batches'] for x in rows),n_cards=len(cards),card_seconds=round(cost,3),
                card_hours=round(cost/3600,5),union_s=round(wall,3),
                first=local(intervals[0][0]) if intervals else None,last=local(last))
def audit(full=False,output=True):
    api=api_rows(full)
    gpu,batches=gpu_rows(full)
    rep=ROOT/'report'
    a=sum_api(api);g=sum_gpu(gpu)
    if output:
        export(rep/'gpu_runs.csv',gpu)
        export(rep/'api_usage.csv',api)
        export(rep/'api_groups.csv',api_groups(api,['group','model','effort']))
        export(rep/'api_totals.csv',api_groups(api,['group']))
        if full:export(rep/'gpu_batches.csv',batches)
        write(rep/'totals.json',dict(asof=local(time.time()),gpu=g,api=a,full=full))
    print('GPU',g)
    print('API',a)
    return g,a

if __name__=='__main__':
    os.umask(0o077)
    opts=argparse.ArgumentParser()
    opts.add_argument('--full',action='store_true')
    opts.add_argument('--no-write',action='store_true')
    args=opts.parse_args()
    audit(args.full,not args.no_write)
