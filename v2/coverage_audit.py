"""Expected API matrix, successful returns, missing cells and stale-input detection."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import os,sys
from blocks import MAIN,REPLICATE,SMALL,PILOT,BLOCKS
from expansion import CAPPED,MENUS,REPLAY,LIVE
from mh2.inventory import api_rows,sum_api,log_files
from mh2.measure import ROOT,lines,export
from mh2.common import read,digest,write
from mh2.zhipu import MODELS,LEVELS
from mh2.portfolio import pathname
from mh2.agent_run import logfile
from decisions import MAIN as TASKS,FOLLOW

def expected():
    cells={}
    def put(tag,task,m,l,mode,cap,path,phase):
        f=str(path.relative_to(ROOT))
        assert f not in cells
        cells[f]=dict(tag=tag,task=task,model=m,effort=l,mode=mode,expected=cap,phase=phase,path=f)
    for tag in REPLAY:
        tasks=TASKS+FOLLOW if tag in MAIN else TASKS
        for t,m in product(tasks,MODELS):
            cap=3 if tag in CAPPED or t=='id' else 4 if tag in PILOT else 6
            options=[('high','adaptive','main' if t in TASKS else 'extra')]
            if tag in MAIN and t in TASKS:options+=[('high',k,k) for k in ('delayed','batch')]
            if tag in MAIN+CAPPED and t in TASKS:options+=[(l,'adaptive','effort') for l in ('low','max')]
            for l,mode,phase in options:
                put(tag,t,m,l,mode,1 if mode=='batch' else cap+1,logfile(tag,t,m,l,mode),phase)
        if tag not in MAIN+SMALL+REPLICATE+PILOT:continue
        for regime,m,l in product(('one','shifts'),MODELS,LEVELS if tag in MAIN else ('high',)):
            put(tag,regime,m,l,'plan',3,pathname(tag,regime,m,l),'plan' if l=='high' else 'plan-effort')
    for tag,m,i in product(LIVE,MODELS,range(1,5)):
        p=ROOT/'live'/tag/f'api-{m}-{i}.jsonl'
        put(tag,'docs',m,'high','live',1,p,'live'+str(i))
    return cells

def audit(folder=None,strict=False):
    cells=expected()
    total=sum(c['expected'] for c in cells.values())
    raw=api_rows(strict=strict)
    entries=defaultdict(list)
    for item in raw:
        p=item['path']
        assert p in cells,p
        x=cells[p]
        assert x['model']==item['model'] and x['effort']==item['effort'] and item['limit']==4800
        if item['valid_response']:assert item['actual']==item['model']
        entries[p].append(item)
    if strict:
        assert len(raw)<=4000 and sum_api(raw)['est_credits']<=8000
        assert sum_api(raw)['duplicates']==0
    parts=defaultdict(list)
    for p,row in cells.items():
        q=ROOT/p
        freeze=(q.parent/('round'+row['phase'][-1]+'.json')) if row['mode']=='live' else q.with_suffix('.frozen.json')
        a=entries.get(p,[])
        n=sum(r['valid_response'] for r in a)
        success=freeze.exists() and n==row['expected']
        if strict:
            assert n<=row['expected'] and (n==row['expected'])==freeze.exists(),p
            if n and row['mode']!='live':
                tag=row['tag']
                actual=read(ROOT/'search'/(tag+'.json'))['meta']['source']
                if tag not in PILOT:
                    assert max(read(ROOT/'runs'/run/'cleanup.json')['freed'] for run in actual)<=a[0]['start']+5
        row.update(frozen=freeze.exists(),returns=n,attempts=len(a),complete=success,
                   estimated=sum(r['est_credits'] or 0 for r in a),
                   tokens=sum(r['total'] or 0 for r in a),truncations=sum(r['finish']=='length' for r in a))
        parts[row['tag'],row['phase']].append(row)
    rows=[]
    for (tag,phase),group in sorted(parts.items()):
        d=dict(tag=tag,phase=phase,sessions=len(group),complete=sum(r['complete'] for r in group))
        d.update({k:sum(r[k] for r in group) for k in ('expected','attempts','returns','truncations','tokens','estimated')})
        rows.append(d)
    assert sum(r['attempts'] for r in rows)==len(raw)
    if folder:
        export(folder/'expected.csv',list(cells.values()))
        export(folder/'coverage.csv',rows)
    return rows

def report(rows):
    pending=[q for q in rows if q['complete']<q['sessions']]
    print('frozen/target',sum(q['complete'] for q in rows),sum(q['sessions'] for q in rows),
          'successful slots/target',sum(q['returns'] for q in rows),sum(q['expected'] for q in rows),
          'actual calls',sum(q['attempts'] for q in rows))
    print('pending phases',dict(Counter(q['phase'] for q in pending)))
    print('open',[(q['tag'],q['phase'],q['returns'],q['expected']) for q in pending if q['attempts']])

if __name__=='__main__':
    os.umask(0o077)
    report(audit(strict='--strict' in sys.argv))
