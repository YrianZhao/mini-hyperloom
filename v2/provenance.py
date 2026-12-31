"""Read-only checks against registered plans, model fingerprints, and input content."""
from itertools import combinations
from pathlib import Path
from collections import Counter,defaultdict
from mh2.measure import ROOT,check_receipt,export
from mh2.workload import read_pack
from mh2.common import read,digest,write,GPU_STOP
from mh2.stage import packet
from blocks import MAIN,BLOCKS,SMALL,CROSS,REPLICATE,PILOT,actual,aliases
from expansion import LIVE
P=ROOT/'plans'

def verify_plans():
    cards={read(P/(k+'-batch.json'))['card'] for k in MAIN+('v17a',)}
    assert len(cards)==5 and set(read(P/'invalid-launch.json'))<=set(aliases())
    return dict(cards=len(cards),replacements=len(aliases()))

def environment():
    rows=[]
    for tag in MAIN+CROSS+SMALL:
        engine=tag[0]
        env=read(ROOT/'env'/f'{tag}-env-{engine}.json')
        packages=env['packages']
        size='17' if tag in SMALL else '8'
        weights=read(ROOT/'weights'/(size+'.json'))
        version=packages['vllm'] if engine=='v' else read(ROOT/'env'/f'{tag}-resolution-s.json')['sglang']
        assert version==('0.20.2' if engine=='v' else '0.5.11')
        rows.append(dict(tag=tag,engine=engine,version=version,python=env['python'],
                         torch=packages['torch'],size=size,revision=weights['revision']))
    return rows

def inputs():
    # Whole input ID sequences are unique within each evaluated bank and between data splits.
    # Different requests may intentionally share document prefixes.
    hashes=defaultdict(list);rows=[]
    for p in sorted((ROOT/'packets').glob('*/index.json')):
        cat=p.parent.name
        idx=packet(cat);size=idx['spec']['size']
        for batch in idx['batches']:
            f=p.parent/(batch['name']+'.json.gz')
            data=read_pack(f)
            assert data['n']==len(data['requests'])==batch['n'] and digest(data)==batch['digest']
            q=[r['h'] for r in data['requests']]
            assert all(r['h']==digest(r['ids']) for r in data['requests'])
            rows.append(dict(catalog=cat,size=size,batch=batch['name'],kind=batch['kind'],seed=batch['seed'],
                       split=batch['split'],sha=batch['digest'],requests=len(q),unique=len(set(q))))
            if batch['split']!='warm':hashes[size,cat,batch['split'],batch['seed']].extend(q)
    overlaps=[]
    for a,b in combinations(sorted(hashes),2):
        if a[0]!=b[0]:continue
        count=len(set(hashes[a])&set(hashes[b]))
        overlaps.append(dict(size=a[0],a=a[1:],b=b[1:],overlap=count))
    return rows,overlaps

def roles(strict=True):
    # Identify every physical assay used in the score tables. A failed, skipped
    # or excluded launch remains in the intake ledger but has no scoring role.
    names=set()
    detail=[]
    for tag in BLOCKS:
        for j,n in actual(tag):
            if n in names:raise ValueError(n)
            d=ROOT/'runs'/n
            if not (d/'receipt.json').exists():
                if strict:raise ValueError('missing evidence '+n)
                continue
            assert n not in read(P/'invalid-launch.json')
            assert dict(j,run=n)==read(d/'job.json')
            assert read(d/'cleanup.json')['ok']
            names.add(n)
            detail.append(dict(tag=tag,run=n,planned=j['run'],changed_name=n!=j['run'],role='calibration' if j['catalog'].endswith('cal') else 'measurement',
                 device=read(d/'cleanup.json')['device'],receipt=check_receipt(d)))
    if strict:
        assert len(detail)==len(BLOCKS)*31
        assert Counter(r['role'] for r in detail)=={'calibration':36,'measurement':336}
    return detail

def overview(folder=None,strict=False):
    checks=verify_plans()
    env=environment()
    packets,duplicates=inputs()
    detail=roles(strict)
    checks.update(packets=len(packets),between_groups=sum(r['overlap'] for r in duplicates),
        within_batch=sum(r['requests']-r['unique'] for r in packets if r['split']!='warm'),
        assays=len(detail))
    if folder:
        for name,table in [('environment',env),('packets',packets),('overlap',duplicates),('roles',detail)]:
            export(folder/(name+'.csv'),table)
        write(folder/'provenance.json',checks)
    return checks

if __name__=='__main__':print(overview())
