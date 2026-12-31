"""Collect complete benchmark blocks. Cross-engine cells are never spliced across cards."""
import os,sys
from pathlib import Path
from mh2.common import read,digest
from mh2.stage import remember, mapping
from mh2.measure import ROOT
from mh2.bank import freeze_bank

MAIN=('v8a','s8a','v8b','s8b')
CROSS=tuple(t+'x' for t in MAIN)
REPLICATE=('v8c','s8c')
SMALL=('v17a','s17a')
BLOCKS=MAIN+CROSS+REPLICATE+SMALL
PILOT=('p4a','p4b')

def aliases():
    prior=sorted(f.name.removesuffix('-substitutions.json') for f in (ROOT/'plans').glob('*-substitutions.json'))
    return mapping(prior)

def actual(tag):
    replacements=aliases()
    return [(j,replacements.get(j['run'],j['run'])) for p in (tag+'cal',tag)
           for j in read(ROOT/'jobs'/(p+'.json'))['jobs']]

def verify(tag):
    assert tag in BLOCKS
    devices=set()
    n=0
    missing=[]
    records=actual(tag)
    assert len(records)==31
    invalid=read(ROOT/'plans/invalid-launch.json')
    for j,name in records:
        folder=ROOT/'runs'/name
        if not (folder/'receipt.json').exists():
            missing.append(name)
            continue
        assert name not in invalid
        assert dict(read(folder/'job.json'),run=j['run'])==j
        status=read(folder/'cleanup.json')
        if not status['ok']:
            missing.append(name)
            continue
        devices.add(status['device'])
        if j['catalog'].endswith('bank'):n+=1
    assert len(devices)<=1
    if not missing:
        assert n==28 and len(devices)==1
        paired={'a':'b','b':'a'}
        if tag.endswith('x'):
            anchor=('v' if tag[0]=='s' else 's')+tag[1:-1]
            assert read(ROOT/'plans'/(anchor+'-cal.json'))['device'] in devices
        elif tag in MAIN:
            assert read(ROOT/'plans'/(tag+'-batch.json'))['card'] in devices
        elif tag in REPLICATE:
            assert read(ROOT/'plans'/(tag[0]+'8a-batch.json'))['card'] in devices
    return missing

def publish(tag):
    missing=verify(tag)
    if missing:raise ValueError(f'{tag} missing {len(missing)}')
    reps=aliases()
    c=remember(tag+'cal',tag,reps)
    b=freeze_bank(tag,c,replacements=reps)
    assert len(b)==7 and all(len(r['items'])==(4 if k=='id' else 25) for k,r in b.items())
    for part in ('search','sealed'):
        f=read(ROOT/part/(tag+'.json'))
        assert len(f['meta']['source'])==28
        assert f['meta']['device']==c['device']
        assert {row['run'] for block in f['bank'].values() for row in block['items'].values()}==set(f['meta']['source'])
    print(tag,'sealed',digest(b)[:16])

if __name__=='__main__':
    os.umask(0o077)
    for label in sys.argv[1:] or BLOCKS:
        missing=verify(label)
        if missing:print(label,len(missing),'pending')
        else:publish(label)
