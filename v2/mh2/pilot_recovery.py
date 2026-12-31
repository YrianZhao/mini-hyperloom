"""Read-only pilot ledger and append-only sidecar for delayed receipts. No SSH, GPU or API."""
from __future__ import annotations
import argparse,contextlib,io,os,sys,tarfile,tempfile
from pathlib import Path
from .bundle import SAFE_FILES,unpack
from .common import digest,read
from .measure import ROOT,recheck
from .review import check_payload

CHAINS=('p4a','p4b')
LATE=ROOT/'recovered'

def specs(chain):
    if chain not in CHAINS:raise ValueError('unknown pilot chain')
    plan=read(ROOT/'jobs'/(chain+'.json'))
    assert plan['chain']==chain
    lookup={j['run']:j for j in plan['jobs']}
    assert len(lookup)==len(plan['jobs'])==28
    assert all(n.startswith(chain+'-') and j['size']=='4' for n,j in lookup.items())
    return lookup

def verify(d,j,device):
    assert d.name==j['run'] and not d.is_symlink()
    manifest=read(d/'receipt.json')
    assert {'job.json','cleanup.json'}<=set(manifest)<=SAFE_FILES
    assert {f.name for f in d.iterdir() if f.name!='.DS_Store'}==set(manifest)|{'receipt.json'}
    for f in d.iterdir():
        if f.name=='.DS_Store':continue
        assert not f.is_symlink() and f.is_file()
        check_payload(f,f.read_bytes())
    assert read(d/'job.json')==j
    c,batches=recheck(d)
    if 'start' in c:
        assert c['device']==device
        assert c['release']['processes']['remaining']==0 and c['release']['port_closed']
    return dict(run=d.name,started='start' in c,ok=c['ok'],release=c.get('release',{}).get('clean'),
                timed=sum(x['n'] for x in batches if x['name'].split('-')[1]!='warm'),sha=digest(manifest))

def snapshot(chain):
    jobs=specs(chain)
    old=ROOT/'runs';side=LATE/chain/'runs'
    assert not any(d.is_symlink() for d in (old,LATE,LATE/chain,side))
    assert not side.exists() or set(p.name for p in side.iterdir() if p.name!='.DS_Store')<=set(jobs)
    found={n:old/n for n in jobs if (old/n/'receipt.json').exists()}
    devices={read(p/'cleanup.json')['device'] for p in found.values() if 'start' in read(p/'cleanup.json')}
    device,=devices
    for n in jobs:
        if (side/n).exists():
            assert n not in found,'receipt already present in original'
            found[n]=side/n
    result={n:verify(p,jobs[n],device) for n,p in found.items()}
    return jobs,device,result

def inspect_tar(raw,allowed):
    names=set();total=0;members=set()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r|gz') as tf:
        for entry in tf:
            p=Path(entry.name)
            assert entry.isfile() and str(p)==entry.name
            assert p.parent.parent==Path('runs') and p.parent.name in allowed
            assert p.name in SAFE_FILES|{'receipt.json'} and p not in members
            total+=entry.size
            assert 0<=entry.size<150_000_000 and total<350_000_000
            members.add(p);names.add(p.parent)
    assert names and all(p/'receipt.json' in members for p in names)
    return sorted(names)

def receive(chain,stream):
    jobs,device,done=snapshot(chain)
    raw=stream.read(85_000_001)
    assert 0<len(raw)<=85_000_000
    roots=inspect_tar(raw,set(jobs))
    # A repeat with identical bytes is safe. Stage and check everything before publishing.
    parent=LATE/chain/'runs'
    parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent.parent) as tmp:
        temp=Path(tmp)
        with contextlib.redirect_stdout(io.StringIO()):
            unpack(io.BytesIO(raw),roots,temp)
        for p in roots:
            result=verify(temp/p,jobs[p.name],device)
            if p.name in done:assert result==done[p.name],'conflicting receipt'
        for p in roots:
            if p.name not in done:
                target=parent/p.name
                assert not target.exists() and not target.is_symlink()
                (temp/p).rename(target)
    return sum(p.name not in done for p in roots)

def main():
    if not __debug__:raise SystemExit('requires assertions')
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('chain',choices=CHAINS)
    switch=p.add_mutually_exclusive_group()
    switch.add_argument('--receive',action='store_true',help='read a sanitized mh2.bundle pilot tar.gz from stdin')
    switch.add_argument('--missing',action='store_true',help='print only currently absent run directories')
    a=p.parse_args()
    if a.receive:print('additional receipts',receive(a.chain,sys.stdin.buffer))
    jobs,_,found=snapshot(a.chain)
    if a.missing:
        for k in jobs:
            if k not in found:print('runs/'+k)
    else:
        print(a.chain,'present',len(found),'pending',len(jobs)-len(found),
            'started',sum(r['started'] for r in found.values()),'verified',sum(r['ok'] for r in found.values()),
            'clean',sum(r['release'] is True for r in found.values()),'timed',sum(r['timed'] for r in found.values()))
        for k,v in found.items():
            if (LATE/a.chain/'runs'/k).exists():print('sidecar',k,v['ok'],v['release'],v['sha'])
if __name__=='__main__':main()
