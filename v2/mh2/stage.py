"""Local finite job preparation. No credentials, remote commands or launches."""
from __future__ import annotations
import argparse,re,sys,statistics
from pathlib import Path
from .common import *
from .measure import ROOT,check_receipt,recheck
from .bank import action_set,build_jobs,calibration,freeze_bank
from .design import calibration as calibrate,chain,job,persist

CAT={'8':'core','17':'small','7c':'bridge'}
def compact():
    return [(0,q) for q in range(4)]+[(p,q) for p in (1,3,4) for q in range(1,5)]
def packet(cat):
    base=ROOT/'packets'/cat
    check_receipt(base)
    idx=read(base/'index.json')
    assert idx['spec']==read(ROOT/'plans'/(cat+'.json'))
    return idx
def smokes(engine,size,attempt=1,seconds=550):
    idx=packet('smoke'+size)
    label=f'{engine}{size}probe{attempt}'
    run=f'{engine}{size}probe-try{attempt}'
    return chain(label,[job(run,idx,engine,0,0,timeout=seconds)])
def calplan(engine,size,seconds=480,tag=None):
    index=packet(CAT[size]+'cal')
    seeds=sorted({b['seed'] for b in index['batches'] if b['split']=='cal'})
    assert len(seeds)==3
    return calibrate(tag or engine+size+'cal',index,engine,seeds,seconds)
def passed(j):
    folder=ROOT/'runs'/j['run']
    if not (folder/'receipt.json').exists():return None
    check_receipt(folder)
    assert read(folder/'job.json')==j
    return read(folder/'cleanup.json')['ok']
def retry(prev,new):
    """Only retries interrupted physical steps under fresh names. No result resampling."""
    assert re.fullmatch('[a-z0-9-]{2,30}',new) and new!=prev
    prevq=read(ROOT/'jobs'/(prev+'.json'))
    jobs=[];swaps={}
    for i,j in enumerate(prevq['jobs']):
        state=passed(j)
        if state is True:continue
        if state is None:jobs.append(j);continue
        note=read(ROOT/'runs'/j['run']/'cleanup.json')
        if 'start' in note:
            assert note['release']['processes']['remaining']==0 and note['release']['port_closed']
            if not any(s in str(note.get('error','')) for s in ('resource conflict','requires cleanup check','InterruptedError')):
                raise ValueError('non-external failure, inspect separately')
        changed=j['run']+'-'+new
        assert len(changed)<=70
        swaps[j['run']]=changed
        jobs.append(dict(j,run=changed))
    if not jobs:raise ValueError('all complete')
    assert swaps,'no failed attempts in this local receipt set'
    persist(ROOT/'plans'/(new+'-substitutions.json'),dict(prior=prev,attempt=new,replacements=swaps))
    return chain(new,jobs)

def mapping(names=()):
    reps={}
    for name in names:
        rec=read(ROOT/'plans'/(name+'-substitutions.json'))
        for key,value in rec['replacements'].items():
            for old,previous in list(reps.items()):
                if previous==key:reps[old]=value
            reps[key]=value
    return reps

def remember(cal,tag,reps=None):
    caljobs=read(ROOT/'jobs'/(cal+'.json'))['jobs']
    for b in caljobs:
        actual=(reps or {}).get(b['run'],b['run'])
        assert dict(read(ROOT/'runs'/actual/'job.json'),run=b['run'])==b
    hist=calibration([(reps or {}).get(j['run'],j['run']) for j in caljobs])
    assert len(hist['scenarios'])==7
    persist(ROOT/'plans'/(tag+'-cal.json'),hist)
    return hist

def plan(engine,size,instance,seconds=540,cal=None,reps=None):
    assert instance in ('a','b','c')
    cat=CAT[size]+'bank'
    master=packet(cat)
    def unique(part):return sorted({b['seed'] for b in master['batches'] if b['split']==part})
    idx='abc'.index(instance)
    if idx>=len(unique('search')) or idx>=len(unique('test')):raise ValueError('instance not provided')
    pair=(unique('search')[idx],unique('test')[idx])
    assert pair[0]!=pair[1]
    tag=f'{engine}{size}{instance}'
    if cal:remember(cal,tag,reps)
    # The full plan exists before splitting. No ordering depends on test scores.
    order=82000+100*int(size.strip('c'))+idx*2+int(engine=='s')
    data=build_jobs(tag,cat,engine,pair,order=order,timeout=seconds)
    def primary(j):
        p=j['profile']
        qs=set(b['q'] for b in j['batches'][1:])
        assert len(qs)==1
        return (p,qs.pop()) in compact()
    first=[j for j in data['jobs'] if primary(j)]
    rest=[j for j in data['jobs'] if not primary(j)]
    assert len(first)==16 and len(rest)==12
    assert sum(len(j['batches'])-1 for j in data['jobs'])==308
    chain(tag+'start',first)
    chain(tag+'extend',rest)
    return data

def freeze(tag,small=False,swaps=()):
    hist=read(ROOT/'plans'/(tag+'-cal.json'))
    reps=mapping(swaps)
    subset=None
    key=tag
    if small:
        subset={j['run'] for j in read(ROOT/'jobs'/(tag+'start.json'))['jobs']}
        key+='k'
    x=freeze_bank(tag,hist,chosen=subset,alias=key,replacements=reps)
    assert set(x)==set(FAMILIES)
    assert all(len(x[k]['items'])==(4 if k=='id' else 13 if small else 25) for k in FAMILIES)
    return key

def main(args):
    if args.action=='smoke':z=smokes(args.engine,args.size,args.attempt,args.timeout or 550)
    elif args.action=='cal':z=calplan(args.engine,args.size,args.timeout or 480)
    elif args.action=='bank':
        z=plan(args.engine,args.size,args.instance,args.timeout or 540,args.cal,mapping(args.swaps))
    elif args.action=='retry':
        assert args.prior and args.retry_name
        z=retry(args.prior,args.retry_name)
    elif args.action=='freeze':
        label=args.engine+args.size+args.instance
        if args.cal:remember(args.cal,label,mapping(args.swaps))
        print('frozen',freeze(label,args.small,args.swaps));return
    print('local manifest',z['chain'],'jobs',len(z['jobs']),'timed batches',sum(len(v['batches'])-1 for v in z['jobs']),digest(z)[:16])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['smoke','cal','bank','retry','freeze'])
    p.add_argument('--size',choices=list(CAT),default='8')
    p.add_argument('--engine',choices=['s','v'],default='s')
    p.add_argument('--instance',choices=['a','b','c'],default='a')
    p.add_argument('--attempt',type=int,default=1)
    p.add_argument('--timeout',type=int)
    p.add_argument('--small',action='store_true')
    p.add_argument('--cal');p.add_argument('--prior');p.add_argument('--retry-name')
    p.add_argument('--swaps',nargs='*',default=[])
    main(p.parse_args())
