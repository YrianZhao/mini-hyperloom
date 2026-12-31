"""Audit identities, packet provenance and cache isolation from CPU copies only."""
from __future__ import annotations
from collections import Counter,defaultdict
import json,re,gzip,sys
from .common import *
from .measure import ROOT,check_receipt,export
from .workload import LENGTH,OUT,CODES,read_pack,layout,offsets
from .stage import packet

def inspect_packet(idx,folder):
    template=idx['template']
    short=folder.name in ('host17','stress17','fresh17')
    if short:
        if folder.name=='fresh17':from .fresh_pack import specification
        elif folder.name=='stress17':from .stress_pack import specification
        else:from .host_pack import specification
        assert specification()==idx['spec']
    names=set();n=0;prefixes={}
    by_token=Counter()
    group_refs={}
    for x in idx['batches']:
        name=x['name'];kind=x['kind']
        assert name not in names
        names.add(name)
        raw=read_pack(folder/(name+'.json.gz'))
        assert raw['size']==idx['spec']['size'] and raw['name']==name
        assert x['digest']==digest(raw)
        shots=raw['requests']
        assert len(shots)==x['n']==raw['n']
        assert [u['id'] for u in shots]==list(range(len(shots)))
        assert len(set(u['truth'] for u in shots))==len(shots)
        assert [u['offset'] for u in shots]==offsets(kind,x['n'],x.get('rate',0))
        heads=defaultdict(set)
        for u in shots:
            ids=u['ids']
            assert u['h']==digest(ids)
            assert all(isinstance(x,int) and 0<=x<300000 for x in ids)
            k=u['kind'];count=CODES[k]
            assert len(ids)==(256 if short and k=='P' else LENGTH[k]) and u['max_tokens']==OUT[k]
            pieces=u['truth'].split(',')
            assert len(pieces)==count and all(re.fullmatch('[0-9]{6}',a) for a in pieces)
            by_token[len(ids)]+=1
            # The very first full 16-token cache block is unique to a batch.
            head=tuple(ids[:16])
            assert prefixes.setdefault(head,name)==name
            if kind in ('shared','scatter','distinct'):
                heads[tuple(ids[:160 if short else 1408])].add(u['group'] if kind!='distinct' else u['id'])
            n+=1
        if kind in ('shared','scatter'):
            assert len(heads)==len(shots)//4 and all(len(gs)==1 for gs in heads.values())
            assert all(i==4 for i in Counter(s['group'] for s in shots).values())
        elif kind=='distinct':assert len(heads)==len(shots)
        if kind in ('steady','burst'):
            k=x['split'],x['seed']
            design=[(u['id'],u['kind'],u['truth']) for u in shots]
            assert group_refs.setdefault(k,design)==design
    assert len(names)==len(idx['spec']['jobs'])
    return dict(catalog=folder.name,model=MODEL[idx['spec']['size']],n=n,batches=len(names),
           tokens=sum(k*v for k,v in by_token.items()),length_counts=dict(by_token),unique_heads=len(prefixes),
           generator=idx['generator'],template=template,index=digest(idx),receipt=check_receipt(folder))

def versions():
    files=defaultdict(dict)
    for f in sorted(Path('mh2').glob('*.py'))+sorted((ROOT/'history').glob('*/mh2/*.py')):
        sha=digest(f.read_bytes())
        files[f.stem].setdefault(sha,str(f))
    return files

def audit():
    scripts=versions()
    rows=[]
    for f in sorted((ROOT/'packets').glob('*/receipt.json')):
        d=f.parent
        x=packet(d.name)
        assert x['generator'] in scripts['workload'],d
        inspected=inspect_packet(x,d)
        inspected['generator_file']=scripts['workload'][x['generator']]
        rows.append(inspected)
    export(ROOT/'report'/'packet_lineage.csv',rows)
    catalog={r['catalog']:r for r in rows}
    results=[]
    for r in sorted((ROOT/'runs').glob('*/receipt.json')):
        d=r.parent;check_receipt(d)
        j=read(d/'job.json');c=read(d/'cleanup.json')
        assert j['index_sha']==catalog[j['catalog']]['index']
        pin=read(ROOT/'weights'/(j['size']+'.json'))
        assert pin['name']==MODEL[j['size']]
        weight_checks=[]
        for f in sorted((ROOT/'env').glob('*-weights-'+j['size']+'.json')):
            note=read(f)
            assert note['manifest']==digest(pin)
            assert note['files']=={k:v['sha256'] for k,v in pin['files'].items()}
            weight_checks.append(f.name)
        local=d/'manifest.json'
        evidence={}
        if local.exists():
            med=read(local)
            assert med['weights']==digest(pin)
            for key,h in med['codes'].items():
                assert h in scripts[key],(d,key,h[:8])
                evidence[key]=scripts[key][h]
            if med['adaptation']:
                assert any(read(f)==med['adaptation'] for f in list((ROOT/'env').glob('*-compat-*.json'))+
                           list((ROOT/'env').glob('*-legacy.json')))
        results.append(dict(run=d.name,packet=j['catalog'],packet_index=j['index_sha'],model=pin['name'],
            weight_spec_sha=digest(pin),verified_download_receipts=weight_checks,
            process_code_manifest=local.exists(),matched_files=evidence,
            engine=j['engine'],job_sha=digest(j),launch=c.get('start'),success=c['ok']))
    export(ROOT/'report'/'run_lineage.csv',results)
    print('verified packets',len(rows),'packet rows',sum(v['n'] for v in rows),'attempts',len(results),
          'per-start code manifests',sum(x['process_code_manifest'] for x in results))
    return rows,results

if __name__=='__main__':audit()
