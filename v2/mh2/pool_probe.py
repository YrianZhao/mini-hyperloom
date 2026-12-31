"""Evidence for a one-setting diagnostic only. Excluded from the scale transfer score."""
from __future__ import annotations
from .scale_cpu import probe,folder
from .host_audit import result
from .host_design import BASE
from .measure import export,lines
from .common import read,digest

def audit(strict=True):
    f=folder('s')
    assert not (f/'design.json').exists()
    original=probe('s')
    other=dict(original,tag='host8diag',static=.68)
    assert read(f/'diag-jobs.json')==[other]
    evidence=read(f/'pool-diagnostic.json')
    assert evidence['tag']==original['tag']
    assert evidence['error']=='RuntimeError: Not enough memory. Please try to increase --mem-fraction-static.'
    assert all(len(v)==64 for v in [evidence['log_sha'],*evidence['modules'].values()])
    records=[]
    for j in (original,other):
        d=BASE/'host'/j['tag']
        if not strict and not (d/'hash.json').exists():return
        rec=read(d/'receipt.json')
        assert j==read(d/'job.json')
        r,items=result(j['tag'])
        status=read(d/'settings.json') if (d/'settings.json').exists() else None
        pressure=lines(d/'pressure.jsonl')
        if j==original:
            assert not r['ok'] and not items and not (d/'groups.jsonl').exists()
            assert rec['exceptions']['Traceback (most recent call last):']==1
            assert digest(rec)==evidence['receipt']
            assert status['mem_fraction_static']==.40
            baseline=status
        else:
            assert r['entered']>records[0]['end']
            if status:assert status==dict(baseline,mem_fraction_static=.68)
            if r['ok']:
                assert r['n']==3 and r['min_available']>=16
                _,reference=result('hostprobe1')
                assert [v['h'] for v in items]==[v['h'] for v in reference]
        records.append(dict(tag=j['tag'],fraction=j.get('static',.40),batch=j['batch'],ok=r['ok'],
                exit=rec.get('exit'),opened='begin' in rec,end=r['end'],correct=r.get('correct'),
                count=len(items),elapsed=r['elapsed'],startup=r.get('startup'),wall=r.get('wall'),
                min_sampled_gib=min(q['available_gib'] for q in pressure) if pressure else None,
                remaining=rec['cleanup']['remaining'],closed=r['port_closed']))
    export(BASE/'report/scale_s_probe.csv',records)
    print('pool probe only',[(r['tag'],r['ok'],r['correct']) for r in records])
    return records
if __name__=='__main__':audit()
