"""Pre-register launch order, data digests and independent calibration for each arm."""
import os
from mh2.common import read,write,digest,start_ok,GPU_STOP,TERMINATE
from mh2.stage import packet,plan,calplan
from mh2.design import chain,job,persist
from mh2.measure import ROOT
from mh2.workload import read_pack
from pathlib import Path

def build(engine,letter):
    label=engine+'8'+letter
    smoke=job(label+'-smoke1',packet('smoke8'),engine,0,0,timeout=840)
    cal=calplan(engine,'8',seconds=540,tag=label+'cal')
    full=plan(engine,'8',letter,seconds=660)
    searches=[j for section in ('start','extend') for j in read(ROOT/'jobs'/(label+section+'.json'))['jobs']]
    assert len(searches)==28 and sorted(j['run'] for j in searches)==sorted(j['run'] for j in full['jobs'])
    jobs=[smoke]+cal['jobs']+searches
    assert len(jobs)==32 and all(start_ok(j['timeout']) for j in jobs)
    return chain(label+'all',jobs)

if __name__=='__main__':
    os.umask(0o077)
    for cat in ['corebank','corecal','smoke8','live8pack']:
        idx=packet(cat)
        for b in idx['batches']:
            assert digest(read_pack(ROOT/'packets'/cat/(b['name']+'.json.gz')))==b['digest']
    assert GPU_STOP==1798676700 and TERMINATE==1798677000 and not start_ok(900,GPU_STOP-910)
    out={e+'8'+l:digest(build(e,l)) for e in 'vs' for l in 'ab'}
    persist('night/plans/30-freeze.json',dict(queues=out,cutoff=GPU_STOP,registration=digest(Path('night/plans/30-本轮登记.md').read_bytes())))
    print(out)
