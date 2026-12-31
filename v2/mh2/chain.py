"""Finite, serial job list. Stops on the first interruption, conflict or invalid result."""
from __future__ import annotations
import os,signal,sys,time,subprocess as sp
from pathlib import Path
from .common import *

HALT=False
def interrupt(sig,frame):
    global HALT
    HALT=True
def run(chain_path):
    os.umask(0o077)
    for s in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(s,interrupt)
    cfg=read(chain_path)
    label=cfg['chain']
    assert label==Path(chain_path).stem and not Path('STOP').exists()
    log=Path('logs')/(label+'.events')
    for j in cfg['jobs']:
        run=j['run']
        out=Path('runs')/run
        args=Path('tmp')/(run+'.json')
        if out.exists():
            if (out/'cleanup.json').exists() and read(out/'cleanup.json')['ok'] and read(out/'job.json')==j:
                row(log,dict(t=stamp(),stage='already_done',run=run))
                continue
            raise RuntimeError('new attempt label required')
        if HALT or Path('STOP').exists() or not start_ok(j['timeout']):
            row(log,dict(t=stamp(),stage='not_admitted',run=run))
            return 3
        assert not args.exists()
        write(args,j)
        row(log,dict(t=stamp(),stage='admit',run=run,planned_seconds=j['timeout']))
        print(stamp(),'admit',run,flush=True)
        with (Path('logs')/(run+'.txt')).open('xb') as logf:
            p=sp.Popen([sys.executable,'-B','-m','mh2.guard',str(args)],stdin=sp.DEVNULL,
                        stdout=logf,stderr=sp.STDOUT)
            deadline=min(time.time()+j['timeout']+42,GPU_STOP)
            sent=False
            while p.poll() is None:
                if not sent and (HALT or time.time()>=deadline or Path('STOP').exists()):
                    sent=True
                    p.terminate()
                time.sleep(.5)
        row(log,dict(t=stamp(),stage='return',run=run,exit=p.returncode))
        if p.returncode!=0 or not read(out/'cleanup.json')['ok']:
            print(stamp(),'stopped',run,flush=True)
            return 2
        print(stamp(),'released',run,flush=True)
    print(stamp(),'end',label,flush=True)
    return 0
if __name__=='__main__':sys.exit(run(sys.argv[1]))
