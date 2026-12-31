"""Continue only a fixed, pre-hashed list of experiment stages on one local card.

All admission checks remain per service. A failed predecessor ends the entire
batch. Nothing is resubmitted and no attempt is made to reconnect or acquire
another device. This process has no network or API responsibilities.
"""
from pathlib import Path
import os,sys,time,signal,subprocess,re
from mh2.common import read,digest,stamp,row,GPU_STOP,start_ok

HALT=False
def cancelled(sig,fr):
    global HALT
    HALT=True

def parse(entries,expected):
    if len(entries)>len(expected)*2:raise ValueError('extra events')
    for i,d in enumerate(entries):
        if d['run']!=expected[i//2] or d['stage']!=('admit','return')[i%2]:raise ValueError('event order')
        if i%2 and d['exit']!=0:return 'failed'
    return 'done' if len(entries)==2*len(expected) else 'active'

def check(label,config,device):
    f=Path('logs')/(label+'.events')
    if not f.is_file():return 'missing'
    log=f.read_bytes().splitlines(keepends=True)
    import json
    entries=[json.loads(line) for line in log if line.endswith(b'\n')]
    state=parse(entries,[j['run'] for j in config['jobs']])
    if state=='done':
        for j in config['jobs']:
            folder=Path('runs')/j['run']
            assert read(folder/'job.json')==j
            c=read(folder/'cleanup.json')
            assert c['device']==device and c['ok'] and c['release']['clean']
            assert c['release']['port_closed'] and not c['release']['processes']['remaining']
    return state

def run(f):
    os.umask(0o077)
    assert __debug__ and f.is_file() and not f.is_symlink()
    cfg=read(f)
    log=Path('logs')/(f.stem+'.batch')
    assert all(re.fullmatch('[a-z0-9-]+',s['chain']) for s in cfg['parts'])
    assert 1<=len(cfg['parts'])<=5 and cfg['deadline']==GPU_STOP
    for sig in (signal.SIGINT,signal.SIGHUP,signal.SIGTERM):signal.signal(sig,cancelled)
    deadline=time.monotonic()+max(0,GPU_STOP-time.time())
    def stopped():return HALT or Path('STOP').exists() or time.time()>=GPU_STOP or time.monotonic()>=deadline
    def note(what):row(log,dict(t=stamp(),stage=what,chain=label))
    for i,part in enumerate(cfg['parts']):
        label=part['chain']
        plan=read('night/jobs/'+label+'.json')
        assert digest(plan)==part['sha'] and label==plan['chain']
        if i==0:
            note('following')
            # A missing parent, failed admission, or externally stopped job is terminal.
            end=time.monotonic()+min(5*3600,max(0,GPU_STOP-time.time()))
            while not stopped() and time.monotonic()<end:
                status=check(label,plan,cfg['card'])
                if status=='done':break
                if status!='active':note(status);return 2
                time.sleep(4)
            else:note('expired');return 3
        else:
            if stopped() or not start_ok(plan['jobs'][0]['timeout']):note('expired');return 3
            assert not (Path('logs')/(label+'.events')).exists()
            assert all(not (Path('runs')/j['run']).exists() for j in plan['jobs'])
            assert all(read('logs/weights-'+j['size']+'.json')['manifest']==digest(read('night/weights/'+j['size']+'.json')) for j in plan['jobs'])
            from mh2.guard import only_device
            assert digest(only_device())[:16]==cfg['card']
            assert digest(Path('mh2/guard.py').read_bytes())==cfg['guard']
            assert digest(Path('launch.sh').read_bytes())==cfg['launcher']
            note('begin')
            with (Path('logs')/(label+'.ctl')).open('xb') as fp:
                p=subprocess.Popen(['bash','launch.sh',label],stdin=subprocess.DEVNULL,
                                    stdout=fp,stderr=subprocess.STDOUT)
                signaled=False
                while p.poll() is None:
                    if stopped() and not signaled:
                        p.terminate()
                        signaled=True
                    time.sleep(.7)
            if p.returncode or check(label,plan,cfg['card'])!='done':
                note('failed')
                return 2
        note('complete')
    return 0

if __name__=='__main__':sys.exit(run(Path(sys.argv[1])))
