"""Local, bounded decision runner. Input is a named experimental condition.
The key is entered once via an echo-disabled terminal, never sent to a GPU host.
"""
from pathlib import Path
import contextlib, getpass, os, signal, sys, time, io, re,threading
from types import SimpleNamespace as Args
from mh2 import agent_run, portfolio, live
from mh2.common import API_STOP, read, digest, row
from mh2.inventory import api_rows
from mh2.arc_run import credits
from mh2.zhipu import MODELS,invoke as transport
from mh2.episode import TASKS
from mh2.measure import lines

MAIN=('docs','traffic','shared','burst')
HARD=('docs','traffic')
FOLLOW=tuple(t for t in TASKS if t not in MAIN)
class RequestGate:
    """Limit only start times. Preserve prompts, sampling, tools and successful trials."""
    def __init__(self):
        self.lock=threading.Lock()
        self.last=0.
        self.blocked_until=0.
        self.workers,self.spacing,self.cap=1,12.,0
        self.sent=0
    def configure(self,args):
        workers=int(args[0]);spacing=float(args[1]);cap=int(args[2])
        assert 1<=workers<=3 and 3<=spacing<=120 and 0<=cap<=4000
        self.workers,self.spacing,self.cap=workers,spacing,cap
    def __call__(self,*args,**kw):
        with self.lock:
            if self.cap and self.sent>=self.cap:raise RuntimeError('bounded slice complete')
            if time.time()<self.blocked_until:raise RuntimeError('provider cooldown')
            time.sleep(max(0.,self.last+self.spacing-time.monotonic()))
            if time.time()<self.blocked_until:raise RuntimeError('provider cooldown')
            if time.time()+145>=API_STOP or Path('night/ops/STOP_API').exists():raise RuntimeError('paused before send')
            self.last=time.monotonic()
            self.sent+=1
        res=transport(*args,**kw)
        if res.get('status')==429:
            delay=res.get('wait') or ''
            self.blocked_until=time.time()+max(300,int(delay) if delay.isdigit() else 0)
        return res
gate=RequestGate()
def budget():
    from mh2.inventory import log_files
    total=0.;missing=0;calls=0
    for family,p in log_files():
        for v in lines(p):
            r=v.get('response',v)
            if 'model' not in r:continue
            used=credits(r)
            calls+=1;missing+=used is None
            total+=used if used is not None else 8
    return total,calls,missing

def experiment(cmd,key):
    args=cmd.split()
    condition,*tags=args
    if condition=='pace':
        gate.configure(tags)
        print('workers, spacing, slice',gate.workers,gate.spacing,gate.cap,flush=True)
        return
    if time.time()<gate.blocked_until:raise RuntimeError('provider cooldown')
    gate.sent=0
    assert tags and len(tags)==len(set(tags)) and all(re.fullmatch(r'[a-z0-9-]{2,32}',t) for t in tags)
    cost,attempts,missing=budget()
    if cost>7700 or attempts>=3960 or time.time()+160>=API_STOP:raise RuntimeError('budget')
    assert not Path('night/ops/STOP_API').exists()
    print('Starting',cmd,'previous estimates',round(cost,2),attempts,missing,flush=True)
    row('night/ops/decisions.jsonl',dict(t=time.time(),cmd=cmd,cost=round(cost,4),calls=attempts,missing=missing,
         workers=gate.workers,spacing=gate.spacing,slice=gate.cap,pool='B' if '--pool-b' in sys.argv else 'A'))
    if condition in ('live1','live2','live3','live4'):
        assert len(tags)==1
        live.decide(tags[0],int(condition[-1]),API_STOP,cred=key,workers=gate.workers)
        return
    for tag in tags:
        f=Path('night/search')/(tag+'.json')
        assert read(f)['meta']['tag']==tag
    assert 'ZHIPU_API_KEY' not in os.environ
    prior=sys.stdin
    sys.stdin=io.StringIO(key+'\n')
    try:
        settings=dict(tags=tags,until=API_STOP,workers=gate.workers)
        if condition in ('plan','plan-effort'):
            a=Args(**settings,regimes=['one','shifts'],levels=['high' if condition=='plan' else 'low+max'],cap=min(3000,7950-cost))
            portfolio.launch(a)
        else:
            tasks,level,mode={
                'main':(MAIN,'high','adaptive'),
                'extra':(FOLLOW,'high','adaptive'),
                'effort':(MAIN,'low+max','adaptive'),
                'delayed':(MAIN,'high','delayed'),
                'batch':(MAIN,'high','batch'),
                'transfer':(HARD,'high','adaptive')
            }[condition]
            a=Args(**settings,levels=[level],models=list(MODELS),modes=[mode],tasks=tasks,
                   limit=4800,cap=min(4000,7950-cost))
            agent_run.main(a)
    finally:
        sys.stdin.close();sys.stdin=prior
def main():
    assert __debug__ and sys.stdin.isatty()
    assert sys.argv[1:] in ([],['--pool-b'])
    os.umask(0o077)
    agent_run.invoke=portfolio.invoke=live.invoke=gate
    signal.signal(signal.SIGALRM,lambda s,f:os._exit(94))
    signal.alarm(max(1,int(API_STOP-time.time())))
    secret=getpass.getpass('Credential via protected input: ')
    if not re.fullmatch('[a-zA-Z0-9_.-]{35,120}',secret):raise ValueError('invalid input')
    while time.time()+160<API_STOP:
        try:
            cmd=input('condition> ').strip()
        except EOFError:return
        if cmd=='close':return
        if not cmd:continue
        try:experiment(cmd,secret)
        except Exception as e:
            print('Stopped',type(e).__name__,str(e).replace(secret,'[masked]')[:110])
        finally:
            signal.signal(signal.SIGALRM,lambda s,f:os._exit(94))
            signal.alarm(max(1,int(API_STOP-time.time())))
        total,c,m=budget();print('Control totals',round(total,2),c,m,flush=True)

if __name__=='__main__':main()
