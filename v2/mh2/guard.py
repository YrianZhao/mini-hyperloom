"""Bare-metal safety supervisor. Linux, one card, one bounded launch.

All service processes are descendants of this subreaper. Never signal a PID
based on a GPU display, command name, account or port alone.
"""
from __future__ import annotations
import contextlib,ctypes,fcntl,importlib.metadata,json,os,re,secrets,signal,socket,stat
import subprocess as sp,sys,time,traceback
from pathlib import Path
from .common import read,write,row,digest,stamp,MODEL,VERSIONS,GPU_STOP,start_ok,PROFILES

BASE=Path.cwd()
IDLE_MIB=16
CANCELLED=False

def smi(*args):
    return sp.check_output(['nvidia-smi',*args],text=True,timeout=4,env=dict(os.environ,LC_ALL='C')).strip()
def only_device():
    ids=smi('--query-gpu=uuid','--format=csv,noheader').splitlines()
    if len(ids)!=1 or not re.fullmatch(r'GPU-[a-fA-F0-9-]{36}',ids[0]): raise RuntimeError('ambiguous card')
    return ids[0]
def scan(uuid):
    d=smi('-i',uuid,'--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu,driver_version,temperature.gpu,compute_mode',
          '--format=csv,noheader,nounits').split(', ')
    procs=smi('-i',uuid,'--query-compute-apps=pid','--format=csv,noheader')
    empty='No running processes found' in smi('-i',uuid)
    identity=d[0]==uuid
    return dict(time=stamp(),device=digest(uuid)[:16],name=d[1],total=int(d[2]),used=int(d[3]),
        util=int(d[4]),driver=d[5],temp=int(d[6]),mode=d[7],compute_empty=not bool(procs),
        all_empty=empty,identity=identity)
def free(d):
    return d['identity'] and d['compute_empty'] and d['all_empty'] and 0<=d['used']<=IDLE_MIB and d['util']==0 and d['temp']<76 and d['total']>=46000 and d['mode']=='Default'

def poll_slot(uid,out,phase):
    sample=scan(uid)
    row(out/'checks.jsonl',dict(phase=phase,**sample))
    if not free(sample):raise RuntimeError('busy or unsupported card')
    return sample

@contextlib.contextmanager
def slot(uuid):
    # Same coordination path as the existing project. Closing releases the lock.
    p=Path.home()/'.cache'/('infra-guide-'+uuid+'.lock')
    fd=os.open(p,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
    try:
        st=os.fstat(fd)
        if st.st_uid!=os.getuid() or not stat.S_ISREG(st.st_mode) or st.st_nlink!=1:raise PermissionError('not our lock')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally: os.close(fd)
def nap(sec):
    end=time.monotonic()+sec
    while time.monotonic()<end:
        if CANCELLED or time.time()>GPU_STOP: raise InterruptedError('stop')
        time.sleep(min(.3,max(0,end-time.monotonic())))
def info(pid):
    # state, parent PID and birth tick
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return (fields[0],int(fields[1]),int(fields[19]))
    except (OSError,ValueError,IndexError):return None
def child(pid,parent):
    seen=set()
    while pid>1 and pid not in seen:
        seen.add(pid)
        item=info(pid)
        if not item:return False
        if item[1]==parent:return True
        pid=item[1]
    return False

def descendants():
    # Only main-thread Popen is used. Read the entire descendant tree.
    found={}
    todo=[os.getpid()]
    while todo:
        parent=todo.pop()
        for p in Path(f'/proc/{parent}/task').glob('*/children'):
            try:children=[int(x) for x in p.read_text().split()]
            except (OSError,ValueError): continue
            for pid in children:
                if pid in found:continue
                item=info(pid)
                if not item or item[1]!=parent:continue
                found[pid]=item
                todo.append(pid)
    return found
def signal_owned(pid,birth,sig):
    try:
        fd=os.pidfd_open(pid)
    except ProcessLookupError:return
    try:
        now=info(pid)
        if now and now[2]==birth and child(pid,os.getpid()):
            signal.pidfd_send_signal(fd,sig)
    except ProcessLookupError:pass
    finally:os.close(fd)
def sweep(procs):
    for p in procs:
        if p.poll() is None:
            item=info(p.pid)
            if item: signal_owned(p.pid,item[2],signal.SIGTERM)
    begin=time.monotonic()
    escalated=False
    while True:
        for p in procs:p.poll()
        live=descendants()
        for pid,(state,parent,birth) in live.items():
            if state=='Z' and parent==os.getpid():
                with contextlib.suppress(ChildProcessError): os.waitpid(pid,os.WNOHANG)
        if not live:return dict(remaining=0,forced=escalated,elapsed=round(time.monotonic()-begin,3))
        elapsed=time.monotonic()-begin
        if elapsed>24: return dict(remaining=len(live),forced=escalated,elapsed=round(elapsed,3))
        if elapsed>5:
            sig=signal.SIGTERM if elapsed<12 else signal.SIGKILL
            escalated|=sig==signal.SIGKILL
            for pid,(state,parent,birth) in live.items():
                if state!='Z':signal_owned(pid,birth,sig)
        time.sleep(.16)

def subreaper():
    if sys.platform!='linux' or not hasattr(os,'pidfd_open') or not hasattr(signal,'pidfd_send_signal'):
        raise EnvironmentError('requires Linux pidfd')
    if ctypes.CDLL(None).prctl(36,1,0,0,0)!=0:raise RuntimeError('cannot supervise orphans')
    os.close(os.pidfd_open(os.getpid()))
def environment(dev,port,token,out,job):
    cache=BASE/'compiled'/job['engine']
    tmp=BASE/'tmp'/out.name
    tmp.mkdir(mode=0o700,exist_ok=False)
    # Inherited secrets and proxy variables are intentionally not passed on.
    env={k:os.environ[k] for k in ('PATH','LANG','LC_ALL','LD_LIBRARY_PATH','CUDA_HOME','CUDA_PATH') if k in os.environ}
    env.update(dict(CUDA_VISIBLE_DEVICES=dev,HOME=str(cache/'home'),TMPDIR=str(tmp),
                    XDG_CACHE_HOME=str(cache),XDG_CONFIG_HOME=str(cache/'cfg'),HF_HOME=str(cache/'hf'),
                    TRITON_CACHE_DIR=str(cache/'triton'),TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),
                    VLLM_CACHE_ROOT=str(cache/'vllm'),TORCH_EXTENSIONS_DIR=str(cache/'torch'),
                    CUDA_CACHE_PATH=str(cache/'cuda'),VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',
                    VLLM_API_KEY=token,VLLM_WORKER_MULTIPROC_METHOD='spawn',
                    VLLM_USE_FLASHINFER_SAMPLER='0',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
                    HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                    OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                    MH2_PORT=str(port),MH2_OUT=str(out.resolve()),PYTHONUNBUFFERED='1'))
    (cache/'home').mkdir(exist_ok=True,parents=True)
    if job['engine']=='p':env['PYTHONPATH']=str(BASE/'overlay')
    else:
        tree=BASE/('compat-'+job['engine'])
        assert tree.is_dir()
        env['PYTHONPATH']=str(tree)
        env['SGLANG_DISABLE_CUSTOM_ALL_REDUCE']='1'
        env['MAX_JOBS']='3'
        env['TORCH_CUDA_ARCH_LIST']='8.9'
        env['SGLANG_LOG_LEVEL']='info'
        env['SGLANG_JIT_CACHE_DIR']=str(cache/'sglang')
        env['FLASHINFER_WORKSPACE_BASE']=str(cache/'fi')

    env['PATH']=str(BASE/('env'+job['engine'])/'bin')+':'+env['PATH']
    if (BASE/"include"/"python3.10"/"Python.h").exists():
        env["CPATH"]=str(BASE/"include"/"python3.10")+":"+str(BASE/"include")
    return env

def observer(uuid):
    if Path('observer').is_dir():sys.path.insert(0,str(BASE/'observer'))
    import pynvml as nv
    nv.nvmlInit()
    h=nv.nvmlDeviceGetHandleByUUID(uuid)
    reserve=max(0,nv.nvmlDeviceGetMemoryInfo(h).used/2**20-16)
    def check():
        processes=nv.nvmlDeviceGetComputeRunningProcesses(h)+nv.nvmlDeviceGetGraphicsRunningProcesses(h)
        ids={p.pid for p in processes}
        used=nv.nvmlDeviceGetMemoryInfo(h).used/2**20
        util=nv.nvmlDeviceGetUtilizationRates(h).gpu
        t=nv.nvmlDeviceGetTemperature(h,nv.NVML_TEMPERATURE_GPU)
        return dict(time=stamp(),used=round(used,2),minus_reserve=round(max(0,used-reserve),2),util=util,temp=t,count=len(ids),
                    external=any(not child(pid,os.getpid()) for pid in ids))
    return check,nv.nvmlShutdown

def monitor(check,server,client,out,timeout,initial):
    begin=time.monotonic()
    peak=0;last=0;count=0
    with (out/'samples.jsonl').open('w') as samples:
        while True:
            obs=check()
            peak=max(peak,obs['used']);count+=1
            if time.monotonic()-last>0.9 or obs['external'] or obs['used']==peak:
                samples.write(json.dumps(obs)+'\n')
                samples.flush();last=time.monotonic()
            if CANCELLED or (out/'STOP').exists() or (BASE/'STOP').exists():raise InterruptedError('requested')
            if obs['external']:raise RuntimeError('resource conflict')
            if obs['used']>=initial['total']*.92 or obs['temp']>=85:raise RuntimeError('resource pressure')
            if time.monotonic()-begin>=timeout or time.time()>=GPU_STOP: raise TimeoutError('experiment time limit')
            if server.poll() is not None:raise RuntimeError(f'engine exit {server.returncode}')
            if client.poll() is not None:
                if client.returncode!=0:raise RuntimeError(f'client exit {client.returncode}')
                return dict(checks=count,peak_mib=peak)
            time.sleep(.24)

def ensure_job(job):
    engine=job['engine']
    if engine not in VERSIONS: raise ValueError('invalid engine')
    for site in (BASE/('env'+engine)/'lib').glob('python*/site-packages'):
        sys.path.append(str(site))
    assert job['profile'] in PROFILES and (engine!='p' or job['size']=='4')
    assert job['size'] in MODEL
    pkg='vllm' if engine in ('v','p') else 'sglang'
    version=importlib.metadata.version(pkg)
    if version!=VERSIONS[engine]:raise RuntimeError(f'version mismatch {pkg} {version}')
    if not job['batches'] or len({b['name'] for b in job['batches']})!=len(job['batches']):
        raise ValueError('empty or repeated batch (cache contamination)')
    if not start_ok(job['timeout']):raise TimeoutError('no remaining launch budget')
    return {n:importlib.metadata.version(n) for n in [pkg,'torch','transformers','tokenizers','aiohttp']}

def guard(job):
    os.umask(0o077)
    if not re.fullmatch('[a-z0-9-]{2,70}',job['run']):raise ValueError('bad label')
    out=BASE/'runs'/job['run']
    out.mkdir(mode=0o700)
    write(out/'job.json',job)
    proc=[];check=None;stop_nv=None;release={}
    result=dict(entered=stamp(),ok=False,label=out.name)
    try:
        subreaper()
        result['versions']=ensure_job(job)
        codes={name:digest((BASE/'mh2'/(name+'.py')).read_bytes()) for name in ('common','workload','guard','engine','client')}
        adaptation='legacy.json' if job['engine']=='p' else 'compat-'+job['engine']+'.json'
        adjust=BASE/'logs'/adaptation
        write(out/'manifest.json',dict(codes=codes,adaptation=read(adjust) if adjust.exists() else None,
              weights=digest(read(BASE/'night/weights'/(job['size']+'.json'))),python=sys.version.split()[0]))
        dev=only_device()
        result['device']=digest(dev)[:16]
        nap(3.0)  # Let the last service exit before the first fresh sample.
        with slot(dev):
            for i in range(3):
                if i:nap(10)
                poll_slot(dev,out,f'idle{i+1}')
            check,stop_nv=observer(dev)
            # SGLang derives a second local port as HTTP + 10000.
            for _ in range(64):
                try:
                    with socket.socket() as s, socket.socket() as extra:
                        s.bind(('127.0.0.1',0))
                        port=s.getsockname()[1]
                        if job['engine']=='s':
                            if port>55000: continue
                            extra.bind(('127.0.0.1',port+10000))
                        break
                except OSError:
                    continue
            else:
                raise RuntimeError('no available local port pair')
            token=secrets.token_urlsafe(24)
            env=environment(dev,port,token,out,job)
            if not start_ok(job['timeout']) or CANCELLED or (BASE/'STOP').exists() or (out/'STOP').exists():
                raise InterruptedError('expired before startup')
            with (out/'engine.raw').open('xb') as el,(out/'client.log').open('xb') as cl:
                initial=poll_slot(dev,out,'launch')
                if time.time()-initial['time']>1.8:raise RuntimeError('expired launch observation')
                try:
                    result.update(start=stamp(),port=port)
                    write(out/'started.json',result)
                    if time.time()-initial['time']>1.95:raise RuntimeError('delayed process creation')
                    for module,log,config in [('engine',el,env),('client',cl,dict(env,CUDA_VISIBLE_DEVICES=''))]:
                        cmd=[str(BASE/('env'+job['engine'])/'bin'/'python'),'-B','-m','mh2.'+module]
                        proc.append(sp.Popen(cmd,stdout=log,stderr=sp.STDOUT,env=config,stdin=sp.DEVNULL,start_new_session=True))
                    result['monitor']=monitor(check,*proc,out,job['timeout'],initial)
                    result['ok']=True
                finally:
                    result['ended']=stamp()
                    release['processes']=sweep(proc)
                    result['freed']=stamp()
                    release['runtime']=round(result['freed']-result['start'],4)
                    with socket.socket() as s:
                        s.settimeout(.45)
                        release['port_closed']=s.connect_ex(('127.0.0.1',port))!=0
                    for retry in range(12):
                        after=scan(dev)
                        row(out/'checks.jsonl',dict(phase='after',**after))
                        if free(after):break
                        time.sleep(1)
                    release['free']=free(after)
                    release['clean']=release['port_closed'] and release['free'] and release['processes']['remaining']==0
                    if not release['clean']:
                        result['ok']=False
                        raise RuntimeError('requires cleanup check')
    except BaseException as ex:
        result.update(error=type(ex).__name__+': '+str(ex)[:180],ok=False)
        traceback.print_exc()
    finally:
        if stop_nv:stop_nv()
        result.update(finished=stamp(),release=release)
        write(out/'cleanup.json',result)
        print(json.dumps(result),flush=True)
    return result['ok']

def cancelled(sig,frame):
    global CANCELLED
    CANCELLED=True

if __name__=='__main__':
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,cancelled)
    sys.exit(0 if guard(read(sys.argv[1])) else 2)
