"""Low-priority Linux CPU worker. No GPU access, forward pass uses torch_native."""
from __future__ import annotations
import argparse,contextlib,fcntl,os,signal,socket,subprocess as sp,sys,time,traceback
from pathlib import Path
from .common import *
from . import guard
from .design import persist

STOP=False
def halted(_sig,_frame):
    global STOP
    STOP=True
def sample():
    compute=guard.smi('--query-compute-apps=pid','--format=csv,noheader')
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))/2**20
    return dict(t=stamp(),available_gib=round(available,2),load=round(os.getloadavg()[0],2),
                cpus=len(os.sched_getaffinity(0)),other_compute=bool(compute))
def stop_check(out):
    if STOP or time.time()>GPU_STOP-40 or (out/'STOP').exists() or Path('STOP').exists():raise InterruptedError('stop')
def check(space,out,reserve=32):
    row(out/'pressure.jsonl',space)
    stop_check(out)
    n=space['cpus']
    if space['other_compute'] or n<12 or space['available_gib']<reserve or space['load']>.54*n:raise RuntimeError('CPU unavailable')
def environment(indices,out,port):
    base=Path.cwd()
    home=base/'compiled'/'cpu-home'
    tmp=base/'tmp'/out.name
    tmp.mkdir(exist_ok=False)
    env={k:os.environ[k] for k in ('PATH','LANG','LC_ALL','LD_LIBRARY_PATH','CUDA_HOME','CUDA_PATH') if k in os.environ}
    env.update(dict(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',SGLANG_USE_CPU_ENGINE='1',
        SGLANG_CPU_OMP_THREADS_BIND=','.join(map(str,indices)),OMP_NUM_THREADS=str(len(indices)),
        MKL_NUM_THREADS=str(len(indices)),OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',RAYON_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',GLOO_SOCKET_IFNAME='lo',
        PYTHONPATH=str(base/'compat-s'),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
        XDG_CACHE_HOME=str(home),XDG_CONFIG_HOME=str(home),TMPDIR=str(tmp),HOME=str(home),DO_NOT_TRACK='1',
        VLLM_NO_USAGE_STATS='1',MH2_PORT=str(port),MH2_OUT=str(out),MAX_JOBS='1',SGLANG_LOG_LEVEL='warning'))
    env['PATH']=str(base/'envs'/'bin')+':'+env['PATH']
    return env

def run(path):
    import re
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and sys.platform=='linux'
    os.umask(0o077)
    for s in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(s,halted)
    job=read(path)
    assert re.fullmatch('host[a-z0-9-]{2,42}',job['tag'])
    timeout=job['timeout']
    large=job.get('size')=='8'
    reserve=49 if large else 32
    if large:
        assert timeout==890 and job['weight_spec']==digest(read('night/weights/8.json'))
        assert read('logs/weights-8.json')['manifest']==job['weight_spec']
    assert start_ok(timeout) and timeout>=80
    out=Path('host')/job['tag']
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    persist(out/'job.json',job)
    vcpu=job.get('worker')=='v'
    lock=Path('tmp/cpu-worker.lock').open('a')
    procs=[];rec=dict(ok=False,entered=stamp(),worker=job['tag'])
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard.subreaper()
        for i in range(3):
            if i:time.sleep(10)
            check(sample(),out,reserve)
        assert start_ok(timeout)
        chosen=sorted(os.sched_getaffinity(0))[-3:]
        with socket.socket() as s:
            s.bind(('127.0.0.1',0))
            port=s.getsockname()[1]
        env=environment(chosen,out,port)
        code='host_vcpu' if vcpu else 'host_cpu'
        venv='envc' if vcpu else 'envs'
        if vcpu:
            base=Path.cwd()
            for k in ('SGLANG_USE_CPU_ENGINE','SGLANG_LOG_LEVEL','SGLANG_CPU_OMP_THREADS_BIND','PYTHONPATH','CUDA_HOME','CUDA_PATH','LD_LIBRARY_PATH'):
                env.pop(k,None)
            tc=base/'tmp/cpu-wheel/tcmalloc/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4'
            omp=base/'envc/lib/libiomp5.so'
            assert tc.is_file() and omp.is_file()
            home=base/'compiled/cpu-vllm'
            home.mkdir(exist_ok=True,parents=True)
            adaptation=read('logs/compat-c.json')
            assert digest((base/'compat-c/vllm'/adaptation['file']).read_bytes())==adaptation['adapted']
            rec.update(adaptation=adaptation)
            env.update(dict(PYTHONPATH=str(base/'compat-c'),LD_PRELOAD=str(tc)+':'+str(omp),VLLM_HOST_IP='127.0.0.1',
                 VLLM_CPU_OMP_THREADS_BIND=','.join(map(str,chosen)),VLLM_WORKER_MULTIPROC_METHOD='spawn',
                 VLLM_CACHE_ROOT=str(home/'cache'),VLLM_LOGGING_LEVEL='WARNING',VLLM_TARGET_DEVICE='cpu',
                 VLLM_CPU_SGL_KERNEL='0',HOME=str(home),XDG_CACHE_HOME=str(home),XDG_CONFIG_HOME=str(home),
                 PATH=str(base/'envc/bin')+':/usr/local/bin:/usr/bin:/bin'))
        rec.update(cpus=chosen,port=port,source={k:digest(Path('mh2',k+'.py').read_bytes())
                    for k in ('host_guard',code,'host_pack','common','workload','guard')})
        if large:rec.update(weight_record=digest(read('logs/weights-8.json')),reserve=reserve)
        if job.get('catalog')=='fresh17':
            rec['source'].update({k:digest(Path('mh2',k+'.py').read_bytes()) for k in ('fresh_pack','host_design')})
        if job.get('catalog')=='stress17':
            rec['source'].update({k:digest(Path('mh2',k+'.py').read_bytes())
                      for k in ('stress_design','stress_pack','host_design')})
        with (out/'worker.raw').open('xb') as log:
            check(sample(),out,reserve)
            rec['begin']=stamp()
            launched=time.monotonic()
            p=sp.Popen(['taskset','-c',','.join(map(str,chosen)),venv+'/bin/python','-B','-m','mh2.'+code],
                  stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,start_new_session=True,env=env)
            procs.append(p)
            n=0
            while p.poll() is None:
                stop_check(out)
                if time.monotonic()>launched+timeout:raise TimeoutError('worker expired')
                if n%10==0:
                    x=sample()
                    row(out/'pressure.jsonl',x)
                    if x['other_compute'] or x['available_gib']<16 or x['load']>.83*x['cpus']:raise RuntimeError('host pressure')
                time.sleep(.35);n+=1
            rec['exit']=p.returncode
            raw=(out/'worker.raw').read_text(errors='replace')
            rec['exceptions']={k:raw.count(k) for k in ('Traceback (most recent call last):','RuntimeError: Cannot access accelerator device','Illegal instruction')}
            rec['ok']=p.returncode==0 and (out/'completed.json').is_file() and not any(rec['exceptions'].values())
    except Exception as err:
        rec['error']=type(err).__name__+' '+str(err)[:95];traceback.print_exc()
    finally:
        rec['end']=stamp()
        rec['cleanup']=guard.sweep(procs)
        if 'port' in rec:
            with socket.socket() as s:
                s.settimeout(.4)
                rec['port_closed']=s.connect_ex(('127.0.0.1',rec['port']))!=0
        rec['ok']=rec['ok'] and rec['cleanup']['remaining']==0 and rec.get('port_closed')
        try:rec['after']=sample()
        except Exception:rec.update(after=None,ok=False)
        write(out/'receipt.json',rec)
        lock.close()
    print(job['tag'],'done',rec['ok'],rec.get('error',''),rec['cleanup'],rec.get('port_closed'),flush=True)
    return 0 if rec['ok'] else 2
if __name__=='__main__':sys.exit(run(sys.argv[1]))
