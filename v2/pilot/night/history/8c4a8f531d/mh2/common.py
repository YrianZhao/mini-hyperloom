"""Night-specific limits and serialization. Never launches a service by itself."""
from __future__ import annotations
import hashlib,json,math,os,random,time
from pathlib import Path

GPU_STOP=1798590300         # 2026-12-30 08:25 Asia/Shanghai
TERMINATE=1798590600
API_STOP=1798589700
LOCAL_STOP=1798592100
MAX_RUN=900
MODEL={'17':'Qwen3-1.7B','7c':'Qwen2.5-Coder-7B-Instruct','4':'Qwen3-4B-Instruct-2507','7':'Qwen2.5-7B-Instruct','8':'Qwen3-8B','14':'Qwen3-14B'}
VERSIONS={'p':'0.10.2','v':'0.20.2','s':'0.5.11'}
FAMILIES=('id','skew','shared','distinct','scatter','steady','burst')
# Server specification p=0 denotes the reference. q=0 is used only with it.
PROFILES={
    0:(32,4096,True),
    1:(8,512,True), 2:(8,4096,True),
    3:(32,512,True),4:(32,4096,False),
    5:(32,512,False),6:(64,8192,True)
}
CLIENT={
    'id':((16,'fifo'),(4,'fifo'),(8,'fifo'),(32,'fifo')),
    'skew':((16,'fifo'),(4,'fifo'),(8,'fifo'),(16,'fifo'),(32,'fifo')),
    'prefix':((16,'fifo'),(8,'fifo'),(16,'fifo'),(8,'group'),(16,'group'),(32,'fifo'),(32,'group')),
    'mix':((16,'fifo'),(8,'fifo'),(32,'fifo'),(16,'short'),(32,'short'))
}
def client_spec(kind,q):
    if kind in ('id','skew'):return CLIENT[kind][q]
    if kind in ('shared','distinct','scatter'):return CLIENT['prefix'][q]
    if kind in ('steady','burst'):return CLIENT['mix'][q]
    raise ValueError(kind)

def encoded(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()

def digest(x):
    return hashlib.sha256(x if isinstance(x,bytes) else encoded(x)).hexdigest()

def read(p):
    return json.loads(Path(p).read_bytes())
def write(p,x):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('xb') as f:
        f.write(encoded(x)+b'\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)

def row(p,x):
    with Path(p).open('ab') as f:
        f.write(encoded(x)+b'\n')
        f.flush()
        os.fsync(f.fileno())

def stamp():
    return round(time.time(),4)

def percentile(xs,q=.95):
    return None if not xs else sorted(xs)[max(0,math.ceil(len(xs)*q)-1)]
def rng(*keys):
    return random.Random(int(digest(keys)[:16],16))

def start_ok(seconds,now=None):
    return 1 <= seconds <= MAX_RUN and (time.time() if now is None else now)+seconds+65 < GPU_STOP
