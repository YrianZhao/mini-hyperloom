"""Serial, CPU-only experiments on vLLM BlockPool and SGLang RadixCache.

Each plan starts with an empty bounded token pool. This harness does not run
a model or simulate GPU throughput. Only real cache-policy operations are timed.
"""
from __future__ import annotations
import itertools,sys,time,os,importlib.metadata as md,inspect
from types import SimpleNamespace
from collections import Counter
from .common import *
from .workload import read_pack

ORDERS=('123456','213465','312645','231564','345612','561234','143652','654321')
COST=tuple(sum(max(0,i-int(c)) for i,c in enumerate(s,1)) for s in ORDERS)
LIMIT=14
CAPS=(3840,5376)
SEEDS=tuple(range(1901,1905))
def expense(code):return sum(COST[int(i)] for i in code)
ALL=[''.join(a) for a in itertools.product('01234567',repeat=4)]
LEGAL=[a for a in ALL if expense(a)<=LIMIT]
assert len(LEGAL)==888 and COST==(0,2,4,4,8,8,4,9)
CONTROL=('0000','1032')
def trace(folder,seed,kind='shared'):
    batch=read_pack(folder/f'{kind}-cache-{seed}.json.gz')
    idx=read(folder/'index.json')
    assert digest(batch)==next(z['digest'] for z in idx['batches'] if z['name']==batch['name'])
    rows=batch['requests']
    assert len(rows)==32
    use=[]
    for i in range(4):
        group=rows[i*8:i*8+8]
        assert sorted(x['group'] for x in group)==list(range(8))
        use.extend([x for x in group if x['group']//2!=i])
    assert len(use)==24 and all(len(x['ids'])==1536 and digest(x['ids'])==x['h'] for x in use)
    assert set(Counter(x['group'] for x in use).values())=={3}
    return use

def ordering(code):
    return [k*6+int(i)-1 for k,c in enumerate(code) for i in ORDERS[int(c)]]
def groups(seq):
    return [''.join(chr(65+q['group']) for q in seq[i:i+6]) for i in range(0,24,6)]
def lcp(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:return i
    return min(len(a),len(b))
def bounds(seq,block):
    return [[min(len(r['ids'])-1,lcp(r['ids'],q['ids']))//block*block for q in seq] for r in seq]
def upper(matrix,code):
    indices=ordering(code)
    return [max((matrix[j][k] for k in indices[:i]),default=0) for i,j in enumerate(indices)]
def conform(hits,code,bt,block):
    possible=upper(bt,code)
    assert len(hits)==24 and all(type(z) is int and z%block==0 and 0<=z<=n for z,n in zip(hits,possible)),code
    return hits

def vllm():
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import hash_block_tokens,init_none_hash
    from vllm.utils.hashing import sha256
    init_none_hash(sha256)
    def prep(seq):
        prepared=[]
        for r in seq:
            ids=r['ids'];h=None;hs=[]
            for i in range(0,len(ids),16):
                h=hash_block_tokens(sha256,h,tuple(ids[i:i+16]))
                hs.append(h)
            assert len(hs)==96
            prepared.append(SimpleNamespace(block_hashes=hs))
        return prepared
    def run(order,objects,capacity):
        blocks=capacity//16
        pool=BlockPool(num_gpu_blocks=blocks+1,enable_caching=True,hash_block_size=16)
        hits=[]
        for i in order:
            request=objects[i];cached=[]
            for h in request.block_hashes[:-1]:
                result=pool.get_cached_block(h,[0])
                if not result:break
                cached.extend(result)
            assert len(cached)<=95
            hits.append(len(cached)*16)
            pool.touch(cached)
            full=cached+pool.get_new_blocks(96-len(cached))
            pool.cache_full_blocks(request,full,len(cached),96,16,0)
            pool.free_blocks(reversed(full))
            assert pool.get_num_free_blocks()==blocks
        return hits
    return prep,run,[BlockPool,hash_block_tokens,sha256]

def sglang():
    from sglang.srt.mem_cache.radix_cache import RadixCache,RadixKey
    from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams,InsertParams,EvictParams
    import torch
    class Space:
        device=torch.device('cpu')
        def __init__(self):self.freed=0
        def free(self,v):self.freed+=len(v)
    def prep(seq):
        return [(r['ids'],torch.tensor(r['ids'],dtype=torch.int64,device='cpu')) for r in seq]
    def run(order,objects,capacity):
        mem=Space()
        cache=RadixCache.create_simulated(mock_allocator=mem,page_size=1)
        assert cache.eviction_policy=='lru'
        active=0;hits=[]
        for i in order:
            ids,tensor=objects[i]
            match=cache.match_prefix(MatchPrefixParams(key=RadixKey(token_ids=ids[:-1])))
            cache.inc_lock_ref(match.last_device_node)
            n=len(match.device_indices)
            if n:assert torch.equal(match.device_indices,tensor[:n])
            hits.append(n)
            gap=active+len(ids)-n-capacity
            if gap>0:
                before=mem.freed
                removed=cache.evict(EvictParams(num_tokens=gap)).num_tokens_evicted
                assert mem.freed-before==removed and removed>=gap
                active-=removed
            put=cache.insert(InsertParams(key=RadixKey(token_ids=ids),value=tensor))
            cache.dec_lock_ref(match.last_device_node)
            assert put.prefix_len==n
            active+=len(ids)-n
            assert cache.evictable_size()==active<=capacity
        return hits
    return prep,run,[RadixCache,RadixKey,MatchPrefixParams]

def collect(e,quick=False):
    start=stamp()
    assert e in ('s','v') and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert os.environ['PYTHONHASHSEED']=='1901'
    import torch
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    pkg='vllm' if e=='v' else 'sglang'
    assert md.version(pkg)==VERSIONS[e]
    prep,run,impl=vllm() if e=='v' else sglang()
    base=Path('packets/cache17')
    step=16 if e=='v' else 1
    modules={obj.__module__:digest(Path(inspect.getsourcefile(obj)).read_bytes()) for obj in impl}
    result=dict(engine=e,version=md.version(pkg),block=step,begin=start,code=digest(Path(__file__).read_bytes()),
                index=digest(read(base/'index.json')),modules=modules,cuda_visible=False,threads=1,rows=[])
    for seed in SEEDS[:1] if quick else SEEDS:
        doc=trace(base,seed)
        other=trace(base,seed,'distinct')
        assert groups(doc)==groups(other)
        obj,neg=prep(doc),prep(other)
        bt,nt=bounds(doc,step),bounds(other,step)
        for cap in CAPS:
            controls={}
            for code in CONTROL:
                order=ordering(code)
                full=run(order,obj,24*1536)
                assert full==upper(bt,code)
                different=conform(run(order,neg,cap),code,nt,step)
                assert max(different)<16
                controls[code]=dict(large=full,distinct=different,
                             repeat=conform(run(order,obj,cap),code,bt,step))
            use=CONTROL if quick else LEGAL
            measured={c:conform(run(ordering(c),obj,cap),c,bt,step) for c in use}
            assert all(measured[c]==controls[c]['repeat'] for c in CONTROL)
            result['rows'].append(dict(seed=seed,capacity=cap,waves=groups(doc),controls=controls,hits=measured))
            print(seed,cap,len(measured),'validated',round(time.time()-start,2),flush=True)
        if not quick:write('logs/cache-'+e+'-progress.json',result)
    assert not torch.cuda.is_initialized()
    result['end']=stamp()
    if not quick:
        dest=Path('logs/cache-'+e+'.json')
        assert not dest.exists()
        write(dest,result)
    print('DONE',e,digest(result),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    assert time.time()+190<API_STOP
    collect(sys.argv[1],'--quick' in sys.argv)
