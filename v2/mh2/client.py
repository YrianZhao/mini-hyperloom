"""Deterministic offered load, bounded client, scored streaming completions."""
from __future__ import annotations
import os,json,time,re,asyncio,math
from pathlib import Path
from .common import *
from .workload import read_pack

def priority(r,policy,now,last_group):
    if policy=='fifo':return (r['id'],)
    if policy=='group':return (r['group']!=last_group,r['group'],r['id'])
    if policy=='short':
        # Requests that have already waited 750ms regain FIFO priority.
        return (0,r['id']) if now-r['offset']>=.750 else (1,len(r['ids']),r['id'])
    raise ValueError(policy)

def verify_effective(job,f):
    seq,pref,cache=PROFILES[job['profile']]
    want=dict(seq=seq,prefill=pref,cache=cache,eager=True,fraction=.70,tp=1,maxlen=5120,
              version=VERSIONS[job['engine']])
    mismatch={k:(v,f.get(k)) for k,v in want.items() if f.get(k)!=v}
    if f.get('dtype') not in ('torch.bfloat16','bfloat16'):mismatch['dtype']=f.get('dtype')
    if job['engine']!='s' and not f.get('chunked'):mismatch['chunked']=f.get('chunked')
    if mismatch:raise RuntimeError('resolved configuration mismatch '+str(mismatch))
    return True

def accept(ans,truth,finish,error):
    return error is None and finish=='stop' and ans.strip()==truth
def parse_metrics(s):
    data={}
    for line in s.splitlines():
        if not line or line.startswith('#'):continue
        key=line.split('{')[0].split(' ')[0]
        if not any(t in key for t in ('prefix_cache','prompt_tokens','generation_tokens','preempt',
                        'requests_running','cached_tokens','cache_hit_rate','queue_time_seconds',
                        'kv_cache_usage','token_usage','num_used_tokens','num_retracted','num_queue_reqs')):continue
        if key.endswith(('_bucket','_created','_info')):continue
        try:
            v=float(line.split()[-1])
            if math.isfinite(v):data[key]=data.get(key,0)+v
        except (ValueError,IndexError):pass
    return data
async def metrics(session):
    try:
        async with session.get('/metrics',timeout=4) as r:
            return parse_metrics(await r.text()) if r.status==200 else {'http':r.status}
    except Exception as e:return {'unavailable':type(e).__name__}

async def request(session,item,pos,origin):
    now=lambda:round(time.perf_counter()-origin,7)
    result={k:item[k] for k in ('id','group','kind','offset','max_tokens','truth','h')}
    args=dict(model='pilot',prompt=item['ids'],temperature=0,max_tokens=item['max_tokens'],
              stream=True,stream_options={'include_usage':True})
    result.update(pos=pos,sent=now(),input_len=len(item['ids']))
    text='';first=None;finish=None;usage={};error=None;ended=False
    try:
        async with session.post('/v1/completions',json=args) as resp:
            if resp.status!=200:
                error=f'http_{resp.status}'
                try:
                    obj=await resp.json()
                    result['failure_kind']=str((obj.get('error') or obj).get('type',''))[:80]
                    # Do not record tokens, paths, request bodies or headers here.
                except Exception:pass
            else:
                async for line in resp.content:
                    line=line.strip()
                    if not line or line.startswith(b':'):continue
                    if not line.startswith(b'data:'):raise ValueError('invalid stream')
                    chunk=line[5:].strip()
                    if chunk==b'[DONE]':ended=True;break
                    obj=json.loads(chunk)
                    if obj.get('error'):error='in_stream_error';break
                    if obj.get('usage'):usage=obj['usage']
                    for part in obj.get('choices',[]):
                        segment=part.get('text','')
                        if segment and first is None:first=now()
                        text+=segment or ''
                        finish=part.get('finish_reason') or finish
                if not ended and not error:error='incomplete'
    except Exception as e:error=type(e).__name__
    if not error and (usage.get('prompt_tokens')!=len(item['ids']) or
                      not 0<usage.get('completion_tokens',0)<=item['max_tokens']):
        error='usage_mismatch'
    correct=accept(text,item['truth'],finish,error)
    result.update(done=now(),first=first,text=text,finish=finish,usage=usage,error=error,correct=correct)
    return result

async def dispatch(session,items,cap,policy):
    # Start before queue construction, restore original ticket positions inside the timer.
    t=time.perf_counter()
    clock=lambda:time.perf_counter()-t
    results=[None]*len(items)
    ready=[];pending=set();pointer=0;ordinal=0;last=None
    while pointer<len(items) or ready or pending:
        now=clock()
        while pointer<len(items) and items[pointer]['offset']<=now:
            ready.append(items[pointer]);pointer+=1
        while ready and len(pending)<cap:
            now=clock()
            j=min(range(len(ready)),key=lambda x:priority(ready[x],policy,now,last))
            chosen=ready.pop(j)
            assert chosen['offset']<=now
            last=chosen['group']
            pending.add(asyncio.create_task(request(session,chosen,ordinal,t)))
            ordinal+=1
        until=None
        if len(pending)<cap and pointer<len(items):
            until=max(0,items[pointer]['offset']-clock())
        if pending:
            done,pending=await asyncio.wait(pending,timeout=until,return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                item=task.result()
                assert results[item['id']] is None
                results[item['id']]=item
        elif until is not None:await asyncio.sleep(until)
        else:raise RuntimeError('dispatch deadlock')
    wall=clock()
    assert all(r is not None for r in results) and sum(r['sent']+1e-6<r['offset'] for r in results)==0
    return results,round(wall,7)

async def run():
    import aiohttp
    out=Path(os.environ['MH2_OUT'])
    port=int(os.environ['MH2_PORT'])
    job=read(out/'job.json')
    start=read(out/'started.json')['start']
    root=Path('packets')/job['catalog']
    plan={v['name']:v for v in read(root/'index.json')['batches']}
    assert digest(read(root/'index.json'))==job['index_sha']
    timeout=aiohttp.ClientTimeout(total=55,connect=4)
    auth={'Authorization':'Bearer '+os.environ['VLLM_API_KEY']}
    async with aiohttp.ClientSession(base_url=f'http://127.0.0.1:{port}',timeout=timeout,headers=auth,
                                    trust_env=False,connector=aiohttp.TCPConnector(limit=80)) as session:
        while True:
            try:
                async with session.get('/v1/models',timeout=3) as resp:
                    if resp.status==200:
                        models=await resp.json()
                        assert any(x['id']=='pilot' for x in models['data'])
                        break
            except (aiohttp.ClientError,asyncio.TimeoutError):pass
            await asyncio.sleep(.35)
        ready=stamp()
        resolved=read(out/'effective.json')
        verify_effective(job,resolved)
        write(out/'ready.json',dict(ready=ready,startup=round(ready-start,6)))
        print('ready',ready-start,flush=True)
        for b in job['batches']:
            name=b['name']
            batch=read_pack(root/(name+'.json.gz'))
            assert digest(batch)==plan[name]['digest']
            kind=batch['kind']
            cap,policy=client_spec(kind,b['q'])
            before=await metrics(session)
            launched=stamp()
            rows,wall=await asyncio.wait_for(dispatch(session,batch['requests'],cap,policy),timeout=90)
            end=stamp()
            after=await metrics(session)
            result=dict(run=job['run'],name=name,batch_sha=plan[name]['digest'],kind=kind,n=len(rows),q=b['q'],
                        policy=policy,cap=cap,launched=launched,end=end,wall=wall,metrics_before=before,
                        metrics_after=after,rows=rows)
            row(out/'batches.jsonl',result)
            errors=sum(r['error'] is not None for r in rows)
            ok=sum(r['correct'] for r in rows)
            print(name,len(rows),ok,errors,round(wall,4),flush=True)
            if errors:raise RuntimeError(f'client protocol or HTTP error {errors} of {len(rows)}')
            if batch['split']=='warm' and ok<len(rows):raise RuntimeError('smoke quality failure')

if __name__=='__main__':asyncio.run(run())
