"""One-shot diagnosis only. Each task has two blinded label orderings."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
from pathlib import Path
import argparse,json,random,re,time
from .archive_cases import digest
from .zhipu import key,invoke,save,ts,MODELS,LEVELS

OUT=Path('night/api/archive.jsonl')
CASES=Path('night/plans/arc.json')
def decode(s):
    s=s.strip()
    if s.startswith('```'):
        s=re.sub(r'^```(?:json)?\s*|\s*```$','',s,flags=re.I)
    try:
        x=json.loads(s)
        if not isinstance(x,dict) or not isinstance(x.get('best'),str) or not isinstance(x.get('passed'),list) or not all(isinstance(v,str) for v in x['passed']):return None
        return {'best':x['best'],'passed':sorted(x['passed'])}
    except (ValueError,KeyError,TypeError): return None

def marks(c,r):
    a=decode(r.get('answer',''))
    gold=c['gold']
    return dict(valid=a is not None,best=bool(a and a['best']==gold['best']),passed=bool(a and a['passed']==gold['passed']),exact=a==gold)

def credits(r):
    u=r.get('usage',{})
    if 'prompt_tokens' not in u:return None
    ip=u['prompt_tokens']; ca=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0)
    w={'glm-5.3-flash':(1.15,.28,4),'glm-5.3':(6.9,1.7,24),'glm-5.4':(4.6,1.1,16)}[r['model']]
    return ((ip-ca)*w[0]+ca*w[1]+u['completion_tokens']*w[2])/20000

def plan(cases):
    rnd=random.Random(374910)
    jobs=[]
    for perm in ('0','1'):
        order=[c for c in cases if c['id'].endswith(perm)]
        rnd.shuffle(order)
        for c in order:
            group=[(c['id'],m,e) for m in MODELS for e in LEVELS]
            rnd.shuffle(group);jobs.extend(group)
    return jobs

def load(path):
    if not path.exists():return []
    return [json.loads(t) for t in path.read_text().splitlines() if t.strip()]

def run(args):
    sec=key()
    cs=json.loads(CASES.read_text())
    bank={c['id']:c for c in cs}
    assert digest(cs)=='1a83cb1b698122e18b87973c9137b1532d559adfb1bf2a5b377cb43904ce483d'
    jobs=plan(cs)
    records=load(OUT)
    good=lambda r:r.get('actual')==r['model'] and r.get('status')==200
    completed={(r['case'],r['model'],r['effort']) for r in records if good(r)}
    if any(r.get('actual') not in (None,r['model']) for r in records):raise ValueError('model mismatch')
    jobs=[j for j in jobs if j not in completed][:args.limit]
    def one(job):
        cid,m,l=job
        c=bank[cid]
        r=invoke(sec,m,l,c['messages'],limit=3600,timeout=130,deadline=args.until)
        return dict(case=cid,form=c['kind'],prompt_sha256=c['prompt_sha256'],**r)
    def total():return sum(credits(r) or 0.0 for r in records)
    with ThreadPoolExecutor(args.workers) as ex:
        for start in range(0,len(jobs),args.workers):
            if time.time()+136>=args.until or total()>=args.cap:break
            stop=False;delay=0
            futures=[ex.submit(one,j) for j in jobs[start:start+args.workers]]
            for fut in as_completed(futures):
                r=fut.result()
                save(OUT,r);records.append(r)
                if not good(r):
                    print(ts(),r.get('status'),r.get('error'),flush=True)
                    if r.get('status') in (400,401,403,404,429) or r.get('actual') not in (None,r['model']):stop=True
                    else:delay=5
                if len(records)%18==0:print(ts(),len(records),round(total(),2),'estimated nonpeak credits',flush=True)
            if stop or all(not good(r) for r in records[-4:]) and len(records)>=4:return
            if delay:time.sleep(delay)
    print(ts(),'records',len(records),'planned',len(plan(cs)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--until',type=int,required=True)
    p.add_argument('--limit',type=int,default=738)
    p.add_argument('--workers',type=int,choices=[1,2,3],default=2)
    p.add_argument('--cap',type=float,default=850)
    run(p.parse_args())
