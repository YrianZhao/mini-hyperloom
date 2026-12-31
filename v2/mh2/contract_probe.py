"""Independent contract probe, not a benchmark."""
import json,time,random
from .zhipu import key,MODELS,LEVELS,invoke,save
from pathlib import Path
out='night/api/contract.jsonl'

def main():
    sec=key()
    candidates=[(m,e) for m in MODELS for e in LEVELS]
    random.Random(122904).shuffle(candidates)
    fn={'type':'function','function':{'name':'get_metrics','description':'Return the baseline performance counters of candidate A.','parameters':{'type':'object','properties':{'candidate':{'type':'string','enum':['A']}},'required':['candidate']}}}
    for model,level in candidates:
        hist=[{'role':'user','content':'请先用 get_metrics 工具查询 A，然后仅返回框架 A 每秒按时答对数量（整数），不需要解释。'}]
        r=invoke(sec,model,level,hist,limit=1400,tools=[fn]);save(out,dict(stage=1,**r))
        if r.get('status') in (401,403,429):break
        t=(r.get('tools') or [{}])[0]
        try:ok=t['function']['name']=='get_metrics' and json.loads(t['function']['arguments'])=={'candidate':'A'}
        except (KeyError,ValueError):ok=False
        print('tool',model,level,r.get('actual'),ok,r.get('error'),flush=True)
        if not ok:continue
        hist.append(dict(role='assistant',content=r.get('answer',''),tool_calls=[t]))
        hist.append(dict(role='tool',tool_call_id=t['id'],content='{"correct_and_on_time":171,"correct_total":186,"elapsed_s":9}'))
        follow=invoke(sec,model,level,hist,limit=1400,tools=[fn]); save(out,dict(stage=2,**follow))
        print('reply',model,level,follow.get('status'),follow.get('answer')=='19',follow.get('error'),flush=True)
        if follow.get('status') in (401,403,429):break
if __name__=='__main__':main()
