"""Reconstruct API probes and synthetic calibration; never calls the provider."""
from __future__ import annotations
import csv
from collections import defaultdict
from .agent_run import *
from .arc_audit import official_input,usage
from .measure import export

def probes():
    raw=load(ROOT/'api'/'probes.jsonl')
    assert len(raw)==len(MODELS)
    data=[]
    msg=[dict(role='user',content='连接检查。收到一个测量结果，正确完成 80 条，耗时 4 秒。请只输出每秒正确完成数这个整数。')]
    for r in raw:
        assert valid(r) and r['input_hash']==official_input(r,msg)
        data.append(dict(model=r['model'],level=r['effort'],stage='connect',finish=r['finish'],ok=r.get('answer')=='20',**usage(r)))
    fn={'type':'function','function':{'name':'get_metrics','description':'Return the baseline performance counters of candidate A.','parameters':{'type':'object','properties':{'candidate':{'type':'string','enum':['A']}},'required':['candidate']}}}
    rows=load(ROOT/'api'/'contract.jsonl')
    called={}
    assert len(rows)==2*len(LEVELS)*len(MODELS)
    for r in rows:
        assert valid(r)
        label=r['model'],r['effort']
        seq=[{'role':'user','content':'请先用 get_metrics 工具查询 A，然后仅返回框架 A 每秒按时答对数量（整数），不需要解释。'}]
        if r['stage']==1:
            assert label not in called
            t,=r['tools']
            good=t['function']['name']=='get_metrics' and json.loads(t['function']['arguments'])=={'candidate':'A'}
            called[label]=(r,t)
        else:
            assert r['stage']==2
            a,t=called[label]
            seq+=[dict(role='assistant',content=a.get('answer',''),tool_calls=[t]),
                  dict(role='tool',tool_call_id=t['id'],content='{"correct_and_on_time":171,"correct_total":186,"elapsed_s":9}')]
            good=r.get('answer')=='19'
        assert r['input_hash']==official_input(r,seq,[fn])
        data.append(dict(model=r['model'],level=r['effort'],stage='tool' if r['stage']==1 else 'return',
                     finish=r['finish'],ok=good,**usage(r)))
    assert len(called)==9
    export(ROOT/'report'/'probe_checks.csv',data)
    return data

def fixtures():
    controls=[]
    for root in sorted((ROOT/'api'/'agent').glob('fixture*')):
        tag=root.name
        bank=source(tag)
        for log in sorted(root.glob('*.jsonl')):
            q,m,l,mode=log.stem.split('_')
            ep=episode_of(bank,q)
            raw=load(log)
            agent,bad=restore(ep,mode,raw,m,l)
            assert agent.done and not bad
            assert receipt(agent,raw)==read(log.with_suffix('.frozen.json'))
            layout=digest(ep.config)[:12]
            for attempt in raw:
                r=attempt['response']
                a=attempt.get('action',{})
                controls.append(dict(experiment=tag,layout=layout,budget=r['max_tokens'],
                    hint=int('400' in agent.dialog[0]['content']),model=m,effort=l,mode=mode,
                    step=attempt['step'],stage=a.get('stage'),valid=int(bool(a.get('valid'))),
                    finish=r.get('finish'),**usage(r)))
    export(ROOT/'report'/'fixture_checked.csv',controls)
    first=ROOT/'history/interim/fixture.csv'
    if first.exists():
        with first.open(encoding='utf-8-sig',newline='') as f:early=list(csv.DictReader(f))
        with (ROOT/'report'/'fixture_checked.csv').open(encoding='utf-8-sig',newline='') as f:latest=list(csv.DictReader(f))
        assert len(early)==len(latest)==51
        old_to_new={};new_to_old={}
        for a,b in zip(early,latest,strict=True):
            u,v=a.pop('layout'),b.pop('layout')
            assert a==b and old_to_new.setdefault(u,v)==v and new_to_old.setdefault(v,u)==u
        assert len(old_to_new)==2
    return controls

def inspect():
    before=probes()
    tmp=fixtures()
    print('access',len(before),'input hashes reconstructed, correct',sum(r['ok'] for r in before))
    print('calibration',len(tmp),'input hashes reconstructed, valid',sum(r['valid'] for r in tmp))
    for tag in sorted(set(x['experiment'] for x in tmp)):
        a=[x for x in tmp if x['experiment']==tag and x['stage']=='measure']
        print(tag,a[0]['layout'],a[0]['budget'],a[0]['hint'],sum(x['valid'] for x in a),len(a))
    return before,tmp
if __name__=='__main__':inspect()
