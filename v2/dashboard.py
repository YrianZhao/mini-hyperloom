"""Build a portable offline reader from the same verified episode rows as the CSV files."""
from pathlib import Path
from collections import Counter
from itertools import product
import json
from mh2.agent_run import logfile
from mh2.portfolio import pathname
from mh2.zhipu import MODELS,LEVELS
from mh2.measure import ROOT
from mh2.common import encoded
from blocks import MAIN,REPLICATE,SMALL,PILOT
from expansion import CAPPED,MENUS
from decisions import MAIN as TASKS,FOLLOW
from contrasts import project,ep

def datasets(trials):
    rows=[]
    ix=project(trials)
    bases=('random','rule','tpe')
    fields=('band','tag','engine','task','method','mode','effort','kept','accepted',
        'point','auto_point','best_seen','auto_kept','oracle','random_gain','p0_keep',
        'p6_keep','menu','budget','base_ok','invalid','truncated','attempt_errors',
        'seen','total','reasoning','completion','est_credits','usage_missing','valid_submit')
    index=Counter()
    for t in trials:
        if t['method'] not in MODELS:continue
        label=t['tag'],t['task']
        obj={k:t[k] for k in fields}
        obj['path']=str(logfile(*label,t['method'],t['effort'],t['mode']).relative_to(ROOT))
        x=ep(*label,False)
        obj['tested']=[x.ids[p] for p in t['tested']]
        obj['basis']=x.ids['B']
        assert obj['auto_point']==x.ids[x.best(t['tested'])]
        for b in bases:
            orig=ix[(*label,b,'','control')]
            assert orig['auto_kept']==orig['kept']
            obj[b]=orig['kept']
        rows.append(obj)
        index[(t['band'],t['effort'],t['mode'],*label)]+=1
    expected={}
    for band,tags,tasks,levels,modes in [
        ('primary',MAIN,TASKS,LEVELS,['adaptive']),('primary',MAIN,TASKS,['high'],['batch','delayed']),
        ('extra',MAIN,FOLLOW,['high'],['adaptive']),('small',SMALL,TASKS,['high'],['adaptive']),
        ('old4',PILOT,TASKS,['high'],['adaptive']),('seedC',REPLICATE,TASKS,['high'],['adaptive']),
        ('cap',CAPPED,TASKS,LEVELS,['adaptive']),('menu2',MENUS[:4],TASKS,['high'],['adaptive']),
        ('menu3',MENUS[4:],TASKS,['high'],['adaptive'])]:
        for block,task,level,mode in product(tags,tasks,levels,modes):
            expected[(band,level,mode,block,task)]=len(MODELS)
    assert index==expected
    return rows

def plan_data(rows,oracles):
    blocks=[]
    expected=product(MAIN+REPLICATE+SMALL+PILOT,('one','shifts'))
    assert Counter((r['tag'],r['regime']) for r in oracles)==Counter(expected)
    for o in oracles:
        tag,regime=o['tag'],o['regime']
        fields=('tag','regime','n','valid_search','valid_test','max_gain','threshold','opportunity')
        block={k:o[k] for k in fields}
        label='1.7B' if tag in SMALL else '4B' if tag in PILOT else '8B'
        engine='vLLM' if tag[0]=='v' else 'SGLang' if tag[0]=='s' else 'vLLM 旧版'
        block.update(label=f'{label} · {engine} · {tag}',best=o['top_search']['codes'] if o['top_search'] else None,decisions=[])
        for r in rows:
            if (r['tag'],r['regime'])!=(tag,regime):continue
            cols=('model','effort','attempts_detail','selected','keep','accepted','truncated',
                  'explicitly_optimal','default_only_optimal','feasible','total')
            decision={k:r[k] for k in cols}
            file=pathname(tag,regime,r['model'],r['effort'])
            assert file.is_file() and file.with_suffix('.frozen.json').is_file()
            decision.update(path=str(file.relative_to(ROOT)))
            block['decisions'].append(decision)
        blocks.append(block)
    return blocks

def create(out,trials,live,accounts,plans,oracles):
    levels=['period','pool','attempts','success','rate_limited','peak','total','unknown_usage']
    cols=['tag','method','point','passed','kept','gain1','gain2','accepted1','accepted2','valid']
    blocks=plan_data(plans,oracles)
    assert len(plans)==108 and len(blocks)==20
    for b in blocks:
        levels_needed=LEVELS if b['tag'] in MAIN else ['high']
        assert Counter((d['model'],d['effort']) for d in b['decisions'])==Counter(product(MODELS,levels_needed))
    data=dict(episodes=datasets(trials),models=list(MODELS),portfolios=blocks,
              field=[{k:e[k] for k in cols} for e in live],
              pools=[{k:e[k] for k in levels} for e in accounts])
    assert len(live)==24 and len(accounts)==3
    js=encoded(data).decode().replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    assert json.loads(js)==json.loads(encoded(data))
    page=Path(__file__).with_name('mh2').joinpath('dashboard.html').read_text()
    assert page.count('@@TABLES@@')==1
    (out/'compare.html').write_text(page.replace('@@TABLES@@',js),encoding='utf8')
    return len(data['episodes'])
