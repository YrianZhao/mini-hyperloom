"""Train-only source summaries. The destination agent receives no target scores."""
from __future__ import annotations
from .common import *
from .episode import Episode,DESCR,parse_cfg,pack
from .measure import ROOT,export
from .design import persist
from .agent_run import source
import sys,re

JOINT=('docs','traffic','shared','burst')

def outline(ep):
    ordered=sorted(ep.points,key=lambda p:(-ep.score[p]['G'],ep.score[p]['max_tail'],p))
    base=ep.score['B']['G']
    names={'s':'SGLang','v':'vLLM','p':'vLLM'}
    def record(k):
        score=ep.score[k]
        return [*parse_cfg(ep.config[k]),round(score['G'],4),round(100*(score['G']/base-1),2) if base else None,score['violations']]
    fields={k:[DESCR[k],ep.rates.get(k,0),ep.frame[k]['limits']] for k in ep.components}
    payload=dict(model=MODEL[ep.meta['size']],engine=names[ep.engine]+' '+VERSIONS[ep.engine],
              workloads=fields,baseline=record('B'),pass_examples=[record(p) for p in ordered if ep.score[p]['ok']][:3],
              rejected=[record(p) for p in ordered if not ep.score[p]['ok']][:1])
    return ('另一个环境的同类型历史搜索记录。行=[服务并发,预填充参数,缓存,在途,策略,G,相对源基线百分差,未达条件列表]。'
            '可行示例和拒绝示例各按源G从高到低摘录。不同环境的框架参数语义、门槛、到达速率可能变化。'
            '不保证仍然适用，必须依照当前的测量结果重新判断。\n'+pack(payload))

def build(src,dst,mode):
    assert mode in ('transfer','scale') and src.task==dst.task and src.tag!=dst.tag
    a,b=src.meta['size'],dst.meta['size']
    if mode=='transfer':
        assert (src.engine,dst.engine)==('v','s') and a==b and a in ('8','17')
        assert set(src.ids.values())==set(dst.ids.values())
        for k in src.components:
            assert src.rows['B'][k]['sha']==dst.rows['B'][k]['sha']
    else:
        assert a=='17' and b=='8' and src.engine==dst.engine
    assert all('-search-' in r['packet'] for e in (src,dst) for rows in e.rows.values() for r in rows.values())
    best=src.best(src.points)
    mapped=[cid for cid,cfg in dst.config.items() if cfg==src.config[best]]
    assert len(mapped)<=1
    return dict(mode=mode,task=src.task,source=src.tag,target=dst.tag,source_rows=digest(src.rows),
                target_menu=digest(dst.config),message=outline(src),source_best=best,
                mapped=mapped[0] if mapped else None,config=src.config[best])

def filename(tag,task,mode):
    assert mode in ('transfer','scale') and task in JOINT and re.fullmatch('[a-z0-9-]{2,36}',tag)
    return ROOT/'hints'/f'{tag}_{task}_{mode}.json'
def prepare(src,dst,mode):
    x,y=source(src),source(dst)
    for task in JOINT:
        a,b=Episode(x,task),Episode(y,task)
        rec=persist(filename(dst,task,mode),build(a,b,mode))
        print(dst,task,digest(rec)[:16])
def get_prior(ep,mode):
    prior=read(filename(ep.tag,ep.task,mode))
    assert prior==build(Episode(source(prior['source']),ep.task),ep,mode)
    return prior
def report(trials,folder='report'):
    rows=[]
    for r in trials:
        if r['mode'] not in ('transfer','scale'):continue
        other=[z for z in trials if z['tag']==r['tag'] and z['task']==r['task'] and z['method']==r['method']
               and z['mode']=='adaptive' and z['effort']==r['effort']]
        if not other:continue
        assert len(other)==1;ref=other[0]
        dst=Episode(source(r['tag']),r['task'])
        prior=get_prior(dst,r['mode'])
        hold=Episode(read(ROOT/'sealed'/(r['tag']+'.json')),r['task'])
        m=prior['mapped']
        rows.append(dict(tag=r['tag'],task=r['task'],method=r['method'],effort=r['effort'],mode=r['mode'],
              origin=prior['source'],copy_target=m,copy_keep=hold.score[m]['keep'] if m else None,
              first_is_copy=(r['tested'] or [None])[0]==m if m else None,
              first_was_copy=(ref['tested'] or [None])[0]==m if m else None,
              from_zero=ref['kept'],with_prior=r['kept'],gap=r['kept']-ref['kept'],
              auto_from_zero=ref['auto_kept'],auto_with_prior=r['auto_kept'],auto_gap=r['auto_kept']-ref['auto_kept'],
              first_success_from_zero=ref['first_pass'],first_success_prior=r['first_pass'],
              cost_from_zero=ref['est_credits'],cost_prior=r['est_credits'],oracle=r['oracle']))
    if rows:export(ROOT/folder/'handoff.csv',rows)
    return rows

if __name__=='__main__':prepare(*sys.argv[1:])
