"""Adaptive offline search over a measured support. No socket, API or shell here.

An episode can be built from a search bank alone. Calls never use a held-out
score, whether or not a corresponding result has already been collected.
"""
from __future__ import annotations
import json,math,random
from collections import Counter
from .common import FAMILIES,digest,encoded,rng,MODEL

MIXES={'docs':('shared','distinct','scatter'),'traffic':('steady','burst')}
TASKS=FAMILIES+tuple(MIXES)
FEATURES=('seqs','chunk','cache','cap','policy')
DESCR={
'id':'全部到齐，128 token 的单码提取，只可调整在途上限。',
'skew':'全部到齐，短中长 4:5:1，输入分别 128/1024/4096，生成 1/4/9 组编码。',
'shared':'全部到齐，1536 token 文档，每份用于 4 单，打散。',
'distinct':'全部到齐，1536 token 文档，内容独立，保留虚拟组号。',
'scatter':'每份文档 4 单，分散均匀到达，每单输入 1536 token。',
'steady':'平稳流，短中长 6:3:1，输入 128/1024/4096，生成 1/4/9 组编码。',
'burst':'与平稳流相同的均速和长度比例，前 20% 的时段到达 40% 的请求。'
}
def pack(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def short(x):return None if x is None else round(x,5)
def parse_cfg(c):return tuple(c[k] for k in FEATURES)
def conditions(cfg):
    return tuple(cfg[k] for k in FEATURES)
def get_components(kind):return MIXES.get(kind,(kind,))

def group_score(obs,reference,components,cal,base=False):
    """Combine repeated sub-workloads by equal arithmetic weights."""
    states=[];delta=[];margins=[];causes=[];fresh=[]
    for k in components:
        s=obs[k];b=reference[k]
        need=.98 if k in ('id','shared','distinct','scatter') else .95
        if s['correct']/s['n']<need:causes.append(k+'.quality')
        if s['correct']/s['n']+1e-10<b['correct']/b['n']-.01:causes.append(k+'.quality_drop')
        if s['truncated'] or s['errors']:causes.append(k+'.incomplete')
        for g,v in s['groups'].items():
            if v['p95']>cal[k]['limits'][g]:causes.append(k+'.p95.'+g)
            if g=='L' and v['timeouts']:causes.append(k+'.long_timeout')
        if len(components)>1 and s['G']<.95*b['G']:causes.append(k+'.protected_G')
        states.append(s['G']);delta.append(s['G']-b['G'])
        margins.append(max(.5,.05*b['G'],2*cal[k]['sd']))
        fresh.append(len(set(s['bad'])-set(b['bad'])))
    avg=lambda v:sum(v)/len(v)
    accepted=not causes and avg(delta)>=avg(margins) and not base
    return dict(ok=not causes,violations=causes,G=avg(states),delta=avg(delta),
               threshold=avg(margins),accepted=accepted,keep=avg(delta) if accepted else 0,
               max_tail=max(x['p95'] for x in obs.values()),new_errors=sum(fresh))

def compact_obs(s):
    return [s['correct'],s['timely'],s['truncated'],s['errors'],short(s['wall_s']),short(s['G']),
            {k:short(v['p95']) for k,v in s['groups'].items()},short(s['ttft_p95']),
            short(s['queue_p95']),short(s['hit_ratio']),s['out_tok'],s.get('preempts')]

class Episode:
    def __init__(self,bank,task,*,salt='',budget=None):
        self.task=task
        self.components=get_components(task)
        self.meta=bank['meta']
        self.rates=self.meta.get('rates',{})
        self.tag=self.meta['tag']
        self.engine=self.meta['engine']
        self.key=self.tag+'-'+task+('-'+salt if salt else '')
        self.budget=budget or self.meta.get('budget') or (3 if task=='id' else 4 if self.engine=='p' else 6)
        self.frame={k:bank['bank'][k] for k in self.components}
        lookup={k:{tuple(r['profile']):r for r in v['items'].values()} for k,v in self.frame.items()}
        a=sorted(set.intersection(*(set(l) for l in lookup.values())))
        # Counterfactual starts reuse actual rows. They are not new observations.
        b={'docs':(4,2),'traffic':(1,1)}.get(task,(0,0))
        if 'reference' in self.meta:b=tuple(self.meta['reference'])
        a.remove(b)
        layout=self.key
        if self.tag in ('syntheticfixture3','syntheticfixture4','syntheticfixture5'):
            layout=layout.replace(self.tag,'syntheticfixture2')
        rng('permute-v1',layout).shuffle(a)
        self.ids={'B':b,**{f'C{i:02d}':v for i,v in enumerate(a,1)}}
        self.points=list(self.ids)[1:]
        assert self.budget<=len(self.points)
        self.config={};self.score={};self.visible={};self.rows={}
        base={k:lookup[k][b]['summary'] for k in self.components}
        for cid,point in self.ids.items():
            rows={k:lookup[k][point] for k in self.components}
            self.rows[cid]=rows
            configs=[r['cfg'] for r in rows.values()]
            assert all(c==configs[0] for c in configs)
            self.config[cid]=configs[0]
            obs={k:r['summary'] for k,r in rows.items()}
            score=group_score(obs,base,self.components,self.frame,cid=='B')
            self.score[cid]=score
            self.visible[cid]={'id':cid,'data':{k:compact_obs(obs[k]) for k in self.components}}
        assert len(set(parse_cfg(v) for v in self.config.values()))==len(self.config)
        self.start_threshold=self.score['B']['threshold']

    def offer(self):
        rows=[[cid,*parse_cfg(c)] for cid,c in self.config.items()]
        multi=len(self.components)>1
        spec={}
        for k in self.components:
            s=self.rows['B'][k]['summary']
            spec[k]=[DESCR[k],s['n'],self.rates.get(k) or None,self.frame[k]['limits'],
                     .98 if k in ('id','shared','distinct','scatter') else .95]
        frame='SGLang' if self.engine=='s' else 'vLLM'
        chunk='预填充分块' if self.engine=='s' else '单步总 token 预算'
        joint='各负载共用一个配置，G等权平均，任何一项G不得比本项B降低超过5%。' if multi else ''
        return (f'优化 {MODEL[self.meta["size"]]} / {frame} 单卡 BF16 服务。B为现状。搜索与新输入复核分离。'
                +f'只能测{self.budget}个互异的非B候选。目标是复核合格后最大化每秒按时答对数G。'
                +'G=按时答对数/整批秒数。每类P95须不超过各自时限；正确率须达到最低值且比B下降不超过1个百分点，零截断、零错误。'
                +joint+f'要部署需复核G比B至少提高{self.start_threshold:.5f}条/秒。无把握可最终保留B。'
                +'\n场景：[描述,总数,每秒速率或null,每类时限ms,最低正确率] '+pack(spec)
                +f'\n候选：[代号,服务并发上限,{chunk},前缀缓存1开0关,客户端在途上限,策略]。group在已到达内按组，short优先短任务且等待750ms后恢复FIFO。\n'+pack(rows)
                +'\n观测：[答对数,按时答对数,截断数,错误数,秒,G,各类P95毫秒,首段P95毫秒,客户端排队P95毫秒,缓存命中率,输出token,抢占数]。null表示缺失。'
                +'\n已知 '+pack(self.visible['B']))

    def best(self,seen):
        ids=['B']+list(dict.fromkeys(seen))
        ok=[p for p in ids if self.score[p]['ok']]
        return min(ok,key=lambda p:(-self.score[p]['G'],self.score[p]['max_tail'],p)) if ok else 'B'
    def outcome(self,seen,submit):
        valid=submit in ['B']+list(seen)
        chosen=submit if valid else 'B'
        requested=self.score[chosen]
        found=max([self.score[p]['keep'] for p in seen] or [0])
        oracle=max(self.score[p]['keep'] for p in self.ids)
        first=next((i for i,p in enumerate(seen,1) if self.score[p]['accepted']),None)
        return dict(id=chosen,valid_submit=valid,seen=len(seen),first_pass=first,search_ok=requested['ok'],
                    kept=requested['keep'],best_seen=found,oracle=oracle,regret=oracle-requested['keep'],
                    accepted=requested['accepted'],delta=requested['delta'],reasons=requested['violations'],
                    base_ok=self.score['B']['ok'],any_feasible=any(s['ok'] for s in self.score.values()))

def distance(x,y):
    return sum(x[k]!=y[k] for k in FEATURES)

def suggest(ep,method,seen,r):
    options=[c for c in ep.points if c not in seen]
    if not options:raise ValueError('no untested point')
    cfg=ep.config
    if method=='random':return r.choice(options)
    if method=='rule':
        best=ep.best(seen)
        base=cfg[best]
        order=['cache','cap','policy','seqs','chunk']
        def key(p):
            c=cfg[p]
            # Prefer restoring the cache, otherwise a single changed coordinate.
            fix=base['cache']==0 and c['cache']==1
            differing=[k for k in order if base[k]!=c[k]]
            return (not fix,len(differing),[order.index(k) for k in differing],-c['cap'],-c['seqs'],
                    -c['chunk'],c['policy'],p)
        return min(options,key=key)
    if method=='tpe':
        # Smoothed factorized TPE on a finite categorical support. Density
        # estimates use observations from this episode only, baseline included.
        tried=['B']+seen
        def spread(c):return min(distance(cfg[t],cfg[c]) for t in tried)
        if len(seen)<min(3,ep.budget-1):
            return max(options,key=lambda c:(spread(c),r.random()))
        tried.sort(key=lambda x:(not ep.score[x]['ok'],-ep.score[x]['G'],ep.score[x]['max_tail'],x))
        cut=math.ceil(len(tried)*.30)
        def lpdf(c,obs):
            out=0
            for k in FEATURES:
                count=sum(cfg[o][k]==cfg[c][k] for o in obs)
                m=len({v[k] for v in cfg.values()})
                out+=math.log((count+1)/(len(obs)+m))
            return out
        return max(options,key=lambda c:(lpdf(c,tried[:cut])-lpdf(c,tried[cut:]),spread(c),r.random()))
    raise ValueError('unknown baseline')

def traditional(ep,method,repeat=0):
    r=rng('baseline-v1',method,ep.key,repeat)
    seen=[]
    for _ in range(ep.budget):seen.append(suggest(ep,method,seen,r))
    return dict(method=method,repeat=repeat,seen=seen,proposal=ep.best(seen))
