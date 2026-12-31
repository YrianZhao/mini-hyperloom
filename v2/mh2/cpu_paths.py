"""Plot decision paths at equal physical trial budgets. No GUI or external scripts."""
from __future__ import annotations
import html,itertools,math
from pathlib import Path
from .host_design import BASE,prefix,workspace,NAMES
from .stress_design import area,ACTORS,CONDITIONS
from .common import read
from .measure import export,lines
from .episode import parse_cfg
from .replay_report import totals
from .zhipu import MODELS

def trajectory(e,stress,results):
    if stress:
        from .stress_run import setup
        folder=area(e)
        ep=setup(e,3)
    else:
        from .host_loop import context
        folder=workspace(e)
        ep=context(3,e)
    rounds=[read(folder/f'round{i}.json') for i in range(1,5)]
    reference=ep.score['B']
    threshold=max(.05*reference['G'],2*ep.cal['sigma'])
    def eligible(cid):
        r=ep.score[cid]
        return r['G']-reference['G'] if r['ok'] and r['G']-reference['G']>=threshold else 0.
    points=[]
    actors=ACTORS if stress else NAMES
    by_actor={x['actor']:x for x in results}
    assert set(by_actor)==set(actors)
    for m in actors:
        seen=[];cost=0;log=[]
        is_model=m in CONDITIONS or m in MODELS
        for i,r in enumerate(rounds,1):
            a=r['actions'][m]
            assert a['prior']==seen
            sel=a['action']
            unlocked=sel['unlocked']
            if is_model:log+=lines(folder/f'api-{m}-{i}.jsonl')
            seen+=unlocked
            cid=unlocked[0] if unlocked else None
            if cid:
                s=ep.score[cid]
                cost+=s['end']-s['begin']
            best=ep.best(seen)
            gain=eligible(best)
            actual=by_actor[m]
            assert math.isclose(gain,max([eligible(k) for k in seen]+[0]))
            info=totals(log)
            points.append(dict(engine=e,task='shift' if stress else 'priority',actor=m,step=i,seen=seen[:],
                choice=cid,valid=sel['valid'],predicted=sel.get('expect'),
                proposed=sel.get('proposal') if i==4 else None,reference_G=reference['G'],threshold=threshold,
                current_G=ep.score[cid]['G'] if cid else None,current_ok=ep.score[cid]['ok'] if cid else None,
                auto=best,search_gain=gain,threshold_pass=gain>0,distinct_measured=len(seen),
                isolated_worker_s=cost,total_tokens=info['total'],estimated_credits=info['est_credits'],
                API_s=info['seconds'],submitted_gain=eligible(actual['chosen']) if i==4 else None,
                confirmed_gain=actual['gain'] if i==4 else None,confirmed=actual['passed'] if i==4 else None))
    return points

def display_name(m):
    if m in CONDITIONS:
        model,l,mode=CONDITIONS[m]
        return display_name(model)+' '+l+('  延后' if mode=='delayed' else '')
    return {'random':'随机','rule':'规则','tpe':'分类 TPE','glm-5.3-flash':'Flash','glm-5.3':'5.3','glm-5.4':'5.4'}[m]
def diagram(path,e,stress,points):
    """Small multiples keep identical curves visible. Numeric table and bars use the same scale."""
    methods=list(dict.fromkeys(q['actor'] for q in points))
    if stress:methods=methods[:3]+sorted(methods[3:],key=lambda k:(
            CONDITIONS[k][2],('low','high','max').index(CONDITIONS[k][1]),MODELS.index(CONDITIONS[k][0])))
    title=('vLLM' if e=='v' else 'SGLang')+'   /   '+('紧急时限收紧，复验更换手册' if stress else '优先级工单')
    w=1120;h=204+len(methods)*48
    x=[261,407,553,711,870]
    max_gain=max([.0001]+[q[k] or 0 for q in points for k in ('search_gain','submitted_gain','confirmed_gain')])
    scale=math.ceil(max_gain*100)/100
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
         '<title>'+html.escape(title)+'</title>',
         '<desc>前三步为搜索样本上逐步取得的最佳合格增量，最后两列分别为提交项在搜索和复验上的增量。</desc>',
         f'<rect width="{w}" height="{h}" fill="#fcfbf7"/>',
         '<g font-family="PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif" fill="#173043">']
    def text(x,y,s,n=16,color='#173043',weight=400,pos='start'):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{n}" font-weight="{weight}" text-anchor="{pos}">'+html.escape(s)+'</text>')
    text(28,37,title,24,weight=650)
    text(28,68,'每秒按时答对数相对 B 的合格增量   ·   Qwen3-1.7B，CPU 实测   ·   前三列显示已探索集合的最高合格值',16,'#3c5863')
    text(28,111,'决策方法',15,weight=650)
    for pos,name in zip(x,['第 1 步','第 2 步','第 3 步','实际提交','两批复验']):
        text(pos,111,name,15,weight=650,pos='middle')
    text(1034,111,'估算积分',15,weight=650,pos='middle')
    for i,m in enumerate(methods):
        ys=124+i*48
        steps=[q for q in points if q['actor']==m]
        assert [q['step'] for q in steps]==[1,2,3,4]
        final=steps[-1];gains=[q['search_gain'] for q in steps[:3]]+[final['submitted_gain'],final['confirmed_gain']]
        out.append(f'<rect x="21" y="{ys}" width="1078" height="47" fill="'+('#f1f4f3' if i%2==0 else '#ffffff')+'"/>')
        text(30,ys+28,display_name(m),16,weight=530)
        for j,(pos,v) in enumerate(zip(x,gains)):
            c='#31688a' if j<3 else '#936018' if j==3 else '#097463'
            value=f'{v:.4f}' if v else '0'
            text(pos,ys+23,value,16,c if v else '#65727b',650 if j==4 else 450,'middle')
            out.append(f'<rect x="{pos-54}" y="{ys+32}" width="108" height="4" fill="#dfe5e5"/>')
            if v:out.append(f'<rect x="{pos-54}" y="{ys+32}" width="{108*v/scale:.3f}" height="4" fill="{c}"/>')
        text(1034,ys+28,f'{final["estimated_credits"]:.2f}' if final['estimated_credits'] else '—',16,'#445c6b',450,'middle')
    text(28,h-43,'提交列只看提交项在搜索批上的表现。复验列要求两批均过线，显示两次增量的平均值。零值含未通过和回退。',15,'#3c5863')
    text(28,h-18,f'条形长度在图内统一按 0 至 {scale:.2f} 条/秒绘制。积分含全部决策调用，未含推理服务成本。每行只是一局。',15,'#3c5863')
    out.extend(['</g>','</svg>'])
    path.write_text('\n'.join(out)+'\n',encoding='utf8')

def generate(e,stress,results):
    if not results:return
    pts=trajectory(e,stress,results)
    label='stress_'+e if stress else prefix(e)
    out=BASE/'report'/(label+'_path')
    export(out.with_suffix('.csv'),pts)
    diagram(out.with_suffix('.svg'),e,stress,pts)
    print(label,'decision steps',len(pts))
