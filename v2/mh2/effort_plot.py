"""A local vector figure from verified, paired conditions only. The panels have separate units."""
from __future__ import annotations
import html
from statistics import mean
from .paired_evidence import REPORT,records
from .zhipu import MODELS

def chart_values():
    archive=records('archive_aggregate')
    events=records('wave_episodes')
    baseline=mean(int(r['greedy_gain']) for r in records('wave_reference'))
    values=[]
    for m in MODELS:
        groups=[]
        for level in ('low','max'):
            f,=[r for r in archive if (r['model'],r['effort'])==(m,level)]
            matched=[r for r in events if (r['model'],r['effort'])==(m,level)]
            tags={r['tag'] for r in matched}
            groups.append(tags)
            assert int(f['n'])==82 and len(tags)==len(matched)==16
            assert sum(int(r['calls']) for r in matched)==64
            values.append(dict(model=m,level=level,correct=int(f['exact']),
                         gain=mean(int(r['gain']) for r in matched),valid=sum(int(r['valid']) for r in matched)))
        assert groups[0]==groups[1]
    return values,baseline

def render(values,baseline):
    assert len(values)==6 and 0<baseline<=3600
    title='推理从 low 调到 max，读表和排程的变化不同'
    dark='#173044';gray='#415d70';muted='#587080';green='#04796c';orange='#b45316'
    colors={'low':green,'max':orange}
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="638" viewBox="0 0 1320 638" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title>',
        '<desc id="d">三款 GLM 的历史判断全对数均上升。逐波调度中，5.4 平均增量上升，另外两款下降。六组表现均低于当波贪心。</desc>',
        '<g font-family="PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, sans-serif">']
    def text(x,y,value,size=18,color=dark,weight=400,anchor='start'):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{html.escape(str(value))}</text>')
    def rect(x,y,w,h,color):
        parts.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" fill="{color}"/>')
    rect(0,0,1320,638,'#fcfcfa')
    text(32,46,title,30,dark,700)
    text(32,83,'每种颜色对应一个档位。两列的单位不同，条形从零开始。',19,gray)
    for x,k in [(1060,'low'),(1160,'max')]:
        rect(x,30,23,16,colors[k]);text(x+33,45,k,21,dark,600)
    rect(32,108,1256,1,'#cfdbdd')
    text(32,145,'决策模型',19,dark,600)
    text(190,145,'历史判断',20,dark,600)
    text(310,145,'全对 / 82 次',17,gray)
    text(625,145,'逐波排程',20,dark,600)
    text(748,145,'每 24 条请求比原序多命中的 token',17,gray)
    text(1270,145,'有效动作 / 64',18,dark,600,'end')
    for ix,(model,name) in enumerate(zip(MODELS,['5.3 Flash','5.3','5.4'])):
        y=173+ix*112
        rect(32,y-6,1256,98,'#f1f5f4' if ix%2==0 else '#fcfcfa')
        text(41,y+51,name,21,dark,600)
        for n,k in enumerate(('low','max')):
            a,=[v for v in values if v['level']==k and v['model']==model]
            assert 0<=a['correct']<=82 and 0<=a['gain']<=3600 and 0<=a['valid']<=64
            line=y+14+n*37
            text(178,line+16,k,15,colors[k],600,'end')
            for left,width,fraction in [(190,315,a['correct']/82),(625,393,a['gain']/3600)]:
                rect(left,line,width,20,'#dfe8e8')
                rect(left,line,width*fraction,20,colors[k])
            text(559,line+18,a['correct'],21,colors[k],600,'end')
            text(1132,line+18,f"+{a['gain']:,.2f}",21,colors[k],600,'end')
            text(1268,line+18,a['valid'],21,colors[k],600,'end')
    x=625+393*baseline/3600
    parts.append(f'<line x1="{x:.3f}" y1="166" x2="{x:.3f}" y2="497" stroke="{dark}" stroke-width="2" stroke-dasharray="5 5"/>')
    text(625,525,f'虚线为只看当前波的贪心策略，平均 +{baseline:,.2f}',18,gray,500)
    rect(32,547,1256,1,'#cfdbdd')
    text(32,580,'历史判断包含 41 道题的两种编号。逐波排程有 4 组到达序列，每组在 2 种框架和 2 档容量下回放。',18,muted)
    text(32,612,'逐波每步输出上限为 4,800 token，动作失败按原序执行。high 只完成一组到达序列，未纳入此图。',18,muted)
    parts.append('</g></svg>')
    return '\n'.join(parts)+'\n'
def create():
    values,base=chart_values()
    (REPORT/'effort_comparison.svg').write_text(render(values,base),encoding='utf8')
if __name__=='__main__':create()
