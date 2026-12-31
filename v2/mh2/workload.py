"""Generate exact input-ID packets on CPU, before a device is acquired."""
from __future__ import annotations
import argparse,gzip,json,os,sys
from pathlib import Path
from .common import *

VOCAB=[
    '设备出库时由库管员复核标签，确认封签完好后再提交。',
    '校准记录保存在纸质手册和同步系统中。交接时逐项复核。',
    '常用备件放在仓库内侧。盘点批次应当在当天登记完毕。',
    '附件存放在专用收纳盒里。领用时一并检查附件清单。',
    '质检员按工位顺序处理传感器和阀门，完成后更新记录。',
    '夜班操作人员应先阅读交班记录，检查包装箱四角和封条。',
    '每次检验包含外观、配件、标签三项。维修工单由值班员保存。',
    '不同批次的绝缘套管按到货日期存放，避免混淆旧件和新件。',
    '每种物料都有独立货位。出现偏差时由两人复查入库单据。',
    '物流组负责在交接前复核备货数量，确认装箱材料符合要求。',
    '仓库与车间之间使用周转箱，回收时登记外观检查结论。',
    '设备安装后按说明完成首次校准，并将凭证单独归档。',
]
LENGTH={'S':128,'M':1024,'L':4096,'P':1536}
OUT={'S':24,'M':52,'L':110,'P':24}
CODES={'S':1,'P':1,'M':4,'L':9}

def layout(kind,n,gen):
    if kind=='id':return ['S']*n
    if kind in ('shared','distinct','scatter'):
        assert n%4==0
        return ['P']*n
    assert n%10==0
    types=list('SSSSSSMMML' if kind in ('steady','burst') else 'SSSSMMMMML')*(n//10)
    gen.shuffle(types)
    return types

def offsets(kind,n,rate):
    if kind not in ('scatter','steady','burst'):return [0.]*n
    if not 0 < rate <= 500:raise ValueError('bad fixed rate')
    def at(i):
        # One normalized cycle. Its first 20% carries 40% of requests.
        x=i/n
        if kind=='burst': x=x*.5 if x<=.4 else .2+(x-.4)/.75
        return round(x*n/rate,7)
    return [at(i) for i in range(n)]

def fabricate(tok,size,kind,split,seed,n,rate):
    # STEADY and BURST share lengths, answers and ticket sequence. SHARED and SCATTER use different
    # documents but the same mapping of four tickets per document.
    group='mixed' if kind in ('steady','burst') else 'prefix' if kind in ('shared','scatter','distinct') else kind
    gen=rng('v2',group,split,seed)
    types=layout(kind,n,gen)
    schedule=offsets(kind,n,rate)
    docs=list(range(n//4))*4 if kind in ('shared','scatter','distinct') else list(range(n))
    if kind in ('shared','scatter','distinct'):
        for i in range(4):
            part=docs[i*n//4:(i+1)*n//4]
            gen.shuffle(part)
            docs[i*n//4:(i+1)*n//4]=part
    cases=[]
    answers=set()
    for i,t in enumerate(types):
        # A randomized ticket label and stable code sequence, with no cross-job state.
        gt=','.join(str(gen.randrange(100000,1000000)) for _ in range(CODES[t]))
        while gt in answers:gt=','.join(str(gen.randrange(100000,1000000)) for _ in range(CODES[t]))
        answers.add(gt)
        cases.append((i,t,gt,gen.randint(1000,9999)))
    encode=lambda s:tok.encode(s,add_special_tokens=False)
    fill=[encode(s) for s in VOCAB]
    marker='__INSERT_MANUAL_HERE__'
    requests=[]
    for i,t,gt,ticket in cases:
        document=i if kind=='distinct' else docs[i]
        # Early namespace also isolates batches in the prefix cache without a
        # development endpoint. Each measured job has at most one batch per name.
        docgen=rng('manual',kind,split,seed,document)
        ident=f"{docgen.randrange(10**10,10**11):011d}"
        content=(f"档案{ident}。请原样抄写文末【交付码】中的全部内容，保留英文逗号，只输出编码，不要解释。\n"
                 f"手册摘录\n{marker}\n工单{ticket}。交付码如下。\n【交付码】{gt}【结束】")
        rendered=tok.apply_chat_template([dict(role='user',content=content)],tokenize=False,
                                          add_generation_prompt=True,enable_thinking=False)
        if size in ('8','14','17') and '<think>\n\n</think>' not in rendered: raise ValueError('thinking template')
        if rendered.count(marker)!=1:raise ValueError('marker')
        a,b=rendered.split(marker)
        left,right=encode(a),encode(b)
        budget=LENGTH[t]-len(left)-len(right)
        if budget<0:raise ValueError(f'insufficient space {t} {budget}')
        manual=[]
        while len(manual)<budget:manual.extend(docgen.choice(fill))
        # Try to terminate the filler at a complete Unicode character.
        while budget and tok.decode(manual[:budget]).endswith('\ufffd'):budget-=1
        ids=left+manual[:budget]+encode(' ')*(LENGTH[t]-len(left)-len(right)-budget)+right
        assert len(ids)==LENGTH[t] and tok.decode(ids).endswith(b)
        requests.append(dict(id=i,group=docs[i],kind=t,offset=schedule[i],max_tokens=OUT[t],
                             truth=gt,ids=ids,h=digest(ids)))
    return requests

def name_of(k,split,seed):
    return f'{k}-{split}-{seed}'
def read_pack(file):
    with gzip.open(file,'rb') as fp:return json.load(fp)

def make(spec):
    from transformers import AutoTokenizer
    size=spec['size']
    repo=Path('models')/MODEL[size]
    tok=AutoTokenizer.from_pretrained(str(repo),local_files_only=True,trust_remote_code=False)
    results=[]
    root=Path('packets')/spec['catalog']
    root.mkdir(parents=True,exist_ok=True)
    seen={}
    for b in spec['jobs']:
        k,split,seed=b['kind'],b['split'],b['seed']
        name=name_of(k,split,seed)
        if k not in FAMILIES:raise ValueError(k)
        cases=fabricate(tok,size,k,split,seed,b['n'],b.get('rate',0))
        payload=dict(name=name,**b,size=size,requests=cases)
        for item in cases:
            head=digest(item['ids'][:16])
            if head in seen and seen[head]!=name:
                raise ValueError('shared cache block across batches')
            seen[head]=name
        results.append(dict(name=name,**b,digest=digest(payload)))
        target=root/(name+'.json.gz')
        if target.exists():assert digest(read_pack(target))==digest(payload)
        else:target.write_bytes(gzip.compress(encoded(payload),compresslevel=3,mtime=0))
    path=root/'index.json'
    data={'batches':results,'spec':spec,'template':digest(tok.chat_template),'generator':digest(Path(__file__).read_bytes())}
    if path.exists(): assert read(path)==data
    else: write(path,data)
    print(spec['catalog'],len(results),sum(x['n'] for x in results),digest(data),flush=True)

if __name__=='__main__':make(read(sys.argv[1]))
