"""Bounded tool protocol. Allowed actions are precomputed candidate IDs only."""
from __future__ import annotations
from .episode import Episode,pack
from .common import digest
from .arc_audit import official_input
import json

SYS='你是一名推理服务调优工程师。只能使用给定观测。每次恰好调用一个指定工具，不输出解释、不发多次调用。'
MODES=('adaptive','delayed','batch','transfer','scale')
FOCUS=['client','batching','cache','tail','tradeoff','check']
PRED=['up','down','flat']
def function(name,description,fields):
    return dict(type='function',function=dict(name=name,description=description,
        parameters={'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}))
def enum(values):
    return dict(type='string',enum=list(values))
def schema(ep,seen,stage):
    if stage=='measure':
        return [function('measure','单次测量一个未测候选。focus 指实验关注点，expect 指相对 B 的 G 变化，超过 ±5% 为 up/down，区间内为 flat。',
                    {'id':enum([i for i in ep.points if i not in seen]),'focus':enum(FOCUS),'expect':enum(PRED)})]
    if stage=='submit':
        return [function('submit','提交一个已测候选，或退回 B。',{'id':enum(['B']+seen)})]
    if stage=='batch':
        return [function('batch','一次列出试验顺序。按顺序填写指定数量的不同非 B 候选。',
                    {'ids':dict(type='array',items=enum(ep.points),minItems=ep.budget,maxItems=ep.budget,uniqueItems=True)})]
    raise ValueError('bad stage')
def predict_label(g,base):
    return 'up' if g>base*1.05 else 'down' if g<base*.95 else 'flat'
def classify(reply,stage,points,seen,budget):
    # Invalid commands consume their attempt. Never parse a free-form command.
    tools=reply.get('tools') or []
    rejected=lambda reason:dict(valid=False,reason=reason,unlocked=[])
    if reply.get('finish') not in ('stop','tool_calls'):return rejected('finish')
    if len(tools)!=1:return rejected('tool_count')
    t=tools[0]
    if not t.get('id') or t['function']['name']!=stage:return rejected('wrong_action')
    try:
        data=json.loads(t['function']['arguments'])
    except (TypeError,ValueError):return rejected('bad_json')
    if not isinstance(data,dict):return rejected('not_an_object')
    if stage=='batch':
        ids=data.get('ids')
        if set(data)!={'ids'} or not isinstance(ids,list):return rejected('invalid_list')
        valid=[]
        for x in ids[:budget]:
            if isinstance(x,str) and x in points and x not in valid:valid.append(x)
        return dict(valid=len(ids)==budget==len(valid),reason='ok' if len(valid)==budget==len(ids) else 'invalid_slots',unlocked=valid)
    p=data.get('id')
    if not isinstance(p,str):return rejected('invalid_id')
    if stage=='submit':
        if set(data)!={'id'} or p not in ['B']+seen:return rejected('not_measured')
        return dict(valid=True,reason='ok',unlocked=[],proposal=p)
    if stage!='measure' or set(data)!={'id','focus','expect'}:return rejected('parameters')
    if p not in points or p in seen:return rejected('invalid_or_duplicate')
    if data['focus'] not in FOCUS or data['expect'] not in PRED:return rejected('prediction')
    return dict(valid=True,reason='ok',unlocked=[p],focus=data['focus'],expect=data['expect'])

class Session:
    def __init__(self,ep,mode='adaptive'):
        if mode not in MODES:raise ValueError(mode)
        self.ep=ep;self.mode=mode
        self.seen=[];self.moves=[]
        self.proposal=None
        more=('每回合调用 measure 选择一个未测配置，参考每次新反馈。用完预算后再调用 submit 提交。'
              if mode!='batch' else '没有逐步反馈，调用 batch 一次选择所有试验。系统按验收条件选择已测点。')
        role=SYS
        if ep.tag not in ('synthetic0','syntheticfixture3','syntheticfixture5'):
            role+='每轮是一次短决策。测量前不需要推演全部组合或复述输入。请控制每步推理在约400个token内，并立即调用工具，依靠工具返回的实测值迭代。'
        if mode=='delayed':
            role=role.replace('依靠工具返回的实测值迭代','在所有测量结束后使用实测值决策')
            more='每回合调用 measure 选择一个未测配置。测量结果暂存，用完预算后统一返回，再调用 submit 提交。'
        if mode in ('transfer','scale'):
            from .handoff import get_prior
            more+='\n'+get_prior(ep,mode)['message']
        self.dialog=[dict(role='system',content=role),dict(role='user',content=ep.offer()+'\n'+more)]
    @property
    def done(self):return len(self.moves)>=(1 if self.mode=='batch' else self.ep.budget+1)
    def prepare(self):
        if self.done:raise ValueError('session complete')
        i=len(self.moves)
        stage='batch' if self.mode=='batch' else 'measure' if i<self.ep.budget else 'submit'
        if stage=='measure':instruction=f'第{i+1}/{self.ep.budget}次，调用 measure。'
        elif stage=='batch':instruction=f'调用 batch，恰好选{self.ep.budget}个。'
        else:instruction='测量结束。调用 submit。只可提交 '+','.join(['B']+self.seen)+'。'
        if self.mode=='delayed' and stage=='submit':
            instruction='已测结果 '+pack([self.ep.visible[p] for p in self.seen])+'\n'+instruction
        messages=self.dialog+[dict(role='user',content=instruction)]
        return stage,messages,schema(self.ep,self.seen,stage)
    def determine(self,r):
        stage,messages,tools=self.prepare()
        action=classify(r,stage,self.ep.points,self.seen,self.ep.budget)
        return stage,action
    def advance(self,r,verify=True):
        stage,messages,tools=self.prepare()
        if verify:
            assert r.get('status')==200 and r.get('actual')==r['model']
            assert r['input_hash']==official_input(r,messages,tools)
        action=classify(r,stage,self.ep.points,self.seen,self.ep.budget)
        self.seen.extend(action['unlocked'])
        result=dict(stage=stage,**action)
        if stage=='submit':
            self.proposal=action.get('proposal')
        elif stage=='batch':
            self.proposal=self.ep.best(self.seen)
        elif action['valid']:
            p=action['unlocked'][0]
            data=self.ep.visible[p]
            emitted=pack({'id':p,'pending':True}) if self.mode=='delayed' else pack(data)
            result.update(feedback=digest(data),actual_change=predict_label(self.ep.score[p]['G'],self.ep.score['B']['G']))
            if self.mode=='delayed':
                result['delivered_at']='submit'
                result['delivery_sha']=digest(emitted.encode())
            # Only the explicit tool call and aggregated measurement are retained.
            self.dialog=messages+[dict(role='assistant',content='',tool_calls=r['tools']),
                                  dict(role='tool',tool_call_id=r['tools'][0]['id'],content=emitted)]
        else:
            self.dialog=messages+[dict(role='user',content='本次工具调用无效，已消耗一次。未解锁候选。')]
        self.moves.append(result)
        return result
    def brief(self):
        return dict(mode=self.mode,seen=list(self.seen),proposal=self.proposal,
                    auto=self.ep.best(self.seen),moves=list(self.moves),done=self.done)
