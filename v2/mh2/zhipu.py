"""Minimal GLM adapter. In-memory key, no remote shell or service access."""
from __future__ import annotations
import hashlib,json,os,re,sys,ssl,time
from datetime import datetime,timezone
from pathlib import Path
from urllib.request import Request,build_opener,HTTPRedirectHandler,HTTPSHandler
from urllib.error import HTTPError
from typing import Any

MODELS=('glm-5.3-flash','glm-5.3','glm-5.4')
LEVELS=('low','high','max')
URL='https://open.bigmodel.cn/api/coding/paas/v4/chat/completions'
def ts():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')

class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args): return None

def invoke(secret:str,model:str,level:str,messages:list,*,limit=2800,timeout=85,tools=None,deadline=None):
    assert secret and model in MODELS and level in LEVELS
    if deadline is not None:
        if time.time()+5>=deadline: raise TimeoutError('wall deadline')
        timeout=max(2,min(timeout,int(deadline-time.time()-2)))
    body=dict(model=model,messages=messages,stream=False,thinking={'type':'enabled'},reasoning_effort=level,
              max_tokens=limit,temperature=1.0,top_p=0.95)
    if tools:body.update(tools=tools,tool_choice='auto')
    raw=json.dumps(body,ensure_ascii=False,separators=(',',':')).encode()
    req=Request(URL,data=raw,headers={'Content-Type':'application/json','Authorization':'Bearer '+secret})
    result={'utc':ts(),'model':model,'effort':level,'input_hash':hashlib.sha256(raw).hexdigest(),'max_tokens':limit}
    start=time.monotonic()
    try:
        op=build_opener(RejectRedirect,HTTPSHandler(context=ssl.create_default_context()))
        with op.open(req,timeout=timeout) as resp:
            result['status']=resp.status
            data=json.load(resp)
        choice=data['choices'][0]
        msg=choice['message']
        u=data.get('usage') or {}
        result.update(receipt=data.get('id'),actual=data.get('model'),finish=choice.get('finish_reason'),usage=u)
        if msg.get('content'):
            result['answer']=str(msg['content']).strip()[:8192]
        if msg.get('tool_calls'):
            result['tools']=[{'id':t['id'],'type':'function','function':{'name':t['function']['name'],'arguments':t['function']['arguments']}} for t in msg['tool_calls']]
    except HTTPError as exc:
        result.update(status=exc.code,wait=exc.headers.get('Retry-After',''))
        try:
            error=json.loads(exc.read())
            error=error.get('error',error)
            result['error']={'code':str(error.get('code'))[:25],'message':str(error.get('message','')).replace(secret,'<redacted>')[:240]}
        except Exception:result['error']='HTTP error'
    except Exception as exc:
        result['error']=type(exc).__name__
        if hasattr(exc,'reason'):result['error']+=':'+type(exc.reason).__name__
    result.update(seconds=round(time.monotonic()-start,4))
    for field in ['answer','tools','error','receipt']:
        if secret in json.dumps(result.get(field),ensure_ascii=False): result[field]='<redacted>'
    return result

def key():
    val=os.environ.get('ZHIPU_API_KEY') or sys.stdin.readline().strip()
    if not val:raise ValueError('Provide the credential through stdin or process environment.')
    return val
def save(path,r):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n'); f.flush();os.fsync(f.fileno())
def probe():
    sec=key()
    messages=[dict(role='user',content='连接检查。收到一个测量结果，正确完成 80 条，耗时 4 秒。请只输出每秒正确完成数这个整数。')]
    for model in MODELS:
        result=invoke(sec,model,'high',messages,limit=1024,timeout=50)
        save('night/api/probes.jsonl',result)
        print({k:v for k,v in result.items() if k not in ('receipt','input_hash','answer')},'correct=',result.get('answer')=='20',flush=True)
        if result.get('status') in (401,403,429) or not result.get('status'): break
if __name__=='__main__':probe()
