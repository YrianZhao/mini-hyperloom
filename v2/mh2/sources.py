"""Pin the Qwen manifests once. ModelScope supplies the same HF weight shards."""
import concurrent.futures as cf
import json
import urllib.request
import pathlib
import re

REPOS = {'17':'Qwen3-1.7B','7c':'Qwen2.5-Coder-7B-Instruct','4':'Qwen3-4B-Instruct-2507','8':'Qwen3-8B','14':'Qwen3-14B','7':'Qwen2.5-7B-Instruct'}
def get(repo):
    def read(url):
        with urllib.request.urlopen(url,timeout=35) as response:
            return json.load(response)
    name=REPOS[repo]
    hf=read(f'https://huggingface.co/api/models/Qwen/{name}?blobs=true')
    ms=read(f'https://www.modelscope.cn/api/v1/models/Qwen/{name}/repo/files?Revision=master&Recursive=true')
    hf_files={r['rfilename']:r for r in hf['siblings']}
    catalog={}
    for row in ms['Data']['Files']:
        f=row['Name']
        if not (f in ['config.json','generation_config.json','merges.txt','tokenizer.json','tokenizer_config.json','vocab.json','model.safetensors.index.json'] or re.fullmatch('model-[0-9]+-of-[0-9]+[.]safetensors',f)): continue
        j=hf_files[f]
        sha=row['Sha256'].lower()
        assert len(sha)==64
        if f.endswith('safetensors'):
            assert (j['size'],j['lfs']['sha256'])==(row['Size'],sha)
        catalog[f]={'sha256':sha,'bytes':row['Size'],'ms_rev':row['Revision'],'hf_blob':j['blobId']}
    assert len(catalog)>7
    path=pathlib.Path('night/weights')/(repo+'.json')
    meta=dict(name=name,revision=hf['sha'],files=catalog)
    if not path.exists():
        path.write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    else:
        assert meta==json.loads(path.read_text())
    print(name,len(catalog),sum(r['bytes'] for r in catalog.values()),'shards agree across registries')
if __name__=='__main__':
    with cf.ThreadPoolExecutor(3) as ex:
        list(ex.map(get,REPOS))
