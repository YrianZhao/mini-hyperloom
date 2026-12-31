"""Download only pinned public objects. No GPU or credentials needed."""
import hashlib,json,os,sys,time,shutil,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

def check(p,entry):
    if p.stat().st_size!=entry['bytes']: return False
    h=hashlib.sha256()
    with p.open('rb') as fp:
        for block in iter(lambda:fp.read(8388608),b''):h.update(block)
    return h.hexdigest()==entry['sha256']

def fetch(pin):
    spec=json.loads(Path(pin).read_text())
    name=spec['name']
    dest=Path('models')/name
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    files=spec['files']
    remaining=sum(r['bytes'] - ((dest/(f+'.part')).stat().st_size if (dest/(f+'.part')).is_file() else 0)
                  for f,r in files.items() if not (dest/f).exists())
    if shutil.disk_usage(dest).free < remaining+7*1024**3:raise SystemExit('not enough free disk')
    def download(item):
        f,entry=item
        assert Path(f).name==f and not f.startswith('.')
        p=dest/f
        assert not p.is_symlink()
        if p.exists():
            if not check(p,entry): raise RuntimeError(f)
            return
        temp=dest/(f+'.part')
        assert not temp.is_symlink()
        start=time.time()
        print('getting',name,f,entry['bytes'],flush=True)
        for i in range(12):
            if shutil.disk_usage(dest).free<6*1024**3:raise RuntimeError('low disk')
            if temp.exists() and temp.stat().st_size>=entry['bytes']:
                if check(temp,entry):
                    temp.replace(p);return
                temp.unlink()
            base=['www.modelscope.cn','modelscope.cn'][i%2]
            url=f'https://{base}/models/Qwen/{name}/resolve/master/{f}'
            ret=subprocess.run(['curl','-fL','--proto','=https','--proto-redir','=https','--silent','--connect-timeout','15','--speed-limit','2048','--speed-time','90','--max-time','4000','-C','-','-o',str(temp),url],timeout=4030)
            if ret.returncode==0 and check(temp,entry):
                temp.replace(p)
                print('verified',f,round(time.time()-start,1),flush=True);return
            print('retry',f,i,ret.returncode,temp.stat().st_size if temp.exists() else 0,flush=True)
            if ret.returncode in (33,36) and temp.exists():
                print('range refused: retaining fragment for alternate host',flush=True)
            time.sleep(min(30,2**i))
        raise RuntimeError(f)
    workers=int(os.environ.get('MH2_FETCH_WORKERS','2'))
    if not 1<=workers<=4:raise ValueError('invalid concurrency')
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(download,sorted(files.items(),key=lambda pair:-pair[1]['bytes'])))
    config=json.loads((dest/'config.json').read_text())
    assert config['model_type'] in ('qwen3','qwen2')
    assert set(json.loads((dest/'model.safetensors.index.json').read_text())['weight_map'].values())=={f for f in files if f.endswith('safetensors')}
    print('DONE',name,len(files),flush=True)
if __name__=='__main__':fetch(sys.argv[1])
