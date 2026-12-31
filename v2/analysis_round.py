"""Recreate round-level tables offline, using protocol and raw evidence only."""
from __future__ import annotations
from contextlib import redirect_stdout
import io,os,sys
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean,median
from mh2.findings import paired_cache
from mh2.common import read,write,digest
from mh2.measure import ROOT,lines,export,check_receipt
from mh2.inventory import api_rows,sum_api
from mh2.live import verify as validate_live,NAMES,LiveEpisode
from mh2.episode import group_score
from mh2.bank import calibration
from mh2.design import persist
from mh2.zhipu import MODELS
from blocks import MAIN,BLOCKS,PILOT,SMALL,CROSS,REPLICATE,publish,verify
from expansion import REPLAY,LIVE,make_views,CAPPED,MENUS
from receipts import snapshot
from provenance import overview
from prior_bank import rebuild
from coverage_audit import audit
from pools import schedule,interruptions
from contrasts import replay,project,grouped
from matched import physical,transfer,CARD_PAIRS
from diagnostics import analyze
from outcomes import analyze as explain_outcomes
from dashboard import create as dashboard

def offline():
    import socket
    assert __debug__
    def nope(event,args):
        # asyncio uses a process-local Unix socketpair to wake its event loop.
        if event == "socket.__new__" and args[1] == socket.AF_UNIX: return
        if event.startswith('socket.') or event in ('os.system','subprocess.Popen','os.exec','os.spawn'):
            raise PermissionError('network and process launches disabled for replay')
    sys.addaudithook(nope)

def hold_pairs(tag,protocol,cal,freeze,valid,jobs):
    """Reconstruct actual measurements even when the inner point repeats the baseline."""
    pairs=[]
    expected=set(freeze['selected'].values())-{'B'}
    order=list(zip(freeze['order'],jobs,strict=True))
    for pair,seed in enumerate(protocol['test_seeds'],1):
        [(base_id,base)]=[(c,j) for (p,r,c),j in order if p==pair and r=='A']
        compare=[(c,j) for (p,r,c),j in order if p==pair and r=='B']
        assert base_id=='B' and len(compare)==len(expected or {'B'})
        assert {cid for cid,j in compare}==(expected or {'B'})
        left=LiveEpisode(protocol,cal)
        left.add('B',base['run'],'test',seed)
        baseline=left.score['B']
        assert baseline==valid['scores'][pair-1]['B']
        ref={k:x['summary'] for k,x in left.rows['B'].items()}
        for cid,job in compare:
            if cid=='B':
                right=LiveEpisode(protocol,cal)
                right.add('B',job['run'],'test',seed)
                obs={k:x['summary'] for k,x in right.rows['B'].items()}
                metric=group_score(obs,ref,right.components,right.frame,base=False)
            else:
                left.add(cid,job['run'],'test',seed)
                metric=left.score[cid]
                assert metric==valid['scores'][pair-1][cid]
            pairs.append(dict(tag=tag,seed=seed,pair=pair,reference=base['run'],compared=job['run'],
                       point=freeze['menu'][cid],cid=cid,noise_only=cid=='B',base=baseline['G'],
                       observed=metric['G'],delta=metric['delta'],threshold=metric['threshold'],
                       ok=metric['ok'],violations=metric['violations'],margin=metric['delta']-metric['threshold'],
                       threshold_met=metric['accepted'],deployment_pass=cid!='B' and metric['accepted']))
    return pairs

def live_checks(tags,out):
    trials=[];moves=[];timeline=[];brief=[]
    validations=[]
    for tag in tags:
        root=ROOT/'live'/tag
        ds=read(root/'design.json')
        f=read(root/'frozen.json')
        c=read(root/'cal.json')
        assert c==calibration(c['calibration'])
        slot=tag[0]+'8b' if ds['size']=='8' else 'v17a'
        assert c['device']==read(ROOT/'plans'/(slot+'-batch.json'))['card']
        assert f['selected'].keys()==set(NAMES)
        assert len(f['menu'])==42 and len(ds['test_seeds'])==2
        details=validate_live(tag)
        valid=read(root/'validated.json')
        assert len(details)==6
        counted=0
        unique=set()
        known={'B'}
        for i in range(1,ds['budget']+2):
            rec=read(root/f'round{i}.json')
            assert rec['stage']==i
            for actor,v in sorted(rec['actions'].items()):
                move=v['action']
                assert set(v['prior'])<=known
                newly=move['unlocked']
                counted+=len(newly)
                for cid in newly:unique.add(cid)
                moves.append(dict(tag=tag,stage=i,model=actor,chosen_at=rec['decided'],prior=v['prior'],
                       valid=move['valid'],action=move,proposal=move.get('proposal'),
                       run=f['search'][newly[0]]['run'] if newly else None))
            assert not known.intersection(rec['physical'])
            known.update(rec['physical'])
            assert set(rec['physical'])==set(rec['order'])
        assert known==set(f['search'])==unique|{'B'}
        for cid,origin in f['search'].items():
            start=origin['start'];run=origin['run']
            assert start<f['time']
            timeline.append(dict(tag=tag,run=run,stage='base' if cid=='B' else 'search',choice=cid,
                      chosen=f['menu'][cid],assigned=None,started=start,freed=origin['freed']))
        b=read(ROOT/'jobs'/(tag+'hold.json'))['jobs']
        assert len(b)>=4 and len(b)%2==0
        first=f['order'][:len(b)//2];second=f['order'][len(b)//2:]
        assert first[0]==[1,'A','B'] and second[-1]==[2,'A','B']
        assert [j[1:] for j in first]==[j[1:] for j in reversed(second)]
        validations.extend(hold_pairs(tag,ds,c,f,valid,b))
        for j,(pair,role,cid) in zip(b,f['order'],strict=True):
            rd=ROOT/'runs'/j['run']
            status=read(rd/'cleanup.json')
            assert status['device']==c['device'] and status['ok'] and status['start']+5>f['time']
            assert check_receipt(rd)
            timeline.append(dict(tag=tag,run=j['run'],stage='test'+str(pair)+'-'+role,choice=cid,
                        chosen=f['menu'][cid],assigned=f['time'],started=status['start'],freed=status['freed']))
        for item in details:
            x=item['selected']
            assert x in ['B',*item['seen']] and f['selected'][item['method']]==x
            assert item['passed']==(x!='B' and item['pair1']['accepted'] and item['pair2']['accepted'])
            trials.append(dict(tag=tag,size=ds['size'],engine=ds['engine'],device=c['device'],
                method=item['method'],selected=x,point=f['menu'][x],seen=item['seen'],valid=item['valid'],
                search_G=f['scores'][x]['G'],search_keep=f['scores'][x]['keep'],
                base1=valid['scores'][0]['B']['G'],base2=valid['scores'][1]['B']['G'],
                gain1=item['pair1']['delta'],gain2=item['pair2']['delta'],
                accepted1=item['pair1']['accepted'],accepted2=item['pair2']['accepted'],
                passed=item['passed'],kept=item['keep'],pair1=item['pair1'],pair2=item['pair2']))
        brief.append(dict(tag=tag,card=c['device'],slots=6*ds['budget'],measures=counted,
                  distinct=len(unique),reused=counted-len(unique),hold_starts=len(b),submitted=len(set(f['selected'].values())),
                  passed=sum(r['passed'] for r in details),models_passed=sum(r['passed'] for r in details if r['method'] in MODELS)))
    for name,records in [('trials',trials),('actions',moves),('timeline',timeline),('overview',brief),('validation_pairs',validations)]:
        export(out/(name+'.csv'),records)
    return trials,brief

def against_default(rows,proposed,default):
    gaps=[r[proposed]-r[default] for r in rows]
    return {default+'_mean':mean(r[default] for r in rows),default+'_gap':mean(gaps),
            default+'_wins':sum(x>0 for x in gaps),default+'_ties':sum(x==0 for x in gaps),
            default+'_losses':sum(x<0 for x in gaps)}

def confirmation(matches,out):
    def stats(rs):
        passed=sum(r['accepted'] for r in rs);confirmed=sum(r['confirmed'] for r in rs)
        return dict(n=len(rs),passed=passed,repeated=sum(r['repeated_accepted'] for r in rs),confirmed=confirmed,
              confirmation_rate=confirmed/passed if passed else None,first_mean=mean(r['kept'] for r in rs),
              next_mean=mean(r['repeated_kept'] for r in rs),original_opps=sum(r['oracle']>0 for r in rs),
              repeated_opps=sum(r['repeated_oracle']>0 for r in rs),
              **against_default(rs,'kept','p0_original'),**against_default(rs,'repeated_kept','p0_repeat'))
    main=[r for r in matches if r['task'] in ('docs','traffic','shared','burst')]
    groups=['method','mode','effort','transition']
    if not main:return []
    res=[]
    for more in ([],['engine'],['same_device']):
        for key,rs in grouped(main,groups+more):
            res.append(dict(scope='_'.join(more) or 'all',**key,**stats(rs)))
    export(out/'confirmation.csv',res)
    return res

def regenerate(tags,live):
    rebuild()
    for k in tags:
        publish(k)
        if k in MAIN:make_views(k)
    expected=set(tags)|set(PILOT)|{k+s for k in tags if k in MAIN for s in ('m2','m3','cap')}
    for part in ['search','sealed']:
        assert {f.stem for f in (ROOT/part).glob('*.json')}==expected
    return [x for x in REPLAY if x in expected]

def cache_comparison(tags,out):
    rows=paired_cache(tags)
    for r in rows:
        t=r['tag']
        r['phase']='main' if t in MAIN else 'cross' if t in CROSS else 'C' if t in REPLICATE else 'small' if t in SMALL else 'pilot'
    assert len(rows)==30*len(tags)
    grouped_rows=[]
    for label,members in grouped(rows,['phase','engine','kind','split','chunk']):
        diff=[x['on_vs_off_correct_rps_pct'] for x in members if x['on_vs_off_correct_rps_pct'] is not None]
        grouped_rows.append(dict(**label,n=len(members),paired=len(diff),
            med_pct=median(diff) if diff else None,positive=sum(v>0 for v in diff),
            on_mean=mean(r['on_raw_rps'] for r in members),off_mean=mean(r['off_raw_rps'] for r in members)))
    export(out/'cache_pairs.csv',rows)
    export(out/'cache_summary.csv',grouped_rows)
    return rows

def render(out,strict=True):
    os.umask(0o077)
    assert not out.exists() or not any(out.iterdir())
    out.mkdir(parents=True,exist_ok=True)
    print('Rechecking measurements and admission logs',flush=True)
    done=list(BLOCKS)
    live=list(LIVE)
    tags=regenerate(done,live)
    pr=overview(out/'audit',strict)
    resources=snapshot(out/'resources',strict)
    cv=audit(out/'audit',strict=strict)
    accounts=schedule(out/'audit',strict=strict)
    failed,unavailable=interruptions(out/'audit',strict=strict)
    assert len(failed)==resources['api']['attempts']-resources['api']['success']
    assert not unavailable and all(x['complete']==x['sessions'] for x in cv)
    print('Replaying tools and comparisons',flush=True)
    trials,points,scores,pairs,portfolio,opts,stability=replay(tags,out/'agent',strict)
    analyze(trials,out/'agent',strict)
    explain_outcomes(trials,out/'agent',strict)
    live_trials,brief=live_checks(live,out/'live')
    available=[pair for pair in CARD_PAIRS if set(pair)<=set(done)]
    base,grid=physical(out/'engine',available) if available else ([],[])
    cache=cache_comparison([*done,*PILOT],out/'engine')
    matches=transfer(trials,out/'agent',done)
    confirms=confirmation(matches,out/'agent')
    agent_trials=[r for r in trials if r['method'] in MODELS]
    if strict:
        assert len(matches)==2*sum(1 for r in trials if r['tag'] in MAIN)
        assert len(base)==70 and len(grid)==1540 and len(live_trials)==24
        assert len(stability)==48
        assert len(brief)==4 and {z['tag'] for z in brief}==set(LIVE)
        counts=Counter(r['group'] for r in api_rows())
        assert sum(r['calls'] for r in agent_trials)==counts['agent']
        assert sum(r['calls'] for r in portfolio)==counts['portfolio']
        assert len(agent_trials)+len(portfolio)+12*len(live)==sum(r['sessions'] for r in cv)
        assert resources['valid']['good']==12*32+sum(4+x['distinct']+x['hold_starts'] for x in brief)
        assert resources['overlap']['max_parallel_gpu']<=5 and resources['overlap']['max_parallel_api']<=3
        assert dashboard(out,trials,live_trials,accounts,portfolio,opts)==len(agent_trials)
    result=dict(complete=strict,provenance=pr,resources=resources,blocks=done,pools=accounts,
      transport_failures=len(failed),unavailable=len(unavailable),
      matched_baselines=len(base),matched_cells=len(grid),episodes=len(agent_trials),
      references=len(trials)-len(agent_trials),portfolio=len(portfolio),live=brief,
      fixed_comparisons=len(matches),stability=len(stability),cache_pairs=len(cache))
    write(out/'results.json',result)
    print('Measurements',resources['gpu']['records'],'Agent',len(agent_trials),'plan',len(portfolio),'live',len(live),flush=True)
    return result
