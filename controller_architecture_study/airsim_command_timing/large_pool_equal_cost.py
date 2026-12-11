"""Freeze matched-cost ten-model A/C calendars and execute the AirSim holdout."""
import argparse
from pathlib import Path
from shutil import copyfile
from statistics import mean

from .fullroute_plan import write_json
from .joint18_catalog import RESULTS
from .large_pool_flight import geometry, run_case, safe_budget, scene, settings
from .large_pool_profile import MODELS
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_study import table


PREVIOUS=RESULTS/'central_large_pool_20261210_001'
SIZE=(3,12)
WINDOW_MS=360
TOLERANCE=.03


def freeze_design(out):
    path=out/'equal_cost_design.json'
    if path.exists():return read(path)
    base=read(PREVIOUS/'formal_freeze.json')
    profile=PREVIOUS/'profile/profile.json'
    if base['profile']!=digest(profile):raise ValueError('previous online policy profile changed')
    dev=[]; holdout=[]
    for n in SIZE:
        for direction in (1,-1):
            tag='original' if direction==1 else 'mirror'
            c=scene(n,'reverse',4.5,direction,1,True)
            dev.append(dict(n=n,case=c,direction=direction,tag=tag,order='CA' if direction==1 else 'AC'))
        for variant,(shape,level,seed,spread,narrow,label) in enumerate((
                ('single',4.25,7,False,False,'新路线：4.25 单弯'),
                ('reverse',4.,5,True,False,'已知路线、新初态：普通门反向双弯'),
                ('reverse',5.,6,False,True,'已知路线、新初态：窄门反向双弯'))):
            for direction in (1,-1):
                block=2*variant+(1 if direction==1 else 2)
                c=scene(n,shape,level,direction,seed,spread,narrow)
                check=geometry(c)
                holdout.append(dict(n=n,block=block,case=c,direction=direction,label=label,geometry=check,
                                    order='AC' if block%2 else 'CA'))
    design=dict(development=dev,holdout=holdout,initial_period_ms=168,cost_tolerance=TOLERANCE,window_ms=WINDOW_MS,
                models=list(MODELS),profile_sha256=base['profile'],board_sha256=base['board_sha256'],
                plugin_sha256=base['plugin_sha256'])
    write_json(path,design)
    return design


def eligible(rows):
    return all(r.get('finished') and r.get('contact') is False and r.get('timing') for r in rows)


def cost_gap(a,c):
    return (mean(r['dpu_us'] for r in a)-mean(r['dpu_us'] for r in c))/mean(r['dpu_us'] for r in c)


def tune(out,args,client,profile,design):
    selection={}
    for n in SIZE:
        dev=[d for d in design['development'] if d['n']==n]
        a=[]; c=[]; period=design['initial_period_ms']
        for row in dev:
            for mode in row['order']:
                dynamic=mode=='C'
                name=f"dev_{n:02}_{row['tag']}_{'C' if dynamic else f'A{period}'}"
                info=run_case(out,args,client,name,row['case'],([(180,8)] if dynamic else [(period,18)])*n,profile,dynamic)
                (c if dynamic else a).append(dict(trial=name,**info))
        gap=cost_gap(a,c) if eligible(a+c) else None
        report=dict(first_a=a,c=c,first_gap=gap,period_ms=None)
        if gap is not None and abs(gap)>TOLERANCE:
            corrected=round(period*(1+gap)); a=[]
            report['corrected_period_ms']=corrected
            for row in dev:
                name=f"corrected_{n:02}_{row['tag']}_A{corrected}"
                info=run_case(out,args,client,name,row['case'],[(corrected,18)]*n,profile)
                a.append(dict(trial=name,**info))
            gap=cost_gap(a,c) if eligible(a+c) else None
            report['corrected_a']=a
            period=corrected
        report.update(final_gap=gap,period_ms=period if gap is not None and abs(gap)<=TOLERANCE else None)
        selection[str(n)]=report
        write_json(out/'cost_selection.json',selection)
        print('COST MATCH',n,'period',report['period_ms'],'relative gap',gap,flush=True)
    return selection


def check_grid(c,planned,period_ms,adaptive):
    for i,v in enumerate(c['vehicles']):
        jobs=[j for j in planned if j['vehicle']==v]
        mandatory=list(range(c['initial_phase_ms'][i],c['duration_ms'],period_ms))
        assert [j['release_ms'] for j in jobs if not j.get('optional')]==mandatory
        assert [j['release_ms'] for j in jobs if j.get('optional')]==([t+90 for t in mandatory[:-1]] if adaptive else [])
        assert all(j['model']==(8 if adaptive else 18) for j in jobs)


def freeze_formal(out,profile,design,selection,sizes=SIZE):
    path=out/'formal_freeze.json'
    if path.exists():return read(path)
    runs=[]; paused=[]
    for r in design['holdout']:
        if r['n'] not in sizes:continue
        n=r['n']; c=r['case']; period=selection[str(n)]['period_ms']
        if period is None:
            paused.extend(dict(n=n,block=r['block'],arm=k,reason='development cost-match gate') for k in r['order'])
            continue
        for arm in r['order']:
            adaptive=arm=='C'; grid_ms=180 if adaptive else period
            configs=[(grid_ms,8 if adaptive else 18)]*n
            jobs=table(c,configs,adaptive); check_grid(c,jobs,grid_ms,adaptive)
            budget,limits=safe_budget(c,jobs,profile)
            if not limits['feasible']:raise RuntimeError('formal schedule fails the frozen admission test')
            runs.append(dict(id=f"formal_{n:02}_{r['block']:02}_{arm}",n=n,block=r['block'],arm=arm,
                             case=c,label=r['label'],direction=r['direction'],configs=configs,jobs=jobs,budget_us=budget,
                             policy=settings(c,profile,adaptive),limits=limits))
    f=dict(rows=runs,paused=paused,design_sha256=digest(out/'equal_cost_design.json'),
           selection_sha256=digest(out/'cost_selection.json'),profile_sha256=design['profile_sha256'],
           board_sha256=design['board_sha256'],plugin_sha256=design['plugin_sha256'],window_ms=WINDOW_MS,cost_tolerance=TOLERANCE)
    write_json(path,f)
    print('FORMAL FREEZE',len(runs),'paused',len(paused),'sha256',digest(path),flush=True)
    return f


def check_hashes(out,f):
    for key,file in (('design_sha256','equal_cost_design.json'),('selection_sha256','cost_selection.json'),
                     ('profile_sha256','profile/profile.json')):
        if f[key]!=digest(out/file):raise ValueError('frozen input has changed: '+file)


def run(out,args,client,profile):
    design=freeze_design(out)
    if (digest(out/'profile/profile.json')!=design['profile_sha256'] or
            (out/'runtime/board_verify.log').read_text().splitlines()[-1].split()[0].lower()!=design['board_sha256'].lower() or
            (out/'runtime/plugin_hash.txt').read_text().strip().lower()!=design['plugin_sha256'].lower()):
        raise RuntimeError('board, plugin or profile does not match previous round')
    if args.retry_equal_cost_12:
        out,f=retry_12(out,args,client,profile,design)
    else:
        path=out/'formal_freeze.json'
        f=read(path) if path.exists() else freeze_formal(out,profile,design,tune(out,args,client,profile,design))
    check_hashes(out,f)
    for row in f['rows']:
        run_case(out,args,client,row['id'],row['case'],row['configs'],profile,row['arm']=='C')


def retry_12(base,args,client,profile,design):
    initial=read(base/'formal_freeze.json'); check_hashes(base,initial)
    first=read(base/'cost_selection.json')['12']
    if first['period_ms'] is not None or any(r['n']==12 for r in initial['rows']):
        raise ValueError('12-UAV formal condition was already qualified')
    names=[r['trial'] for r in first['first_a']+first['c'] if not eligible([r])]
    if names!=['dev_12_mirror_A168']:
        raise ValueError('supplement only covers the documented 12-UAV mirrored RPC failure')
    out=base/'fleet12_technical_supplement'; out.mkdir(exist_ok=True)
    frozen=out/'formal_freeze.json'
    if frozen.exists():return out,read(frozen)
    for name in ('profile/profile.json','equal_cost_design.json'):
        dest=out/name;dest.parent.mkdir(exist_ok=True)
        if not dest.exists():copyfile(base/name,dest)
    dev=[r for r in design['development'] if r['n']==12]
    mirror=next(r for r in dev if r['direction']==-1)
    name='dev_12_mirror_A168_transport_retry'
    replay=run_case(out,args,client,name,mirror['case'],[(168,18)]*12,profile)
    a=[dict(r,trial='../'+r['trial']) for r in first['first_a']];c=[dict(r,trial='../'+r['trial']) for r in first['c']]
    used=[a[0],dict(trial=name,**replay)]
    gap=cost_gap(used,c) if eligible(used+c) else None
    period=168; report=dict(first_a=[*a,used[1]],c=c,first_gap=gap,technical_first=a[1]['trial'])
    if gap is not None and abs(gap)>TOLERANCE:
        period=round(period*(1+gap)); corrected=[]
        for row in dev:
            name=f"corrected_12_{row['tag']}_A{period}"
            r=run_case(out,args,client,name,row['case'],[(period,18)]*12,profile)
            corrected.append(dict(trial=name,**r))
        gap=cost_gap(corrected,c) if eligible(corrected+c) else None
        report['corrected_a']=corrected
    report.update(final_gap=gap,period_ms=period if gap is not None and abs(gap)<=TOLERANCE else None)
    selection={'12':report};write_json(out/'cost_selection.json',selection)
    print('SUPPLEMENT COST MATCH 12',report['period_ms'],'relative gap',gap,flush=True)
    return out,freeze_formal(out,profile,design,selection,sizes=(12,))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('out',type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);freeze_design(args.out)
