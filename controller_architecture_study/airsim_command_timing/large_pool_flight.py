"""Freeze and run centralized ten-model AirSim flights with the real Zynq DPU."""
import argparse
from bisect import bisect_right
from copy import deepcopy
from pathlib import Path
import shlex
import subprocess
from traceback import format_exc

import numpy as np

from .bend_severity_plan import build
from .capacity_study import api_intervals, union
from .collision_study import contact_journal
from .fullroute_plan import gates, reference, write_json
from .joint18_catalog import RESULTS
from .large_pool_profile import MODELS
from .run_central_admission import remote_shell
from .run_fullroute import fly, read
from .run_single_period_contrast import digest
from .speed_ac_study import flight_score, table


SOURCE=RESULTS/'central_bend_severity_20261210_001/design_freeze.json'
SERVICE_US=25000  # 55 ms release deadline minus 24 ms input and 6 ms delivery allowance.


def scene(n,shape,level,direction,seed,spread=False,narrow=False):
    base=read(SOURCE)
    old=base['development'][next(iter(base['development']))]
    triple=build(shape,level,direction,dict(case=old))
    variants=[build(shape,level+x,direction,dict(case=old)) for x in (0.,-.45,.35)] if spread else [triple]
    c=deepcopy(triple)
    keys=('layouts','bends','gate_times','score_spans_m')
    for k in keys:c[k]=[variants[(i//3+i)%len(variants)][k][i%3] for i in range(n)]
    c['vehicles']=[f'Drone{i+1}' for i in range(n)]
    c['offsets']=[[0.,-66.+12*i,0.] for i in range(n)]
    c['initial_phase_ms']=[(90*i//n+seed*3)%90 for i in range(n)]
    c['initial_offsets']=[[direction*(base['initial'][i%3][0]+(seed%3-1)*.015),
                           direction*(base['initial'][i%3][1]+(seed%3-1)*.025)] for i in range(n)]
    c['physical_gate_audit']=True
    if narrow:c['gate_widths']={v:{'3':1.55} for v in c['vehicles']}
    return c


def settings(c,profile,adaptive,dispatch='sigma'):
    cfg=dict(allowed_models=profile.get('allowed_models',list(MODELS)),local_service_us=SERVICE_US,costs=profile['costs'],
             ready_policy='joint18_v1' if adaptive else 'edf',joint_dispatch=dispatch if adaptive else 'edf')
    if 'allowed_models' in profile:cfg['normalizer_model']=profile['default_model']
    if profile.get('seven_models'):cfg['seven_models']=True
    if adaptive:cfg.update(phase_mse=profile['phase_mse'],price_per_100us=profile['price_per_100us'],bends=c['bends'])
    return cfg


def safe_budget(c,rows,p):
    if c.get('fleet60_study') or c.get('fleet48_mode'):
        from .fleet24 import check_calendar
        us=1000*c['duration_ms']
        if c.get('api_budget_us')!=us:
            raise ValueError('fleet budget differs from the device horizon')
        return us,check_calendar(rows,p,us)
    # A common explicit 70% time envelope. Instantaneous service and command deadlines still govern admission.
    us=min(700*c['route_finish_ms'],c.get('api_budget_us',float('inf')))
    active=[r for r in rows if not r.get('optional')]
    t=np.array([r['release_ms'] for r in active]); rsv=[p['costs'][str(r['model'])] for r in active]
    total=sum(r['api_us'] for r in rsv)
    all_times=np.array([r['release_ms'] for r in rows])
    sum_service=np.r_[0,np.cumsum([r['service_us']+80 for r in rsv])]
    at=np.searchsorted(t,all_times+55,side='left'); fr=np.searchsorted(t,all_times-55,side='right')
    peak=int(max(sum_service[at]-sum_service[fr],default=0))
    return us,dict(reserved_us=total,max_neighbor_service_us=peak,feasible=total<=us and peak<=SERVICE_US)


def job_grid(c,config,adaptive):
    if 'rate_fixed_members' in c:
        members=set(c['rate_fixed_members'])
        return [dict(j,optional=False,period_ms=90 if j['vehicle'] in members else 180)
              for j in table(c,config,True) if not j.get('optional') or j['vehicle'] in members]
    return table(c,config,adaptive)


def run_case(out,args,client,name,c,config,profile,adaptive=False,dispatch='sigma',jobs=None,wind=None):
    folder=out/name
    if jobs is None:jobs=job_grid(c,config,adaptive)
    budget,limits=safe_budget(c,jobs,profile)
    policy=settings(c,profile,adaptive,dispatch)
    if c.get('fleet60_study'):
        policy.update(fleet60_study=True,fleet60_best_effort=c.get('fleet60_best_effort',False))
        if 'fleet60_continuity' in c:
            policy['fleet60_continuity']=c['fleet60_continuity']
        if 'fleet60_next2' in c:
            policy['fleet60_next2']=c['fleet60_next2']
    if c.get('fleet48_mode'):
        policy.update(fleet48_mode=c['fleet48_mode'],fleet48_gates=c['fleet48_gates'],
                      fleet60_continuity=c.get('fleet48_dispatch','D'))
    if c.get('fixed_order_calendar'):
        from .fleet24 import check_calendar
        policy.update(fixed_order_calendar=True,joint_dispatch='edf')
        calendar_profile=profile
        if c.get('recovery',{}).get('reserve_service_us'):
            costs=dict(profile['costs'])
            costs['16']=dict(costs['16'],service_us=c['recovery']['reserve_service_us']-80)
            calendar_profile=dict(profile,costs=costs)
        limits=check_calendar(jobs,calendar_profile,budget)
    if 'recovery' in c:policy['recovery']=c['recovery']
    if 'rate_quota' in c:policy['rate_quota']=c['rate_quota']
    if 'rate_elastic' in c:policy['rate_elastic']=c['rate_elastic']
    if 'gate_risk' in c:policy['gate_risk']=c['gate_risk']
    if not limits['feasible']:
        if not folder.exists():
            folder.mkdir();write_json(folder/'not_admitted.json',dict(limits,case=c,jobs=jobs))
        return dict(not_admitted=True,**limits)
    if (folder/'measurement.json').exists():return read(folder/'measurement.json')
    allowed=profile.get('allowed_models',MODELS)
    if not all(r['model'] in allowed for r in jobs):raise ValueError('job uses an unpermitted model')
    if folder.exists():
        if not any(k in policy for k in ('rate_quota','rate_elastic')) or not all((folder/f).exists() for f in (
                'result.json','adoption_audit.json','tracks.json','contact.json')):
            return dict(error='incomplete first attempt')
    else:
        offset=args.log.stat().st_size
        isolated=c.get('isolated_trial',False)
        args.isolated_trial=isolated
        try:
            fly(args,client,folder,c,jobs,budget,vehicles=tuple(c['vehicles']),
                joint18=policy,mode='PIPE',wind=wind)
        except Exception as exc:
            folder.mkdir(exist_ok=True);write_json(folder/'failure.json',dict(error=repr(exc),traceback=format_exc()))
            if getattr(args,'stage',None) in ('six-elastic','six-gust45','six-gate-risk') and (folder/'board.log').exists():
                log=(folder/'board.log').read_text(encoding='utf-8',errors='replace')
                pid=next((line.split('=',1)[1] for line in log.splitlines() if line.startswith('FALCON_BOARD_PID=')),'')
                if pid.isascii() and pid.isdigit():
                    identity=f'$(readlink /proc/{pid}/exe 2>/dev/null)'
                    binary=shlex.quote(args.binary)
                    cleanup=f'if test "{identity}" = {binary}; then kill -TERM {pid}; fi'
                    with (folder/'board_cleanup.log').open('w',encoding='utf-8') as journal:
                        subprocess.run(remote_shell(args,cleanup),stdout=journal,stderr=journal,check=True,timeout=8)
        finally:
            write_json(folder/'contact.json',dict(events=contact_journal(args.log,offset)))
            with args.log.open('rb') as stream:
                stream.seek(offset); (folder/'contact.log').write_bytes(stream.read())
            if isolated:
                from .admission_trial_identity import isolated_process
                log=(folder/'board.log').read_text(encoding='utf-8',errors='replace') if (folder/'board.log').exists() else ''
                pid=next((s.split('=',1)[1] for s in log.splitlines() if s.startswith('FALCON_BOARD_PID=')),'')
                isolated_process(args,folder,pid,cleanup=True)
    s=measure_case(folder,c,profile['costs'],allowed)
    write_json(folder/'measurement.json',s)
    print(name,{k:s.get(k) for k in ('finished','timing','contact','min_cm','bend_cm','dpu_us','wait95_ms','error')},flush=True)
    if s.get('error') and (folder/'board.log').exists():
        log=(folder/'board.log').read_text(encoding='utf-8',errors='replace')
        if any(x in log for x in ('Connection refused','Connection timed out','No route to host','Connection reset')):
            raise ConnectionError(f'Board transport lost at {folder}')
    return s


def measure_case(folder,c,costs,allowed):
    raw=read(folder/'result.json') if (folder/'result.json').is_file() else None
    s=flight_score(folder,c,costs,raw_data=raw)
    if raw is not None:
        req=raw['requests']
        if any(r['model'] not in allowed or r.get('inferred_model',r['model']) not in allowed for r in req):
            raise RuntimeError(f'{folder} selected forbidden model')
        intervals=sorted((a//1000,b//1000) for r in req for a,b in api_intervals(r))
        starts=[a for a,b in intervals]; blocked=[]
        for r in req:
            if 'dpu_start_ns' not in r:continue
            t=r['ready_ns']//1000; k=bisect_right(starts,t)-1
            if k>=0 and t<intervals[k][1] and r['dpu_start_ns']//1000>t:
                blocked.append((t,r['dpu_start_ns']//1000-t))
        windows=[(a*1e6,b*1e6) for bends in c['bends'] for a,b in bends]
        bend_pressure=sum(any(a<=t<b for t,w in blocked) for a,b in windows)/len(windows)
        bend_cross_step=sum(any(a<=t<b and w>=3000 for t,w in blocked) for a,b in windows)/len(windows)
        wait=[(r['dpu_start_ns']-r['ready_ns'])/1e6 for r in req if 'dpu_start_ns' in r]
        busy=union(intervals,0,c['duration_ms']*1000)/(c['duration_ms']*1000)
        s.update(api_busy=busy,wait95_ms=float(np.percentile(wait,95)) if wait else None,
                 ready_contended=sum(r.get('ready_count',0)>1 for r in req),bend_pressure=bend_pressure,
                 bend_cross_step=bend_cross_step)
    return s


def specification(out):
    p=out/'flight_design.json'
    if p.exists():return read(p)
    profile=out/'profile/profile.json'
    spec=dict(profile_sha256=digest(profile),previous_routes_sha256=digest(SOURCE),models=list(MODELS),
              phases=['straight','bend'],single_candidates=[[180,8],[180,18],[180,7],[90,18]],
              seed_order=[1,-1],phase_reference_cost_model=8,price_per_100us=read(profile)['price_per_100us'],
              candidates=[3,6,12,24,48],closed_loop_cap=12)
    write_json(p,spec)
    return spec


def develop(out,args,client,profile):
    plan=specification(out)
    schedules=plan['single_candidates']; summary={}
    for i,direction in enumerate(plan['seed_order']):
        c=scene(1,'single',4.5,direction,1)
        for t,m in (schedules if i==0 else reversed(schedules)):
            name=f'single_{i+1}_{m}_{t}'
            summary[name]=run_case(out,args,client,name,c,[(t,m)],profile)
    c=scene(3,'reverse',4.5,1,1,True)
    for mode in 'AC':
        name=f'pilot_3_{mode}'
        summary[name]=run_case(out,args,client,name,c,[(180,8)]*3,profile,mode=='C')
    write_json(out/'development.json',summary)


def candidates(c):
    n=len(c['vehicles'])
    return dict(default=[(180,8)]*n,quality=[(180,18)]*n,fast=[(90,18)]*n,
                mixed=[(90,18) if i%3==0 else (180,8) for i in range(n)],
                costly=[(180,7) if i%3==0 else (180,18) for i in range(n)])


def geometry(c):
    world=[]; planes=[]
    for i in range(len(c['vehicles'])):
        layout=c['layouts'][i]
        t=np.linspace(0,c['route_finish_ms']/1000,217)
        y=np.array([reference(layout,x)[1]+c['offsets'][i][1] for x in t]);world.append(y)
        centers=[g.center.tolist() for g in gates(c,i)]
        if not all(np.diff([p[0] for p in centers])>.34):raise ValueError('overlapping gates on a route')
        planes.append(centers)
    gap=min((float(min(abs(a-b))) for a,b in zip(world,world[1:])),default=None)
    if gap is not None and gap<4:raise ValueError('adjacent lanes approach within 4 metres')
    return dict(adjacent_lateral_gap_m=gap,centers_local_m=planes)


def qualify_and_formal(out,args,client,profile):
    final=out/'formal_freeze.json'
    if final.exists():
        freeze=read(final)
        if freeze['profile']!=digest(out/'profile/profile.json'):raise RuntimeError('profile changed after freeze')
        for row in freeze['rows']:
            run_case(out,args,client,row['id'],row['scene'],row['config'],profile,row['arm']=='C')
        return
    replay=read(out/'device/device_summary.json')
    if set(replay)!=set(read(out/'device/replay_freeze.json')['scenarios']):
        raise RuntimeError('formal workload selection requires all frozen device scenarios')
    reference_loads=[r['n'] for r in replay.values() if r['kind']=='normal' and r['window_fraction']>=.5]
    target=min((n for n in reference_loads if n>3),default=12)
    screening={}
    for n in (6,12):
        if n>target and any(r.get('qualified') and r.get('bend_pressure',0)>=.5 for r in screening.values()):break
        c=scene(n,'reverse',4.5,1,1,True)
        s=run_case(out,args,client,f'pilot_{n}_reference',c,[(180,8)]*n,profile,True)
        screening[n]=dict(s,qualified=bool(s.get('finished') and s.get('clock_consistent') and s.get('on_time',0)>=.98*s.get('planned',1)))
        write_json(out/'fleet_screening.json',screening)
    eligible=[n for n,q in screening.items() if q['qualified']]
    by_pressure=[n for n in eligible if n in reference_loads and screening[n].get('bend_pressure',0)>=.5]
    high=min(by_pressure,default=max(eligible,default=3))
    workloads=[3,high] if high>3 else [3]
    choices={}
    for n in workloads:
        scores={}
        for i,d in enumerate((1,-1),1):
            c=scene(n,'reverse',4.5,d,1,True); options=candidates(c)
            for name in (list(options) if i==1 else reversed(options)):
                v=run_case(out,args,client,f'dev_{n}_{i}_{name}',c,options[name],profile)
                scores.setdefault(name,[]).append(v)
        eligible={k for k,rows in scores.items() if any('planned' in r for r in rows)}
        if not eligible:raise RuntimeError(f'no executed fixed candidates at {n} UAVs')
        def rank(k):
            all_rows=scores[k]; complete=[r for r in all_rows if r.get('finished')]
            return (-sum(r['timing'] for r in complete),-len(complete),
                    -sum(r.get('on_time',0) for r in all_rows)/sum(r.get('planned',1) for r in all_rows),
                    -sum(r['min_cm'] for r in complete)/max(1,len(complete)),
                    sum(r.get('bend_cm') or 0 for r in complete)/max(1,len(complete)),
                    sum(r.get('dpu_us',0) for r in all_rows),k)
        ranked=sorted(eligible,key=rank);chosen=ranked[0]
        choices[str(n)]=dict(selected=chosen,config=options[chosen],candidates=scores,ranking=ranked)
    write_json(out/'static_selection.json',choices)
    rows=[]
    for n in workloads:
        block=0
        for variant,(shape,level,spread,narrow) in enumerate((('single',4.,False,False),('reverse',4.,True,False),('reverse',5.,False,True))):
            for d in (1,-1):
                block+=1;c=scene(n,shape,level,d,variant+2,spread,narrow)
                for arm in ('AC' if block%2 else 'CA'):
                    config=choices[str(n)]['config'] if arm=='A' else [(180,8)]*n
                    qc=geometry(c)
                    rows.append(dict(id=f'formal_{n:02}_{block:02}_{arm}',n=n,block=block,arm=arm,scene=c,config=config,
                                     jobs=table(c,config,arm=='C'),reference_check=qc))
    write_json(final,dict(rows=rows,profile=digest(out/'profile/profile.json'),reference_loads=reference_loads,
                          replay_sha256=digest(out/'device/device_summary.json'),selection_sha256=digest(out/'static_selection.json'),
                          board_sha256=digest(out/'runtime/arm_resources/ps_central_admission'),
                          plugin_sha256=(out/'runtime/plugin_hash.txt').read_text().strip(),
                          high=high,selection_basis='ready_window_pressure' if by_pressure else 'highest_qualified_closure',
                          local_service_us=SERVICE_US))
    for row in rows:
        run_case(out,args,client,row['id'],row['scene'],row['config'],profile,row['arm']=='C')


if __name__=='__main__':
    import airsim
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('develop','formal','equal-cost','six-develop','six-technical','six-closed','six-mirror','six-link','six-rate16','six-elastic','six-gust45','six-gate-risk'));parser.add_argument('out',type=Path)
    parser.add_argument('--binary',required=True);parser.add_argument('--log',type=Path,required=True)
    parser.add_argument('--port',type=int,default=41593);parser.add_argument('--vitis-bridge',action='store_true')
    parser.add_argument('--retry-equal-cost-12',action='store_true')
    parser.add_argument('--gust45-continue',action='store_true')
    parser.add_argument('--max-new-trials',type=int,default=0)
    parser.add_argument('--memory-floor-gib',type=float,default=0)
    parser.add_argument('--commit-floor-gib',type=float,default=0)
    a=parser.parse_args()
    a.sim_host='192.168.77.1';a.jump='vitis-vm';a.board='axu3egb';a.remote_dir='/home/root/tcs_dnn_actions_20261201_001/validated'
    a.jump_options=('-b','192.168.125.1');a.joint18=True
    if a.vitis_bridge:
        a.jump_options=('-b','192.168.77.1','-o','HostName=192.168.77.3','-o','HostKeyAlias=192.168.125.185')
    client=airsim.MultirotorClient(ip=a.sim_host,port=a.port,timeout_value=8)
    if not client.ping():raise RuntimeError('isolated AirSim not ready')
    profile=read(a.out/'profile/profile.json')
    if profile.get('seven_models'):
        a.remote_dir=str(Path(a.binary).parent.as_posix())
    if a.stage=='equal-cost':
        from .large_pool_equal_cost import run
        run(a.out,a,client,profile)
    elif a.stage=='six-develop':
        from .six_model_flight import develop_six
        develop_six(a.out,a,client,profile)
    elif a.stage=='six-technical':
        from .six_model_flight import supplement_development
        supplement_development(a.out,a,client,profile)
    elif a.stage=='six-closed':
        from .six_model_flight import closed
        closed(a.out,a,client,profile)
    elif a.stage in ('six-mirror','six-link'):
        from .fleet24 import fly_stage
        fly_stage(a.out,a,client,profile)
    elif a.stage=='six-rate16':
        from .model16_flights import fly_rate
        fly_rate(a.out,a,client,profile)
    elif a.stage=='six-elastic':
        from .elastic45 import fly_elastic
        fly_elastic(a.out,a,client,profile)
    elif a.stage=='six-gust45':
        if a.gust45_continue:
            from .gust45_continue import campaign
        else:
            from .gust45 import campaign
        campaign(a.out,a,client,profile)
    elif a.stage=='six-gate-risk':
        from .gate_risk_trials import campaign
        campaign(a.out,a,client,profile)
    else:
        (develop if a.stage=='develop' else qualify_and_formal)(a.out,a,client,profile)
