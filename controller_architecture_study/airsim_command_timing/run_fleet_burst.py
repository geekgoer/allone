"""Three-aircraft paired tests of one four-interval burst on the physical DPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from math import acos, dist
from pathlib import Path
from statistics import median
import subprocess
from threading import Event

from gate_visualization import spawn_gate_sequence
from .run_central_admission import VEHICLES, remote
from .run_single_dnn_actions import HEIGHT, THICKNESS, PHASES, collect, geometry, route, scene


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def fly(args, client, folder, case, policy, static_target):
    import airsim

    direction, offsets = case['direction'], case['offsets']
    layout = route(direction)
    phases = case.get('phases',['exit', 'exit', 'straight'])
    scenes = [scene(layout, phase, direction, False) for phase in phases]
    for (pos, vel, _, _), (dy, vy) in zip(scenes, offsets):
        pos[1] += direction*dy
        vel[1] += direction*vy
    cfg = dict(starts=[PHASES[p] for p in phases], layout=layout, policy=policy,
               gate_x=[float(s[2].center[0]) for s in scenes], static_target=static_target,
               budget_us=case.get('budget_us',4000), reject_version=case.get('reject_version',False))
    folder.mkdir()
    save(folder/'config.json', dict(case=case, cfg=cfg, width=1.8, binary=args.binary))
    with (folder/'board.log').open('w',encoding='utf-8') as log, subprocess.Popen(
            remote(args,args.remote_dir+'/fixed.json'), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=log,encoding='utf-8') as board:
        try:
            board.stdin.reconfigure(newline='\n')
            if not any(line.strip()=='{"ready":true}' for line in board.stdout):
                raise RuntimeError('board failed before READY')
            client.reset()
            client.simPause(False)
            for name in VEHICLES:
                client.enableApiControl(True,vehicle_name=name)
                if not client.armDisarm(True,vehicle_name=name):
                    raise RuntimeError('arming failed for '+name)
            for lift in [client.takeoffAsync(timeout_sec=6,vehicle_name=v) for v in VEHICLES]:
                lift.join()
            with ExitStack() as stack:
                frames=[]
                for i,(pos,vel,gate,_) in enumerate(scenes):
                    frame=stack.enter_context(spawn_gate_sequence(client,[gate],width=1.8,height=HEIGHT,
                        thickness=THICKNESS,object_prefix=f'FleetBurst_{i}_',world_offset=[0,-66+12*i,0]))
                    for bar in frame.objects:
                        p=client.simGetObjectPose(bar.name).position
                        if not dist([p.x_val,p.y_val,p.z_val],bar.position)<=.025:
                            raise RuntimeError('gate pose mismatch')
                    frames.append(frame)
                client.simPause(True)
                for name,(pos,vel,_,_) in zip(VEHICLES,scenes):
                    state=airsim.KinematicsState()
                    state.position=airsim.Vector3r(*pos)
                    state.linear_velocity=airsim.Vector3r(*vel)
                    client.simSetKinematics(state,True,vehicle_name=name)
                record_trace=case.get('record_trace',True)
                stop=Event()
                with ThreadPoolExecutor(max_workers=3) as pool:
                    futures=[pool.submit(collect,stop,args.sim_host,args.port,v) for v in VEHICLES] if record_trace else []
                    try:
                        client.simPause(False)
                        out,_=board.communicate(input='GO BURST '+json.dumps(cfg)+'\n',timeout=12)
                    finally:
                        stop.set()
                        client.simPause(True)
                tracks=[f.result() for f in futures] if record_trace else [[] for _ in VEHICLES]
                save(folder/'tracks.json', dict(zip(VEHICLES,tracks)))
                if board.returncode:
                    raise RuntimeError('board failed after GO')
                result=json.loads(out.splitlines()[-1])
                result['flight']={v:geometry(track,gate,angle,1.8,layout,frame.object_names)
                    for v,track,(_,_,gate,angle),frame in zip(VEHICLES,tracks,scenes,frames)}
                return result
        finally:
            if board.poll() is None:
                board.kill()


def score(result, policy, budget):
    rows=result['requests']
    decisions=result['decisions']
    decision=decisions[0] if decisions else {}
    installed=decision.get('installed',False)
    target=decision['target'] if installed else -1
    read_count={'static':0,'global':3,'local':2}[policy]
    reads_ok=decision.get('state_reads')==list(VEHICLES[:read_count])
    spent=sum(row.get('dpu_run_us',0) for row in rows)
    issues=[]
    starts=[]
    gaps={}
    for i,name in enumerate(VEHICLES):
        seq=[r for r in rows if r['vehicle']==name and r['status']=='adopted']
        expected=[t+180*k for k in range(8) for t in [(0,90,112)[i]]]
        if i==target:
            expected=expected[:2]+[expected[1]+135*k for k in (1,2,3)]+expected[4:]
        elif target>=0 and i<2:
            conflict=(0,90)[target]+450
            expected=[t-21 if t==conflict else t for t in expected]
        if [r['release_ns']/1e6 for r in seq]!=expected:
            issues.append(name+'_releases')
        starts.append([seq[0][k] for k in ('position','velocity','quaternion')] if seq else None)
        gaps[name]=[(b['adopt_server_ns']-a['adopt_server_ns'])/1e6 for a,b in zip(seq,seq[1:])]
        if i==target and (len(gaps[name])<5 or any(abs(g-135)>10 for g in gaps[name][1:5])):
            issues.append('four_intervals')
        if any(g>240 for g in gaps[name]):
            issues.append(name+'_hold')
    if not reads_ok or not result['clock_consistent'] or spent>budget:
        issues.append('reads_clock_or_budget')
    if any(row['status']!='adopted' or row['model']!=5 or
           not row['dpu_done_ns']<=row['adoption_upper_ns']<=row['cutoff_ns']<=row['reserved_end_ns']
           for row in rows):
        issues.append('delivery')
    margins=[m['gate_body_margin_m'] for m in result['flight'].values()]
    return dict(issues=issues, target=target, reason=decision.get('reason'), reads=decision.get('state_reads'),
        decision_ms=(decision['finished_ns']-decision['started_ns'])/1e6 if decision else None,
        deadline_lead_ms=180-decision['finished_ns']/1e6 if installed else None,
        adopted=sum(r['status']=='adopted' for r in rows), expected=25 if installed else 24,
        dpu_us=spent, margins=margins, minimum=min(margins) if None not in margins else None,
        contacts=[m['contacts'] for m in result['flight'].values()], starts=starts, gaps_ms=gaps)


def paired(a,b):
    if a.get('issues') or b.get('issues') or a.get('minimum') is None or b.get('minimum') is None:
        return False
    for x,y in zip(a['starts'],b['starts']):
        angle=2*acos(min(1,abs(sum(q*r for q,r in zip(x[2],y[2])))))
        if dist(x[0],y[0])>.035 or dist(x[1],y[1])>.18 or angle>.09:
            return False
    return True


def cases(suite):
    nominal=[(0,0)]*3
    if suite=='observer':
        for pair in range(1,5):
            modes=(True,False) if pair%2 else (False,True)
            for record in modes:
                yield dict(key=f"observer_{pair}_{'trace' if record else 'quiet'}",direction=1,
                           offsets=nominal,record_trace=record)
        return
    if suite=='check':
        for label,opts in [('both',{}),('stale',{'reject_version':True}),('budget',{'budget_us':3840}),
                           ('neither',{'phases':['straight']*3})]:
            yield dict(key=label,direction=1,offsets=nominal,**opts)
        return
    for family,direction in ([('development',1),('mirror_development',-1)] if suite=='tune' else
                             [('predictable',1),('vary',1),('mirror',-1)]):
        for k in range(2 if suite=='tune' else 4):
            offsets=nominal.copy()
            if family in ('vary','mirror'):
                offsets[k%2]=(-.10 if k<2 else -.16,-.24 if k<2 else -.36)
            yield dict(key=f'{family}_{k+1}',family=family,direction=direction,offsets=offsets)


def main():
    import airsim

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    p.add_argument('--binary',required=True)
    p.add_argument('--suite',choices=('check','tune','formal','observer'),required=True)
    p.add_argument('--tuning',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    picks=json.loads(args.tuning.read_text()) if args.suite=='formal' and args.tuning else {}
    if args.suite=='formal' and not all(str(d) in picks for d in (1,-1)):
        p.error('formal needs frozen static choices for both routes')
    args.output.mkdir(parents=True)
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=10)
    if not client.ping():
        raise RuntimeError('isolated Blocks unavailable')
    summary={}
    for idx,case in enumerate(cases(args.suite)):
        key=case['key']
        arms=['local'] if args.suite in ('check','observer') else ['keep','first','second'] if args.suite=='tune' else ['static','global','local']
        rotation=idx%len(arms)
        summary[key]={}
        for arm in arms[rotation:]+arms[:rotation]:
            policy=arm if arm in ('local','global') else 'static'
            static_target={'first':0,'second':1}.get(arm,picks.get(str(case['direction']),-1))
            folder=args.output/f'{key}_{arm}'
            try:
                result=fly(args,client,folder,case,policy,static_target)
                save(folder/'result.json',result)
                metrics=score(result,policy,case.get('budget_us',4000))
            except Exception as e:
                metrics=dict(issues=[str(e)],minimum=None)
            summary[key][arm]=metrics
            print(key,arm,metrics.get('reason'),metrics.get('adopted'),metrics['minimum'],metrics['issues'],flush=True)
            save(args.output/'summary.json',summary)
    if args.suite=='tune':
        for prefix,d in [('development',1),('mirror_development',-1)]:
            winners=[]
            for arm,target in [('keep',-1),('first',0),('second',1)]:
                rows=[s[arm] for key,s in summary.items() if key.startswith(prefix+'_')]
                vals=[r['minimum'] for r in rows if not r['issues'] and r['minimum'] is not None and not any(r['contacts'])]
                if vals:
                    winners.append((len(vals),median(vals),-target,target))
            if not winners:
                raise RuntimeError('no timed static candidate for '+prefix)
            picks[str(d)]=max(winners)[-1]
        save(args.output/'picks.json',picks)


if __name__=='__main__':
    main()
