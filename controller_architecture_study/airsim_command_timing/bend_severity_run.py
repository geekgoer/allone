"""Qualify collision fixtures, choose one baseline and run the frozen severity matrix."""
from collections import defaultdict
from math import dist
from pathlib import Path
from statistics import mean
from time import sleep

import numpy as np

from environment import Gate
from gate_visualization import spawn_gate_sequence
from .bend_severity_plan import BUDGET, SPEED
from .collision_study import contact_journal
from .fullroute_plan import VEHICLES, gates, write_json
from .gate_duration_teacher import native_window
from .gate_guard_audit import rotation
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_study import table
from .speed_contact_run import check_packets


CALM={'direction':0}


def sweep(client,case,gate_index,width,log,forced=None):
    import airsim

    plane=1; name=VEHICLES[plane]
    target=list(gates(case,plane))[gate_index-1]
    world=Gate(target.index,target.center+case['offsets'][plane],target.orientation)
    win=native_window(case['layouts'][plane]); axis=rotation(target.orientation)
    if forced is None:
        points=[(r.position,r.orientation) for t in np.linspace((target.center[0]-.95)/SPEED,(target.center[0]+.95)/SPEED,37)
                for r in win.window(t,horizon=1,include_body_rates=False)]
    else:
        points=[(target.center+axis@[x,forced,0],target.orientation) for x in np.linspace(-1.05,1.05,39)]
    def set_state(p,q,ignore):
        k=airsim.KinematicsState()
        k.position=airsim.Vector3r(*map(float,p))
        k.orientation=airsim.Quaternionr(*map(float,[q[1],q[2],q[3],q[0]]))
        client.simSetKinematics(k,ignore,vehicle_name=name)
    client.reset();client.simPause(False);client.simSetWind(airsim.Vector3r())
    set_state(*points[0],True);sleep(.035)
    first=None; actual=[]; status=None
    with spawn_gate_sequence(client,[world],width=width,height=case['height_m'],thickness=case['bar_m'],
                             object_prefix='CollisionCalibration_') as scene:
        start=log.stat().st_size
        bodies=[]
        for bar in scene.objects:
            p=client.simGetObjectPose(bar.name).position.to_numpy_array()
            size=client.simGetObjectScale(bar.name).to_numpy_array()
            if dist(p,bar.position)>.002 or float(np.max(abs(size-bar.scale)))>.002:
                raise RuntimeError('fixture sweep gate differs from requested geometry')
            bodies.append(dict(name=bar.name,position=p.tolist(),scale=size.tolist()))
        for p,q in points[1:]:
            for attempt in range(12):
                if attempt%3==0:
                    set_state(p,q,False)
                sleep(.018)
                status=client.simGetCollisionInfo(vehicle_name=name)
                obs=client.simGetVehiclePose(vehicle_name=name)
                point=obs.position.to_numpy_array()
                oq=obs.orientation.to_numpy_array()[[3,0,1,2]]
                angle=float(2*np.arccos(np.clip(abs(oq@q)/np.linalg.norm(oq),0.,1.)))
                if dist(p,point)<=.035 and angle<=.018 or status.has_collided and status.object_name in scene.object_names:
                    break
            actual.append(dict(position=p.tolist(),quaternion=list(q),observed=point.tolist(),observed_q=oq.tolist(),
                               error_m=dist(p,point),error_rad=angle))
            if status.has_collided and status.object_name in scene.object_names:
                first=dict(name=status.object_name,sim_ns=status.time_stamp)
                break
        sleep(.06)
        hits=[x for x in contact_journal(log,start) if x['object_name'] in scene.object_names and x['vehicle']==name]
    full=len(actual)==len(points)-1
    good=[i for i,s in enumerate(actual) if s['error_m']<=.035 and s['error_rad']<=.018]
    max_gap=max((dist(actual[a]['observed'],actual[b]['observed']) for a,b in zip(good,good[1:])),default=0.)
    pose_ok=(len(good)>=.94*len(actual) and bool(good) and good[0]==0 and good[-1]==len(actual)-1 and max_gap<=.175)
    return dict(gate=gate_index,width=width,first=first,events=hits,raw_poses=actual,bodies=bodies,
                checked_pose_samples=len(good),maximum_confirmed_step_m=max_gap,clean=full and pose_ok and not first and not hits,
                confirmed=any(first and e['object_name']==first['name'] and e['sim_ns']==first['sim_ns'] for e in hits))


def prepare(out,design,client,log):
    path=out/'contact_and_reference_sweep.json'
    if path.exists():
        old=read(path)
        if old['state']!='pass':raise RuntimeError(f'See qualification in {path}')
        return old
    report=dict(state='in_progress',controls=[],reference={},unavailable=[])
    write_json(path,report)
    dev=next(iter(design['development'].values()))
    for width in (2.20,1.55):
        for kind,value in (('center',0.),('left',-width/2),('right',width/2)):
            r=sweep(client,dev,1,width,log,value);r['control']=kind
            report['controls'].append(r)
            okay=r['clean'] if kind=='center' else r['confirmed'] and r['first']['name'].endswith('_'+kind)
            if not okay:
                report['state']='control_failure';write_json(path,report)
                raise RuntimeError(f'{width} m {kind} did not qualify in engine')
    print('CALIBRATION: centered, left and right verified at both widths',flush=True)
    # The three lanes are translated copies near gates 2 and 3. Straight gates
    # 1 and 4 are covered by the two end conditions and the geometry audit.
    for key,case in {**design['routes'],**design['development']}.items():
        narrow=case.get('width_class')=='narrow'
        if narrow:
            refkey=key.replace('narrow','normal',1)
            if refkey in report['unavailable']:
                report['unavailable'].append(key)
                continue
        tests=(3,) if narrow else (1,2,3,4)
        probes=[sweep(client,case,g,1.55 if narrow else 2.20,log) for g in tests]
        report['reference'][key]=probes
        if any(not p['clean'] and not p['confirmed'] for p in probes):
            report['state']='inconclusive_reference';write_json(path,report)
            raise RuntimeError(f'{key}: the reference scan was not observed cleanly')
        if any(p['confirmed'] for p in probes):
            report['unavailable'].append(key)
        write_json(path,report)
        print('REFERENCE',key,'clean' if key not in report['unavailable'] else 'physical contact',flush=True)
    report['state']='pass';write_json(path,report)
    return report


def run(out,design,client,log,execute,binary):
    import json
    raw=[json.loads(line) for line in (out/'golden_int8.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(raw)!=576 or len({r['model'] for r in raw})!=18 or not all(r['pass_'] for r in raw):
        raise ValueError('release001 true-board golden verification incomplete')
    checks=prepare(out,design,client,log)
    bad=set(checks['unavailable'])
    # Any confirmed ordinary reference collision needs an evidence-led
    # geometry repair before A/C comparison. A narrow-only failure is omitted.
    if any(not key.startswith('narrow_') for key in bad):
        raise RuntimeError('ordinary reference contact requires geometry review')
    final=out/'formal_freeze.json'; selection=out/'static_selection.json'; design_path=out/'design_freeze.json'
    if not final.exists():
        candidates=defaultdict(list); preview={}
        for i,(key,case) in enumerate(design['development'].items()):
            seed=[[case['direction']*a,case['direction']*v] for a,v in design['initial']]
            name=f'pre_{i+1}_C'
            measure=execute(name,case,'C',seed,CALM,table(case,[(180,9)]*3,True),BUDGET)
            logs=out/name
            if not (logs/'result.json').is_file():
                retries=sorted((out/'retries').glob(name+'_*'+'/result.json'))
                if retries:logs=retries[0].parent
            features=check_packets(logs) if (logs/'result.json').is_file() else []
            preview[key]=dict(measure=measure,features=features)
            write_json(out/'development_preflight.json',preview)
            if (not measure.get('clock_consistent') or not features or max(f['packet_max_abs'] for f in features)>2e-5
                    or any(abs(x-SPEED)>.35 for x in measure.get('forward_speed_mps',{}).values())):
                raise RuntimeError(f'Development C integration failed for {key}')
            names=[n for n,s in design['fixed'].items() if s['qualified']]
            for n in reversed(names) if i else names:
                rows=table(case,design['fixed'][n]['config'])
                candidates[n].append(execute(f'dev_{i+1}_{n}',case,'A',seed,CALM,rows,BUDGET))
        def rank(n):
            rows=candidates[n]
            clean=[r for r in rows if r['finished'] and r.get('dpu_us',1e9)<=BUDGET]
            planned=sum(r.get('planned',1) for r in rows)
            return (-sum(r['timing'] for r in clean),-sum(r.get('on_time',0) for r in rows)/max(1,planned),
                    -mean([r['min_cm'] for r in clean] or [-1e6]),
                    mean([r['bend_cm'] for r in clean if r['bend_cm'] is not None] or [1e6]),
                    mean([r.get('dpu_us',1e9) for r in rows]),n)
        names=sorted(candidates,key=rank); name=names[0]; cfg=design['fixed'][name]['config']
        write_json(selection,dict(winner=name,configuration=cfg,rank=names,keys={n:rank(n) for n in names},results=candidates))
        rows=[]
        for p in design['pairs']:
            case=design['routes'][p['route']]
            for k in p['arms']:
                jobs=table(case,cfg) if k=='A' else table(case,[(180,9)]*3,True)
                rows.append(dict(p,arm=k,id=f"formal_{p['pair']:02d}_{k}",jobs=jobs,budget_us=BUDGET,wind=CALM,
                                 geometry_feasible=p['route'] not in bad))
        module=Path(__file__).parent
        source=[module/(f+'.py') for f in ('bend_severity_plan','bend_severity_run','speed_contact_run',
                'speed_ac_study','run_fullroute','turn_score')]
        write_json(final,dict(trials=rows,design_sha256=digest(design_path),selection_sha256=digest(selection),
                   qualification_sha256=digest(out/'contact_and_reference_sweep.json'),
                   golden_sha256=digest(out/'golden_int8.jsonl'),binary=binary,
                   arm_artifact=(out/'board_binary_verify.log').read_text().split()[0],
                   plugin=(out/'plugin_hash.txt').read_text().strip(),sources={x.name:digest(x) for x in source}))
        print('FORMAL FREEZE',digest(final),'chosen A',name,flush=True)
    f=read(final)
    if f['design_sha256']!=digest(design_path) or f['selection_sha256']!=digest(selection):
        raise ValueError('Design or A selection changed')
    for row in f['trials']:
        if row['geometry_feasible']:
            execute(row['id'],design['routes'][row['route']],row['arm'],row['initial_offsets'],CALM,row['jobs'],BUDGET)
        else:
            print('NARROW REFERENCE INFEASIBLE',row['id'],flush=True)
