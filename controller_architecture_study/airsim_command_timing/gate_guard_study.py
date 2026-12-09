"""Paired short-window interventions on the fixed 5/80 ms three-aircraft route."""
import argparse
from collections import Counter
import json
from math import cos, radians, sin
from pathlib import Path
from statistics import median
from time import sleep

import numpy as np

from environment import Gate
from gate_visualization import spawn_gate_sequence
from .collision_study import GATE, TARGET, audit, contact_journal
from .fullroute_plan import VEHICLES, gates, write_json
from .joint18_catalog import RESULTS
from .route_gust import settings, wind_steps
from .run_fullroute import fly, read
from .run_single_period_contrast import digest

HISTORY=RESULTS/'central_collision_20261209_003'
MODELS=RESULTS/'central_joint18_stage2_20261207_001/phase_summary.json'
GRID={'F':(80,160,240),'T':(60,120,180,240),'c':(80,160,240),
      'Tc':(60,120,180,240),'advance':(60,160,240)}


def table(plan, trial):
    base=plan['arms']['F']
    action=trial['action']
    if action=='F':
        return base
    start=trial['start_ms']
    model=trial.get('model',plan['model']) if action in ('c','Tc') else 5
    original=[row for row in base if row['vehicle']==TARGET and start<row['release_ms']<=start+240]
    assert [row['release_ms']-start for row in original]==list(GRID['F'])
    edits=[dict(original[0], release_ms=start+t, period_ms=t-prev, model=model)
           for prev,t in zip((0,*GRID[action]),GRID[action][:-1])]
    old={row['release_ms'] for row in original[:-1]}
    new=[row for row in base if row['vehicle']!=TARGET or row['release_ms'] not in old]+edits
    unchanged=original[-1]
    assert sum(row==unchanged for row in new)==1
    fleet=sorted(new,key=lambda row:(row['release_ms'],row['priority']))
    assert sum(plan['costs'][str(row['model'])]['api_us'] for row in fleet)<=plan['budget_us']
    return fleet


def freeze(out):
    source=HISTORY/'collision_freeze.json'
    old_formal=read(HISTORY/'formal_freeze_2.json')
    plan=read(source)
    cost=plan['costs']
    metrics=read(MODELS)['models']
    rank=[]
    for i in range(1,19):
        name=str(i)
        delta=2*(cost[name]['api_us']-82)
        error=median(metrics[name]['groups']['development'][g]['int8_mse']
                     for g in ('entry/outward','exit/outward','exit/other'))
        status=('reference' if i==5 else 'over_1200_us_reservation' if delta>1200 else
                'incomplete_board_validation' if metrics[name]['successes']!=846 else 'eligible')
        rank.append(dict(model=i,api_us=cost[name]['api_us'],service_us=cost[name]['service_us'],
                         reserved_delta_us=delta,teacher_error=error,status=status))
    candidates=sorted((r for r in rank if r['status']=='eligible'),key=lambda r:(r['teacher_error'],r['api_us']))[:2]
    for row in rank:
        if row['status']=='eligible':
            row['status']='candidate' if row in candidates else 'larger_phase_teacher_error'
    plan.update(model=candidates[0]['model'],candidates=candidates,model_ranking=rank,
                model_basis='existing board phase INT8 teacher error, until short-horizon dynamics can be qualified',
                hashes={str(p):digest(p) for p in (source,MODELS,HISTORY/'formal_freeze_2.json')},
                pairing=dict(anchor_offset_ms=25,position_m=.035,velocity_mps=.18,attitude_rad=.09),
                cases={}, trials={}, refs={})
    for label, block, category in [('both_hit',1,'both_hit'),('only_old_C_hit',2,'F_clean'),('both_clean',4,'F_clean')]:
        slot=f'formal_{block:02d}_F'
        spec=old_formal['trials'][slot]
        folder=HISTORY/slot
        track=read(folder/'tracks.json')[TARGET]
        raw=read(folder/'result.json')
        origin=raw['server_origin_ns']
        geo=list(gates(plan['case'],1))[GATE-1]
        q=geo.orientation
        normal=np.array([1-2*q[3]**2,2*q[0]*q[3],0.])
        # Conservative 0.62 m forward screening envelope from the independent
        # earlier straight sweep. It is used solely to freeze trigger times.
        edge=next((r for r in track if normal@(np.asarray(r['position'])-geo.center)>=-.62-plan['case']['bar_m']/2),None)
        assert edge
        eta=(edge['host_ns']-origin)/1e6
        start={n:int((eta-gap)//80*80) for n,gap in [('early',550),('late',300)]}
        plan['cases'][label]=dict(initial=spec['initial'],direction=spec['direction'],opening=1.348,
                                  category=category,edge_ms=eta,starts=start,history=slot)
    for when in ('early','late'):
        for rep in (1,2):
            name=f'repeat_{when}_{rep}'
            label='only_old_C_hit' if when=='early' else 'both_hit'
            plan['trials'][name]=dict(case=label,action='F',start_ms=plan['cases'][label]['starts'][when])
    orders=(('early_T','F','late_c','early_c','late_T'),('late_c','early_T','late_T','F','early_c'),
            ('F','late_T','early_c','late_c','early_T'))
    for (case,spec), order in zip(plan['cases'].items(),orders):
        for variant in order:
            when,action=variant.split('_') if variant!='F' else ('early','F')
            name=f'{case}_{variant}'
            plan['trials'][name]=dict(case=case,start_ms=spec['starts'][when],action=action,when=when)
            if action=='F':
                plan['refs'][case]=name
    for trial in plan['trials'].values():
        table(plan,trial)
    with (out/'development_freeze.json').open('x',encoding='utf-8') as f:
        json.dump(plan,f,indent=2)


def calibration(client,out,log):
    import airsim

    v=VEHICLES[0]
    # Sweep the real body instead of using a different controller to reach the bars.
    probes=[('center',0.,0.,0.,0.),('left',-.749,0.,0.,0.),('right',.749,0.,0.,0.),
            ('top',0.,-1.3,0.,0.),('bottom',0.,1.3,0.,0.),
            ('roll_left',-.39,0.,18.,0.),('diagonal',.36,0.,-14.,.19),
            ('heldout_inner',-.28,0.,-9.,-.10),('heldout_outer',.58,0.,12.,.12)]
    rows=[]
    for label,y,z,roll,slope in probes:
        offset=log.stat().st_size
        client.reset()
        client.simPause(False)
        client.simSetWind(airsim.Vector3r())
        qr=airsim.Quaternionr(sin(radians(roll)/2),0.,0.,cos(radians(roll)/2))
        position=lambda x: airsim.Pose(airsim.Vector3r(x,y+slope*x,z-3.),qr)
        client.simSetVehiclePose(position(0.),True,vehicle_name=v)
        sleep(.12)
        gate=Gate(1,np.array([.95,-66.,-3.]),[1.,0.,0.,0.])
        with spawn_gate_sequence(client,[gate],width=1.498,height=2.6,thickness=.15,
                                 object_prefix='CollisionCalibration_') as frame:
            reset=client.simGetCollisionInfo(vehicle_name=v).has_collided
            trail=[]
            for x in np.linspace(0.,1.65,42):
                # The requested pose is the controlled calibration input.
                # Read back the swept pose; collision prevents further travel.
                client.simSetVehiclePose(position(float(x)),False,vehicle_name=v)
                sleep(.04)
                p=client.simGetVehiclePose(vehicle_name=v)
                trail.append(dict(requested_x=x,position=[getattr(p.position,a+'_val') for a in 'xyz'],
                                  orientation=[getattr(p.orientation,a+'_val') for a in 'wxyz']))
            client.simPause(True)
            final=client.simGetCollisionInfo(vehicle_name=v)
            sleep(.08)
            hits=[e for e in contact_journal(log,offset) if e['vehicle']==v and e['object_name'] in frame.object_names]
            prefix='FALCON_CONTACT_DETAIL '+v+' '
            with log.open('rb') as f:
                f.seek(offset)
                details=[line.split(prefix,1)[-1] for line in f.read().decode(errors='replace').splitlines() if prefix in line]
            rows.append(dict(label=label,trail=trail,reset=reset,contacts=hits,details=details,
                bars=[dict(name=b.name,position=b.position.tolist(),scale=b.scale.tolist()) for b in frame.objects],
                final_latch=dict(has_collided=final.has_collided,stamp=final.time_stamp,object=final.object_name)))
    by={row['label']:row for row in rows}
    expected={k:'CollisionCalibration_1_'+k for k in ('left','right','top','bottom')}
    passed=(all(not by[k]['reset'] and by[k]['details'] and any(e['object_name']==expected[k] for e in by[k]['contacts'])
                for k in expected) and not by['center']['contacts'] and by['center']['trail'][-1]['position'][0]>.95)
    write_json(out/'contact_calibration.json',dict(passed=passed,probes=rows))
    client.simPause(False)
    return passed


def run_one(out,args,client,plan,name,spec,log,fleet=None):
    folder=out/name
    if folder.exists():
        return
    base=plan['cases'][spec['case']]
    case=dict(plan['case'], initial_offsets=base['initial'],physical_gate_audit=True,
              gate_widths={TARGET:{str(GATE):base['opening']+plan['case']['bar_m']}})
    if fleet is None:
        fleet=table(plan,spec)
    offset=log.stat().st_size
    print('RUN',name,spec['action'],spec['start_ms'],flush=True)
    try:
        fly(args,client,folder,case,fleet,plan['budget_us'],joint18=dict(settings(plan,'F'),gate_guard_trace=True),
            mode='PIPE',wind=wind_steps(plan['wave'],base['direction']))
    except Exception as error:
        folder.mkdir(exist_ok=True)
        write_json(folder/'failure.json',dict(error=repr(error)))
    sleep(.075)
    write_json(folder/'contact_events.json',contact_journal(log,offset))
    with log.open('rb') as f:
        f.seek(offset)
        detail=[line for line in f.read().decode(errors='replace').splitlines() if 'FALCON_CONTACT_DETAIL' in line]
    write_json(folder/'contact_detail.json',detail)
    write_json(folder/'intervention.json',spec)
    result=audit(folder)
    write_json(folder/'flight_audit.json',result)
    print('DONE',name,{k:result.get(k) for k in ('contact','complete','dpu_us','on_time','planned','error')},flush=True)


def run(out,args):
    import airsim
    args.joint18=True
    plan=read(out/'development_freeze.json')
    assert all(digest(Path(p))==sha for p,sha in plan['hashes'].items())
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    if not client.ping():
        raise RuntimeError('AirSim unavailable')
    log=out/'Blocks_joint18/Saved/Logs/Blocks.log'
    calibration_file=out/'contact_calibration.json'
    ok=read(calibration_file)['passed'] if calibration_file.exists() else calibration(client,out,log)
    print('CALIBRATION',ok,flush=True)
    if ok:
        if args.action=='gateguardextra':
            extra=read(out/'extra_development_freeze.json')
            plan['cases'].update(extra['cases'])
            trials=extra['trials']
        else:
            trials=plan['trials']
        for name,spec in trials.items():
            run_one(out,args,client,plan,name,spec,log)


def freeze_extra(out):
    first=read(out/'development_freeze.json')
    summary=read(out/'development_summary.json')
    assert set(summary['trials'])==set(first['trials']), 'complete every first attempt before second development'
    extra=dict(cases={},trials={},refs={},first_summary_sha256=digest(out/'development_summary.json'))
    safe=[r for r in summary['paired'] if r['comparable'] and r['result'][0]['contact'] is True and r['result'][1]['complete']]
    if safe:
        r=min(safe,key=lambda x:x['dpu_delta_us'])
        s=first['trials'][r['trial']]
        main=(s['action'],s['start_ms'],first['model'])
        attempts=[main,('Tc',main[1],first['candidates'][1]['model'])]
        direction=first['cases'][s['case']]['direction']
        extra['reason']='independent confirmation of a matched rescue and corresponding budget-feasible combined action'
    else:
        attempts=[('T',18400,5),('Tc',18400,first['candidates'][1]['model']),('advance',18960,5)]
        direction=1
        extra['reason']='no matched rescue; one earlier window, budget-feasible combination and same-count advance'
    # New offsets are fixed before additional flights and independent of prior trace matching.
    for index,offsets in enumerate(([[0.,0.],[-.025,.045],[.02,-.04]],
                                    [[.02,-.04],[.025,-.045],[0.,0.]]),1):
        key=f'extra_{index}'
        extra['cases'][key]=dict(initial=offsets,direction=direction,opening=1.348)
        ordered=[('F',attempts[0][1],5),*attempts] if index==1 else [*reversed(attempts),('F',attempts[0][1],5)]
        for act,start,model in ordered:
            slot=f'{key}_{act}'
            trial=dict(case=key,action=act,start_ms=start,model=model)
            table(first,trial)
            extra['trials'][slot]=trial
            if act=='F':
                extra['refs'][key]=slot
    path=out/'extra_development_freeze.json'
    if path.exists():
        raise FileExistsError(path)
    write_json(path,extra)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','freeze-extra','gateguard','gateguardextra'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--binary')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    args=parser.parse_args()
    if args.action=='freeze':
        freeze(args.out)
    elif args.action=='freeze-extra':
        freeze_extra(args.out)
    else:
        run(args.out,args)
