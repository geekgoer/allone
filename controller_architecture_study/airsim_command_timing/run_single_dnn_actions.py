"""Paired single-aircraft DNN actions at a physical AirSim gate."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from statistics import median
import subprocess
from threading import Event
from time import perf_counter_ns

import numpy as np

from environment import Gate
from gate_route import segment_gate_crossing
from gate_visualization import spawn_gate_sequence
from .probe_blocks import LocalRpc, clock_bounds
from .run_central_admission import remote


PHASES = {'straight': .15, 'entry': 1.13, 'exit': 2.18}
ARMS = {'reference': (180,5), 'period': (135,5), 'model': (180,11),
        'combined': (135,11), 'longer': (216,5)}
VEHICLE = 'Drone1'
THICKNESS = .15
BODY = .525  # Same sphere plus clearance as the previous gate evaluator.
HEIGHT = 2.6  # Distances between bar centers, in metres.
MAX_CONTRAST_SKEW_MS = 5.


def route(direction):
    speed = 1.6
    segments = []
    for t, duration, y in (
        (0., 1.4, [0.]*6),
        (1.4, 1.2, [0.,0.,0.,.9/1.2**2,-.45/1.2**3,0.]),
        (2.6, 3., [.54,.9,0.,0.,0.,0.]),
    ):
        segments.append(dict(start_time=t, duration=duration,
            heading_orientation=[1,0,0,0],
            coefficients=[[speed*t,speed,0,0,0,0],[direction*z for z in y],[-3,0,0,0,0,0]]))
    return dict(duration=5.6, segments=segments)


def state_at(layout, t):
    segment = next(s for s in layout['segments'] if t < s['start_time']+s['duration'])
    dt=t-segment['start_time']
    return ([sum(k*dt**i for i,k in enumerate(c)) for c in segment['coefficients']],
            [sum(i*k*dt**(i-1) for i,k in enumerate(c) if i) for c in segment['coefficients']])


def scene(layout, phase, direction, displaced):
    time = PHASES[phase]
    pos, vel = state_at(layout,time)
    if displaced:
        pos[1]-=direction*.24
        vel[1]-=direction*.48
    center, tangent = state_at(layout,time+.79)
    angle=math.atan2(tangent[1],tangent[0])
    gate=Gate(1,center,[math.cos(angle*.5),0.,0.,math.sin(angle*.5)])
    return pos,vel,gate,angle


def collect(stop, host, port, vehicle=VEHICLE, with_attitude=False):
    rows=[]
    with LocalRpc(port,host) as rpc:
        while not stop.is_set():
            stamp=perf_counter_ns()
            state=rpc.call('getMultirotorState',vehicle)
            end=perf_counter_ns()
            kin=state['kinematics_estimated']
            xyz=lambda key:[kin[key][axis+'_val'] for axis in 'xyz']
            contact=state['collision']
            row=dict(host_ns=stamp, sim_ns=state['timestamp'],
                position=xyz('position'),velocity=xyz('linear_velocity'),
                collision=contact['object_name'] if contact['has_collided'] else None)
            if with_attitude:
                row.update(host_ns=(stamp+end)//2,host_begin_ns=stamp,host_end_ns=end,
                           quaternion=[kin['orientation'][axis+'_val'] for axis in 'wxyz'])
            rows.append(row)
            stop.wait(.016)
    return rows


def geometry(track, gate, angle, width, layout, objects):
    pos=[np.asarray(row['position']) for row in track]
    forward=np.array([math.cos(angle),math.sin(angle),0.])
    side=np.array([-forward[1],forward[0],0.])
    crossing=next((p for a,b in zip(pos,pos[1:]) if
                   (p:=segment_gate_crossing(a,b,gate)) is not None),None)
    margin=lambda y,z:min((width-THICKNESS)*.5-BODY-abs(y),(HEIGHT-THICKNESS)*.5-BODY-abs(z))
    contact=sorted({r['collision'] for r in track if r['collision']})
    swept=[margin(float(side@(p-gate.center)),float(p[2]-gate.center[2])) for p in pos
           if abs(forward@(p-gate.center))<=BODY+THICKNESS*.5]
    # Same common longitudinal evaluation interval for each arm; route x=1.6*t.
    gate_x=float(gate.center[0])
    deviation=[abs(p[1]-state_at(layout,p[0]/1.6)[0][1])
               for p in pos if gate_x-.85<=p[0]<=gate_x+.3]
    return dict(crossed=crossing is not None,
        gate_body_margin_m=None if crossing is None else margin(crossing.lateral_offset,crossing.vertical_offset),
        swept_body_margin_m=min(swept,default=None),peak_y_error_m=max(deviation,default=None),
        contacts=contact, gate_contact=any(x in objects for x in contact), samples=len(track),
        max_trace_gap_ms=max(((b['host_ns']-a['host_ns'])/1e6 for a,b in zip(track,track[1:])),default=None))


def trial(args, client, phase, displaced, arm, name, prepared=None):
    import airsim

    period,model=ARMS[arm]
    if prepared:
        layout=prepared['layout']
        pos,vel=state_at(layout,0)
        gate=prepared['gate']
        angle=prepared['gate_yaw']
        cfg=dict(layout=layout,reference_start_s=0.,period_ms=period,model=model,
                 anchor_ms=prepared['anchor_ms'])
        if 'insert_ms' in prepared:
            cfg['insert_ms']=prepared['insert_ms']
        if 'target_model' in prepared:
            cfg['target_model']=prepared['target_model']
        if 'bend_period_ms' in prepared:
            cfg['bend_period_ms']=prepared['bend_period_ms']
        if 'window_model' in prepared:
            cfg['window_model']=prepared['window_model']
        if 'stage_upgrade' in prepared:
            cfg['stage_upgrade']=prepared['stage_upgrade']
        if 'state_switchback' in prepared:
            cfg['state_switchback']=prepared['state_switchback']
        if 'initial_delta' in prepared:
            dy,dvy=prepared['initial_delta']
            pos=[pos[0],pos[1]+dy,pos[2]]
            vel=[vel[0],vel[1]+dvy,vel[2]]
    else:
        layout=route(args.direction)
        pos,vel,gate,angle=scene(layout,phase,args.direction,displaced)
        cfg=dict(layout=layout,reference_start_s=PHASES[phase],period_ms=period,model=model)
    spec=args.remote_dir.rstrip('/')+'/fixed.json'
    with (args.output/f'{name}.log').open('w',encoding='utf-8') as err, subprocess.Popen(
            remote(args,spec),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,encoding='utf-8') as ps:
        try:
            ps.stdin.reconfigure(newline='\n')
            if not any(line.lstrip().startswith('{"ready":true}') for line in ps.stdout):
                raise RuntimeError('board program failed before READY')
            client.reset()
            client.simPause(False)
            if prepared:
                client.simSetWind(airsim.Vector3r(0.,0.,0.))
            client.enableApiControl(True,vehicle_name=VEHICLE)
            if not client.armDisarm(True,vehicle_name=VEHICLE):
                raise RuntimeError('arming failed')
            client.takeoffAsync(timeout_sec=5,vehicle_name=VEHICLE).join()
            with spawn_gate_sequence(client,[gate],width=args.width,height=HEIGHT,thickness=THICKNESS,
                    object_prefix='FalconSingleStudy_',world_offset=[0,-66,0]) as frame:
                gate_objects=[]
                for bar in frame.objects:
                    readback=client.simGetObjectPose(bar.name).position
                    position=[readback.x_val,readback.y_val,readback.z_val]
                    if math.dist(position,bar.position)>.025 or not all(map(math.isfinite,position)):
                        raise RuntimeError('gate object pose does not match geometry')
                    gate_objects.append(dict(name=bar.name,position=position,scale=bar.scale.tolist()))
                client.simPause(True)
                initial=airsim.KinematicsState()
                initial.position=airsim.Vector3r(*pos)
                initial.linear_velocity=airsim.Vector3r(*vel)
                client.simSetKinematics(initial,True,vehicle_name=VEHICLE)
                audit = {}
                if prepared and prepared.get('adoption_audit'):
                    with LocalRpc(args.port,args.sim_host) as rpc:
                        rpc.call('falconFeatureAuditBegin',VEHICLE)
                    reset = client.simGetGroundTruthKinematics(vehicle_name=VEHICLE).position
                    audit['reset_position'] = [reset.x_val,reset.y_val,reset.z_val]
                stop=Event()
                with ThreadPoolExecutor(max_workers=1) as pool:
                    trace=pool.submit(collect,stop,args.sim_host,args.port,VEHICLE,bool(prepared))
                    try:
                        client.simPause(False)
                        stdout,_=ps.communicate(input='GO STUDY '+json.dumps(cfg)+'\n',timeout=9)
                    except subprocess.TimeoutExpired:
                        ps.kill()
                        stdout,_=ps.communicate()
                    finally:
                        stop.set()
                        client.simPause(True)
                    if prepared:
                        (args.output/f'{name}.stdout').write_text(stdout,encoding='utf-8')
                    track=trace.result()
                if ps.returncode or not stdout.strip():
                    if prepared:
                        (args.output/f'{name}.tracks.json').write_text(json.dumps(track),encoding='utf-8')
                    raise RuntimeError(f'board program exited after GO ({ps.returncode})')
                native=json.loads(stdout.splitlines()[-1])
                if audit:
                    try:
                        with LocalRpc(args.port,args.sim_host) as rpc:
                            audit['journal'] = json.loads(rpc.call('falconFeatureAudit',VEHICLE))
                            audit['server_minus_host_ns'] = clock_bounds(rpc)
                    except (OSError,RuntimeError,ValueError) as exc:
                        audit['error'] = repr(exc)
                score=geometry(track,gate,angle,args.width,layout,frame.object_names)
                gates=dict(center=gate.center.tolist(),yaw=angle,width=args.width,height=HEIGHT,
                           half_body_with_clearance=BODY,thickness=THICKNESS,world_bars=gate_objects)
                info=dict(phase=phase,displaced=displaced,arm=arm,initial_position=pos,initial_velocity=vel,
                          direction=args.direction,config=cfg,gate=gates,metrics=score,trace=track,**native)
                if audit:
                    info['adoption_audit']=audit
                (args.output/f'{name}.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
                return info
        finally:
            if ps.poll() is None:
                ps.kill()


def adopted(run):
    return [r for r in run['requests'] if r['status']=='adopted']


def summarize(groups):
    output={}
    for key, blocks in groups.items():
        margins=[b['reference']['metrics']['gate_body_margin_m'] for b in blocks]
        valid=[x for x in margins if x is not None]
        threshold=max(.01,max(valid)-min(valid)) if len(valid)>=2 else None
        results={}
        for arm in (name for name in ARMS if name != 'reference' and name in blocks[0]):
            contrasts=[]
            for b in blocks:
                old, new = b['reference'], b[arm]
                a,c=adopted(old),adopted(new)
                expected={'period':10,'model':9,'combined':10,'longer':7}[arm]
                chain_ok=(len(a)==9 and len(c)==expected and old['clock_consistent'] and new['clock_consistent'])
                dy=math.dist(a[0]['position'],c[0]['position']) if a and c else None
                dv=math.dist(a[0]['velocity'],c[0]['velocity']) if a and c else None
                angle_delta=2*math.acos(min(1.,abs(sum(q*r for q,r in zip(a[0]['quaternion'],c[0]['quaternion']))))) if a and c else None
                slot_time=lambda rows:[(r['adoption_upper_ns']-r['release_ns'])/1e6 for r in rows]
                skew=max((abs(x-y) for x,y in zip(slot_time(a),slot_time(c))),default=None) if arm=='model' else None
                age=lambda row:(row['adopt_server_ns']-row['sample_server_ns'])/1e6
                age_skew=max((abs(age(x)-age(y)) for x,y in zip(a,c)),default=None) if arm=='model' else None
                ia=[(y['adopt_server_ns']-x['adopt_server_ns'])/1e6 for x,y in zip(c,c[1:])]
                steady=(len(ia)>=4 and all(abs(gap-135)<10 for gap in ia[:4])) if arm in ('period','combined') else True
                if arm=='longer':
                    steady=len(ia)==6 and all(abs(gap-216)<10 for gap in ia)
                matched=(chain_ok and dy<=.035 and dv<=.18 and angle_delta<=.09 and steady and
                         (arm!='model' or skew is not None and skew<=MAX_CONTRAST_SKEW_MS))
                mo,mn=old['metrics'],new['metrics']
                mx,my=mo['gate_body_margin_m'],mn['gate_body_margin_m']
                px,py=mo['peak_y_error_m'],mn['peak_y_error_m']
                contrasts.append(dict(matched=matched,position_delta_m=dy,velocity_delta_mps=dv,attitude_delta_rad=angle_delta,
                    adoption_skew_ms=skew,sample_age_skew_ms=age_skew,
                    first_four_intervals_ms=ia[:4],contacts=[mo['contacts'],mn['contacts']],
                    crossing=[mo['crossed'],mn['crossed']],actual_updates=[len(a),len(c)],
                    clearance_gain_m=mn['gate_body_margin_m']-mo['gate_body_margin_m'] if mx is not None and my is not None else None,
                    peak_y_reduction_m=px-py if px is not None and py is not None else None,
                    dpu_run_us=[sum(r.get('dpu_run_us',0) for r in v['requests']) for v in (old,new)]))
            gains=[c['clearance_gain_m'] for c in contrasts if c['matched'] and c['clearance_gain_m'] is not None
                   and not any(c['contacts'])]
            repeatable=(len(gains)>=3 and threshold is not None and min(gains)>0 and median(gains)>threshold)
            results[arm]=dict(median_gain_m=median(gains) if gains else None,usable=len(gains),
                              advances=repeatable,
                              keeps_clearance=(len(gains)>=3 and threshold is not None and
                                               min(gains)>=-threshold),pairs=contrasts)
        output[key]=dict(reference_margins_m=margins,threshold_m=threshold,actions=results)
    return output


def main():
    import airsim

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',required=True)
    p.add_argument('--binary',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--width',type=float,required=True)
    p.add_argument('--direction',type=int,choices=(-1,1),default=1)
    p.add_argument('--repeats',type=int,choices=(1,3),default=3)
    p.add_argument('--phase',choices=tuple(PHASES),nargs='+',default=list(PHASES))
    p.add_argument('--ref-only',action='store_true',help='wide-gate integration check')
    extra=p.add_mutually_exclusive_group()
    extra.add_argument('--longer',action='store_true',help='compare 216 and 180 ms on the straight')
    extra.add_argument('--combined',action='store_true',help='add a joint action only at the nominal turn exit')
    args=p.parse_args()
    args.output.mkdir(parents=True)
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=10)
    if not client.ping():
        raise RuntimeError('isolated Blocks unavailable')
    groups={}
    arms=['reference','longer'] if args.longer else ['reference','period','model']
    if args.combined:
        arms.append('combined')
    phases=['straight'] if args.longer else ['exit'] if args.combined else args.phase
    for phase in phases:
        for displaced in ((False,) if args.combined else (False,True)):
            key=f'{phase}_{"outward" if displaced else "nominal"}'
            groups[key]=[]
            for rep in range(args.repeats):
                block={}
                for arm in (arms[:1] if args.ref_only else arms[rep:]+arms[:rep]):
                    name=f'{key}_{rep+1}_{arm}'
                    try:
                        r=trial(args,client,phase,displaced,arm,name)
                    except Exception as error:
                        # Keep the attempted arm in the block; later runs can
                        # still distinguish instrumentation from a flight miss.
                        r=dict(phase=phase,displaced=displaced,arm=arm,requests=[],clock_consistent=False,
                               infrastructure_error=f'{type(error).__name__}: {error}',
                               metrics=dict(crossed=False,contacts=[],gate_body_margin_m=None,peak_y_error_m=None))
                        (args.output/f'{name}.json').write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8')
                    block[arm]=r
                    m=r['metrics']
                    print(key,rep+1,arm,'commands',len(adopted(r)),m['crossed'],
                          'margin',m['gate_body_margin_m'],'contact',m['contacts'],
                          r.get('infrastructure_error',''),flush=True)
                groups[key].append(block)
            if not args.ref_only:
                (args.output/'summary.json').write_text(json.dumps(summarize(groups),indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
