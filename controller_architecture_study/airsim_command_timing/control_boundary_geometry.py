"""Compare the reference envelope and historical poses to individually measured bars."""
import argparse
from pathlib import Path

import numpy as np

from .collision_study import audit
from .control_boundary_plan import OLD
from .fullroute_plan import write_json
from .gate_duration_teacher import native_window
from .gate_guard_audit import first_hit, frame, rotation
from .run_fullroute import read


def bars_for(folder,case):
    center,basis=frame(case)
    shift=np.array(case['offsets'][1])
    bars=[dict(name=r['name'].rsplit('_',1)[-1],center=(basis@(np.array(r['position'])-shift-center)).tolist(),
               half=r['actor_scale']) for r in read(folder/'gates.json') if r['name'].startswith('FullRoute_Drone2_3_')]
    lookup={r['name']:r for r in bars}
    assert len(bars)==4 and set(lookup)=={'left','right','top','bottom'}
    assert abs(lookup['right']['center'][1]-lookup['left']['center'][1]-1.498)<.002
    assert lookup['left']['center'][1]<0<lookup['right']['center'][1] and lookup['top']['center'][2]<0<lookup['bottom']['center'][2]
    return bars


def measure(p,q,center,basis,bars,h,pad):
    local=basis@(p-center)
    support=np.abs(basis@rotation(q))@h
    v=np.array([np.abs(local-r['center'])-r['half']-support for r in bars])
    d=np.max(v,axis=1)
    i=int(np.argmin(d))
    return dict(local=local.tolist(),q=list(q),support=support.tolist(),unexpanded=float(d[i]),expanded=float(d[i]-pad),
                bar=bars[i]['name'],side_gaps={r['name']:float(x-pad) for r,x in zip(bars,d)})


def summarize(out):
    freeze=read(out/'freeze.json')
    case=freeze['case']
    center,basis=frame(case)
    bars=bars_for(OLD/'b01_F',case)
    body=freeze['geometry']
    h=np.array(body['local_bounds_half_m']); pad=body['empirical_padding_m']
    window=native_window(case['layouts'][1])
    times=np.arange(17600,20801)
    refs=[window.window(int(t)/1000,horizon=1,include_body_rates=False)[0] for t in times]
    nominal=[dict(t_ms=int(t),**measure(r.position,r.orientation,center,basis,bars,h,pad)) for t,r in zip(times,refs)]
    forward=np.array([r['local'][0] for r in nominal]); center_time=int(times[np.argmin(abs(forward))])
    assert abs(center_time-19620)<=1 and np.min(np.diff(forward))>0
    first=next(r for r in nominal if r['local'][0]+r['support'][0]+pad+.075>=0)
    last=next(r for r in nominal if r['local'][0]-r['support'][0]-pad-.075>0)
    evidence=[]
    for folder in sorted(OLD.glob('b[0-9][0-9]_[FSL]')):
        actual_case=read(folder/'config.json')['case']; actual_bars=bars_for(folder,actual_case)
        raw=read(folder/'result.json'); tracks=read(folder/'tracks.json'); result=audit(folder)
        hit=first_hit(result,raw,tracks)
        event=min(result['events'],key=lambda e:e['sim_ns']) if result['events'] else None
        history=[]; spliced=[]; delta=[]
        for r in tracks['Drone2']:
            t=(r['host_ns']-raw['server_origin_ns'])/1e6
            if not 17600<=t<=20800 or (event and r['sim_ns']>=event['sim_ns']):
                continue
            m=measure(r['position'],r['quaternion'],center,basis,actual_bars,h,pad)
            history.append(dict(t_ms=t,**m))
            nx=m['local'][0]
            if forward[0]<=nx<=forward[-1]:
                t_ref=np.interp(nx,forward,times)
                reference=window.window(t_ref/1000,horizon=1,include_body_rates=False)[0]
                spliced.append(dict(t_ms=t,reference_ms=t_ref,**measure(reference.position,r['quaternion'],center,basis,actual_bars,h,pad)))
            if len(history)>1:
                delta.append(t-history[-2]['t_ms'])
        evidence.append(dict(flight=folder.name,contact=result['contact'],hit_ms=hit,
            real_min=min(history,key=lambda r:r['expanded']) if history else None,
            splice_min=min(spliced,key=lambda r:r['expanded']) if spliced else None,
            max_spacing_ms=max(delta,default=None),median_spacing_ms=float(np.median(delta)) if delta else None))
    write_json(out/'geometry.json',dict(bars=bars,nominal=nominal,body_half=h.tolist(),pad=pad,front_ms=first['t_ms'],rear_ms=last['t_ms'],
              plane_ms=center_time,unexpanded=min(nominal,key=lambda r:r['unexpanded']),expanded=min(nominal,key=lambda r:r['expanded']),
              historical=evidence,confirmed_reference_collision=False,
              qualification='measured oriented component envelope; positive separation supports screening, overlap alone cannot establish engine contact'))


def sweep(out, attempt=None):
    """Exercise Unreal's collision-enabled pose sweep with positive and negative controls."""
    import airsim
    from time import sleep
    from environment import Gate
    from gate_visualization import spawn_gate_sequence
    from .collision_study import contact_journal
    from .fullroute_plan import gates

    path=out/(f'geometry_sweep_{attempt}.json' if attempt else 'geometry_sweep.json')
    if path.exists():
        raise FileExistsError(path)
    client=airsim.MultirotorClient(ip='127.0.0.1',port=41595,timeout_value=8)
    case=read(out/'freeze.json')['case']; center,basis=frame(case)
    original=list(gates(case,1))[2]; v='Drone2'
    g=Gate(original.index,original.center+np.array(case['offsets'][1]),original.orientation)
    log=out/'Blocks_boundary/Saved/Logs/Blocks.log'
    w=native_window(case['layouts'][1]); reports={}
    for name,lateral in (('left_forced',-.55),('centered',0.),('reference',None)):
        client.reset(); client.simPause(True); client.simSetWind(airsim.Vector3r())
        def pose(p,q):
            return airsim.Pose(airsim.Vector3r(*map(float,p)),airsim.Quaternionr(*map(float,[q[1],q[2],q[3],q[0]])))
        rows=[]; first=None; start=log.stat().st_size
        if lateral is None:
            points=[(i,r.position,r.orientation) for i in range(19000,20201)
                    for r in (w.window(i/1000,horizon=1,include_body_rates=False)[0],)]
        else:
            points=[(i,center+basis.T@np.array([along,lateral,0.]),original.orientation)
                    for i,along in enumerate(np.linspace(-1.1,1.1,112))]
        client.simSetVehiclePose(pose(points[0][1],points[0][2]),True,vehicle_name=v)
        client.simContinueForTime(.007)
        with spawn_gate_sequence(client,[g],width=1.498,height=case['height_m'],thickness=.15,
                                 object_prefix='BoundarySweep_') as scene:
            checked=[]
            for obj in scene.object_names:
                p=client.simGetObjectPose(obj).position; scale=client.simGetObjectScale(obj)
                checked.append(dict(name=obj,position=[p.x_val,p.y_val,p.z_val],scale=[scale.x_val,scale.y_val,scale.z_val]))
            for i,p,q in points[1:]:
                desired=pose(p,q)
                k=airsim.KinematicsState()
                k.position,k.orientation=desired.position,desired.orientation
                client.simSetKinematics(k,False,vehicle_name=v)
                # Multirotor pose requests are applied in updateRendering.
                # Give it a frame; zero speed limits integration drift.
                client.simContinueForTime(.007)
                obs=client.simGetVehiclePose(vehicle_name=v).position
                error=float(np.linalg.norm(np.array([obs.x_val,obs.y_val,obs.z_val])-p))
                rows.append([i,*map(float,p),error])
                status=client.simGetCollisionInfo(vehicle_name=v)
                if status.has_collided:
                    first=dict(index=i,object=status.object_name,stamp=status.time_stamp)
                    break
            sleep(.12)
            hits=[e for e in contact_journal(log,start) if e['vehicle']==v and e['object_name'] in scene.object_names]
        reports[name]=dict(points=rows,first=first,objects=checked,journal=hits,full_path=len(rows)==len(points)-1,
                           max_requested_error_m=max(r[-1] for r in rows))
    p,n,r=(reports[k] for k in ('left_forced','centered','reference'))
    calibrated=bool(p['journal'] and p['first'] and n['full_path'] and not n['journal'] and not n['first'] and
                    n['max_requested_error_m']<=.002)
    confirmed=bool(calibrated and r['journal'] and r['first'])
    write_json(path,dict(controls_pass=calibrated,confirmed_reference_collision=confirmed,reports=reports,
        qualification='Positive hit can establish a swept collision. A missing hit in this root translation sweep does not certify clearance under rotation.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--sweep',action='store_true')
    parser.add_argument('--attempt')
    args=parser.parse_args()
    if args.sweep:
        sweep(args.out,args.attempt)
    else:
        summarize(args.out)
