"""Single-aircraft closed loop on an absolute AirSim physics grid."""
import json
from time import perf_counter_ns, sleep

import airsim
import numpy as np
from msgpackrpc.error import RPCError

from environment import Gate
from gate_visualization import spawn_gate_sequence
from ..fast_convex_preprocess import encode
from .collision_study import contact_journal
from .control_boundary_geometry import measure
from .control_boundary_plan import CAL, DECISION, END, STEP, commands, scaled_wind, step_index
from .fullroute_plan import gates, write_json
from .gate_duration_study import TARGET
from .gate_duration_teacher import from_kin, native_window, physical_to_native, raw
from .gate_guard_audit import frame, rotation
from .run_fullroute import read


def state(client):
    native=client.simGetGroundTruthKinematics(vehicle_name=TARGET)
    return from_kin(native)|dict(angular_velocity=[native.angular_velocity.x_val,
                       native.angular_velocity.y_val,native.angular_velocity.z_val])


def replay(client, predict, freeze, geometry, spec, folder, log):
    folder.mkdir()
    result=dict(spec=spec,commands=[],wind=[],track=[],contacts=[],events=[],state_checks={})
    history, winds, track = (result[k] for k in ('commands','wind','track'))
    case=freeze['case']; v=TARGET; rpc=client.client
    layout=native_window(case['layouts'][1]); center,basis=frame(case); cal=read(CAL)
    anchor=freeze['earlier' if spec.get('earlier') else 'anchors'][spec['block']].copy()
    anchor['position']=(np.array(anchor['position'])+spec.get('offset_m',0.)*basis[1]).tolist()
    result['anchor']=anchor
    origin=anchor['sample_ms']; sim_clock=lambda:client.getMultirotorState(vehicle_name=v).timestamp
    anchor_release=anchor['release_ms']
    wind_grid={step_index(t,origin):(t,w) for t,w in scaled_wind(freeze['wind'],spec['wind'])}
    pending_wind=iter(sorted(wind_grid))
    next_wind=next(pending_wind,None)
    gate=list(gates(case,1))[2]
    gate=Gate(gate.index,gate.center+np.array(case['offsets'][1]),gate.orientation)
    try:
        client.reset(); client.simPause(False); client.simSetWind(airsim.Vector3r())
        client.enableApiControl(True,vehicle_name=v)
        if not client.armDisarm(True,vehicle_name=v):
            raise RuntimeError('arm refused')
        client.takeoffAsync(timeout_sec=6,vehicle_name=v).join()
        client.simPause(True)
        if client.simGetCollisionInfo(vehicle_name=v).has_collided:
            raise RuntimeError('contact before reconstruction')
        k=airsim.KinematicsState()
        k.position=airsim.Vector3r(*anchor['position']); k.linear_velocity=airsim.Vector3r(*anchor['velocity'])
        w,x,y,z=anchor['quaternion']; k.orientation=airsim.Quaternionr(x,y,z,w)
        k.angular_velocity=airsim.Vector3r(*anchor['angular_velocity'])
        client.simSetKinematics(k,True,vehicle_name=v)
        begin=sim_clock(); result['physics_begin_ns']=begin; result['initial_actual']=state(client)
        start_log=log.stat().st_size
        wall=lambda:rpc.call('falconTraceClock')
        rpc.call('falconFeatureInitialize',v,json.dumps(case['layouts'][1]),wall(),origin/1000)
        rpc.call('falconFeatureAuditBegin',v)
        def packet():
            return json.loads(rpc.call('falconFeatureRead',v))

        def observe(stamp):
            return origin+(stamp-begin)/1e6

        def advance_clock(k):
            now=sim_clock()
            for _ in range(16):
                missing=begin+k*STEP-now
                if missing<=STEP//2:
                    break
                # This RPC uses wall time. Read the physical timestamp after each
                # chunk and request another sub-tick interval if it undershot.
                client.simContinueForTime((missing-400_000)/1e9)
                now=sim_clock()
            if abs(now-(begin+k*STEP))>STEP//6 or not client.simIsPause():
                raise RuntimeError(f'physics grid mismatch at step {k}: {now-begin}, target {k*STEP}')
            return now

        def advance(k):
            nonlocal next_wind
            while next_wind is not None and next_wind<=k:
                stamp=advance_clock(next_wind)
                t,vector=wind_grid[next_wind]
                client.simSetWind(airsim.Vector3r(*vector))
                winds.append(dict(planned_ms=t,physical_ms=observe(stamp),sim_ns=stamp,vector=vector,step=next_wind))
                next_wind=next(pending_wind,None)
            return advance_clock(k)

        def hit():
            return client.simGetCollisionInfo(vehicle_name=v).has_collided

        with spawn_gate_sequence(client,[gate],width=1.498,height=case['height_m'],thickness=.15,
                                 object_prefix='Boundary_Drone2_') as scene:
            objects=scene.object_names
            result['bars']=objects
            result['measured_bars']=[]
            for name in objects:
                cal_bar=next(b for b in geometry['bars'] if name.endswith('_'+b['name']))
                p=client.simGetObjectPose(name).position; scale=client.simGetObjectScale(name)
                actual=basis@(np.array([p.x_val,p.y_val,p.z_val])-np.array(case['offsets'][1])-center)
                extents=[scale.x_val,scale.y_val,scale.z_val]
                result['measured_bars'].append(dict(name=name,center=actual.tolist(),half=extents))
                if (np.max(abs(actual-cal_bar['center']))>.002 or
                        np.max(abs(np.array(extents)-cal_bar['half']))>.002):
                    raise RuntimeError(f'gate bar differs from calibrated geometry: {name}')
            before=sim_clock(); sleep(.06)
            result['paused_drift_ms']=(sim_clock()-before)/1e6
            if abs(result['paused_drift_ms'])>.2:
                raise RuntimeError('pause clock drifted')
            advance(2)
            first=packet()
            if not first or first['applied_id']!=0:
                raise RuntimeError('missing version-zero packet')
            prev=0

            def submit(tag,planned_ms,sample_stamp,command,row,step,delay=0):
                nonlocal prev
                rec=dict(row,tag=tag,previous=prev,planned_ms=planned_ms,sample_ns=sample_stamp,
                         sample_ms=observe(sample_stamp),planned_step=step,command=command)
                history.append(rec)
                if delay:
                    advance(step+delay)
                    if hit():
                        return False
                if not rpc.call('falconFeatureCommand',v,tag,prev,wall()+1_000_000_000,*command):
                    raise RuntimeError(f'version check rejected command {tag}')
                last=sim_clock(); rec['last_not_adopted_ms']=observe(last)
                advance(step+delay+1)
                observed=packet()
                if not observed or observed['applied_id']!=tag:
                    last=sim_clock(); rec['last_not_adopted_ms']=observe(last)
                    advance(step+delay+2); observed=packet()
                if not observed or observed['applied_id']!=tag:
                    if hit():
                        return False
                    raise RuntimeError(f'missing adoption for command {tag}')
                rec.update(adopted_before_ms=observe(observed['sim_ns']),adopted_wall_ns=observed['adopted_ns'],
                           adoption_steps=int(round((observed['sim_ns']-sample_stamp)/STEP)))
                prev=tag
                return True

            submit(1,None,sim_clock(),anchor['held'],dict(controller='history_held'),2)
            setup_step=int(round((sim_clock()-begin)/STEP))
            submit(2,None,sim_clock(),anchor['common'],dict(controller='history_common'),setup_step)
            slots={step_index(t,origin):(t,c) for t,c in commands(spec,anchor_release)}
            end=step_index(END,origin)
            events=sorted(set(slots)|set(wind_grid)|set(range(4,end,4))|{end})
            native=anchor['common']
            for tick in events:
                if begin+tick*STEP<sim_clock():
                    if tick in slots:
                        raise RuntimeError(f'overshot command/wind event {tick}')
                    continue
                stamp=advance(tick)
                s=state(client); t=observe(stamp)
                track.append(dict(time_ms=t,time_ns=stamp,**s))
                if hit():
                    break
                if tick not in slots:
                    continue
                planned,controller=slots[tick]
                if planned in (DECISION-80,DECISION):
                    result['state_checks'][str(planned)]=dict(s,old_command=native,applied_tag=prev,time_ms=t)
                s['reference_s']=t/1000
                x=encode(raw(s),layout.window(t/1000,include_body_rates=False))
                row=dict(controller=controller,state=s,raw237=x.tolist())
                started=perf_counter_ns()
                try:
                    output,details=predict(controller,s,x,planned)
                except (RuntimeError,ValueError,OSError) as e:
                    result['failed_command']=row|dict(planned_ms=planned,error=str(e))
                    raise
                native=physical_to_native(output,cal)
                row.update(output=output,details=details,calculate_wall_us=(perf_counter_ns()-started)/1000)
                if not submit(prev+1,planned,stamp,native,row,tick,spec.get('delay_steps',0)):
                    break
            receipt=json.loads(rpc.call('falconFeatureAudit',v))['events']; result['receipt']=receipt
            sleep(.10)
            result['events']=[e for e in contact_journal(log,start_log) if e['vehicle']==v]
            result['contacts']=[e for e in result['events'] if e['object_name'] in objects]
            result['collision_api']=hit()
            result['contact_unknown']=bool(result['collision_api'] and not result['events'])
            result['timing_valid']=(len(receipt)==len(history) and all(r.get('adopted_ns') for r in receipt)
                and all(r.get('adoption_steps') in (1+spec.get('delay_steps',0),2+spec.get('delay_steps',0))
                        and abs(r['sample_ms']-r['planned_ms'])<=1.6 for r in history if r['planned_ms'] is not None)
                and all(abs(r['physical_ms']-r['planned_ms'])<=1.6 for r in winds)
                and (bool(result['events']) or len(winds)==len(wind_grid))
                and set(result['state_checks'])=={str(DECISION-80),str(DECISION)})
            assess(result,geometry,center,basis,origin,begin)
            with (folder/'contact_log.txt').open('wb') as target, log.open('rb') as source:
                source.seek(start_log)
                target.write(source.read())
    except (RuntimeError,ValueError,OSError,RPCError) as exc:
        result.update(timing_valid=False,error=repr(exc),outcome='technical_or_control_failure')
        if log.exists() and 'start_log' in locals():
            with log.open('rb') as source:
                source.seek(start_log)
                (folder/'contact_log.txt').write_bytes(source.read())
    finally:
        write_json(folder/'report.json',result)
        try:
            client.simSetWind(airsim.Vector3r()); client.simPause(True)
        except RPCError:
            if 'error' not in result:
                raise
    return result


def assess(result, geometry, center, basis, origin, begin):
    track=result['track']; bars=geometry['bars']; pad=geometry['pad']; h=np.array(geometry['body_half'])
    sides={x['name']:x for x in bars}
    left=sides['left']['center'][1]+sides['left']['half'][1]
    right=sides['right']['center'][1]-sides['right']['half'][1]
    top=sides['top']['center'][2]+sides['top']['half'][2]
    bottom=sides['bottom']['center'][2]-sides['bottom']['half'][2]
    back=max(x['center'][0]+x['half'][0] for x in bars)
    first_contact=min((origin+(e['sim_ns']-begin)/1e6 for e in result['events']),default=float('inf'))
    rows=[]
    for s in track:
        if s['time_ms']>=first_contact:
            break
        m=measure(s['position'],s['quaternion'],center,basis,bars,h,pad)
        velo=basis@np.array(s['velocity']); rot=rotation(s['quaternion'])
        rows.append([s['time_ms'],*m['local'],*velo,m['expanded'],m['local'][0]-m['support'][0]-pad,
                     np.arctan2(rot[2,1],rot[2,2]),np.arctan2(rot[1,0],rot[0,0])])
    columns=['ms','advance_m','lateral_m','down_m','v_advance','v_lateral','v_down','envelope_m','rear_m','roll_rad','yaw_rad']
    crossed=None; clear_at=None
    for a,b in zip(rows,rows[1:]):
        if a[1]<0<=b[1]:
            ratio=-a[1]/(b[1]-a[1]); p=np.array(a)+ratio*(np.array(b)-a)
            if left<=p[2]<=right and top<=p[3]<=bottom:
                crossed=p[0]
        if crossed is not None and b[8]>back:
            if clear_at is None:
                clear_at=b[0]
        else:
            clear_at=None
    outcome=('bar_contact' if result['contacts'] else 'other_contact' if result['events'] else
             'unknown' if result['contact_unknown'] else 'clean_pass' if clear_at is not None and track[-1]['time_ms']>=END-1.6
             else 'incomplete')
    result.update(outcome=outcome,crossing_ms=crossed,tail_clear_ms=clear_at,
                  first_contact_ms=first_contact if np.isfinite(first_contact) else None,
                  local_track=dict(columns=columns,rows=rows))
