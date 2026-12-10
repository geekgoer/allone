"""Whole-route Q7-only AirSim flight and physical evidence collection."""
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter_ns, sleep

import numpy as np

from environment import Gate
from gate_visualization import spawn_gate_sequence
from ..convex_teacher import ConvexTeacher, QPConfig
from .collision_study import contact_journal
from .control_boundary_plan import CAL, STEP
from .fullroute_plan import write_json
from .gate_duration_teacher import native_window, physical_to_native, raw
from .gate_guard_audit import rotation
from .q7_update_plan import WARM_MS, slots, spatial
from .run_fullroute import read


VEHICLE='Drone2'
CLIENT_DIR=Path('F:/Airsim/AirSim/PythonClient')


def simulator(port):
    # The QP venv already loaded its own NumPy and SciPy. Use the existing
    # AirSim venv's older RPC dependencies (the RPC client expects Tornado 4).
    runtime=str(CLIENT_DIR/'.venv/Lib/site-packages')
    if runtime not in sys.path:
        sys.path[:0]=[str(CLIENT_DIR),runtime]
    import airsim
    return airsim,airsim.MultirotorClient(ip='127.0.0.1',port=port,timeout_value=12)


def evaluate(route, report):
    steps=report['track']; events=report['events']; stop=min((e['sim_ns'] for e in events),default=float('inf'))
    clean=[r for r in steps if r['sim_ns']<stop and r['t_ms']>=0]
    scores=spatial(route,clean)
    measured=[]
    h=np.array([.490847,.490847,.146496]); pad=.04295
    prev=-float('inf')
    for gate in route['gates']:
        center=np.array(gate['center']); basis=rotation(gate['quaternion']).T
        coords=(np.array([r['position'] for r in clean])-center)@basis.T if clean else np.empty((0,3))
        crossings=np.flatnonzero((coords[:-1,0]<0)&(coords[1:,0]>=0))
        match=None
        for i in crossings:
            a,b=coords[i:i+2]; t=-a[0]/(b[0]-a[0]); point=a+t*(b-a)
            ms=clean[i]['t_ms']+(clean[i+1]['t_ms']-clean[i]['t_ms'])*t
            if ms<=prev or abs(point[1])> (gate['width']-gate['thickness'])/2 or abs(point[2])>(gate['height']-gate['thickness'])/2:
                continue
            u=np.array(clean[i]['quaternion']); v=np.array(clean[i+1]['quaternion']); q=u*(1-t)+np.sign(u@v)*v*t
            support=abs(basis@rotation(q))@h
            margin=min((gate['width']-gate['thickness'])/2-abs(point[1])-support[1],
                       (gate['height']-gate['thickness'])/2-abs(point[2])-support[2])
            tail=next((r['t_ms'] for j,r in enumerate(clean[i+1:],i+1) if coords[j,0]>.075+pad+(abs(basis@rotation(r['quaternion']))@h)[0]),None)
            match=dict(index=gate['index'],center_ms=ms,tail_ms=tail,net_center_margin_cm=margin*100,
                       lateral_cm=float(point[1]*100),height_cm=float(point[2]*100)); prev=ms
            break
        if match is None:
            break
        measured.append(match)
    complete=len(measured)==len(route['gates']) and all(r['tail_ms'] is not None for r in measured)
    full_clock=bool(steps and steps[-1]['t_ms']>=route['observation_end_ms']-1.6)
    passed=complete and full_clock and not events and not report['contact_unknown']
    return dict(finished=bool(passed),gates=measured,score_cm=scores,
                worst_cm=max(scores[1:]) if all(s is not None for s in scores[1:]) else None,
                min_gate_cm=min((g['net_center_margin_cm'] for g in measured),default=None),
                outcome=('bar_contact' if report['contacts'] else 'other_contact' if events else
                         'unknown_contact' if report['contact_unknown'] else 'clean_finish' if passed else 'incomplete'))


def fly(port,route,spec,folder,log,teacher):
    airsim,client=simulator(port); rpc=client.client; v=VEHICLE
    folder.mkdir()
    result=dict(spec=spec,commands=[],track=[],wind=[],bodies=[],contacts=[],events=[],timing_valid=False,
                outcome='technical_failure',finished=False,worst_cm=None,min_gate_cm=None)
    commands,track,winds=(result[k] for k in ('commands','track','wind'))
    layout=native_window(route['layout']); cal=read(CAL); log_start=None
    grid=slots(route['horizon_ms'],spec['table']); by_tick={k:(t,kind) for k,t,kind in grid}
    wind_grid={round((t+WARM_MS)*1e6/STEP):(t,(spec['wind']*np.asarray(w)).tolist()) for t,w in route['wind']}
    end=round((route['observation_end_ms']+WARM_MS)*1e6/STEP)
    sim_stamp=lambda:client.getMultirotorState(vehicle_name=v).timestamp
    def submit(tag,previous,command):
        expiry=rpc.call('falconTraceClock')+1_000_000_000
        return rpc.call('falconFeatureCommand',v,tag,previous,expiry,*command)

    try:
        client.reset(); client.simPause(False); client.simSetWind(airsim.Vector3r())
        client.enableApiControl(True,vehicle_name=v)
        if not client.armDisarm(True,vehicle_name=v):
            raise RuntimeError('arming failed')
        client.takeoffAsync(timeout_sec=6,vehicle_name=v).join()
        client.simPause(True)
        if client.simGetCollisionInfo(vehicle_name=v).has_collided:
            raise RuntimeError('contact during preparation')
        start=layout.window(0.,horizon=1,include_body_rates=False)[0]
        initial=airsim.KinematicsState()
        initial.position=airsim.Vector3r(*(start.position+[0.,spec['offset'],0.]))
        initial.linear_velocity=airsim.Vector3r(*start.velocity)
        w,x,y,z=start.orientation; initial.orientation=airsim.Quaternionr(x,y,z,w)
        client.simSetKinematics(initial,True,vehicle_name=v)
        before=sim_stamp(); log_start=log.stat().st_size
        rpc.call('falconFeatureInitialize',v,json.dumps(route['layout']),rpc.call('falconTraceClock'),0.)
        rpc.call('falconFeatureAuditBegin',v)
        prefix='Q7Update_'
        with ExitStack() as stack:
            names=set()
            for i,g in enumerate(route['gates']):
                gate=Gate(g['index'],g['center'],g['quaternion'])
                scene=stack.enter_context(spawn_gate_sequence(client,[gate],width=g['width'],height=g['height'],
                          thickness=g['thickness'],object_prefix=prefix,clear_previous=i==0,
                          world_offset=route.get('sim_offset',route['offset'])))
                for bar in scene.objects:
                    p=client.simGetObjectPose(bar.name); extent=client.simGetObjectScale(bar.name)
                    error=np.linalg.norm(p.position.to_numpy_array()-bar.position)
                    # EditorCube has a 2 m source width, hence actor scale is half size.
                    if (error>.002 or abs(np.dot(p.orientation.to_numpy_array(),gate.orientation[[1,2,3,0]]))<.999
                            or np.max(abs(extent.to_numpy_array()-bar.scale))>.002):
                        raise RuntimeError(f'gate position, orientation or dimensions mismatch {bar.name}')
                    result['bodies'].append(dict(name=bar.name,center=p.position.to_numpy_array().tolist(),
                                          orientation=p.orientation.to_numpy_array().tolist(),actor_scale=extent.to_numpy_array().tolist()))
                    names.add(bar.name)
            sleep(.025); result['paused_drift_ms']=(sim_stamp()-before)/1e6
            if result['paused_drift_ms']!=0.:
                raise RuntimeError('pause drift')
            def advance(stamp,target):
                for _ in range(16):
                    left=target-stamp
                    if left<=STEP//2:
                        break
                    client.simContinueForTime((left-400_000)/1e9)
                    stamp=sim_stamp()
                if abs(stamp-target)>STEP//6:
                    raise RuntimeError(f'physical grid mismatch by {(stamp-target)/1e6:.3f} ms')
                return stamp
            epoch=advance(before,before+STEP*2); now=epoch
            ms=lambda stamp:(stamp-epoch)/1e6-WARM_MS
            result['epoch_ns']=epoch; prev=0; native=None
            raw_packet=lambda:json.loads(rpc.call('falconFeatureRead',v))
            for tick in sorted(set(range(0,end,4))|set(by_tick)|set(wind_grid)|{end}):
                if now>epoch+tick*STEP:
                    if tick in by_tick or tick in wind_grid:
                        raise RuntimeError('missed scheduled sample/wind event')
                    continue
                now=advance(now,epoch+tick*STEP)
                if tick in wind_grid:
                    t,vector=wind_grid[tick]; client.simSetWind(airsim.Vector3r(*vector))
                    winds.append(dict(planned_ms=t,actual_ms=ms(now),vector=vector,sim_ns=now))
                if client.simGetCollisionInfo(vehicle_name=v).has_collided:
                    break
                s=raw_packet()
                if not s or s['applied_id']!=prev or s['sim_ns']!=now:
                    raise RuntimeError(f'physical packet mismatch at {tick}, expected version {prev}, '
                                       f'got {None if not s else (s["applied_id"],s["sim_ns"]-now)}')
                observation={k:s[k] for k in ('position','velocity','quaternion','angular_velocity','applied_id','sim_ns')}
                observation['t_ms']=ms(now); track.append(observation)
                if tick not in by_tick:
                    continue
                t,kind=by_tick[tick]; tag=prev+1
                start_cpu=perf_counter_ns()
                refs=layout.window((now-epoch)/1e9,include_body_rates=False)
                u,details=teacher.query(raw(observation),refs)
                cpu=(perf_counter_ns()-start_cpu)/1000
                if sim_stamp()!=now:
                    raise RuntimeError('solver advanced physical clock')
                cmd=physical_to_native(u,cal)
                row=dict(id=tag,previous=prev,kind=kind,planned_ms=t,sample_ms=ms(now),position=s['position'],
                         old_command=native,native=cmd,output=u.tolist(),qp_us=details['solve_ms']*1000,cpu_us=cpu)
                commands.append(row)
                if not submit(tag,prev,cmd):
                    raise RuntimeError(f'command rejected for tag {tag}')
                row['submitted']=True
                now=advance(now,now+STEP); adoption=raw_packet()
                if not adoption or adoption['applied_id']!=tag:
                    now=advance(now,now+STEP); adoption=raw_packet()
                if not adoption or adoption['applied_id']!=tag or adoption['sim_ns']!=now:
                    raise RuntimeError(f'missing adoption {tag}')
                row.update(adopted_ms=ms(now),adopted_wall_ns=adoption['adopted_ns'])
                prev=tag; native=cmd
            result['receipt']=json.loads(rpc.call('falconFeatureAudit',v))['events']
            sleep(.06)
            result['events']=[z for z in contact_journal(log,log_start) if z['vehicle']==v]
            result['contacts']=[z for z in result['events'] if z['object_name'] in names]
            result['contact_unknown']=bool(client.simGetCollisionInfo(vehicle_name=v).has_collided and not result['events'])
            result['timing_valid']=(len(commands)==len(result['receipt']) and all(r['adopted_ns'] for r in result['receipt'])
                and all(r.get('adopted_wall_ns') and 0.<r['adopted_ms']-r['sample_ms']<=55. and
                        abs(r['sample_ms']-r['planned_ms'])<=1.51 for r in commands)
                and all(a['adopted_ms']<b['sample_ms'] for a,b in zip(commands,commands[1:]))
                and all(abs(w['actual_ms']-w['planned_ms'])<=1.51 for w in winds)
                and (bool(result['events']) or len(winds)==len(wind_grid) and commands[-1]['kind']=='tail'))
            result.update(evaluate(route,result))
            result['initial']=next((r for r in track if r['sim_ns']==epoch+round(WARM_MS*1e6/STEP)*STEP),None)
    except Exception as exc:
        result['error']=repr(exc)
    finally:
        if log_start is not None:
            with log.open('rb') as src:
                src.seek(log_start); (folder/'contact_log.txt').write_bytes(src.read())
        write_json(folder/'report.json',result)
        try:
            client.simSetWind(airsim.Vector3r()); client.simPause(True)
        except Exception:
            if 'error' not in result:
                raise
    return result


def q7():
    return ConvexTeacher(replace(QPConfig(),attitude_gain=7.))
