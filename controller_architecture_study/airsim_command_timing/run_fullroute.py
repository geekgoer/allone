"""Run or replay frozen whole-route A/B calendars; C uses a separate experiment."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from math import dist
from pathlib import Path
from statistics import median
import subprocess
from threading import Event, Timer
from time import perf_counter_ns

import numpy as np

from gate_route import segment_gate_crossing
from gate_visualization import spawn_gate_sequences
from .run_central_admission import VEHICLES, remote
from .run_single_dnn_actions import collect
from .fullroute_plan import COST_US, DEADLINE_MS, MAIN_CALLS, WIDE_CALLS, gates, paired_schedule, reference, write_json


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def jobs(path):
    with path.open(encoding='utf-8',newline='') as f:
        return [dict(vehicle=row.pop('vehicle'),**{key:int(value) for key,value in row.items()})
                for row in csv.DictReader(f)]


def track_metrics(track, case, plane, origin):
    def margin(crossing, width):
        horizontal=(width-case['bar_m'])/2-abs(crossing.lateral_offset)
        vertical=(case['height_m']-case['bar_m'])/2-abs(crossing.vertical_offset)
        return min(horizontal,vertical)-case['body_plus_margin_m']

    positions = [row['position'] for row in track]
    marks=[]
    for gate in gates(case,plane):
        cross=next((c for a,b in zip(positions,positions[1:]) if (c:=segment_gate_crossing(a,b,gate))),None)
        width=case.get('gate_widths', {}).get(case.get('vehicles',VEHICLES)[plane], {}).get(str(gate.index),case['width_m'])
        marks.append(None if cross is None else margin(cross,width))
    report=dict(gates=len(marks), plane_crossings=sum(m is not None for m in marks),
                aperture_crossings=sum(m is not None and m > -case['body_plus_margin_m'] for m in marks),
                body_clear_crossings=sum(m is not None and m > 0 for m in marks),
                margin_by_gate_m=marks, min_margin_m=min((m for m in marks if m is not None),default=None),
                contacts=sorted({r['collision'] for r in track if r['collision']}), samples=len(track),
                rmse_m=None, bend_rmse_m=None, cross_track_rmse_m=None, bend_cross_track_rmse_m=None)
    if len(track)<2 or origin is None:
        return report
    times=(np.array([r['host_ns'] for r in track],dtype=np.int64)-origin)*1e-9
    duration=case['duration_ms']/1000
    # Sample all strategies on the same time grid. Large holes remain unknown.
    query=np.arange(0,duration,.05)
    right=np.searchsorted(times,query)
    if np.any(right==0) or np.any(right==len(times)) or max(times[right]-times[right-1])>.25:
        return report
    interp=np.column_stack([np.interp(query,times,xyz) for xyz in np.asarray(positions).T])
    ref=np.array([reference(case['layouts'][plane],t) for t in query])
    offset=interp-ref
    err=np.linalg.norm(offset,axis=1)
    tangent=np.array([reference(case['layouts'][plane],t,1)[:2] for t in query])
    side=tangent[:,::-1]*np.array([-1,1])
    cross_track=np.sum(offset[:,:2]*side,axis=1)/np.linalg.norm(tangent,axis=1)
    bends=np.logical_or.reduce([(query>=a)&(query<b) for a,b in case['bends'][plane]])
    report.update(rmse_m=float(np.sqrt(np.mean(err**2))),bend_rmse_m=float(np.sqrt(np.mean(err[bends]**2))),
                  cross_track_rmse_m=float(np.sqrt(np.mean(cross_track**2))),
                  bend_cross_track_rmse_m=float(np.sqrt(np.mean(cross_track[bends]**2))))
    return report


def summarize(folder):
    cfg=read(folder/'config.json')
    case, calendar=cfg['case'],cfg['jobs']
    raw=read(folder/'result.json') if (folder/'result.json').is_file() else {}
    tracks=read(folder/'tracks.json') if (folder/'tracks.json').is_file() else {}
    origin=raw.get('server_origin_ns')
    metrics={name:track_metrics(tracks.get(name,[]),case,i,origin) for i,name in enumerate(VEHICLES)}
    rows=raw.get('requests',[])
    assert len(rows)<=len(calendar)
    probe=raw.get('order_probe')
    if probe and probe['swapped']:
        assert cfg.get('order_probe')==2 and probe['both_ready']
        first=next(i for i,job in enumerate(calendar) if job['release_ms']==17310)
        calendar=calendar.copy()
        calendar[first:first+2]=reversed(calendar[first:first+2])
        assert max(probe['ready_drone1_ns'],probe['ready_drone3_ns'])<=probe['decided_ns']
        assert all(r['ready_ns']<=probe['decided_ns']<=r['dpu_start_ns'] for r in rows[first:first+2])
    assert all(r['tag']==i+1 and all(r[key]==value for key,value in job.items())
               for i,(r,job) in enumerate(zip(rows,calendar)))
    dpu_us=sum(r.get('dpu_run_us',0) for r in rows) if raw else None
    assert dpu_us==raw.get('dpu_us')
    def peak_dpu(window_ms):
        jobs_with_cost=[(r['dpu_start_ns'],r['dpu_run_us']) for r in rows if 'dpu_run_us' in r]
        window=window_ms*1_000_000
        return max((sum(max(0,min(start+cost*1000,t+window)-max(start,t))
                         for start,cost in jobs_with_cost)//1000
                    for t,_ in jobs_with_cost),default=0)
    delivered=sum(r['status']=='adopted' for r in rows)
    crossings=sum(m['plane_crossings'] for m in metrics.values())
    apertures=sum(m['aperture_crossings'] for m in metrics.values())
    clearances=sum(m['body_clear_crossings'] for m in metrics.values())
    total_gates=sum(m['gates'] for m in metrics.values())
    status=Counter(r['status'] for r in rows)
    if len(rows)<len(calendar):
        status['unobserved']=len(calendar)-len(rows)
    complete=(apertures==total_gates and all(not m['contacts'] for m in metrics.values()))
    timing=bool(raw.get('clock_consistent') and delivered==len(calendar) and dpu_us<=cfg['budget_us'])
    qualified=(complete and timing and all(m['rmse_m'] is not None for m in metrics.values()))
    return dict(total_gates=total_gates, plane_crossings=crossings, aperture_crossings=apertures,
                body_clear_crossings=clearances, complete=complete,
                timing=timing, qualified=qualified, dpu_us=dpu_us, peak_1s_dpu_us=peak_dpu(1000) if raw else None,
                planned=len(calendar), adopted=delivered, status=dict(status), aircraft=metrics,
                min_margin_m=min(m['min_margin_m'] for m in metrics.values()) if complete else None,
                rmse_m=float(np.sqrt(np.mean([m['rmse_m']**2 for m in metrics.values()]))) if qualified else None,
                error=read(folder/'failure.json').get('error') if (folder/'failure.json').exists() else None)


def drive_wind(args, stop, origin, schedule, records):
    import airsim

    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=2)
    try:
        for target_ms, vector in schedule:
            target=origin+round(target_ms*1e6)
            if stop.wait(max(0,(target-perf_counter_ns())/1e9)):
                break
            began=perf_counter_ns()
            try:
                client.simSetWind(airsim.Vector3r(*vector))
            finally:
                records.append(dict(target_ms=target_ms,started_ns=began,returned_ns=perf_counter_ns(),wind=vector))
    finally:
        began=perf_counter_ns()
        client.simSetWind(airsim.Vector3r(0.,0.,0.))
        records.append(dict(cleanup=True,started_ns=began,returned_ns=perf_counter_ns(),wind=[0.,0.,0.]))


def drive_spatial_wind(args, stop, origin, spec, records):
    import airsim

    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=2)
    try:
        if stop.wait(max(0,(origin-perf_counter_ns())/1e9)):
            return
        while not stop.is_set():
            state=client.getMultirotorState(vehicle_name=spec['vehicle'])
            x=state.kinematics_estimated.position.x_val
            if x>=spec['trigger_x_m']:
                start=perf_counter_ns()
                records.append(dict(trigger=True,vehicle=spec['vehicle'],x_m=x,
                                    sim_ns=state.timestamp,host_ns=start))
                for ms,vector in spec['schedule']:
                    if stop.wait(max(0,(start+round(ms*1e6)-perf_counter_ns())/1e9)):
                        return
                    call=perf_counter_ns()
                    client.simSetWind(airsim.Vector3r(*vector))
                    records.append(dict(target_ms=ms,started_ns=call,returned_ns=perf_counter_ns(),wind=vector))
                return
            stop.wait(.005)
    finally:
        call=perf_counter_ns()
        client.simSetWind(airsim.Vector3r())
        records.append(dict(cleanup=True,started_ns=call,returned_ns=perf_counter_ns(),wind=[0.,0.,0.]))


def fly(args, client, folder, case, calendar, budget, order_probe=0, observation_ms=0, period_window=None, joint18=None,
        vehicles=VEHICLES, mode="ROUTE", wind=None):
    import airsim

    folder.mkdir()
    cfg=dict(layouts=case['layouts'],jobs=calendar,budget_us=budget,cost_us=COST_US,
             duration_ms=case['duration_ms'],deadline_ms=DEADLINE_MS)
    if order_probe:
        cfg['order_probe']=order_probe
    if observation_ms:
        cfg['observation_ms']=observation_ms
    if period_window:
        cfg['period_window']=period_window
    if joint18 is not None:
        cfg['joint18']=joint18
    synchronized='route_finish_ms' in case
    resume45=getattr(args,'gust45_continue',False)
    trial_id=getattr(args,'trial_nonce',folder.name) if getattr(args,'stage',None) in ('six-gust45','six-gate-risk') else None
    if trial_id:cfg['trial_id']=trial_id
    isolated=case.get('isolated_trial',False)
    if isolated:
        from .admission_trial_identity import command_base, isolated_process, reconcile
        if not trial_id:
            raise ValueError('isolated flight needs a trial identifier')
        isolated_process(args,folder)
        if joint18 and (joint18.get('fleet60_study') or joint18.get('fleet48_mode')):
            span=32768
            if len(calendar)>=span:
                raise ValueError('fleet demand exceeds its command namespace')
        else:
            span=16384 if joint18 and joint18.get('seven_models') and len(calendar)>=8192 else 8192
        cfg['trial_command_base']=command_base(trial_id,span)
        if span!=8192:
            cfg['trial_command_span']=span
    if synchronized:
        cfg.update(speed_study=True,route_finish_ms=case['route_finish_ms'])
    if wind is not None or synchronized:
        cfg['report_origin']=True
    write_json(folder/'config.json',dict(case=case,binary=args.binary,**cfg))
    with (folder/'board.log').open('w',encoding='utf-8') as err, subprocess.Popen(
            remote(args,args.remote_dir+'/fixed.json'),stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=err,encoding='utf-8') as board:
        try:
            board.stdin.reconfigure(newline='\n')
            if not any(line.strip()=='{"ready":true}' for line in board.stdout):
                raise RuntimeError('board exited before READY')
            client.reset()
            client.simPause(False)
            if joint18 is not None:
                client.simSetWind(airsim.Vector3r(0.,0.,0.))
            for name in vehicles:
                client.enableApiControl(True,vehicle_name=name)
                if not client.armDisarm(True,vehicle_name=name):
                    raise RuntimeError('arming failed for '+name)
            for lift in [client.takeoffAsync(timeout_sec=6,vehicle_name=v) for v in vehicles]:
                lift.join()
            with spawn_gate_sequences(client,{v:list(gates(case,i)) for i,v in enumerate(vehicles)},
                    width=case['width_m'],height=case['height_m'],thickness=case['bar_m'],
                    object_prefix='FullRoute_',vehicle_world_offsets=dict(zip(vehicles,case['offsets'])),
                    gate_widths=case.get('gate_widths')) as frame:
                objects=[]
                for bar in frame.objects:
                    p=client.simGetObjectPose(bar.name).position
                    position=[p.x_val,p.y_val,p.z_val]
                    if not dist(position,bar.position)<=.025:
                        raise RuntimeError('gate pose mismatch '+bar.name)
                    entry=dict(name=bar.name,position=position,scale=list(bar.scale))
                    if case.get('physical_gate_audit'):
                        pose=client.simGetObjectPose(bar.name)
                        entry.update(orientation=[getattr(pose.orientation,a+'_val') for a in 'wxyz'],
                                     actor_scale=client.simGetObjectScale(bar.name).to_numpy_array().tolist(),
                                     collision_body='static mesh, calibrated by swept contact')
                    objects.append(entry)
                write_json(folder/'gates.json',objects)
                client.simPause(True)
                paused={}
                for i,name in enumerate(vehicles):
                    initial=airsim.KinematicsState()
                    pos=reference(case['layouts'][i],0)
                    vel=reference(case['layouts'][i],0,1)
                    if 'initial_offsets' in case:
                        dy,dvy=case['initial_offsets'][i]
                        pos[1]+=dy
                        vel[1]+=dvy
                    initial.position=airsim.Vector3r(*(float(x) for x in pos))
                    initial.linear_velocity=airsim.Vector3r(*(float(x) for x in vel))
                    client.simSetKinematics(initial,True,vehicle_name=name)
                    if resume45:
                        paused[name]=dict(position=list(map(float,pos)),velocity=list(map(float,vel)),quaternion=[1.,0.,0.,0.])
                if resume45:
                    for name in vehicles:
                        sample=client.getMultirotorState(vehicle_name=name)
                        k=sample.kinematics_estimated
                        paused[name]['paused_estimate']=dict(sim_ns=sample.timestamp,
                            position=k.position.to_numpy_array().tolist(),velocity=k.linear_velocity.to_numpy_array().tolist(),
                            quaternion=[getattr(k.orientation,n+'_val') for n in 'wxyz'])
                    write_json(folder/'paused_state.json',paused)
                if joint18 is not None:
                    for name in vehicles:
                        client.client.call('falconFeatureAuditBegin',name)
                        if isolated:
                            audit=json.loads(client.client.call('falconFeatureAudit',name))
                            if not audit.get('enabled') or audit.get('vehicle')!=name or audit.get('events'):
                                raise RuntimeError('adoption journal did not reset for '+name)
                stop=Event()
                fleet_study=case.get('fleet60_study',False) or case.get('fleet48_mode')
                track_stop=Event() if fleet_study else stop
                track_timer=None
                with ThreadPoolExecutor(max_workers=len(vehicles)+int(wind is not None or synchronized)) as pool:
                    futures=[pool.submit(collect,track_stop,args.sim_host,args.port,v,bool(period_window) or joint18 is not None)
                             for v in vehicles]
                    wind_future=None
                    wind_records=[]
                    origin=None
                    first=''
                    trace_sensors=None
                    try:
                        if case.get('parallel48_trace'):
                            from .parallel48_segment_trace import begin_route
                            trace=case['parallel48_trace']
                            trace_sensors=begin_route(client,cfg,vehicles,trace.get('delay_vehicle'),
                                trace.get('delay_tag'),trace.get('steps',0))
                        if not synchronized:
                            client.simPause(False)
                        compact=len(vehicles)>24
                        payload=json.dumps(cfg,separators=(',',':')) if compact else json.dumps(cfg)
                        start='GO '+mode+' '+payload+'\n'
                        if wind is not None or synchronized:
                            sent=perf_counter_ns()
                            board.stdin.write(start)
                            board.stdin.close()
                            board.stdin=None
                            # A large scene initializes every receiver while AirSim
                            # is still paused. This is a setup wait, before release.
                            try:
                                first=pool.submit(board.stdout.readline).result(
                                    timeout=24 if fleet_study else (12 if compact else 6))
                            except TimeoutError as exc:
                                raise TimeoutError('board did not report the synchronized start') from exc
                            handshake=json.loads(first)
                            if trial_id and handshake.get('trial_id')!=trial_id:
                                raise RuntimeError('wrong trial in board start handshake')
                            origin=handshake['route_origin_ns']
                            announced=perf_counter_ns()
                            if synchronized:
                                resume=origin-int(case.get('resume_lead_ms',5)*1e6)
                                if isolated and origin<=announced:
                                    write_json(folder/'start_clock.json',dict(trial_id=trial_id,release_origin_ns=origin,
                                               origin_received_ns=announced,error='stale_start_before_resume'))
                                    raise RuntimeError('board reported an already elapsed start')
                                stop.wait(max(0.,(resume-perf_counter_ns())/1e9))
                                call_ns=perf_counter_ns()
                                client.simPause(False)
                                write_json(folder/'start_clock.json',dict(trial_id=trial_id,release_origin_ns=origin,
                                           requested_resume_ns=resume,resume_call_ns=call_ns,resumed_ns=perf_counter_ns(),
                                           configure_begin_ns=sent,origin_received_ns=announced,config_bytes=len(start.encode())))
                            if wind is not None:
                                worker=drive_spatial_wind if isinstance(wind,dict) else drive_wind
                                wind_future=pool.submit(worker,args,stop,origin,wind,wind_records)
                            if fleet_study:
                                # Raw board JSON is transferred after the
                                # timed control loop. Bound trace size without
                                # using the data-transfer timeout as a flight cutoff.
                                until_ns=origin+(case['duration_ms']+500)*1_000_000
                                track_timer=Timer(max(0.,(until_ns-perf_counter_ns())/1e9),track_stop.set)
                                track_timer.start()
                            start=None
                        stdout,_=board.communicate(input=start,timeout=85 if fleet_study else 38)
                    except subprocess.TimeoutExpired:
                        board.kill()
                        stdout,_=board.communicate()
                    except BaseException:
                        board.kill()
                        raise
                    finally:
                        stop.set()
                        track_stop.set()
                        if track_timer is not None:
                            track_timer.cancel()
                        client.simPause(True)
                        if trace_sensors is not None:
                            from .parallel48_segment_trace import finish
                            try:
                                finish(client,trace_sensors,folder/'physical_trace.csv',origin)
                            except Exception as error:
                                write_json(folder/'physical_trace_error.json',dict(error=repr(error)))
                        if wind is not None:
                            failure=None
                            try:
                                if wind_future:
                                    wind_future.result()
                            except Exception as error:
                                failure=repr(error)
                                client.simSetWind(airsim.Vector3r(0.,0.,0.))
                            finally:
                                write_json(folder/'wind.json',dict(origin_ns=origin,schedule=wind,rpc=wind_records,error=failure))
                tracks={}
                for name,future in zip(vehicles,futures):
                    try:
                        tracks[name]=future.result()
                    except Exception as e:
                        (folder/f'{name}_trace_error.txt').write_text(repr(e),encoding='utf-8')
                write_json(folder/'tracks.json',tracks)
                tracks.clear()
                futures.clear()
                with (folder/'board.stdout').open('w',encoding='utf-8') as capture:
                    capture.write(first)
                    capture.write(stdout)
                if joint18 is not None:
                    audits={}
                    for name in vehicles:
                        try:
                            audits[name]=json.loads(client.client.call('falconFeatureAudit',name))
                        except Exception as e:
                            audits[name]=dict(error=repr(e))
                    write_json(folder/('adoption_wire.json' if isolated else 'adoption_audit.json'),audits)
                if board.returncode or not stdout:
                    raise RuntimeError(f'board command exited {board.returncode}')
                last=stdout.rfind('\n',0,len(stdout)-1)+1
                results=json.loads(stdout[last:])
                del stdout
                write_json(folder/'result.json',results)
                if trial_id and (results.get('trial_id')!=trial_id or results.get('server_origin_ns')!=origin):
                    raise RuntimeError('wrong trial in board result')
                if isolated:
                    checked,issues=reconcile(results,audits,trial_id,origin,cfg['trial_command_base'])
                    write_json(folder/'adoption_audit.json',checked)
                    write_json(folder/'adoption_isolation.json',dict(trial_id=trial_id,command_base=cfg['trial_command_base'],
                               accepted=sum(len(x['events']) for x in checked.values()),issues=issues))
        finally:
            if board.poll() is None:
                board.kill()


def freeze_selection(folder, result):
    """Use development flights only. Freeze the criteria even if none qualifies."""
    ranked={}
    for arm in ('a','b'):
        ranked[arm]=[]
        for name in sorted({key.split('__')[0] for key in result if key.startswith(arm)}):
            rows=[row for key,row in result.items() if key.startswith(name+'__')]
            passed=[r for r in rows if r['qualified']]
            if passed and sum(r['dpu_us']<=MAIN_CALLS*COST_US for r in passed)==len(passed):
                ranked[arm].append((len(passed)/len(rows),median(r['min_margin_m'] for r in passed),
                                    -median(r['rmse_m'] for r in passed),name))
    repeated=[r for name,r in result.items() if name.startswith('a165__') and r['qualified']]
    net_spread=np.ptp([r['min_margin_m'] for r in repeated]) if len(repeated)>=3 else None
    rmse_spread=np.ptp([r['rmse_m'] for r in repeated]) if len(repeated)>=3 else None
    best_a=max(ranked['a'],default=None)
    # B may keep the best A if dividing updates across the bends loses value.
    best_b=max(ranked['b'],default=None)
    fallback=max(ranked['b']+([best_a] if best_a else []),default=None)
    chosen=dict(a=best_a[-1] if best_a else None,b=best_b[-1] if best_b else None,
                net_tolerance_m=max(.01,float(net_spread)) if net_spread is not None else None,
                rmse_tolerance_m=max(.01,float(rmse_spread)) if rmse_spread is not None else None,
                b_preferred_or_fallback=fallback[-1] if fallback else None,
                spent_tolerance_fraction=.05,same_table_passes=len(repeated),ranking=ranked)
    write_json(folder/'selection.json',chosen)
    return chosen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--suite',choices=('smoke','development','heldout','equal_calls','order_probe','replay'),required=True)
    p.add_argument('--selection',type=Path)
    p.add_argument('--binary')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    args=p.parse_args()
    if args.suite=='replay':
        print(json.dumps({d.name:summarize(d) for d in sorted(args.output.iterdir())
                          if d.is_dir() and (d/'config.json').exists()},indent=2))
        return
    import airsim

    if not args.binary:
        p.error('real board suite needs --binary')
    for name,digest in read(args.freeze/'sha256.json').items():
        if hashlib.sha256((args.freeze/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('modified frozen plan '+name)
    case=read(args.freeze/'route.json')
    if args.suite=='smoke':
        schedule=[('a165__1','a165',MAIN_CALLS)]
    elif args.suite=='order_probe':
        selection=read(args.freeze/'equal_selection.json')
        schedule=[(f'order_{i:02}_{side}',selection['b'],MAIN_CALLS) for i in range(1,4)
                  for side in (('keep','swap') if i%2 else ('swap','keep'))]
    elif args.suite=='development':
        candidates=read(args.freeze/'candidates.json')
        schedule=[(f'a165__{k}','a165',MAIN_CALLS) for k in range(1,4)]
        schedule.extend((f'{name}__1',name,MAIN_CALLS)
                        for name,row in candidates.items() if name!='a165' and row['eligible'])
        schedule.append(('a135_wide__1','a135',WIDE_CALLS))
    else:
        if args.suite=='equal_calls':
            if args.selection:
                p.error('equal_calls uses the selection in its frozen directory')
            selection=read(args.freeze/'equal_selection.json')
        else:
            selection=read(args.selection) if args.selection else {}
        if not all(selection.get(k) for k in ('a','b','net_tolerance_m','rmse_tolerance_m')):
            p.error('heldout requires frozen successful development and three qualified a165 repeats')
        schedule=paired_schedule(selection)
        if args.suite=='equal_calls' and [list(row) for row in schedule]!=read(args.freeze/'matrix.json'):
            p.error('requested run differs from the frozen equal-calls matrix')
        if args.suite=='heldout':
            schedule.append(('wide_reference','a135',WIDE_CALLS))
    args.output.mkdir(parents=True)
    write_json(args.output/'matrix.json',schedule)
    if args.suite in ('heldout','equal_calls'):
        write_json(args.output/'frozen_selection.json',selection)
        for arm in ('a','b'):
            planned=(args.freeze/f'{selection[arm]}.csv').read_bytes()
            (args.output/f'{arm.upper()}_releases.csv').write_bytes(planned)
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    if not client.ping():
        raise RuntimeError('isolated Blocks unavailable')
    results={}
    for trial,name,cap in schedule:
        path=args.output/trial
        probe={'keep':1,'swap':2}[trial.rsplit('_',1)[1]] if args.suite=='order_probe' else 0
        try:
            fly(args,client,path,case,jobs(args.freeze/f'{name}.csv'),cap*COST_US,probe)
        except Exception as e:
            write_json(path/'failure.json',dict(error=repr(e)))
        results[trial]=summarize(path)
        row=results[trial]
        print(trial,row['aperture_crossings'],row['adopted'],row['planned'],row['status'],row['dpu_us'],flush=True)
        write_json(args.output/'summary.json',results)
    if args.suite=='development':
        ranked={name:r for name,r in results.items() if not name.startswith('a135_wide')}
        freeze_selection(args.output,ranked)


if __name__=='__main__':
    main()
