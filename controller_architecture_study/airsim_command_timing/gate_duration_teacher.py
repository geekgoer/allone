"""Audit the training teacher and run a separately matched single-loop diagnosis."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import sleep
from types import SimpleNamespace

import numpy as np

from airsim_interface import RawDroneState
from environment import Gate
from gate_visualization import spawn_gate_sequence
from .collision_study import contact_journal
from .fullroute_plan import gates, reference, write_json
from .gate_duration_study import TARGET
from .gate_guard_audit import frame
from .joint18_board_stage import run_board
from .joint18_catalog import BUNDLE, RESULTS
from .run_fullroute import read
from .run_single_period_contrast import digest
from ..fast_convex_preprocess import FastReferenceWindow, encode

BASE=RESULTS/'decision_convex_96k_v1/manifest.json'
RECOVERY=RESULTS/'decision_convex_recovery_v1/manifest.json'
CAL=Path('configs/thrust_calibration.json')


def native_window(layout):
    segments=[SimpleNamespace(start_time=r['start_time'],end_time=r['start_time']+r['duration'],
                            primitive=SimpleNamespace(coefficients=np.asarray(r['coefficients']),duration=r['duration']),
                            heading_orientation=r['heading_orientation']) for r in layout['segments']]
    duration=layout['duration']
    p,v,a=[reference(layout,duration,k) for k in range(3)]
    trajectory=SimpleNamespace(segments=segments,duration=duration,final_position=p,final_velocity=v,final_acceleration=a)
    return FastReferenceWindow(trajectory,SimpleNamespace(gravity=9.80665))


def raw(s):
    return RawDroneState(np.array(s['position']),np.array(s['quaternion']),np.array(s['velocity']),
                         np.zeros(3),np.zeros(3))


def physical_to_native(u,cal):
    thrust,rx,ry,rz=np.clip(u,[2,-3,-3,-2],[20,3,3,2])
    throttle=cal['hover_throttle']+(thrust-cal['hover_thrust_accel'])/cal['thrust_accel_per_throttle']
    return [float(rx),float(ry),float(rz),float(np.clip(throttle,cal['min_throttle'],cal['max_throttle']))]


def verify_teacher():
    from ..convex_teacher import ConvexTeacher

    t=ConvexTeacher()
    active=json.loads(json.dumps(t.signature()))
    manifests={str(p):digest(p) for p in (BASE,RECOVERY)}
    latest=read(RECOVERY)['config']['teacher']
    base=read(BASE)['config']['teacher']
    assert all(d[k]==active[k] for d in (base,latest) for k in ('teacher','settings','osqp_version','independent_zero_primal_dual_start'))
    registry=read(BUNDLE/'dpu_model_registry.json')
    configs={}
    for entry in registry['models']:
        checkpoint=Path(entry['source_checkpoint'])
        assert digest(checkpoint)==entry['source_checkpoint_sha256']
        path=checkpoint.with_name('config.json')
        config=read(path)
        manifest=read(Path(config['data_dir'])/'split_manifest.json')
        assert manifest['source_manifest_sha256']==config['dataset_source_sha256']==manifests[str(BASE)]
        assert manifest['augmentation_manifest_sha256']==config['augmentation_manifest_sha256']==manifests[str(RECOVERY)]
        assert config['input_contract']==registry['contract']
        assert config['dataset_file_sha256']['normalization.json']==registry['normalization_sha256']==digest(BUNDLE/'normalization.json')
        configs[entry['numeric_id']]=dict(config_sha256=digest(path),checkpoint_sha256=entry['source_checkpoint_sha256'])
    return t,dict(signature=active,manifests=manifests,model_configs=configs,normalization_sha256=registry['normalization_sha256'],
                  reference={'horizon':20,'reference_step_s':.1,'units':'NED/FRD'}, calibration=read(CAL))


def offline(out):
    t,identity=verify_teacher()
    result=[]
    cal=identity['calibration']
    fixed=read(out/'duration_summary.json')
    keys=[b['results']['F'] for b in fixed['blocks'].values() if b['contact'][0] is True]
    for name in keys:
        f=out/name
        data=read(f/'result.json')
        layout=read(f/'config.json')['case']['layouts'][1]
        w=native_window(layout)
        for r in data['requests']:
            if r['vehicle']!=TARGET or not 18400<=r['release_ms']<=19440 or 'dnn_output' not in r:
                continue
            sample=(r['sample_server_ns']-data['server_origin_ns'])/1.e9
            state=raw(r)
            refs=w.window(sample,include_body_rates=False)
            prediction=t.query(state,refs)[0].tolist()
            rebuilt=encode(state,refs)
            result.append(dict(trial=name,tag=r['tag'],sample_s=sample,model5=r['dnn_output'],teacher=prediction,
                teacher_native=physical_to_native(prediction,cal),model5_native=r['command_rates_throttle'],
                max_abs_reencode_error=float(np.max(np.abs(rebuilt-r['raw237']))) if 'raw237' in r else None))
    assert result
    write_json(out/'teacher_command_comparison.json',dict(identity=identity,rows=result,median_abs_delta=[median(abs(a-b)
               for r in result for a,b in [(r['teacher_native'][i],r['model5_native'][i])]) for i in range(4)]))


def worker(layout):
    from ..convex_teacher import ConvexTeacher

    t=ConvexTeacher()
    w=native_window(read(layout))
    for line in sys.stdin:
        message=json.loads(line)
        state=raw(message)
        refs=w.window(message['reference_s'],include_body_rates=False)
        print(json.dumps(dict(output=t.query(state,refs)[0].tolist())),flush=True)


def from_kin(kin):
    return {name:[float(getattr(obj,f'{a}_val')) for a in axes] for name,obj,axes in
            [('position',kin.position,'xyz'),('velocity',kin.linear_velocity,'xyz'),('quaternion',kin.orientation,'wxyz')]}


def stepped_flight(client,controller,case,focus,wind,folder,log,metric):
    import airsim

    folder.mkdir()
    rows, winds, track=[],[],[]
    start_log=log.stat().st_size
    v=TARGET
    result={}
    try:
        client.reset()
        client.simPause(False)
        client.simSetWind(airsim.Vector3r())
        client.enableApiControl(True,vehicle_name=v)
        if not client.armDisarm(True,vehicle_name=v):
            raise RuntimeError('cannot arm stepped virtual aircraft')
        client.takeoffAsync(timeout_sec=6,vehicle_name=v).join()
        client.simPause(True)
        initial=airsim.KinematicsState()
        initial.position=airsim.Vector3r(*focus['position'])
        initial.linear_velocity=airsim.Vector3r(*focus['velocity'])
        qw,qx,qy,qz=focus['quaternion']
        initial.orientation=airsim.Quaternionr(qx,qy,qz,qw)
        initial.angular_velocity=airsim.Vector3r(*focus['angular_velocity'])
        client.simSetKinematics(initial,True,vehicle_name=v)
        sim_clock=lambda:client.getMultirotorState(vehicle_name=v).timestamp
        wall_clock=lambda:client.client.call('falconTraceClock')
        begin=sim_clock()
        elapsed=lambda:(sim_clock()-begin)/1e6
        ref=focus['reference_ms']
        layout=case['layouts'][1]
        w=native_window(layout)
        rpc=client.client
        rpc.call('falconFeatureInitialize',v,json.dumps(layout),wall_clock(),ref/1000)
        rpc.call('falconFeatureAuditBegin',v)
        gate=list(gates(case,1))[2]
        gate=Gate(gate.index,gate.center+np.array(case['offsets'][1]),gate.orientation)
        with spawn_gate_sequence(client,[gate],width=1.498,height=case['height_m'],thickness=.15,object_prefix='FullRoute_') as scene:
            objects=scene.object_names
            current=[0.,0.,0.]
            stops=iter((t-ref,value) for t,value in wind if t>ref)
            event=next(stops,(float('inf'),None))
            for t,value in wind:
                if t<=ref:
                    current=value
            client.simSetWind(airsim.Vector3r(*current))
            winds.append(dict(planned_ms=0,physics_ms=elapsed(),vector=current))
            paused_at=elapsed()
            sleep(.060)
            paused_drift=elapsed()-paused_at
            if abs(paused_drift)>.2 or not client.simIsPause():
                raise RuntimeError(f'paused simulation clock drifted {paused_drift:.3f} ms')
            def advance(target):
                current=elapsed()
                if target-current>1.5:
                    client.simContinueForTime((target-current-1.25)/1000)
                end=elapsed()
                if abs(end-target)>3.3 or not client.simIsPause():
                    raise RuntimeError(f'step timing: target {target:.3f}, reached {end:.3f} ms')
                return end
            advance(3)
            if not json.loads(rpc.call('falconFeatureRead',v)):
                advance(6)
            if not json.loads(rpc.call('falconFeatureRead',v)):
                raise RuntimeError('no version-zero sample after two bootstrap steps')
            def recorded_contacts():
                return [r for r in contact_journal(log,start_log) if r['vehicle']==v and r['object_name'] in objects]
            def submit(tag,previous,cutoff_ms,output,command,stage_ms):
                accepted=rpc.call('falconFeatureCommand',v,tag,previous,wall_clock()+1_000_000_000,*command)
                if not accepted:
                    raise RuntimeError(f'version check rejected stepped command {tag}')
                adoption_step=advance(cutoff_ms)
                packet=json.loads(rpc.call('falconFeatureRead',v))
                if not packet or packet['applied_id']!=tag:
                    adoption_step=advance(cutoff_ms+3)
                    packet=json.loads(rpc.call('falconFeatureRead',v))
                if not packet or packet['applied_id']!=tag:
                    raise RuntimeError(f'no matching adoption by simulated {adoption_step:.3f} ms for command {tag}')
                rows.append(dict(tag=tag,planned_ms=stage_ms,sample_physics_ms=stage_ms,raw_output=output,native_command=command,
                                 observed_adopted_by_physics_ms=adoption_step,adopted_wall_ns=packet['adopted_ns'],
                                 sampled_sim_ns=packet['sim_ns']))
            result['initial_actual']=from_kin(client.simGetGroundTruthKinematics(vehicle_name=v))
            first=elapsed()
            submit(1,0,first+6,None,focus['held_rates_throttle'],elapsed())
            submit(2,1,first+15,None,focus['common_rates_throttle'],elapsed())
            prev=2
            for target in range(60,2641,60):
                while event[0]<=target:
                    when,vector=event
                    actual=advance(when)
                    client.simSetWind(airsim.Vector3r(*vector))
                    winds.append(dict(planned_ms=when,physics_ms=actual,vector=vector))
                    event=next(stops,(float('inf'),None))
                tick=advance(target)
                telemetry=from_kin(client.simGetGroundTruthKinematics(vehicle_name=v))
                telemetry['reference_s']=(ref+tick)/1000
                track.append(dict(time_ms=tick,**telemetry))
                if target==2640 or recorded_contacts():
                    break
                try:
                    output=controller(telemetry,w)
                except RuntimeError:
                    sleep(.025)
                    if recorded_contacts():
                        break
                    raise
                command=physical_to_native(output,metric)
                submit(prev+1,prev,target+6,output,command,tick)
                rows[-1]['planned_ms']=target
                prev+=1
            receipt=json.loads(rpc.call('falconFeatureAudit',v))['events']
            sleep(.1)
            hits=recorded_contacts()
            center,basis=frame(case)
            crossed=any((basis@(np.array(row['position'])-center))[0]>.70 for row in track)
            expected=len(rows)
            ok=(len(receipt)==expected and all(r['adopted_ns'] for r in receipt) and len(winds)>=2
                and (bool(hits) or not any(winds[-1]['vector'])))
            result.update(timing_valid=ok,accepted=expected,adopted=sum(bool(r['adopted_ns']) for r in receipt),
                          track=track,contacts=hits,crossed=crossed,passed=ok and crossed and not hits,receipt=receipt)
    except Exception as e:
        result.update(timing_valid=False,error=repr(e))
    finally:
        client.simSetWind(airsim.Vector3r())
        client.simPause(False)
        result.update(commands=rows,wind=winds,track=track)
        write_json(folder/'report.json',result)
    return result


def diagnose(out,host,port,source,block):
    import airsim

    spec=read(source/'teacher_run_freeze.json')
    registry=read(BUNDLE/'dpu_model_registry.json')
    module=spec_from_file_location('release001_wire',BUNDLE/'windows/pool237_udp.py')
    codec=module_from_spec(module)
    module.loader.exec_module(codec)
    board=codec.Client(host,port,int(registry['wire_tag_hex'],16),timeout_ms=110)
    client=airsim.MultirotorClient(ip='192.168.77.1',port=41595,timeout_value=8)
    baseline=np.loadtxt(BUNDLE/'golden'/(next(r['id'] for r in registry['models'] if r['numeric_id']==5)+'.txt'))
    for row in baseline[[0,10,20,31]]:
        a=board.infer(5,row[:237])
        assert a['status']==0 and np.max(np.abs(np.array(a['U_raw_physical'])-row[237:241]))<=1e-4
    try:
        v=TARGET
        client.reset()
        client.simPause(True)
        before=client.getMultirotorState(vehicle_name=v).timestamp
        sleep(.1)
        drift=(client.getMultirotorState(vehicle_name=v).timestamp-before)/1e6
        client.simContinueForTime(.06)
        elapsed=(client.getMultirotorState(vehicle_name=v).timestamp-before)/1e6
        wind_response=[]
        for strength in (0.,4.):
            client.reset()
            client.simPause(True)
            k=airsim.KinematicsState()
            k.position=airsim.Vector3r(0.,0.,-3.)
            client.simSetKinematics(k,True,vehicle_name=v)
            client.simSetWind(airsim.Vector3r(0.,strength,0.))
            client.simContinueForTime(.12)
            wind_response.append(client.simGetGroundTruthKinematics(vehicle_name=v).linear_velocity.y_val)
        client.simSetWind(airsim.Vector3r())
        client.simPause(False)
        passed=abs(drift)<.2 and abs(elapsed-60)<=3.3 and wind_response[1]-wind_response[0]>.01
        write_json(out/'step_preflight.json',dict(passed=passed,paused_drift_ms=drift,step_actual_ms=elapsed,
                    zero_and_wind_vy_mps=wind_response,checks=spec['health']))
        if not passed:
            return
        def dnn(s,w):
            data=board.infer(5,encode(raw(s),w.window(s['reference_s'],include_body_rates=False)))
            if data['status']!=0:
                raise RuntimeError(f"model 5 rejected stepped input: status {data['status']}")
            return data['U_raw_physical']
        log=out/'Blocks_step/Saved/Logs/Blocks.log'
        comparisons={}
        for trial in spec['cases']:
            if block and block!=trial['block']:
                continue
            def run(arm,fun):
                f=out/f"{trial['block']}_{arm}"
                if f.exists():
                    return read(f/'report.json')
                report=stepped_flight(client,fun,spec['case'],trial['focus'],trial['wind'],f,log,read(CAL))
                print(trial['block'],arm,{k:report.get(k) for k in ('timing_valid','passed','adopted','error')},flush=True)
                return report
            ref=run('model5',dnn)
            if not ref['timing_valid'] or not ref.get('contacts'):
                comparisons[trial['block']]=dict(qualified=False,reason='matched setup did not reproduce valid model 5 contact')
                continue
            with subprocess.Popen([spec['teacher_python'],'-u','-m',__spec__.name,'worker',str(source/'teacher_layout.json')],
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
                                  env=dict(os.environ,PYTHONPATH=spec['teacher_site'])) as child:
                def teacher(s,_):
                    child.stdin.write(json.dumps(s)+'\n')
                    child.stdin.flush()
                    return json.loads(child.stdout.readline())['output']
                edit=run('teacher',teacher)
                child.stdin.close()
                child.wait(timeout=5)
            comparable=False
            delta={}
            if edit['timing_valid']:
                state=[x['initial_actual'] for x in (ref,edit)]
                delta={k:float(np.linalg.norm(np.array(state[0][k])-state[1][k])) for k in ('position','velocity','quaternion')}
                release=max(abs(a['sample_physics_ms']-b['sample_physics_ms']) for a,b in zip(ref['commands'],edit['commands']))
                adopt=max(abs(a['observed_adopted_by_physics_ms']-b['observed_adopted_by_physics_ms'])
                          for a,b in zip(ref['commands'],edit['commands']))
                wind=max(abs(a['physics_ms']-b['physics_ms']) for a,b in zip(ref['wind'],edit['wind']))
                comparable=(delta['position']<=.035 and delta['velocity']<=.18 and delta['quaternion']<=.045
                            and release<=3.3 and adopt<=3.3 and wind<=3.3)
                delta.update(release_ms=release,adopt_bound_ms=adopt,wind_ms=wind)
            comparisons[trial['block']]=dict(qualified=comparable,paired_diffs=delta,model5_contact=bool(ref.get('contacts')),
                teacher_contact=bool(edit['contacts']) if 'contacts' in edit else None,teacher_clear=edit.get('passed'),error=edit.get('error'))
        write_json(out/'teacher_step_comparison.json',comparisons)
    finally:
        board.close()


def freeze_step(out,teacher_py,teacher_site):
    plan=read(out/'duration_freeze.json')
    summary=read(out/'duration_summary.json')
    targets=[b for b in summary['qualified_F_hit'] if b['long_hit'] and b['short_hit']]
    assert targets
    cases=[]
    for target in targets[:2]:
        block=target['block']
        result=read(out/f'{block}_F/result.json')
        cmd=next(x for x in result['requests'] if x['vehicle']==TARGET and x['release_ms']==18400)
        prev=next(x for x in result['requests'] if x['tag']==cmd['sample_adopted_id'])
        track=read(out/f'{block}_F/tracks.json')[TARGET]
        from .gate_guard_audit import observed_rates
        rates=observed_rates(track,cmd['sample_server_ns'])
        cases.append(dict(block=block,focus={k:cmd[k] for k in ('position','quaternion','velocity')}
                    |dict(reference_ms=18400,held_rates_throttle=prev['command_rates_throttle'],
                          common_rates_throttle=cmd['command_rates_throttle'],angular_velocity=rates or [0.,0.,0.]),
                    wind=plan['cases'][block]['wind']))
    target=out/'teacher_run_freeze.json'
    if target.exists():
        raise FileExistsError(target)
    write_json(out/'teacher_layout.json',plan['case']['layouts'][1])
    write_json(target,dict(cases=cases,case=plan['case'],teacher_python=teacher_py,teacher_site=teacher_site,
               health='requires stopped sim clock, known 60 ms advance, verified wind times and adoption'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('offline','worker','freeze-step','step'))
    p.add_argument('out',type=Path)
    p.add_argument('--teacher-python')
    p.add_argument('--teacher-site')
    p.add_argument('--attempt',type=Path)
    p.add_argument('--block')
    a=p.parse_args()
    if a.action=='offline':
        offline(a.out)
    elif a.action=='worker':
        worker(a.out)
    elif a.action=='freeze-step':
        freeze_step(a.out,a.teacher_python,a.teacher_site)
    else:
        run_board(a.attempt or a.out,'192.168.77.2',5241,lambda path,h,p:diagnose(path,h,p,a.out,a.block),lambda _:None)
