"""Single-aircraft DPU trials, with separate physical-step and realtime entries."""
import argparse
import json
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter_ns, sleep
from types import SimpleNamespace

import numpy as np

from .complement_plan import OUT, VEHICLE
from .pilot_runtime import read, sha, write
from ..airsim_command_timing.collision_study import contact_journal
from ..airsim_command_timing.base19_trials import configure
from ..airsim_command_timing.control_boundary_plan import CAL, STEP, step_index
from ..airsim_command_timing.frozen_schedule import windows_memory
from ..airsim_command_timing.fullroute_plan import gates, reference
from ..airsim_command_timing.gate_duration_teacher import from_kin, native_window, physical_to_native, raw
from ..airsim_command_timing.gate_risk_trials import fly_row
from ..airsim_command_timing.gust45_continue import atomic, registered_run, stamp
from ..fast_convex_preprocess import encode

HOST='192.168.77.1'
HOP=['ssh','-T','-b','192.168.125.1','-o','BatchMode=yes','-o','ConnectTimeout=5',
     '-o','ServerAliveInterval=10','vitis-vm']


def start_stream(out, binary):
    remote=binary.rsplit('/',1)[0]
    return subprocess.Popen(HOP+[f"ssh -T -o BatchMode=yes axu3egb 'exec {binary} --complement-stream {remote}/warmups'"],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(out/'stream_stderr.log').open('a',encoding='utf-8'),
        text=True,encoding='utf-8')


def request(board, id_, m, x):
    start=perf_counter_ns()
    board.stdin.write(json.dumps(dict(id=id_,model=m,raw=x),separators=(',',':'))+'\n')
    board.stdin.flush()
    line=board.stdout.readline()
    if not line: raise RuntimeError('board stream closed')
    r=json.loads(line)
    if (r['id'],r['model'],r['status'])!=(id_,m,0):
        raise RuntimeError(f'bad board response {r}')
    r['transport_wall_us']=(perf_counter_ns()-start)/1000
    return r


def check_stream(out,board,runtime):
    p=out/'stream_identity.json'
    first=json.loads(board.stdout.readline())
    assert first['ready'] and first['identity']['wire_tag_hex']=='c94debe234b53a47'
    models={x['id']:x['model'] for x in first['identity']['models']}
    records=[]
    for n,m in enumerate((19,28,30,26,28)*12,1):
        x=np.loadtxt(runtime/'golden'/f'{models[m]}.txt')[0]
        result=request(board,n,m,x[:237].tolist())
        result['error']=float(np.max(abs(np.array(result['output'])-x[237:241])))
        assert result['error']<2e-6
        records.append(result)
    if not p.exists():
        write(p,dict(first=first,alternation=records))


def switch_check(out):
    work=out/'switchcheck'
    work.mkdir()
    runtime=out/'runtime'
    board=start_stream(work,(runtime/'board_binary.txt').read_text().strip())
    trials=[]
    try:
        check_stream(work,board,runtime)
        catalog={m:np.loadtxt(runtime/'golden'/f'train_{m}.txt')[0] for m in (19,26,28,30)}
        sequence=1000
        for m in catalog:
            vector=catalog[m]
            other=28 if m!=28 else 30
            dry=[]
            for i in range(16):
                probes={}
                for label in (('same','switch') if i%2==0 else ('switch','same')):
                    start=m if label=='same' else other
                    request(board,sequence,start,catalog[start][:237].tolist())
                    sequence+=1
                    measures=request(board,sequence,m,vector[:237].tolist())
                    assert np.max(abs(np.array(measures['output'])-vector[237:241]))<2e-6
                    sequence+=1
                    probes[label]=dict(measures,previous=start)
                dry.append(dict(probes,model=m,repetition=i))
            write(work/f'model{m}.json',dry)
            trials.append(dict(model=m,n=len(dry),
                api_median_delta_us=median(r['switch']['api_us']-r['same']['api_us'] for r in dry),
                service_median_delta_us=median((r['switch']['ps_end_us']-r['switch']['ps_start_us'])-
                    (r['same']['ps_end_us']-r['same']['ps_start_us']) for r in dry),
                wall_median_delta_us=median(r['switch']['transport_wall_us']-r['same']['transport_wall_us'] for r in dry)))
        write(work/'paired_median.json',trials)
        print('Matched switch and same model:',trials,flush=True)
    finally:
        board.stdin.close()
        try:board.wait(timeout=10)
        except subprocess.TimeoutExpired:board.terminate()


def actual_bars(client,frame):
    bars=[]
    for bar in frame.objects:
        p=client.simGetObjectPose(bar.name)
        scale=client.simGetObjectScale(bar.name)
        q=[getattr(p.orientation,k+'_val') for k in 'wxyz']
        assert np.linalg.norm(p.position.to_numpy_array()-bar.position)<.002
        bars.append(dict(name=bar.name,position=p.position.to_numpy_array().tolist(),
                         actor_scale=scale.to_numpy_array().tolist(),orientation=q))
    return bars


def calibrate(client, work, log):
    import airsim
    from environment import Gate
    from gate_visualization import spawn_gate_sequences
    result={}
    for name,y in (('center',0.),('right',.885),('left',-.885)):
        client.reset()
        client.simPause(False)
        client.enableApiControl(True,vehicle_name=VEHICLE)
        client.armDisarm(True,vehicle_name=VEHICLE)
        client.takeoffAsync(timeout_sec=6,vehicle_name=VEHICLE).join()
        begin=log.stat().st_size
        gate=Gate(1,[.95,0.,-3.],[1.,0.,0.,0.])
        with spawn_gate_sequences(client,{VEHICLE:[gate]},width=1.770,height=2.5,thickness=.150,
                                  object_prefix='Cal_',vehicle_world_offsets={VEHICLE:[0.,0.,0.]}) as frame:
            bars=actual_bars(client,frame)
            q=airsim.Quaternionr(0.,0.,0.,1.)
            client.simSetVehiclePose(airsim.Pose(airsim.Vector3r(0.,y,-3.),q),True,vehicle_name=VEHICLE)
            for x in np.linspace(0.,1.6,41):
                client.simSetVehiclePose(airsim.Pose(airsim.Vector3r(float(x),y,-3.),q),False,vehicle_name=VEHICLE)
                sleep(.025)
            client.simPause(True)
            sleep(.075)
            contacts=[e for e in contact_journal(log,begin) if e['vehicle']==VEHICLE]
            result[name]=dict(bars=bars,contacts=contacts,collision_api=client.simGetCollisionInfo(
                vehicle_name=VEHICLE).has_collided)
    result['verified']=not result['center']['collision_api'] and all(
        any(e['object_name'].endswith('_'+side) for e in result[side]['contacts']) for side in ('left','right'))
    write(work/'collision_calibration.json',result)
    print('collision calibration',result['verified'],flush=True)


def step_trial(folder, spec, nonce, board, client, logfile, approximate=False):
    import airsim
    from gate_visualization import spawn_gate_sequences
    folder.mkdir()
    clock=lambda:client.getMultirotorState(vehicle_name=VEHICLE).timestamp
    rpc=client.client
    wall=lambda:rpc.call('falconTraceClock')
    layout=spec['case']['layouts'][0]
    c=spec['case']; fitted=native_window(layout)
    cal=read(CAL)
    data=dict(nonce=nonce,spec=spec,commands=[],track=[],wind=[],contacts=[],qualified_grid=False)
    track=data['track']; commands=data['commands']; watches=data['wind']
    offset=logfile.stat().st_size
    t0=perf_counter_ns()
    try:
        client.reset()
        client.simPause(False)
        client.simSetWind(airsim.Vector3r())
        client.enableApiControl(True,vehicle_name=VEHICLE)
        assert client.armDisarm(True,vehicle_name=VEHICLE)
        client.takeoffAsync(timeout_sec=6,vehicle_name=VEHICLE).join()
        client.simPause(True)
        k=airsim.KinematicsState()
        pos=reference(layout,0.); vel=reference(layout,0.,1)
        dy,dvy=c['initial_offsets'][0]; pos[1]+=dy; vel[1]+=dvy
        k.position=airsim.Vector3r(*pos); k.linear_velocity=airsim.Vector3r(*vel)
        client.simSetKinematics(k,True,vehicle_name=VEHICLE)
        with spawn_gate_sequences(client,{VEHICLE:list(gates(c,0))},width=c['width_m'],
                height=c['height_m'],thickness=c['bar_m'],object_prefix='FullRoute_',
                vehicle_world_offsets={VEHICLE:c['offsets'][0]},gate_widths=c['gate_widths']) as frame:
            data['bars']=actual_bars(client,frame)
            begin=clock()
            data['physics_begin_ns']=begin
            assert rpc.call('falconFeatureInitialize',VEHICLE,json.dumps(layout),wall(),0.)
            rpc.call('falconFeatureAuditBegin',VEHICLE)
            jobs={step_index(t,0):(t,m) for t,m in spec['jobs']}
            wind={step_index(t,0):(t,v) for t,v in spec['wind'] if t<=spec['end']}
            end=step_index(spec['end'],0)

            def advance(tick):
                want=begin+tick*STEP
                now=clock()
                for _ in range(12):
                    if want-now<STEP//2:
                        break
                    client.simContinueForTime(max(.0001,(want-now-1_600_000)/1e9))
                    now=clock()
                slack=STEP+STEP//6 if approximate else STEP//6
                if abs(now-want)>slack or not client.simIsPause():
                    raise RuntimeError(f'physical grid at {tick}, observed {now-begin} ns, expected {tick*STEP}')
                return now

            def physical_state(now):
                s=client.simGetGroundTruthKinematics(vehicle_name=VEHICLE)
                return dict(from_kin(s),angular_velocity=s.angular_velocity.to_numpy_array().tolist(),
                            sim_ns=now,host_ns=now,ms=(now-begin)/1e6,frame=round((now-begin)/STEP))

            def packet():
                return json.loads(rpc.call('falconFeatureRead',VEHICLE))

            previous=0
            # The same seed and reset path are used before every branch.
            for tick in sorted(set(range(3,end,8))|set(jobs)|set(wind)|{end}):
                now=advance(tick)
                s=physical_state(now)
                if not track or now>track[-1]['sim_ns']:
                    track.append(s)
                if tick in wind:
                    planned,v=wind[tick]
                    client.simSetWind(airsim.Vector3r(*v))
                    watches.append(dict(planned_ms=planned,physical_ms=s['ms'],value=v))
                if client.simGetCollisionInfo(vehicle_name=VEHICLE).has_collided:
                    break
                if tick not in jobs:
                    continue
                planned,m=jobs[tick]
                seen=packet()
                if not seen or seen['applied_id']!=previous:
                    raise RuntimeError(f'state version at {planned}: {None if not seen else seen["applied_id"]} != {previous}')
                x=encode(raw(s),fitted.window(s['ms']/1000,include_body_rates=False)).tolist()
                tag=previous+1
                row=dict(tag=tag,previous=previous,release_ms=planned,frame=tick,model=m,
                         raw237=x,state=s,packet_sample_ns=seen['sample_ns'],packet_sim_ns=seen['sim_ns'])
                commands.append(row)
                y=request(board,tag,m,x)
                u=physical_to_native(y['output'],cal)
                row.update(y,command=u)
                # Apply after a common physical delay, keeping malloc/SSH and
                # DPU wall time out of the simulated closed-loop comparison.
                deliver=s['frame']+2
                advance(deliver)
                if not rpc.call('falconFeatureCommand',VEHICLE,tag,previous,wall()+1_000_000_000,*u):
                    raise RuntimeError(f'version check rejected {tag}')
                row['queued_before_ns']=clock()
                advance(deliver+1)
                got=packet()
                if not got or got['applied_id']!=tag:
                    advance(deliver+2); got=packet()
                if not got or got['applied_id']!=tag:
                    raise RuntimeError(f'missing control adoption {tag}')
                row.update(adopted_sim_ns=got['sim_ns'],adopted_wall_ns=got['adopted_ns'],
                           adoption_steps=round((got['sim_ns']-now)/STEP))
                previous=tag
            data['journal']=json.loads(rpc.call('falconFeatureAudit',VEHICLE))
            data['collision_api']=client.simGetCollisionInfo(vehicle_name=VEHICLE).has_collided
            data['qualified_grid']=not approximate and all(x.get('adoption_steps')==3 for x in commands)
    except Exception as e:
        data['error']=repr(e)
    finally:
        sleep(.04)
        data['contacts']=[e for e in contact_journal(logfile,offset) if e['vehicle']==VEHICLE]
        data['elapsed_wall_s']=(perf_counter_ns()-t0)*1e-9
        write(folder/'step.json',data)
        try:
            client.simSetWind(airsim.Vector3r()); client.simPause(True)
        except Exception:
            pass
    return data


def realtime_short(row):
    # The accepted continuous executor requires a 16 s route plus a 540 ms
    # tail. Extend only the common table beyond the measured short window.
    finish=max(16000,row['end'])
    c=dict(row['case'],duration_ms=finish+540,route_finish_ms=finish)
    phase=c['initial_phase_ms'][0]
    planned=dict(row['jobs'])
    planned.update({t:row['background'] for t in range(phase,c['duration_ms'],106) if t>max(planned)})
    items=sorted(planned.items())
    release=[t for t,_ in items]
    jobs=[dict(vehicle=VEHICLE,priority=0,release_ms=t,original_release_ms=t,
        period_ms=release[i+1]-t if i+1<len(release) else 106,model=m,optional=False,
        recovery_role='base',study_role='inserted' if (t-phase)%106 else 'base',serving_gates=[3],
        segment=1 if row['begin']<=t<row['stop'] else 0) for i,(t,m) in enumerate(items)]
    c=configure(c,jobs,65)
    c.update(fleet48_mode='fixed',fleet48_dispatch='D',api_budget_us=c['duration_ms']*1000)
    c['recovery'].update(hetero_grid=True,half_width_m=.81-c['body_plus_margin_m'])
    return dict(row,case=c,jobs=jobs)


def campaign(out,stage,log,port,limit=None,attempt='',approximate=False,fallback=False,only=None):
    import airsim
    f=out/'freeze'/f'{stage}.json'
    assert sha(f)==f.with_suffix('.sha256').read_text().strip()
    rows=read(f)
    if only:
        if not attempt:raise ValueError('single-row recovery requires a separate attempt suffix')
        rows=[r for r in rows if r['id']==only]
        if len(rows)!=1:raise ValueError(f'unknown frozen row {only}')
    work=out/(stage+attempt)
    work.mkdir(exist_ok=True)
    runtime=out/'runtime'; binary=(runtime/'board_binary.txt').read_text().strip()
    profile=read(runtime/'profile.json')
    short=stage in ('tech','screen','holdout','timing')
    step=short and not fallback
    if short and fallback:
        rows=[realtime_short(x) for x in rows]
    sim_host='127.0.0.1' if step else HOST
    client=airsim.MultirotorClient(ip=sim_host,port=port,timeout_value=8)
    assert client.ping() and client.listVehicles()==[VEHICLE]
    count=0
    args=SimpleNamespace(sim_host=sim_host,port=port,board='axu3egb',binary=binary,
        jump='vitis-vm',jump_options=('-b','192.168.125.1'),joint18=True,
        remote_dir=binary.rsplit('/',1)[0],log=log,stage='six-gate-risk',vitis_bridge=False)
    board=start_stream(work,binary) if step else None
    try:
        if step:check_stream(work,board,runtime)
        if stage=='rttech' and not (work/'collision_calibration.json').exists():
            calibrate(client,work,log)
        for row in rows:
            if (out/'runtime/pause_before_next_launch.txt').exists():
                raise RuntimeError('operator pause before next registration')
            marker=work/'positions'/f"{row['id']}.json"
            if marker.exists():
                saved=read(marker)
                if saved['state']=='started':
                    saved.update(state='interrupted',resumed_utc=stamp(),reason='preserved incomplete first attempt')
                    atomic(marker,saved)
                continue
            if (work/row['id']).exists():continue
            if min(windows_memory())<6*2**30:
                raise RuntimeError('below the 6 GiB memory floor before registration')
            if step:
                def run(nonce):
                    r=step_trial(work/row['id'],row,nonce,board,client,log,approximate)
                    return dict(finished=not r.get('error'), timing=r['qualified_grid'],error=r.get('error'))
                result=registered_run(work,row,run)
                print(row['id'],result,flush=True)
            else:
                result=fly_row(work,args,client,profile,row)
                print(row['id'],{k:result.get(k) for k in ('finished','timing','contact','error')},flush=True)
                journal=work/row['id']/'board.log'
                if result.get('error') and journal.exists() and 'CENTRAL_ADMISSION:' in journal.read_text(
                        encoding='utf-8',errors='replace'):
                    raise RuntimeError(f'{row["id"]} board rejected the experiment config; first attempt retained')
            count+=1
            if count==limit: break
    finally:
        if board is not None:
            board.stdin.close()
            try: board.wait(timeout=12)
            except subprocess.TimeoutExpired: board.terminate()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage')
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--port',type=int,required=True)
    p.add_argument('--log',type=Path,required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--attempt',default='')
    p.add_argument('--approximate',action='store_true')
    p.add_argument('--fallback',action='store_true')
    p.add_argument('--only')
    a=p.parse_args()
    if a.stage=='switchcheck':
        switch_check(a.out)
    else:
        campaign(a.out,a.stage,a.log,a.port,a.limit,a.attempt,a.approximate,a.fallback,a.only)
