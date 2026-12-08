"""Run two real closed-loop inputs through a shared whole or split DPU."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event
import subprocess

from environment import Gate
from gate_visualization import spawn_gate_sequences
from .fullroute_plan import reference, write_json
from .run_central_admission import remote
from .run_exit_period import aligned_state, difference
from .run_fullroute import read
from .run_single_dnn_actions import collect, geometry
from .run_single_period_contrast import digest, STATE_LIMITS
from .run_switchback import SOURCE, LANE

NAMES=('Drone1','Drone2')
GOLD='/home/root/board_package_requant18_release001/golden/main18_plain_mlp_h4_w1024_seed0.txt'
ORDER=(('whole','defer','split'),('defer','split','whole'),('split','whole','defer'),('split','defer','whole'))


def freeze(out):
    old=read(SOURCE)
    slots=[r['release_ms'] for r in old['model_tables']['5']]
    runs=[dict(name=f'{i+1:02d}_{arm}',block=i+1,policy=arm,offset_us=(-700 if i<2 else 800))
          for i,order in enumerate(ORDER) for arm in order]
    runs.insert(0,dict(name='pilot_split',block=0,policy='split',offset_us=800))
    target=out/'duel_freeze.json'
    if target.exists():
        raise FileExistsError(target)
    write_json(target,dict(route=old['routes'][LANE],geometry=old['geometry'],release_ms=slots,
        marker=slots.index(3760),trials=runs,budget_us=82000,minimum_gain_ms=5.,
        source_sha256=digest(SOURCE),label='actual control arrivals with an experimental phase offset'))


def trial(args,out,plan,row):
    import airsim

    route=plan['route']
    cfg=dict(release_ms=plan['release_ms'],probe=plan['marker'],layout=route['layout'],
             policy=row['policy'],offset_us=row['offset_us'],budget_us=plan['budget_us'],goldens=GOLD)
    if plan.get('audit_segment_timing'):
        cfg['audit_segment_timing']=True
    out.mkdir()
    write_json(out/'config.json',cfg)
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    gate=Gate(1,route['gate_center'],route['gate_orientation'])
    offsets={'Drone1':[0,-66,0],'Drone2':[0,-54,0]}
    with (out/'board.log').open('w',encoding='utf-8') as log, subprocess.Popen(
            remote(args,args.remote_dir+'/fixed.json'), stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=log,encoding='utf-8') as board:
        try:
            board.stdin.reconfigure(newline='\n')
            if not any(line.strip()=='{"ready":true}' for line in board.stdout):
                raise RuntimeError('board ended before readiness')
            client.reset()
            client.simPause(False)
            client.simSetWind(airsim.Vector3r(0,0,0))
            for name in NAMES:
                client.enableApiControl(True,vehicle_name=name)
                if not client.armDisarm(True,vehicle_name=name):
                    raise RuntimeError('arming rejected '+name)
            for f in [client.takeoffAsync(timeout_sec=6,vehicle_name=v) for v in NAMES]:
                f.join()
            gates=plan['geometry']
            with spawn_gate_sequences(client,{v:[gate] for v in NAMES},width=gates['width_m'],
                    height=gates['height_m'],thickness=gates['bar_m'],object_prefix='DpuDuel_',
                    vehicle_world_offsets=offsets):
                client.simPause(True)
                for i,name in enumerate(NAMES):
                    initial=airsim.KinematicsState()
                    pos=list(reference(route['layout'],0))
                    vel=list(reference(route['layout'],0,1))
                    dy,dvy=row.get('initial',[(0.,0.)]*2)[i]
                    pos[1]+=dy
                    vel[1]+=dvy
                    initial.position=airsim.Vector3r(*pos)
                    initial.linear_velocity=airsim.Vector3r(*vel)
                    client.simSetKinematics(initial,True,vehicle_name=name)
                    client.client.call('falconFeatureAuditBegin',name)
                if cfg.get('audit_segment_timing'):
                    host=[]
                    for _ in range(2):
                        stamp=client.client.call('falconTraceClock')
                        state=client.getMultirotorState(vehicle_name=NAMES[0])
                        close=client.client.call('falconTraceClock')
                        host.append(dict(host_ns=stamp,host_end_ns=close,sim_ns=state.timestamp))
                    write_json(out/'paused_clock.json',host)
                stop=Event()
                with ThreadPoolExecutor(max_workers=2) as pool:
                    traces=[pool.submit(collect,stop,args.sim_host,args.port,v,True) for v in NAMES]
                    try:
                        client.simPause(False)
                        stdout,_=board.communicate('GO DUEL '+json.dumps(cfg)+'\n',timeout=14)
                    except subprocess.TimeoutExpired:
                        board.kill()
                        stdout,_=board.communicate()
                    finally:
                        stop.set()
                        client.simPause(True)
                (out/'board.stdout').write_text(stdout,encoding='utf-8')
                data={v:trace.result() for v,trace in zip(NAMES,traces)}
                write_json(out/'tracks.json',data)
                audits={v:json.loads(client.client.call('falconFeatureAudit',v)) for v in NAMES}
                write_json(out/'adoption_audit.json',audits)
                if board.returncode or not stdout.strip():
                    raise RuntimeError('board duel exited after GO: '+str(board.returncode))
                write_json(out/'result.json',json.loads(stdout.splitlines()[-1]))
        finally:
            if board.poll() is None:
                board.kill()


def outcome(folder,plan):
    if not (folder/'result.json').exists():
        return read(folder/'failure.json')
    raw=read(folder/'result.json')
    tracks=read(folder/'tracks.json')
    audits=read(folder/'adoption_audit.json')
    route=plan['route']
    gate=Gate(1,route['gate_center'],route['gate_orientation'])
    origin=raw['server_origin_ns']
    width=(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])/1e6
    lookup={v:{e['id']:e for e in audits[v]['events']} for v in NAMES}
    adoption={}
    for r in raw['requests']:
        if 'tag' not in r:
            continue
        e=lookup[r['vehicle']].get(r['tag'],{})
        t=e.get('adopted_ns')
        valid=t and e.get('accepted') and e['previous']==r['sample_adopted_id'] and (
            e['expires_ns']==origin+r['cutoff_ns'] and e['received_ns']<=e['taken_ns']<=t)
        adoption[r['tag']]=dict(row=r,server=e,upper_ms=(t-origin)/1e6 if valid else None,
            on_time=bool(valid and t-origin<=r['cutoff_ns']),receipt=r.get('receipt_ns'))
    pair=raw['duel'].get('requests',[]) if raw['duel'] else []
    picked=[adoption.get(r['tag']) for r in pair]
    donor,urgent=(picked if len(picked)==2 else (None,None))
    when=plan['release_ms'][plan['marker']]*1_000_000
    data={v:geometry(tracks[v],gate,route['gate_yaw'],plan['geometry']['width_m'],route['layout'],[])
          for v in NAMES}
    before=[aligned_state(tracks[v],origin+when-45_000_000,origin+when-2_000_000,55_000_000) for v in NAMES]
    # Every scheme gets credit only for the real ready order; arrivals are not inferred from release.
    observed=None
    arrived_where=None
    if donor and urgent and donor['row']['ready_ns'] is not None and urgent['row']['ready_ns'] is not None:
        a,b=donor['row']['ready_ns'],urgent['row']['ready_ns']
        observed='short_first' if b<=a else 'within_prefix_scale' if b-a<=600_000 else (
            'within_whole_scale' if b-a<=1_320_000 else 'outside_overlap')
        j=donor['row']
        if 'dpu_start_ns' in j:
            under=j.get('segments',{})
            arrived_where=('before_donor_dispatch' if b<=j['dpu_start_ns'] else
                           'during_prefix' if under and b<=under['prefix_end_ns'] else
                           'at_boundary_wait' if under and b<=under['suffix_start_ns'] else
                           'during_donor_run' if b<=j['dpu_done_ns'] else 'after_donor_done')
    return dict(golden_pass=raw['golden_pass'],clock_consistent=raw['clock_consistent'],clock_width_ms=width,
        duel=raw['duel'],pre_state=before,adopted_probe=dict(donor=donor,urgent=urgent),ready_order=observed,
        live_arrival=arrived_where,
        margins_cm={v:100*d['gate_body_margin_m'] if d['gate_body_margin_m'] is not None else None for v,d in data.items()},
        contacts={v:d['contacts'] for v,d in data.items()},planned=2*len(plan['release_ms']),recorded=len(raw['requests']),
        onboard_ontime=sum(r['on_time'] for r in adoption.values()),
        ps_receipt_ontime=sum(r['receipt'] is not None and r['receipt']<=r['row']['cutoff_ns']
                              for r in adoption.values()),api_ms=raw['dpu_api_ns']/1e6)


def rescore(out):
    plan=read(out/'duel_freeze.json')
    results={}
    for row in plan['trials']:
        folder=out/'duel'/row['name']
        if (folder/'result.json').exists() or (folder/'failure.json').exists():
            results[row['name']]=outcome(folder,plan)
    comparisons=[]
    for i in range(1,5):
        for against in ('whole','defer'):
            b,s=results.get(f'{i:02d}_{against}'),results.get(f'{i:02d}_split')
            if not (b and s):
                continue
            if 'pre_state' not in b or 'pre_state' not in s:
                comparisons.append(dict(block=i,baseline=against,eligible=False,why='infrastructure_failure'))
                continue
            d=[difference(a,c) if a and c else None for a,c in zip(b['pre_state'],s['pre_state'])]
            k,j=(r['adopted_probe']['urgent'] for r in (b,s))
            cap=[r['adopted_probe']['donor'] for r in (b,s)]
            timing=all(r['clock_consistent'] and r['golden_pass']==32 for r in (b,s))
            def delta(x,y):
                return x['upper_ms']-y['upper_ms'] if x and y and None not in (x['upper_ms'],y['upper_ms']) else None
            val=delta(k,j)
            errs=b['clock_width_ms']+s['clock_width_ms']
            margins={v:s['margins_cm'][v]-b['margins_cm'][v] if
                     s['margins_cm'][v] is not None and b['margins_cm'][v] is not None else None for v in NAMES}
            encounter=all(r['ready_order'] in ('within_prefix_scale','within_whole_scale') for r in (b,s))
            eligible=timing and encounter and all(a and all(x<=lim for x,lim in zip(a,STATE_LIMITS)) for a in d)
            safe=bool(cap[1] and cap[1]['on_time']) and all(v is not None and v>=-1.30 for v in margins.values()) and all(
                v is not None and v>0 for v in s['margins_cm'].values()) and not any(s['contacts'].values())
            gain=bool(j and j['on_time'] and k and (not k['on_time'] or
                      (val is not None and val-errs>plan['minimum_gain_ms'])))
            comparisons.append(dict(block=i,baseline=against,matched=d,encounter=encounter,eligible=bool(eligible),
                urgent_advance_ms=val,clock_uncertainty_sum_ms=errs,donor_delay_ms=delta(cap[1],cap[0]),
                margin_delta_cm=margins,pass_gate=eligible and safe and gain))
    write_json(out/'duel_summary.json',dict(planned=12,results=results,comparisons=comparisons))


def run(out,args):
    plan=read(out/'duel_freeze.json')
    assert plan['source_sha256']==digest(SOURCE)
    args.joint18=True
    (out/'duel').mkdir(exist_ok=True)
    for row in plan['trials']:
        folder=out/'duel'/row['name']
        if folder.exists():
            if not (folder/'result.json').exists() and not (folder/'failure.json').exists():
                write_json(folder/'failure.json',dict(error='interrupted first attempt'))
            continue
        try:
            trial(args,folder,plan,row)
        except Exception as e:
            write_json(folder/'failure.json',dict(error=repr(e)))
        rescore(out)
        result=read(out/'duel_summary.json')['results'][row['name']]
        print(row['name'],{k:result.get(k) for k in ('error','ready_order','onboard_ontime','ps_receipt_ontime','margins_cm')},flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','run','rescore'))
    p.add_argument('out',type=Path)
    p.add_argument('--binary')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    a=p.parse_args()
    if a.mode=='run':
        run(a.out,a)
    else:
        (freeze if a.mode=='freeze' else rescore)(a.out)
