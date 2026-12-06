"""Compare identical 180 ms calendars with one additional live inference."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shlex
from statistics import median
import subprocess

from environment import Gate
from gate_route import segment_gate_crossing
from .fullroute_plan import SPEED, reference, write_json
from .run_exit_period import aligned_state, difference
from .run_fullroute import read
from .run_single_dnn_actions import trial
from .run_single_period_contrast import MS, STATE_LIMITS, crossing, digest, early_command


INSERT = 3690
OBSERVE = 3660
GRID = tuple(range(INSERT,4201,10))
ORDER = (('baseline','insert'),('insert','baseline'),('baseline','insert'))


def freeze(source,out):
    assert digest(source/'protocol.json')==read(source/'sha256.json')['protocol.json']
    old=read(source/'protocol.json')
    baseline=list(range(0,5401,180))
    assert old['long']==baseline and old['model']==5 and old['wind_mps']==[0,0,0]
    table=dict(baseline=baseline,insert=sorted([*baseline,INSERT]),model=5)
    plan=dict(route=old['routes']['bend_1500'],geometry=old['geometry'],calendar=table,
              order=ORDER,observe_ms=OBSERVE,grid_ms=GRID,peak_stop_steps=3,state_limits=STATE_LIMITS,
              source_protocol_sha256=digest(source/'protocol.json'))
    folder=out/'freeze'
    folder.mkdir()
    write_json(folder/'protocol.json',plan)
    write_json(folder/'sha256.json',{'protocol.json':digest(folder/'protocol.json')})


def board_calendars(args,flag='--single-insert-calendars'):
    board=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',args.board,
           shlex.join([args.binary,flag])]
    command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',args.jump,shlex.join(board)] if args.jump else board
    return json.loads(subprocess.check_output(command,text=True,timeout=18))


def pre_state(track,origin):
    return aligned_state(track,origin+OBSERVE*MS,origin+INSERT*MS,50*MS)


def lateral_cm(pos,layout):
    return abs(100*(pos[1]-reference(layout,pos[0]/SPEED)[1]))


def trajectory(track,origin,layout,start,grid=GRID):
    states=[aligned_state(track,origin+t*MS,float('inf'),50*MS) for t in grid]
    values=[float(lateral_cm(s['position'],layout)) if s else None for s in states]
    initial=lateral_cm(start['position'],layout) if start else None
    if None in values:
        return dict(grid_cm=values,initial_cm=initial,peak_cm=None,growth_cm=None,stop_ms=None,
                    missing_points=values.count(None))
    stop=next((grid[i] for i in range(len(values)-3)
               if all(values[j]>=values[j+1] for j in range(i,i+3))),None)
    peak=max(values)
    return dict(grid_cm=values,initial_cm=initial,peak_cm=peak,peak_ms=grid[values.index(peak)],
                growth_cm=float(peak-initial) if initial is not None else None,stop_ms=stop,missing_points=0,
                max_bracket_ms=max(s['bracket_ms'] for s in states))


def score(raw,plan,arm):
    route=plan['route']
    expected=plan['calendar'][arm]
    rows=raw['requests']
    releases=[r['release_ns']//MS for r in rows]
    origin=raw['server_origin_ns']
    track=raw['trace']
    width=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
    gate=Gate(1,route['gate_center'],route['gate_orientation'])
    gate_time=crossing(track,gate,origin)
    hit=next((point for a,b in zip(track,track[1:])
              if (point:=segment_gate_crossing(a['position'],b['position'],gate))),None)
    geom=plan['geometry']
    margins=None if hit is None else [
        100*((geom[dim]-geom['bar_m'])/2-geom['body_m']-abs(offset))
        for dim,offset in [('width_m',hit.lateral_offset),('height_m',hit.vertical_offset)]]
    start=pre_state(track,origin)
    before=aligned_state(track,origin+3600*MS,origin+INSERT*MS,50*MS)
    motion=trajectory(track,origin,route['layout'],start)
    if before and start:
        motion['pre_growth_cm']=float(motion['initial_cm']-lateral_cm(before['position'],route['layout']))
    # Latest command must be known to precede the common observation, with no
    # later adoption whose clock range could include the observation.
    prior=None
    for r in rows:
        bound=r.get('adoption_upper_ns')
        if bound is not None and bound-width<=OBSERVE*MS:
            prior=r if bound<=OBSERVE*MS else None
    version=([prior['vehicle'],prior['release_ns']//MS,prior['model'],prior['tag']] if prior else None)
    first=early_command(rows,gate_time,width,INSERT,0) if arm=='insert' else None
    picked=next((r for r in rows if r['release_ns']==INSERT*MS),None)
    if picked:
        first['timings_ms']={field[:-3]+'_ms':picked[field]/MS for field in
            ('actual_release_ns','ready_ns','dpu_start_ns','dpu_done_ns','command_send_ns',
             'adoption_upper_ns','receipt_ns','cutoff_ns') if field in picked}
        if 'sample_server_ns' in picked:
            first['timings_ms']['sample_ms']=(picked['sample_server_ns']-origin)/MS
        first['sample_version']=picked.get('sample_adopted_id')
        first['sample_after_release']=('sample_server_ns' in picked and
            picked['sample_server_ns']-origin-width>=INSERT*MS)
        first['dpu_api_us']=picked.get('dpu_run_us')
    common=next((r for r in rows if r['release_ns']==3780*MS),None)
    failed=Counter(r['status'] for r in rows if r['status']!='adopted')
    return dict(planned=len(expected),attempted=len(rows),release_table_ok=(
                    raw.get('planned_releases_ms')==expected and releases==expected[:len(rows)] and
                    all(r['model']==5 and r['vehicle']=='Drone1' and r['tag']==i+1 for i,r in enumerate(rows))),
                release_actual_ns=[r.get('actual_release_ns') for r in rows],
                clock_ok=raw['clock_consistent'],adopted=sum(r['status']=='adopted' for r in rows),
                failed=failed,pre_state=start,pre_version=version,motion=motion,insert=first,
                common_3780=common,dpu_us=sum(r.get('dpu_run_us',0) for r in rows),
                clearance_cm=min(margins) if margins else None,gate_axis_margins_cm=margins,
                gate_times_ms=None if gate_time is None else {k[:-3]+'_ms':v/MS for k,v in gate_time.items()},
                contacts=raw['metrics']['contacts'])


def compare(runs):
    pairs=[]
    for i in range(1,4):
        old,new=(runs[f'{i:02}_{arm}'] for arm in ('baseline','insert'))
        reasons=[]
        if any('failure' in r for r in (old,new)):
            pairs.append(dict(pair=i,reasons=['technical_or_missing_run'],eligible=False))
            continue
        x,y=old['pre_state'],new['pre_state']
        delta=difference(x,y) if x and y else None
        if delta is None:
            reasons.append('pre_state_missing_or_crosses_insert')
        elif any(x>limit for x,limit in zip(delta,STATE_LIMITS)):
            reasons.append('pre_state_mismatch')
        if old['pre_version']!=['Drone1',3600,5,21] or new['pre_version']!=old['pre_version']:
            reasons.append('prior_common_command_unconfirmed')
        if not all(r['release_table_ok'] and r['clock_ok'] and r['adopted']==r['planned'] and
                   r['common_3780'] and r['common_3780']['status']=='adopted' for r in (old,new)):
            reasons.append('calendar_or_timing')
        sent=new['insert']
        if sent.get('status')!='adopted' or 'delta' not in sent or not sent.get('sample_after_release'):
            reasons.append('insert_adoption_or_sample_unconfirmed')
        if sent.get('gate_relation')!='before':
            reasons.append('insert_before_gate_unconfirmed')
        g0,g1=(r['motion']['growth_cm'] for r in (old,new))
        m0,m1=(r['clearance_cm'] for r in (old,new))
        if None in (g0,g1):
            reasons.append('trajectory_missing')
        if None in (m0,m1) or old['contacts'] or new['contacts']:
            reasons.append('missing_gate_or_contact')
        pairs.append(dict(pair=i,reasons=reasons,eligible=not reasons,pre_state_delta=delta,
                          trajectory_improvement_cm=g0-g1 if None not in (g0,g1) else None,
                          margin_improvement_cm=m1-m0 if None not in (m0,m1) else None,
                          extra_total_us=new['dpu_us']-old['dpu_us']))
    usable=[p for p in pairs if p['eligible']]
    gains=[p['margin_improvement_cm'] for p in usable]
    successes=sum(p['trajectory_improvement_cm']>0 and p['margin_improvement_cm']>0 for p in usable)
    return dict(attempts=len(runs),pairs=pairs,eligible_pairs=len(usable),improved_both=successes,
                median_margin_gain_cm=median(gains) if gains else None,
                advance=successes>=2 and median(gains)>1.30,runs=runs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','check-board','run','replay'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--binary')
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    args=parser.parse_args()
    out=args.out
    if args.mode=='freeze':
        if not args.source:
            parser.error('freeze requires --source')
        return freeze(args.source,out)
    manifest=out/'freeze/protocol.json'
    assert digest(manifest)==read(out/'freeze/sha256.json')['protocol.json']
    plan=read(manifest)
    if args.mode in ('check-board','run'):
        if not args.binary:
            parser.error('board validation requires --binary')
        observed=board_calendars(args)
        assert observed==plan['calendar'], observed
        write_json(out/'board_calendars.json',observed)
        print('board tables verified: 31 / 32, only +3690 ms',flush=True)
        if args.mode=='check-board':
            return
    args.output=out/'formal'
    if args.mode=='run':
        import airsim

        client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
        if not client.ping():
            raise RuntimeError('isolated Blocks unavailable')
        args.width,args.direction=plan['geometry']['width_m'],1
        args.output.mkdir()
    runs={}
    for i,order in enumerate(plan['order'],1):
        for arm in order:
            name=f'{i:02}_{arm}'
            path=args.output/f'{name}.json'
            fail=args.output/f'{name}.failure.json'
            if args.mode=='run':
                r=plan['route']
                prepared=dict(r,gate=Gate(1,r['gate_center'],r['gate_orientation']),
                              insert_ms=INSERT if arm=='insert' else 0)
                try:
                    trial(args,client,'bend_1500',False,'reference',name,prepared)
                except Exception as exc:
                    write_json(fail,dict(failure=repr(exc)))
            value=score(read(path),plan,arm) if path.is_file() else (
                read(fail) if fail.is_file() else dict(failure='missing_trial'))
            runs[name]=value
            print(name,value.get('adopted',value.get('failure')),value.get('clearance_cm'),flush=True)
    result=compare(runs)
    write_json(out/'comparison.json',result)
    print('eligible',result['eligible_pairs'],'advance',result['advance'])


if __name__=='__main__':
    main()
