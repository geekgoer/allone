"""Run paired single-command model changes on an otherwise fixed calendar."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from environment import Gate
from .fullroute_plan import write_json
from .run_exit_period import aligned_state, difference
from .run_fullroute import read
from .run_single_dnn_actions import trial
from .run_single_insert import ORDER, board_calendars, trajectory
from .run_single_period_contrast import MS, STATE_LIMITS, crossing, digest, event


TARGET=3780
OBSERVE=3750
GRID=tuple(range(TARGET,4201,10))
MATCH_MS=5
NOISE_CM=1.30


def calendars(releases):
    assert releases==list(range(0,5401,180))
    return {arm:[dict(release_ms=release,model=11 if arm=='swap' and release==TARGET else 5)
                 for release in releases] for arm in ('baseline','swap')}


def freeze(source, out):
    assert digest(source/'protocol.json')==read(source/'sha256.json')['protocol.json']
    old=read(source/'protocol.json')
    plan=dict(route=old['route'],geometry=old['geometry'],calendar=calendars(old['calendar']['baseline']),
              order=[[arm if arm=='baseline' else 'swap' for arm in pair] for pair in ORDER],
              target_ms=TARGET,observe_ms=OBSERVE,grid_ms=GRID,state_limits=STATE_LIMITS,
              match_ms=MATCH_MS,noise_cm=NOISE_CM,wind_mps=[0,0,0],
              source_protocol_sha256=digest(source/'protocol.json'),
              scorer_sha256=digest(Path(__file__)))
    folder=out/'freeze'
    folder.mkdir()
    write_json(folder/'protocol.json',plan)
    write_json(folder/'sha256.json',{'protocol.json':digest(folder/'protocol.json')})


def interval(upper_ns,width_ns):
    return [(upper_ns-width_ns)/MS,upper_ns/MS]


def max_skew(a,b):
    return max(abs(a[0]-b[1]),abs(a[1]-b[0])) if a is not None and b is not None else None


def target_evidence(row,origin,width,gate):
    if row is None:
        return dict(status='unpublished')
    result=event(row,gate,width,0)
    result.update(model=row.get('inferred_model'),dpu_us=row.get('dpu_run_us'),
                  sample_version=row.get('sample_adopted_id'),dpu_status=row.get('dpu_status'),
                  rejected_channels=row.get('rejected_channels',[]),
                  adopt_interval_ms=interval(row['adoption_upper_ns'],width) if 'adoption_upper_ns' in row else None,
                  sample_interval_ms=interval(row['sample_server_ns']-origin,width) if 'sample_server_ns' in row else None)
    for k in ('actual_release_ns','dpu_start_ns','ready_ns','receipt_ns','cutoff_ns'):
        if k in row:
            result[k[:-3]+'_ms']=row[k]/MS
    return result


def score(raw,plan,arm):
    rows=raw['requests']
    expected=plan['calendar'][arm]
    ran=[dict(release_ms=r['release_ns']//MS,model=r['model']) for r in rows]
    inferred=[r for r in rows if 'dpu_done_ns' in r]
    clock=raw['clock_offset_ns']
    width=clock[1]-clock[0]
    origin=raw['server_origin_ns']
    track=raw['trace']
    route=plan['route']
    gate=crossing(track,Gate(1,route['gate_center'],route['gate_orientation']),origin)
    start=aligned_state(track,origin+OBSERVE*MS,origin+TARGET*MS,50*MS)
    prefix=[r for r in rows if r['release_ns']<TARGET*MS and 'adoption_upper_ns' in r]
    previous=prefix[-1] if prefix else {}
    confirmed=(previous.get('release_ns')==3600*MS and previous['model']==5 and previous['tag']==21 and
               previous['status']=='adopted' and previous['adoption_upper_ns']<=OBSERVE*MS)
    target=next((r for r in rows if r['release_ns']==TARGET*MS),None)
    successor=next((r for r in rows if r['release_ns']==3960*MS),None)
    status=Counter(r['status'] for r in rows)
    if len(rows)<len(expected):
        status['unattempted']=len(expected)-len(rows)
    margin=raw['metrics']['gate_body_margin_m']
    return dict(clock_ok=raw['clock_consistent'],clock_width_ms=width/MS,planned=len(expected),
                attempted=len(rows),inferred=len(inferred),adopted=status['adopted'],statuses=status,
                schedule_ok=(raw.get('planned_jobs')==expected and ran==expected[:len(rows)] and
                    all(r['tag']==i+1 and r['vehicle']=='Drone1' for i,r in enumerate(rows)) and
                    all(r.get('inferred_model')==r['model'] for r in inferred)),
                pre_state=start,common_prior=bool(confirmed),target=target_evidence(target,origin,width,gate),
                successor=target_evidence(successor,origin,width,gate),
                motion=trajectory(track,origin,route['layout'],start,GRID),
                dpu_us=sum(r.get('dpu_run_us',0) for r in rows),contacts=raw['metrics']['contacts'],
                clearance_cm=None if margin is None else 100*margin,
                crossing_ms=None if gate is None else gate['estimate_ns']/MS)


def compare_pair(old,new):
    if 'failure' in old or 'failure' in new:
        return dict(eligible=False,reasons=['technical_or_missing_run'])
    reasons=[]
    a,b=old['pre_state'],new['pre_state']
    delta=difference(a,b) if a and b else None
    if delta is None or any(d>m for d,m in zip(delta,STATE_LIMITS)):
        reasons.append('pre_state_unmatched')
    if not old['common_prior'] or not new['common_prior']:
        reasons.append('common_prior_unconfirmed')
    first,second=(r['target'] for r in (old,new))
    if not all(r['schedule_ok'] and r['clock_ok'] for r in (old,new)):
        reasons.append('schedule_or_clock')
    if any(t['status']=='inference_rejected_or_late' and t.get('dpu_status') for t in (first,second)):
        reasons.append('target_input_or_inference_rejected')
    if not all(t['status']=='adopted' and t.get('receipt_ms') is not None and t.get('sample_version')==21 and
               t.get('tag')==22 and t.get('model')==m
               for t,m in ((first,5),(second,11))):
        reasons.append('target_adoption_unconfirmed')
    if any(t.get('gate_relation')!='before' for t in (first,second)):
        reasons.append('target_before_gate_unconfirmed')
    aligned=all(t.get('dpu_done_ms') is not None and t['dpu_done_ms']<=TARGET+20 for t in (first,second))
    if not aligned:
        reasons.append('target_missed_send_alignment')
    skews={k:max_skew(first.get(k+'_interval_ms'),second.get(k+'_interval_ms')) for k in ('adopt','sample')}
    for k,value in skews.items():
        if value is None or value>MATCH_MS:
            reasons.append(k+'_time_unmatched')
    if not all(r['adopted']==r['planned'] and r['successor'].get('model')==5 and
               r['successor'].get('tag')==23 and r['successor']['status']=='adopted'
               for r in (old,new)):
        reasons.append('incomplete_or_successor_not_restored')
    g0,g1=(r['motion']['growth_cm'] for r in (old,new))
    m0,m1=(r['clearance_cm'] for r in (old,new))
    if None in (g0,g1):
        reasons.append('trajectory_missing')
    if None in (m0,m1) or old['contacts'] or new['contacts']:
        reasons.append('missing_gate_or_contact')
    costs=[t.get('dpu_us') for t in (first,second)]
    return dict(eligible=not reasons,reasons=reasons,pre_state_delta=delta,max_skew_ms=skews,
                growth_improvement_cm=g0-g1 if None not in (g0,g1) else None,
                margin_gain_cm=m1-m0 if None not in (m0,m1) else None,
                target_extra_us=costs[1]-costs[0] if None not in costs else None,
                total_extra_us=new['dpu_us']-old['dpu_us'])


def compare(runs):
    pairs=[dict(pair=i,**compare_pair(runs[f'{i:02}_baseline'],runs[f'{i:02}_swap'])) for i in range(1,4)]
    gains=[p['margin_gain_cm'] for p in pairs if p['eligible']]
    center=median(gains) if gains else None
    return dict(attempts=len(runs),pairs=pairs,eligible_pairs=len(gains),median_margin_gain_cm=center,
                advance=sum(g>0 for g in gains)>=2 and center>NOISE_CM,runs=runs)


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
        assert plan['scorer_sha256']==digest(Path(__file__)), 'scorer differs from frozen source'
        observed=board_calendars(args,'--single-model-calendars')
        assert observed==plan['calendar'], observed
        write_json(out/'board_calendars.json',observed)
        print('verified board calendars: 31/31, only 3780 ms switches 5 to 11',flush=True)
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
                route=plan['route']
                prepared=dict(route,gate=Gate(1,route['gate_center'],route['gate_orientation']),
                              target_model=11 if arm=='swap' else 5)
                try:
                    trial(args,client,'bend_1500',False,'reference',name,prepared)
                except Exception as exc:
                    write_json(fail,dict(failure=repr(exc)))
            r=score(read(path),plan,arm) if path.is_file() else (
                read(fail) if fail.is_file() else dict(failure='missing_trial'))
            runs[name]=r
            print(name,r.get('adopted',r.get('failure')),r.get('clearance_cm'),flush=True)
    result=compare(runs)
    write_json(out/'comparison.json',result)
    print('eligible',result['eligible_pairs'],'advance',result['advance'])


if __name__=='__main__':
    main()
