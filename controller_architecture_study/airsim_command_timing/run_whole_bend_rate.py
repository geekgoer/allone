"""Compare three DPU update rates over the complete straight or bend."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from environment import Gate
from .fullroute_plan import SPEED, reference, write_json
from .run_exit_period import aligned_state, difference
from .run_fullroute import read
from .run_single_dnn_actions import trial
from .run_single_insert import board_calendars
from .run_single_period_contrast import MS, STATE_LIMITS, crossing, digest


BEGIN, END, STATE, LAST = 2460, 5460, 2430, 6360
RATES = (200,100,50)
ROUTES = ('straight','bend_1500')
ORDER = (
    ((ROUTES[0],(200,100,50)),(ROUTES[1],(50,100,200))),
    ((ROUTES[1],(100,200,50)),(ROUTES[0],(100,50,200))),
    ((ROUTES[0],(50,200,100)),(ROUTES[1],(200,50,100))),
)
LIMITS = dict(send_floor=20,task=45,freshness=36,hold=240)
MAX_CLOCK_WIDTH_MS = 3  # PS requires <2 ms before adding 0.5 ms at either end.
EFFECT_CM, MARGIN_TOLERANCE_CM = 1.,1.30


def calendars():
    return {str(t):[dict(release_ms=r,model=5) for r in
                    (*range(0,BEGIN,180),*range(BEGIN,END,t),*range(END,LAST+1,180))]
            for t in RATES}


def validate_calendar(tables):
    assert tables==calendars()
    inside={t:{r['release_ms'] for r in rows if BEGIN<=r['release_ms']<END} for t,rows in tables.items()}
    outside=[[r['release_ms'] for r in rows if not BEGIN<=r['release_ms']<END] for rows in tables.values()]
    assert [len(inside[str(rate)]) for rate in RATES]==[15,30,60]
    assert inside['200']<inside['100']<inside['50'] and all(x==outside[0] for x in outside)
    bounds={}
    for rate,rows in tables.items():
        times=[r['release_ms'] for r in rows]
        gaps=[b-a for a,b in zip(times,times[1:])]
        assert times==sorted(set(times)) and all(r['model']==5 for r in rows)
        keep=max(gaps)+LIMITS['task']-LIMITS['send_floor']+MAX_CLOCK_WIDTH_MS
        slack=min(gaps)-LIMITS['task']
        assert keep<=LIMITS['hold'] and slack>0
        bounds[rate]=dict(tasks=len(times),window=len(inside[rate]),hold_upper_ms=keep,
                          min_nominal_gap_after_task_ms=slack)
    return bounds


def freeze(source,out,revision):
    source_protocol=source/'protocol.json'
    assert digest(source_protocol)==read(source/'sha256.json')['protocol.json']
    old=read(source_protocol)
    assert old['model']==5 and old['wind_mps']==[0,0,0]
    tables=calendars()
    frozen=dict(routes={r:old['routes'][r] for r in ROUTES},geometry=old['geometry'],
                window_ms=[BEGIN,END],pre_state_ms=STATE,order=ORDER,calendars=tables,
                mathematical_limits=validate_calendar(tables),limits_ms=LIMITS,hold_firmware_sim_ms=250,
                state_limits=STATE_LIMITS,effect_cm=EFFECT_CM,margin_tolerance_cm=MARGIN_TOLERANCE_CM,
                source_protocol_sha256=digest(source_protocol),source_base_commit=revision,
                scorer_sha256=digest(Path(__file__)))
    folder=out/'freeze'
    folder.mkdir()
    write_json(folder/'protocol.json',frozen)
    write_json(folder/'sha256.json',{'protocol.json':digest(folder/'protocol.json')})


def errors(track,origin,layout):
    # Bound with real samples, then put the exact window endpoints into the
    # piecewise-linear time series before trapezoidal integration.
    time=np.array([p['host_ns']-origin for p in track],dtype=float)/MS
    lo,hi=np.searchsorted(time,[BEGIN,END],side='left')
    if lo==0 or hi==len(time):
        return dict(gap='window_endpoints_unbracketed')
    time=time[lo-1:hi+1]
    gaps=np.diff(time)
    if np.any(gaps<=0) or max(gaps)>50:
        return dict(gap='nonmonotonic_or_sampling_gap',max_gap_ms=float(max(gaps)))
    points=np.array([p['position'] for p in track[lo-1:hi+1]])
    t=np.concatenate(([BEGIN],time[(BEGIN<time)&(time<END)],[END]))
    xyz=np.column_stack([np.interp(t,time,v) for v in points.T])
    expected_y=np.array([reference(layout,p[0]/SPEED)[1] for p in xyz])
    abs_y=np.abs(xyz[:,1]-expected_y)*100
    timed=np.array([reference(layout,x/1000) for x in t])
    timed_norm=np.linalg.norm(xyz-timed,axis=1)*100
    weights=np.diff(t)/(END-BEGIN)
    def avg(x):
        return float(weights @ ((x[1:]+x[:-1])/2))
    return dict(mean_cm=avg(abs_y),peak_cm=float(max(abs_y)),timed_mean_cm=avg(timed_norm),
                progress_m=float(xyz[-1,0]-xyz[0,0]),max_gap_ms=float(max(gaps)))


def timing(rows,width_ns,gate_time):
    confirmed=[r for r in rows if 'adoption_upper_ns' in r]
    timely=[r for r in confirmed if r['status']=='adopted']
    intervals=[]
    for a,b in zip(confirmed,confirmed[1:]):
        measured=(b['adoption_upper_ns']-a['adoption_upper_ns'])/MS
        intervals.append(dict(from_release_ms=a['release_ns']/MS,to_release_ms=b['release_ns']/MS,
                              measured_ms=measured,upper_ms=measured+width_ns/MS))
    latencies=[(r['adopt_server_ns']-r['sample_server_ns'])/MS for r in timely
               if BEGIN*MS<=r['release_ns']<END*MS]
    inside=sum(BEGIN*MS<=r['adoption_upper_ns']-width_ns and r['adoption_upper_ns']<END*MS
               for r in confirmed)
    near_boundary=sum(any(r['adoption_upper_ns']-width_ns<t*MS<=r['adoption_upper_ns']
                          for t in (BEGIN,END)) for r in confirmed)
    window=[r for r in confirmed if BEGIN*MS<=r['release_ns']<END*MS]
    gate_before=gate_uncertain=None
    if gate_time:
        gate_before=sum(r['adoption_upper_ns']<gate_time['lo_ns'] for r in window)
        gate_uncertain=sum(r['adoption_upper_ns']>=gate_time['lo_ns'] and
                           r['adoption_upper_ns']-width_ns<=gate_time['hi_ns'] for r in window)
    scope=[x for x in intervals if x['to_release_ms']>=BEGIN and x['from_release_ms']<END]
    return dict(intervals=intervals,max_hold_interval_ms=max((x['upper_ms'] for x in intervals),default=None),
                window_max_interval_ms=max((x['upper_ms'] for x in scope),default=None),
                window_interval_median_ms=median(x['measured_ms'] for x in scope) if scope else None,
                latencies_ms=latencies,actual_in_window=inside,window_boundary_uncertain=near_boundary,
                window_before_gate=gate_before,gate_boundary_uncertain=gate_uncertain)


def score(raw,plan,lane,rate):
    expected=plan['calendars'][str(rate)]
    route=plan['routes'][lane]
    rows=raw['requests']
    track=raw['trace']
    origin=raw['server_origin_ns']
    width=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
    gate=crossing(track,Gate(1,route['gate_center'],route['gate_orientation']),origin)
    state=aligned_state(track,origin+STATE*MS,origin+BEGIN*MS,50*MS)
    last_prefix=next((r for r in rows if r['release_ns']==2340*MS),{})
    prefix_ok=(last_prefix.get('tag')==14 and last_prefix.get('status')=='adopted' and
               last_prefix.get('model')==5 and last_prefix.get('adoption_upper_ns',float('inf'))<=STATE*MS)
    valid_table=(raw.get('planned_jobs')==expected and
                 [dict(release_ms=r['release_ns']//MS,model=r['model']) for r in rows]==expected[:len(rows)] and
                 all(r['tag']==i+1 and r['vehicle']=='Drone1' and r['release_ns']%MS==0
                     and r.get('actual_release_ns',-1)>=r['release_ns']
                     and ('dpu_done_ns' not in r or r.get('inferred_model')==expected[i]['model'])
                     and (r.get('command_send_ns',float('inf'))>=r['release_ns']+LIMITS['send_floor']*MS)
                     and (r['status']!='adopted' or (
                         r['sample_adopted_id']==i and r['adoption_upper_ns']<=r['cutoff_ns']
                         <=min(r['release_ns']+LIMITS['task']*MS,
                               r['sample_server_ns']-origin-width+LIMITS['freshness']*MS)
                     )) for i,r in enumerate(rows)))
    counts=Counter(r['status'] for r in rows)
    if len(rows)<len(expected):
        counts['unattempted']=len(expected)-len(rows)
    window=[r for r in rows if BEGIN*MS<=r['release_ns']<END*MS]
    adopted=[r for r in rows if 'adoption_upper_ns' in r]
    t=timing(rows,width,gate)
    end_trace=bool(track and adopted and track[-1]['host_begin_ns']-origin>=adopted[-1]['adoption_upper_ns'])
    limit=t['max_hold_interval_ms']
    full_timing=bool(valid_table and raw['clock_consistent'] and end_trace and counts['adopted']==len(expected)
                     and limit is not None and limit<=LIMITS['hold'])
    margin=raw['metrics']['gate_body_margin_m']
    contact=raw['metrics']['contacts']
    missed=margin is None or margin+plan['geometry']['body_m']<=0
    complete=errors(track,origin,route['layout'])
    technical=not valid_table or not raw['clock_consistent'] or (not end_trace and counts['adopted']==len(expected))
    return dict(rate_ms=rate,route=lane,valid_table=valid_table,technical_failure=technical,
                clock_ok=raw['clock_consistent'],trace_through_last_adoption=end_trace,
                pre_state=state,prior_version=last_prefix.get('tag') if prefix_ok else None,
                timing_ok=full_timing,counts=counts,attempted=len(rows),planned=len(expected),
                window_published=len(window),window_inferred=sum(r.get('dpu_run_us',0)>0 for r in window),
                window_timely=sum(r['status']=='adopted' for r in window),
                window_planned=sum(BEGIN<=r['release_ms']<END for r in expected),
                dpu_us=sum(r.get('dpu_run_us',0) for r in rows),
                window_dpu_us=sum(r.get('dpu_run_us',0) for r in window),timing=t,
                input_rejected=sum(bool(r.get('rejected_channels')) for r in rows),
                window_rate_hz=t['actual_in_window']/((END-BEGIN)/1000),
                collision=contact,missed_gate=missed,margin_cm=None if margin is None else margin*100,
                crossing_ms=None if gate is None else gate['estimate_ns']/MS,trajectory=complete)


def pairing(a,b):
    x,y=(z.get('pre_state') for z in (a,b))
    deltas=difference(x,y) if x and y else None
    state_ok=bool(deltas and all(v<=m for v,m in zip(deltas,STATE_LIMITS)) and
                  a.get('prior_version')==b.get('prior_version')==14)
    timing_ok=all(z.get('timing_ok') for z in (a,b))
    errors_cm=[z.get('trajectory',{}).get('mean_cm') for z in (a,b)]
    margins=[z.get('margin_cm') for z in (a,b)]
    costs=[z.get('window_dpu_us') for z in (a,b)]
    flight_ok=all('missed_gate' in z and not z['missed_gate'] and not z['collision'] for z in (a,b))
    reasons=[name for name,valid in (('pre_state',state_ok),('timing',timing_ok),('trajectory',None not in errors_cm),
                                     ('flight',flight_ok)) if not valid]
    return dict(eligible=not reasons,reasons=reasons,pre_state_delta=deltas,state_ok=state_ok,timing_ok=timing_ok,
                trajectory_ok=None not in errors_cm,mean_improvement_cm=errors_cm[0]-errors_cm[1] if None not in errors_cm else None,
                margin_change_cm=margins[1]-margins[0] if None not in margins else None,
                extra_dpu_us=costs[1]-costs[0] if None not in costs else None)


def summarize(runs,rates):
    chosen=[(s,f) for s,f in ((200,100),(100,50)) if s in rates and f in rates]
    contrasts={}
    for slow,fast in chosen:
        blocks=[]
        # Require separated observed costs with at least two timings per tier
        # before reporting a quality/time ratio. Still emit the raw deltas.
        separated={}
        for lane in ROUTES:
            costs=[[v['window_dpu_us'] for v in runs.values() if v.get('rate_ms')==tier and
                    v.get('route')==lane and v.get('timing_ok')] for tier in (slow,fast)]
            separated[lane]=min(map(len,costs))>=2 and min(costs[1])>max(costs[0])
        for k in range(1,4):
            row={}
            for lane in ROUTES:
                a,b=(runs[f'{k:02}_{lane}_{t}'] for t in (slow,fast))
                p=pairing(a,b)
                p['cm_per_extra_dpu_ms']=(1000*p['mean_improvement_cm']/p['extra_dpu_us']
                                          if p['eligible'] and p['extra_dpu_us']>0 and separated[lane] else None)
                row[lane]=p
            straight,bend=(row[lane] for lane in ROUTES)
            x,y=(p['mean_improvement_cm'] for p in (straight,bend))
            ps,pb=(p['cm_per_extra_dpu_ms'] for p in (straight,bend))
            row.update(block=k,eligible=straight['eligible'] and bend['eligible'],
                        interaction_cm=y-x if None not in (x,y) else None,
                        interaction_cm_per_extra_dpu_ms=pb-ps if None not in (ps,pb) else None)
            blocks.append(row)
        counts={lane:dict(attempted_pairs=len(blocks),
                         state_matched=sum(p[lane]['state_ok'] for p in blocks),
                         timing_ok=sum(p[lane]['timing_ok'] for p in blocks),
                         full_trajectory=sum(p[lane]['trajectory_ok'] for p in blocks),
                         eligible=sum(p[lane]['eligible'] for p in blocks)) for lane in ROUTES}
        contrasts[f'{slow}_to_{fast}']=dict(blocks=blocks,cost_bands_separated=separated,counts=counts)
    primary=contrasts.get('200_to_100',{}).get('blocks',[])
    usable=[p for p in primary if p['eligible']]
    positive=sum(p['bend_1500']['mean_improvement_cm']>=EFFECT_CM and p['interaction_cm']>=EFFECT_CM
                 for p in usable)
    harm=any(p['bend_1500']['mean_improvement_cm']<=-EFFECT_CM or p['interaction_cm']<=-EFFECT_CM
             for p in usable)
    margins_ok=all(p[lane]['margin_change_cm']>=-MARGIN_TOLERANCE_CM for p in usable for lane in ROUTES)
    paired_names=[(runs[f'{k:02}_{lane}_200'],runs[f'{k:02}_{lane}_100']) for k in range(1,4)
                  for lane in ROUTES] if primary else []
    no_added_flight_failure=all('missed_gate' in b and (not b['missed_gate'] or a.get('missed_gate') is True)
                               and (not b['collision'] or bool(a.get('collision'))) for a,b in paired_names)
    return dict(attempts=len(runs),timing_ok=sum(bool(v.get('timing_ok')) for v in runs.values()),
                full_trajectory=sum('mean_cm' in v.get('trajectory',{}) for v in runs.values()),
                contacts=sum(bool(v.get('collision')) for v in runs.values()),
                missed_gates=sum(v.get('missed_gate') is True for v in runs.values()),
                input_rejections=sum(v.get('input_rejected',0) for v in runs.values()),
                task_statuses=dict(sum((Counter(v.get('counts',{})) for v in runs.values()),Counter())),
                technical_failures=sum(bool(v.get('failure') or v.get('technical_failure')) for v in runs.values()),
                contrasts=contrasts,primary_comparable_blocks=len(usable),primary_positive_blocks=positive,
                primary_margin_ok=margins_ok,primary_no_added_flight_failure=no_added_flight_failure,
                advance=positive>=2 and not harm and margins_ok and no_added_flight_failure,
                runs=runs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','check-board','run','replay'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--revision')
    parser.add_argument('--binary')
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    args=parser.parse_args()
    out=args.out
    if args.mode=='freeze':
        if not args.source or not args.revision:
            parser.error('freeze requires --source and --revision')
        return freeze(args.source,out,args.revision)
    manifest=out/'freeze/protocol.json'
    assert digest(manifest)==read(out/'freeze/sha256.json')['protocol.json']
    plan=read(manifest)
    if args.mode in ('check-board','run'):
        if not args.binary:
            parser.error('board validation requires --binary')
        assert plan['scorer_sha256']==digest(Path(__file__)), 'scorer differs from frozen source'
        observed=board_calendars(args,'--whole-bend-calendars')
        assert observed==dict(calendars=plan['calendars'],limits_ms=LIMITS),observed
        write_json(out/'board_calendars.json',observed)
        print('Board calendars verified: 15, 30, 60 in the window. Model 5 only.',flush=True)
        if args.mode=='check-board':
            return
    client=None
    if args.mode=='run':
        import airsim

        client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
        if not client.ping():
            raise RuntimeError('isolated Blocks unavailable')
        args.width,args.direction=plan['geometry']['width_m'],1

    def collect(folder,name,lane,rate):
        args.output=out/folder
        if client is not None:
            route=plan['routes'][lane]
            prepared=dict(route,gate=Gate(1,route['gate_center'],route['gate_orientation']),bend_period_ms=rate)
            try:
                trial(args,client,lane,False,'reference',name,prepared)
            except Exception as exc:
                write_json(args.output/f'{name}.failure.json',dict(failure=repr(exc)))
        path=args.output/f'{name}.json'
        failed=args.output/f'{name}.failure.json'
        if path.is_file():
            try:
                row=score(read(path),plan,lane,rate)
            except (KeyError,ValueError,TypeError,AssertionError) as exc:
                row=dict(failure=f'scoring_error: {exc!r}')
        else:
            row=read(failed) if failed.is_file() else dict(failure='missing_attempt')
        print(name,row.get('counts',row.get('failure')),row.get('trajectory',{}).get('mean_cm'),flush=True)
        return row

    if client is not None:
        (out/'preflight').mkdir()
    pilot={str(t):collect('preflight',str(t),'bend_1500',t) for t in RATES}
    technical=any(v.get('failure') or v.get('technical_failure') or
                  (v.get('timing_ok') and 'mean_cm' not in v['trajectory']) for v in pilot.values())
    rates=[int(t) for t,v in pilot.items() if v.get('timing_ok')]
    selection=dict(rates=rates,technical_stop=bool(technical),protocol_sha256=digest(manifest),
                   order=[[dict(route=lane,rate_ms=t) for lane,tiers in row for t in tiers if t in rates]
                          for row in plan['order']] if len(rates)>=2 and not technical else [])
    write_json(out/'preflight_summary.json',dict(selection=selection,runs=pilot))
    if not selection['order']:
        print('STOP_AT_PREFLIGHT',selection)
        return
    if client is not None:
        write_json(out/'formal_order.json',selection)
        (out/'formal').mkdir()
    else:
        assert read(out/'formal_order.json')==selection
    runs={}
    for i,block in enumerate(selection['order'],1):
        for row in block:
            lane,rate=row['route'],row['rate_ms']
            name=f'{i:02}_{lane}_{rate}'
            runs[name]=collect('formal',name,lane,rate)
    result=summarize(runs,rates)
    write_json(out/'comparison.json',result)
    print('formal',len(runs),'timing',result['timing_ok'],'primary comparable',result['primary_comparable_blocks'],
          'advance',result['advance'])


if __name__=='__main__':
    main()
