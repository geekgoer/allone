"""Run the frozen same-table gate and six whole-turn period blocks."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from environment import Gate
from .fullroute_plan import write_json
from .run_exit_period import aligned_state, difference
from .run_fullroute import read
from .run_single_dnn_actions import trial
from .run_single_insert import board_calendars
from .run_single_period_contrast import digest, MS, STATE_LIMITS
from .run_whole_bend_rate import BEGIN, END, LIMITS, RATES, ROUTES, STATE, score
from .turn_score import spatial_score, virtual_margin

ORDER = (
    ((ROUTES[0],(200,100,50)),(ROUTES[1],(50,100,200))),
    ((ROUTES[1],(100,50,200)),(ROUTES[0],(200,50,100))),
    ((ROUTES[0],(50,200,100)),(ROUTES[1],(100,200,50))),
    ((ROUTES[1],(200,100,50)),(ROUTES[0],(50,100,200))),
    ((ROUTES[0],(100,50,200)),(ROUTES[1],(200,50,100))),
    ((ROUTES[1],(50,200,100)),(ROUTES[0],(100,200,50))),
)
LOCKED_SCORE = {'03_bend_1500':(19.3781,16.9262,15.5160),'03_straight':(4.0809,2.3411,2.2734)}


def old_data(source):
    plan = read(source/'freeze/protocol.json')
    assert read(source/'freeze/sha256.json')['protocol.json']==digest(source/'freeze/protocol.json')
    results = {}
    for folder in sorted((source/'formal').glob('*.json')):
        name = folder.stem
        lane,rate = name[3:].rsplit('_',1)
        j = read(folder)
        results[name] = spatial_score(j['trace'],j['server_origin_ns'],plan['routes'][lane]['layout'])
        if (key:=name.rsplit('_',1)[0]) in LOCKED_SCORE:
            assert abs(results[name]['equivalent_cm']-LOCKED_SCORE[key][RATES.index(int(rate))])<.01
    assert len(results)==18 and sum('gap' in r for r in results.values())==3
    return plan,results


def audit_rows(raw):
    diag = raw.get('adoption_audit',{})
    journal = diag.get('journal',{})
    events = {e['id']:e for e in journal.get('events',[])}
    good = journal.get('vehicle')=='Drone1' and journal.get('enabled') and len(events)==len(journal['events'])
    output = []
    for r in raw['requests']:
        e = events.get(r['tag'],{})
        joined = (e.get('previous')==r.get('sample_adopted_id') and
                  e.get('expires_ns')==raw['server_origin_ns']+r.get('cutoff_ns',0))
        confirmed = bool(joined and e.get('accepted') and e['received_ns']<=e['taken_ns']<=e['adopted_ns']
                         and e['adopted_ns']==r.get('adopt_server_ns') and r.get('receipt_ns') is not None)
        status = ('confirmed' if confirmed else 'adopted_ps_receipt_unconfirmed' if e.get('adopted_ns')
                  else 'expired_before_tick' if e.get('taken_ns',0)>=e.get('expires_ns',1)
                  else 'taken_adoption_unknown' if e.get('taken_ns') else
                  'received_no_tick_record' if e.get('accepted') else 'no_accepted_event')
        output.append(dict(tag=r['tag'],status=status,ps_status=r['status'],vehicle=r['vehicle'],
                           release_ns=r['release_ns'],sample_server_ns=r.get('sample_server_ns'),
                           ps_rpc_return_ns=r.get('command_rpc_return_ns'),ps_receipt_ns=r.get('receipt_ns'),
                           server_event=e))
    return bool(good and all(r['status']=='confirmed' for r in output)),output


def assess(raw, plan, lane, rate):
    base = score(raw,plan,lane,rate)
    track,origin,rows = raw['trace'],raw['server_origin_ns'],raw['requests']
    spatial = spatial_score(track,origin,plan['routes'][lane]['layout'])
    checked,journal = audit_rows(raw)
    initial = aligned_state(track,origin,origin+50*MS,50*MS)
    reset = raw.get('adoption_audit',{}).get('reset_position')
    movement = [x-y for x,y in zip(initial['position'],reset)] if initial and reset else None
    good = base['timing_ok'] and checked
    flight = base['margin_cm'] is not None and base['margin_cm']>0 and not base['collision']
    alive = [r for r in rows if r.get('status')=='adopted']
    tail = [dict(tag=r['tag'],release_ms=r['release_ns']/MS,adoption_upper_ms=r['adoption_upper_ns']/MS)
            for r in alive if r['release_ns']>=END*MS and r['adoption_upper_ns']/MS<spatial.get('exit_ms',0)]
    device = lambda seq: sum(r['dpu_done_ns']-r['dpu_start_ns'] for r in seq if 'dpu_done_ns' in r)/MS
    return dict(base,space=spatial,delivery_ok=bool(good),flight_ok=bool(flight),audit_ok=checked,
                virtual_margin_cm=virtual_margin(track,plan['geometry']['width_m']) if 'equivalent_cm' in spatial and flight else None,
                audit=journal,clocks={k:raw.get(k) for k in ('ps_origin_ns','server_origin_ns','clock_offset_ns','final_clock_offset_ns')},
                host_clock_bracket_ns=raw.get('adoption_audit',{}).get('server_minus_host_ns'),
                initial=initial,reset_position=reset,origin_displacement_m=movement,
                prefix=[{k:r.get(k) for k in ('tag','sample_adopted_id','sample_server_ns','adopt_server_ns',
                                             'position','velocity','quaternion')} for r in rows if r['tag'] in (13,14,15)],
                tail_adopted_before_exit=tail,device_api_path_ms=device(rows),
                window_device_api_path_ms=device([r for r in rows if BEGIN*MS<=r['release_ns']<END*MS]),
                ps_decision_ms=sum(d['finished_ns']-d['started_ns'] for d in raw['decisions'])/MS)


def pair(a,b):
    first, second = a.get('pre_state'),b.get('pre_state')
    state = difference(first,second) if first and second else None
    state_ok = bool(state and a.get('prior_version')==b.get('prior_version')==14 and
                    all(v<=m for v,m in zip(state,STATE_LIMITS)))
    pos_delta = [y-x for x,y in zip(first['position'],second['position'])] if state else None
    sa,sb = (v.get('space',{}).get('equivalent_cm') for v in (a,b))
    ma,mb = (v.get('margin_cm') for v in (a,b))
    complete = all(v.get('delivery_ok') for v in (a,b))
    crossed = all(v.get('flight_ok') for v in (a,b))
    return dict(eligible=state_ok and complete and None not in (sa,sb) and crossed, state_ok=state_ok,
                executed=complete,trajectory_ok=None not in (sa,sb),flight_ok=crossed,state_delta=state,
                pre_position_delta_m=pos_delta,gain_cm=sa-sb if None not in (sa,sb) else None,
                margin_change_cm=mb-ma if None not in (ma,mb) else None,
                delta_dpu_ms=(b['window_dpu_us']-a['window_dpu_us'])/1000 if all('window_dpu_us' in v for v in (a,b)) else None)


def contrasts(runs, order, delta):
    result = {}
    for slow,fast in zip(RATES,RATES[1:]):
        blocks = []
        separated = {}
        speed = {}
        for lane in ROUTES:
            clean = [[v for v in runs.values() if v.get('rate_ms')==r and v.get('route')==lane and
                      v.get('delivery_ok') and v.get('flight_ok') and 'duration_ms' in v.get('space',{})] for r in (slow,fast)]
            separated[lane] = min(map(len,clean))>=2 and max(v['window_dpu_us'] for v in clean[0])<min(v['window_dpu_us'] for v in clean[1])
            durations = [median(v['space']['duration_ms'] for v in group) if group else None for group in clean]
            speed[lane] = dict(medians_ms=durations,difference_over_5_percent=None if None in durations else abs(durations[1]/durations[0]-1)>.05)
        for k in range(1,len(order)+1):
            row = {lane:pair(*(runs[f'{k:02}_{lane}_{r}'] for r in (slow,fast))) for lane in ROUTES}
            for lane,p in row.items():
                p['gain_cm_per_ms'] = p['gain_cm']/p['delta_dpu_ms'] if p['eligible'] and separated[lane] and p['delta_dpu_ms']>0 else None
            straight,bend = (row[lane] for lane in ROUTES)
            both = straight['eligible'] and bend['eligible']
            blocks.append(dict(row,block=k,eligible=both,interaction_cm=bend['gain_cm']-straight['gain_cm'] if both else None))
        valid = [b for b in blocks if b['eligible']]
        gids = [b['interaction_cm'] for b in valid]
        gain = median(b['bend_1500']['gain_cm'] for b in valid) if valid else None
        mid = median(gids) if gids else None
        positive = sum(d>0 for d in gids)
        costly = [dict(block=b['block'],route=lane,delta_cm=b[lane]['margin_change_cm'])
                  for b in blocks for lane in ROUTES if b[lane]['eligible'] and b[lane]['margin_change_cm'] < -1.30]
        result[f'{slow}_to_{fast}'] = dict(blocks=blocks,complete_blocks=len(valid),positive=positive,
            median_bend_gain_cm=gain,median_interaction_cm=mid,margin_losses=costly,speed=speed,cost_separated=separated,
            follow_up=len(valid)>=3 and 3*positive>=2*len(valid) and gain>delta and mid>delta)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','check-board','run','replay'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--revision')
    parser.add_argument('--binary')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    args = parser.parse_args()
    out = args.out
    file = out/'freeze/protocol.json'
    if args.mode=='freeze':
        plan,old = old_data(args.source)
        file.parent.mkdir()
        write_json(out/'old_scoring.json',old)
        plan.update(order=ORDER,source_base_commit=args.revision,scorer_sha256=digest(Path(__file__)),
                    spatial_source_sha256=digest(Path(__file__).with_name('turn_score.py')),
                    old_protocol_sha256=digest(args.source/'freeze/protocol.json'))
        write_json(file,plan)
        write_json(file.with_name('sha256.json'),{file.name:digest(file)})
        return
    plan = read(file)
    assert digest(file)==read(file.with_name('sha256.json'))[file.name]
    assert plan['scorer_sha256']==digest(Path(__file__)) and plan['spatial_source_sha256']==digest(Path(__file__).with_name('turn_score.py'))
    assert len(plan['order'])==6
    for lane in ROUTES:
        assert len({tuple(t) for block in plan['order'] for route,t in block if route==lane})==6
    client = None
    if args.mode in ('check-board','run'):
        board = board_calendars(args,'--whole-bend-calendars')
        assert board==dict(calendars=plan['calendars'],limits_ms=LIMITS)
        write_json(out/'board_calendars.json',board)
        if args.mode=='check-board':
            return
        import airsim
        client = airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
        assert client.ping()
        args.width,args.direction=plan['geometry']['width_m'],1

    def collect(folder, name, lane, rate):
        args.output = out/folder
        raw = args.output/f'{name}.json'
        failure = args.output/f'{name}.failure.json'
        if client is not None:
            route = plan['routes'][lane]
            prepared = dict(route,gate=Gate(1,route['gate_center'],route['gate_orientation']),
                            bend_period_ms=rate,adoption_audit=True)
            try:
                trial(args,client,lane,False,'reference',name,prepared)
            except Exception as exc:
                write_json(failure,dict(failure=repr(exc)))
        try:
            row = (assess(read(raw),plan,lane,rate) if raw.is_file()
                   else read(failure) if failure.is_file() else dict(failure='missing_attempt'))
        except (ValueError,TypeError,KeyError,AssertionError) as exc:
            row = dict(failure=f'scoring_error: {exc!r}')
        print(name,row.get('counts',row.get('failure')),row.get('space',{}).get('equivalent_cm'),flush=True)
        return row

    preparation = 'repeatability'
    if client is not None:
        (out/preparation).mkdir()
    pilot = [collect(preparation,f'{k:02}',ROUTES[1],100) for k in range(1,5)]
    pairs = [pair(pilot[k],pilot[k+1]) for k in (0,2)]
    ok = all(p['executed'] and p['trajectory_ok'] and p['flight_ok'] for p in pairs) and any(p['eligible'] for p in pairs)
    delta = max([1.,*(abs(p['gain_cm']) for p in pairs if p['eligible'])])
    write_json(out/'repeatability.json',dict(runs=pilot,pairs=pairs,proceed=ok,delta_cm=delta))
    if not ok:
        print('STOP_AT_REPEATABILITY',flush=True)
        return
    formal = dict(delta_cm=delta,order=plan['order'],protocol_sha256=digest(file))
    if client is not None:
        write_json(file.with_name('formal.json'),formal)
        write_json(file.with_name('formal.sha256.json'),{'formal.json':digest(file.with_name('formal.json'))})
        (out/'formal').mkdir()
    else:
        assert read(file.with_name('formal.json'))==formal
        assert read(file.with_name('formal.sha256.json'))['formal.json']==digest(file.with_name('formal.json'))
    runs = {f'{k:02}_{lane}_{rate}':collect('formal',f'{k:02}_{lane}_{rate}',lane,rate)
            for k,block in enumerate(plan['order'],1) for lane,tiers in block for rate in tiers}
    write_json(out/'comparison.json',dict(delta_cm=delta,runs=runs,contrasts=contrasts(runs,plan['order'],delta),
        counts=dict(attempted=len(runs),delivered=sum(bool(v.get('delivery_ok')) for v in runs.values()),
                    scored=sum('equivalent_cm' in v.get('space',{}) for v in runs.values()),
                    crossed_with_clearance=sum(bool(v.get('flight_ok')) for v in runs.values()),
                    statuses=dict(sum((Counter(v.get('counts',{})) for v in runs.values()),Counter())))))


if __name__=='__main__':
    main()
