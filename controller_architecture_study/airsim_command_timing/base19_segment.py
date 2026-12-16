"""Freeze and independently audit the Route B three-aircraft segment mechanism trials."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path, PurePosixPath
from shutil import copyfile
from statistics import median

from gate_route import segment_gate_crossing

from .admission_trial_identity import command_base, reconcile
from .fleet24 import check_calendar
from .fullroute_plan import gates, reference, write_json
from .gate3_timing import freeze as freeze_layout
from .large_pool_flight import geometry
from .recovery_slack_trials import declared
from .run_fullroute import read
from .run_single_period_contrast import digest
from .seven_segment.study import select_cuts
from .seven_trials import BUDGET_US, MODELS, ROOT, configure
from .speed_ac_study import table


OLD = ROOT / 'central_45_seven_segment_20261216_001'
OUT = ROOT / 'central_45_base19_risk_segment_20261216_001/segment_design'
PAST_LAYOUT = 'formal_6_plus_C'
ARMS = ('whole', 'wait', 'split', 'yield')
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1),
          (0, 2, 3, 1), (1, 3, 2, 0))
MS = 1_000_000


def risk(case, j):
    if 'position' not in j or 'velocity' not in j:
        return None
    plane = case['vehicles'].index(j['vehicle'])
    layout = case['layouts'][plane]
    start = reference(layout, 0)
    forward = reference(layout, 0, 1)[0]
    t = max(0., (j['position'][0] - start[0]) / forward)
    h = case['gate_times'][plane][2] - t
    e = j['position'][1] - reference(layout, t)[1]
    v = j['velocity'][1] - reference(layout, t, 1)[1] * j['velocity'][0] / forward
    inside = bool(0. <= h <= .75)
    projected = e + min(.15, max(0., h)) * v
    half = case['recovery']['half_width_m']
    return dict(lead_s=float(h), ey_m=float(e), relative_vy_mps=float(v), projected_ey_m=float(projected),
                inside=inside, outward=bool(e*v > 0),
                weight=1 + min(1., max(0., (.50 - half + abs(projected)) / .50)) if inside else 1.)


def release_slot(j):
    return j['vehicle'], j.get('original_release_ms', j['release_ms'])


def prefix_position(visible, start, front):
    if visible is None or start is None:
        return 'missing_timestamps'
    if visible <= start:
        return 'already_ready'
    a, b = (front.get(k, 0) for k in ('api_start_ns', 'api_end_ns'))
    if not 0 < a < b:
        return 'no_prefix'
    if visible <= a:
        return 'before_api'
    return 'during_api' if visible <= b else 'after_api'


def distributions(values):
    if not values:
        return None
    a = sorted(values)
    return dict(n=len(a), min=a[0], median=median(a), p95=a[(95*len(a) + 99)//100 - 1], max=a[-1])


def historical(old, out):
    """Use original requests, first visibility and actual API edges, never old summaries."""
    three = old/'segment_flights'
    rows, checks, phase_lag, delays = [], [], defaultdict(list), []
    three_plan = read(three/'gate3_freeze.json')['rows']
    for plan in three_plan:
        if plan['arm'] != 'yield':
            continue
        case = plan['case']
        jobs = read(three/plan['id']/'result.json')['requests']
        slots = {release_slot(j): j for j in jobs}
        phase = case['initial_phase_ms'][1]
        for lead in (j for j in jobs if j['vehicle'] == 'Drone1'):
            peer = slots.get(('Drone2', lead['release_ms'] + phase), {})
            start, visible = lead.get('dpu_start_ns'), peer.get('visible_ns')
            if start is None or visible is None:
                continue
            phase_lag[str(phase)].append((visible - start) / 1000)
            delays.append((visible - peer['release_ns']) / 1000)
            lr, sr = risk(case, lead), risk(case, peer)
            front = lead.get('dpu_segments', [{}])[0]
            arrival = prefix_position(visible, start, front)
            evidence = dict(trial=plan['id'], long_slot=release_slot(lead), short_slot=release_slot(peer),
                            long_start_ns=start, short_visible_ns=visible, front=front,
                            short_minus_start_us=(visible-start)/1000, arrival=arrival,
                            ready_count=lead.get('ready_count'), long_risk=lr, short_risk=sr)
            check = lead.get('segment_yield_check')
            if check:
                checks.append(dict(evidence, check=check))
            if sr and sr['inside']:
                rows.append(evidence)
    formal = old/'formal'
    formal_rows = read(formal/'gate3_freeze.json')['rows']
    overlaps, nearest = [], []
    tail = next(c for c in select_cuts(old) if c['model'] == 22)
    short_service = read(old/'runtime/seven_profile.json')['costs']['19']['service_us'] + 80
    for plan in (p for p in formal_rows if p['arm'] == 'C'):
        jobs = read(formal/plan['id']/'result.json')['requests']
        heads = sorted((j for j in jobs if j.get('dpu_api_start_ns') and j.get('inferred_model') in (16, 22)),
                       key=lambda j: j['dpu_api_start_ns'])
        starts = [j['dpu_api_start_ns'] for j in heads]
        for s in jobs:
            if s.get('inferred_model') != 19 or 'visible_ns' not in s:
                continue
            sr = risk(plan['case'], s)
            if sr and sr['inside'] and sr['outward']:
                nearest.append(dict(trial=plan['id'], slot=release_slot(s), **sr))
            k = bisect_right(starts, s['visible_ns']) - 1
            if k < 0:
                continue
            lead = heads[k]
            if s['vehicle'] != lead['vehicle'] and starts[k] < s['visible_ns'] <= lead['dpu_api_end_ns']:
                overlaps.append(dict(trial=plan['id'], long_model=lead['inferred_model'],
                                     long_slot=release_slot(lead), short_slot=release_slot(s),
                                     long_api_offset_us=(s['visible_ns'] - starts[k])/1000,
                                     short_risk=sr, long_risk=risk(plan['case'], lead)))
    closest = sorted(nearest, key=lambda x: abs(x['projected_ey_m']), reverse=True)
    example = next(x for x in nearest if x['trial'] == PAST_LAYOUT and x['slot'] == ('Drone3', 10268))
    def gain(w):
        return w*tail['tail_us'] - (short_service + tail['resumed_us'] - tail['tail_us'])
    summary = dict(checks=len(checks), true_prefix=sum(x['arrival'] == 'during_api' for x in checks),
                   reported_prefix=sum(x['check']['new_during_prefix'] for x in checks),
                   prefix_in_risk=sum(x['arrival'] == 'during_api' and x['short_risk']['inside'] for x in checks),
                   both_fit=sum(x['check']['continue_fits'] and x['check']['insert_fits'] for x in checks),
                   reported_gain_us=dict(Counter(str(x['check']['benefit_us']) for x in checks)),
                   gate_candidates=len(rows), gate_arrivals=dict(Counter(x['arrival'] for x in rows)),
                   historical_45_whole_api_overlaps=len(overlaps),
                   historic_45_overlap_short_outward=sum(bool(x['short_risk'] and x['short_risk']['inside']
                       and x['short_risk']['outward']) for x in overlaps),
                   phase_delta_us={k: distributions(a) for k, a in phase_lag.items()},
                   visible_after_release_us=distributions(delays),
                   quote=dict(tail=tail, short_service_us=short_service, gain_equal_us=gain(1),
                              gain_at_1p5_us=gain(1.5), projected_threshold_m=(300-gain(1))*.50/tail['tail_us']),
                   layout_example=example)
    write_json(out/'historical.json', dict(summary=summary, three_gate_windows=rows, three_checks=checks,
               prior_45_whole_api_overlaps=overlaps, strongest_short_outward=closest[:24]))
    return summary


def make_scene(old, direction, swapped, initial_change):
    previous = read(old/'formal/gate3_freeze.json')['rows']
    source = next(r for r in previous if r['id'] == PAST_LAYOUT)
    c = deepcopy(source['case'])
    # Old Drone3 reached its third gate 823 ms after Drone1. Drone2 is the background lane.
    roster = (2, 0, 1) if swapped else (0, 2, 1)
    for key in ('layouts', 'bends', 'gate_times', 'score_spans_m', 'initial_offsets'):
        c[key] = [c[key][i] for i in roster]
    for layout in c['layouts']:
        for seg in layout['segments']:
            seg['coefficients'][1] = [direction*v for v in seg['coefficients'][1]]
    long, short = (1, 0) if swapped else (0, 1)
    # Freeze mild initial variation on the held-out scenes; identical within each cross-over.
    c['initial_offsets'][short][0] += initial_change
    c['initial_offsets'] = [[direction*x for x in offsets] for offsets in c['initial_offsets']]
    c['direction'] *= direction
    c['vehicles'] = ['Drone1', 'Drone2', 'Drone3']
    c['offsets'] = [[0., y, 0.] for y in (-66., -2., 62.)]
    c.pop('gate_risk', None)
    signal = [[t, [x, direction*y, z]] for t, (x, y, z) in source['wind']]
    return c, (long, short), signal, geometry(c)


def plan_rows(old, stage, profile, cuts, phases, prediction_us):
    formal = stage == 'formal'
    rows = []
    models = {c['model'] for c in cuts}
    for block, phase in enumerate(phases, 1):
        mirror = (1, -1, 1, -1, 1, -1)[block-1]
        swap = (False, True, True, False, False, True)[block-1]
        long_model = 22 if not formal or block in (1, 2, 4, 6) or 16 not in models else 16
        change = (-.012, -.012, .009, .009, .021, .021)[block-1] if formal else 0.
        case, (lead, peer), signal, spatial = make_scene(old, mirror, swap, change)
        # The short release grid is invariant. Only the launch phase of the long lane changes.
        case['initial_phase_ms'] = [0, 0, 38]
        case['initial_phase_ms'][peer] = 10268 % 113
        case['initial_phase_ms'][lead] = (10268-phase) % 113
        slots = [10155, 10268, 10381]
        jobs = table(case, [(113, 19)]*3)
        for job in jobs:
            if job['priority'] == lead and job['release_ms'] + phase in slots:
                job['model'] = long_model
        case, jobs = declared(case, jobs, 'static')
        case['api_budget_us'] = BUDGET_US
        case.update(fixed_order_calendar=True, isolated_trial=True)
        windows = [dict(long=[case['vehicles'][lead], t-phase], short=[case['vehicles'][peer], t]) for t in slots]
        indexed = {release_slot(j): j for j in jobs}
        if (any(indexed[tuple(x['long'])]['model'] != long_model or indexed[tuple(x['short'])]['model'] != 19
                for x in windows) or not check_calendar(jobs, profile, BUDGET_US)['feasible']):
            raise ValueError(f'{stage} block {block} did not pass the whole-network calendar')
        for order, arm_id in enumerate(ORDERS[block-1], 1):
            arm = ARMS[arm_id]
            c = configure(case, jobs)
            c['recovery'].update(base19=True, midpoint_ms=65, segment_mode=arm, segments=cuts,
                segment_mechanism=arm != 'whole', segment_shadow=arm == 'whole', segment_guard_us=350,
                segment_ready_prediction_us=prediction_us, segment_window_start_us=(slots[0]-phase)*1000,
                segment_window_end_us=(slots[-1]-phase+24)*1000)
            rows.append(dict(id=f'{stage}_{block:02d}_{arm}', batch=stage, arm=arm, order=order, block=block,
                             case=c, jobs=jobs, wind=signal, windows=windows, mirror=mirror, roles_swapped=swap,
                             phase_ms=phase, long_model=long_model, geometry=spatial, scope='fixed_cut_mechanism'))
        if formal and block in (1, 4):
            baseline = next(r for r in reversed(rows) if r['arm'] == 'whole')
            rows.append(dict(baseline, id=baseline['id']+'_repeat', order=5, repeat_of=baseline['id']))
    return rows


def gate_times(case, tracks, origin):
    result = {}
    for i, v in enumerate(case['vehicles']):
        lane = [x for x in tracks.get(v, []) if x['host_ns'] >= origin]
        records = {}
        for gate in list(gates(case, i))[2:4]:
            for a, b in zip(lane, lane[1:]):
                crossing = segment_gate_crossing(a['position'], b['position'], gate)
                if crossing is None:
                    continue
                # This is a host-clock bracket around a geometric crossing, not a physics tick.
                distance = sum((x-y)**2 for x, y in zip(a['position'], b['position']))**.5
                fraction = sum((x-y)**2 for x, y in zip(a['position'], crossing.point))**.5 / distance
                lo, hi = a.get('host_begin_ns', a['host_ns']), b.get('host_end_ns', b['host_ns'])
                bar, body = case['bar_m']/2, case['body_plus_margin_m']
                width = case.get('gate_widths', {}).get(v, {}).get(str(gate.index), case['width_m'])
                records[str(gate.index)] = dict(relative_ns=a['host_ns']-origin+round(fraction*(b['host_ns']-a['host_ns'])),
                    bracket_ns=[lo-origin, hi-origin], margin_cm=100*(min(width/2-bar-abs(crossing.lateral_offset),
                    case['height_m']/2-bar-abs(crossing.vertical_offset))-body))
                break
        result[v] = records
    return result


def aircraft_stamp(job, event, previous, origin, gate, start_clock):
    fields = ('tag', 'wire_id', 'status', 'model', 'inferred_model', 'sample_adopted_id', 'release_ns',
              'input_begin_ns', 'input_end_ns', 'visible_ns', 'ready_ns', 'dispatch_ns', 'dpu_start_ns',
              'dpu_api_start_ns', 'dpu_api_end_ns', 'dpu_done_ns', 'command_send_ns', 'receipt_ns', 'cutoff_ns', 'dpu_run_us')
    report = {k: job[k] for k in fields if k in job}
    sample = job.get('sample_server_ns')
    report['sample_relative_ns'] = sample-origin if sample else None
    report['gate3'] = gate.get('3')
    report['gate4'] = gate.get('4')
    if not event or not sample:
        return dict(report, on_time=False, adoption='missing_causal_event')
    received, taken, adopted = (event[k] for k in ('received_ns', 'taken_ns', 'adopted_ns'))
    age = adopted-sample
    relative = adopted-origin
    from_release = relative-job['release_ns']
    hold = adopted-previous['adopted_ns'] if previous else None
    input_end = job.get('input_end_ns')
    checks = dict(sample_age=0 <= age <= 36*MS, release_to_adopt=0 <= from_release <= 55*MS,
                  cutoff=relative <= job['cutoff_ns'] and adopted <= event['expires_ns'],
                  input_deadline=input_end is not None and 0 <= input_end-job['release_ns'] <= 24*MS,
                  previous_hold=hold is None or 0 <= hold <= 250*MS)
    route_frame = event.get('adopted_route_frame')
    origin_frame = start_clock.get('physics_origin_frame', {}).get(job['vehicle'])
    if route_frame is None and origin_frame is not None and 'adopted_frame' in event:
        route_frame = event['adopted_frame']-origin_frame
    return dict(report, on_time=all(checks.values()) and job['status'] == 'adopted', checks=checks,
                adoption='confirmed', received_relative_ns=received-origin, taken_relative_ns=taken-origin,
                adopted_relative_ns=relative, adopted_route_frame=route_frame, sample_to_adopt_us=age/1000,
                release_to_adopt_us=from_release/1000, previous_hold_us=hold/1000 if hold is not None else None,
                adopt_to_gate3_us=(gate['3']['relative_ns']-relative)/1000 if '3' in gate else None)


def audit_flight(stage, plan):
    folder = stage/plan['id']
    marker = stage/'positions'/f"{plan['id']}.json"
    rec = read(marker) if marker.is_file() else {}
    out = dict(id=plan['id'], arm=plan['arm'], block=plan['block'], order=plan['order'],
               repeat_of=plan.get('repeat_of'), phase_ms=plan['phase_ms'], long_model=plan['long_model'],
               attempt=rec.get('state', 'unattempted'), windows=[])
    needed = ('config.json', 'result.json', 'adoption_wire.json', 'start_clock.json')
    absent = [n for n in needed if not (folder/n).is_file()]
    problem = f'missing {", ".join(absent)}' if absent else None
    if problem is None:
        cfg, raw, journal, clock = (read(folder/name) for name in needed)
        origin = raw.get('server_origin_ns')
        nonce = rec.get('nonce')
        span = raw.get('trial_command_span', 8192)
        frozen_sig = [(release_slot(j), j['model']) for j in plan['jobs']]
        if (not nonce or any(x.get('trial_id') != nonce for x in (cfg, raw, clock)) or
                origin != clock.get('release_origin_ns') or cfg.get('trial_command_base') != command_base(nonce, span)):
            problem = 'trial identity, command namespace or origin mismatch'
        elif ([(release_slot(j), j['model']) for j in cfg['jobs']] != frozen_sig or
              [(release_slot(j), j['model']) for j in raw['requests']] != frozen_sig):
            problem = 'raw or configured release/model table differs from frozen slots'
        elif cfg['joint18']['recovery'] != plan['case']['recovery'] or cfg['layouts'] != plan['case']['layouts']:
            problem = 'raw configuration differs from frozen recovery or layouts'
    if problem:
        out.update(error=problem, windows=[dict(w, first_gate='flight_evidence_unavailable') for w in plan['windows']])
        return out
    books, issues = reconcile(raw, journal, nonce, origin, cfg['trial_command_base'])
    confirmed = {v: {e['id']: e for e in book['events']} for v, book in books.items()}
    tracks = read(folder/'tracks.json') if (folder/'tracks.json').is_file() else {}
    contacts = read(folder/'contact.json')['events'] if (folder/'contact.json').is_file() else None
    crossing = gate_times(plan['case'], tracks, origin)
    slots = {release_slot(j): j for j in raw['requests']}
    by_vehicle = defaultdict(list)
    for key, job in slots.items():
        by_vehicle[key[0]].append(key)
    stamps = {}
    for key, job in slots.items():
        book = confirmed[job['vehicle']]
        stamp = aircraft_stamp(job, book.get(job['tag']), book.get(job.get('sample_adopted_id')),
                               origin, crossing[job['vehicle']], clock)
        stamps[key] = stamp
    out.update(clock_consistent=raw['clock_consistent'], clock_bracket_us=(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])/1000,
               resume_offset_us=(clock['resumed_ns']-origin)/1000 if clock.get('resumed_ns') else None,
               dpu_us=raw['dpu_us'], budget_us=cfg['budget_us'], issues=issues,
               statuses=Counter(j['status'] for j in raw['requests']),
               on_time=sum(t['on_time'] for t in stamps.values()), planned=len(slots),
               engine_contacts=contacts, clock_route_start_error_us=(clock['resumed_ns']-clock['requested_resume_ns'])/1000
               if clock.get('resumed_ns') else None)
    for w in plan['windows']:
        keys = [tuple(w['long']), tuple(w['short'])]
        lead, peer = (slots[k] for k in keys)
        long_stamp, short_stamp = (stamps[k] for k in keys)
        next_stamps = [stamps[by_vehicle[v][i+1]] if (i := by_vehicle[v].index((v, t)))+1 < len(by_vehicle[v]) else None
                       for v, t in keys]
        parts = lead.get('dpu_segments', [])
        front, tail = parts if len(parts) == 2 else ({}, {})
        check = lead.get('segment_yield_check', {})
        probe = lead.get('segment_probe', {})
        wait = lead.get('segment_wait', {})
        lr, sr = risk(plan['case'], lead), risk(plan['case'], peer)
        start = probe.get('at_ns', lead.get('dpu_start_ns'))
        visible = peer.get('visible_ns')
        arrival = prefix_position(visible, start, front)
        risk_higher = bool(sr and lr and sr['inside'] and sr['outward'] and sr['weight'] > lr['weight'])
        authorized_cut = next((c['cut'] for c in plan['case']['recovery']['segments'] if c['model'] == plan['long_model']), None)
        linked = (lead.get('segment_peer') == peer['tag'] and peer.get('segment_peer_of') == lead['tag'])
        completed = all(front.get(x) and tail.get(x) for x in ('api_start_ns', 'api_end_ns'))
        recovered = bool(completed and lead.get('segment_cut') == authorized_cut and lead.get('segment_code') == 0)
        chain = bool(recovered and linked and front['api_end_ns'] <= peer.get('dpu_api_start_ns', 0) <
                     peer.get('dpu_api_end_ns', 0) <= tail['api_start_ns'])
        suffix_ok = bool(next_stamps and all(t and t['on_time'] for t in next_stamps))
        adopted = long_stamp['on_time'] and short_stamp['on_time'] and suffix_ok and raw['clock_consistent']
        both_orders = bool(check.get('continue_fits') and check.get('insert_fits'))
        passes_gain = (check.get('benefit_us', 0) > 300 or bool(check.get('insert_fits') and not check.get('continue_fits')))
        one_ready = probe.get('one_ready', lead.get('ready_count') == 1 if 'ready_count' in lead else None)
        cut_entered = bool(front.get('api_start_ns'))
        if lead.get('inferred_model') != plan['long_model'] or peer.get('inferred_model') != 19:
            first = 'models_not_executed'
        elif arrival == 'already_ready':
            first = 'already_ready_ordinary_order'
        elif not one_ready:
            first = 'not_one_ready_or_not_observed'
        elif plan['arm'] in ('whole', 'wait'):
            first = 'whole_reference'
        elif probe and probe.get('peer') != peer['tag']:
            first = 'different_probe_peer'
        elif not probe.get('prediction') and not cut_entered:
            first = 'prediction_miss_or_unobserved'
        elif not cut_entered:
            first = 'cut_not_entered'
        elif arrival != 'during_api':
            first = arrival
        elif not risk_higher:
            first = 'peer_risk_not_higher'
        elif plan['arm'] == 'split':
            first = 'continuous_split_control'
        elif check.get('not_ready_or_stale') or check.get('peer') != peer['tag']:
            first = 'boundary_unmatched_or_stale'
        elif not check.get('insert_fits'):
            first = 'insertion_deadline_or_suffix'
        elif not passes_gain:
            first = 'gain_below_threshold'
        elif not chain:
            first = 'no_execution_or_bad_recovery'
        elif not adopted:
            first = 'adoption_or_successor_miss'
        else:
            first = 'qualified_mechanism_yield'
        out['windows'].append(dict(w, first_gate=first, long_risk=lr, short_risk=sr, one_ready=one_ready,
            risk_higher=risk_higher, actual_arrival=arrival, probe=probe, wait=wait, check=check,
            phase_from_long_start_us=(visible-start)/1000 if visible is not None and start is not None else None,
            short_ready_delay_us=(visible-peer['release_ns'])/1000 if visible is not None else None,
            front_fraction=(visible-front['api_start_ns'])/(front['api_end_ns']-front['api_start_ns'])
                if arrival == 'during_api' else None,
            short_first_whole=(bool(wait.get('peer_first')) or arrival == 'already_ready') and
                peer.get('dpu_start_ns', float('inf')) < lead.get('dpu_start_ns', 0) and not front,
            cut=lead.get('segment_cut'), authorized_cut=authorized_cut, cut_entered=cut_entered, parts=parts,
            recovered=recovered, actual_yield=chain, both_orders_fit=both_orders, passes_gain=passes_gain,
            both_and_successors_on_time=adopted, long_event=long_stamp, short_event=short_stamp, next_base=next_stamps))
    return out


def compare(ref, treatment):
    assert ref['long'] == treatment['long'] and ref['short'] == treatment['short'], 'different planned slot'
    comparison = dict(reference_class=ref['first_gate'], treatment_class=treatment['first_gate'])
    for role, sign in (('short', -1), ('long', 1)):
        a, b = (w.get(role+'_event', {}) for w in (ref, treatment))
        delta = {}
        for k in ('sample_to_adopt_us', 'release_to_adopt_us', 'adopt_to_gate3_us', 'adopted_route_frame',
                  'dpu_done_ns', 'taken_relative_ns', 'received_relative_ns', 'adopted_relative_ns'):
            x, y = a.get(k), b.get(k)
            if x is not None and y is not None:
                delta[k.replace('_ns', '_us')] = sign*(y-x)/(1000 if k.endswith('_ns') else 1)
        for gate in ('gate3', 'gate4'):
            if a.get(gate) and b.get(gate):
                delta[gate+'_margin_change_cm'] = b[gate]['margin_cm']-a[gate]['margin_cm']
        delta['causal_adoptions_both'] = a.get('adoption') == b.get('adoption') == 'confirmed'
        delta['on_time_both'] = bool(a.get('on_time') and b.get('on_time'))
        comparison[role+('_earlier' if role == 'short' else '_later')] = delta
    return comparison


def audit(stage, *, save=True):
    protocol = read(stage/'gate3_freeze.json')
    rows = [audit_flight(stage, row) for row in protocol['rows']]
    cases = {(q['block'], q['arm']): q for q in rows if not q['repeat_of']}
    pairs, repeats = [], []
    for q in rows:
        if q['repeat_of']:
            base = cases[q['block'], q['arm']]
            repeats.extend(dict(block=q['block'], flight=q['id'], long=w['long'], short=w['short'], **compare(a, w))
                           for a, w in zip(base['windows'], q['windows'], strict=True))
        elif q['arm'] == 'yield':
            for arm in ('whole', 'wait', 'split'):
                base = cases[q['block'], arm]
                pairs.extend(dict(block=q['block'], reference=arm, flight=q['id'], long=w['long'], short=w['short'],
                    clock_bracket_sum_us=q['clock_bracket_us']+base['clock_bracket_us']
                        if 'clock_bracket_us' in q and 'clock_bracket_us' in base else None,
                    resume_difference_us=q['resume_offset_us']-base['resume_offset_us']
                        if q.get('resume_offset_us') is not None and base.get('resume_offset_us') is not None else None,
                    **compare(a, w)) for a, w in zip(base['windows'], q['windows'], strict=True))
    controls = {}
    for arm in ARMS:
        core = [r for r in rows if r['arm'] == arm and not r['repeat_of']]
        windows = [w for r in core for w in r['windows']]
        controls[arm] = dict(flights=len(core), attempts=Counter(r['attempt'] for r in core), windows=len(windows),
            first_gate=Counter(w['first_gate'] for w in windows), one_ready=sum(w.get('one_ready') is True for w in windows),
            prediction_matched_probe=sum(w.get('probe', {}).get('prediction') is True for w in windows),
            prefix=sum(w.get('actual_arrival') == 'during_api' for w in windows),
            prefix_and_higher_risk=sum(w.get('actual_arrival') == 'during_api' and w.get('risk_higher', False) for w in windows),
            split_executed=sum(w.get('cut_entered', False) for w in windows),
            whole_short_first=sum(w.get('short_first_whole', False) for w in windows),
            recovered=sum(w.get('recovered', False) for w in windows),
            actual_yield=sum(w.get('actual_yield', False) for w in windows),
            qualified=sum(w['first_gate'] == 'qualified_mechanism_yield' for w in windows),
            executed_wait_us=distributions([(w['wait']['end_ns']-w['wait']['begin_ns'])/1000
                                          for w in windows if w.get('wait')]),
            dpu_us=distributions([r['dpu_us'] for r in core if 'dpu_us' in r]))
    repeat_noise = {role: distributions([abs(p[role]['sample_to_adopt_us']) for p in repeats
                                        if 'sample_to_adopt_us' in p[role]])
                    for role in ('short_earlier', 'long_later')}
    pair_stats = {}
    for arm in ('whole', 'wait', 'split'):
        matched = [p for p in pairs if p['reference'] == arm]
        pair_stats[arm] = {role: dict(
            sample_to_adopt_us=distributions([p[role]['sample_to_adopt_us'] for p in matched if p[role]['on_time_both']]),
            frame_pairs=sum('adopted_route_frame' in p[role] for p in matched),
            at_least_one_frame=sum(p[role].get('adopted_route_frame', 0) >= 1 for p in matched),
            beyond_observed_repeat_noise=sum(p[role].get('sample_to_adopt_us', 0) > repeat_noise[role]['max']
                for p in matched if repeat_noise[role] is not None and p[role]['on_time_both']))
            for role in ('short_earlier', 'long_later')}
    report = dict(stage=protocol['stage'], freeze_sha256=digest(stage/'gate3_freeze.json'), rows=rows, arms=controls,
                  pairs=pairs, pairs_by_reference=pair_stats, repeats=repeats, repeat_absolute_us=repeat_noise,
                  measure='Positive short values are earlier; positive long values are later. '
                          'Gate-relative lead uses the inverse sign. Frame comparison requires origin-aligned telemetry.')
    if save:
        write_json(stage/'segment_audit.json', report)
    return report


def development_selection(folders):
    candidates = []
    for stage in folders:
        report = audit(stage, save=False)
        plans = {r['id']: r for r in read(stage/'gate3_freeze.json')['rows']}
        if any(r['attempt'] not in ('failed', 'not_admitted', 'complete', 'interrupted') for r in report['rows']):
            raise ValueError(f'{stage}: all development first positions must be registered before selection')
        for row in (r for r in report['rows'] if r['arm'] == 'yield'):
            # Selection uses only coverage and feasibility. No adoption latency or gate clearance enters this score.
            continuous = next(r for r in report['rows'] if r['arm'] == 'split' and r['block'] == row['block'])
            windows = row['windows'] + continuous['windows']
            hit = [w for w in windows if w.get('actual_arrival') == 'during_api']
            candidates.append(dict(stage=stage.name, block=row['block'], phase_ms=row['phase_ms'],
                prediction_us=plans[row['id']]['case']['recovery']['segment_ready_prediction_us'],
                risk_and_legal=sum(w.get('risk_higher', False) and w.get('check', {}).get('insert_fits', False) for w in hit),
                new_at_risk=sum(w.get('risk_higher', False) for w in hit),
                legal=sum(w.get('check', {}).get('insert_fits', False) for w in hit), prefix=len(hit),
                middle_error=median(abs(w['front_fraction']-.5) for w in hit) if hit else 1.,
                ready_delay_us=distributions([w['short_ready_delay_us'] for w in windows
                                              if w.get('short_ready_delay_us') is not None])))
    ranked = sorted(candidates, key=lambda c: (-c['risk_and_legal'], -c['new_at_risk'], -c['legal'], -c['prefix'],
                    c['middle_error'], abs(c['phase_ms']-1), c['stage'], c['block']))
    return dict(chosen=ranked[0], ranked=ranked, zero_prefix_fallback=not any(c['prefix'] for c in ranked))


def validate_plan(rows, formal=False):
    groups = defaultdict(list)
    for row in rows:
        if not row.get('repeat_of'):
            groups[row['block']].append(row)
    assert not formal or len(groups) == 6
    assert len({r['id'] for r in rows}) == len(rows)
    for group in groups.values():
        assert {q['arm'] for q in group} == set(ARMS) and len(group) == 4
        first = group[0]
        for q in group:
            assert all(q[k] == first[k] for k in ('jobs', 'wind', 'windows'))
            for k, value in first['case'].items():
                if k != 'recovery':
                    assert q['case'][k] == value
            for k, value in first['case']['recovery'].items():
                if k not in ('segment_mode', 'segment_mechanism', 'segment_shadow'):
                    assert q['case']['recovery'][k] == value
            assert len(q['jobs']) == len({release_slot(j) for j in q['jobs']}) and not any(j.get('optional') for j in q['jobs'])
            assert all(w['long'][1] <= w['short'][1] for w in q['windows'])
            l, s = (q['case']['vehicles'].index(q['windows'][0][k][0]) for k in ('long', 'short'))
            assert q['case']['gate_times'][s][2] - q['case']['gate_times'][l][2] > .75
    if formal:
        assert Counter(q[0]['mirror'] for q in groups.values()) == {1: 3, -1: 3}
        assert Counter(q[0]['roles_swapped'] for q in groups.values()) == {True: 3, False: 3}


def bind(out, rows, stage, profile, cuts, binary, board_binary, manifest_paths, plugin_hash, selection=None):
    target = out/stage
    if target.exists():
        raise FileExistsError(target)
    validate_plan(rows, formal=stage == 'formal')
    if PurePosixPath(board_binary).name != 'ps_central_admission' or not board_binary.startswith('/home/root/route_b_sched_'):
        raise ValueError('use a fresh Route B deployment path accepted by run_large_pool.ps1')
    binary_hash = digest(binary)
    manifests = {p.name: digest(p) for p in manifest_paths}
    if not manifests or len(manifests) != len(manifest_paths):
        raise ValueError('provide uniquely named model/cut release manifests')
    if len(plugin_hash) != 64 or any(c not in '0123456789abcdef' for c in plugin_hash):
        raise ValueError('invalid AirSim plugin SHA-256')
    rt = target/'runtime'
    arm = rt/'arm_resources'
    arm.mkdir(parents=True)
    copyfile(binary, arm/'ps_central_admission')
    (arm/'SHA256SUMS.txt').write_text(f'{binary_hash}  ps_central_admission\n', encoding='ascii')
    (rt/'board_binary.txt').write_text(board_binary+'\n', encoding='ascii')
    (rt/'model_evidence').mkdir()
    for p in manifest_paths:
        copyfile(p, rt/'model_evidence'/p.name)
    write_json(rt/'segment_profile_input.json', profile)
    freeze_layout(target, rows, stage, 0, profile_path=rt/'segment_profile_input.json',
                  time_joint=True, base19_segment=True, segmentation_enabled=True, qualified_cuts=cuts,
                  binary_sha256=binary_hash, board_binary=board_binary, plugin_sha256=plugin_hash,
                  model_manifest_sha256=manifests, segment_module_sha256=digest(Path(__file__)),
                  selection=selection)
    settings = read(target/'sim_model16.json')
    for v, offset in zip(rows[0]['case']['vehicles'], rows[0]['case']['offsets']):
        settings['Vehicles'][v].update(zip('XYZ', offset))
    write_json(target/'sim_model16.json', settings)
    (rt/'sim_config.sha256').write_text(digest(target/'sim_model16.json')+'\n', encoding='ascii')


def verify(stage):
    f = read(stage/'gate3_freeze.json')
    validate_plan(f['rows'], f['stage'] == 'formal')
    rt = stage/'runtime'
    fixed = {stage/'profile/profile.json': f['profile_sha256'],
             rt/'arm_resources/ps_central_admission': f['binary_sha256'], Path(__file__): f['segment_module_sha256']}
    fixed.update({Path(__file__).with_name(k): v for k, v in f['source_sha256'].items()})
    fixed.update({rt/'model_evidence'/k: v for k, v in f['model_manifest_sha256'].items()})
    fixed[stage/'sim_model16.json'] = (rt/'sim_config.sha256').read_text(encoding='ascii').strip()
    if any(digest(path) != wanted for path, wanted in fixed.items()):
        raise ValueError('frozen experiment inputs changed')
    if (rt/'board_binary.txt').read_text(encoding='ascii').strip() != f['board_binary']:
        raise ValueError('configured deployment changed')
    return f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('review', 'prepare-development', 'freeze-formal', 'verify', 'audit'))
    p.add_argument('--old', type=Path, default=OLD)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--stage', choices=('development', 'development2', 'formal'), default='formal')
    p.add_argument('--profile', type=Path)
    p.add_argument('--cut-evidence', type=Path, help='Root containing segmentation/probe_summary.json')
    p.add_argument('--binary', type=Path)
    p.add_argument('--board-binary')
    p.add_argument('--model-manifest', type=Path, action='append', default=[])
    p.add_argument('--plugin-sha256')
    p.add_argument('--ready-us', type=int)
    a = p.parse_args()
    out, old = a.out, a.old
    if a.action in ('verify', 'audit'):
        stage = out/a.stage
        if a.action == 'verify':
            print(stage, len(verify(stage)['rows']), 'positions verified')
        else:
            print(audit(stage)['arms'])
        return
    if a.action == 'freeze-formal':
        folders = [out/name for name in ('development', 'development2') if (out/name/'gate3_freeze.json').is_file()]
        if not folders:
            p.error('freeze development first')
        initial = verify(folders[0])
        for folder in folders[1:]:
            second = verify(folder)
            for key in ('binary_sha256', 'board_binary', 'profile_sha256', 'model_manifest_sha256', 'plugin_sha256', 'qualified_cuts'):
                if second[key] != initial[key]:
                    raise ValueError(f'development runtime changed: {key}')
        selected = development_selection(folders)
        picked = selected['chosen']
        stage = folders[0]
        profile = read(stage/'profile/profile.json')
        cuts = initial['qualified_cuts']
        rows = plan_rows(old, 'formal', profile, cuts, [picked['phase_ms']]*6, picked['prediction_us'])
        bind(out, rows, 'formal', profile, cuts, stage/'runtime/arm_resources/ps_central_admission',
             initial['board_binary'], [stage/'runtime/model_evidence'/k for k in initial['model_manifest_sha256']],
             initial['plugin_sha256'], selection=selected)
        print(out/'formal', len(rows), 'positions frozen')
        return
    profile = read(a.profile or old/'runtime/seven_profile.json')
    if not profile.get('seven_models') or set(profile['allowed_models']) != set(MODELS):
        p.error('profile must contain the seven-model whitelist')
    if profile['default_model'] != 16:
        p.error('the seven-model feature normalizer must stay on model 16')
    cuts = select_cuts(a.cut_evidence or old)
    if not any(c['model'] == 22 for c in cuts):
        p.error('the directed experiment needs a validated model 22 cut')
    out.mkdir(parents=True, exist_ok=True)
    history = historical(old, out) if a.action == 'review' or not (out/'historical.json').exists() else read(out/'historical.json')['summary']
    prediction = a.ready_us if a.ready_us is not None else round(history['visible_after_release_us']['median'])
    phases = [0, 1, 2, 3, 4]
    if a.action == 'review':
        dev = plan_rows(old, 'development', profile, cuts, phases, prediction)
        formal = plan_rows(old, 'formal', profile, cuts, [1]*6, prediction)
        validate_plan(dev)
        validate_plan(formal, formal=True)
        write_json(out/'preview.json', dict(kind='offline_preview_only', development=dev, formal_placeholder=formal,
                                          cuts=cuts, history='historical.json'))
        print(history)
        return
    if a.stage not in ('development', 'development2') or not all((a.binary, a.board_binary, a.plugin_sha256, a.model_manifest)):
        p.error('select a development stage and supply the ARM binary, deployment path, plugin SHA and model manifests')
    selected = None
    if a.stage == 'development2':
        selected = development_selection([out/'development'])
        picked = selected['chosen']
        phases = list(range(max(0, picked['phase_ms']-1), max(0, picked['phase_ms']-1)+5))
        if a.ready_us is None and picked['ready_delay_us']:
            prediction = round(picked['ready_delay_us']['median'])
    if not 0 <= prediction <= 24000:
        p.error('the visible-after-release predictor must be in the 24 ms input window')
    rows = plan_rows(old, a.stage, profile, cuts, phases, prediction)
    bind(out, rows, a.stage, profile, cuts, a.binary, a.board_binary, a.model_manifest,
         a.plugin_sha256.lower(), selection=selected)
    print(out/a.stage, len(rows), 'positions frozen')


if __name__ == '__main__':
    main()
