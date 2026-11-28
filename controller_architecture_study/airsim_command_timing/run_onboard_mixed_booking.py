"""Cross order policy with device reservations using a calibrated three-aircraft flight."""

import argparse
from math import sin
from pathlib import Path
from statistics import median

from .run_onboard_deadline_route import DEADLINE_MS, run_case, scenario
from .run_onboard_mixed_recovery import A, B, C, AMPLITUDES, GATES, OPTIONS, PORT, STEP_MPS, WINDOWS
from .run_onboard_reserved_recovery import CALLS
from .run_onboard_single_pulse import matched
from .run_onboard_stage_recovery import RESERVE_MS
from .run_onboard_value import read, save
from .run_ps_onboard_pair import BOARD_PACKAGE


SHORT, EARLY, LATE = (11, 20000), (6, 12000), (6, 20000)
PROFILES = {
    'roomy': (SHORT, SHORT, SHORT),
    'early_last': (SHORT, SHORT, EARLY),
    'blocked_middle': (SHORT, LATE, SHORT),
    'blocked_last': (SHORT, SHORT, LATE),
    'blocked_both': (SHORT, LATE, LATE),
}
SOFT_SHORT = (11, 18_000, 40_000)
SOFT_LONG = (6, 20_000, 40_000)
URGENT_LONG = (6, 20_000, 34_000)
ARRIVAL_PROFILES = {
    'soft_last': ((SOFT_SHORT, SOFT_SHORT, SOFT_LONG), ''),
    'urgent_last': ((SOFT_SHORT, SOFT_SHORT, URGENT_LONG), ''),
    'urgent_middle': ((SOFT_SHORT, URGENT_LONG, SOFT_SHORT), ''),
    'relaxed_a': ((SOFT_SHORT, SOFT_SHORT, SOFT_LONG), A),
    'relaxed_a_urgent': ((SOFT_SHORT, URGENT_LONG, SOFT_SHORT), A),
}
MID_DEADLINE = {'middle_deadline': ((SOFT_SHORT, SOFT_SHORT, (6, 20_000, 37_000)), '')}
DEMAND_SPEED_MPS = .70
ARMS = ('edf_boundary', 'edf_latest', 'complete_boundary', 'complete_latest', 'static_latest')
STATIC = (A, A, C)
READY_US = 22_000


def audit(report, base, loads, latest, fixed, deferral_budget_us):
    states_ok = all(matched(base['states'][v], report['states'][v])['matched'] for v in AMPLITUDES)
    pulse_ok = all(abs(report['velocity_step'][v]['x_m'] - base['velocity_step'][v]['x_m']) <= .022 and
                   abs(report['velocity_step'][v]['requested_delta_mps'] -
                       report['velocity_step'][v]['observed_delta_mps']) < .05 for v in AMPLITUDES)
    windows = report['windows']
    origin = windows[0]['start_ns']
    phase_ok = (len(windows) == len(WINDOWS) and
                all(abs((w['start_ns'] - origin)/1e6 - t) <= 6. for w, t in zip(windows, WINDOWS)))
    planned = [w['first_candidate'] for w in windows]
    if fixed and planned != list(STATIC):
        raise ValueError('Static arm changed its recipients')
    live = 'deadline_us' in loads[0]
    expected_supply = [live or latest or row['release_us']+row['guard_us'] <= (DEADLINE_MS-RESERVE_MS)*1000
                       for row in loads]
    requests = {r['window']: r for r in report['requests']}
    if len(requests) != len(report['requests']) or {i:v for i,v in enumerate(planned) if v} != {
            i:r['vehicle'] for i,r in requests.items()}:
        raise ValueError('Requested actions do not match the selected recipients')
    adopted = {r['window']: r['vehicle'] for r in report['adopted'].values() if r['on_time']}
    demand = report.get('recovery_demand', {})
    requested = {v: abs(report['velocity_step'][v]['requested_delta_mps']) > .01 for v in AMPLITUDES}
    if live:
        for v in AMPLITUDES:
            p, vel = (report['states'][v][key] for key in ('position', 'velocity'))
            outward = (-1 if p[1] < AMPLITUDES[v]*sin(.6*p[0]) else 1)*vel[1]
            if abs(outward - demand[v]['outward_mps']) > 1e-8 or (outward >= DEMAND_SPEED_MPS) != demand[v]['active']:
                raise ValueError('Board demand differs from the measured outward speed')
    qualified = {v: (not live or requested[v]) and tuple(i for i in sorted(adopted) if adopted[i] == v) in OPTIONS[v]
                 for v in AMPLITUDES}
    background = []
    for w, load in zip(windows, loads):
        booking = w['device_booking']
        begin, end, run_begin, run_end = booking['background']
        start = booking['ready_target_us'] - READY_US
        if (w['announced_windows'][:len(WINDOWS)] != expected_supply or
                booking['claimed'] != bool(latest and w['first_candidate']) or
                booking['background_model'] != load['model'] or booking['release_us'] != start+load['release_us'] or
                not booking['release_us'] <= begin <= run_begin < run_end <= end):
            raise ValueError('Background workload or reservation differs from the frozen setup')
        background.append(dict(model=load['model'], before=booking['ran_before'], claimed=booking['claimed'],
                               forecast=expected_supply[w['window']], finish_ms=(end-start)/1000.,
                               missed40=end > start+40_000,
                               overran_guard=(booking['claimed'] and booking['ran_before'] and
                                              end > booking['protection_limit_us'])))
        if live:
            arrival = booking['arrived_ps_us']
            deadline = start + load['deadline_us']
            required = booking['claimed'] and max(arrival, start+READY_US) + deferral_budget_us + load['guard_us'] > deadline
            if (not booking['decided_ps_us'] <= arrival <= begin or arrival < start+load['release_us'] or
                    booking['deadline_us'] != deadline or booking['deferral_budget_us'] != deferral_budget_us or
                    booking['background_first_required'] != required or
                    (required and not booking['ran_before'])):
                raise ValueError('Runtime arrival or deadline-priority trace does not agree with the input')
            background[-1].update(deadline_ms=load['deadline_us']/1000, lateness_ms=max(0, end-deadline)/1000,
                                  arrival_lag_ms=(arrival-booking['release_us'])/1000,
                                  background_first_required=required,
                                  missed_tentative=bool(w['first_candidate'] and w['window'] not in adopted))
            background[-1]['overran_guard'] &= not required
    return dict(comparable=states_ok and pulse_ok and phase_ok, states_ok=states_ok, pulse_ok=pulse_ok,
                phase_ok=phase_ok, planned=planned, adopted=adopted, successful_rpcs=sum(r['accepted'] for r in requests.values()),
                status={i:r['status'] for i,r in requests.items()}, qualified=qualified, demand=demand,
                demand_matches=sum(demand[v]['active'] == requested[v] for v in demand),
                passes=report['passes'], contacts=report['contacts'], background=background,
                gate3_mm={v: None if g['gate3'] is None else 1000*g['gate3'] for v,g in report['by_gate_m'].items()},
                choose_us=[w['pair_choose_us'] for w in windows if 'pair_choose_us' in w])


def summarize(groups):
    result = {}
    for profile in dict.fromkeys(g['profile'] for g in groups):
        all_groups = [g for g in groups if g['profile'] == profile]
        paired = [g['arms'] for g in all_groups if all(r['comparable'] for r in g['arms'].values())]
        rows = {}
        for arm in ARMS:
            selected = [g[arm] for g in paired]
            times = [t for r in selected for t in r['choose_us']]
            costs = [b['finish_ms'] for r in selected for b in r['background']]
            baseline = {'complete_latest': 'complete_boundary', 'edf_latest': 'edf_boundary'}.get(arm)
            added = [r['background'][w]['finish_ms']-g[baseline]['background'][w]['finish_ms']
                     for r,g in zip(selected, paired) for w in range(len(WINDOWS))
                     if baseline and r['background'][w]['model'] == 6]
            rows[arm] = dict(timely=sum(len(r['adopted']) for r in selected),
                             qualified=sum(sum(r['qualified'].values()) for r in selected),
                             passed=sum(sum(r['passes'].values()) for r in selected),
                             per_vehicle_passes={v: sum(r['passes'][v] for r in selected) for v in AMPLITUDES},
                             background_miss40=sum(b['missed40'] for r in selected for b in r['background']),
                             background_deadline_misses=sum(b.get('lateness_ms', 0) > 0 for r in selected for b in r['background']),
                             background_first=sum(b.get('background_first_required', False) for r in selected for b in r['background']),
                             missed_tentative=sum(b.get('missed_tentative', False) for r in selected for b in r['background']),
                             latest_background_finish_ms=max(costs, default=None),
                             long_background_added_median_ms=median(added) if added else None,
                             max_choose_us=max(times, default=None))
        result[profile] = dict(comparable=len(paired), total=len(all_groups), arms=rows)
    return result


def run(args):
    board = read(args.board_report)
    step = read(args.calibration)['step_mps']
    budgets = {m: board['costs'][str(m)]['guard_us'] for m in (6, 11)}
    cases = (ARRIVAL_PROFILES | MID_DEADLINE) if args.live_arrivals else {name:(loads, '') for name,loads in PROFILES.items()}
    deferral_budget_us = args.deferral_budget_us or int(RESERVE_MS*1000)
    with scenario(PORT, args.output, amplitudes=AMPLITUDES, distances=GATES) as (client, gates):
        save(args.output/'design.json', dict(profiles={p:cases[p][0] for p in args.profiles},
             relaxed={p:cases[p][1] for p in args.profiles}, live_arrivals=args.live_arrivals,
             demand_speed_mps=DEMAND_SPEED_MPS if args.live_arrivals else None,
             deferral_budget_us=deferral_budget_us,
             windows_ms=WINDOWS, options=OPTIONS, static=STATIC, arms=ARMS, repeats=args.repeats,
             pair_step_mps=STEP_MPS, single_step_mps=step, budgets=budgets, ready_us=READY_US,
             deadline_ms=DEADLINE_MS, reserve_ms=RESERVE_MS))
        groups = []
        for rep in range(args.repeats):
            profiles = args.profiles if rep % 2 == 0 else args.profiles[::-1]
            for index, profile in enumerate(profiles):
                jobs, relaxed = cases[profile]
                loads = [dict(model=model, release_us=release, guard_us=budgets[model],
                              **({'deadline_us': deadline[0]} if deadline else {}))
                         for model,release,*deadline in jobs]
                steps = {A:STEP_MPS, B:STEP_MPS, C:step}
                if relaxed:
                    steps[relaxed] = 0.
                shift = (rep+index) % len(ARMS)
                reports = {}
                for arm in ARMS[shift:]+ARMS[:shift]:
                    order, service = arm.split('_')
                    latest = service == 'latest'
                    name = f'r{rep+1}_{profile}_{arm}'
                    report = run_case(args, client, gates, name, policy='fixed', calls=CALLS, reserve=RESERVE_MS,
                        paired_steps=(AMPLITUDES, steps),
                        recovery_schedule=dict(windows=len(WINDOWS), spacing_ms=125, healthy_error_m=[],
                            mixed_recovery=True, fixed_recipients=STATIC if order == 'static' else (),
                            pair_choice='' if order == 'static' else order,
                            device_booking=dict(window_loads=loads, protect=latest, latest_start=latest,
                                live_arrivals=args.live_arrivals, demand_speed_mps=DEMAND_SPEED_MPS,
                                deferral_budget_us=deferral_budget_us)))
                    report['passes'] = {v:r['pass_gates'] for v,r in read(args.output/name/'report.json').items()}
                    reports[arm] = report
                base = reports['edf_boundary']
                arms = {arm:audit(report, base, loads, arm.endswith('latest'), arm.startswith('static'), deferral_budget_us)
                        for arm,report in reports.items()}
                groups.append(dict(rep=rep+1, profile=profile, arms=arms))
                save(args.output/'groups.json', groups)
                save(args.output/'summary.json', summarize(groups))
                print('MIXED_BOOKING', rep+1, profile, {a:(r['comparable'], sum(r['passes'].values()),
                      sum(r['qualified'].values()), len(r['adopted'])) for a,r in arms.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--binary', required=True)
    parser.add_argument('--package', default=BOARD_PACKAGE)
    parser.add_argument('--windows-ip', default='192.168.77.1')
    parser.add_argument('--board', default='axu3egb')
    parser.add_argument('--ssh-hop', default='vitis-vm')
    parser.add_argument('--ssh-bind')
    parser.add_argument('--board-report', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--live-arrivals', action='store_true')
    parser.add_argument('--profiles', nargs='+')
    parser.add_argument('--deferral-budget-us', type=int, help='Optional foreground budget until the DPU is free')
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    choices = ARRIVAL_PROFILES if args.live_arrivals else PROFILES
    args.profiles = args.profiles or tuple(choices)
    available = choices | MID_DEADLINE if args.live_arrivals else choices
    if any(p not in available for p in args.profiles):
        parser.error(f'Allowed profiles for the selected mode: {", ".join(available)}')
    if args.deferral_budget_us is not None and (not args.live_arrivals or not 0 < args.deferral_budget_us <= RESERVE_MS*1000):
        parser.error('Deferral budget requires live arrivals and must fit the full correction budget')
    if args.repeats < 1 or len(args.profiles) != len(set(args.profiles)):
        parser.error('Use positive repeats and distinct load profiles')
    run(args)
