"""Cross order policy with device reservations using a calibrated three-aircraft flight."""

import argparse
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
ARMS = ('edf_boundary', 'edf_latest', 'complete_boundary', 'complete_latest', 'static_latest')
STATIC = (A, A, C)
READY_US = 22_000


def audit(report, base, loads, latest, fixed):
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
    expected_supply = [latest or row['release_us']+row['guard_us'] <= (DEADLINE_MS-RESERVE_MS)*1000 for row in loads]
    requests = {r['window']: r for r in report['requests']}
    if len(requests) != len(report['requests']) or {i:v for i,v in enumerate(planned) if v} != {
            i:r['vehicle'] for i,r in requests.items()}:
        raise ValueError('Requested actions do not match the selected recipients')
    adopted = {r['window']: r['vehicle'] for r in report['adopted'].values() if r['on_time']}
    qualified = {v: tuple(i for i in sorted(adopted) if adopted[i] == v) in OPTIONS[v] for v in AMPLITUDES}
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
    return dict(comparable=states_ok and pulse_ok and phase_ok, states_ok=states_ok, pulse_ok=pulse_ok,
                phase_ok=phase_ok, planned=planned, adopted=adopted, successful_rpcs=sum(r['accepted'] for r in requests.values()),
                status={i:r['status'] for i,r in requests.items()}, qualified=qualified,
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
                     if baseline and PROFILES[profile][w][0] == 6]
            rows[arm] = dict(timely=sum(len(r['adopted']) for r in selected),
                             qualified=sum(sum(r['qualified'].values()) for r in selected),
                             passed=sum(sum(r['passes'].values()) for r in selected),
                             per_vehicle_passes={v: sum(r['passes'][v] for r in selected) for v in AMPLITUDES},
                             background_miss40=sum(b['missed40'] for r in selected for b in r['background']),
                             latest_background_finish_ms=max(costs, default=None),
                             long_background_added_median_ms=median(added) if added else None,
                             max_choose_us=max(times, default=None))
        result[profile] = dict(comparable=len(paired), total=len(all_groups), arms=rows)
    return result


def run(args):
    board = read(args.board_report)
    step = read(args.calibration)['step_mps']
    budgets = {m: board['costs'][str(m)]['guard_us'] for m in (6, 11)}
    with scenario(PORT, args.output, amplitudes=AMPLITUDES, distances=GATES) as (client, gates):
        save(args.output/'design.json', dict(profiles={p:PROFILES[p] for p in args.profiles},
             windows_ms=WINDOWS, options=OPTIONS, static=STATIC, arms=ARMS, repeats=args.repeats,
             pair_step_mps=STEP_MPS, single_step_mps=step, budgets=budgets, ready_us=READY_US,
             deadline_ms=DEADLINE_MS, reserve_ms=RESERVE_MS))
        groups = []
        for rep in range(args.repeats):
            profiles = args.profiles if rep % 2 == 0 else args.profiles[::-1]
            for index, profile in enumerate(profiles):
                loads = [dict(model=model, release_us=release, guard_us=budgets[model])
                         for model,release in PROFILES[profile]]
                shift = (rep+index) % len(ARMS)
                reports = {}
                for arm in ARMS[shift:]+ARMS[:shift]:
                    order, service = arm.split('_')
                    latest = service == 'latest'
                    name = f'r{rep+1}_{profile}_{arm}'
                    report = run_case(args, client, gates, name, policy='fixed', calls=CALLS, reserve=RESERVE_MS,
                        paired_steps=(AMPLITUDES, {A:STEP_MPS, B:STEP_MPS, C:step}),
                        recovery_schedule=dict(windows=len(WINDOWS), spacing_ms=125, healthy_error_m=[],
                            mixed_recovery=True, fixed_recipients=STATIC if order == 'static' else (),
                            pair_choice='' if order == 'static' else order,
                            device_booking=dict(window_loads=loads, protect=latest, latest_start=latest)))
                    report['passes'] = {v:r['pass_gates'] for v,r in read(args.output/name/'report.json').items()}
                    reports[arm] = report
                base = reports['edf_boundary']
                arms = {arm:audit(report, base, loads, arm.endswith('latest'), arm.startswith('static'))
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
    parser.add_argument('--profiles', nargs='+', choices=tuple(PROFILES), default=tuple(PROFILES))
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1 or len(args.profiles) != len(set(args.profiles)):
        parser.error('Use positive repeats and distinct load profiles')
    run(args)
