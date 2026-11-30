"""Calibrate state-dependent corrections and compare dispatch policies on Zynq."""

import argparse
import hashlib
import math
from pathlib import Path
from statistics import median

from .run_onboard_continuous_queue import audit, correction_costs, make_jobs
from .run_onboard_deadline_route import GATES, PORT, run_case, scenario
from .run_onboard_mixed_recovery import AMPLITUDES, WINDOWS
from .run_onboard_reserved_recovery import CALLS
from .run_onboard_stage_recovery import RESERVE_MS
from .run_onboard_value import read, save
from .run_ps_onboard_pair import BOARD_PACKAGE


MASKS = (0, 1, 2, 4, 3, 5, 6)
RADIUS = (.16, .075, .10)
ARMS = ('table', 'edf', 'finish_first', 'group', 'local')
LAYOUTS = {
    'train': (GATES, (0., .18, .231), .26),
    'holdout': ((*GATES[:-1], GATES[-1] + .10), (0., .185, .225), .23),
}


def features(state, amplitude, gate):
    x, y, _ = state['position']
    vx, vy, _ = state['velocity']
    lateral = y - amplitude * math.sin(.6 * gate)
    return ((gate-x)/max(.25, vx), abs(lateral), -vy if lateral < 0 else vy)


def dose(options):
    return next((mask.bit_count() for mask in MASKS if options & (1 << mask)), -1)


def classify(observed, profiles):
    if not all(map(math.isfinite, observed)):
        return 0
    nearby = [p['options'] for p in profiles if all(abs(x-y) <= r
              for x, y, r in zip(observed, p['features'], RADIUS))]
    if not nearby:
        return 0
    options = nearby[0]
    for other in nearby[1:]:
        options &= other
    return options


def minimum_options(outcomes, repeats):
    """Only label a minimum when all lower-dose schedules consistently failed."""
    for count in range(3):
        same_dose = [mask for mask in MASKS if mask.bit_count() == count]
        if any(len(outcomes[mask]) != repeats for mask in same_dose):
            return 0
        qualified = [mask for mask in same_dose if all(outcomes[mask])]
        if qualified:
            return sum(1 << mask for mask in qualified)
        if any(any(outcomes[mask]) for mask in same_dose):
            return 0
    return 0


def calibration_rows(blocks, repeats):
    rows = []
    for rotation in sorted({b['rotation'] for b in blocks}):
        trials = [b for b in blocks if b['rotation'] == rotation]
        for vehicle in AMPLITUDES:
            samples = [b['arms']['local']['features'][vehicle] for b in trials]
            outcomes = {
                mask: [r['passed'][vehicle] for b in trials
                       if (r := b['arms']['local' if mask == 0 else f'{vehicle}_{mask}'])['valid']]
                for mask in MASKS
            }
            center = [median(column) for column in zip(*samples)]
            spread = [max(abs(x-y) for x in column) for column, y in zip(zip(*samples), center)]
            options = minimum_options(outcomes, repeats) if all(x <= r for x,r in zip(spread,RADIUS)) else 0
            rows.append(dict(rotation=rotation, vehicle=vehicle, features=center, spread=spread,
                             options=options, dose=dose(options), outcomes=outcomes))
    return rows


def freeze(args):
    source = read(args.source)
    if source['layout'] != 'train' or source['repeats'] < 2:
        raise ValueError('Freeze from the training layout with at least two paired repeats')
    if sorted((b['rotation'],b['rep']) for b in source['blocks']) != [
            (rotation, rep) for rotation in range(3) for rep in range(1,source['repeats']+1)]:
        raise ValueError('Training calibration is incomplete')
    rows = calibration_rows(source['blocks'], source['repeats'])
    if not any(row['options'] > 1 for row in rows):
        raise ValueError('Training did not establish any reproducible central correction')
    args.output.mkdir(parents=True)
    save(args.output/'profiles.json', dict(version=1, radius=RADIUS, profiles=rows,
         training_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest()))
    print('CALIBRATED', [(r['rotation'],r['vehicle'],r['dose']) for r in rows], flush=True)


def holdout_check(profiles, source):
    if source['layout'] != 'holdout' or source['repeats'] < 2 or sorted(
            (b['rotation'],b['rep']) for b in source['blocks']) != [
            (rotation, rep) for rotation in range(3) for rep in range(1,source['repeats']+1)]:
        raise ValueError('Independent holdout calibration is incomplete')
    rows = calibration_rows(source['blocks'], source['repeats'])
    for row in rows:
        prediction = classify(row['features'], profiles)
        row['predicted_options'] = prediction
        row['predicted_dose'] = dose(prediction)
        row['verdict'] = (
            'unresolved_reference' if row['dose'] < 0 else
            'unknown_prediction' if not prediction else
            'too_few' if row['predicted_dose'] < row['dose'] else
            'too_many' if row['predicted_dose'] > row['dose'] else
            'qualified' if prediction & row['options'] == prediction else 'unqualified_timing'
        )
    return rows


def rotation_steps(steps, rotation):
    return {v:steps[(i+rotation)%len(steps)] for i,v in enumerate(AMPLITUDES)}


def adopted_by_window(report):
    return {r['window']:r['vehicle'] for r in report['adopted'].values() if r['on_time']}


def report_features(report, gate):
    return {v: features(report['states'][v], amplitude, gate) for v, amplitude in AMPLITUDES.items()}


def check_state_run(report, arm, profiles, cap, guard, gate):
    if report['state_policy'] != arm or report['foreground_cap_us'] != cap:
        raise ValueError('Wrong PS policy or time cap')
    computed = report_features(report, gate)
    for vehicle, observed in computed.items():
        expected = classify(observed, profiles)
        row = report['recovery_demand'][vehicle]
        if any(abs(x-y) > 1e-8 for x,y in zip(row['features'], observed)) or (
                row['options'], row['dose']) != (expected, dose(expected)):
            raise ValueError('Board and offline demand decisions differ')
    receipts, charged, actual = [0,0,0], 0, 0
    requests = {r['window']:r for r in report['requests']}
    names = list(AMPLITUDES)
    if len(requests) != len(report['requests']):
        raise ValueError('Multiple corrections in a window')
    for w, window in enumerate(report['windows']):
        if window['receipts_before'] != receipts or window['charged_before_us'] != charged:
            raise ValueError('Wrong receipt history or device charge')
        r = requests.get(w)
        if bool(r) != bool(window['first_candidate']):
            raise ValueError('Wrong foreground dispatch trace')
        if r is None:
            continue
        if r['vehicle'] != window['first_candidate'] or r['model_id'] != 11 or charged+guard > cap:
            raise ValueError('Wrong foreground device admission')
        if arm == 'table' and names.index(r['vehicle']) != report['state_table'][w]:
            raise ValueError('Frozen table changed in flight')
        if r.get('accepted'):
            receipts[names.index(r['vehicle'])] |= 1 << w
        if 'device_call_us' in r:
            actual += r['device_call_us']
            charged += max(guard, r['device_call_us'])
    if charged != report['charged_us'] or (arm == 'local' and requests):
        raise ValueError('Wrong final foreground accounting')
    adopted = adopted_by_window(report)
    complete = {}
    for vehicle, row in report['recovery_demand'].items():
        mask = sum(1 << w for w,v in adopted.items() if v == vehicle)
        complete[vehicle] = row['dose'] > 0 and bool(row['options'] & (1 << mask))
    return dict(complete=complete, foreground_us=actual, charged_us=charged, exceeded=charged>cap,
                choose_us=[w['pair_choose_us'] for w in report['windows']])


def run(args):
    gates, steps, pulse_offset = LAYOUTS[args.layout]
    cost = correction_costs(args.cost_dir)['standard_guard_us']
    cap = args.budget_calls * cost
    bench = read(args.board_report)
    guard = {m:bench['costs'][str(m)]['guard_us'] for m in (6,11)}
    profiles, profile_hash, label_check = [], None, None
    if args.phase == 'evaluate':
        frozen = read(args.profiles)
        profile_hash = hashlib.sha256(args.profiles.read_bytes()).hexdigest()
        profiles = frozen['profiles']
        if frozen['version'] != 1 or tuple(frozen['radius']) != RADIUS or not profiles:
            raise ValueError('Incompatible frozen state profiles')
        if args.holdout:
            label_check = holdout_check(profiles, read(args.holdout))
    blocks = []
    with scenario(PORT, args.output, amplitudes=AMPLITUDES, distances=gates) as (client, scene):
        save(args.output/'design.json', dict(phase=args.phase, layout=args.layout, gates=gates, steps=steps,
             pulse_offset_m=pulse_offset, repeats=args.repeats, rotations=args.rotations, loads=args.loads,
             windows_ms=WINDOWS, profile_sha256=profile_hash, cost_us=cost, cap_us=cap))
        if label_check is not None:
            save(args.output/'holdout_classification.json', label_check)
        for rotation in args.rotations:
            for rep in range(args.repeats):
                levels = ('low',) if args.phase == 'calibrate' else args.loads
                for level in levels:
                    seed = 60100 + 100*('holdout' == args.layout) + 10*rotation + rep
                    jobs = make_jobs(level, seed, guard)
                    perturbed = rotation_steps(steps, rotation)

                    def fly(name, recipients=(), state_policy=''):
                        settings = dict(windows=3, spacing_ms=125, healthy_error_m=[], mixed_recovery=True,
                                        fixed_recipients=recipients, pair_choice='complete' if state_policy else '',
                                        queued_jobs=jobs, reserve_queue=bool(recipients) or bool(state_policy),
                                        demand_speed_mps=.70)
                        if state_policy:
                            settings.update(state_policy=state_policy, state_profiles=[
                                dict(features=p['features'], options=p['options']) for p in profiles],
                                standard_guard_us=cost, foreground_cap_us=cap)
                        trial_name = f'{level}_r{rotation}_{rep+1}_{name}'
                        report = run_case(args, client, scene, trial_name, policy='fixed', calls=CALLS,
                                          reserve=RESERVE_MS, recovery_schedule=settings,
                                          paired_steps=(AMPLITUDES, perturbed), pulse_offset_m=pulse_offset,
                                          gate_distances=gates)
                        report['passes'] = {v:r['pass_gates'] for v,r in
                                            read(args.output/trial_name/'report.json').items()}
                        return report

                    if args.phase == 'calibrate':
                        plans = {'local': ('','',''),
                                 **{f'{v}_{mask}':tuple(v if mask & (1<<w) else '' for w in range(3))
                                    for v in AMPLITUDES for mask in MASKS if mask}}
                        reports = {name:fly(name, plans[name]) for name in rotate(tuple(plans), rotation+rep)}
                    else:
                        reports = {arm:fly(arm, state_policy=arm) for arm in rotate(ARMS, rotation+rep)}
                    rows = {}
                    for name, report in reports.items():
                        row = audit(report, reports['local'], jobs, '', options=None)
                        row['features'] = report_features(report, gates[-1])
                        row['gate3_m'] = {v:r['gate3'] for v,r in report['by_gate_m'].items()}
                        row['contacts'] = report['contacts']
                        if args.phase == 'calibrate':
                            intended = {w:v for w,v in enumerate(plans[name]) if v}
                            row['valid'] = row['comparable'] and intended == adopted_by_window(report) and (
                                len(intended) == len(report['adopted']))
                        else:
                            row.update(check_state_run(report, name, profiles, cap, cost, gates[-1]))
                        rows[name] = row
                    blocks.append(dict(rotation=rotation, rep=rep+1, load=level, seed=seed, arms=rows))
                    save(args.output/'blocks.json', dict(layout=args.layout, repeats=args.repeats, blocks=blocks))
                    if args.phase == 'evaluate':
                        save(args.output/'summary.json', summarize(blocks))
                    print('STATE_CORRECTION', args.phase, level, rotation, rep+1, flush=True)


def rotate(order, shift):
    shift %= len(order)
    return order[shift:] + order[:shift]


def summarize(blocks):
    rows = {}
    for level in sorted({b['load'] for b in blocks}):
        intended = [b for b in blocks if b['load'] == level]
        paired = [b for b in intended if all(r['comparable'] for r in b['arms'].values())]
        rows[level] = dict(blocks=len(intended), matched=len(paired), arms={})
        for arm in ARMS:
            trials = [b['arms'][arm] for b in paired]
            delays = sorted(x for r in trials for x in r['choose_us'])
            known_margins = [m for r in trials for m in r['gate3_m'].values() if m is not None]
            rows[level]['arms'][arm] = dict(
                passed=sum(sum(r['passed'].values()) for r in trials),
                completed=sum(sum(r['complete'].values()) for r in trials),
                timely=sum(len(r['adopted']) for r in trials),
                unknown=sum(sum(p['dose'] < 0 for p in r['demand'].values()) for r in trials),
                foreground_ms=sum(r['foreground_us'] for r in trials)/1000,
                budget_overruns=sum(r['exceeded'] for r in trials),
                background_late=sum(sum(j['late'] for j in r['background']) for r in trials),
                background_jobs=sum(len(r['background']) for r in trials),
                p99_choose_us=delays[math.ceil(.99*len(delays))-1] if delays else None,
                max_choose_us=max(delays, default=None),
                contacts=sum(sum(bool(c) for c in r['contacts'].values()) for r in trials),
                minimum_measured_gate3_m=min(known_margins, default=None),
                missing_clearances=3*len(trials)-len(known_margins),
                all_flights_passed=sum(sum(b['arms'][arm]['passed'].values()) for b in intended))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('calibrate', 'freeze', 'evaluate'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--profiles', type=Path)
    parser.add_argument('--holdout', type=Path)
    parser.add_argument('--layout', choices=tuple(LAYOUTS), default='holdout')
    parser.add_argument('--repeats', type=int, choices=range(1, 11), default=2)
    parser.add_argument('--rotations', type=int, nargs='+', choices=(0,1,2), default=(0,1,2))
    parser.add_argument('--loads', nargs='+', choices=('low','medium','high'), default=('low','medium'))
    parser.add_argument('--budget-calls', type=int, choices=(1,2,3), default=3,
                        help='Set the foreground cap in multiples of the calibrated model-11 device cost')
    parser.add_argument('--board-report', type=Path)
    parser.add_argument('--cost-dir', type=Path)
    parser.add_argument('--binary')
    parser.add_argument('--package', default=BOARD_PACKAGE)
    parser.add_argument('--windows-ip', default='192.168.77.1')
    parser.add_argument('--board', default='axu3egb')
    parser.add_argument('--ssh-hop', default='vitis-vm')
    parser.add_argument('--ssh-bind')
    args = parser.parse_args()
    if args.phase == 'freeze':
        if args.source is None:
            parser.error('freeze requires --source')
        freeze(args)
    else:
        if not all((args.binary, args.board_report, args.cost_dir)):
            parser.error('flight phases require --binary, --board-report and --cost-dir')
        if args.phase == 'evaluate' and (args.profiles is None or args.layout != 'holdout'):
            parser.error('evaluation requires frozen --profiles and the holdout layout')
        if len(set(args.rotations)) != len(args.rotations) or len(set(args.loads)) != len(args.loads):
            parser.error('use distinct rotations and loads')
        run(args)


if __name__ == '__main__':
    main()
