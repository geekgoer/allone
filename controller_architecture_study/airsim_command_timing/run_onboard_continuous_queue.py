"""Paired three-aircraft flights with a continuous EDF background queue on Zynq."""

import argparse
from math import ceil
from pathlib import Path
from random import Random

from .run_onboard_deadline_route import DEADLINE_MS, run_case, scenario
from .run_onboard_mixed_booking import ARMS, DEMAND_SPEED_MPS, STATIC
from .run_onboard_mixed_recovery import A, B, C, AMPLITUDES, GATES, OPTIONS, PORT, STEP_MPS, WINDOWS
from .run_onboard_reserved_recovery import CALLS
from .run_onboard_single_pulse import matched
from .run_onboard_stage_recovery import RESERVE_MS
from .run_onboard_value import read, save
from .run_ps_onboard_pair import BOARD_PACKAGE


# Average gaps in ms and a repeating model mix. Paired arms receive the identical tape.
LOADS = {'low': (18, (11, 6, 11)), 'medium': (11, (6, 11, 6)), 'high': (8, (6, 6, 11))}
END_US = 305_000
JOINT_ARMS = ('static', 'order11', 'order', 'joint', 'lock_T', 'order5', 'local')


def correction_costs(directory):
    # Only the four pre-existing tuning runs; evaluation flights never fit this budget.
    samples = {5: [], 11: []}
    for period in (2, 3):
        for model in samples:
            rows = read(directory/f'tune_T{period}_c{model}'/'native_ps.json')['requests']
            if not rows or any(r['model_id'] != model or r['dpu_status'] != 0 or r['board_service_us'] <= 0
                               for r in rows):
                raise ValueError('Invalid model timing calibration')
            samples[model].extend(r['board_service_us'] for r in rows)
    guard = {m:max(values)+250 for m,values in samples.items()}
    if not 0 < guard[5] < guard[11] <= 2100:
        raise ValueError('Model timings are incompatible with the queue reservation')
    return dict(small_guard_us=guard[5], standard_guard_us=guard[11], foreground_cap_us=2*guard[11]+guard[5])


def make_jobs(level, seed, guard):
    interval, models = LOADS[level]
    rng = Random(seed)
    release = 3_000 + rng.randrange(4_001)
    jobs = []
    while release <= END_US:
        k = len(jobs)
        model = models[k % len(models)]
        relative_deadline = 24_000 if k % 7 == 5 else 42_000
        jobs.append(dict(model=model, release_us=release, guard_us=guard[model],
                         deadline_us=release + relative_deadline))
        release += (interval + rng.randint(-3, 3))*1000
    return jobs


def audit(flight, reference, jobs, healthy, *, options=OPTIONS):
    state_ok = all(matched(reference['states'][v], flight['states'][v])['matched'] for v in AMPLITUDES)
    pulse_ok = all(abs(flight['velocity_step'][v]['x_m'] - reference['velocity_step'][v]['x_m']) <= .022 and
                   abs(flight['velocity_step'][v]['requested_delta_mps'] -
                       flight['velocity_step'][v]['observed_delta_mps']) < .05 for v in AMPLITUDES)
    windows = flight['windows']
    origin_ns = windows[0]['start_ns']
    window_ok = len(windows) == len(WINDOWS) and all(
        abs((w['start_ns']-origin_ns)/1e6-t) <= 6 for w,t in zip(windows, WINDOWS))
    adopted = {u['window']: u['vehicle'] for u in flight['adopted'].values() if u['on_time']}
    complete = {} if options is None else {
        v: v != healthy and tuple(w for w in sorted(adopted) if adopted[w] == v) in options[v]
        for v in AMPLITUDES}
    trace = sorted(flight['background_queue'], key=lambda row: row['id'])
    assert [j['id'] for j in trace] == list(range(len(jobs)))
    origin = trace[0]['release_us']-jobs[0]['release_us']
    remaining = []
    for observed, spec in zip(trace, jobs):
        start, end, dpu_start, dpu_end = observed['timing']
        assert observed['model'] == spec['model'] and observed['release_us'] == origin+spec['release_us']
        assert observed['deadline_us'] == origin+spec['deadline_us']
        assert observed['release_us'] <= start <= dpu_start < dpu_end <= end
        remaining.append(dict(wait_ms=(start-observed['release_us'])/1000,
                              late=end>observed['deadline_us'], pending=observed['pending_at_dispatch']))
    return dict(comparable=state_ok and pulse_ok and window_ok, checks=[state_ok,pulse_ok,window_ok],
                demand=flight['recovery_demand'], passed=flight['passes'], complete=complete, adopted=adopted,
                statuses={r['window']:r['status'] for r in flight['requests']}, background=remaining,
                max_choose_us=max((w.get('pair_choose_us',0) for w in windows),default=0))


def joint_audit(flight, arm, costs):
    if flight.get('correction_arm') != arm or flight['foreground_cap_us'] != costs['foreground_cap_us']:
        raise ValueError('Wrong PS policy or quota')
    guard = {5:costs['small_guard_us'], 11:costs['standard_guard_us']}
    names = list(AMPLITUDES)
    nominal = flight['nominal_table']
    rows = {r['window']:r for r in flight['requests']}
    if len(rows) != len(flight['requests']):
        raise ValueError('Multiple foreground attempts in one opportunity')
    spent, wall, kernel = 0, 0, 0
    release = [0,0,0]
    for w, phase in enumerate(flight['windows']):
        recipient = phase['first_candidate']
        if (phase['charged_before_us'] != spent or phase['next_release_window'] != release or
                bool(recipient) != (w in rows)):
            raise ValueError('PS release or accounting history differs from requests')
        if not recipient:
            continue
        row = rows[w]
        v, model, period = names.index(recipient), row['model_id'], phase['period_ms']
        if (row['vehicle'] != recipient or model != phase['model_id'] or w < release[v] or
                spent+guard[model] > costs['foreground_cap_us'] or arm == 'local' or
                (arm == 'static' and nominal[w] != [v,model]) or
                (arm == 'order' and model != nominal[w][1]) or (arm == 'order11' and model != 11) or
                (arm == 'order5' and model != 5) or
                period not in ((125,250) if arm == 'joint' else (125,))):
            raise ValueError('Inconsistent dispatch, model, period or admission budget')
        release[v] = w + period//125
        if 'device_call_us' in row:
            begin, end = row['dpu_interval_us']
            if end < begin or end-begin != row['dpu_run_us'] or row['device_call_us'] <= 0:
                raise ValueError('Invalid foreground timing')
            spent += max(guard[model],row['device_call_us'])
            wall += row['device_call_us']
            kernel += end-begin
    if spent != flight['charged_us']:
        raise ValueError('PS cumulative charge mismatch')
    arrivals = {}
    for slot, a in flight['adopted'].items():
        row = rows[a['window']]
        if row['slot'] != int(slot) or a['vehicle'] != row['vehicle']:
            raise ValueError('Adopted command identity mismatch')
        arrivals.setdefault(a['vehicle'], []).append(a['since_start_ms'])
    return dict(foreground_call_us=wall, foreground_run_us=kernel, charged_us=spent,
                budget_overrun=spent>costs['foreground_cap_us'], actual_overrun=wall>costs['foreground_cap_us'],
                models=[r['model_id'] for r in rows.values() if 'device_call_us' in r],
                periods_ms=[w['period_ms'] for w in flight['windows'] if w['first_candidate']],
                adopted_gaps_ms={v:[y-x for x,y in zip(sorted(times), sorted(times)[1:])]
                                 for v,times in arrivals.items()},
                gate3_m={v:r['gate3'] for v,r in flight['by_gate_m'].items()},
                contacts=flight['contacts'], nominal_table=nominal)


def summarize(groups, arms=ARMS):
    by_load = {}
    for level in LOADS:
        available = [g for g in groups if g['load'] == level]
        paired = [g for g in available if all(r['comparable'] for r in g['arms'].values())]
        policies = {}
        for arm in arms:
            rows = [g['arms'][arm] for g in paired]
            background = [b for r in rows for b in r['background']]
            wait = sorted(b['wait_ms'] for b in background)
            policies[arm] = dict(passed=sum(sum(r['passed'].values()) for r in rows),
                complete=sum(sum(r['complete'].values()) for r in rows), timely=sum(len(r['adopted']) for r in rows),
                background_jobs=len(background), late=sum(b['late'] for b in background),
                p95_wait_ms=wait[ceil(.95*len(wait))-1] if wait else None,
                max_wait_ms=max(wait, default=None), backlog=max((b['pending'] for b in background),default=0),
                max_choose_us=max((r['max_choose_us'] for r in rows),default=None))
            if arms == JOINT_ARMS:
                observed = [g for r in rows for g in r['gate3_m'].values() if g is not None]
                all_rows = [g['arms'][arm] for g in available]
                policies[arm].update(all_flights=len(all_rows), all_passed=sum(sum(r['passed'].values()) for r in all_rows),
                    all_actual_overruns=sum(r['actual_overrun'] for r in all_rows),
                    foreground_call_ms=sum(r['foreground_call_us'] for r in rows)/1000,
                    foreground_run_ms=sum(r['foreground_run_us'] for r in rows)/1000,
                    budget_overruns=sum(r['budget_overrun'] for r in rows),
                    actual_overruns=sum(r['actual_overrun'] for r in rows),
                    observed_min_gate3_m=min(observed,default=None), missing_gate3=3*len(rows)-len(observed),
                    contacts=sum(sum(bool(x) for x in r['contacts'].values()) for r in rows))
        by_load[level] = dict(paired=len(paired), intended=len(available), arms=policies)
    return by_load


def run(args):
    board = read(args.board_report)
    guard = {m:board['costs'][str(m)]['guard_us'] for m in (6,11)}
    step = read(args.calibration)['step_mps']
    costs = correction_costs(args.cost_dir) if args.joint else {}
    arms = JOINT_ARMS if args.joint else ARMS
    design = []
    for level in args.loads:
        for rep in range(args.repeats):
            seed = (20261201 if args.joint else 20261129)+10*list(LOADS).index(level)+rep
            design.append(dict(load=level, rep=rep+1, seed=seed, healthy=A if rep % 2 else '',
                               jobs=make_jobs(level,seed,guard)))
    design.sort(key=lambda case: (case['rep'],list(LOADS).index(case['load'])*(1 if case['rep'] % 2 else -1)))
    with scenario(PORT, args.output, amplitudes=AMPLITUDES, distances=GATES) as (client, gates):
        save(args.output/'design.json', dict(cases=design, calibration=args.calibration.name, pair_step_mps=STEP_MPS,
             singleton_step_mps=step, horizon_us=END_US, options=OPTIONS, arms=arms, deadline_ms=DEADLINE_MS,
             device_budget_us=2100, demand_speed_mps=DEMAND_SPEED_MPS, correction_costs=costs))
        groups = []
        for idx, case in enumerate(design):
            jobs, healthy = case['jobs'], case['healthy']
            steps = {A:0. if healthy else STEP_MPS, B:STEP_MPS, C:step}
            reports = {}
            shift = idx % len(arms)
            for arm in arms[shift:]+arms[:shift]:
                order, service = ('complete','latest') if args.joint else arm.split('_')
                name = f"{case['load']}_{case['rep']}_{arm}"
                report = run_case(args,client,gates,name,policy='fixed',calls=CALLS,reserve=RESERVE_MS,
                    paired_steps=(AMPLITUDES,steps),
                    recovery_schedule=dict(windows=len(WINDOWS),spacing_ms=125,healthy_error_m=[],mixed_recovery=True,
                        fixed_recipients=STATIC if order=='static' else (), pair_choice=order if order!='static' else '',
                        queued_jobs=jobs, reserve_queue=service=='latest', demand_speed_mps=DEMAND_SPEED_MPS,
                        **(dict(correction_arm=arm, **costs) if args.joint else {})))
                report['passes'] = {v:r['pass_gates'] for v,r in read(args.output/name/'report.json').items()}
                reports[arm] = report
            reference = reports['static' if args.joint else 'edf_boundary']
            rows = {name:audit(report,reference,jobs,healthy) for name,report in reports.items()}
            if args.joint:
                for name,report in reports.items():
                    rows[name].update(joint_audit(report,name,costs))
                if any(r['nominal_table'] != rows['static']['nominal_table'] for r in rows.values()):
                    raise ValueError('Nominal calibration changed between arms')
            groups.append(dict(load=case['load'],rep=case['rep'],arms=rows))
            save(args.output/'groups.json',groups)
            save(args.output/'summary.json',summarize(groups,arms))
            print('QUEUE_GROUP',case['load'],case['rep'],{arm:(row['comparable'],sum(row['passed'].values()),
                  len(row['adopted']),sum(b['late'] for b in row['background'])) for arm,row in rows.items()},flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--binary',required=True)
    parser.add_argument('--package',default=BOARD_PACKAGE)
    parser.add_argument('--windows-ip',default='192.168.77.1')
    parser.add_argument('--board',default='axu3egb')
    parser.add_argument('--ssh-hop',default='vitis-vm')
    parser.add_argument('--ssh-bind')
    parser.add_argument('--board-report',type=Path,required=True)
    parser.add_argument('--calibration',type=Path,required=True)
    parser.add_argument('--loads',nargs='+',choices=tuple(LOADS),default=tuple(LOADS))
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--joint', action='store_true', help='Compare T/c/order with equal foreground time caps')
    parser.add_argument('--cost-dir', type=Path, help='Directory containing tune_T{2,3}_c{5,11} board logs')
    args = parser.parse_args()
    if args.repeats < 1 or len(args.loads) != len(set(args.loads)):
        parser.error('Use positive repeats and distinct loads')
    if args.joint and args.cost_dir is None:
        parser.error('--joint requires --cost-dir')
    run(args)
