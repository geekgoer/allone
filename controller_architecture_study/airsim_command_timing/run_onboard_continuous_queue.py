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


def audit(flight, reference, jobs, healthy):
    state_ok = all(matched(reference['states'][v], flight['states'][v])['matched'] for v in AMPLITUDES)
    pulse_ok = all(abs(flight['velocity_step'][v]['x_m'] - reference['velocity_step'][v]['x_m']) <= .022 and
                   abs(flight['velocity_step'][v]['requested_delta_mps'] -
                       flight['velocity_step'][v]['observed_delta_mps']) < .05 for v in AMPLITUDES)
    windows = flight['windows']
    origin_ns = windows[0]['start_ns']
    window_ok = len(windows) == len(WINDOWS) and all(
        abs((w['start_ns']-origin_ns)/1e6-t) <= 6 for w,t in zip(windows, WINDOWS))
    adopted = {u['window']: u['vehicle'] for u in flight['adopted'].values() if u['on_time']}
    complete = {v: v != healthy and tuple(w for w in sorted(adopted) if adopted[w] == v) in OPTIONS[v]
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


def summarize(groups):
    by_load = {}
    for level in LOADS:
        available = [g for g in groups if g['load'] == level]
        paired = [g for g in available if all(r['comparable'] for r in g['arms'].values())]
        policies = {}
        for arm in ARMS:
            rows = [g['arms'][arm] for g in paired]
            background = [b for r in rows for b in r['background']]
            wait = sorted(b['wait_ms'] for b in background)
            policies[arm] = dict(passed=sum(sum(r['passed'].values()) for r in rows),
                complete=sum(sum(r['complete'].values()) for r in rows), timely=sum(len(r['adopted']) for r in rows),
                background_jobs=len(background), late=sum(b['late'] for b in background),
                p95_wait_ms=wait[ceil(.95*len(wait))-1] if wait else None,
                max_wait_ms=max(wait, default=None), backlog=max((b['pending'] for b in background),default=0),
                max_choose_us=max((r['max_choose_us'] for r in rows),default=None))
        by_load[level] = dict(paired=len(paired), intended=len(available), arms=policies)
    return by_load


def run(args):
    board = read(args.board_report)
    guard = {m:board['costs'][str(m)]['guard_us'] for m in (6,11)}
    step = read(args.calibration)['step_mps']
    design = []
    for level in args.loads:
        for rep in range(args.repeats):
            seed = 20261129+10*list(LOADS).index(level)+rep
            design.append(dict(load=level, rep=rep+1, seed=seed, healthy=A if rep % 2 else '',
                               jobs=make_jobs(level,seed,guard)))
    design.sort(key=lambda case: (case['rep'],list(LOADS).index(case['load'])*(1 if case['rep'] % 2 else -1)))
    with scenario(PORT, args.output, amplitudes=AMPLITUDES, distances=GATES) as (client, gates):
        save(args.output/'design.json', dict(cases=design, calibration=args.calibration.name, pair_step_mps=STEP_MPS,
             singleton_step_mps=step, horizon_us=END_US, options=OPTIONS, arms=ARMS, deadline_ms=DEADLINE_MS,
             device_budget_us=2100, demand_speed_mps=DEMAND_SPEED_MPS))
        groups = []
        for idx, case in enumerate(design):
            jobs, healthy = case['jobs'], case['healthy']
            steps = {A:0. if healthy else STEP_MPS, B:STEP_MPS, C:step}
            reports = {}
            shift = idx % len(ARMS)
            for arm in ARMS[shift:]+ARMS[:shift]:
                order, service = arm.split('_')
                name = f"{case['load']}_{case['rep']}_{arm}"
                report = run_case(args,client,gates,name,policy='fixed',calls=CALLS,reserve=RESERVE_MS,
                    paired_steps=(AMPLITUDES,steps),
                    recovery_schedule=dict(windows=len(WINDOWS),spacing_ms=125,healthy_error_m=[],mixed_recovery=True,
                        fixed_recipients=STATIC if order=='static' else (), pair_choice=order if order!='static' else '',
                        queued_jobs=jobs, reserve_queue=service=='latest', demand_speed_mps=DEMAND_SPEED_MPS))
                report['passes'] = {v:r['pass_gates'] for v,r in read(args.output/name/'report.json').items()}
                reports[arm] = report
            rows = {name:audit(report,reports['edf_boundary'],jobs,healthy) for name,report in reports.items()}
            groups.append(dict(load=case['load'],rep=case['rep'],arms=rows))
            save(args.output/'groups.json',groups)
            save(args.output/'summary.json',summarize(groups))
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
    args = parser.parse_args()
    if args.repeats < 1 or len(args.loads) != len(set(args.loads)):
        parser.error('Use positive repeats and distinct loads')
    run(args)
