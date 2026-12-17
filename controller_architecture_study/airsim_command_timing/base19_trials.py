"""Prepare the model-19 calendars and registered AirSim campaigns offline."""
import argparse
import csv
from bisect import bisect_left, bisect_right
from math import ceil, isfinite
from pathlib import Path
from random import Random
from statistics import mean

from .block_reallocation import BUDGET_US, content_hash, fleet_case, wind
from .fleet24 import check_calendar
from .fullroute_plan import write_json
from .gate3_timing import freeze as freeze_layout
from .gate_risk_trials import case as technical_case
from .large_pool_flight import geometry
from .run_fullroute import read
from .run_single_period_contrast import digest
from .seven_trials import HANDOFF, MODELS
from .speed_ac_study import table
from .time_joint_trials import FLOW, NAMES, cfg


RESULTS = Path('controller_architecture_study/results')
OUT = RESULTS / 'central_45_base19_risk_segment_20261216_001'
OLD = RESULTS / 'central_45_seven_segment_20261216_001'
OLD_CASE = OLD / 'formal/formal_6_minus_C/config.json'
PROFILE = OLD / 'runtime/seven_profile.json'
BINARY = Path('runtime/arm_resources/ps_central_admission')
PLUGIN = RESULTS / 'central_speed_ac_20261210_001/Blocks_speed/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll'
FIXED = {'A19': (19, 113), 'A20': (20, 141), 'A16': (16, 172), 'U': (19, 106)}
GRIDS = {'C130': 130, 'C150': 150}
SKY = {'calm': 0, 'wind+': 1, 'wind-': -1}
MAX_SLOTS = 16_383  # Zero is reserved in the 16,384-ID trial namespace.
MIDPOINT_WINDOW = (-2000, 1200)
RELEASE_GUARD = ((45, 19), (100, 43))


def stagger(case, period):
    n = len(case['vehicles'])
    return dict(case, initial_phase_ms=[i * period // n for i in range(n)])


def tagged(job, extra=False, enabled=True):
    t = job['release_ms']
    return dict(job, original_release_ms=t, optional=not enabled,
                logical_job_id=f"{job['vehicle']}:{t}",
                recovery_role='extra' if extra else 'base', serving_gates=[3] if extra else [])


def spread_midpoints(jobs, available, count, duration):
    """Preserve base releases and spread optional work across rolling windows."""
    base = sorted(j['release_ms'] for j in jobs if j['recovery_role']=='base')
    ledgers = []
    for window, limit in RELEASE_GUARD:
        occupied = [bisect_left(base,t+window)-bisect_left(base,t)
                    for t in range(1-window,duration)]
        if max(occupied) > limit:
            raise ValueError(('base releases alone exceed the development guard', window, limit))
        ledgers.append((window,limit,occupied))
    opened = set()
    for _,_,k,_,_ in available:
        if len(opened) >= count:
            break
        t = jobs[k]['release_ms']
        if any(max(used[t:t+window]) >= limit for window,limit,used in ledgers):
            continue
        opened.add(k)
        for window,_,used in ledgers:
            for i in range(t,t+window):
                used[i] += 1
    return opened


def grid(case, period, *, historical=False, wide=False, extra_delta=0, preplan=True,
         online_slots=False, bounded=False):
    """Emit stable indices for both live and disabled midpoints."""
    case = stagger(case, period)
    step = period // 2
    jobs = []
    midpoints = []
    for j in table(case, [(step, 19)] * len(case['vehicles'])):
        lane, t = j['priority'], j['release_ms']
        extra = (t - case['initial_phase_ms'][lane]) % period == step
        if extra and t + step >= case['duration_ms'] and not historical:
            continue
        j['period_ms'] = step if extra else period
        gate = 1000 * case['gate_times'][lane][2]
        rel = t - gate
        selected = preplan and (7200 <= t < 14400 if wide else
                                MIDPOINT_WINDOW[0] <= rel < MIDPOINT_WINDOW[1])
        if extra:
            midpoints.append((not selected, abs(rel + 400), len(jobs), lane, rel))
        jobs.append(tagged(j, extra, not extra or bool(selected)))
    if extra_delta or online_slots:
        count = sum(not x[0] for x in midpoints) + extra_delta
        held={}
        if online_slots:
            # Leave a gate-approach choice on each aircraft. Preserve the
            # configured number of open midpoints using the other locations.
            for _,distance,k,lane,rel in sorted(midpoints):
                if -650<=rel<=-150 and (lane not in held or distance<held[lane][0]):
                    held[lane]=(distance,k)
        withheld={k for _,k in held.values()}
        available=sorted(x for x in midpoints if x[2] not in withheld)
        open_slots=(spread_midpoints(jobs,available,count,case['duration_ms']) if bounded
                    else {x[2] for x in available[:max(0,count)]})
        for _,_,k,_,_ in midpoints:
            jobs[k]['optional']=k not in open_slots
    if len(jobs) > MAX_SLOTS:
        raise ValueError(f'{len(jobs)} jobs exceed the {MAX_SLOTS} command slots')
    return case, jobs


def compact(jobs, profile):
    result = check_calendar(jobs, profile, BUDGET_US)
    return dict(slots=len(jobs), enabled=len(result.pop('rows')), **result)


def grid_replay(out):
    profile = read(PROFILE)
    case = read(OLD_CASE)['case']
    expected = {130: (15306, 8772, 11035176, 3935),
                150: (13262, 7602, 9563316, 4290)}
    results = []
    for period, wide in ((130, False), (150, False), (150, True), (180, False)):
        _, literal = grid(case, period, historical=True, wide=wide)
        _, runtime = grid(case, period, wide=wide)
        result = compact(literal, profile)
        if period in expected and not wide:
            counts = tuple(result[k] for k in ('slots', 'enabled', 'reserved_us', 'min_slack_us'))
            if counts != expected[period]:
                raise ValueError((period, counts, expected[period]))
        if wide and (result['enabled'], result['reserved_us']) != (8802, 11072916):
            raise ValueError(('historical 150 ms wide window', result))
        results.append(dict(period_ms=period, midpoint_ms=period//2, wide_example=wide,
                            historical=result, runtime=compact(runtime, profile),
                            excluded_terminal_slots=len(literal)-len(runtime)))
    folder = out / 'plans'
    folder.mkdir(parents=True, exist_ok=True)
    guarded = []
    for trial in development('guarded'):
        if trial['arm'].endswith('R'):
            continue
        jobs = trial['jobs']
        live = sorted(j['release_ms'] for j in jobs if not j['optional'])
        peaks = {window:max(bisect_left(live,t+window)-i for i,t in enumerate(live))
                 for window,_ in RELEASE_GUARD}
        choices = list(options(trial['case'],jobs,(20,22),True))
        enabled = [j['logical_job_id'] for j in jobs if j['recovery_role']=='base' and not j['optional']]
        expected_base = [j['logical_job_id'] for j in jobs if j['recovery_role']=='base']
        owners = {jobs[c['receiver']]['vehicle'] for c in choices if jobs[c['receiver']]['optional']}
        assert enabled==expected_base and owners==set(trial['case']['vehicles'])
        assert len(choices)<=4*len(owners) and all(len(c['donors'])<=1 for c in choices)
        assert all(peaks[window]<=limit for window,limit in RELEASE_GUARD)
        guarded.append(dict(run=trial['id'],base=len(enabled),total=len(live),peak_releases=peaks,
                            candidates=len(choices),aircraft_with_open_choice=len(owners)))
    write_json(folder/'grid_replay.json', dict(config=str(OLD_CASE), config_sha256=digest(OLD_CASE),
               profile_sha256=digest(PROFILE), results=results, guarded=guarded))


def options(case, jobs, upgrades, bounded, *, extra_donors_only=False):
    """Offer direct edits and at most four nearby alternative donors."""
    times = [j['release_ms'] for j in jobs]
    allowed = None
    if bounded:
        # Limit the planning bursts as well as the releases. Keep one
        # activation and the nearest existing releases per gate passage.
        groups = {}
        for i,j in enumerate(jobs):
            lead=1000*case['gate_times'][j['priority']][2]-times[i]
            if 100<=lead<=900:
                groups.setdefault((j['priority'], j['optional']),[]).append((abs(lead-435),i))
        allowed = {i for (_,optional), candidates in groups.items()
                   for _,i in sorted(candidates)[:1 if optional else 3]}
    for i, j in enumerate(jobs):
        lead = 1000 * case['gate_times'][j['priority']][2] - times[i]
        if (allowed is not None and i not in allowed) or not -200 <= lead <= 1400 or not (upgrades or j['optional']):
            continue
        others = []
        for k in range(bisect_left(times, times[i]-36), bisect_right(times, times[i]+36)):
            donor = jobs[k]
            if donor['priority'] != j['priority'] and not donor['optional'] and (
                    donor['recovery_role'] == 'extra' or (not extra_donors_only and donor['model'] != 19)):
                others.append(k)
        others.sort(key=lambda k: (jobs[k]['model'] == 19, times[k] > times[i],
                                   abs(times[k]-times[i]), k))
        yield dict(receiver=i, donors=others[:1 if bounded else 4], upgrade_models=list(upgrades))


def configure(case, jobs, step, *, online=False, sigma=False, upgrades=(), cuts=(), cap=BUDGET_US,
              bounded=False):
    case = dict(case, recovery=dict(mode='observe', reserve_service_us=0, exchange=False))
    c = cfg(case, jobs, options(case, jobs, upgrades, bounded) if online else (), sigma, online)
    c['api_budget_us'] = BUDGET_US
    c['recovery'].update(base19=True, midpoint_ms=step, dispatch_guard_us=350, local_edf=not sigma,
                         edited_api_cap_us=cap, segment_mode='yield' if cuts else 'whole')
    if sigma:
        gates = [times[2] for times in c['gate_times']]
        c['recovery'].update(segment_shadow=not cuts, segment_guard_us=350,
                             segment_window_start_us=round((min(gates)-.75)*1e6),
                             segment_window_end_us=round(max(gates)*1e6))
    if cuts:
        c['recovery']['segments'] = list(cuts)
    if not online:
        c['recovery'].pop('reassign')
    return c


def fixed(case, model, period):
    c = stagger(case, period)
    return c, [tagged(j) for j in table(c, [(period, model)] * len(c['vehicles']))]


def layout(depth, direction, seed, cohort, permute=False):
    c = fleet_case('single', depth, direction, seed, cohort)
    n = len(c['vehicles'])
    lanes = list(range(n))
    if permute:
        Random(seed).shuffle(lanes)
        for name in ('layouts', 'bends', 'gate_times', 'score_spans_m', 'initial_offsets'):
            c[name] = [c[name][i] for i in lanes]
    c['physical_gate_audit'] = geometry(c)
    c['layout_seed'] = seed
    c['cohort_class'] = cohort
    c['lane_sources'] = lanes
    return c


def trial(case, jobs, stage, block, condition, arm, order, signal, layout_id, **details):
    return dict(id=f'{stage}_{block}_{NAMES[condition]}_{arm}', block=block, order=order,
                arm=arm, batch=stage, case=case, jobs=jobs, condition=condition, wind=signal,
                targets=case['vehicles'], layout_sha256=layout_id, **details)


def signal(case, condition, block):
    gates = sorted(g[2] for g in case['gate_times'])
    anchor = gates[25] if block % 2 else gates[12]
    return wind(round(1000 * anchor), SKY[condition], 0 if block % 2 else 600)


def development(stage='development', changes=None):
    changes = changes or {}
    configurations = dict(FIXED, **changes.get('fixed', {}))
    for block, direction in enumerate((1, -1), 1):
        case = layout(4.40, direction, 361, 2)
        condition = 'wind+' if direction > 0 else 'wind-'
        gust = signal(case, condition, 1)
        layout_id = content_hash(case)
        if stage == 'development':
            arms = ['A19', 'C130', 'A20', 'C150', 'U', 'A16', 'C130R', 'C150R']
        elif stage == 'guarded':
            arms = ['C130', 'C150', 'C150R', 'C130R']
        else:
            arms = list(changes['arms'])
        if block % 2 == 0:
            arms.reverse()
        for order, arm in enumerate(arms, 1):
            canonical = arm.removesuffix('R')
            if canonical in configurations:
                model, period = configurations[canonical]
                q, jobs = fixed(case, model, period)
                conf = configure(q, jobs, 65)
            else:
                period = GRIDS[canonical]
                delta = changes.get('extra_delta', {}).get(canonical, 0)
                bounded = stage=='guarded' or changes.get('bounded',False)
                q, jobs = grid(case, period, extra_delta=delta, online_slots=True, bounded=bounded)
                conf = configure(q, jobs, period//2, online=True, sigma=True, upgrades=(20, 22),
                                 cap=changes.get('edit_cap_us', {}).get(canonical, BUDGET_US), bounded=bounded)
            repeat = f'{stage}_{block}_{NAMES[condition]}_{canonical}' if arm != canonical else None
            yield trial(conf, jobs, stage, block, condition, arm, order, gust, layout_id,
                        period_ms=period, repeat_of=repeat)


def quality():
    """Rotate a single planned action across three vehicles and both directions."""
    arms = ['one19', 'two19', 'one22', 'mix20or22']
    for block in range(1, 7):
        direction = 1 if block <= 3 else -1
        condition = 'wind+' if direction > 0 else 'wind-'
        lane = (block-1) % 3
        c = technical_case(3, ('single', 4.40, direction, 371+lane))
        layout_id = content_hash(c)
        q, untouched = grid(c, 130, preplan=False)
        gate = round(1000*q['gate_times'][lane][2])
        base = max(j['release_ms'] for j in untouched if j['priority']==lane and
                   j['recovery_role']=='base' and j['release_ms']<=gate-260)
        gust = wind(gate, SKY[condition])
        offset = (lane if direction > 0 else 1-lane) % len(arms)
        for order, arm in enumerate(arms[offset:]+arms[:offset], 1):
            midmodel = (20 if lane != 1 else 22) if arm == 'mix20or22' else 19
            jobs = []
            for j in untouched:
                if j['priority'] == lane and j['release_ms'] == base and arm == 'one22':
                    j = dict(j, model=22)
                if j['priority'] == lane and j['release_ms'] == base+65 and arm in ('two19','mix20or22'):
                    j = dict(j, model=midmodel, optional=False)
                jobs.append(j)
            yield trial(configure(q, jobs, 65), jobs, 'quality', block, condition, arm, order,
                        gust, layout_id, contrast='targeted_quality', target=q['vehicles'][lane],
                        target_gate=3, gate_ms=gate, action_base_ms=base, action_midpoint_ms=base+65,
                        comparison_window_ms=[base, base+130], midpoint_model=midmodel)


def measured(path, frozen_rows):
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            raw = list(csv.DictReader(stream))
    else:
        raw = read(path)['runs']
    by_id = {r['id']: r for r in raw}
    if len(by_id) != len(raw) or set(by_id) != {r['id'] for r in frozen_rows}:
        raise ValueError(f'{path} must record every registered first run exactly once')

    def flag(r, name):
        return str(r.get(name)).lower() in ('true', '1')

    def number(r, name):
        value = r.get(name)
        if value in (None, ''):
            return None
        x = float(value)
        if not isfinite(x):
            raise ValueError((r['id'], name, value))
        return x

    results = {}
    for expected in frozen_rows:
        r = by_id[expected['id']]
        mandatory, on_time = number(r, 'mandatory'), number(r, 'mandatory_on_time')
        misses = number(r, 'base_misses')
        if misses is None and mandatory is not None and on_time is not None:
            misses = mandatory - on_time
        contacts = number(r, 'contact_count')
        if contacts is None and r.get('contact') not in ('', None):
            contacts = int(flag(r, 'contact'))
        cost = number(r, 'dpu_us')
        valid = (flag(r,'finished') and flag(r,'timing') and not flag(r,'unknown') and
                 not number(r,'disputed') and cost is not None and cost > 0)
        results[expected['block'],expected['condition'],expected['arm']] = dict(
            id=r['id'], valid=valid, cost=cost, contact=contacts, misses=misses,
            clearance=number(r,'min_cm'), bend=number(r,'bend_cm'),
            adopted=number(r,'on_time'), reserved=expected['admission']['reserved_us'])
    return results


def arm_data(results, arm):
    return [r for (_, _, a), r in sorted(results.items()) if a == arm]


def cost_average(runs):
    values = [r['cost'] for r in runs if r['valid']]
    return mean(values) if values else None


def calibration(probes, profile, bounded=False):
    anchor = arm_data(probes, 'A19')
    if len(anchor) != 2 or not all(r['valid'] and r['cost'] <= BUDGET_US for r in anchor):
        raise ValueError('the two A19 anchor trials need measured API and valid first-run timing')
    target = cost_average(anchor)
    sample = layout(4.40, 1, 361, 2)
    fixed_changes = {}
    for arm in ('A20', 'A16', 'U'):
        runs = arm_data(probes, arm)
        costs = [r['cost'] for r in runs if r['cost'] is not None and r['cost'] > 0]
        model, period = FIXED[arm]
        if len(costs) != 2:
            continue
        if arm == 'U':
            if max(costs) > BUDGET_US:
                next_period = max(107, ceil(period * max(costs) / BUDGET_US))
                fixed_changes[arm] = (model, min(next_period, 113))
        elif all(r['valid'] for r in runs) and abs(mean(costs)/target - 1) > .03:
            next_period = round(period * mean(costs) / target)
            # Respect the hold window and leave the original reference visible in development.
            proposed = max(106, min(195, next_period))
            if period != proposed and compact(fixed(sample,model,proposed)[1],profile)['feasible']:
                fixed_changes[arm] = (model, proposed)
    deltas = {}
    edit_caps = {}
    for arm in GRIDS:
        runs = [*arm_data(probes, arm), *arm_data(probes, arm+'R')]
        if len(runs) != 4 or not all(r['valid'] and r['misses'] is not None and
                                     r['contact'] is not None for r in runs):
            continue
        cost = cost_average(runs)
        if abs(cost/target-1) <= .03:
            continue
        api_per_adoption = [r['cost']/r['adopted'] for r in runs if r['adopted'] and r['adopted'] > 0]
        if not api_per_adoption:
            continue
        estimate = round((target-cost)/mean(api_per_adoption))
        if not estimate or not compact(grid(sample,GRIDS[arm],extra_delta=estimate,online_slots=True,
                                             bounded=bounded)[1],profile)['feasible']:
            continue
        deltas[arm] = estimate
        if estimate < 0:
            edit_caps[arm] = round(mean(r['reserved'] for r in runs) * target/cost)
    return dict(target_api_us=target, fixed=fixed_changes, extra_delta=deltas, edit_cap_us=edit_caps, bounded=bounded,
                arms=[*fixed_changes, *(x for arm in deltas for x in (arm,arm+'R'))])


def choose_grid(probes, target):
    candidates = []
    frozen_metrics = {}
    for priority, arm in enumerate(GRIDS):
        first, repeat = arm_data(probes, arm), arm_data(probes, arm+'R')
        all_runs = first + repeat
        if (len(all_runs) != 4 or not all(r['valid'] and r['cost'] <= BUDGET_US and
                                         r['contact'] is not None and r['misses'] is not None
                                         for r in all_runs)):
            continue
        noise = mean(abs(a['clearance']-b['clearance']) for a,b in zip(first,repeat)
                     if a['clearance'] is not None and b['clearance'] is not None) if all(
                         r['clearance'] is not None for r in all_runs) else None
        cost = cost_average(all_runs)
        metrics = dict(misses=sum(r['misses'] for r in all_runs), contacts=sum(r['contact'] for r in all_runs),
                       cost=cost, outside_three_percent=abs(cost/target-1)>.03, noise_cm=noise,
                       clearance=mean(r['clearance'] for r in all_runs) if noise is not None else None,
                       bend=mean(r['bend'] for r in all_runs) if all(r['bend'] is not None for r in all_runs) else None)
        frozen_metrics[arm] = metrics
        candidates.append((arm, priority, metrics))
    if not candidates:
        raise ValueError('neither online grid has two usable development/layout repeats under the API cap')
    rank = lambda m: (m['misses'], m['contacts'], m['outside_three_percent'])
    best = min(rank(m) for _, _, m in candidates)
    eligible = [(a, p, m) for a, p, m in candidates if rank(m) == best]
    clearances = [m['clearance'] for _, _, m in eligible if m['clearance'] is not None]
    if len(clearances) == len(eligible):
        noise = max(m['noise_cm'] for _, _, m in eligible)
        credible = [e for e in eligible if max(clearances)-e[2]['clearance'] <= noise]
        if len(credible) != len(eligible):
            eligible = credible
        # Within same-table clearance noise prefer lower measured device use.
    arm = min(eligible, key=lambda x:(x[2]['cost'], x[2]['bend'] if x[2]['bend'] is not None else float('inf'),
                                     x[1]))[0]
    if frozen_metrics[arm]['misses']:
        raise ValueError('both eligible grids missed mandatory development updates')
    return arm, frozen_metrics


def formal(configuration, cuts):
    # Independent seeds and cohort maps, mirrored in each extra-comparison condition.
    layouts = ((4.31, 1, 381, 2), (4.46, 1, 382, 2), (4.39, -1, 383, 1),
               (4.49, -1, 384, 2), (4.33, -1, 385, 2), (4.43, 1, 386, 1))
    period = GRIDS[configuration['grid']]
    base = configuration['fixed']
    for block, spec in enumerate(layouts, 1):
        case = layout(*spec, permute=True)
        layout_id = content_hash(case)
        q, jobs = grid(case, period, extra_delta=configuration['extra_delta'],
                       online_slots=True, bounded=configuration.get('bounded',False))
        online = dict(online=True, cap=configuration['edit_cap_us'],bounded=configuration.get('bounded',False))
        variants = {}
        for arm, (model, p) in base.items():
            fixed_case, fixed_jobs = fixed(case, model, p)
            variants[arm] = (configure(fixed_case, fixed_jobs, period//2), fixed_jobs, p)
        for arm, upgrades, sigma, segments in (('T',(),False,()), ('TC',(20,22),False,()),
                                               ('TCS',(20,22),True,()), ('C',(20,22),True,cuts)):
            variants[arm] = (configure(q,jobs,period//2,sigma=sigma,upgrades=upgrades,
                                       cuts=segments,**online), jobs, period)
        for idx, condition in enumerate(FLOW):
            arms = ['A19','A20','A16','C']
            if idx == (block-1) % 3:
                if base['U'] != base['A19']:
                    arms.append('U')
                arms.extend(('T','TC'))
                if cuts:
                    arms.append('TCS')
            rotation = (block-1+idx) % len(arms)
            arms = arms[rotation:] + arms[:rotation]
            if (block+idx) % 2 == 0:
                arms.reverse()
            for order, arm in enumerate(arms, 1):
                c, schedule, period_ms = variants[arm]
                yield trial(c, schedule, 'formal', block, condition, arm, order,
                            signal(case,condition,block),layout_id,period_ms=period_ms,
                            comparison='primary' if arm in ('A19','A20','A16','C') else 'ablation')


def segment_cuts(path):
    if path is None:
        return ()
    proof = read(path)
    cuts = proof.get('cuts', [])
    if not proof.get('qualified') or not proof.get('correctness_and_timing_passed'):
        return ()
    windows = proof.get('protected_window_ids', {})
    return tuple(c for c in cuts if c['model'] in (16,22) and
                 len(set(windows.get(f"{c['model']}:{c['cut']}", ()))) >= 3)


def frozen_development(out, stage, profile, binary):
    path = out/stage/'gate3_freeze.json'
    data = read(path)
    if (data['draft'] or data['binary_sha256'] != binary or data['profile_sha256'] != profile):
        raise ValueError(f'{path} was not frozen with the current runtime')
    return path, data['rows']


def equal_candidates(rows, probes, profile):
    result = {}
    for block, condition in ((b,FLOW[(b-1)%3]) for b in range(1,7)):
        cell = {r['arm']:r for r in rows if r['block']==block and r['condition']==condition}
        used = {tuple((j['model'],j['period_ms'])) for a in ('A19','A20','A16','U')
                if a in cell for j in cell[a]['jobs'][:1]}
        online = cell['C']
        target = cost_average(arm_data(probes,online['grid_arm']) + arm_data(probes,online['grid_arm']+'R'))
        offered = {}
        for arm in ('A19','A20','A16'):
            fixed_run = cell[arm]
            fixed_cost = cost_average(arm_data(probes,arm))
            if not fixed_cost:
                continue
            model, period = fixed_run['jobs'][0]['model'], fixed_run['period_ms']
            alternative = max(106,min(195,round(period*fixed_cost/target)))
            if (model,alternative) not in used and compact(
                    fixed(fixed_run['case'],model,alternative)[1],profile)['feasible']:
                offered[arm] = [model,alternative]
        result[f'{block}_{NAMES[condition]}'] = offered
    return result


def equal_rows(out, result_path, profile_sha, binary_sha):
    path, rows = frozen_development(out, 'formal', profile_sha, binary_sha)
    plan = read(path)
    runs = measured(result_path, rows)
    followup = []
    for block, condition in plan['equal_cost_positions']:
        current = runs[block,condition,'C']
        offered = plan['equal_cost_candidates'][f'{block}_{NAMES[condition]}']
        for order, (arm,(model,period)) in enumerate(offered.items(), 1):
            ref = runs[block,condition,arm]
            if not (ref['valid'] and current['valid']) or abs(current['cost']/ref['cost']-1) <= .03:
                continue
            source = next(r for r in rows if r['id']==ref['id'])
            case,jobs = fixed(source['case'],model,period)
            conf = configure(case,jobs,case['recovery']['midpoint_ms'])
            followup.append(trial(conf,jobs,'equal',block,condition,'Eq'+arm,order,source['wind'],
                                  source['layout_sha256'], supplement_to=ref['id'], compared_with=current['id'],
                                  trigger_delta_fraction=current['cost']/ref['cost']-1, period_ms=period))
    return followup, dict(formal_plan_sha256=digest(path), formal_results_sha256=digest(result_path))


def measured_campaign(out, stage, dev, corrected, segment, profile, binary):
    identity = dict(profile=digest(profile), binary=binary)
    path, registered = frozen_development(out, 'development', **identity)
    original = measured(dev, registered)
    quote = read(profile)
    evidence = dict(development_results_sha256=digest(dev), development_plan_sha256=digest(path))
    usable = any(len(runs)==4 and all(r['valid'] and r['cost']<=BUDGET_US and r['misses']==0 for r in runs)
                 for a in GRIDS for runs in (arm_data(original,a)+arm_data(original,a+'R'),))
    if stage=='guarded':
        if usable:
            return [], evidence
        return list(development('guarded')), dict(evidence, release_guard=RELEASE_GUARD,
                                                 reason='development grids failed mandatory-flight checks')
    guarded = out/'analysis/guarded/time_joint_audit.json'
    bounded = guarded.is_file()
    if bounded:
        guard_path, definitions = frozen_development(out,'guarded',**identity)
        original.update(measured(guarded,definitions))
        evidence.update(guarded_results_sha256=digest(guarded),guarded_plan_sha256=digest(guard_path),
                        release_guard=RELEASE_GUARD)
    changes = calibration(original, quote, bounded)
    evidence['development_calibration']=changes
    if stage == 'calibrate':
        if changes['arms']:
            return list(development('calibrate', changes)), evidence
        return [], evidence
    probes = dict(original)
    settings = dict(FIXED)
    final_deltas = {}
    final_caps = {}
    if corrected:
        path, registered = frozen_development(out, 'calibrate', **identity)
        plan = read(path)
        if plan['development_results_sha256'] != digest(dev):
            raise ValueError('calibration was registered from different development measurements')
        actual = measured(corrected, registered)
        evidence.update(calibration_plan_sha256=digest(path), calibration_results_sha256=digest(corrected))
        for arm in changes['arms']:
            runs = arm_data(actual, arm)
            if len(runs) != 2 or not all(r['valid'] and r['cost'] <= BUDGET_US for r in runs):
                continue
            if arm in changes['fixed']:
                settings[arm] = changes['fixed'][arm]
            else:
                pair = arm.removesuffix('R')
                if not all(r['valid'] and r['cost'] <= BUDGET_US for r in
                           arm_data(actual,pair)+arm_data(actual,pair+'R')):
                    continue
                final_deltas[pair] = changes['extra_delta'][pair]
                final_caps[pair] = changes['edit_cap_us'].get(pair,BUDGET_US)
            probes.update({k:v for k,v in actual.items() if k[2]==arm})
    if any(r['cost'] is not None and r['cost'] > BUDGET_US for r in arm_data(probes,'U')):
        settings['U'] = settings['A19']
    arm, contenders = choose_grid(probes, changes['target_api_us'])
    conf = dict(grid=arm, fixed=settings, extra_delta=final_deltas.get(arm, 0), bounded=bounded,
                edit_cap_us=final_caps.get(arm,BUDGET_US))
    cuts = segment_cuts(segment)
    rows = [dict(r,grid_arm=arm) for r in formal(conf, cuts)]
    evidence.update(configuration=conf, selection_metrics=contenders,
                    omitted_ablations={arm: reason for arm, reason in (
                        ('U', 'same fixed model and period as A19' if settings['U']==settings['A19'] else None),
                        ('TCS', 'same whole-network risk ordering as C' if not cuts else None)) if reason},
                    segment_mode='yield' if cuts else 'whole', qualified_cuts=cuts,
                    segment_evidence_sha256=digest(segment) if segment else None,
                    equal_cost_positions=[[b,FLOW[(b-1)%3]] for b in range(1,7)],
                    equal_cost_candidates=equal_candidates(rows,probes,quote))
    return rows, evidence


def model_hashes():
    with (HANDOFF/'models.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = {int(r['logical_id']): r for r in csv.DictReader(stream)}
    results = {}
    for model in MODELS:
        row = rows[model]
        actual = digest(HANDOFF/row['elf'])
        if actual != row['elf_sha256']:
            raise ValueError(f'model {model} differs from the verified handoff')
        results[model] = dict(elf=row['elf'], sha256=actual, kernel=row['kernel'])
    return results


def freeze_campaign(folder, rows, stage, profile_path, binary=None, **details):
    profile = read(profile_path)
    if not profile.get('seven_models') or set(profile['allowed_models']) != set(MODELS):
        raise ValueError('expected the verified seven-model profile')
    fingerprint = digest(binary) if binary else None
    path = folder/'gate3_freeze.json'
    if path.is_file():
        from .frozen_schedule import open_schedule
        old,_ = open_schedule(path)
        if (old['profile_sha256'], old['binary_sha256']) != (digest(profile_path), fingerprint):
            raise ValueError(f'{path} already exists with a different profile or binary')
        if not details.get('draft') or old['base19_trials_sha256'] == digest(Path(__file__)):
            return
        if not old.get('draft') or (folder/'positions').exists():
            raise ValueError(f'{path} already contains a registered campaign')
        path.unlink()
    rows = list(rows)
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('no campaign rows or duplicated trial IDs')
    for r in rows:
        check = compact(r['jobs'], profile)
        if check['slots'] > MAX_SLOTS or not check['feasible']:
            raise ValueError((r['id'], check))
    hashes = model_hashes()
    here = Path(__file__)
    freeze_layout(folder, rows, stage, 0, profile_path=profile_path, time_joint=True,
                  base19_trials_sha256=digest(here), binary_sha256=fingerprint,
                  model_elf_sha256=hashes, model_manifest_sha256=digest(HANDOFF/'models.csv'),
                  plugin_sha256=digest(PLUGIN) if PLUGIN.is_file() else None, budget_us=BUDGET_US,
                  scoring_sha256={f: digest(here.with_name(f)) for f in (
                      'gate_risk_trials.py', 'large_pool_flight.py', 'time_joint_audit.py', 'turn_score.py')},
                  **details)
    sim = read(folder/'sim_model16.json')
    for v, location in zip(rows[0]['case']['vehicles'], rows[0]['case']['offsets']):
        sim['Vehicles'][v].update(zip('XYZ', location))
    write_json(folder/'sim_model16.json', sim)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('grid', 'development', 'quality', 'guarded', 'calibrate', 'formal','equal'))
    parser.add_argument('out', type=Path, nargs='?', default=OUT)
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--draft', action='store_true', help='write non-frozen development/quality plans')
    parser.add_argument('--development-results', type=Path,
                        help='development audit JSON or measured CSV keyed by frozen trial IDs')
    parser.add_argument('--calibrated-results', type=Path,
                        help='optional audit of the single registered calibration round')
    parser.add_argument('--segment-evidence', type=Path,
                        help='JSON with qualified cuts and distinct protected window IDs')
    parser.add_argument('--formal-results', type=Path, help='first-run API for activating pre-registered supplements')
    args = parser.parse_args()
    out = args.out
    stage = args.stage
    if stage == 'grid':
        grid_replay(out)
        return
    runtime_profile = out/'runtime/seven_profile.json'
    profile = args.profile or (runtime_profile if runtime_profile.is_file() else PROFILE)
    binary = args.binary or out/BINARY
    if not args.draft and not binary.is_file():
        parser.error(f'expected the current ARM binary at {binary}, or use --draft for offline plans')
    if args.draft and stage not in ('development','quality'):
        parser.error('--draft is available for development and quality only')
    root = out/'draft' if args.draft else out
    folder = root/stage
    evidence = {}
    if stage == 'development':
        rows = development()
    elif stage == 'quality':
        rows = quality()
    elif stage == 'equal':
        result_path = args.formal_results or out/'analysis/formal/time_joint_audit.json'
        rows,evidence = equal_rows(out,result_path,digest(profile),digest(binary))
    else:
        dev = args.development_results or out/'analysis/development/time_joint_audit.json'
        corrected = args.calibrated_results or out/'analysis/calibrate/time_joint_audit.json'
        rows, evidence = measured_campaign(out, stage, dev, corrected if corrected.is_file() else None,
                                           args.segment_evidence, profile, digest(binary))
    if not rows:
        print(f'{stage}: no additional trials are eligible')
        return
    freeze_campaign(folder, rows, stage, profile, None if args.draft else binary, draft=args.draft, **evidence)


if __name__ == '__main__':
    main()
