"""Freeze the model-19 identity swap and staggered fleet comparisons."""
import argparse
from copy import deepcopy
from pathlib import Path

from .base19_trials import BUDGET_US, configure, model_hashes
from .fleet24 import check_calendar
from .frozen_schedule import open_schedule
from .gate3_timing import freeze as freeze_layout
from .gate_rescue19 import ANCHOR, PLUGIN, WINDOW, acceleration, make, read, scene, store
from .fullroute_plan import gates, reference, write_json
from .run_single_period_contrast import digest

SWAP = (
    (23, ('B53', 'A', 'F60')), (10, ('A', 'F60', 'B53')), (38, ('F60', 'B53', 'A')),
    (10, ('F60', 'B53', 'A')), (38, ('B53', 'A', 'F60')), (23, ('A', 'F60', 'B53')),
    (38, ('A', 'F60', 'B53')), (23, ('F60', 'B53', 'A')), (10, ('B53', 'A', 'F60')),
)
BLOCKS = (
    (48, -1, 0, 'ELMAH'), (48, 0, 0, 'MHALE'), (48, -1, 3, 'HMLEA'),
    (60, -1, 0, 'LHAEM'), (60, 0, 0, 'AEMLH'), (60, -1, 2, 'EMLHA'),
    (60, -1, 4, 'MLHAE'), (60, -1, 6, 'HAEML'),
)
PERIOD = dict(A=106, E=99, M=82, L=106, H=60)
COUNT = {48: dict(A=10026, E=10735, M=12960, L=10738, H=17712),
         60: dict(A=12533, E=13419, M=16200, H=22140)}
L60 = {0: 13421, 2: 13424, 4: 13421, 6: 13420}


def freeze_swap(out):
    profile = out / 'runtime/seven_profile.json'
    previous = out.parent / 'central_local53_overload_20261218_001/slot_01/local53_01/config.json'
    old = read(previous)['case']
    board = read(profile)
    manifest = []
    for slot, (phase, roles) in enumerate(SWAP, 1):
        row = make(slot, phase, -1, roles, 0, board)
        row.update(batch='identity_swap', id=f'swap_{slot:02d}')
        for key in ('layouts', 'bends', 'gate_times', 'score_spans_m', 'initial_offsets',
                    'gate_widths', 'offsets'):
            assert row['case'][key] == old[key]
        assert row['stagger_ms'] == (0, 0, 0)
        store(out, row, profile)
        path = out / f'slot_{slot:02d}/gate3_freeze.json'
        _, rows = open_schedule(path)
        saved = next(rows)
        manifest.append(dict(slot=slot, id=row['id'], phase_ms=phase, wind=-1, roles=row['roles'],
                             planned=len(row['jobs']), slack_us=saved['admission']['min_slack_us'],
                             sha256=digest(path)))
    assert sum(r['planned'] for r in manifest) == 7215
    assert min(r['slack_us'] for r in manifest) == 1935
    write_json(out / 'analysis/swap_freeze.json',
               dict(rows=manifest, reference_sha256=digest(previous), profile_sha256=digest(profile)))


def fleet_scene(n, rotate, period):
    c = scene()
    baseline = {key: c[key][0] for key in ('layouts', 'bends', 'gate_times', 'score_spans_m', 'initial_offsets')}
    c.update(vehicles=[f'Drone{i+1}' for i in range(n)], lane_sources=list(range(n)),
             offsets=[[0., 40.*(i-(n-1)/2), 0.] for i in range(n)],
             initial_phase_ms=[((i+rotate)%n)*period//n for i in range(n)])
    gate3_width = c['gate_widths']['Drone1']['3']
    assert abs(gate3_width-c['bar_m']-1.620)<1e-9
    c['gate_widths'] = {v: {'3': gate3_width} for v in c['vehicles']}
    delta = [1650*((i%7)-3) for i in range(n)]
    for key in baseline:
        c[key] = []
    for shift in delta:
        t = shift/1000
        layout = deepcopy(baseline['layouts'])
        first, *tail = layout['segments']
        first['duration'] += t
        for seg in tail:
            seg['start_time'] += t
            seg['coefficients'][0][0] += 5*t
        tail[-1]['duration'] -= t
        c['layouts'].append(layout)
        assert abs(acceleration(layout)-4.40)<.01
        assert all(seg['duration']>0 for seg in layout['segments'])
        for seg in tail:
            for d in (0, 1, 2):
                assert max(abs(reference(layout, seg['start_time']-1e-8, d)
                               -reference(layout, seg['start_time'], d)))<1e-6
        g1, g2, g3, g4 = baseline['gate_times']
        times = [g1, g2+t, g3+t, g4]
        assert min(b-a for a,b in zip(times,times[1:]))>.1
        c['gate_times'].append(times)
        c['bends'].append([[a+t,b+t] for a,b in baseline['bends']])
        c['score_spans_m'].append([[a+5*t,b+5*t] for a,b in baseline['score_spans_m']])
        c['initial_offsets'].append(baseline['initial_offsets'][:])
    # Lateral profiles are translations in x of the same monotone curve.
    # At a shared x, their maximum y difference is bounded by 2.25 m/s
    # times the temporal shift. Include four additional metres for the
    # longitudinal span of oblique gate geometry and the aircraft body.
    for i in range(n):
        assert len(list(gates(c, i)))==4
        if i:
            assert 40.-2.25*(abs(delta[i]-delta[i-1])/1000+4./5.)>14.
    return c, delta


def demand(c, shifts, arm, fallback=False):
    jobs = []
    bounds = {}
    for i, (v, phase, shift) in enumerate(zip(c['vehicles'], c['initial_phase_ms'], shifts)):
        grid = list(range(phase,c['duration_ms'],PERIOD[arm]))
        base = range(((i+c['phase_rotation'])%len(shifts))*106//len(shifts),c['duration_ms'],106)
        a = max(t for t in base if t<=WINDOW[0]+shift)
        b = min(t for t in base if t>WINDOW[1]+shift)
        bounds[v] = [a,b]
        added = set(range(a+53,b,106)) if arm=='L' else set()
        times = sorted(set(grid)|added)
        # Adjacent release phases protect opposite parities so protection
        # doesn't put the whole fleet into the first half of every 120 ms.
        parity = ((i+c['phase_rotation'])%len(shifts))%2
        for k,t in enumerate(times):
            segment = 2*sum(t>=end*1000 for _,end in c['bends'][i])+int(
                any(begin*1000<=t<end*1000 for begin,end in c['bends'][i]))
            gap = times[k+1]-t if k+1<len(times) else PERIOD[arm]
            optional = fallback and k%2!=parity
            jobs.append(dict(vehicle=v,priority=i,release_ms=t,period_ms=gap,model=19,segment=segment,
                             optional=optional,recovery_role='base',
                             study_role='inserted' if t in added else
                             'overload_optional' if optional else 'base'))
    return sorted(jobs,key=lambda j:(j['release_ms'],j['priority'])),bounds


def slim(check):
    return {k:v for k,v in check.items() if k!='rows'}


def fleet_row(profile, block, n, wind, rotate, arm, slot, technical):
    base, shifts = fleet_scene(n,rotate,PERIOD[arm])
    base['phase_rotation'] = rotate
    jobs,bounds = demand(base,shifts,arm)
    total = len(jobs)
    expected = L60[rotate] if n==60 and arm=='L' else COUNT[n][arm]
    assert total==expected,(n,rotate,arm,total,expected)
    budget = 1000*base['duration_ms']
    strict = slim(check_calendar(jobs,profile,budget))
    old_limit = slim(check_calendar(jobs,profile,BUDGET_US))
    aligned_protection = None
    if not strict['feasible']:
        assert arm=='H' and strict['first_failed']
        counts = {v:0 for v in base['vehicles']}
        aligned = []
        for j in jobs:
            v = j['vehicle']
            aligned.append(dict(j,optional=bool(counts[v]%2)))
            counts[v] += 1
        aligned_protection = slim(check_calendar(aligned,profile,budget))
        jobs,_ = demand(base,shifts,arm,True)
    accepted = slim(check_calendar(jobs,profile,budget))
    assert accepted['feasible'], (arm,accepted)
    ticks = sorted({t for a,b in bounds.values() for t in (a,b)})
    concurrency = max(sum(a<=t<b for a,b in bounds.values()) for t in ticks)
    assert concurrency<=(7 if n==48 else 9)
    c = configure(base,jobs,65)
    c.update(fleet60_study=True,fleet60_best_effort=not strict['feasible'],api_budget_us=budget)
    c['recovery'].update(hetero_grid=True,admission=False,half_width_m=.81-c['body_plus_margin_m'],
                         edited_api_cap_us=budget)
    wave = [[t,[0.,-wind*v[1],0.]] for t,v in read(ANCHOR/'wind.json')['schedule']]
    return dict(id=f'{"tech" if technical else "fleet"}_{slot:02d}_{n}_{arm}',
                block=block,n=n,order=slot,case=c,jobs=jobs,bounds=bounds,shifts_ms=shifts,
                wind=wave,condition='wind-' if wind else 'calm',arm=arm,rotation=rotate,
                raw_demand=total,strict_admission=strict,legacy_limit=old_limit,
                reserved=accepted,aligned_protection=aligned_protection,
                peak_local_vehicles=concurrency,targets=c['vehicles'])


def freeze_fleet(out, stage, *, offline=False):
    profile = out/'runtime/seven_profile.json'
    binary = out/'runtime/fleet_board/arm_resources/ps_central_admission'
    previous = out.parent/'central_local53_overload_20261218_001/slot_01/sim_model16.json'
    technical = stage=='technical'
    specs = [(1,48,0,0,'A'), (2,60,0,0,'A')] if technical else [
        (block,n,w,q,arm) for block,(n,w,q,order) in enumerate(BLOCKS,1) for arm in order]
    manifest = []
    p = read(profile)
    for slot, (block,n,w,q,arm) in enumerate(specs,1):
        r = fleet_row(p,block,n,w,q,arm,slot,technical)
        m = {k:v for k,v in r.items() if k not in ('jobs','case','wind','targets','bounds','shifts_ms')}
        m['slot'] = slot
        if not offline:
            assert binary.is_file()
            folder = out/f'{stage}_{slot:02d}'
            frozen = folder/'gate3_freeze.json'
            freeze_layout(folder,[r],stage,0,profile_path=profile,binary_sha256=digest(binary),
                          model_elf_sha256=model_hashes(),plugin_sha256=digest(PLUGIN),
                          budget_us=r['case']['api_budget_us'],plan_source_sha256=digest(Path(__file__)))
            sim = read(previous)
            template = sim['Vehicles']['Drone1']
            sim['Vehicles'] = {v:dict(template,**dict(zip('XYZ',xyz)))
                               for v,xyz in zip(r['case']['vehicles'],r['case']['offsets'])}
            write_json(folder/'sim_model16.json',sim)
            m['sha256'] = digest(frozen)
        manifest.append(m)
    if not technical:
        assert sum(r['raw_demand'] for r in manifest)==575080
        assert sum(r['raw_demand'] for r in manifest if r['arm']!='H')==411244
        assert min(r['reserved']['min_slack_us'] for r in manifest if r['n']==48 and r['arm']=='L')==3290
        assert min(r['reserved']['min_slack_us'] for r in manifest if r['n']==60 and r['arm']=='L')==2935
    suffix = 'preflight' if offline else 'freeze'
    write_json(out/f'analysis/{stage}_{suffix}.json',dict(rows=manifest,profile_sha256=digest(profile)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=['swap','technical','fleet'])
    parser.add_argument('--offline',action='store_true')
    args = parser.parse_args()
    if args.stage=='swap':
        freeze_swap(args.output.resolve())
    else:
        freeze_fleet(args.output.resolve(),args.stage,offline=args.offline)
