"""Offline 48-lane fixed search. Historical flight estimates are development only."""
import argparse
import csv
import heapq
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter
from typing import NamedTuple

import numpy as np

from .base19_trials import tagged
from .fleet24 import check_calendar
from .hetero_fixed import read_errors
from .local53_fleet_plan import demand, fleet_scene
from .run_single_period_contrast import digest

ROOT = Path('controller_architecture_study/results')
OLD = ROOT / 'central_local53_fleet_20261218_001'
DEV = ROOT / 'central_45_hetero_gatewidth_20261217_003/analysis/development/aircraft.csv'
ERRORS = ROOT / 'central_45_seven_segment_20261216_001/offline/state_error.csv'
PROFILE = OLD / 'runtime/seven_profile.json'
OUTPUT = ROOT / 'central_48_parallel_20261219_001/fleet48/search'
MODELS = (16, 19, 20, 21, 22, 23, 24)
PERIODS = (53, 60, 70, 75, 80, 82, 85, 90, 95, 99, 100, 106, 113, 120, 130, 140, 150, 160, 180)
BUDGET = 22_140_000


class Fixed(NamedTuple):
    model: int
    period: int
    phase: int
    priority: int


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evidence(profile):
    fleet = [r for r in read_csv(OLD/'analysis/fleet_aircraft.csv') if r['n'] == '48']
    trials = [r for r in read_csv(OLD/'analysis/fleet_trials.csv') if r['n'] == '48']
    arms = {}
    for arm in 'AEMLH':
        rows = [r for r in fleet if r['arm'] == arm]
        arms[arm] = dict(n=len(rows), third_contacts=sum(r['third_contact']=='True' for r in rows),
                         clean=sum(r['clean_finish']=='True' for r in rows),
                         missed=sum(int(r['on_time']) < int(r['planned']) for r in rows))
    batches = {}
    for shift in sorted({int(r['shift_ms']) for r in fleet}):
        rows = [r for r in fleet if int(r['shift_ms']) == shift and r['arm'] in ('A','E')]
        # Smooth small samples toward the fleet population; equal calm/wind weights.
        by_wind = []
        for wind in ('calm', 'wind-'):
            group = [r for r in rows if r['wind']==wind]
            n = len(group)
            contact = (sum(r['third_contact']=='True' for r in group)+1)/(n+12)
            clearance = mean(float(r['third_cm']) for r in group if r['third_cm'])
            by_wind.append(contact + max(0., 10-clearance)/100)
        batches[shift] = mean(by_wind)
    dev = read_csv(DEV)
    models = {}
    for model in (16, 19, 20):
        rows = [r for r in dev if r['run'].endswith('_A'+str(model))]
        models[model] = dict(n=len(rows), contacts=sum(bool(r['bars']) for r in rows),
            incomplete=sum(int(r['passed_gates'])<4 for r in rows),
            mean_clearance_cm=mean(float(r['min_cm']) for r in rows if r['min_cm']),
            api_per_adoption=sum(int(r['dpu_us']) for r in rows)/sum(int(r['adopted']) for r in rows))
    costs = {m:profile['costs'][str(m)] for m in MODELS}
    good = [r for r in trials if r['arm'] in ('A','E','L') and r['all_timing']=='True']
    api19 = mean(int(r['dpu_us'])/int(r['started']) for r in good)
    step19 = max(int(r['ps_dpu_service_us'])/int(r['started']) for r in good)
    # Transfer only the observed model-19 fleet inflation to unmeasured models.
    actual = {m:round(max(costs[m]['api_us']*api19/costs[19]['api_us'],
                           models.get(m, {}).get('api_per_adoption', 0))) for m in MODELS}
    steps = {m:round(max(costs[m]['service_us']+80, costs[m]['service_us']*step19/costs[19]['service_us']))
             for m in MODELS}
    # Previous successful preplanned L is the largest validated short-window sample load.
    sample_limits = {w:0 for w in (53,106,180)}
    for rotation in (0,3):
        c, shifts = fleet_scene(48,rotation,106)
        jobs, _ = demand(dict(c,phase_rotation=rotation),shifts,"L")
        release = np.array([j["release_ms"] for j in jobs])
        for w in sample_limits:
            sample_limits[w] = max(sample_limits[w],int((np.searchsorted(release,release+w)-np.searchsorted(release,release)).max()))
    return dict(arms=arms, batch_risk=batches, models=models, actual_api=actual, busy_step=steps,
                sample_limits=sample_limits,
                teacher=read_errors(), calibration_trials=[r['id'] for r in good],
                api19_mean=api19, step19_max=step19,
                source_sha256={str(p):digest(p) for p in (OLD/'analysis/fleet_aircraft.csv',
                    OLD/'analysis/fleet_trials.csv', DEV, ERRORS, PROFILE)})


def configuration(case, table):
    """Return case with phases and ordinary tagged jobs, remapped by original lane index.

    case['lane_sources'][vehicle index] must be a permutation of table's source lanes.
    Priority travels with the lane. Segment is always derived from the actual route.
    """
    lane_sources = case.get('lane_sources', list(range(len(table))))
    if sorted(lane_sources) != list(range(len(table))) or len(case['vehicles']) != len(table):
        raise ValueError('lane_sources must be a complete zero-based permutation')
    q = dict(case, initial_phase_ms=[table[i].phase for i in lane_sources])
    jobs = []
    for vehicle, windows, lane in zip(q['vehicles'], q['bends'], lane_sources):
        f = table[lane]
        for t in range(f.phase, q['duration_ms'], f.period):
            segment = 2*sum(t>=b*1000 for _,b in windows)+int(any(a*1000<=t<b*1000 for a,b in windows))
            jobs.append(tagged(dict(vehicle=vehicle, release_ms=t, period_ms=f.period,
                                    model=f.model, priority=f.priority, segment=segment)))
    return q, sorted(jobs, key=lambda j:(j['release_ms'],j['priority']))


class Search:
    def __init__(self, case, shifts, profile, ev):
        self.case, self.shifts = case, shifts
        self.costs, self.ev = profile['costs'], ev
        self.n, self.horizon = len(shifts), case['duration_ms']
        self.target = sum(len(range(f.phase,self.horizon,f.period))*ev['actual_api'][19]
                          for f in self.uniform(19,99))
        self.arrivals, self.journal, self.cache = {}, [], {}
        self.risk = np.array([ev['batch_risk'][s] for s in shifts])
        self.risk /= self.risk.mean()
        self.gates = np.array([1000*g[2] for g in case['gate_times']])

    def uniform(self, model, period):
        return tuple(Fixed(model,period,i*period//self.n,i) for i in range(self.n))

    def releases(self, f):
        key = f.period, f.phase
        if key not in self.arrivals:
            self.arrivals[key] = np.arange(f.phase,self.horizon,f.period,dtype=np.int64)
        return self.arrivals[key]

    def calendar(self, table, busy=False):
        # Equal release-relative freshness deadlines imply nominal EDF is release
        # order. Priority breaks coincident releases. Never double-charge 6ms reserve.
        order = sorted(range(self.n), key=lambda i:table[i].priority)
        fs = [table[i] for i in order]
        sizes = [len(self.releases(f)) for f in fs]
        release = np.concatenate([self.releases(f) for f in fs])
        cost = [self.ev['busy_step'][f.model] if busy else
                self.costs[str(f.model)]['service_us']+80 for f in fs]
        idx = np.argsort(release, kind='stable')
        release = release[idx]*1000
        service = np.repeat(cost,sizes)[idx]
        lanes = np.repeat(order,sizes)[idx]
        prefix = np.cumsum(service)
        finish = prefix + np.maximum.accumulate(release+24000-prefix+service)
        delay = finish-release-24000
        peaks, sample_counts = {}, {}
        for win in (53,106,180):
            end = np.searchsorted(release, release+1000*win, side='left')
            # Include all jobs at the left release, even coincident ones.
            start = np.searchsorted(release,release,side='left')
            p = np.r_[0,prefix]
            peaks[win] = int((p[end]-p[start]).max())
            sample_counts[win] = int((end-start).max())
        return int((6000-delay).min()), peaks, sample_counts, delay, lanes, release

    def control_proxy(self, table, delay, lanes, release):
        arms = self.ev['arms']
        # E versus A establishes a measured period gradient. Fast static
        # extrapolation stops at 99ms because 82/60 were overloaded.
        slope = max(.001, (arms['A']['third_contacts']/arms['A']['n'] -
                          arms['E']['third_contacts']/arms['E']['n'])/7)
        base = arms['E']['third_contacts']/arms['E']['n']
        dev = self.ev['models']
        teacher = self.ev['teacher']
        out = []
        for i,f in enumerate(table):
            period = base + slope*(f.period-99) if f.period>=99 else base
            # Faster individual schedules below 99ms have no identified fixed
            # closed-loop slope: prefer modest extrapolation only as a tie breaker.
            period -= max(0,99-f.period)*slope*.1
            if f.model in dev:
                rate = dev[f.model]['contacts']/dev[f.model]['n']
                measured = rate-dev[19]['contacts']/dev[19]['n']
                # Same legacy model/period combination jointly observed; shrink
                # heavily because period and model effects are confounded.
                model = .25*measured
            else:
                # Only a weak teacher prior plus uncertainty for unflown models.
                model = .007 + .012*(teacher[f.model][1]/teacher[19][1]-1)
            # Queue delay near the known difficult segment and nominal command
            # age at gate are tiny ranking terms, not measured collision effects.
            window = (lanes==i) & (abs(release/1000-self.gates[i])<=900)
            q = float(np.mean(delay[window]))/6000 if window.any() else 1.
            age = (self.gates[i]-f.phase-8)%f.period/f.period
            out.append(self.risk[i]*(period+model+.004*q+.001*age))
        return float(np.mean(sorted(out,reverse=True)[:max(1,self.n//5)])), float(np.mean(out))

    def evaluate(self, table, stage='oracle', move='grid'):
        if table in self.cache:
            return self.cache[table]
        quote = sum(len(self.releases(f))*self.costs[str(f.model)]['api_us'] for f in table)
        actual = sum(len(self.releases(f))*self.ev['actual_api'][f.model] for f in table)
        reason, slack, busy_slack, peaks, counts, proxy = '', None, None, {}, {}, None
        if any(f.period+55>250 for f in table):
            reason = 'held_command_release_grid'
        elif quote>BUDGET or actual>BUDGET:
            reason = 'total_api_budget'
        else:
            slack, _, counts, _, _, _ = self.calendar(table)
            if slack<=0:
                reason = 'nominal_deadline'
            elif any(counts[w]>limit for w,limit in self.ev["sample_limits"].items()):
                reason = "historical_short_window_sampling_limit"
            else:
                busy_slack, peaks, _, delay, lanes, release = self.calendar(table,True)
                if busy_slack<=500:
                    reason = 'calibrated_deadline'
                elif any(value>.90*win*1000 for win,value in peaks.items()):
                    reason = 'calibrated_rolling_release_service_90pct'
                else:
                    proxy = self.control_proxy(table,delay,lanes,release)
        near = abs(actual/self.target-1)<=.03
        score = None if proxy is None else (*proxy,-busy_slack,abs(actual-self.target))
        row = dict(index=len(self.journal)+1, stage=stage, move=move, quote_us=quote,
                   estimated_api_us=actual, near=near, reason=reason or 'feasible',
                   nominal_slack_us=slack,busy_slack_us=busy_slack,peak_service_us=peaks,peak_samples=counts,
                   score=score, configuration=table)
        self.journal.append(row)
        self.cache[table] = row
        return row


def mutation(search, a, rng, step):
    n = len(a)
    i,j = rng.sample(range(n),2)
    x,y = a[i],a[j]
    b = list(a)
    move = step%6
    if move==0:
        m = rng.choice(MODELS)
        t = round(x.period*search.ev['actual_api'][m]/search.ev['actual_api'][x.model])
        t = min(PERIODS,key=lambda p:abs(p-t)) if step<2000 else max(53,min(180,t))
        b[i] = Fixed(m,t,x.phase%t,x.priority)
    elif move==1:
        t = rng.choice(PERIODS) if step<800 else max(53,min(180,x.period+rng.choice((-3,-2,-1,1,2,3))))
        b[i] = x._replace(period=t,phase=x.phase%t)
    elif move==2:
        b[i] = x._replace(phase=(x.phase+rng.choice((-5,-3,-2,-1,1,2,3,5)))%x.period)
    elif move==3:
        b[i],b[j] = Fixed(y.model,y.period,x.phase%y.period,x.priority),Fixed(x.model,x.period,y.phase%x.period,y.priority)
    elif move==4:
        b[i],b[j] = x._replace(priority=y.priority),y._replace(priority=x.priority)
    else:
        # Give high-risk lane a shorter period, pay on another lane.
        if search.risk[i]<search.risk[j]:
            i,j,x,y=j,i,y,x
        d = rng.choice((1,2,3,6,8))
        t,u=max(53,x.period-d),min(180,y.period+d)
        b[i],b[j]=x._replace(period=t,phase=x.phase%t),y._replace(period=u,phase=y.phase%u)
    return tuple(b), ('model','period','phase','swap','priority','paired_period')[move]


def rank(row, near=False):
    if row['score'] is None:
        return (2, abs(row['estimated_api_us']))
    return (int(near and not row['near']), *row['score'])


def run_search(s, limits=(2000,4000)):
    rng = Random(481219)
    starts = {f'19_{t}':s.uniform(19,t) for t in (99,106,82,60)}
    # Explicit menu sweep, including every model and period.
    for m,t in itertools.product(MODELS, PERIODS):
        s.evaluate(s.uniform(m,t),'uniform_menu',f'{m}/{t}')
    for k,a in starts.items():
        s.evaluate(a,'reference',k)
    base = starts['19_99']
    ordered = sorted(range(s.n),key=lambda i:s.risk[i],reverse=True)
    difficulty = list(base)
    mixed = list(base)
    for i in ordered[:s.n//4]:
        f = base[i]
        difficulty[i] = f._replace(period=95,phase=f.phase%95)
    for i in ordered[-s.n//4:]:
        f = base[i]
        difficulty[i] = f._replace(period=106)
    for i in ordered[::max(1,s.n//8)]:
        f = base[i]
        mixed[i] = f._replace(model=20,period=130)
    seeds = [base,tuple(difficulty),tuple(mixed)]
    for name,a in zip(('uniform','difficulty','mixed'),seeds):
        s.evaluate(a,'seed',name)
    # Maintain multiple walks. Feasible seed variants are kept; infeasible
    # initial mixed/difficulty seeds fall back to base with independent moves.
    walks = [a if s.cache[a]['score'] is not None else base for a in seeds]
    if s.cache[base]['score'] is None:
        raise RuntimeError('19/99 reference did not pass the declared offline screen')
    checkpoints = {}
    attempts = 0
    best = near_best = mixed_best = base
    for limit in limits:
        while len(s.journal)<limit:
            k = attempts%len(walks)
            a = walks[k]
            b, move = mutation(s,a,rng,attempts//3+k)
            attempts += 1
            if b in s.cache:
                continue
            r = s.evaluate(b,f'to_{limit}',f'walk{k}:{move}')
            if rank(r,k==1)<rank(s.cache[a],k==1):
                walks[k]=b
            # Independent mixed walk stays mixed once a mixed table is viable.
            if rank(r)<rank(s.cache[best]):
                best=b
            if rank(r,True)<rank(s.cache[near_best],True):
                near_best=b
            if len({f.model for f in b})>1 and r['score'] is not None:
                if mixed_best==base or rank(r,True)<rank(s.cache[mixed_best],True):
                    mixed_best=b
            if attempts%250==0:
                # Start around the best near-cost or previously retained mixed table.
                walks[1],walks[2]=near_best,mixed_best
        # Include menu/seed entries in checkpoint ranking.
        viable = [a for a,r in s.cache.items() if r['score'] is not None]
        best = min(viable,key=lambda a:rank(s.cache[a]))
        near_best = min(viable,key=lambda a:rank(s.cache[a],True))
        mix = [a for a in viable if len({f.model for f in a})>1]
        mixed_best = min(mix,key=lambda a:rank(s.cache[a],True)) if mix else best
        checkpoints[str(limit)] = dict(best=s.cache[best],near=s.cache[near_best],mixed=s.cache[mixed_best],
                                         rejected=dict(Counter(r['reason'] for r in s.journal)), attempts=attempts)
    return starts, checkpoints, dict(strong19_99=base, best=best, near=near_best, mixed=mixed_best)


def small_grid(case, shifts, profile, ev):
    small = dict(case, vehicles=case['vehicles'][:3], gate_times=case['gate_times'][:3],
                 bends=case['bends'][:3], lane_sources=list(range(3)), duration_ms=22140)
    search = Search(small,shifts[:3],profile,ev)
    base = search.uniform(19,99)
    options = [tuple(Fixed(m,p,f.phase%p,f.priority) for m,p in ((19,60),(19,99),(20,130),(22,180))) + (Fixed(22,180,0,f.priority),) for f in base]
    for a in itertools.product(*options):
        r = search.evaluate(a)
        _,jobs = configuration(small,a)
        slow = check_calendar(jobs,profile,BUDGET)
        if r['nominal_slack_us'] is not None:
            assert r['nominal_slack_us']==slow['min_slack_us']
    exact = min(search.cache,key=lambda a:rank(search.cache[a]))
    a=base
    for _ in range(3):
        for i, choices in enumerate(options):
            a=min((a[:i]+(f,)+a[i+1:] for f in choices),key=lambda x:rank(search.cache[x]))
    return dict(count=len(search.cache),exact=search.cache[exact],coordinate=search.cache[a],
                equals=a==exact,ranking_gap=rank(search.cache[a])[1]-rank(search.cache[exact])[1],
                feasible=sum(r['score'] is not None for r in search.journal))


def ready_replay(jobs, trace, steps, policy):
    """Nonpreemptive replay with known historical readiness perturbations.

    Each new release takes the nearest old release's relative visible latency
    on the same original lane; this is a retrospective stress input only.
    """
    pending = []
    for j in jobs:
        lane = j['vehicle']
        times, delays = trace[lane]
        t = j['release_ms']*1000
        ix = int(np.searchsorted(times,t))
        nearest = min((k for k in (ix-1,ix) if 0<=k<len(times)),
                      key=lambda k:abs(int(times[k])-t))
        ready = t+int(delays[nearest])
        pending.append((ready,t,j['priority'],steps[j['model']],lane))
    pending.sort()
    waiting = []
    i = 0
    clock = 0
    failures = 0
    late_ready = 0
    min_slack = float('inf')
    wait = []
    reordered = 0
    while i<len(pending) or waiting:
        if not waiting:
            clock=max(clock,pending[i][0])
        while i<len(pending) and pending[i][0]<=clock:
            ready,t,priority,service,lane=pending[i]
            key=(t,priority) if policy=='ready_edf' else (priority,t)
            heapq.heappush(waiting,(key,ready,t,priority,service,lane))
            i+=1
        edf=min((x[2],x[3]) for x in waiting)
        _,ready,t,priority,service,lane=heapq.heappop(waiting)
        reordered += (t,priority)!=edf
        wait.append(clock-ready)
        clock += service
        slack=t+30000-clock
        min_slack=min(min_slack,slack)
        failures += slack<=0
        late_ready += ready-t>24000
    return dict(requests=len(jobs),device_deadline_failures=failures,late_ready=late_ready,
                min_slack_us=int(min_slack),wait_p95_us=float(np.percentile(wait,95)),
                non_edf_selections=reordered)


def historical_ready(case, tables, ev):
    output = {}
    trials = [r for r in read_csv(OLD/'analysis/fleet_trials.csv')
              if r['n']=='48' and r['arm']=='E' and r['all_timing']=='True']
    for row in trials:
        path = OLD / row['source'] / 'result.json'
        payload=json.loads(path.read_text(encoding='utf-8-sig'))
        grouped={}
        for j in payload['requests']:
            lane=j['vehicle']
            grouped.setdefault(lane,[]).append((int(j['release_ns'])//1000,
                max(0,(int(j['visible_ns'])-int(j['release_ns']))//1000)))
        trace={v:tuple(np.array(x,dtype=np.int64) for x in zip(*sorted(seq)))
               for v,seq in grouped.items()}
        results={}
        for label, table in tables.items():
            _,jobs=configuration(case,table)
            results[label]={policy:ready_replay(jobs,trace,ev['busy_step'],policy)
                            for policy in ('ready_edf','ready_fixed_priority')}
        output[row['id']]=dict(sha256=digest(path),source=str(path),results=results)
    return output

def rows(table):
    return [dict(lane_index=i,vehicle=f'Drone{i+1}',model=f.model,period=f.period,
                 phase=f.phase,priority=f.priority) for i,f in enumerate(table)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--profile',type=Path,default=PROFILE)
    args=parser.parse_args()
    started=perf_counter()
    args.output.mkdir(parents=True,exist_ok=True)
    profile=json.loads(args.profile.read_text(encoding='utf-8-sig'))
    ev=evidence(profile)
    case,shifts=fleet_scene(48,0,99)
    search=Search(case,shifts,profile,ev)
    refs, checkpoints, tables=run_search(search)
    for label,table in tables.items():
        _,jobs=configuration(case,table)
        nominal=check_calendar(jobs,profile,BUDGET)
        assert nominal['feasible'] and nominal['min_slack_us']==search.cache[table]['nominal_slack_us']
        write_csv(args.output/f'{label}.csv',rows(table))
    result=dict(seed=481219,horizon_ms=case['duration_ms'],target_estimated_api_us=search.target,
        profile_sha256=digest(args.profile), references={k:search.cache[v] for k,v in refs.items()},
        checkpoints=checkpoints, candidates={k:dict(search.cache[v],rows=rows(v)) for k,v in tables.items()},
        three_grid=small_grid(case,shifts,profile,ev), historical_ready_replay=historical_ready(case,tables,ev),
        evidence=ev,elapsed_s=perf_counter()-started,
        boundary='Offline estimates and nominal check_calendar agreement. No ARM or new flight verification. '
        'Estimated API near band versus 19/99 only; match actual complete online development DPU before freeze. '
        '90% release-service screen is conservative empirical calibration, not the measured occupied-window integral. '
        'Fixed priority is a release-time tie break in the nominal screen. Sampling caps are copied from passing L schedules; 500us calibrated residual is reserved for uncertainty.')
    write_json(args.output/'search.json',result)
    with (args.output/'candidates.jsonl').open('w',encoding='utf-8') as dest:
        for r in search.journal:
            dest.write(json.dumps(r,allow_nan=False)+'\n')
    print('elapsed',round(result['elapsed_s'],2),'s', 'counts',checkpoints['4000']['rejected'])
    for k,v in tables.items():
        print(k,search.cache[v]['estimated_api_us'],search.cache[v]['score'],
              Counter(f.model for f in v),search.cache[v]['busy_slack_us'])


if __name__=='__main__':
    main()
