"""Bounded screening of native DPU demand and fixed alternatives."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from math import ceil
from statistics import mean
from pathlib import Path
from random import Random

import numpy as np

from .base19_trials import BUDGET_US
from .fullroute_plan import write_json
from .gate_risk_audit import emit
from .hetero_geometry import required_inner
from .hetero_fixed import read_errors
from .phase_capacity_screen import COMBOS, MODELS, RESULTS, WIDTHS, scene, window
from .run_fullroute import read
from .run_single_period_contrast import digest


OLD = RESULTS/'central_45_hetero_gatewidth_20261217_003'
SEVEN = RESULTS/'central_45_seven_segment_20261216_001'
BOUNDARY = Path('C:/Users/chen/.codex/visualizations/2026/12/01/01a230dd-cf84-71e0-8883-b7eeabf5fe2c/model16_rate_rotation_20261211_001')
HORIZON = 22140
N_VALUES = (12,20,24,32,36,37,38,39,40,41,42,43,44,45)


def board_costs():
    path=SEVEN/'device/mixed.jsonl'
    groups=defaultdict(list)
    with path.open() as f:
        header=json.loads(next(f))
        assert tuple(r['id'] for r in header['metadata']['models'])==MODELS and header['buffered']
        for line in f:
            s=json.loads(line)
            if s['outcome']=='completed':
                groups[s['model']].append((s['api_end_us']-s['api_start_us'],s['service_us']))
    rows=[]
    for m in MODELS:
        vals=np.array(groups[m]); q=np.percentile(vals,[50,95,99],axis=0)
        rows.append(dict(model=m,n=len(vals),api_p50_us=q[0,0],api_p95_us=q[1,0],api_p99_us=q[2,0],
                         service_p50_us=q[0,1],service_p99_us=q[2,1],api_min_us=vals[:,0].min().item(),
                         observed_api_capacity_period_ms=ceil(45*q[0,0]/1000),source_sha256=digest(path)))
    return rows


def historical_boundaries():
    for n in (44,45):
        p=BOUNDARY/f'boundary{n}.json'; d=read(p)
        for i,r in enumerate(d['rows'],1):
            for label,t in r.items():
                if not isinstance(t,dict) or 'misses' not in t:
                    continue
                folder=BOUNDARY/f'device_boundary{n}_{i}'
                name=f"n{n}_t{t['period_ms']}_phase{t['phase_ms']}_buffered1"
                request=folder/(name+'.json'); records=folder/(name+'.jsonl')
                design=read(folder/'replay_freeze.json')
                assert digest(request)==t['sha256']==design['scenarios'][name]['sha256']
                assert digest(folder/'raw237.bin')==design['vectors_sha256']
                jobs=read(request)['jobs']
                with records.open() as f:
                    header=json.loads(next(f))
                    assert header['buffered']
                    result=[json.loads(line) for line in f]
                assert len(jobs)==len(result)==t['count'] and all(j['model']==16 for j in jobs)
                assert all(j['id']==r['id'] for j,r in zip(jobs,result))
                device=sum(r['outcome']!='completed' or r['end_us']>j['release_us']+55000 for j,r in zip(jobs,result))
                tail6=sum(r['outcome']!='completed' or r['end_us']>j['release_us']+49000 for j,r in zip(jobs,result))
                assert device==t['misses']['device'] and tail6==t['misses']['reserved_6ms']
                yield dict(N=n,source=i,table=label,period_ms=t['period_ms'],phase_ms=t['phase_ms'],
                     count=t['count'],device_miss=device,tail6_miss=tail6,
                     input_vectors=design['source_vectors'],source_files=len(design['sources']),
                     copied_source_lanes=len({(j['source_direction'],j['source_vehicle']) for j in jobs}),
                     api_busy=t['api_busy'],wait_p95_us=t['wait_p95_us'],service_api_median_us=t['api_median_us'],
                     historical_only=True,evidence=str(records),source_sha256=digest(records),summary_sha256=digest(p))


def old_development():
    for path in sorted((OLD/'development').glob('development_*_calm_*')):
        p=path/'measurement.json'
        if not p.exists() or path.name.split('_')[-1] not in ('U','A16','A20','A19'):
            continue
        m=read(p); widths=[]
        if m.get('finished') and m.get('contact') is False:
            case=read(path/'config.json')['case']
            origin=read(path/'start_clock.json')['release_origin_ns']
            track=read(path/'tracks.json')
            for i,v in enumerate(case['vehicles']):
                mark=required_inner(case,track[v],i,origin)
                if mark and mark['vertical_clear']:
                    widths.append(mark['required_inner_m'])
        contacts={x['vehicle'] for x in m.get('bar_events',[]) if '_3_' in x['object_name']}
        for w in WIDTHS:
            yield dict(trial=path.name,geometric_inner_m=w,track_count=len(widths),
                padded_box_flags=sum(x>w for x in widths),padded_box_max_m=max(widths,default=None),
                actual_original_rod_aircraft=len(contacts) if m.get('contact') is not None else None,
                actual_original_timing=m.get('timing'),actual_original_clean=m.get('finished'),
                actual_width_m=1.595,evidence=str(p))


def archived_vulnerable_lanes():
    # Use only contact outcomes in the low-band developer rows. The first
    # named Gate 3 contact in each run is the predeclared rule, without looking
    # at post hoc results of a high-band companion.
    matches=[]
    for index in (1,2):
        p=OLD/'development'/f'development_{index}_calm_A16'
        config=read(p/'config.json'); case=config['case']
        measured=read(p/'measurement.json')
        events=[e for e in measured['bar_events'] if e['object_name'].startswith(f"FullRoute_{e['vehicle']}_3_")]
        if not events or measured['planned']!=measured['on_time']:
            continue
        hit=min(events,key=lambda e:e['sim_ns'])
        v=hit['vehicle']; i=case['vehicles'].index(v)
        matches.append(dict(trial=p.name,v=v,gate=3,contact=hit,all_commands_ontime=measured['on_time'],
            third_rod_aircraft=len({x['vehicle'] for x in events}),
            width_inner_m=case['gate_widths'][v]['3']-case['bar_m'],
            phase_ms=case['initial_phase_ms'][i],initial_offset=case['initial_offsets'][i],
            nominal_speed_mps=case['speed_mps'],layout=case['layouts'][i],bends=case['bends'][i],
            gate_times=case['gate_times'][i],source_measurement_sha256=digest(p/'measurement.json'),
            source_configuration_sha256=digest(p/'config.json'),evidence=str(p)))
    return matches


def arrivals(items):
    # Each entry is an independent fixed (model, period, phase) publication stream.
    release=np.concatenate([np.arange(f,HORIZON,t,dtype=np.int64)*1000 for _,t,f in items])
    model=np.concatenate([np.full((HORIZON-f+t-1)//t,m,dtype=np.int64) for m,t,f in items])
    order=np.argsort(release,kind='stable')
    return release[order],model[order]


def calendar(release,model,cost,delay=24000,deadline=30000):
    ready=release+delay
    service=cost[model]
    total=np.cumsum(service)
    finish=np.maximum.accumulate(ready-total+service)+total
    slack=(release+deadline)-finish
    return dict(min_slack_us=int(slack.min()),miss=int((slack<0).sum()),device_us=int(total[-1]),
                finish_us=int(finish[-1]),count=len(model)),finish,slack


def peak_window(release,models,cost,delay,deadline):
    # The inputs are sorted and every job has identical release-relative
    # ready and due bounds. Work due in a window is contiguous in this order.
    best=None
    total=np.r_[0,np.cumsum(cost[models])]
    for width in (45_000,100_000,180_000,1_000_000,6_000_000,20_000_000):
        left=np.unique(np.r_[0,release+delay])
        left=left[left+width<=HORIZON*1000+deadline]
        start=np.searchsorted(release+delay,left,side='left')
        end=np.searchsorted(release+deadline,left+width,side='right')
        demand=total[end]-total[start]
        i=int(np.argmax(demand))
        measured=dict(window_start_us=int(left[i]),window_end_us=int(left[i]+width),window_us=width,
                      demand_us=int(demand[i]),demand_frac=float(demand[i]/width),jobs=int(end[i]-start[i]))
        if best is None or measured['demand_frac']>best['demand_frac']:
            best=measured
    return best


def styles(n,name):
    if name=='sync':
        return np.zeros(n)
    sep={'low':2.40,'mid':.70}[name]
    return np.array([(i%5-2)*sep for i in range(n)])


def block_tables(n,low,high,style):
    c=scene(1,1,27178,1.620)
    start,end=window(c,0); center=np.mean([start,end])
    # Translate only the service window in the device estimate. The fixed
    # background runs throughout the mission, just as it would in a flight.
    a=np.rint((10.4+styles(n,style))*1000 + start-center).astype(int)
    b=a+(end-start)
    events=sorted([(z,charge) for lo,hi in zip(a,b) for z,charge in ((lo,1),(hi,-1))])
    k=int(max(np.cumsum([v for _,v in events])))
    m_l,t_l=low; m_h,t_h=high
    ordinary=arrivals([(m_l,t_l,i*t_l//n) for i in range(n)])
    fast=arrivals([(m_h,t_h,i*t_h//n) for i in range(n)])
    loads=[]
    for i,(lo,hi) in enumerate(zip(a,b)):
        ts=np.arange(i*t_l//n,HORIZON,t_l)
        start_index=np.searchsorted(ts,lo)
        end_index=np.searchsorted(ts,hi,side='right')
        active=ts[start_index:end_index]
        phase=np.arange(ts[start_index],ts[end_index],t_h)
        if t_l==t_h:assert np.array_equal(active,phase)
        loads.extend((int(t)*1000,m_l) for t in np.r_[ts[:start_index],ts[end_index:]])
        loads.extend((int(t)*1000,m_h) for t in phase)
    planned=np.array(sorted(loads),dtype=np.int64).T
    return k,ordinary,fast,planned


def compare(n_values,api,med,safety):
    results=[]; evidence=[]
    for combo,(lo,hi) in COMBOS.items():
        for n,style in product(n_values,('low','mid','sync')):
            k,l,h,b=block_tables(n,lo,hi,style)
            for label,(r,m) in (('all_low',l),('all_high',h),('staged',b)):
                simulated,_,slack=calendar(r,m,med,delay=4500,deadline=49000)
                configured,_,_=calendar(r,m,safety)
                native_api=int(np.sum(api[m])); w=peak_window(r,m,med,4500,49000)
                results.append(dict(combination=combo,N=n,overlap=style,K_nominal=k,arm=label,
                    requests=len(r),api_pct=100*native_api/(HORIZON*1000),service_pct=100*simulated['device_us']/(HORIZON*1000),
                    device_calendar_slack_us=simulated['min_slack_us'],device_predicted_miss=simulated['miss'],
                    old_cpu_calendar_slack_us=configured['min_slack_us'],old_budget_admits=native_api<=BUDGET_US,
                    peak_demand_pct=w['demand_frac']*100,peak_demand_window_us=w['window_us'],replay='offline_estimate'))
                if n in (38,43,45):
                    mask=(r+4500>=w['window_start_us'])&(r+49000<=w['window_end_us'])
                    evidence.append(dict(combination=combo,N=n,overlap=style,arm=label,**w,
                        by_model=dict(Counter(int(x) for x in m[mask])),sample_releases_us=r[mask][:24].tolist()))
    return results,evidence


def uniform_search(n_values,api,med,safety):
    for n,model in product(n_values,MODELS):
        for t in range(55,196):
            phases=np.arange(n)*t//n
            r,m=arrivals([(model,t,int(f)) for f in phases]); native,_,_=calendar(r,m,med,4500,49000)
            safe,_,_=calendar(r,m,safety)
            used=int(api[m].sum())
            yield dict(N=n,model=model,period_ms=t,phase='uniform',loads=len(m),api_us=used,
                projected_device_slack_us=native['min_slack_us'],projected_device_miss=native['miss'],
                deployment_calendar_slack_us=safe['min_slack_us'],budget_ok=used<=BUDGET_US,
                deployment_ok=used<=BUDGET_US and safe['miss']==0,control='unverified')


def mixed_search(n,uniform,api,med,safe):
    rng=Random(271718)
    error=read_errors()
    entries=[]
    for model in MODELS:
        candidates=[r for r in uniform if r['N']==n and r['model']==model and r['projected_device_miss']==0]
        if candidates:
            best=candidates[0]['period_ms']
            entries.extend((model,p) for p in sorted(set([best,min(best+8,195),min(best+24,195),195])))
    # Candidate relevance is a transparent proxy. Selectors only count a
    # flight as safe after the separate physical experiment.
    def evaluate(items):
        r,m=arrivals(items)
        theoretical,_,_=calendar(r,m,med,4500,49000)
        deployed,_,_=calendar(r,m,safe)
        api_used=int(api[m].sum())
        obj=float(np.mean([.55*error[m][0]+.45*error[m][1]+.001*(t/100)**2 for m,t,_ in items]))
        key=(not (api_used<=BUDGET_US and not deployed['miss']),bool(theoretical['miss']),obj,api_used)
        row=dict(N=n,proxy=obj,api_us=api_used,device_miss=theoretical['miss'],deployment_miss=deployed['miss'],
                 deployment_slack_us=deployed['min_slack_us'],within_old_budget=api_used<=BUDGET_US,
                 lineups=';'.join(f'{m}/{t}@{f}' for m,t,f in items))
        return key,row
    frontier=[]; logs=[]; already=set()
    for m,t in entries:
        items=tuple((m,t,i*t//n) for i in range(n))
        key,row=evaluate(items); frontier.append((key,items)); already.add(items)
        logs.append(dict(round='seed',trial=len(logs)+1,**row))
    for i in range(384):
        lineup=list(min(frontier)[1] if i%4 else rng.choice(frontier)[1])
        owner=rng.randrange(n)
        m,t,f=lineup[owner]
        if i%3==0:
            j=rng.randrange(n); a,b,c=lineup[j]
            lineup[owner],lineup[j]=(m,t,c%t),(a,b,f%b)
        elif i%3==1:
            m,t=rng.choice(entries); lineup[owner]=(m,t,round(f*t/lineup[owner][1])%t)
        else:
            lineup[owner]=(m,t,(f+rng.choice((-5,-3,-1,1,3,5)))%t)
        lineup=tuple(lineup)
        if lineup in already:continue
        already.add(lineup)
        key,row=evaluate(lineup); frontier.append((key,lineup))
        logs.append(dict(round='1x' if i<96 else '4x-extension',trial=len(logs)+1,**row))
    return logs


def main(out):
    dest=out/'offline'; dest.mkdir(exist_ok=True)
    costs=board_costs()
    emit(dest/'seven_costs.csv',costs)
    emit(dest/'old_capacity_boundary.csv',list(historical_boundaries()))
    emit(dest/'old_development_geometry.csv',list(old_development()))
    write_json(dest/'next_development_lane_anchors.json',archived_vulnerable_lanes())
    api,med,safe=(np.zeros(25,dtype=np.int64) for _ in range(3))
    board_profile=read(SEVEN/'runtime/seven_profile.json')
    for row in costs:
        m=row['model']; api[m]=round(row['api_p50_us']); med[m]=round(row['service_p50_us'])
        safe[m]=board_profile['costs'][str(m)]['service_us']+80
    sim,windows=compare(N_VALUES,api,med,safe)
    emit(dest/'load_estimates.csv',sim)
    write_json(dest/'sample_demand_windows.json',windows)
    uniform=list(uniform_search(N_VALUES,api,med,safe))
    emit(dest/'fixed_uniform_55_to_195ms.csv',uniform)
    observed=out/'analysis/control_envelope.csv'
    if observed.is_file():
        from csv import DictReader

        with observed.open(newline='',encoding='utf-8') as f:
            data=list(DictReader(f))
        targets=[]
        for combo in COMBOS:
            costs_actual=[float(r['total_actual_dpu_us']) for r in data if r['combo']==combo and
                          r['arm']=='B' and r.get('finished')=='True' and r.get('all_on_time')=='True']
            if not costs_actual:
                continue
            target=45*mean(costs_actual)
            for model in MODELS:
                pool=[r for r in uniform if r['N']==45 and r['model']==model]
                target_row=min(pool,key=lambda r:abs(r['api_us']-target))
                targets.append(dict(combination=combo,n_verified_b=len(costs_actual),rescale_target_api_us=round(target),
                    relative_api_pct=100*(target_row['api_us']/target-1),**target_row))
        emit(dest/'fixed_approx_equal_actual_api.csv',targets)
    finalists=[]
    for n in (38,43,45):
        journal=mixed_search(n,uniform,api,med,safe)
        emit(dest/f'fixed_mixed_n{n}.csv',journal)
        key=lambda r:(not(r['within_old_budget'] and not r['deployment_miss']),bool(r['device_miss']),r['proxy'],r['api_us'])
        small=[r for r in journal if r['round']!='4x-extension']
        finalists.append(dict(N=n,one_times=len(small),four_times=len(journal),
            one_times_best=min(small,key=key),four_times_best=min(journal,key=key)))
    write_json(dest/'fixed_search_finalists.json',finalists)
    write_json(dest/'method.json',dict(only_models=MODELS,flight_screen_route='existing single 4.40 m/s², 5 m/s',
        native_estimate=dict(ready_after_release_us=4500,dpu_due_after_release_us=49000,cost='historic mixed service p50',
                             steady_declared_deadline=False,window_lengths_us=[45000,100000,180000,1000000,6000000,20000000]),
        conservative_calendar=dict(ready_after_release_us=24000,dpu_due_after_release_us=30000,
            cost='retained profile reservation plus 80 us',total_reservation_budget_us=BUDGET_US),
        model_selection_uses_teacher_proxy_only=True,policies='uniform offsets plus repeated bounded per-stream mutations',
        unsupported_unverified_periods_are_projections=True,no_flight_claim=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
