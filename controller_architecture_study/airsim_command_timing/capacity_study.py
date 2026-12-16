"""Freeze historical RAW237 device replay, and audit offered versus carried load."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .fullroute_plan import VEHICLES, write_json
from .joint18_catalog import RESULTS
from .run_fullroute import read
from .run_single_period_contrast import digest

FLIGHTS=RESULTS/'central_ac_gust_formal_20261208_001'
OFFLINE=RESULTS/'central_joint18_offline_20261207_001'
MODEL_RUNS=RESULTS/'central_joint18_stage2_20261207_001/phase_requests.jsonl'
LEGACY=RESULTS/'ps_capacity_boundary_20261123_001/live_CgvcuD/runs'
DURATION=24_000_000
WINDOWS=(36_000,55_000)


def source_rows(raw):
    return [r for r in raw['requests'] if r['status']!='unused_opportunity']


def peak_window(times, weights, window):
    if not len(times):
        return dict(start_us=None,demand_us=0,load=0.)
    right=np.searchsorted(times,times+window)
    total=np.r_[0,np.cumsum(weights)]
    costs=total[right]-total[:-1]
    i=int(np.argmax(costs))
    return dict(start_us=int(times[i]),demand_us=int(costs[i]),load=float(costs[i]/window))


def api_intervals(job):
    if 'dpu_segments' in job:
        return [(p['api_start_ns'],p['api_end_ns']) for p in job['dpu_segments']
                if p['api_start_ns'] and p['api_end_ns']>p['api_start_ns']]
    if 'dpu_api_start_ns' in job:
        return [(job['dpu_api_start_ns'],job['dpu_api_end_ns'])]
    return []


def union(intervals,start,end):
    stop=start
    use=0
    for a,b in sorted(intervals):
        a,b=max(a,start,stop),min(b,end)
        if b>a:
            use+=b-a
            stop=b
    return use


def historical_counts():
    result={}
    for folder in sorted(FLIGHTS.glob('[0-9][0-9]_*')):
        raw=read(folder/'result.json')
        rows=source_rows(raw)
        plan=read(folder/'config.json')['jobs']
        adopted=sum(row['status']=='adopted' for row in rows)
        audit=read(folder/'joint_score.json')
        assert adopted==audit['on_time']
        intervals=[(r['dpu_start_ns']//1000,r['dpu_start_ns']//1000+r['dpu_run_us'])
                   for r in rows if 'dpu_run_us' in r]
        result[folder.name]=dict(table_entries=len(plan),active_planned=audit['planned'],
             actual_releases=sum('release_ns' in r for r in rows), ready=sum('ready_ns' in r for r in rows),
             enqueued=sum('visible_ns' in r for r in rows), dpu_started=sum('dpu_start_ns' in r for r in rows),
             dpu_done=sum('dpu_done_ns' in r for r in rows), adopted=adopted,
             api_us=union(intervals,0,DURATION),statuses=Counter(r['status'] for r in rows))
    return result


def previous_pressure():
    reports={}
    for name in ('n10_t20_1','n10_t20_2','n12_t20_1','n12_t20_2','n12_t30_1','n12_t30_2'):
        trial=LEGACY/name/'trial'
        with (trial/'requests.csv').open(newline='',encoding='utf-8') as f:
            rows=list(csv.DictReader(f))
        exits=read(trial/'hold_expiries.json')
        origin=min(int(r['planned_release_us']) for r in rows)
        first=int(min(e['detected_ms'] for e in exits)*1000) if exits else None
        reports[name]=dict(first_exit_s=(first-origin)/1e6 if first is not None else None,
                           exits=[dict(e, seconds=(e['detected_ms']*1000-origin)/1e6) for e in exits])
        for label,cap in [('full',None),('before_first_exit',first)]:
            if label!='full' and cap is None:
                continue
            observed=[r for r in rows if cap is None or int(r['planned_release_us'])<cap]
            polls=[int(r['dpu_dequeue_us'])-int(r['dpu_enqueue_us']) for r in observed
                   if r['dpu_dequeue_us'] and r['dpu_enqueue_us']]
            intervals=[(int(r['dpu_submit_us']),int(r['dpu_result_readable_us'])) for r in observed
                       if r['dpu_submit_us'] and r['dpu_result_readable_us']]
            stop=cap or max(int(r['planned_release_us'])+round(float(r['period_ms'])*1000) for r in observed)
            reports[name][label]=dict(requests=len(observed),status=Counter(r['status'] for r in observed),
                                       api_busy=union(intervals,origin,stop)/(stop-origin),
                                       queue_p99_us=float(np.percentile(polls,99)) if polls else None)
    return reports


def freeze(out):
    traces=FLIGHTS/'01_zero_C/result.json'
    data=OFFLINE/'development_predictions.npz'
    meta=OFFLINE/'development_rows.json'
    rows=source_rows(read(traces))
    assert all('ready_ns' in r and 'inferred_model' in r for r in rows), 'reference replay needs observed arrivals'
    by_plane=[[r for r in rows if r['vehicle']==v] for v in VEHICLES]
    empirical={}
    for row in (json.loads(line) for line in MODEL_RUNS.read_text(encoding='utf-8').splitlines()):
        if row['status']==0:
            empirical[row['model'],row['row']]=row['run_api_wall_us']
    tags=read(meta)
    recorded=[[i for i,r in enumerate(tags) if r['vehicle']==v and r['split']=='development'] for v in VEHICLES]
    assert all(recorded)
    out.mkdir(parents=True,exist_ok=False)
    vectors=np.load(data)['raw237']
    with (out/'raw237.bin').open('xb') as stream:
        np.asarray([len(vectors)],dtype='<u4').tofile(stream)
        np.asarray(vectors,dtype='<f4').tofile(stream)

    plans={}
    for n in (3,6,12):
        for load,model,period,phase in [('observed',None,None,'historical'), ('observed',None,None,'offset'),
                                        ('legacy',11,20000,'aligned'), ('heavy',6,180000,'aligned')]:
            name=f'{load}_{n}_{phase}'
            jobs=[]
            for i in range(n):
                delays=by_plane[i%3]
                ids=recorded[i%3]
                releases=(range(0,DURATION,period) if period else (r['release_ms']*1000 for r in delays))
                shift=90_000*i//n if phase=='offset' else 0
                for j,release in enumerate(releases):
                    release+=shift
                    if release>=DURATION:
                        break
                    ref=delays[j%len(delays)]
                    ready=release+max(0,(ref['ready_ns']-ref['release_ns'])//1000)
                    inp=ids[j%len(ids)]
                    m=model if model is not None else ref['inferred_model']
                    jobs.append(dict(vehicle=i+1,version=j+1,release_us=release,ready_us=ready,
                                     input=inp,model=m,pred_us=empirical[m,inp]))
            jobs.sort(key=lambda r:(r['ready_us'],r['release_us'],r['vehicle']))
            for tag,job in enumerate(jobs,1):
                job['id']=tag
            write_json(out/(name+'.json'),dict(jobs=jobs))
            plans[name]=dict(vehicles=n,load=load,model=model,period_us=period,phase=phase)
    write_json(out/'replay_freeze.json',dict(duration_us=DURATION,mechanism='real recorded RAW237 + historical ready jitter, one DNNDK worker',
              reference=str(traces),sources={p.as_posix():digest(p) for p in (traces,data,meta,MODEL_RUNS,out/'raw237.bin')},
              scenarios=plans, plan_sha256={name:digest(out/(name+'.json')) for name in plans},
              analytic_windows_us=WINDOWS,sustained_ms=5000,window_ms=1000,target_min_busy=.7,
              no_adoption_in_replay=True))
    write_json(out/'historical_three_aircraft.json',historical_counts())


def summarize(out):
    plan=read(out/'replay_freeze.json')
    result={}
    for name,spec in plan['scenarios'].items():
        path=out/(name+'.json')
        assert digest(path)==plan['plan_sha256'][name]
        jobs=read(path)['jobs']
        assert [j['id'] for j in jobs]==list(range(1,len(jobs)+1))
        assert len({(j['vehicle'],j['version']) for j in jobs})==len(jobs)
        by_release=sorted(jobs,key=lambda j:j['release_us'])
        times=np.array([j['release_us'] for j in by_release])
        costs=np.array([j['pred_us'] for j in by_release])
        by_ready=np.array([j['ready_us'] for j in jobs])
        peaks={f'{w//1000}ms':peak_window(times,costs,w) for w in WINDOWS}
        demand_ready={f'{w//1000}ms':peak_window(by_ready,[j['pred_us'] for j in jobs],w) for w in WINDOWS}
        tail=0
        fifo=[]
        for job in jobs:
            tail=max(tail,job['ready_us'])+job['pred_us']
            fifo.append(tail-job['release_us'])
        report=dict(**spec,requests=len(jobs),models=Counter(j['model'] for j in jobs),offered_us=int(sum(costs)),
                    offered=float(sum(costs)/DURATION),peak_release=peaks,peak_ready=demand_ready,
                    predicted_fifo_completion_by_36ms=sum(s<=36000 for s in fifo),
                    predicted_fifo_completion_by_55ms=sum(s<=55000 for s in fifo),
                    predicted_fifo_max_response_us=max(fifo))
        log=out/(name+'.jsonl')
        if not log.exists():
            result[name]=report
            continue
        logs = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
        records=[r for r in logs if 'id' in r]
        assert all(j['id']==r['id'] for j,r in zip(jobs,records)) and len(records)<=len(jobs)
        intervals=[(r['api_start_us'],r['api_end_us']) for r in records if 'api_start_us' in r]
        busy=[union(intervals,t,t+1_000_000)/1_000_000 for t in range(0,DURATION,1_000_000)]
        sustained=max(min(busy[i:i+5]) for i in range(len(busy)-4))
        waits=[r['begin_us']-j['ready_us'] for j,r in zip(jobs,records)]
        done={20:0,36:0,55:0}
        starts=[]
        for j,r in zip(jobs,records):
            if r['outcome']=='completed':
                for ms in done:
                    done[ms]+=r['end_us']-j['release_us']<=ms*1000
            starts.append(r['begin_us'])
        api=union(intervals,0,DURATION)
        gaps={}
        for vehicle in range(1,spec['vehicles']+1):
            times=[0,*[r['end_us'] for j,r in zip(jobs,records)
                        if j['vehicle']==vehicle and r['outcome']=='completed' and r['end_us']<=DURATION],DURATION]
            gaps[vehicle]=max(np.diff(times)).item()
        report['measured']=dict(rows=len(records),api_us=api,api_busy=api/DURATION,
            busy_1s=busy,best_min_of_five_1s=sustained, target_reached=sustained>=.70,
            completed_by_ms=done,outcomes=Counter(r['outcome'] for r in records),
            max_queue_depth=int(max(np.searchsorted(by_ready,starts,side='right')-np.arange(len(starts)))) if starts else 0,
            wait_p50_us=float(np.percentile(waits,50)) if waits else None,
            wait_p99_us=float(np.percentile(waits,99)) if waits else None,
            max_ready_to_start_us=max(waits) if waits else None,
            max_api_call_us=max((b-a for a,b in intervals),default=None),
            ready_jitter_p99_us=float(np.percentile([j['ready_us']-j['release_us'] for j in jobs],99)),
            ps_replay_prep_p99_us=float(np.percentile([r['prep_us'] for r in records if 'prep_us' in r],99)) if intervals else None,
            critical_window_busy={key:union(intervals,w['start_us'],w['start_us']+int(key[:-2])*1000)/(int(key[:-2])*1000)
                                  for key,w in peaks.items()},max_device_completion_gap_us=gaps,
            end_before_aircraft_exit=None, flight_controller_adoption=None)
        result[name]=report
    write_json(out/'capacity_summary.json',result)
    write_json(out/'historical_pre_exit_pressure.json',previous_pressure())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','audit'))
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    if args.action=='freeze':
        freeze(args.out)
    summarize(args.out)
