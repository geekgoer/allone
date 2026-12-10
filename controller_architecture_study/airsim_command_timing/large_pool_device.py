"""Measure DPU contention by replaying ready times and RAW237 from actual control requests."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .capacity_study import union
from .fullroute_plan import write_json
from .large_pool_profile import MODELS
from .run_fullroute import read
from .run_single_period_contrast import digest


def freeze(out):
    src=out.parent/'pilot_3_C/result.json'; trace=read(src)
    case=read(src.with_name('config.json'))['case']; nmax=case['duration_ms']*1000
    profile=read(out.parent/'profile/profile.json'); rows=trace['requests']
    packets=[r for r in rows if 'raw237' in r and 'ready_ns' in r and r['status']!='unused_opportunity']
    if not packets or any(r['model'] not in MODELS for r in packets):raise RuntimeError('invalid three-UAV trace for replay')
    out.mkdir(exist_ok=False)
    with (out/'raw237.bin').open('xb') as f:
        np.array([len(packets)],dtype='<u4').tofile(f)
        np.array([r['raw237'] for r in packets],dtype='<f4').tofile(f)
    lanes=[[i for i,r in enumerate(packets) if r['vehicle']==v] for v in case['vehicles']]
    if min(map(len,lanes))<110:raise RuntimeError('three-UAV replay trace lacks requests')
    scenarios={}
    for n,kind in [(3,'normal'),(6,'normal'),(12,'normal'),(24,'normal'),(48,'normal'),(48,'aligned')]:
        jobs=[]; windows=set()
        for vehicle in range(n):
            v=vehicle%len(lanes); old_phase=case['initial_phase_ms'][v]*1000
            shift=(90_000*vehicle//n if kind=='normal' else 0)-old_phase
            starts=[(int(a*1e6)+shift,int(b*1e6)+shift) for a,b in case['bends'][v]]
            windows.update(starts)
            for i in lanes[v]:
                r=packets[i]; release=r['release_ms']*1000+shift
                if not 0<=release<nmax:continue
                ready=release+max(0,(r['ready_ns']-r['release_ns'])//1000)
                jobs.append(dict(vehicle=vehicle+1,release_us=release,ready_us=ready,model=r['model'],input=i,
                                 source_tag=r['tag'],source_vehicle=r['vehicle'],period_ms=r['period_ms'],
                                 bend=any(a<=release<b for a,b in starts)))
        jobs.sort(key=lambda r:(r['ready_us'],r['release_us'],r['vehicle']))
        for tag,j in enumerate(jobs,1):j['id']=tag
        name=f'{kind}_{n:02}'
        dest=out/(name+'.json');write_json(dest,dict(jobs=jobs))
        scenarios[name]=dict(n=n,kind=kind,sha256=digest(dest),windows=sorted(windows))
    write_json(out/'replay_freeze.json',dict(scenarios=scenarios,duration_us=nmax,source=str(src),source_sha256=digest(src),
               vectors_sha256=digest(out/'raw237.bin'),input_ready_samples=len(packets),reference_models=Counter(r['model'] for r in packets),
               p99_costs=profile['costs'],physics_step_us=3000,evidence='serial DNNDK replay of cloned three-UAV traces'))


def audit(out):
    meta=read(out/'replay_freeze.json'); end=meta['duration_us']; summary={}
    if digest(out/'raw237.bin')!=meta['vectors_sha256']:raise RuntimeError('replay RAW237 changed')
    for name,spec in meta['scenarios'].items():
        f=out/(name+'.json')
        if digest(f)!=spec['sha256']:raise RuntimeError('replay freeze changed')
        log=out/(name+'.jsonl')
        if not log.exists():continue
        raw=[r for line in log.read_text(encoding='utf-8').splitlines() if 'id' in (r:=json.loads(line))]
        jobs=read(f)['jobs']
        if len(raw)!=len(jobs) or any(r['id']!=j['id'] for r,j in zip(raw,jobs)):raise RuntimeError('incomplete replay '+name)
        calls=[(r['api_start_us'],r['api_end_us']) for r in raw if r.get('api_end_us',0)>r.get('api_start_us',0)]
        successful=[(r,j) for r,j in zip(raw,jobs) if r['outcome']=='completed']
        starts=[a for a,b in calls]; readiness=np.array([j['ready_us'] for j in jobs]); waiting=[]
        for r,j in zip(raw,jobs):
            t=j['ready_us']; i=bisect_right(starts,t)-1
            if i>=0 and t<calls[i][1] and r['begin_us']>t:
                waiting.append((t,r['begin_us']-t,j['vehicle']))
        windows=[dict(start_us=a,end_us=b,busy=union(calls,a,b)/(b-a),ready_while_dpu=sum(a<=t<b for t,_,_ in waiting),
                      wait_over_step=sum(a<=t<b and w>=3000 for t,w,_ in waiting)) for a,b in spec['windows']]
        queues=[max(0,r['begin_us']-j['ready_us']) for r,j in zip(raw,jobs)]
        by_plane={str(v):[w for w,j in zip(queues,jobs) if j['vehicle']==v] for v in range(1,spec['n']+1)}
        by_plane={v:dict(p95_us=float(np.percentile(w,95)),max_us=max(w)) for v,w in by_plane.items() if w}
        bins=[union(calls,t,min(t+1000000,end))/(min(t+1000000,end)-t) for t in range(0,end,1000000)]
        summary[name]=dict(n=spec['n'],kind=spec['kind'],requests=len(jobs),busy=union(calls,0,end)/end,busy_one_second=bins,
                           offered=sum(meta['p99_costs'][str(j['model'])]['api_us'] for j in jobs)/end,
                           throughput_hz=len(successful)/(end/1e6),wait95_us=float(np.percentile(queues,95)),
                           per_vehicle=by_plane,window_fraction=mean_count(w['ready_while_dpu']>0 for w in windows),
                           window_cross_step_fraction=mean_count(w['wait_over_step']>0 for w in windows),windows=windows,
                           max_ready_at_dispatch=max(np.searchsorted(readiness,[r['begin_us'] for r in raw],side='right')-np.arange(len(raw))),
                           max_same_release=max(Counter(j['release_us'] for j in jobs).values()),
                           max_same_ready=max(Counter(j['ready_us'] for j in jobs).values()),
                           misses_device=sum(r['end_us']>j['release_us']+55000 for r,j in successful)+len(jobs)-len(successful),
                           min_completion_slack_us=min(55000+j['release_us']-r['end_us'] for r,j in successful),
                           service_p95_us=float(np.percentile([r['service_us'] for r,j in successful],95)),
                           prep_p95_us=float(np.percentile([r['prep_us'] for r,j in successful],95)),
                           outcomes=Counter(r['outcome'] for r in raw),adoption=None)
        summary[name]['max_ready_at_dispatch']=int(summary[name]['max_ready_at_dispatch'])
    write_json(out/'device_summary.json',summary)
    confirm=out/'normal_03_confirm.jsonl'
    if confirm.exists():
        plan=read(out/'normal_03.json')['jobs']
        rows=[r for line in confirm.read_text(encoding='utf-8').splitlines() if 'id' in (r:=json.loads(line))]
        if [r['id'] for r in rows]!=[r['id'] for r in plan]:raise RuntimeError('incomplete three-loop supplement')
        waits=[r['begin_us']-j['ready_us'] for r,j in zip(rows,plan)]
        busy=union([(r['api_start_us'],r['api_end_us']) for r in rows if 'api_start_us' in r],0,end)
        fail=sum(r['outcome']!='completed' or r['end_us']-j['release_us']>55000 for r,j in zip(rows,plan))
        write_json(out/'normal_03_confirm_summary.json',dict(n=len(rows),miss=fail,p95_wait_us=float(np.percentile(waits,95)),
                   max_wait_us=max(waits),api_us=busy,busy_fraction=busy/end,first_run_remains='normal_03.jsonl'))


def forecast(out):
    """Estimate queues using measured P99 service times and the frozen arrivals."""
    meta=read(out/'replay_freeze.json'); end=meta['duration_us']; estimates={}
    if digest(out/'raw237.bin')!=meta['vectors_sha256']:raise RuntimeError('replay RAW237 changed')
    for name,s in meta['scenarios'].items():
        path=out/(name+'.json')
        if digest(path)!=s['sha256']:raise RuntimeError('replay freeze changed')
        jobs=read(path)['jobs']; previous=0; waits=[]; apis=[]; misses=0; late=[]
        for r in jobs:
            cost=meta['p99_costs'][str(r['model'])]; start=max(previous,r['ready_us'])
            wait=start-r['ready_us']; waits.append(wait)
            if start>=r['release_us']+55000:
                misses+=1;continue
            previous=start+cost['service_us'];apis.append((start,start+cost['api_us']))
            misses+=previous>r['release_us']+55000
            if wait:late.append((r['ready_us'],wait))
        estimates[name]=dict(n=s['n'],kind=s['kind'],requests=len(jobs),api_busy=union(apis,0,end)/end,
                             wait95_us=float(np.percentile(waits,95)),max_wait_us=max(waits),
                             windows_with_wait=sum(any(a<=t<b for t,w in late) for a,b in s['windows']),
                             windows_with_wait_over_step=sum(any(a<=t<b and w>=3000 for t,w in late) for a,b in s['windows']),
                             windows=len(s['windows']),device_misses=misses)
    write_json(out/'forecast_only.json',dict(semantics='offline deterministic FIFO using per-model measured P99; no live replay',runs=estimates))


def mean_count(items):
    vals=list(items)
    return sum(vals)/max(1,len(vals))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','audit','forecast'));parser.add_argument('out',type=Path);a=parser.parse_args()
    {'freeze':freeze,'audit':audit,'forecast':forecast}[a.action](a.out)
