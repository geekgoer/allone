"""Replay real RAW237 vectors and arrival jitter from prior flights on one DPU."""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from heapq import heappop, heappush
import json
from pathlib import Path
from statistics import median

import numpy as np

from .capacity_study import union
from .fullroute_plan import write_json
from .run_fullroute import read
from .run_single_period_contrast import digest
from .six_model_flight import MODELS, PREVIOUS


DURATION=6_000_000
DEADLINE=55_000
SIZES=(12,24,32,48)
PERIODS=(90,120,150,180)
EXTRA=(('rate',16),('model',7))


def estimate(schedule,service,delivery=0):
    """Non-preemptive EDF of frozen arrivals using per-ID service estimates."""
    queue=[]; i=0; time=0; waits=[]; misses=0
    while i<len(schedule) or queue:
        if not queue:time=max(time,schedule[i]['ready_us'])
        while i<len(schedule) and schedule[i]['ready_us']<=time:
            j=schedule[i]
            heappush(queue,(j['release_us'],j['priority'],i))
            i+=1
        _,_,k=heappop(queue);j=schedule[k]
        waits.append(time-j['ready_us'])
        due=j['release_us']+DEADLINE
        if time>=due:
            misses+=1
        else:
            time+=service[str(j['model'])]
            misses+=time>due-delivery
    return dict(misses=misses,max_wait_us=max(waits),p95_wait_us=float(np.percentile(waits,95)))


def freeze(out):
    freeze_file=out/'replay_freeze.json'
    if freeze_file.exists():return read(freeze_file)
    src=PREVIOUS/'pilot_3_C/result.json'
    config=read(src.with_name('config.json'))['case']
    old=read(PREVIOUS/'profile/profile.json')
    profile=read(out.parent/'profile/profile.json')
    rows=[r for r in read(src)['requests'] if 'raw237' in r and 'ready_ns' in r and r['status']=='adopted']
    lanes={v:[] for v in config['vehicles']}
    for i,r in enumerate(rows):lanes[r['vehicle']].append((r['release_ms']*1000,i))
    if min(map(len,lanes.values()))<110:raise RuntimeError('source trace incomplete')
    out.mkdir(exist_ok=True)
    with (out/'raw237.bin').open('wb') as f:
        np.array([len(rows)],dtype='<u4').tofile(f)
        np.array([r['raw237'] for r in rows],dtype='<f4').tofile(f)
    p99={m:p['service_us'] for m,p in profile['costs'].items()}
    p50={m:p['timing_us']['run_api_wall_us']['50'] for m,p in old['models'].items()}
    scenarios={}; search={}
    for n in SIZES:
        lane_names=list(lanes)
        # Lane replication shifts the flight phase, independently of clock phase.
        # Preserve one burst-aligned case as a diagnostic, never as the primary boundary.
        offsets=[(6_500_000+250_000*(i%8)) for i in range(n)]
        phases={p:{'normal':[90_000*i//n for i in range(n)],
                   'spread':[p*1000*i//n for i in range(n)],
                   'batch':[30_000*(i%3) for i in range(n)]} for p in PERIODS}
        ready_samples={}
        def sample(vehicle,release):
            key=(vehicle,release)
            val=ready_samples.get(key)
            if val:return val
            lane=lanes[lane_names[vehicle%len(lane_names)]]
            t=release+offsets[vehicle]; k=bisect_left(lane,(t,0))
            at=min(lane[max(0,k-1):k+1],key=lambda v:abs(t-v[0]))
            raw=rows[at[1]]
            bend=any(a*1e6<=t<b*1e6 for a,b in config['bends'][vehicle%len(lane_names)])
            val=dict(input=at[1],ready_us=release+max(0,(raw['ready_ns']-raw['release_ns'])//1000),
                     source_tag=raw['tag'],source_vehicle=raw['vehicle'],source_release_ms=raw['release_ms'],bend=bend)
            ready_samples[key]=val
            return val
        def grid(models,periods,starts,rotate=False):
            jobs=[]
            for i,(m,p,t) in enumerate(zip(models,periods,starts)):
                for release in range(t,DURATION,p*1000):
                    j=sample(i,release)
                    if rotate and not j['bend'] and (release-t)%(180*1000)!=0:continue
                    jobs.append(dict(j,release_us=release,model=(16 if rotate and not j['bend'] else m),
                                     vehicle=i+1,priority=i))
            return sorted(jobs,key=lambda j:(j['ready_us'],j['release_us'],j['vehicle']))
        def register(name,kind,jobs,**kw):
            for i,j in enumerate(jobs,1):j['id']=i
            name=f"n{n}_{name}"
            path=out/(name+'.json')
            write_json(path,dict(jobs=jobs,edf=True))
            scenarios[name]=dict(n=n,kind=kind,sha256=digest(path),estimate=estimate(jobs,p99,6000),
                    estimate_api_p50=sum(p50[str(j['model'])] for j in jobs)/DURATION,
                    estimate_api_if_id18=sum(p50['18'] for j in jobs)/DURATION,**kw)
        by_cfg={}
        for m in MODELS:
            for p in PERIODS:
                options={kind:estimate(grid([m]*n,[p]*n,t),p99,6000) for kind,t in phases[p].items()}
                best=min(('normal','spread'),key=lambda k:(options[k]['misses'],options[k]['p95_wait_us']))
                by_cfg[f'{m}/{p}']=dict(options=options,best=best)
        search[n]=by_cfg
        for k,m,p in [('base',16,180),('rate',16,90),('model',7,90),('model_long',7,180)]:
            for mode in dict.fromkeys(('normal',by_cfg[f'{m}/{p}']['best'])):
                register(f'{k}_{mode}',k,grid([m]*n,[p]*n,phases[p][mode]),phase=mode,period_ms=p,model=m)
        for k,m in EXTRA:
            mixed=[m if i%3==0 else 16 for i in range(n)]
            periods=[90 if i%3==0 else 180 for i in range(n)]
            pair_options={kind:grid(mixed,periods,[phases[p][kind][i] for i,p in enumerate(periods)])
                          for kind in ('normal','spread')}
            scores={kind:estimate(jobs,p99,6000) for kind,jobs in pair_options.items()}
            best=min(scores,key=lambda kind:(scores[kind]['misses'],scores[kind]['p95_wait_us']))
            register(f'mixed_{k}_{best}',f'mixed_{k}',pair_options[best],phase=best)
            register(f'rotate_{k}_normal',f'rotate_{k}',grid([m]*n,[90]*n,phases[90]['normal'],rotate=True),phase='normal')
        if n==48:
            register('model_batch','model_batch',grid([7]*n,[90]*n,phases[90]['batch']),phase='batch')
    write_json(out/'phase_search.json',search)
    write_json(freeze_file,dict(source_sha256=digest(src),source=str(src),vectors_sha256=digest(out/'raw237.bin'),
              duration_us=DURATION,deadline_us=DEADLINE,delivery_reservation_us=6000,models=list(MODELS),
              source_offsets_us=[6_500_000+250_000*i for i in range(8)],source_inputs=len(rows),scenarios=scenarios))
    return read(freeze_file)


def demand_window(jobs,by_model):
    # An observed lower service envelope, only for jobs ready and due inside the same interval.
    by_ready=sorted(jobs,key=lambda j:j['ready_us'])
    ready=[j['ready_us'] for j in by_ready]
    best=(0.,0,0,0,0.)
    for end in range(50_000,DURATION+1,25_000):
        for span in (55_000,90_000,180_000,360_000,720_000):
            begin=max(0,end-span)
            members=[j for j in by_ready[bisect_left(ready,begin):bisect_right(ready,end)]
                     if j['release_us']+DEADLINE<=end]
            total=sum(by_model.get(j['model'],0) for j in members)
            key=(total/(end-begin),begin,end,len(members),total)
            if key>best:best=key
    ratio,start,end,n,required=best
    return dict(ratio=ratio,start_us=start,end_us=end,jobs=n,required_api_us=required,available_us=end-start)


def audit(out):
    f=read(out/'replay_freeze.json')
    if digest(out/'raw237.bin')!=f['vectors_sha256']:raise ValueError('RAW237 changed')
    report={}
    for name,s in f['scenarios'].items():
        config=out/(name+'.json')
        if digest(config)!=s['sha256']:raise ValueError(f'{name} changed')
        trace=out/(name+'.jsonl')
        if not trace.exists():continue
        js=read(config)['jobs']
        log=[json.loads(line) for line in trace.read_text().splitlines()]
        by_id={x['id']:x for x in log if 'id' in x}
        if len(by_id)!=len(js) or set(by_id)!=set(range(1,len(js)+1)):
            report[name]=dict(**s,error='incomplete first attempt',logged=len(by_id),requests=len(js))
            continue
        real=[(j,by_id[j['id']]) for j in js]
        costs=defaultdict(list); calls=[]
        for j,r in real:
            if r['outcome']=='completed':
                a,b=r['api_start_us'],r['api_end_us']
                costs[j['model']].append(b-a)
                calls.append((a,b,j['id']))
        calls.sort();starts=[a for a,_,_ in calls]
        by_start=[r for _,r in sorted(real,key=lambda x:x[1]['begin_us'])]
        # Wall-time gap after the first queued job should already have been runnable.
        all_jobs={j['id']:j for j in js}
        idle_late=[]
        for prev,nxt in zip(by_start,by_start[1:]):
            late=nxt['begin_us']-max(prev['end_us'],all_jobs[nxt['id']]['ready_us'])
            if late>=1000:
                idle_late.append(dict(us=late,previous=prev['id'],next=nxt['id'],
                                      before_us=prev['end_us'],after_us=nxt['begin_us']))
        waits=[]; missed=[]; blocked=[]
        for j,r in real:
            t=j['ready_us']; ready_index=bisect_right(starts,t)-1
            wait=r['begin_us']-t; waits.append(wait)
            blocker=calls[ready_index][2] if ready_index>=0 and t<calls[ready_index][1] else None
            if blocker is not None and blocker!=j['id']:blocked.append(j['id'])
            if r['outcome']!='completed' or r['end_us']>j['release_us']+DEADLINE:
                missed.append(dict(id=j['id'],blocking_id=blocker,bend=j['bend'],vehicle=j['vehicle'],
                                   outcome=r['outcome'],delay_us=r['end_us']-j['release_us']))
        report[name]=dict(**s,requests=len(js),outcomes=Counter(r['outcome'] for _,r in real),
                          misses=len(missed),misses_with_delivery_reserve=sum(r['outcome']!='completed' or
                            r['end_us']>j['release_us']+DEADLINE-f['delivery_reservation_us'] for j,r in real),
                          api_busy=union([(a,b) for a,b,_ in calls],0,DURATION)/DURATION,
                          wait95_us=float(np.percentile(waits,95)),waitmax_us=max(waits),blocked=len(blocked),
                          misses_in_bend=sum(x['bend'] for x in missed),misses_with_busy_arrival=sum(
                              x['blocking_id'] not in (None,x['id']) for x in missed),
                          longest_no_service_after_ready=max(idle_late,key=lambda r:r['us'],default=None),
                          missed=missed,api_us_per_model={m:median(v) for m,v in costs.items()},
                          demand_witness=demand_window(js,{m:min(v) for m,v in costs.items()}))
    write_json(out/'device_summary.json',report)
    return report


def transfer_example(out,summary,workload,action):
    """Identify a shared update in fixed-upgrade and rotating device replays."""
    prefix=f'n{workload}_'
    def load(name):
        jobs=read(out/(name+'.json'))['jobs']
        stamps=[json.loads(line) for line in (out/(name+'.jsonl')).read_text().splitlines()]
        by_id={r['id']:r for r in stamps if 'id' in r}
        return {(j['vehicle'],j['release_us']):(j,by_id[j['id']]) for j in jobs}
    fixed_name=prefix+action+'_normal'; moving_name=prefix+'rotate_'+action+'_normal'
    if not all(k in summary and 'misses' in summary[k] for k in (fixed_name,moving_name)):return None
    fixed,moving=map(load,(fixed_name,moving_name))
    for key,(j,now) in sorted(moving.items(),key=lambda kv:kv[0][1]):
        if key not in fixed or not j['bend'] or now['outcome']!='completed':continue
        was,old=fixed[key]
        t=j['release_us']; due=t+DEADLINE
        if was['input']!=j['input'] or was['model']!=j['model']:continue
        if now['end_us']>due or (old['outcome']=='completed' and old['end_us']<=due):continue
        lo=max(0,t-DEADLINE)
        donations=[]
        for donor in {v for v,_ in fixed if v!=j['vehicle']}:
            def cost(group):
                own=[(r['api_start_us'],r['api_end_us']) for (v,_),(k,r) in group.items()
                     if v==donor and not k['bend'] and 'api_start_us' in r]
                return union(own,lo,due)
            a,c=cost(fixed),cost(moving)
            if a>c:donations.append(dict(vehicle=donor,fixed_us=a,rotate_us=c,less_us=a-c))
        if donations:
            return dict(fixed=fixed_name,rotate=moving_name,same_input=j['input'],receiver=j['vehicle'],
                        model=j['model'],release_us=t,due_us=due,window_us=[lo,due],
                        fixed_event=old,rotate_event=now,donors=sorted(donations,key=lambda z:-z['less_us']))
    return None


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('action',choices=('freeze','audit'));p.add_argument('out',type=Path)
    a=p.parse_args(); (freeze if a.action=='freeze' else audit)(a.out)
