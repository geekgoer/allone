"""Reconcile frozen EDF service with the board's observed service and inter-call time."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from heapq import heappop, heappush
import json
from pathlib import Path
from statistics import median
from shutil import copyfile

import numpy as np

from .fullroute_plan import write_json
from .run_fullroute import read
from .run_single_period_contrast import digest


NAMES=('n24_base_spread','n24_model_normal','n24_mixed_model_normal','n24_rotate_model_normal')
ANOMALY='n12_rate_normal'
US=55_000


def freeze(out,prior):
    if (out/'device/replay_freeze.json').exists():return
    p=prior/'device'; q=out/'device'
    reference=read(p/'replay_freeze.json')
    assert digest(p/'raw237.bin')==reference['vectors_sha256']
    q.mkdir(exist_ok=True)
    copyfile(p/'raw237.bin',q/'raw237.bin')
    pairs=[(k,'inline1' if i%2==0 else 'buffered1') for i,k in enumerate(NAMES)]
    pairs += [(k,'buffered1' if i%2==0 else 'inline1') for i,k in enumerate(NAMES)]
    pairs.extend(((NAMES[1],'inline2'),(NAMES[1],'buffered2')))
    scenarios={}
    for k,kind in pairs:
        f=p/(k+'.json'); name=k+'_'+kind
        assert digest(f)==reference['scenarios'][k]['sha256']
        copyfile(f,q/(name+'.json'))
        scenarios[name]=dict(reference['scenarios'][k],original=k,record_mode=kind)
    write_json(q/'replay_freeze.json',dict(reference,scenarios=scenarios,
               prior_sha256=digest(p/'replay_freeze.json'),prior_executable_sha256=digest(p/'capacity_replay')))
    build_calibration(out,prior)


def logs(p,name):
    jobs=read(p/(name+'.json'))['jobs']
    with (p/(name+'.jsonl')).open(encoding='utf-8') as f:
        rr=[r for l in f if 'id' in (r:=json.loads(l))]
    by_id={j['id']:j for j in jobs}
    if len(rr)!=len(jobs) or set(by_id)!={r['id'] for r in rr}:raise ValueError('incomplete '+name)
    return jobs,rr,by_id


def intervals(jobs,rr,by_id):
    busy=defaultdict(list); idle=[]; services=defaultdict(list); wrapper=defaultdict(list)
    for r in rr:
        if r['outcome']!='completed':continue
        m=by_id[r['id']]['model']
        services[m].append(r['end_us']-r['begin_us'])
        wrapper[m].append(r['end_us']-r['begin_us']-r['service_us'])
    running=set(); after=0
    for a,b in zip(rr,rr[1:]):
        while after<len(jobs) and jobs[after]['ready_us']<=a['end_us']:
            running.add(jobs[after]['id']);after+=1
        running.discard(a['id'])
        gap=b['begin_us']-a['end_us']
        if running and a['outcome']=='completed':busy[by_id[a['id']]['model']].append(gap)
        if not running:
            left=max(a['end_us'],by_id[b['id']]['ready_us'])
            idle.append(dict(previous=a['id'],next=b['id'],idle_us=min(gap,left-a['end_us']),
                             late_wake_us=max(0,b['begin_us']-left)))
    summary=lambda g:{m:dict(n=len(x),p50=median(x),p95=float(np.percentile(x,95)),p99=float(np.percentile(x,99)))
                      for m,x in g.items()}
    return dict(busy=summary(busy),outer_service=summary(services),wrapper=summary(wrapper),
                idle_sum_us=sum(x['idle_us'] for x in idle),
                max_late_wake=max(idle,key=lambda x:x['late_wake_us'],default=None),
                busy_gaps=sum(map(len,busy.values())),busy_gap_median=median([v for x in busy.values() for v in x]) if busy else None)


def build_calibration(out,prior):
    p=prior/'device'
    data={name:intervals(*logs(p,name)) for name in (*NAMES,ANOMALY)}
    write_json(out/'replay_costs_frozen.json',dict(cases=data,old_profile=read(prior/'profile/profile.json')['costs'],
               source={n:digest(p/(n+'.jsonl')) for n in data},
               calibration='per-table per-ID median outer service and busy gap from prior board runs'))


def predict(jobs,service,busy):
    queue=[]; idx=0; finish=0; prior=None; ret=[]
    while idx<len(jobs) or queue:
        start=finish
        ready_while_running=bool(queue) or (idx<len(jobs) and jobs[idx]['ready_us']<=finish)
        if not ready_while_running:
            start=jobs[idx]['ready_us']; prior=None
        elif prior is not None:
            start+=busy.get(str(prior),0)
        while idx<len(jobs) and jobs[idx]['ready_us']<=start:
            j=jobs[idx];heappush(queue,(j['release_us'],j['priority'],j['ready_us'],idx))
            idx+=1
        j=jobs[heappop(queue)[-1]]
        expired=start>=j['release_us']+US
        finish=start+(0 if expired else service[str(j['model'])])
        ret.append(dict(id=j['id'],begin_us=start,end_us=finish,
                        outcome='expired_before_service' if expired else 'completed'))
        prior=None if expired else j['model']
    return ret


def result(jobs,rows,by_id):
    scopes={}
    for delivery in (0,6000):
        counts=Counter(); first=None
        for r in rows:
            j=by_id[r['id']]
            if r['outcome']!='completed':code=r['outcome']
            elif r['end_us']>j['release_us']+US-delivery:code='finished_late'
            else:code='on_time'
            counts[code]+=1
            if code!='on_time' and first is None:first=dict(j,begin_us=r['begin_us'],end_us=r['end_us'],reason=code)
        scopes[str(delivery)]=dict(counts=counts,first=first,misses=len(jobs)-counts['on_time'])
    starts=sorted(r['begin_us'] for r in rows)
    ready=sorted(j['ready_us'] for j in jobs)
    times=list(range(0,6_300_001,25000))
    depth=(np.searchsorted(ready,times,side='right')-np.searchsorted(starts,times,side='right')).tolist()
    return dict(scopes=scopes,wait95_us=float(np.percentile([r['begin_us']-by_id[r['id']]['ready_us'] for r in rows],95)),
                tail_end_us=rows[-1]['end_us'],queue=depth,times_us=times)


def audit(out,prior):
    p=prior/'device'; q=out/'device'
    cal=read(out/'replay_costs_frozen.json')
    assert digest(q/'raw237.bin')==digest(p/'raw237.bin')
    freeze=read(q/'replay_freeze.json')
    for name,expected in freeze['scenarios'].items():
        assert digest(q/(name+'.json'))==expected['sha256']
    old={str(m):k['service_us'] for m,k in cal['old_profile'].items()}
    report={}
    for tag,name,root in [(n,n,p) for n in (*NAMES,ANOMALY)]+[
          (k,m['original'],q) for k,m in freeze['scenarios'].items() if (q/(k+'.jsonl')).exists()]:
        if root==p:assert digest(root/(tag+'.jsonl'))==cal['source'][tag]
        jobs,rr,by_id=logs(root,tag)
        ref=cal['cases'][name]
        sv={m:x['p50'] for m,x in ref['outer_service'].items()}
        gap={m:x['p50'] for m,x in ref['busy'].items()}
        variants={'old':predict(jobs,old,{}),'measured_service':predict(jobs,sv,{}),
                  'measured_service_and_dispatch':predict(jobs,sv,gap),'observed':rr}
        row={k:result(jobs,v,by_id) for k,v in variants.items()}
        row['actual_intervals']=intervals(jobs,rr,by_id)
        old_end={r['id']:r for r in variants['old']}
        mismatched=[]
        for r in rr:
            j=by_id[r['id']]
            prev=old_end[r['id']]
            if (r['outcome']!='completed' or r['end_us']>j['release_us']+US) and prev['end_us']<=j['release_us']+US:
                mismatched.append(dict(job=j,old=prev,board=r))
        row['first_optimistic']=mismatched[0] if mismatched else None
        report[tag]=row
    write_json(out/'replay_review.json',report)
    return report


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','audit'));p.add_argument('out',type=Path);p.add_argument('prior',type=Path)
    a=p.parse_args()
    (freeze if a.action=='freeze' else audit)(a.out,a.prior)
