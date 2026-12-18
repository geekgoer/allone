"""Counterfactual device sensitivity using the frozen arrival lists, without hardware."""
import argparse
from collections import Counter
from math import ceil
from pathlib import Path
import heapq
from statistics import median

import numpy as np

from .gate_risk_audit import emit
from .local53_device_plan import HORIZON, PERIODS, acquire, mapped, naked
from .run_fullroute import read

MEDIAN=1271
RESERVED=1355
BUDGET=12969670
END=HORIZON*1000


def simulate(jobs,delay='trace',service=MEDIAN,guard='55ms',actual_deadline=False):
    streams={}
    if delay in ('median','rotated'):
        for j in jobs:
            streams.setdefault(j['vehicle'],[]).append(j)
        delays={}
        for i,s in streams.items():
            s.sort(key=lambda j:j['release_us'])
            seq=[j['ready_us']-j['release_us'] for j in s]
            # Rotate each lane by a different deterministic number of slots
            # to decorrelate the copied input-readiness profiles.
            offset=(17*i+7)%len(seq)
            center=round(median(seq))
            delays.update({j['id']:center if delay=='median' else seq[(k+offset)%len(seq)]
                           for k,j in enumerate(s)})
    items=[]
    for j in jobs:
        rel=j['release_us']
        ready=j['ready_us'] if delay=='trace' else rel+(24000 if delay=='reserved' else delays[j['id']])
        due=j['logged_due_us'] if actual_deadline else j['device_due_us']
        items.append((ready,due,rel,j['priority'],j['id']))
    items.sort()
    counts=Counter(); q=[]; i=0; now=0; last=0; min_slack=None; max_wait=0
    for _ in items:
        if not q and now<items[i][0]: now=items[i][0]
        while i<len(items) and items[i][0]<=now:
            ready,due,rel,rank,tag=items[i]
            heapq.heappush(q,(due,rel,rank,tag,ready)); i+=1
        due,rel,_,_,ready=heapq.heappop(q)
        if (guard=='55ms' and now>=rel+55000) or (guard=='30ms_projected' and now+RESERVED>due):
            counts['expired']+=1
            continue
        max_wait=max(max_wait,now-ready)
        now+=service; last=now
        slack=due-now
        min_slack=slack if min_slack is None else min(min_slack,slack)
        counts['late' if slack<0 else 'on_time']+=1
    return dict(planned=len(jobs),on_time=counts['on_time'],late=counts['late'],expired=counts['expired'],
                max_wait_us=max_wait,min_executed_slack_us=min_slack,last_finish_us=last,
                demand_pct=100*len(jobs)*service/END,old_api_budget_ok=1258*len(jobs)<=BUDGET)


def fixed_mix(target):
    """Choose as many whole-flight 60-ms lanes as the comparison cost allows."""
    base={i for _,i,_,_ in naked(60,'f106')[0]}
    best=None
    for k in range(1,60):
        selected={int(i*60//k) for i in range(k)}
        for high_shift in range(0,60,3):
            phase={}
            for group,period in ((sorted(selected),60),(sorted(base-selected),106)):
                for j,i in enumerate(group):
                    phase[i]=((j*period//len(group)+(high_shift if period==60 else 0))%period,period)
            length=sum(len(range(phi,HORIZON,p)) for phi,p in phase.values())
            rel=np.concatenate([np.arange(phi,HORIZON,p) for phi,p in phase.values()])
            bins=np.bincount(rel,minlength=HORIZON)
            # Tie-break on estimated peak ready burst at a 5 ms scale and then on collisions in ms bins.
            pref=np.r_[0,np.cumsum(bins)]
            key=(abs(length-target),int(np.max(pref[5:]-pref[:-5])),int(np.sum(bins*bins)),k,high_shift)
            if best is None or key<best[0]:
                best=(key,phase,selected)
    _,phase,selected=best
    rows=[(t,i,p,False) for i,(phi,p) in phase.items() for t in range(phi,HORIZON,p)]
    return rows,phase,selected


def audit(out):
    out=out.resolve(); d=out/'analysis'
    streams={i:acquire(i,[])[0] for i in (1,2)}
    frozen=[]; grid=[]
    for part in ('device_main','device_boundary'):
        root=out/part
        for name,spec in read(root/'replay_freeze.json')['scenarios'].items():
            jobs=read(root/(name+'.json'))['jobs']
            for ready,service,guard,spare in (('trace',MEDIAN,'55ms',False),('trace',MEDIAN,'30ms_projected',False),
                                             ('median',MEDIAN,'55ms',False),('rotated',MEDIAN,'55ms',False),
                                             ('reserved',RESERVED,'none',False),('trace',MEDIAN,'55ms',True)):
                result=simulate(jobs,ready,service,guard,spare)
                frozen.append(dict(scenario=name,ready=ready,service_us=service,drop_rule=guard,
                                   deadline='logged freshness/next update/55ms minus 6ms' if spare else 'release+30ms',**result))
    for n in (45,48,60):
        tables=[(f'f{p}',naked(n,f'f{p}')) for p in PERIODS]+[(f'window_groups_{g}',naked(n,'stagger',g)) for g in (1,2,3,ceil(n/9))]
        if n==60:
            mix,phase,selected=fixed_mix(len(naked(60,'stagger')[0]))
            tables.append(('fixed_mix_costmatched',(mix,0)))
            emit(d/'fixed_mix_streams.csv',[dict(vehicle=i,phase_ms=phi,period_ms=p,fixed_high=i in selected,
                                                  higher_frequency_in_difficulty=i in selected) for i,(phi,p) in phase.items()])
        for name,(rows,k) in tables:
            for source in (1,2):
                jobs=mapped(rows,streams[source])
                for ready,service in (('trace',MEDIAN),('reserved',RESERVED)):
                    grid.append(dict(n=n,source=source,arm=name,peak_active=k,ready=ready,service_us=service,
                                     **simulate(jobs,ready,service,'none' if ready=='reserved' else '55ms')))
    emit(d/'device_sensitivity.csv',frozen)
    emit(d/'device_offline_grid.csv',grid)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('out',type=Path)
    audit(p.parse_args().out)
