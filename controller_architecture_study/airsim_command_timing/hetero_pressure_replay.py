"""Replay recorded admissions against the new rolling guard, without inventing receipts."""
import argparse
from collections import Counter, deque
from pathlib import Path

import numpy as np

from .fullroute_plan import write_json
from .frozen_schedule import open_schedule
from .gate_risk_audit import emit
from .hetero_history import CURRENT, PREVIOUS
from .run_fullroute import read


RUNS=('formal_3_minus_T','formal_3_minus_C','formal_3_plus_C',
      'formal_4_calm_C','formal_6_minus_C','formal_6_plus_C')


def replay(out):
    _,old=open_schedule(PREVIOUS/'formal/gate3_freeze.json')
    base={r['id']:r['jobs'] for r in old if r['id'] in RUNS}
    costs=read(PREVIOUS/'runtime/seven_profile.json')['costs']
    service=lambda m: costs[str(m)]['service_us']+80
    rows=[]
    for id in RUNS:
        raw=read(PREVIOUS/'formal'/id/'result.json')['requests']
        frozen=base[id]
        demand=np.zeros(max(j['release_ms'] for j in frozen)+101,dtype=np.int64)
        for j in frozen:
            if not j.get('optional'):
                demand[j['release_ms']]+=service(j['model'])
        costs_by_width={w:np.convolve(demand,np.ones(w,dtype=np.int64),mode='full')[w-1:] for w in (45,100)}
        for guards in ('device','both'):
            windows={w:s.copy() for w,s in costs_by_width.items()}
            starts=deque()
            holds=deque()
            group=sorted((j['admission_transfer']['freeze_ns']//1000,j['tag'],j)
                         for j in raw if 'admission_transfer' in j)
            for time,_,j in group:
                a=j['admission_transfer']
                while starts and starts[0]<=time-100_000:
                    starts.popleft()
                while holds and holds[0][0]<=time-100_000:
                    holds.popleft()
                overloaded=(len(starts)>=24 or sum(s>time-45_000 for s in starts)>=12 or
                    sum(v for t,v in holds if t>time-45_000)>=3500 or sum(v for _,v in holds)>=7000)
                status='recorded_decline'
                limit=None
                if guards=='both' and overloaded:
                    status='planning_window'
                elif a['installed']:
                    hit=next((x for x in a['donors'] if x['reason']=='installed'),None)
                    if hit is None:
                        status='missing_install_detail'
                    else:
                        before=frozen[j['tag']-1]
                        edits={j['release_ms']:service(hit['candidate_model'])-
                            (service(before['model']) if not before.get('optional') else 0)}
                        donor=j.get('transfer_from') or j.get('time_joint_model',{}).get('pair_donor')
                        if donor:
                            d=raw[donor-1]
                            new=service(d['model']) if j.get('time_joint_model',{}).get('pair_donor') else 0
                            edits[d['release_ms']]=edits.get(d['release_ms'],0)+new-service(frozen[donor-1]['model'])
                        updates={}
                        for w,cap in ((45,30000),(100,67000)):
                            start=max(0,min(edits)-w+1)
                            end=max(edits)+1
                            delta=np.zeros(end-start,dtype=np.int64)
                            for release,c in edits.items():
                                delta[max(0,release-w+1-start):release-start+1]+=c
                            limit_here=(windows[w][start:end]+delta>cap)&(delta>0)
                            limit_here[:max(0,time//1000-w-start+1)]=False
                            if limit_here.any():
                                limit=w
                            updates[w]=(start,end,delta)
                        status='rolling_service' if limit else 'recorded_install_survives'
                        if not limit:
                            for w,(start,end,delta) in updates.items():
                                windows[w][start:end]+=delta
                if status!='planning_window':
                    starts.append(time)
                    holds.append((time,a['lock_us']))
                rows.append(dict(run=id,guards=guards,freeze_us=time,tag=j['tag'],vehicle=j['vehicle'],
                    original_install=a['installed'],offline_check=status,limiting_window_ms=limit,
                    actual_status=j['status'],actual_adoption_ns=j.get('adoption_upper_ns')))
    emit(out/'historical_guard_replay.csv',rows)
    group=Counter((r['run'],r['guards'],r['offline_check']) for r in rows)
    write_json(out/'historical_guard_replay.json',dict(
        semantics='Observed actions only. Freeze proxies for start, old recorded lock time, predictive grid service. No carry, changed states or hypothetical receipts.',
        counts=[dict(run=k[0],guards=k[1],check=k[2],n=v) for k,v in sorted(group.items())]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=CURRENT/'offline')
    replay(p.parse_args().output)
