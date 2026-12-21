"""Review boundary decisions on a longer fixed calendar and characterize the raw history."""
import argparse
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .constrained_flight import OUT
from .constrained_replay import (Job, MISSING, HORIZON, MS, SOURCES, calibration,
    committed, extract, pressure_tables, queue,calculate)
from .pilot_runtime import read,write
from ..airsim_command_timing.gate_risk_audit import emit


def long_check(out,replay,dest):
    dest.mkdir(exist_ok=True,parents=True)
    costs,profiles=calibration()
    candidates=read(replay/'device_candidates.json')
    choices=[]
    for n in ('48','60'):
        for kind in ('boundary_control','diagnostic_reject'):
            z=[q for q in candidates if q['source'].startswith(n) and q.get(kind)]
            if z:
                choices.extend(sorted(z,key=lambda q:(abs(q['H_slack_us']),q['source'],q['trial'],q['tag']))[:2])
    checked=[]
    timelines=[]
    for row in choices:
        source=Path(row['device_source'])
        r=read(source/'result.json')
        cfg=read(source/'config.json')
        at=row['at_us']
        jobs,rel,by,base_next,all_next,ack,active,starts,fixed=extract(r,cfg)
        profile=profiles[int(row['source'][:2])]
        nominal=profile['ready'][0]
        gap=profile['gap'][0]
        first=[Job(**q) for q in row['baseline_slots']]
        target=row['tag']
        t=row['release_us']
        # Extend from the end of the local calendar. Future readiness is
        # estimated from its release; no actual future timestamp or duration
        # is used in this branch. The existing optional reservations use the
        # same as-of commitment rule as the local snapshot.
        tail=[]
        for j in jobs[bisect_left(rel,at+HORIZON):]:
            if not committed(j,at*1000,fixed):
                continue
            k=j['tag']
            release=rel[k-1]
            next_release=base_next.get(k,MISSING)
            tail.append(Job(k,j['vehicle'],release,release+nominal,release+36*MS,
                            int(j['model']),j['study_role']=='base',next_release))
        stable={}
        table=pressure_tables(first+tail,target,t+53*MS,t+53*MS+nominal)
        nominal_cost={k:v[0] for k,v in costs.items()}
        for a,z in table.items():
            stable[a]=queue(z,max(at+40,row['free_us']),row['confirmed_hold'],nominal_cost,gap)
        for arm in ('M','H'):
            k=stable['K']; v=stable[arm]
            harms=[tag for tag in k.keys()&v.keys() if k[tag]['reason']=='pass' and v[tag]['reason']!='pass']
            older=[tag for tag in k.keys()&v.keys() if k[tag]['reason']!='pass' and v[tag]['slack']<k[tag]['slack']]
            far=[tag for tag in harms if by[tag]['release_ns']//1000>=at+HORIZON]
            checked.append(dict(source=row['source'],trial=row['trial'],tag=target,action=arm,
                context='all remaining known mandatory reservations with predicted future readiness',
                first_window_jobs=len(first),full_jobs=len(first)+len(tail),local_approved=row['verdict'][arm]['ok'],
                whole_new_losses=len(harms),whole_worsened=len(older),outside_local_new_losses=len(far),
                existing_losses=sum(x['reason']!='pass' for x in k.values()),
                target_pass=v[target]['reason']=='pass',extra_pass=(v[-target]['reason']=='pass' if arm=='H' else None),
                earliest_harm=min(harms,key=lambda s:by[s]['release_ns'],default=None)))
        for arm,g in stable.items():
            relevant={target,*row['verdict']['M']['guards'],*row['verdict']['H']['guards'],
                      *row['verdict']['M']['changed'],*row['verdict']['H']['changed']}
            if arm=='H':relevant.add(-target)
            for tag in sorted(relevant & g.keys()):
                timelines.append(dict(source=row['source'],trial=row['trial'],tag=target,action=arm,
                    checked_tag=tag,**g[tag]))
    emit(dest/'full_calendar.csv',checked)
    emit(dest/'full_successors.csv',timelines)
    return checked


def inventory(dest,*,check_identity=True):
    rows=[]
    identity=[]; exceptions=[]
    from ..airsim_command_timing.admission_trial_identity import reconcile
    for source,folder in SOURCES.items():
        for f in sorted(folder.glob('**/config.json')):
            p=f.parent/'result.json'
            if not p.exists():
                rows.append(dict(source=source,trial=f.parent.name,phase='unknown',status='missing_result',n=0))
                identity.append(dict(source=source,trial=f.parent.name,raw_dir=str(f.parent),record='missing_result'))
                continue
            cfg=read(f)['case']
            raw=read(p)
            if check_identity:
                config=read(f)
                files=('config.json','result.json','adoption_wire.json','tracks.json','gates.json','contact.json','wind.json')
                absent=[n for n in files if not (f.parent/n).exists()]
                meta=dict(source=source,trial=f.parent.name,raw_dir=str(f.parent),missing=absent,
                          board_trial=raw.get('trial_id'),origin=raw.get('server_origin_ns'))
                try:
                    if 'adoption_wire.json' in absent:raise ValueError('journal missing')
                    journal,problems=reconcile(raw,read(f.parent/'adoption_wire.json'),config['trial_id'],
                        raw['server_origin_ns'],config['trial_command_base'])
                    identity.append(dict(meta,record='read',confirmed=sum(len(z['events']) for z in journal.values()),
                        exceptions=len(problems)))
                    exceptions.extend(dict(x,source=source,trial=f.parent.name) for x in problems)
                except (ValueError,KeyError) as exc:
                    identity.append(dict(meta,record='identity_error',error=str(exc)))
            ids={v:i for i,v in enumerate(cfg['vehicles'])}
            tally=Counter()
            for j in raw['requests']:
                i=ids[j['vehicle']]
                t=j['release_ms']/1000
                a=cfg['gate_times'][i][2]
                phase=('gate3' if a-.795<=t<=a+.106 else 'bend'
                    if any(l<=t<=h for l,h in cfg['bends'][i]) else 'straight')
                tally[phase,j['study_role'],j['status']]+=1
            rows.extend(dict(source=source,trial=f.parent.name,phase=phase,role=role,status=status,n=n)
                for (phase,role,status),n in tally.items())
    emit(dest/'phase_inventory.csv',rows)
    if check_identity:
        emit(dest/'historical_identity.csv',identity)
        emit(dest/'historical_identity_exceptions.csv',exceptions)


def timing(replay,dest):
    candidates=read(replay/'device_candidates.json')
    costs,profiles=calibration()
    costs={k:v[0] for k,v in costs.items()}
    rows=[]
    for row in candidates:
        jobs=[Job(**x) for x in row['baseline_slots']]
        prof=profiles[int(row['source'][:2])]
        for repetition in range(3):
            t=perf_counter_ns()
            _,_,result=calculate(jobs,row['tag'],row['at_us'],row['free_us'],
                row['confirmed_hold'],costs,prof['gap'][0],prof['ready'][0])
            elapsed=(perf_counter_ns()-t)/1000
            rows.append(dict(source=row['source'],trial=row['trial'],tag=row['tag'],repetition=repetition,
                jobs=len(jobs),active_lanes=len({j.lane for j in jobs}),full_trial_lanes=int(row['source'][:2]),
                python_wall_us=elapsed,agreement=all(result[a]['ok']==row['verdict'][a]['ok'] for a in ('M','H'))))
    emit(dest/'host_planning_timing.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--replay',type=Path)
    p.add_argument('--dest',type=Path)
    p.add_argument('--timing-only',action='store_true')
    p.add_argument('--inventory-only',action='store_true')
    a=p.parse_args()
    dest=a.dest or a.out/'replay_extended'
    source=a.replay or a.out/'replay_revised'
    if a.timing_only:timing(source,dest)
    elif a.inventory_only:inventory(dest)
    else:
        print('extended',long_check(a.out,source,dest),flush=True)
        inventory(dest)
