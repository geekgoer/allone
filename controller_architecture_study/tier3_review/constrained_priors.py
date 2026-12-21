"""Recompute the old formal action deltas and 60-aircraft admission counts."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np

from .complement_audit import retained,summarize
from .complement_plan import OUT as PRIOR
from .constrained_flight import OUT
from .constrained_replay import SOURCES
from .pilot_runtime import read,sha,write
from ..airsim_command_timing.admission_trial_identity import reconcile
from ..airsim_command_timing.gate_risk_audit import emit


def run(out,dest):
    dest.mkdir(exist_ok=True,parents=True)
    pairs=[]; z={}
    for folder,r,marker,series in retained(PRIOR,'formal'):
        if series!='formal' or r['arm'] not in ('period','joint','matched_period','fixed19','repeat19'):
            continue
        if not (folder/'result.json').exists():continue
        q,*_=summarize(folder,r,marker,series)
        z[r['block'],r['arm']]=(q,r['jobs'])
    for b in range(1,7):
        base,grid=z[b,'matched_period']
        old={j['release_ms']:j['model'] for j in grid}
        for a in ('joint','period'):
            if (b,a) not in z:continue
            comp,alter=z[b,a]; grid={j['release_ms']:j['model'] for j in alter}
            changed=[t for t in old if grid[t]!=old[t]]
            extra=sorted(grid.keys()-old.keys())
            assert (changed,extra)==(([6810,11050],[]) if a=='joint' else ([],[6863,11103]))
            pairs.append(dict(arm=a,block=b,changed=changed,extra=extra,
                target_cm=comp['min_cm']-base['min_cm'],bend_cm=comp['bend_cm']-base['bend_cm'],
                api_ms=(comp['api_us']-base['api_us'])/1000))
    common=sorted({p['block'] for p in pairs if p['arm']=='joint'})
    old_delta={arm:{key:mean(p[key] for p in pairs if p['arm']==arm and p['block'] in common)
        for key in ('target_cm','bend_cm','api_ms')} for arm in ('joint','period')}
    noise=np.percentile([abs(z[b,'fixed19'][0]['min_cm']-z[b,'repeat19'][0]['min_cm']) for b in range(1,7)],90)
    emit(dest/'prior_pairs.csv',pairs)
    arrivals=[]
    mismatches=[]
    for path in sorted(SOURCES['60准入'].glob('slot_*/*_LQ')):
        if not (path/'result.json').exists():continue
        c=read(path/'config.json')
        d=read(path/'result.json')
        receipt=read(path/'adoption_wire.json')
        events,problems=reconcile(d,receipt,d['trial_id'],d['server_origin_ns'],c['trial_command_base'])
        mismatches.extend(dict(x,trial=path.name) for x in problems)
        tags={e['id']:e for z in events.values() for e in z['events'] if e['accepted']}
        # Logical IDs are only unique within a trial and vehicle.
        assert len(tags)==sum(len(z['events']) for z in events.values())
        block=next((int(r['block']) for r in worlds(path) if r['id']==path.name),None)
        for j in d['requests']:
            if j['study_role']!='inserted':continue
            v=int(j['vehicle'][5:])
            e=tags.get(j['tag'])
            on_time=e is not None and e['adopted_ns']<=d['server_origin_ns']+min(
                j['cutoff_ns'],j.get('next_release_ns',j['cutoff_ns']) or j['cutoff_ns'])
            arrivals.append(dict(trial=path.name,block=block,vehicle=v,tag=j['tag'],status=j['status'],
                windward=v in range(4,61,7) and block in (4,6,7,8),adopted=e is not None,on_time=on_time))
    emit(dest/'prior60_candidates.csv',arrivals)
    emit(dest/'prior60_receipt_issues.csv',mismatches)
    with (SOURCES['60准入'].parent/'analysis/formal_aircraft.csv').open(encoding='utf-8-sig') as stream:
        air=[r for r in csv.DictReader(stream) if r['arm']=='LQ' and int(r['vehicle'][5:]) in range(4,61,7)
             and int(r['block']) in (4,6,7,8)]
    subt=[r for r in arrivals if r['windward']]
    result=dict(common_blocks=common,prior_deltas=old_delta,prior_noise_p90_cm=float(noise),
        candidate_count=len(arrivals),real_adoptions=sum(x['adopted'] for x in arrivals),
        on_time_adoptions=sum(x['on_time'] for x in arrivals),unrelated_receipt_issues=len(mismatches),
        windward_aircraft=len(air),windward_contact=sum(r['contact']=='True' for r in air),
        windward_candidates=len(subt),windward_adoptions=sum(x['adopted'] for x in subt),
        windward_on_time=sum(x['on_time'] for x in subt))
    write(dest/'prior_summary.json',result)
    print(result,flush=True)


def worlds(path):
    with (path.parents[2]/'analysis/formal_trials.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    run(a.out,a.dest or a.out/'analysis/priors')
