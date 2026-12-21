"""Causal audit of real ready-queue snapshots before enabling any new dispatch."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .contact48_plan import OUT, fleet
from .gate_risk_audit import emit
from ..tier3_review.constrained_replay import Job, queue, MS, MISSING

NS_US=1_000
NS_MS=1_000_000


def reserved(plan,actual,at_ns):
    """Internal midpoints are hard obligations. Only a prior boundary commit counts."""
    if 'feedback_edge' not in plan:
        return True
    event=actual.get('fleet48_feedback')
    return bool(event and event['kept'] and event['commit_ns']<=at_ns)


def matched(job,version):
    return job.get('sample_adopted_id')==version and version not in (None,0)


def current(job,at_ns):
    return job.get('visible_ns',10**30)<=at_ns and job.get('dispatch_ns',10**30)>=at_ns


def risk(frame,j,half):
    x,y,nx,ny=frame
    p=j.get('position'); v=j.get('velocity')
    if p is None or v is None:return None
    left=(x-p[0])*nx+(y-p[1])*ny
    speed=v[0]*nx+v[1]*ny
    if speed<=1:return None
    eta=left/speed
    e=(p[0]-x)*-ny+(p[1]-y)*nx
    side=-v[0]*ny+v[1]*nx
    outward=side if e>=0 else -side
    if not (0<eta<=.36 and outward>.05):return None
    if half-abs(e+side*eta)>.08:return None
    return eta


def later_bases(jobs,edited):
    return [j for j in jobs if j['vehicle']==edited['vehicle'] and
            j['study_role']=='base' and j['release_ns']>edited['release_ns']][:2]


def check_options(jobs,now,holds,cost,gap,priority,lanes,two):
    """Equal-cost comparison of EDF and one front insertion, using one deadline model."""
    k=queue(jobs,now,holds,cost,gap)
    c=queue(jobs,now,holds,cost,gap,first=priority)
    changed={j for j in k if k[j]['end']!=c[j]['end'] or k[j]['reason']!=c[j]['reason']}
    loss=[j for j in changed if (k[j]['reason']=='pass' and c[j]['reason']!='pass') or
          (k[j]['reason']!='pass' and c[j]['slack']<k[j]['slack'])]
    members={lanes[j] for j in changed}
    guards={b for j in changed for b in two[j]}
    if any(len(two[j])<2 for j in changed):
        return 'open_successor_tail',len(changed),len(members),None
    if loss or any(c[j]['reason']!='pass' for j in guards):
        return 'successor_or_new_miss',len(changed),len(members),min(
            (c[j]['slack'] for j in guards|set(loss)),default=None)
    return 'pass',len(changed),len(members),min((c[j]['slack'] for j in guards),default=None)


def run(out,dest=None):
    dest=dest or out/'audit_old'
    dest.mkdir(parents=True,exist_ok=True)
    inputs=fleet.ROOT/'fleet48/formal'
    dev=fleet.ROOT/'fleet48/development'
    profile=fleet.read(fleet.ROOT/'runtime/seven_profile.json')['costs']
    nominal={int(n):q['service_us'] for n,q in profile.items()}
    latencies=[]; gaps=[]
    from ..tier3_review.constrained_replay import busy_stats
    for p in sorted(dev.glob('development_*_C/result.json')):
        r=fleet.read(p)
        o=r['server_origin_ns']
        latencies.extend((q['adopt_server_ns']-o-q['dpu_done_ns'])/NS_US for q in r['requests']
                        if 'adopt_server_ns' in q and 'dpu_done_ns' in q)
        gaps.append(busy_stats(r))
    uncertainty=float(np.percentile(latencies,95)-np.percentile(latencies,50))
    hard_gain=3000+max(0,uncertainty)
    summary=[]; examples=[]; historical_contacts=[]; stale=[]
    for d in sorted(inputs.glob('formal_*/result.json')):
        path=d.parent; raw=fleet.read(d); cfg=fleet.read(path/'config.json')
        jobs=raw['requests']; plan=cfg['jobs']; origin=raw['server_origin_ns']
        frames=dict(zip(cfg['case']['vehicles'],cfg['case']['fleet48_gates'],strict=True))
        half=cfg['case']['recovery']['half_width_m']
        recorded=raw['continuity']['visible_tags']; reasons=Counter()
        origin_stats=Counter(); previous={}
        adopted=sorted(((q['receipt_ns'],q) for q in jobs if q.get('adopt_server_ns') and q.get('receipt_ns')),
                       key=lambda x:(x[0],x[1]['tag']))
        idx=0; posn=[q['release_ns'] for q in jobs]
        tags={q['tag']:q for q in jobs}
        period_mid={(q['vehicle'],q['release_ms']):q for q in jobs}
        roles=defaultdict(list)
        for j in jobs:
            if j['study_role']=='base':roles[j['vehicle']].append(j['release_ns'])
        for record in raw['continuity']['events']:
            at,_,_,_,edf,selected,_,_,_,_,offset,n=record
            while idx<len(adopted) and adopted[idx][0]<=at:
                t,j=adopted[idx]; idx+=1
                previous[j['vehicle']]=j
            visible=[tags[k] for k in recorded[offset:offset+n]]
            if n<2 or edf==0:continue
            reasons['contested']+=1
            filtered=[j for j in visible if j['tag']==selected or (j.get('dispatch_guard_ns',10**30)>at and
                      j.get('visible_ns',10**30)<=at and 'cutoff_ns' in j)]
            if not filtered:
                reasons['missing_ready_fields']+=1
                continue
            ranked=sorted(filtered,key=lambda j:(j['cutoff_ns'],j['ready_ns'],j['tag']))
            if ranked[0]['tag']!=edf:
                reasons['edf_snapshot_mismatch']+=1
                continue
            reasons['edf_snapshot_match']+=1
            if edf!=selected:reasons['actual_non_edf']+=1
            potential=[]
            elapsed=0.
            for j in ranked:
                eta=risk(frames[j['vehicle']][1],j,half)
                if elapsed and eta is not None:
                    potential.append((eta,j,elapsed))
                elapsed+=nominal[j['model']]+max(g['busy_gap_us'][0] for g in gaps)
            for eta,j,adv in sorted(potential,key=lambda q:q[0])[:2]:
                reasons['visible_risk_candidate']+=1
                tag=j['tag']; old=previous.get(j['vehicle'],{})
                if not matched(j,old.get('tag')):
                    reason='version_unconfirmed'
                elif eta*1000<=6+nominal[j['model']]/1000 or adv<hard_gain:
                    reason='below_adoption_resolution'
                else:
                    # Only ready versions and prior boundary commits are visible.
                    # Future readiness uses the calibrated budget, never its recorded future value.
                    horizon=at+300*NS_MS
                    pending={x['tag']:x for x in ranked}
                    i=bisect_left(posn,at)
                    stop=bisect_left(posn,horizon)
                    for r in jobs[i:stop]:
                        if reserved(plan[r['tag']-1],r,at):
                            pending.setdefault(r['tag'],r)
                    z=sorted(pending.values(),key=lambda x:x['release_ns'])
                    lane={x['tag']:x['vehicle'] for x in z}
                    two={x['tag']:[y['tag'] for y in z if y['vehicle']==x['vehicle'] and
                                   y['study_role']=='base' and y['release_ns']>x['release_ns']][:2] for x in z}
                    now=at//NS_US
                    clock_width=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
                    held={v:(x['adopt_server_ns']-origin-clock_width)//NS_US for v,x in previous.items()}
                    lookup={x['tag'] for x in ranked}
                    sl=[Job(x['tag'],x['vehicle'],x['release_ns']//NS_US,
                          x['visible_ns']//NS_US if x['tag'] in lookup else x['release_ns']//NS_US+6100,
                          x['cutoff_ns']//NS_US if x['tag'] in lookup else x['release_ns']//NS_US+36000,
                          x['model'],x['study_role']=='base') for x in z]
                    # Busy P95 measured by the historical dispatcher is separate
                    # from receiver/network delay, which queue() charges once.
                    measured_gap=max(g['busy_gap_us'][1] for g in gaps)
                    reason,changed,affected,margin=check_options(sl,now+100,held,nominal,measured_gap,tag,lane,two)
                    if reason=='pass':
                        end=max(x.rel for x in sl)
                        baseline=queue(sl,now+100,held,nominal,measured_gap)
                        promoted=queue(sl,now+100,held,nominal,measured_gap,first=tag)
                        # Require convergence before the reserved horizon ends.
                        # A positive replay would still need live validation.
                        if any(q.rel>=end-25000 and baseline[q.tag]!=promoted[q.tag] for q in sl):
                            reason='needs_confirmed_busy_frontier'
                    examples.append(dict(trial=path.name,at_ns=at,edf=edf,target=tag,estimate_us=adv,
                        eta_ms=eta*1000,reason=reason,changed=changed,affected=affected,margin_us=margin))
                    reasons['executed_counterfactual']+=1
                reasons[reason]+=1
                if reason!='needs_confirmed_busy_frontier':
                    stale.append(dict(trial=path.name,at_ns=at,edf=edf,target=tag,reason=reason,estimate_us=adv,
                                      eta_ms=eta*1000,version=j.get('sample_adopted_id'),last_receipt_version=old.get('tag')))
        for q in jobs:
            if q['study_role']!='base' or q['release_ms']<3130:continue
            m=period_mid.get((q['vehicle'],q['release_ms']+53))
            if m and m['study_role']=='inserted':
                origin_stats['midpoint_followed']+=1
                if 'feedback_edge' not in plan[m['tag']-1]:
                    origin_stats['prior_hard_midpoints']+=1
                if m.get('adopt_server_ns') and m.get('adoption_upper_ns',MISSING)<=m['cutoff_ns']:
                    origin_stats['midpoint_adopted_on_time']+=1
        bars={a['name'] for a in fleet.read(path/'gates.json')}
        hit={}
        for e in fleet.read(path/'contact.json')['events']:
            if e['object_name'] in bars:hit.setdefault(e['vehicle'],e)
        historical_contacts.extend(dict(e,trial=path.name) for e in hit.values())
        summary.append(dict(trial=path.name,arm=path.name.rsplit('_',1)[-1],
            collisions=len(hit),actual_adopted_contested=sum(j.get('adopt_server_ns') is not None and
            j.get('ready_count',0)>=2 for j in jobs),**reasons,**origin_stats))
        print(path.name,'contacts',len(hit),'estimates',dict(reasons),flush=True)
    emit(dest/'old_ready_trials.csv',summary)
    emit(dest/'old_named_contacts.csv',historical_contacts)
    emit(dest/'ready_counterfactuals.csv',examples)
    emit(dest/'ready_reject_examples.csv',stale)
    live_candidates=[x for x in examples if x['reason']=='pass']
    fleet.write_json(dest/'dispatch_screen.json',dict(eligible_for_live=bool(live_candidates),threshold_us=hard_gain,
        calibration_done_to_adopt_us=np.percentile(latencies,[50,95,99,100]).tolist(),
        ready_calibration=gaps,observed_trials=len(summary),examined_counterfactuals=len(examples),
        trigger_rule='outward, 0-360 ms to gate, <=8 cm projected clearance, over one tick',
        gate_reason='no candidate with verified adoption gain and a closed, version-matched follow-on calendar',
        examples_by_reason=dict(Counter(x['reason'] for x in examples))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    run(a.out,a.dest)
