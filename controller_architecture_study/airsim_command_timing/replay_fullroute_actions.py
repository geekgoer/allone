"""Replay decisions on PS knowledge timestamps, independent of future flight outcomes."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fullroute_action_evidence import VEHICLES
from .fullroute_plan import reference, write_json
from .run_fullroute import read


MS = 1_000_000
CHECK_RESERVE_NS = 3*MS
FRESHNESS_NS = 36*MS
WATCHDOG_NS = 250*MS
MODEL_US = {5:140,11:1350}


@dataclass(frozen=True)
class Candidate:
    action: str
    vehicle: str
    extra_us: int
    release_ns: int
    end_ns: int
    margins_cm: tuple = ()
    gains_cm: tuple = ()
    uncertainty_cm: tuple = ()


def controller_view(rows):
    """Each event carries only information available when PS handled it."""
    events=[]
    for row in rows:
        name=row['vehicle']
        if 'receipt_ns' in row:
            events.append((row['receipt_ns'],0,name,dict(tag=row['tag'], adoption_ns=row['adoption_upper_ns'])))
        if 'ready_ns' in row and 'sample_adopted_id' in row:
            events.append((row['ready_ns'],1,name,{k:row[k] for k in
                ('sample_adopted_id','sample_server_ns','position','velocity','tag') if k in row}))
        if 'dpu_start_ns' in row:
            events.append((row['dpu_start_ns'],2,name,dict(tag=row['tag'])))
        if 'dpu_done_ns' in row:
            events.append((row['dpu_done_ns'],3,name,dict(tag=row['tag'], dpu_us=row.get('dpu_run_us',0))))
    return sorted(events,key=lambda item:item[:2])


def gain(candidate):
    old=candidate.margins_cm
    if not old or len(old)!=len(candidate.gains_cm) or len(old)!=len(candidate.uncertainty_cm):
        return None,()
    changes=tuple(g-u for g,u in zip(candidate.gains_cm,candidate.uncertainty_cm))
    return min(m+d for m,d in zip(old,changes))-min(old),changes


def choose(candidates, *, now, used, reserved, budget, noise_cm, peer_tolerance_cm, device_noise_us,
           protected=(), limit=8):
    """Test a bounded set and retain the reasons needed to reproduce the choice."""
    log=[dict(action='default',reason='retained_option')]
    usable=[]
    for c in candidates[:limit-1]:
        score,changes=gain(c)
        if c.release_ns<=now+CHECK_RESERVE_NS:
            reason='already_released_or_commit_late'
        elif any(c.release_ns<b and a<c.end_ns for a,b in protected):
            reason='outside_reservation'
        elif used+reserved+c.extra_us>budget:
            reason='future_budget'
        elif score is None:
            reason='effect_or_peer_unknown'
        elif min(changes)<-peer_tolerance_cm:
            reason='peer_quality'
        elif score<=noise_cm and c.extra_us>=-device_noise_us:
            reason='gain_below_noise'
        else:
            reason='feasible'
            usable.append((c,score))
        log.append(dict(action=c.action,vehicle=c.vehicle,reason=reason,estimated_gain_cm=score,
                        conservative_changes_cm=changes,extra_us=c.extra_us,
                        modified_begin_ns=c.release_ns, modified_end_ns=c.end_ns))
    improvements=[(c,s) for c,s in usable if s>noise_cm]
    if improvements:
        ceiling=max(s for _,s in improvements)
        chosen=min((c for c,s in improvements if ceiling-s<=noise_cm),key=lambda c:c.extra_us)
    else:
        chosen=min((c for c,_ in usable),key=lambda c:c.extra_us,default=None)
    return dict(action=chosen.action if chosen else 'default',vehicle=chosen.vehicle if chosen else None,
                assessed=log, omitted=max(0,len(candidates)-limit+1))


def replay(path, case, evidence, cfg):
    raw=read(path)
    assert raw['clock_consistent'], path
    rows=raw['requests']
    # The nominal calendar was frozen before flight. Retain its schedule
    # fields only; the actual receipt, start, and finish are learned as events.
    jobs=[(r['release_ms']*MS,r['vehicle'],r['period_ms'],r['segment'],r['model']) for r in cfg['jobs']]
    events=controller_view(rows)
    clock_width=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
    server_origin=raw['server_origin_ns']
    seen={}
    receipts={}
    finished=set()
    used=0
    checks=[]
    entered=set()
    default_window=('formal_validated','exit_nominal','period')
    short=next(e for e in evidence if (e['source'],e['state'],e['action'])==default_window)
    assert short['short_screen_pass']
    for timestamp,kind,vehicle,packet in events:
        if kind==0:
            receipts[vehicle]=packet
            continue
        if kind==3:
            used+=packet['dpu_us']
            continue
        if kind==2:
            finished.add(packet['tag'])
            continue
        seen[vehicle]=(timestamp,packet)
        idx=VEHICLES.index(vehicle)
        here=[i for i,(a,b) in enumerate(case['bends'][idx]) if a*1e9<=timestamp<(b+.65)*1e9]
        if not here or (vehicle,here[0]) in entered:
            continue
        entered.add((vehicle,here[0]))
        future=[j for j in jobs if j[0]>timestamp]
        first=next((j for j in future if j[1]==vehicle),None)
        if not first:
            continue
        peer=next((j[1] for j in future if j[1]!=vehicle),None)
        participants=(vehicle,peer)
        unsupported=[]
        unbiased=[]
        for name in participants:
            if name not in seen or name not in receipts:
                unsupported.append(dict(vehicle=name, reason='matching_version_not_seen'))
                continue
            when,sample=seen[name]
            receipt=receipts[name]
            sample_upper=sample['sample_server_ns']-server_origin
            if (when<receipt['adoption_ns'] or sample['sample_adopted_id']!=receipt['tag'] or
                    sample_upper>timestamp or timestamp-sample_upper+clock_width>FRESHNESS_NS or
                    timestamp-receipt['adoption_ns']>WATCHDOG_NS):
                unsupported.append(dict(vehicle=name,reason='stale_or_unmatched',
                    state_known_ns=when,receipt_version=receipt['tag'],sample_version=sample['sample_adopted_id']))
                continue
            ref=reference(case['layouts'][VEHICLES.index(name)],timestamp*1e-9)
            unbiased.append((abs(sample['position'][1]-ref[1]),name))
        # Enumerate at most two changes per aircraft and one adjacent order.
        # Current full-route gate geometry and the peer effect lack measured
        # transfers. Keep those components missing in the candidate itself.
        candidates=[]
        for name in participants:
            upcoming=next((j for j in future if j[1]==name),None)
            if upcoming is None:
                continue
            begin,_,period,segment,model=upcoming
            candidates.extend((
                Candidate('period',name,MODEL_US[5],begin,begin+540*MS),
                Candidate('model',name,MODEL_US[11]-MODEL_US[5],begin,begin+16*MS),
            ))
            unsupported.append(dict(vehicle=name,period_ms=period,segment=segment,model=model,
                reason='no_matching_calibration_for_default_or_peer'))
        # The historic executor serializes state preparation and DPU work;
        # verify that two independently prepared jobs existed before ranking.
        # seen carries one state per vehicle, and finished includes jobs whose
        # device interval was already over before this decision.
        ready=[name for name,(when,s) in seen.items() if when<=timestamp and s['tag'] not in finished]
        if len(ready)>=2:
            unsupported.append(dict(vehicle=vehicle,reason='order_effect_unmeasured', ready=ready))
        else:
            unsupported.append(dict(vehicle=vehicle,reason='two_ready_jobs_not_observed',ready=ready))
        reserved=sum(MODEL_US[j[4]] for j in future)
        protected=[(t,t+16*MS) for t,v,*_ in future if v not in participants]
        args=dict(now=timestamp,used=used,reserved=reserved,budget=cfg['budget_us'],
                  noise_cm=1.3,peer_tolerance_cm=1.3,device_noise_us=100,protected=protected)
        bounded=choose(candidates,**args)
        exhaustive=choose(candidates,limit=len(candidates)+1,**args)
        nominal_reserved=sum(cfg['cost_us'] for j in future)
        prior_rule=choose(candidates,**dict(args,reserved=nominal_reserved))
        checks.append(dict(t_ns=timestamp,entry=here[0],trigger=vehicle,participants=participants,
            used_us=used,remaining_default_estimate_us=reserved,
            calibrated_cost_fits=used+reserved<=cfg['budget_us'],scenario_unknown=unsupported,
            default='default',max_error_target=max(unbiased,default=(None,None))[1],
            decision=bounded,enumerated=exhaustive, using_original_reserve=prior_rule))
    return dict(raw=str(path),checks=checks,events=len(events),late_receipts=sum(
        'receipt_ns' in r and r['receipt_ns']>r['cutoff_ns'] for r in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('evidence',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--runs',type=Path,nargs='+')
    args=p.parse_args()
    evidence=read(args.evidence)
    folder=args.results/'central_fullroute_20261202_002/heldout'
    runs=[]
    for group in args.runs or [folder]:
        for path in sorted(group.glob('pair_*_b/result.json')):
            cfg=read(path.parent/'config.json')
            if read(path).get('clock_consistent'):
                runs.append(replay(path,cfg['case'],evidence,cfg))
    checks=[c for r in runs for c in r['checks']]
    report=dict(runs=runs,opportunities=len(checks),late_receipts=sum(r['late_receipts'] for r in runs),
        uncovered=Counter(r['reason'] for c in checks for r in c['scenario_unknown']),
        choices=Counter(c['decision']['action'] for c in checks),
        choices_original_reserve=Counter(c['using_original_reserve']['action'] for c in checks),
        max_error_has_target=sum(c['max_error_target'] is not None for c in checks),
        bound_loss=sum(c['decision']['action']!=c['enumerated']['action'] for c in checks))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,report)
    print({k:v for k,v in report.items() if k!='runs'})


if __name__=='__main__':
    main()
