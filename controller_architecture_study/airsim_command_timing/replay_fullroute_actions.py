"""Replay decisions on PS knowledge timestamps, independent of future flight outcomes."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import exit_period
from .exit_period import VEHICLES
from .fullroute_plan import reference, write_json
from .run_fullroute import read


MS = 1_000_000
CHECK_RESERVE_NS = 3*MS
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
            events.append((row['dpu_done_ns'],3,name,dict(tag=row['tag'], dpu_us=row.get('dpu_run_us',0),
                release_ms=row.get('release_ms'))))
        if 'command_send_ns' in row:
            events.append((row['command_send_ns'],4,name,dict(tag=row['tag'])))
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
    jobs=cfg['jobs']
    events=controller_view(rows)
    clock_width=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
    server_origin=raw['server_origin_ns']
    target_ready={name:[t for t,kind,v,_ in events if kind==1 and v==name] for name in VEHICLES}
    mode_costs={'nominal':{5:cfg['cost_us']},'empirical':{5:MODEL_US[5]}}
    checks=[]
    opportunities=[]
    for plane,name in enumerate(VEHICLES):
        own=[r for r in jobs if r['vehicle']==name]
        for bend,(begin,end) in enumerate(case['bends'][plane]):
            first=next((t for t in target_ready[name] if begin*1e9<=t<end*1e9),None)
            if first is not None:
                upcoming=next((r for r in own if r['release_ms']*MS>first),None)
                if upcoming:
                    opportunities.append((first,name,bend,'entry',upcoming['release_ms']))
            anchor=next((r['release_ms'] for r in own if r['release_ms']>=end*1000
                         and r['period_ms']==180),None)
            if anchor is not None:
                opportunities.append(((anchor+30)*MS,name,bend,'recovery',anchor))

    def state_at(now):
        known,adoptions,inflight={}, {}, {}
        completed=set()
        used=0
        for t,kind,name,p in events:
            if t>now:
                break
            if kind==0:
                adoptions[name]=p
            elif kind==1:
                known[name]=(t,p)
            elif kind==3:
                completed.add((name,p['release_ms']))
                used+=p['dpu_us']
            elif kind==4:
                inflight[name]=p['tag']
        snapshots={}
        versions={}
        for name in VEHICLES:
            ack=adoptions.get(name)
            versions[name]=max(ack['tag'] if ack else 0,inflight.get(name,0))
            if ack is None or name not in known:
                snapshots[name]=None
                continue
            receipt,sample=known[name]
            upper=sample['sample_server_ns']-server_origin
            ref_time=upper/1e9
            y=float(sample['position'][1]-reference(case['layouts'][VEHICLES.index(name)],ref_time)[1])
            vy=float(sample['velocity'][1]-reference(case['layouts'][VEHICLES.index(name)],ref_time,1)[1])
            snapshots[name]=dict(known_ms=receipt/MS,sample_ms=(upper-clock_width)/MS,
                sample_upper_ms=upper/MS,version=sample['sample_adopted_id'],known_version=versions[name],
                adopt_ms=ack['adoption_ns']/MS,adopt_lower_ms=(ack['adoption_ns']-clock_width)/MS,
                y_m=y,vy_mps=vy,diverging=y*vy>0)
        return snapshots,versions,completed,used

    for t,name,bend,phase,anchor in sorted(opportunities):
        peer_names=[v for v in VEHICLES if v!=name]
        _,calendar=exit_period.comparison(jobs,name,anchor)
        def assess(timestamp):
            state,_,completed,used=state_at(timestamp)
            submit=timestamp+CHECK_RESERVE_NS
            _,versions,done_submit,used_submit=state_at(submit)
            return {mode:exit_period.select(now=timestamp/MS,anchor=anchor,target=name,
                target_obs=state[name],peers=[state[v] for v in peer_names],evidence=evidence,calendar=calendar,
                ledger=exit_period.cost_account(jobs,timestamp/MS,completed,used,cost),budget=cfg['budget_us'],
                ledger_after=exit_period.cost_account(jobs,submit/MS,done_submit,used_submit,cost),
                version_after=[versions[v] for v in (name,*peer_names)],submit=submit/MS,
                extra_us=cost[5],phase=phase) for mode,cost in mode_costs.items()}

        first=assess(t)
        retry=None
        # Retry once on the next packet for any participant, strictly before the changed release.
        if phase=='recovery' and calendar['reason']=='calendar_fits' and not all(first['nominal']['state_valid']):
            stop=(anchor+135)*MS-CHECK_RESERVE_NS
            for arrived,kind,_,_ in events:
                if arrived>=stop:
                    break
                if arrived>t and kind==1 and all(assess(arrived)['nominal']['state_valid']):
                    retry=assess(arrived)
                    break
        checks.append(dict(t_ns=t,bend=bend,vehicle=name,phase=phase,anchor_ms=anchor,
                           peers=peer_names,attempts=[first] if retry is None else [first,retry]))
    return dict(raw=str(path),checks=checks,events=len(events),late_receipts=sum(
        'receipt_ns' in r and r['receipt_ns']>r['cutoff_ns'] for r in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('evidence',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--runs',type=Path,nargs='+')
    args=p.parse_args()
    evidence=exit_period.evidence_rows(read(args.evidence))
    folder=args.results/'central_fullroute_20261202_002/heldout'
    runs=[]
    for group in args.runs or [folder]:
        for path in sorted(group.glob('pair_*_b/result.json')):
            cfg=read(path.parent/'config.json')
            if read(path).get('clock_consistent'):
                runs.append(replay(path,cfg['case'],evidence,cfg))
    checks=[c for r in runs for c in r['checks']]
    phases={}
    for phase in ('entry','recovery'):
        group=[c for c in checks if c['phase']==phase]
        phases[phase]={}
        for mode in ('nominal','empirical'):
            final=[c['attempts'][-1][mode] for c in group]
            phases[phase][mode]=dict(opportunities=len(final),
                matched=sum(r['evidence_matches'] for r in final),
                reserved=sum(r['calendar']['reason']=='calendar_fits' for r in final),
                valid_state=sum(all(r['state_valid']) for r in final),
                default_over_budget=sum(r['default_over_budget'] for r in final),
                retries=sum(len(c['attempts'])>1 for c in group),
                selected=sum(r['selected'] for r in final),
                reasons=Counter(r['reason'] for r in final),
                calendar_reasons=Counter(r['calendar']['reason'] for r in final))
    report=dict(runs=runs,opportunities=len(checks),late_receipts=sum(r['late_receipts'] for r in runs),
                by_phase=phases)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,report)
    print({k:v for k,v in report.items() if k!='runs'})


if __name__=='__main__':
    main()
