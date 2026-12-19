"""Causal candidate filter and offline segment-opportunity qualification."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .fullroute_plan import write_json
from .gate_risk_audit import emit
from .model_segment_trials import DEFAULT, estimated_cut
from .run_fullroute import read


def affected_suffix(jobs, start_us, occupied_until):
    """Each item gives first visibility, measured/predicted service and device cutoff.

    This fixed-priority suffix applies only when the caller has already included
    any new arrival that could change the queue order. Equality misses a deadline.
    """
    t=max(start_us,occupied_until)
    margins={}
    for tag,ready,service,due in jobs:
        t=max(ready,t)+service
        margins[tag]=due-t
    return margins


def order_options(visible, long_due, short_due, whole, front, tail, short,
                  handoff=0, wait_cap=1200):
    """All units are PS microseconds, deadlines already deduct delivery once."""
    whole_short=max(visible,whole+handoff)+short
    continuous=front+tail
    options={'whole':(whole,whole_short),'split':(continuous,max(visible,continuous+handoff)+short)}
    if 0<=visible<=wait_cap:
        options['wait']=(visible+short+handoff+whole,visible+short)
    if 0<visible<=front:
        peer_end=front+handoff+short
        options['yield']=(peer_end+handoff+tail,peer_end)
    return {mode:dict(long_end=head,short_end=peer,long_slack=long_due-head,short_slack=short_due-peer,
                    feasible=head<long_due and peer<short_due) for mode,(head,peer) in options.items()}


def phase_crossing_probability(gain_us, clock_error_us, step_us=3000):
    """Uniform-phase sensitivity, used only without an observable next take point."""
    return max(0.,min(1.,(gain_us-clock_error_us)/step_us))


def check_observed_successors(o, start, occupied_until, costs):
    """Replay the four two-aircraft successors, using measured visibility offline."""
    jobs=[]
    for lane in o['later'].values():
        for j in lane:
            if (any(j.get(k) is None for k in ('visible_ns','cutoff_ns','sample_relative_ns'))
                    or j.get('model') not in costs):
                return None
            cutoff=min(j['cutoff_ns'],j['sample_relative_ns']+36_000_000)
            jobs.append((j['tag'],(j['visible_ns']-start)/1000,costs[j['model']],(cutoff-start)/1000-6000))
    # Ready-order is appropriate only for this recorded suffix. A live admission
    # check must also include all reservations and earlier-deadline arrivals.
    return affected_suffix(sorted(jobs,key=lambda j:(j[1],j[3],j[0])),0,occupied_until)


def qualify(o,profile,step_us=3000):
    """Classify a recorded option without equating device progress with adoption."""
    lead,peer=o['long_evidence'],o['short_evidence']
    if o['shift_us'] is None or not lead.get('cutoff_ns') or not peer.get('cutoff_ns'):
        return dict(eligible=False,reason='missing_timestamps')
    start=lead['dpu_start_ns']
    a,b=((j['cutoff_ns']-start)/1000-6000 for j in (lead,peer))
    spec=estimated_cut(o['cut'])
    release=o['shift_us']
    costs={m:profile['costs'][str(m)]['service_us']+80 for m in (19,22)}
    options=order_options(release,a,b,costs[22],spec['front_us'],spec['resumed_us'],costs[19],handoff=80)
    alternate=options.get('yield')
    if not(o['arrival']=='during_api' and alternate and alternate['feasible']):
        return dict(eligible=False,reason='no_verified_prefix_opportunity',options=options)
    best_refs=[v for k,v in options.items() if k in ('whole','wait') and v['feasible']]
    long_state=o['long_risk'] or {}; short_state=o['short_risk'] or {}
    short_urgent=short_state.get('inside') and short_state.get('outward') and (
        abs(short_state.get('projected_ey_m',0))>=abs(long_state.get('projected_ey_m',0))+.03)
    earlier=min([v['short_end'] for v in best_refs],default=float('inf'))-alternate['short_end']
    peer_saving=options['whole']['short_end']-alternate['short_end']
    suffix=all(h['on_time'] for lane in o['later'].values() for h in lane)
    replay=check_observed_successors(o,start,max(alternate['long_end'],alternate['short_end']),costs)
    suffix_fits=bool(replay and min(replay.values())>0)
    # Observed ACK lag is a conservative sensitivity input, not a clock-offset estimate.
    adopted=peer.get('adopted_relative_ns'); receipt=peer.get('receipt_ns')
    clock=max(0.,(receipt-adopted)/1000) if adopted is not None and receipt is not None else 3000.
    measurable=bool(lead.get('adopted_route_frame') is not None and peer.get('adopted_route_frame') is not None)
    return dict(eligible=bool(short_urgent and suffix and suffix_fits and (not best_refs or earlier>=step_us and measurable)),
        reason='evaluated',short_urgent=bool(short_urgent),both_later_observed_on_time=suffix,
        two_each_successor_replay_slack_us=replay,
        physical_frames_available=measurable,device_gain_vs_whole_us=peer_saving,
        device_gain_vs_best_whole_us=earlier if best_refs else None,old_guard_can_rescue=not best_refs,
        uniform_step_share=phase_crossing_probability(peer_saving,0,step_us),
        with_ack_jitter_as_sensitivity=phase_crossing_probability(peer_saving,clock,step_us),options=options)


def run(out,d=None):
    d=d or out/'analysis'
    trace=read(d/'segment-development_opportunities.json')
    profile=read(out/'runtime/seven_profile.json')
    rows=[dict(id=r['id'],block=r['block'],gap_ms=r['gap_ms'],phase_ms=r['phase_ms'],cut=r['cut'],
               long_id=r['long_id'],short_id=r['short_id'],arrival=r['arrival'],opposite_trend=r['opposite_trend'],
               actual_yield=r['actual_yield'],**qualify(r,profile)) for r in trace]
    emit(d/'segment_development_gate.csv',rows)
    groups=defaultdict(list)
    for r in rows:
        if r['eligible']:groups[r['block']].append(r)
    if len(groups)>=2:
        empirical=[(v[0]['gap_ms'],v[0]['phase_ms'],v[0]['cut']) for v in groups.values()]
        choices=(empirical+[(400,4,4)])[:3]
    else:
        choices=[]
    phase=defaultdict(list)
    for r in trace:
        if r['shift_us'] is not None:
            phase[r['phase_ms']].append(r['shift_us']-1000*r['phase_ms'])
    all_deltas=[x for values in phase.values() for x in values]
    rows0=[]
    if all_deltas:
        for x in range(-2,8):
            dt=np.asarray(all_deltas)+1000*x
            for cut in (4,5):
                front=estimated_cut(cut)['front_us']
                rows0.append(dict(phase_ms=x,cut=cut,traces=len(dt),already=int((dt<=0).sum()),
                                  during_before_estimated_front=int(((dt>0)&(dt<=front)).sum()),after=int((dt>front).sum())))
    emit(d/'development_phase_shadow.csv',rows0)
    write_json(d/'segment_selection.json',dict(qualified=bool(choices),eligible_blocks=list(groups),
        choices=choices,denominator=len(trace),classes=dict(Counter(r['arrival'] for r in trace)),
        real_yields=sum(r['actual_yield'] for r in trace),opposite=sum(r['opposite_trend'] for r in trace)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path,nargs='?',default=DEFAULT)
    run(p.parse_args().out)
