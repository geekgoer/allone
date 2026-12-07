"""Causal replay of bounded T/c/order proposals on a protected PS calendar."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from .fullroute_plan import SPEED, VEHICLES, reference, write_json
from .joint18_catalog import FLIGHTS, RESULTS, SCENE, SEGMENTS, phase
from .replay_fullroute_actions import controller_view
from .run_fullroute import read
from .run_single_period_contrast import digest

PRE, POST, FRESH, HOLD, RESERVE = 7000, 6000, 36000, 250000, 3000
STEP, SEARCH_LIMIT, IMPACT_LIMIT = 45000, 5, 12
SWITCH_RESERVE = 40  # pilot charge, exceeds measured 3–7 us comparison; unmeasured pairs remain shadow only
NOISE_CM, PEER_TOL_CM = 1.,1.30


@dataclass(frozen=True)
class Job:
    key: int
    vehicle: str
    release: int
    due: int
    model: int
    cost: int


@dataclass(frozen=True)
class Booking:
    job: Job
    start: int
    end: int


def book(job, start):
    return Booking(job,start,start+PRE+job.cost+POST)


class Calendar:
    def __init__(self, jobs):
        self.items={}
        cursor=0
        owners=defaultdict(list)
        for j in jobs:
            slot=book(j,max(cursor,j.release))
            self.items[j.key]=slot
            cursor=slot.end
            owners[j.vehicle].append(j.key)
        self.starts=[v.start for v in self.items.values()]
        self.keys=list(self.items)
        self.adjacent={}
        for keys in owners.values():
            for i,key in enumerate(keys):
                self.adjacent[key]=(keys[i-1] if i else None,keys[i+1] if i+1<len(keys) else None)
        self.releases=[self.items[k].job.release for k in self.keys]
        self.base_error=self.verify({},full=True)

    def verify(self, replacements, *, full=False, cap_due=None):
        ids=set(self.items if full else replacements)
        if not full:
            for key in replacements:
                ids.update(k for k in self.adjacent[key] if k is not None)
        absolute=cap_due or {}
        for k in sorted(ids):
            a=replacements.get(k,self.items[k])
            j=a.job
            if a.start<j.release or a.end>min(j.due,a.start+FRESH,absolute.get(k,j.due)):
                return ['deadline',k]
            prev,follow=self.adjacent[k]
            for left,right in ((prev,k),(k,follow)):
                if left is None or right is None:
                    continue
                b=replacements.get(left,self.items[left])
                c=replacements.get(right,self.items[right])
                if b.job.release>=c.job.release or b.end>c.start:
                    return ['same_vehicle_order',right]
                # Earliest possible use of b is its path start; conservatively protect the bridge.
                if c.end-b.start>HOLD:
                    return ['hold_bridge',right]
        if full:
            spans=sorted((replacements.get(k,a) for k,a in self.items.items()),key=lambda a:a.start)
            for a,b in zip(spans,spans[1:]):
                if a.end>b.start:
                    return ['resource_overlap',a.job.key,b.job.key]
        return None

    def propose(self, edits, first, at, latest, locked=()):
        impact=set(edits)
        while len(impact)<=IMPACT_LIMIT:
            if any(k in locked or self.items[k].job.release<=at+RESERVE for k in impact):
                return {},impact,['published_or_commit_window']
            pending=sorted((edits.get(k,self.items[k].job) for k in impact),key=lambda j:(j.release,j.key))
            if first:
                a,b=first
                i=next(i for i,j in enumerate(pending) if j.key==a)
                j=next(i for i,j in enumerate(pending) if j.key==b)
                if i>j:
                    pending.insert(j,pending.pop(i))
            patches={}
            collided=set()
            cursor=at+RESERVE
            for j in pending:
                if j.release<=at+RESERVE:
                    return {},impact,['new_release_before_commit',j.key]
                slot=book(j,max(cursor,j.release))
                patches[j.key]=slot
                cursor=slot.end
                i=max(0,bisect_right(self.starts,slot.start)-1)
                while i<len(self.keys) and self.starts[i]<slot.end:
                    k=self.keys[i]
                    if k not in impact and self.items[k].end>slot.start:
                        collided.add(k)
                    i+=1
            if not collided:
                return patches,impact,self.verify(patches,cap_due=latest)
            impact.update(collided)
        return {},impact,['propagation_limit']


def status_view(events, raw, at, name, layout, bends):
    sample=ack=sent=None
    for stamp,kind,vehicle,item in events:
        if stamp>at:
            break
        if vehicle!=name:
            continue
        if kind==0: ack=(stamp,item)
        elif kind==1: sample=(stamp,item)
        elif kind==4: sent=item['tag']
    if sample is None:
        return dict(valid=False,reason='sample_unavailable')
    t,row=sample
    progress=max(0.,row['position'][0]/SPEED)
    y=float(row['position'][1]-reference(layout,progress)[1])
    dy=float(row['velocity'][1]-reference(layout,progress,1)[1]*row['velocity'][0]/SPEED)
    lower=(row['sample_server_ns']-raw['server_origin_ns']-(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]))
    matched=bool(ack and row['sample_adopted_id']==ack[1]['tag']==sent)
    fresh=0<=at-lower<=FRESH*1000
    return dict(valid=matched and fresh,reason='matched' if matched and fresh else 'unmatched_or_stale',
                ready_us=t//1000,sample_lower_us=lower//1000,sample_tag=row['sample_adopted_id'],
                ps_known_tag=ack[1]['tag'] if ack else None,last_sent=sent,
                last_ack_return_us=ack[0]//1000 if ack else None,progress_s=progress,
                y_m=y,dy_mps=dy,phase=phase(progress,bends),outward=abs(y)>.01 and y*dy>0,
                position=row['position'],velocity=row['velocity'])


def proposed_actions(calendar, job, state, now, costs, group, future, layout, gate_times, dpu_min_cost):
    baseline=calendar.items[job.key]
    look=float(abs(state['y_m']+.12*state['dy_mps']))
    plane=next((g for g in gate_times if g>state['progress_s']),None)
    eta=(plane*SPEED-state['position'][0])/max(.25,state['velocity'][0]) if plane is not None else None
    gate_error=(float(abs(state['position'][1]+eta*state['velocity'][1]-reference(layout,plane)[1]))
                if eta is not None and eta<=.55 else None)
    risk=(state['outward'] and look>=.08) or (gate_error is not None and gate_error>.24)
    calm=state['phase']=='straight' and look<=.03 and not risk
    # Measured from the observation, not from the decision clock. This is a screen.
    useful=min(job.due,state['sample_lower_us']+round(1e6*(eta-.08))) if risk and gate_error is not None else job.due
    available=min(costs[m] for m in set(group)|{job.model})
    isolated=job.release+PRE+available+POST
    # Give every job the cheapest profiled model for this capacity screen.
    # This optimistic pool deliberately ignores whether peers can actually downgrade.
    jobs_due=0
    for k in future:
        future_job=calendar.items[k].job
        if future_job.release>useful:
            break
        jobs_due+=future_job.due<=useful
    bandwidth=jobs_due*dpu_min_cost
    reasons=[]
    if isolated>useful:
        reasons.append('release_too_late')
    if isolated<=useful<job.release+PRE+job.cost+POST:
        reasons.append('model_cost')
    if job.release+PRE+job.cost+POST<=useful<baseline.end:
        reasons.append('shared_path_wait')
    if bandwidth>max(0,useful-now):
        reasons.append('device_demand_overload')
    time_pressure=bool(reasons)
    if risk or calm:
        reasons.append('stage_model_proxy')
    actions=[('keep',{},None)]
    if risk or calm or time_pressure:
        urgent=risk or time_pressure
        shift=-STEP if urgent else max(0,min(STEP,useful-baseline.end))
        shifted=replace(job,release=job.release+shift)
        if shift:
            actions.append(('T',{job.key:shifted},None))
        if group:
            # Cheapest Pareto improvement in the current bin, or shortest model for time pressure.
            m=(min(set(group)|{job.model},key=costs.get) if time_pressure or calm else
               next((m for m in group if costs[m]>job.cost),job.model))
            if m!=job.model:
                alt=replace(job,model=m,cost=costs[m]+2*SWITCH_RESERVE)
                actions.append(('c',{job.key:alt},None))
                if shift:
                    actions.append(('T+c',{job.key:replace(alt,release=shifted.release)},None))
        peer=next((k for k in future if k!=job.key and calendar.items[k].job.vehicle!=job.vehicle
                   and abs(calendar.items[k].job.release-job.release)<PRE+POST),None)
        if peer is not None:
            actions.insert(min(len(actions),3),('sigma',{job.key:job,peer:calendar.items[peer].job},
                                               (job.key,peer) if urgent else (peer,job.key)))
    return actions[:SEARCH_LIMIT],reasons,useful,dict(lateral_preview_m=look,gate_offset_m=gate_error,gate_eta_s=eta,risk=risk)


def choose(candidates):
    eligible=[c for c in candidates if c['decision']=='ready_to_revalidate']
    if not eligible:
        return 'keep'
    gain=max(c['gain_cm'] for c in eligible)
    best=min((c for c in eligible if c['gain_cm']>=gain-NOISE_CM),key=lambda c:c['extra_us'])
    return best['action']


def quality_guard(effect, owners, extra):
    if effect is None or set(effect)!=set(owners):
        return 'physical_effect_unverified',None
    if any(min(e['gain_cm'],e['margin_cm'])<-PEER_TOL_CM for e in effect.values()):
        return 'peer_or_margin_loss',None
    gain=sum(e['gain_cm'] for e in effect.values())
    return ('ready_to_revalidate' if gain>NOISE_CM or (gain>=-NOISE_CM and extra<0) else 'gain_below_noise',gain)


def fullroute_replay(folder, scene, models, effects=None):
    raw=read(folder/'result.json')
    cfg=read(folder/'config.json')
    if not raw['clock_consistent']:
        return dict(path=str(folder),skipped='invalid_clock')
    events=controller_view(raw['requests'])
    costs={int(i):m['board_service_us']['max'] for i,m in models['models'].items()}
    api_costs={int(i):m['board_run_api_us']['max'] for i,m in models['models'].items()}
    dpu_min_cost=min(api_costs.values())
    jobs=[Job(i,r['vehicle'],r['release_ms']*1000,(r['release_ms']+cfg['deadline_ms'])*1000,
              r['model'],costs[r['model']]) for i,r in enumerate(cfg['jobs'])]
    calendar=Calendar(jobs)
    budget_tail=[0]
    for job in reversed(jobs):
        budget_tail.append(budget_tail[-1]+api_costs[job.model])
    if calendar.base_error:
        return dict(path=str(folder),skipped='baseline_not_certifiable',reason=calendar.base_error)
    attempts=[]
    triggered=set()
    below_trigger=0
    for index_in_trace,(stamp,kind,name,_) in enumerate(events):
        if kind!=1:
            continue
        prefix=events[:index_in_trace+1]
        at=stamp//1000
        index=VEHICLES.index(name)
        own=status_view(prefix,raw,stamp,name,cfg['layouts'][index],scene['bends'][index])
        progress=own.get('progress_s')
        if progress is None:
            continue
        stage=own['phase']
        start=bisect_right(calendar.releases,at+RESERVE)
        future=calendar.keys[start:]
        target=next((k for k in future if jobs[k].vehicle==name),None)
        if target is None:
            continue
        job=jobs[target]
        group=models['frontiers'][f'{stage}/{"outward" if own["outward"] else "other"}']['pareto']
        actions,reasons,due,risk=proposed_actions(calendar,job,own,at,costs,group,future,
                                                 cfg['layouts'][index],scene['gate_times'][index],dpu_min_cost)
        key=(name,stage,int(progress//3),risk['risk'])
        if len(actions)==1:
            below_trigger+=1
            continue
        if key in triggered:
            continue
        # An unmatched state must not consume the later matched observation.
        if own['valid']:
            triggered.add(key)
        elif (*key,'unmatched') in triggered:
            continue
        else:
            triggered.add((*key,'unmatched'))
        seen=bisect_right(calendar.releases,at)
        completed={(v,p['release_ms']) for _,k,v,p in prefix if k==3}
        used=sum(p['dpu_us'] for _,k,_,p in prefix if k==3)
        outstanding=sum(api_costs[j.model] for j in jobs[:seen] if (j.vehicle,j.release//1000) not in completed)
        remaining=budget_tail[len(jobs)-seen]
        # A historical task started but not returned is still occupying the executor.
        started_ids={p['tag'] for _,k,_,p in prefix if k==2}
        returned_ids={p['tag'] for _,k,_,p in prefix if k==3}
        busy=bool(started_ids-returned_ids)
        results=[]
        for label,edits,first in actions:
            started=perf_counter_ns()
            patches,impact,error=calendar.propose(edits,first,at,{target:due}) if edits else ({},set(),None)
            local_ns=perf_counter_ns()-started
            full_began=perf_counter_ns()
            full_error=calendar.verify(patches,full=True,cap_due={target:due}) if patches else None
            full_ns=perf_counter_ns()-full_began
            owners=sorted({jobs[k].vehicle for k in impact})
            snapshots={v:status_view(prefix,raw,stamp,v,cfg['layouts'][VEHICLES.index(v)],
                                     scene['bends'][VEHICLES.index(v)]) for v in owners}
            # Physical effect table has no entries for these cross-route candidate/phase pairs.
            effect=(effects or {}).get((label,name,stage,job.model,tuple(sorted(
                (jobs[k].vehicle,j.model,j.release-jobs[k].release) for k,j in edits.items()))))
            gain=None
            extra=sum(api_costs[j.model]-api_costs[jobs[k].model] for k,j in edits.items())
            path_extra=sum(j.cost-jobs[k].cost for k,j in edits.items())
            if label=='keep': verdict='keep'
            elif busy: verdict='running_path_unfinished'
            elif error: verdict=error[0]
            elif not all(s['valid'] for s in snapshots.values()): verdict='missing_matching_state'
            elif used+outstanding+remaining+extra>cfg['budget_us']: verdict='device_budget'
            else: verdict,gain=quality_guard(effect,owners,extra)
            if verdict=='ready_to_revalidate':
                commit=stamp+RESERVE*1000
                if any(not (fresh:=status_view(events,raw,commit,v,cfg['layouts'][VEHICLES.index(v)],
                    scene['bends'][VEHICLES.index(v)]))['valid'] or fresh['ps_known_tag']!=snapshots[v]['ps_known_tag']
                       for v in owners):
                    verdict='stale_at_commit'
            results.append(dict(action=label,decision=verdict,reason=error,planning_path_feasible=bool(patches) and error is None,
                local_full_equivalent=None if not patches else (error is None)==(full_error is None),full_reason=full_error,
                local_check_ns=local_ns,full_check_ns=full_ns,owners=owners,snapshots=snapshots,impact_keys=sorted(impact),
                extra_us=extra,path_extra_us=path_extra,gain_cm=gain,bookings={k:asdict(v) for k,v in patches.items()},
                physical_evidence=effect,
                total_device_budget_estimate_us=used+outstanding+remaining+extra))
        attempts.append(dict(at_us=at,target=name,stage=stage,risk=risk,target_snapshot=own,reason_hints=reasons,
                             deadline_us=due,budget_us=cfg['budget_us'],observed_used_us=used,committed_us=outstanding,
                             future_us=remaining,selected=choose(results),candidates=results))
    return dict(path=str(folder),opportunities=attempts,observations_without_trigger=below_trigger)


def verified_short_windows():
    directory=RESULTS/'central_partial_offload_20261201_003/drone2_crossed'
    tracks=[]
    for file in sorted(directory.glob('*_*.json')):
        src=read(file)
        d,=src['decisions']
        at=d['checked_ns']
        originals=[r for r in src['requests'] if r['original_release_ns'] in (378000000,433000000)]
        released=[r for r in src['requests'] if r['release_ns']<d['started_ns']]
        acknowledged={r['vehicle']:r for r in released if r.get('receipt_ns',at+1)<=at}
        matched=all(a['applied_id']==acknowledged[a['vehicle']]['tag'] for a in d['assessments'])
        target=max(d['assessments'],key=lambda a:a['forecast_offset_m'])['vehicle']
        live=next(r for r in originals if r['vehicle']==target)
        preview=next(a for a in d['assessments'] if a['vehicle']==target)
        risk=preview['forecast_offset_m']>.24
        forecast_miss=433+21>preview['preview_due_ns']/1e6
        # Re-evaluate the documented two-owner proposal before consulting its
        # observed installation/release result. Cell coordinates were frozen.
        original={'Drone1':dict(release=378,end=412),'Drone2':dict(release=433,end=467)}
        swap=target=='Drone2'
        proposed={target:dict(release=390 if swap else 362,end=416,model=11),
                  ('Drone1' if swap else 'Drone2'):dict(release=419 if swap else 433,end=467,model=5)}
        width=(src['clock_offset_ns'][1]-src['clock_offset_ns'][0])/1e6
        successor={'Drone1':558,'Drone2':613}
        guards={}
        for name,r in proposed.items():
            earliest_ack=acknowledged[name]['adoption_upper_ns']/1e6-width
            guards[name]=dict(prev_hold=r['release']+21<=earliest_ack+240,return_hold=successor[name]+15-r['release']<=240,
                              path=r['release']+21<=r['end'],before_release=at/1e6<min(r['release'],original[name]['release']))
        verdict=matched and risk and src['adaptive'] and all(all(r.values()) for r in guards.values())
        verdict=verdict and proposed[target]['release']+21<=preview['preview_due_ns']/1e6
        tracks.append(dict(source=str(file),at_ps_ms=at/1e6,target=target,matched=matched,risk=risk,
            preview_due_ps_ms=preview['preview_due_ns']/1e6,projected_offset_m=preview['forecast_offset_m'],
            default_path_past_preview=forecast_miss,affected=d['state_reads'],outside_owner='Drone3',
            past_and_next={v:dict(tag=r['tag'],receipt_ps_ms=r['receipt_ns']/1e6) for v,r in acknowledged.items()
                           if v in d['state_reads']},
            original=original,proposed=proposed,guards=guards,proposed_delta='T+c+sigma' if swap else 'T+c',
            replay_install=verdict,installed=d['installed'],decision=d['reason'],actual_order=d['actual_order'],
            executed_target=dict(model=live['model'],release_ps_ms=live['release_ns']/1e6,
                                 adoption_upper_ps_ms=live['adoption_upper_ns']/1e6,tag=live['tag'])))
    return tracks


def ready_order():
    rows=[]
    folder=RESULTS/'central_online_20261203_001/order_probe'
    for file in sorted(folder.glob('order_*_keep/result.json')):
        j=read(file); p=j['order_probe']
        tasks=[r for r in j['requests'] if r['release_ns']==p['release_ns']]
        t=p['decided_ns']
        job=[]
        for r in tasks:
            sample_lower=r['sample_server_ns']-j['server_origin_ns']-(j['clock_offset_ns'][1]-j['clock_offset_ns'][0])
            job.append((r['vehicle'],max(t,r['ready_ns'])//1000,min(r['release_ns']+55_000_000,sample_lower+36_000_000)//1000))
        options={}
        for order in (job,job[::-1]):
            cursor=t//1000
            ends={}
            for v,q,d in order:
                cursor=max(q,cursor)+140
                ends[v]=dict(device_done_us=cursor,adopt_upper_us=cursor+POST,due_us=d,feasible=cursor+POST<=d)
            options['>'.join(row[0] for row in order)]=ends
        swap=file.parent.with_name(file.parent.name.replace('_keep','_swap'))/'result.json'
        paired=read(swap)
        def adopted(doc):
            return {r['vehicle']:r.get('adoption_upper_ns') for r in doc['requests'] if r['release_ns']==p['release_ns']}
        assert all(r['ready_ns']<=t and r['sample_adopted_id']==r['previous_tag'] for r in tasks)
        width=j['clock_offset_ns'][1]-j['clock_offset_ns'][0]
        def interval(doc,vehicle):
            u=adopted(doc)[vehicle]
            return u-(doc['clock_offset_ns'][1]-doc['clock_offset_ns'][0]),u
        swap_lo,swap_hi=interval(paired,'Drone3')
        keep_lo,keep_hi=interval(j,'Drone3')
        rows.append(dict(original=str(file),paired=str(swap),at_ps_us=t//1000,ready=p['both_ready'],clock_width_ns=width,
                         drone3_observed_swap_minus_keep_ms=[(swap_lo-keep_hi)/1e6,(swap_hi-keep_lo)/1e6],
                         modeled=options,measured_adoption_upper_ns=dict(keep=adopted(j),swap=adopted(paired))))
    return rows


def segment_options(start, ready, urgent_due, donor_due, whole, first, rest, urgent, donor_model):
    if donor_model!=11:
        return {}
    # first/rest already include tensor transfer in the measured pilot.
    u_after=max(start+whole,ready)+urgent
    u_first=max(start,ready)+urgent
    u_split=max(start+first,ready)+urgent
    ends={'whole':(u_after,start+whole),'defer':(u_first,u_first+whole),
          'reserved_boundary':(u_split,u_split+rest)}
    return {k:dict(urgent_end_us=a,donor_end_us=b,feasible=a<=urgent_due and b<=donor_due)
            for k,(a,b) in ends.items()}


def run(output):
    catalog=read(output/'model_catalog.json')
    scene=read(SCENE)
    logs=[fullroute_replay(FLIGHTS/f'pair_{i:02}_b',scene,catalog) for i in range(4,7)]
    choices=[c for f in logs for a in f.get('opportunities',[]) for c in a['candidates']]
    ablations={}
    for allowed in ('T','c','sigma','joint'):
        rows=[a for a in choices if a['action']!='keep' and (allowed=='joint' or a['action']==allowed)]
        ablations[allowed]=dict(proposed=len(rows),timing_feasible=sum(r['planning_path_feasible'] for r in rows),
                                reasons=dict(Counter(r['decision'] for r in rows)))
    prior=verified_short_windows()
    order=ready_order()
    seg=read(SEGMENTS/'contention_four_policies_summary.json')
    profile=read(SEGMENTS/'timing_summary.json')
    segment_estimates={}
    for ready in (300,900):
        segment_estimates[ready]=segment_options(0,ready,ready+1650,3300,profile['whole_us']['p99'],
                            profile['prefix_us']['p99'],profile['suffix_us']['p99'],profile['whole_us']['p99'],11)
    assert all(r['replay_install']==r['installed'] for r in prior)
    sources=[SCENE,SEGMENTS/'timing_summary.json',SEGMENTS/'contention_four_policies.csv',
             SEGMENTS/'contention_four_policies_summary.json',
             *(Path(log['path'])/name for log in logs for name in ('result.json','config.json')),
             *(Path(r['source']) for r in prior),*(Path(r[k]) for r in order for k in ('original','paired'))]
    write_json(output/'joint_replay.json',dict(fullroute=logs,actual_short_windows=prior,ready_order=order,
        segment_board_contention=seg,segment_estimates=segment_estimates,offline_comparisons=ablations,
        source_sha256={str(p):digest(p) for p in sources},
        local_full_mismatches=sum(r['local_full_equivalent'] is False for r in choices),
        audited_proposals=sum(r['local_full_equivalent'] is not None for r in choices),
        host_full_verify_median_ns=median(r['full_check_ns'] for r in choices if r['local_full_equivalent'] is not None)
            if any(r['local_full_equivalent'] is not None for r in choices) else None,
        host_local_check_median_ns=median(r['local_check_ns'] for r in choices if r['action']!='keep') if len(choices)>0 and
        any(r['action']!='keep' for r in choices) else None))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    run(p.parse_args().output)
