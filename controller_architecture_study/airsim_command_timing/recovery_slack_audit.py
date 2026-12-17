"""Reconstruct control continuity and scheduler choices from board and flight logs."""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .block_reallocation_audit import distribution
from .capacity_study import api_intervals
from .fullroute_plan import write_json
from .gate_risk import gate_frame
from .gate_risk_audit import emit
from .run_fullroute import read
from .fleet24 import check_calendar
from .speed_ac_audit import initial, paired
from .gust45 import compared_wind
from .route_gust_audit import wind_evidence

HOLD_US=250_000
DELIVERY_US=5_000  # Resource pipeline with ready_policy=edf.
SERVICE_US=2129


def role(case, job):
    i=case['vehicles'].index(job['vehicle'])
    release=job['release_ms']
    if job['period_ms']!=90 or (release-case['initial_phase_ms'][i])%180==0:
        return 'base',[]
    serving=[i+1 for i,t in enumerate(case['gate_times'][i])
             if round(t*1000)-720<=release<round(t*1000)]
    return ('extra' if serving==[3] else 'protected'),serving


def adopted(folder, origin):
    return {v:sorted(((e['adopted_ns']-origin)/1000,e['id'])
                     for e in audit['events'] if e.get('accepted') and e.get('adopted_ns'))
            for v,audit in read(folder/'adoption_audit.json').items()}


def route_timeline(case, v, lane, origin, contact):
    center,normal,*_=gate_frame(case,case['vehicles'].index(v),3)
    samples=[(q['host_ns'],q['sim_ns'],float((np.asarray(q['position'])-center) @ normal))
             for q in lane if q['host_ns']>=origin]
    events={}
    for a,b in zip(samples,samples[1:]):
        if a[2]<=0<b[2] or a[2]>0>=b[2]:
            name='forward' if b[2]>0 else 'return'
            if name=='return' and 'forward' not in events:
                continue
            if name not in events and 0<b[0]-a[0]<=100_000_000:
                events[name]=(float((a[0]-origin+(b[0]-a[0])*(-a[2])/(b[2]-a[2]))/1000),
                              (b[0]-a[0])/1000)
    if contact:
        k=bisect_left(samples,contact['sim_ns'],key=lambda x:x[1])
        if 0<k<len(samples):
            a,b=samples[k-1:k+1]
            if 0<b[1]-a[1]<=100_000_000:
                f=(contact['sim_ns']-a[1])/(b[1]-a[1])
                events['contact']=((a[0]-origin+f*(b[0]-a[0]))/1000,(b[0]-a[0])/1000)
                events['contact_distance_m']=a[2]+f*(b[2]-a[2])
        span=[x for x in samples if x[1]<=contact['sim_ns']]
    else:
        span=samples
    if span:
        peak=max(span,key=lambda q:q[2])
        events['max_forward_m']=peak[2]
        events['max_forward_us']=(peak[0]-origin)/1000
        if 'contact_distance_m' in events:
            events['return_toward_gate_m']=peak[2]-events['contact_distance_m']
    return events


def segments(case,folder,raw,jobs,tally):
    origin=raw['server_origin_ns']
    receipt=adopted(folder,origin)
    contacts=read(folder/'contact.json')['events']
    by_owner=defaultdict(list)
    for j in jobs:
        if j['status'] not in ('unused_opportunity','recovery_transferred'):
            by_owner[j['vehicle']].append(j)
    rows=[]
    gaps=[]
    tracks=None
    for v,lane in by_owner.items():
        seen=receipt[v]
        if seen:
            for (a,i),(b,k) in zip(seen,seen[1:]):
                if b-a>HOLD_US and b<case['route_finish_ms']*1000:
                    gaps.append(dict(run=folder.name,vehicle=v,type='adopted_late_gap',last_tag=i,next_tag=k,gap_us=b-a))
            a,i=seen[-1]
            remaining=case['route_finish_ms']*1000-a
            if remaining>HOLD_US:
                gaps.append(dict(run=folder.name,vehicle=v,type='no_following_adoption',last_tag=i,gap_us=remaining))
        else:
            gaps.append(dict(run=folder.name,vehicle=v,type='no_first_adoption'))
        lane_debug=[(j['tag'],j.get('recovery_sample')) for j in lane if j.get('recovery_sample')]
        for i,j in enumerate(lane):
            if j['status'] not in ('adopted','recovery_withdrawn'):
                # Start one incident per failed stretch of this aircraft.
                if i and lane[i-1]['status'] not in ('adopted','recovery_withdrawn'):
                    continue
                nxt=lane[i+1] if i+1<len(lane) else {}
                foundation=next((b for b in lane[i+1:] if b['kind']!='extra'),{})
                actual=next(((t,tag) for t,tag in seen if tag>j['tag']),None)
                applicable=[(t,tag) for t,tag in seen if tag<j['tag']]
                before,previous=applicable[-1] if applicable else (None,None)
                failure=next((x for x in contacts if x['vehicle']==v and x['object_name'].startswith('FullRoute_')),None)
                if failure:
                    if tracks is None:
                        tracks=read(folder/'tracks.json')
                    plane=route_timeline(case,v,tracks[v],origin,failure)
                else:
                    plane={}
                def remain(task):
                    return before+HOLD_US-task['release_ms']*1000 if before is not None and task else None
                statuses=Counter()
                for later in lane[i+1:]:
                    if actual and later['tag']>=actual[1]:
                        break
                    statuses[later['status']]+=1
                rows.append(dict(run=folder.name,vehicle=v,tag=j['tag'],status=j['status'],
                    kind=j['kind'],gates=j['serving'],release_us=j['release_ms']*1000,
                    dispatch_us=j.get('dispatch_ns',0)/1000 if 'dispatch_ns' in j else None,
                    dispatch_wait_us=(j['dispatch_ns']-j['ready_ns'])/1000 if 'dispatch_ns' in j else None,
                    last_tag=previous,last_adopt_us=before,
                    next_enabled=nxt.get('tag'),next_enabled_release_us=nxt.get('release_ms',0)*1000 if nxt else None,
                    next_mandatory=foundation.get('tag'),next_mandatory_release_us=foundation.get('release_ms',0)*1000 if foundation else None,
                    next_enabled_gap_us=remain(nxt),next_mandatory_gap_us=remain(foundation),
                    next_adopt_us=actual[0] if actual else None,next_adopt_tag=actual[1] if actual else None,
                    chain_gap_us=actual[0]-before if actual and before is not None else None,
                    later_statuses=dict(statuses),named_contact=failure['object_name'] if failure else None,
                    trajectory=plane,diagnostic_reads=lane_debug))
    tally.update(x['status'] for x in jobs)
    return rows,gaps,receipt


def ready_choices(jobs, receipt, origin_lower, origins, timing, service, episodes):
    converted=[]
    failed={r['tag']:r for r in episodes if r['status']=='late_before_dpu'}
    starts=sorted((x for x in jobs if 'dpu_start_ns' in x),key=lambda j:j['dpu_start_ns'])
    timings=[j['dpu_start_ns']/1000 for j in starts]
    for j in jobs:
        if 'dispatch_ns' not in j:
            continue
        snap=j.get('dispatch_snapshot')
        if not snap:
            continue
        at=(snap['time_ps_ns']-origins)/1000
        available=[]
        for item in snap['jobs']:
            x=jobs[item['tag']-1]
            if x.get('visible_ns',1e20)/1000<=at:
                available.append((x,(item['cutoff_ps_ns']-origins)/1000))
        if not available:
            continue
        ordered=sorted(available,key=lambda v:(v[0]['tag']))
        edf=sorted(available,key=lambda v:(v[1],v[0]['ready_ns'],v[0]['tag']))
        tally=timing
        tally['visible_dispatches']+=1
        tally['original_diff_from_edf']+=edf[0][0]['tag']!=j['tag']
        if len(ordered)<2:
            continue
        a,b=ordered[:2]
        def recovery(x):
            q=x[0]
            held=next((v for v,i in reversed(receipt[q['vehicle']]) if i==q.get('sample_adopted_id')),None)
            return held+origin_lower+HOLD_US-q['next_mandatory_ms']*1000-55000 if (
                held is not None and q.get('next_mandatory_ms') is not None) else None
        def rank(x,mode):
            q=x[0]
            if mode=='B2':
                return q['kind']=='extra',x[1],q['tag']
            s=recovery(x)
            return s if s is not None else float('-inf'),x[1],q['tag']
        def fits(x,n):
            return at+n*service+DELIVERY_US<x[1]
        if fits(a,1) and fits(b,2):
            decision='fits_original'
        elif fits(b,1) and fits(a,2):
            decision='both_by_swap'
        elif fits(a,1) or fits(b,1):
            decision='at_most_one'
        else:
            decision='neither_now'
        p2,c6=(min((a,b),key=lambda x:rank(x,k))[0]['tag'] for k in ('B2','C6'))
        tally[decision]+=1
        tally['role_slack_rank_differ']+=p2!=c6
        if decision=='at_most_one':
            tally['cannot_both_rank_differ']+=p2!=c6
        if j['tag'] in failed:
            r=failed.get(j['tag'])
            number=bisect_left(timings,at)
            tail=starts[max(0,number-100):number]
            window=[x for x in tail if x['dpu_done_ns']/1000>at-180000]
            def overlap(s,e):
                return max(0,min(at,e/1000)-max(at-180000,s/1000))
            api=sum(overlap(a,b) for x in window for a,b in api_intervals(x))
            executor=sum(overlap(x['dpu_start_ns'],x['dpu_done_ns']) for x in window)
            ready_handoff=0.
            waiting_input=0.
            for done,following in zip(tail,tail[1:]):
                a0=done['dpu_done_ns']
                ready=max(a0,following.get('visible_ns',following['dpu_start_ns']))
                ready_handoff+=overlap(ready,following['dpu_start_ns'])
                waiting_input+=overlap(a0,ready)
            if r:
                r.update(snapshot_us=at,visible_count=len(available),historical_first=j['tag'],
                         edf_first=edf[0][0]['tag'],base_rank_first=p2,slack_rank_first=c6,
                         pair_first=a[0]['tag'],pair_second=b[0]['tag'],
                         pair_first_role=a[0]['kind'],pair_second_role=b[0]['kind'],
                         pair_first_future_slack_us=recovery(a),pair_second_future_slack_us=recovery(b),
                         pair_demand_result=decision,device_api_last180_us=api,
                         device_outer_last180_us=executor-api,device_nonrunning_last180_us=180000-executor,
                         device_handoff_ready_last180_us=ready_handoff,
                         following_input_not_visible_last180_us=waiting_input,
                         preceding_device=[{k:x.get(k) for k in ('tag','vehicle','release_ms','ready_ns',
                             'dpu_start_ns','dpu_done_ns','dpu_api_start_ns','dpu_api_end_ns','command_send_ns',
                             'adopt_server_ns')} for x in tail])
                if tail:
                    last=tail[-1]
                    r['previous_device']=dict(tag=last['tag'],vehicle=last['vehicle'],role=last['kind'],
                        serves=last['serving'],start_us=last['dpu_start_ns']/1000,
                        api_us=last['dpu_run_us'],end_us=last['dpu_done_ns']/1000)
                    earlier=last.get('dispatch_snapshot',{}).get('jobs',[])
                    earlier_seen=next((item for item in earlier if item['tag']==j['tag']),None)
                    if earlier_seen:
                        prior_at=(last['dispatch_snapshot']['time_ps_ns']-origins)/1000
                        own,other=(jobs[k-1]['cutoff_ns']/1000 for k in (j['tag'],last['tag']))
                        r['prior_visible_swap']={
                            'at_us':prior_at,'head':last['tag'],'alternate':j['tag'],
                            'before_slack_us':own-prior_at-2*service-DELIVERY_US,
                            'after_slack_us':own-prior_at-service-DELIVERY_US,
                            'peer_slack_us':other-prior_at-2*service-DELIVERY_US}
        if j['tag'] in failed or (decision!='fits_original' and p2!=c6):
            converted.append(dict(tag=j['tag'],at_us=at,head=a[0]['tag'],adjacent=b[0]['tag'],
                                  edf=edf[0][0]['tag'],b2=p2,c6=c6,verdict=decision))
    return converted


def audit(source,out):
    from .frozen_schedule import open_schedule
    out.mkdir(parents=True,exist_ok=True)
    freezes=(source/'formal',source/'preflight') if not (source/'gate3_freeze.json').exists() else (source,)
    all_failures=[]; all_gaps=[]; all_choices=[]; all_runs=[]; all_steps=[]; all_withdrawals=[]; all_swaps=[]
    comparison={}
    tally=defaultdict(Counter); dispatch=defaultdict(Counter)
    seven=False
    methods=set()
    for stage in freezes:
        frozen,plans=open_schedule(stage/'gate3_freeze.json')
        seven=seven or any(k in frozen for k in ('seven_trials_sha256','base19_trials_sha256','base19_segment'))
        for plan in plans:
            methods.add(plan['arm'])
            folder=stage/plan['id']
            rec=folder/'result.json'
            measure=read(folder/'measurement.json') if (folder/'measurement.json').exists() else {}
            single=dict(stage=stage.name,id=plan['id'],arm=plan['arm'],block=plan['block'],
                        condition=plan['condition'],**{k:measure.get(k) for k in
                          ('finished','contact','timing','min_cm','bend_cm','dpu_us','planned','on_time','wait95_ms')})
            if seven:
                single['aircraft']=len(plan['case']['vehicles'])
                case=plan['case']
                single['planned_bends']=sum(map(len,case.get('score_spans_m') or case['bends']))
            all_runs.append(single)
            comparison.setdefault((stage.name,plan['block'],plan['condition']),{})[plan['arm']]=(folder,single,measure)
            if not rec.exists() or not (folder/'adoption_audit.json').exists():
                single['unknown']=True
                continue
            raw=read(rec); jobs=raw['requests']; case=plan['case']
            next_base={}
            for j in reversed(jobs):
                v=j['vehicle']
                if 'base19_trials_sha256' in frozen:
                    declared=plan['jobs'][j['tag']-1]
                    kind,serving=declared['recovery_role'],declared.get('serving_gates',[])
                else:
                    kind,serving=role(case,j)
                j.update(kind=kind,serving=serving,next_mandatory_ms=next_base.get(v))
                if kind!='extra' and j['status']!='unused_opportunity':
                    next_base[v]=j['release_ms']
            fail,gaps,receipts=segments(case,folder,raw,jobs,tally[stage.name])
            identities={tag:(v,t) for v,lane in receipts.items() for t,tag in lane}
            single.update(unknown=not all(receipts.values()),clock_consistent=raw.get('clock_consistent'),
                          continuity_gaps=len(gaps),
                          failure_incidents=len(fail),withdrawals=0,reordered=0)
            for j in jobs:
                if j['status']=='recovery_withdrawn':
                    single['withdrawals']+=1
                    mark=j['recovery_admission']
                    next_job=next(x for x in jobs if x['vehicle']==j['vehicle'] and
                                  x['release_ms']==mark['successor_ms'])
                    next_event=identities.get(next_job['tag'])
                    if j['kind']!='extra' or next_job['kind']=='extra' or mark['checked']<=0 or not (
                        mark['at_ns']<j['release_ns'] and mark['slack_us']>0):
                        raise ValueError('recorded withdrawal breaks the frozen contract')
                    all_withdrawals.append(dict(run=folder.name,arm=plan['arm'],tag=j['tag'],vehicle=j['vehicle'],
                        release_ms=j['release_ms'],role=j['kind'],fixture=mark['fixture'],old_version=mark['version'],
                        decision_us=mark['duration_us'],next_base=next_job['tag'],scanned=mark['checked'],
                        next_adopt_us=next_event[1] if next_event else None,
                        slack_us=mark['slack_us'],actual_hold_left_us=mark['held_early_ns']/1000+250000-next_event[1]
                        if next_event else None,calendar_from=mark['from'],calendar_begin_us=mark['begin_us']))
            for j in jobs:
                snap=j.get('dispatch_snapshot',{}).get('jobs',[])
                if not snap:continue
                prior=min((x['tag'] for x in snap),default=j['tag'])
                if prior<j['tag']:
                    single['reordered']+=1
                    alte=identities.get(j['tag'])
                    old=identities.get(prior)
                    all_swaps.append(dict(run=folder.name,arm=plan['arm'],tag=j['tag'],vehicle=j['vehicle'],prior=prior,
                        dispatch_us=j['dispatch_ns']/1000,prior_vehicle=jobs[prior-1]['vehicle'],
                        alternate_adopt_us=alte[1] if alte else None,prior_adopt_us=old[1] if old else None))
            if single['withdrawals'] or any('transfer_from' in j or 'time_joint_model' in j for j in jobs):
                # Independent calendar for the final effective table with the same service reservation.
                p=read(stage/'profile/profile.json')
                reserve=case.get('recovery',{}).get('reserve_service_us')
                if reserve:
                    p['costs']['16']['service_us']=reserve-80
                effective=[dict(x,model=j['model'],optional=(x.get('optional') and 'transfer_from' not in j
                                and 'time_joint_model' not in j) or
                                j['status'] in ('recovery_withdrawn','recovery_transferred'))
                           for x,j in zip(plan['jobs'],jobs)]
                oracle=check_calendar(effective,p,read(folder/'config.json')['budget_us'])
                if not oracle['feasible']:
                    if not case.get('recovery',{}).get('time_joint'):
                        raise ValueError('effective table failed independent reservation check')
                    # Starting the edited calendar again from time zero loses the
                    # confirmed, already-executed prefix used by mixed-mode edits.
                    single['whole_route_hypothetical_failure']=dict(reason=oracle['reason'],
                        first=oracle['first_failed'],hold_tag=oracle['hold_tag'])
            all_gaps.extend(dict(stage=stage.name,**x) for x in gaps)
            complete=sorted((j for j in jobs if 'dpu_start_ns' in j),key=lambda x:x['dpu_start_ns'])
            intervals=sorted((a/1000,b/1000) for x in complete for a,b in api_intervals(x))
            api_starts=[x[0] for x in intervals]
            max180=max((sum(min(t+180000,b)-a for a,b in intervals[i:bisect_right(api_starts,t+180000)])
                        for i,t in enumerate(api_starts)),default=0.)
            offered=(sum(not j.get('optional') for j in plan['jobs']) if case.get('isolated_trial')
                     else sum(j['status']!='unused_opportunity' for j in jobs))
            single.update(offered=offered,
                mandatory=sum(j['kind']!='extra' and j['status']!='unused_opportunity' for j in jobs),
                mandatory_on_time=sum(j['kind']!='extra' and j['status']=='adopted' for j in jobs),
                request_status=Counter(j['status'] for j in jobs),
                peak_api_180_pct=max180/1800,
                queue=distribution([(x['dpu_start_ns']-x['ready_ns'])/1e6 for x in complete]),
                adoption=distribution([(x['cutoff_ns']-x['adoption_upper_ns'])/1e6 for x in complete
                                       if 'adoption_upper_ns' in x]),
                decision_us=distribution([j['dispatch_choice_ns']/1000 for j in jobs if 'dispatch_choice_ns' in j]),
                admission_us=distribution([j['recovery_admission']['duration_us'] for j in jobs
                                           if 'recovery_admission' in j]),
                shared_decisions=Counter(j['recovery_choice']['status'] for j in jobs if 'recovery_choice' in j),
                recovery_rank_disagreements=sum(j.get('recovery_choice',{}).get('base_rank_peer')!=
                    j.get('recovery_choice',{}).get('slack_rank_peer') for j in jobs),
                expiry_input_reasons={k:sum(j.get('recovery_sample',{}).get(k,0) for j in jobs)
                                      for k in ('empty','timeout','other_version','matching')},
                max_inter_adoption_ms=max(((b[0]-a[0])/1000 for q in receipts.values() for a,b in zip(q,q[1:])),default=0.))
            if (len(case['vehicles'])==45 or seven) and stage.name!='preflight' and source==stage:
                winds=read(folder/'wind.json')
                tracks=read(folder/'tracks.json')
                single['wind']=(wind_evidence(winds,dict(Drone2=tracks.get('Drone2',[])),winds['origin_ns'],plan,30)
                                if winds.get('origin_ns') else dict(valid=False))
                single['origin_state']=initial(folder)
                single['bottom5_cm']=float(np.mean(sorted(x['cm'] for x in measure.get('gate_points',[])
                                  if x['gate']==3)[:5])) if measure.get('finished') else None
            continuous=[]
            for a,b in zip(complete,complete[1:]):
                if b.get('visible_ns',b['dpu_start_ns']+1)<=a['dpu_done_ns']:
                    continuous.append((b['dpu_start_ns']-a['dpu_start_ns'])/1000)
                else:
                    continuous.append(None)
            run_steps=[sum(continuous[i:i+20])/20 for i in range(len(continuous)-19)
                       if all(v is not None for v in continuous[i:i+20])]
            all_steps.extend(dict(stage=stage.name,run=folder.name,service_us=v) for v in run_steps)
            single['busy_20_us']=distribution(run_steps)
            anchor=next((j for j in jobs if j.get('dispatch_snapshot')),None)
            if anchor:
                first=anchor['dispatch_snapshot']['jobs'][0]
                origin=first['cutoff_ps_ns']-jobs[first['tag']-1]['cutoff_ns']
                clock_width=(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])/1000
                choices=ready_choices(jobs,receipts,-clock_width,origin,dispatch[stage.name],SERVICE_US,fail)
                all_choices.extend(dict(stage=stage.name,run=folder.name,**x) for x in choices)
            all_failures.extend(dict(stage=stage.name,**x) for x in fail)
    emit(out/'incidents.csv',all_failures)
    emit(out/'continuity_gaps.csv',all_gaps)
    emit(out/'decision_examples.csv',all_choices)
    emit(out/'busy_20.csv',all_steps)
    emit(out/'withdrawals.csv',all_withdrawals)
    emit(out/'swaps.csv',all_swaps)
    emit(out/'per_run.csv',all_runs)
    contrasts=CONTRASTS
    if seven:
        contrasts=contrasts+(('I','P'),('I','R'),('R','P'),('P','E'),('L','H'),
                             ('B','P'),('P','C'),('W','C'),('whole','wait'),('whole','split'),
                             ('whole','yield'),('wait','yield'),('split','yield'))+tuple(
            (m,'C') for m in sorted(methods) if m.startswith('A') and len(m)>1)
        if 'base19_trials_sha256' in frozen:
            contrasts+=tuple((a,b) for a,b in (('U','C'),('A19','T'),('T','TC'),('TC','C'),('TC','TCS'),
                                               ('TCS','C'),('one19','two19'),('one19','one22'),
                                               ('two19','mix20or22'),('one22','two19')) if {a,b}<=methods)
    pairs,contrasts=compare_runs(comparison,contrasts,seven)
    emit(out/'pairs.csv',pairs)
    write_json(out/'audit.json',dict(stages=tally,dispatch=dispatch,incidents=all_failures,
        gaps=all_gaps,runs=all_runs,withdrawals=all_withdrawals,swaps=all_swaps,pairs=pairs,contrasts=contrasts,
        continuous_service_us=distribution([x['service_us'] for x in all_steps])))


CONTRASTS=(('Aeq','Bq'),('Aeq','B1'),('Aeq','B2'),('Aeq','C6'),('Bq','B1'),
           ('Bq','B2'),('Bq','C6'),('B1','B2'),('B1','C6'),('B2','C6'),
           ('A','B'),('A','C'),('B','C'),('A','M'),('S','C'))


def compare_runs(comparison,contrasts=CONTRASTS,actual_size=False):
    pairs=[]
    for (stage,block,weather),arms in comparison.items():
        for reference,name in contrasts:
            if reference not in arms or name not in arms:continue
            _,a,am=arms[reference]
            _,b,bm=arms[name]
            finish=a.get('finished') is True and b.get('finished') is True
            size=a['aircraft'] if actual_size else 45
            state=paired(a.get('origin_state',{}),b.get('origin_state',{}),size)
            wind=compared_wind(a.get('wind',{}),b.get('wind',{}))
            wind_ok=all(r.get('wind',{}).get('valid',False) for r in (a,b))
            pa,pb=({(x['vehicle'],x['bend']):x['equivalent_cm'] for x in m.get('turns',[])
                    if x.get('equivalent_cm') is not None} for m in (am,bm))
            common=sorted(pa.keys()&pb.keys())
            row=dict(stage=stage,block=block,condition=weather,reference=reference,arm=name,
                finished_pair=finish,wind_ok=wind_ok,strict=state['pass_'] and wind_ok and wind is not None and wind<=20,
                matched_aircraft=len(state['aircraft']),wind_delta_ms=wind,common_bends=len(common),
                **({'planned_bends':a['planned_bends']} if actual_size else {}),
                common_bend_cm=float(np.mean([pb[k]-pa[k] for k in common])) if common else None,
                reference_continuity_gaps=a.get('continuity_gaps'),action_continuity_gaps=b.get('continuity_gaps'),
                reference_contact=a.get('contact'),action_contact=b.get('contact'),finished_before=a.get('finished'),
                finished_after=b.get('finished'))
            for key in ('min_cm','bottom5_cm','bend_cm','dpu_us','on_time','max_inter_adoption_ms','peak_api_180_pct'):
                v,w=a.get(key),b.get(key)
                row[key+'_before'],row[key+'_after']=v,w
                row[key+'_delta']=w-v if v is not None and w is not None else None
            pairs.append(row)
    contrasts={}
    for ref,arm in sorted({(p['reference'],p['arm']) for p in pairs}):
        matched=[x for x in pairs if (x['reference'],x['arm'])==(ref,arm)]
        record={}
        for subset in ('finished','strict'):
            values=[x for x in matched if x['finished_pair'] and x['wind_ok'] and
                    (subset!='strict' or x['strict'])]
            item={}
            for wind in ('calm','wind+','wind-'):
                sample=[x for x in values if x['condition']==wind]
                item[wind]={k:dict(n=len(y),mean=float(np.mean(y)) if y else None,
                    median=float(np.median(y)) if y else None,positive=sum(p>0 for p in y),
                    negative=sum(p<0 for p in y)) for k in ('min_cm_delta','common_bend_cm','dpu_us_delta')
                    if (y:=[r[k] for r in sample if r[k] is not None]) or sample}
            by_layout=defaultdict(dict)
            for row in values:
                if row['min_cm_delta'] is not None:
                    by_layout[row['block']][row['condition']]=row['min_cm_delta']
            gust={k:(v['wind+']+v['wind-'])/2 for k,v in by_layout.items() if 'wind+' in v and 'wind-' in v}
            item['gust_layout_mean_cm']=float(np.mean(list(gust.values()))) if gust else None
            item['gust_layouts']=gust
            item['leave_one_layout_out_cm']={k:float(np.mean([v for j,v in gust.items() if j!=k]))
                                           for k in gust if len(gust)>1}
            record[subset]=item
        contrasts[f'{arm}-{ref}']=record
    return pairs,contrasts


def pair_gate_costs(source, summary):
    data=read(summary/'audit.json')
    runs={}
    donors=defaultdict(Counter)
    for row in data['withdrawals']:
        donors[row['run']][row['vehicle']]+=1
    for r in data['runs']:
        p=source/r['id']/'measurement.json'
        m=read(p) if p.exists() else {}
        gate={(g['vehicle'],g['gate']):g['cm'] for g in m.get('gate_points',[])}
        runs[r['block'],r['condition'],r['arm']]=(r,gate,m.get('adoption_slack_ms',{}).get('minimum'))
    rows=[]
    for pair in data['pairs']:
        block,condition=pair['block'],pair['condition']
        a,b=(runs[block,condition,pair[k]] for k in ('reference','arm'))
        changed={k:b[1][k]-a[1][k] for k in a[1].keys()&b[1].keys()}
        donating=donors[b[0]['id']]
        row=dict(pair, donor_count=len(donating),withdrawals_by_vehicle=dict(donating))
        for name,points in (
            ('gate2',[(d,v) for (v,g),d in changed.items() if g==2]),
            ('donor_gate2',[(d,v) for (v,g),d in changed.items() if g==2 and v in donating]),
            ('donor_gate3',[(d,v) for (v,g),d in changed.items() if g==3 and v in donating]),
        ):
            worst=min(points,default=(None,None)) if pair['finished_pair'] else (None,None)
            row[name+'_min_change_cm'],row[name+'_vehicle']=worst
        for prefix,(run,_,min_margin) in (('reference',a),('action',b)):
            row[f'{prefix}_adoption_min_ms']=min_margin
            for key in ('queue','adoption','busy_20_us','decision_us','admission_us'):
                for field in ('n','p50','p95','p99','maximum'):
                    row[f'{prefix}_{key}_{field}']=run.get(key,{}).get(field)
        rows.append(row)
    emit(summary/'pair_gate_costs.csv',rows)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--pair-gate-costs',action='store_true')
    a=parser.parse_args()
    if a.pair_gate_costs:
        pair_gate_costs(a.source,a.out)
    else:
        audit(a.source,a.out)
