"""Recompute Gate 3 action labels and timestamps from immutable flight folders."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
import csv
from pathlib import Path
from statistics import mean, median

import numpy as np

from .fleet24 import check_calendar
from .fullroute_plan import write_json
from .gate_risk import gate_frame, truth
from .gate_risk_audit import emit
from .gate3_timing import OLD, BUDGET_US, midpoints, read_rows
from .gust45 import compared_wind
from .route_gust_audit import wind_evidence
from .run_fullroute import read
from .speed_ac_audit import initial
from .gust45_audit import start_comparison


def events(path):
    return {v:{e['id']:e for e in a['events'] if e.get('accepted') and e.get('adopted_ns')}
            for v,a in read(path/'adoption_audit.json').items()}


def time_row(job,adoption,origin,gate):
    ms=lambda t:t/1e6 if t is not None else None
    host=lambda t:ms(t-origin) if t is not None else None
    e=adoption.get(job['tag'])
    adopt=host(e['adopted_ns']) if e else None
    if e and (e['previous']!=job['sample_adopted_id'] or e['expires_ns']!=origin+job['cutoff_ns'] or
              not e['received_ns']<=e['taken_ns']<=e['adopted_ns']<=e['expires_ns']):
        raise ValueError(f"adoption does not match request {job['tag']}")
    return dict(tag=job['tag'],logical_job_id=job.get('logical_job_id'),status=job['status'],
                original_ms=job.get('original_release_ms',job['release_ms']),release_ms=job['release_ms'],
                model=job.get('inferred_model'),sample_ms=host(job.get('sample_server_ns')),
                ready_ms=ms(job.get('ready_ns')),dpu_start_ms=ms(job.get('dpu_start_ns')),
                dpu_end_ms=ms(job.get('dpu_done_ns')),receive_ms=host(e['received_ns']) if e else None,
                adopt_ms=adopt,receipt_ms=ms(job.get('receipt_ns')),due_ms=ms(job.get('cutoff_ns')),
                lead_ms=gate-adopt if gate is not None and adopt is not None else None,
                api_us=job.get('dpu_run_us'),command=job.get('command_rates_throttle'))


def historical(out):
    out.mkdir(parents=True,exist_ok=True)
    old=read(OLD/'freeze.json')
    with (OLD/'per_gate.csv').open(encoding='utf-8') as f:
        margins={}
        for x in csv.DictReader(f):
            margins.setdefault(x['run'],[]).append((float(x['cm']),x['vehicle'],int(x['gate'])))
    profile=read(OLD/'profile/profile.json')
    windows=[]; timeline=[]; summary=Counter()
    corridors=[]
    for r in old['rows']:
        if r['arm']!='B':
            continue
        case=r['case']; path=OLD/r['id']; raw=read(path/'result.json'); origin=raw['server_origin_ns']
        lane={v:[] for v in case['vehicles']}; ad=events(path)
        for j in raw['requests']:
            lane[j['vehicle']].append(j)
        gate_map={(v,g):cm for cm,v,g in margins[r['id']]}
        tight={(v,g) for _,v,g in sorted(margins[r['id']])[:9]}
        parsed=read(path/'tracks.json')
        jobs=r['jobs']
        baseline=check_calendar(jobs,profile,BUDGET_US)['rows']
        cost=profile['costs']['16']['service_us']+80
        releases=np.array([j['release_us'] for j in baseline])
        end=np.array([j['end_us'] for j in baseline])
        tags={x['tag']:i for i,x in enumerate(baseline)}
        used=[time_row(j,ad[j['vehicle']],origin,None) for j in raw['requests']]
        def placement(tag,release):
            old=tags[tag]
            new=bisect_right(releases,release)
            first=min(old,new)
            finish=end[first-1] if first else 0
            for k in range(first,max(old+1,new)+180):
                if k==new:
                    finish=max(finish,release+24000)+cost
                    if finish>=release+30000: return False
                if k==len(releases): return True
                if k!=old:
                    t=releases[k]
                    finish=max(finish,t+24000)+cost
                    if finish>=t+30000: return False
                if k>=max(old,new) and finish<=end[k]: return True
            raise RuntimeError('historical recurrence did not rejoin')
        for i,(v,jj) in enumerate(lane.items()):
            cross={}
            for gate in (2,3,4):
                g=truth(parsed[v],origin,gate_frame(case,i,gate))
                cross[gate]=g[2]*1000 if g else None
            mm=midpoints(case,jj,v)
            own={j['release_ms']:j for j in jj}
            g=mm[0]['gate3']
            windows_before=len(windows)
            for w in mm:
                j=own[w['t']]; stamp=w['freeze']*1e6
                state=[p for p in jj if p.get('visible_ns',10**20)<=stamp and
                       p.get('sample_server_ns',0)-origin>stamp-36e6]
                prior=next((e['id'] for e in reversed(sorted(ad[v].values(),key=lambda a:a['adopted_ns']))
                            if e['adopted_ns']-origin<=stamp),None)
                matching=any(p.get('sample_adopted_id')==prior for p in state)
                s=dict(run=r['id'],shape=case['shape'],condition=r['condition'],vehicle=v,
                       tight=(v,3) in tight,gate2_cross_ms=cross[2],gate3_cross_ms=cross[3],gate4_cross_ms=cross[4],
                       margin3_cm=gate_map.get((v,3)),recorded_matching_snapshot=matching,
                       mapped=True,**w)
                for delta in (-30,-15,15,30):
                    s[f'fit_{delta}']=bool(placement(j['tag'],(w['t']+delta)*1000))
                a=used[j['tag']-1]['adopt_ms']
                s['lead_ms']=cross[3]-a if a is not None and cross[3] is not None else None
                windows.append(s)
                summary['midpoints']+=1
                summary['adopt_before_gate3']+=s['lead_ms'] is not None and s['lead_ms']>0
            mapped=windows[windows_before:]
            if (v,3) in tight:
                summary['tight_gate3']+=1
                summary['tight_gate3_has_midpoint']+=bool(mapped)
                summary['tight_gate3_has_movable']+=any(x['fit_-30'] or x['fit_30'] for x in mapped)
                summary['tight_gate3_has_recorded_matching_snapshot']+=any(x['recorded_matching_snapshot'] for x in mapped)
            for j in jj:
                t=j['release_ms']
                if not g-1800<=t<=g+540:
                    continue
                x=used[j['tag']-1]
                adopted=x['adopt_ms']
                coverage=tuple(k for k in (2,3) if round(case['gate_times'][i][k-1]*1000)-720<=t<
                                round(case['gate_times'][i][k-1]*1000))
                timeline.append(dict(run=r['id'],vehicle=v,shape=case['shape'],condition=r['condition'],
                    role='midpoint' if j['period_ms']==90 else 'mandatory',
                    window_gates=coverage,nominal_offset_ms=t-g,**x,
                    **{f'lead_gate{k}_ms':cross[k]-adopted if cross[k] is not None and adopted is not None else None
                       for k in (2,3,4)}))
        for k in (2,3,4):
            corridors.append(dict(run=r['id'],gate=k,top9=sum(g==k for _,g in tight),
                                  margin_min_cm=min(cm for cm,v,g in margins[r['id']] if g==k)))
    summary.update(all_flights=len(margins),all_flights_tightest_gate3=sum(min(x)[2]==3 for x in margins.values()),
                   all_bottom9=sum(len(x[:9]) for x in margins.values()),
                   all_bottom9_gate3=sum(sum(y[2]==3 for y in sorted(x)[:9]) for x in margins.values()))
    emit(out/'window_map.csv',windows)
    emit(out/'baseline_timeline.csv',timeline)
    write_json(out/'coverage_before.json',dict(summary=summary,per_gate=corridors,
        snapshot_proxy='saved sample; absence is not a test of live observation availability'))


def inspect(folder,row):
    p=folder/row['id']; marker=folder/'positions'/f"{row['id']}.json"
    record=read(marker) if marker.exists() else {'state':'pending'}
    m=read(p/'measurement.json') if (p/'measurement.json').exists() else {}
    result={k:row[k] for k in ('id','arm','block','shape','direction','condition')}
    result.update(position_state=record['state'],reason=record.get('reason'),**m)
    if not (p/'result.json').exists():
        return result
    b=read(p/'result.json'); saved=read(p/'config.json'); origin=b['server_origin_ns']
    if b['trial_id']!=record['nonce'] or saved['jobs']!=row['jobs'] or saved['case']!=row['case']:
        raise ValueError(f"{row['id']} raw log disagrees with freeze")
    if not (p/'adoption_audit.json').exists() or not (p/'wind.json').exists():
        return dict(result,missing_audit=True)
    adoption=events(p)
    tracks=read(p/'tracks.json')
    w=read(p/'wind.json')
    result['wind']=wind_evidence(w,dict(Drone2=tracks.get('Drone2',[])),w['origin_ns'],row,30) if w.get('origin_ns') else dict(valid=False)
    result['clock_consistent']=b['clock_consistent']
    result['clock_uncertainty_ms']=(b['clock_offset_ns'][1]-b['clock_offset_ns'][0])/1e6
    result['gate_points']=[dict(x,run=row['id'],arm=row['arm'],block=row['block'],condition=row['condition'])
                           for x in m.get('gate_points',[])]
    result['n_requests']=sum(j['status']!='unused_opportunity' for j in b['requests'])
    result['n_inferred']=sum('inferred_model' in j for j in b['requests'])
    result['n_adopted']=sum(j['status']=='adopted' and j['tag'] in adoption[j['vehicle']]
        and j['adoption_upper_ns']<=j['cutoff_ns'] for j in b['requests'])
    result['models']=Counter(j['inferred_model'] for j in b['requests'] if 'inferred_model' in j)
    margins=sorted(x['cm'] for x in result['gate_points'] if x['gate']==3)
    result['gate3_min_cm']=min(margins) if margins else None
    result['gate3_bottom5_cm']=mean(margins[:5]) if len(margins)>=5 else None
    all_margins=sorted(x['cm'] for x in result['gate_points'])
    result['bottom9_cm']=mean(all_margins[:9]) if len(all_margins)>=9 else None
    selected=[x['cm'] for x in result['gate_points'] if x['gate']==3 and x['vehicle'] in row.get('targets',[])]
    result['wind_target_min_cm']=min(selected) if len(selected)==15 else None
    queue=[(j['dpu_start_ns']-j['ready_ns'])/1e6 for j in b['requests'] if 'dpu_start_ns' in j]
    result['queue_max_ms']=max(queue,default=None)
    slack=[(j['cutoff_ns']-j['adoption_upper_ns'])/1e6 for j in b['requests'] if j['status']=='adopted']
    result['adopt_slack_min_ms']=min(slack,default=None)
    result['adopt_slack_le3ms']=sum(x<=3. for x in slack)
    result['simultaneous_ready']=sum(j.get('ready_count',0)>1 for j in b['requests'])
    interval=sorted((j['dpu_api_start_ns']/1000,j['dpu_api_end_ns']/1000) for j in b['requests']
                    if 'dpu_api_end_ns' in j)
    result['api_busy_180ms_percent']=max((sum(max(0.,min(t+180000,d)-max(t,a)) for a,d in
        interval[i:bisect_right(interval,(t+180000,float('inf')))]) / 1800.
        for i,(t,_) in enumerate(interval)),default=None)
    result['decisions']=[dict(j['risk_decision'],tag=j['tag'],vehicle=j['vehicle'])
                         for j in b['requests'] if 'risk_decision' in j]
    result['batch_us']=[j['risk_batch_us'] for j in b['requests'] if 'risk_batch_us' in j]
    if not row.get('logical_job_id') and result['decisions']:
        c=row['case']
        gate3={v:truth(tracks.get(v,[]),origin,gate_frame(c,i,3)) for i,v in enumerate(c['vehicles'])}
        errors=[]
        for d in result['decisions']:
            t=d.get('timing')
            crossed=gate3[d['vehicle']]
            if t is None or crossed is None:
                continue
            nominal=b['requests'][d['tag']-1]['risk_window']['nominal_gate_ms']
            actual=crossed[2]*1000
            errors.append(dict(run=row['id'],vehicle=d['vehicle'],tag=d['tag'],condition=row['condition'],
                shape=row['shape'],ahead_ms=actual-d['decision_ns']/1e6,nominal_error_ms=nominal-actual,
                progress_error_ms=nominal+t['progress_error_ms']-actual,
                plane_normal_error_ms=nominal+t['normal_error_ms']-actual))
        result['forecast_errors']=errors
    if row.get('logical_job_id'):
        v=row['target']; i=row['case']['vehicles'].index(v)
        frame=gate_frame(row['case'],i,3)
        g=truth(tracks[v],origin,frame)
        gate=g[2]*1000 if g else None
        gate2=truth(tracks[v],origin,gate_frame(row['case'],i,2))
        result['target']=v
        result['cross_ms']=gate
        result['gate2_cross_ms']=gate2[2]*1000 if gate2 else None
        result['commands']=[time_row(j,adoption[v],origin,gate) for j in b['requests']
                            if j.get('logical_job_id')==row['logical_job_id'] and j['status']!='unused_opportunity']
        result['states']={int(j['risk_window']['nominal_ms']):j['risk_decision'] for j in b['requests']
                          if j['vehicle']==v and j.get('risk_window') and 'risk_decision' in j}
        # Store all four original logical commands for pairing different active midpoints with B0.
        represented={j['risk_window']['nominal_ms'] for j in b['requests'] if 'risk_window' in j and j['vehicle']==v}
        result['midpoint_commands']={j['original_release_ms']:time_row(j,adoption[v],origin,gate) for j in b['requests']
            if j['vehicle']==v and j.get('original_release_ms') in represented and j['status']!='unused_opportunity'}
        if gate is not None:
            center,normal,right,*_=frame
            result['track_gate3']=[dict(run=row['id'],vehicle=v,rel_ms=(p['host_ns']-origin)/1e6-gate,
                longitudinal_m=float((np.array(p['position'])-center)@normal),
                lateral_cm=100*float((np.array(p['position'])-center)@right),
                lateral_mps=float(np.array(p['velocity'])@right) if 'velocity' in p else None)
                for p in tracks[v] if -1800<=(p['host_ns']-origin)/1e6-gate<=160]
    return result


def effect(b,a,window):
    x,y=(j.get('states',{}).get(window['t'],{}) for j in (b,a))
    snapshot='position' in x and 'position' in y
    pos=float(np.linalg.norm(np.asarray(x['position'])-y['position'])) if snapshot else None
    vel=float(np.linalg.norm(np.asarray(x['velocity'])-y['velocity'])) if snapshot else None
    attitude=float(2*np.degrees(np.arccos(np.clip(abs(np.dot(x['quaternion'],y['quaternion'])),0,1)))) if snapshot else None
    wind_gap=compared_wind(b.get('wind',{}),a.get('wind',{}))
    complete=bool(a.get('finished') and b.get('finished') and a.get('timing') and b.get('timing'))
    u,v=(r.get('midpoint_commands',{}).get(window['t'],{}) for r in (b,a))
    diff=lambda p,q,k:q[k]-p[k] if p.get(k) is not None and q.get(k) is not None else None
    d=lambda k:diff(u,v,k)
    delta=lambda k:diff(b,a,k)
    target=a.get('target')
    margins=lambda r:{(g['vehicle'],g['gate']):g['cm'] for g in r.get('gate_points',())}
    old,new=map(margins,(b,a))
    gaps={p:new[p]-old[p] for p in old.keys() & new.keys()}
    neighbor=[gaps.get((target,k)) for k in (2,4)]
    peer=min((p for k,p in gaps.items() if k[0]!=target),default=None)
    gates=[(target,k) for k in (2,3,4)]
    net=min(new[x] for x in gates)-min(old[x] for x in gates) if all(x in gaps for x in gates) else None
    strict=bool(snapshot and pos<=.035 and vel<=.15 and attitude<=3 and wind_gap is not None and wind_gap<=20)
    both=bool(u.get('adopt_ms') is not None and v.get('adopt_ms') is not None)
    control_change=float(np.linalg.norm(np.asarray(u['command'])-v['command'])) if u.get('command') and v.get('command') else None
    return dict(id=a['id'],baseline=b['id'],block=a['block'],arm=a['arm'],shape=a['shape'],condition=a['condition'],
        direction=a['direction'],target=target,midpoint=window['number'],complete=complete,strict=strict,
        qualified=complete and strict and both,confirmed=both,position_gap_cm=100*pos if pos is not None else None,
        velocity_gap_mps=vel,attitude_gap_deg=attitude,wind_gap_ms=wind_gap,delta_gate2_cm=neighbor[0],
        delta_gate3_cm=gaps.get((target,3)),delta_gate4_cm=neighbor[1],delta_near_cm=net,worst_peer_cm=peer,
        delta_fleet_cm=delta('min_cm'),delta_bend_cm=delta('bend_cm'),delta_dpu_us=delta('dpu_us'),
        delta_queue_max_ms=delta('queue_max_ms'),base_tag=u.get('tag'),action_tag=v.get('tag'),
        base_model=u.get('model'),action_model=v.get('model'),base_lead_ms=u.get('lead_ms'),
        action_lead_ms=v.get('lead_ms'),delta_release_ms=d('release_ms'),delta_sample_ms=d('sample_ms'),
        delta_dpu_start_ms=d('dpu_start_ms'),delta_dpu_end_ms=d('dpu_end_ms'),delta_adopt_ms=d('adopt_ms'),
        delta_lead_ms=d('lead_ms'),delta_command_l2=control_change,action_adopt_ms=v.get('adopt_ms'),
        action_before_gate2=v['adopt_ms']<a['gate2_cross_ms'] if v.get('adopt_ms') is not None and a.get('gate2_cross_ms') is not None else None,
        base_clock_ms=b.get('clock_uncertainty_ms'),action_clock_ms=a.get('clock_uncertainty_ms'),
        base_contact=b.get('contact'),action_contact=a.get('contact'),
        base_progress_error_ms=x.get('timing',{}).get('progress_error_ms'),
        base_normal_error_ms=x.get('timing',{}).get('normal_error_ms'),
        base_ey_m=x.get('ey_m'),base_vy_mps=x.get('vy_mps'),
        base_eta_error_ms=(x.get('sample_ns',0)/1e6+1000*x['tau_s']-b['cross_ms'])
                            if 'tau_s' in x and b.get('cross_ms') is not None else None,
        base_progress_eta_error_ms=(window['gate3']+x['timing']['progress_error_ms']-b['cross_ms'])
                                     if x.get('timing') and b.get('cross_ms') is not None else None)


def audit_actions(folder,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=read_rows(folder)
    runs={r['id']:inspect(folder,r) for r in rows}
    blocks={r['block']:runs[r['id']] for r in rows if r['arm']=='B0'}
    effects=[effect(blocks[r['block']],runs[r['id']],r['window']) for r in rows if r['arm']!='B0']
    emit(out/'action_effects.csv',effects)
    emit(out/'per_run.csv',runs.values(),['id','arm','block','shape','direction','condition','position_state','finished',
        'timing','contact','n_requests','n_inferred','n_adopted','min_cm','gate3_min_cm','bend_cm','dpu_us','reason'])
    emit(out/'per_gate.csv',[g for s in runs.values() for g in s.get('gate_points',[])])
    emit(out/'track_gate3.csv',[g for s in runs.values() for g in s.get('track_gate3',[])])
    emit(out/'midpoint_adoption.csv',[dict(run=s['id'],block=s['block'],arm=s['arm'],**j)
         for s in runs.values() for j in s.get('midpoint_commands',{}).values()])
    groups={}
    for shape,cond,arm in sorted({(r['shape'],r['condition'],r['arm']) for r in effects}):
        matched=[r for r in effects if (r['shape'],r['condition'],r['arm'])==(shape,cond,arm)]
        groups[f'{shape}/{cond}/{arm}']={k:describe([r[k] for r in matched if r[k] is not None])
            for k in ('delta_gate3_cm','delta_gate2_cm','delta_gate4_cm','delta_fleet_cm','worst_peer_cm',
                      'delta_adopt_ms','delta_sample_ms','delta_dpu_us')}
    write_json(out/'action_summary.json',dict(effects=effects,strata=groups,planned=len(rows),states=Counter(
        x['position_state'] for x in runs.values()),strict_pairs=sum(x['qualified'] for x in effects)))
    return effects


def describe(values):
    if not values:
        return dict(n=0)
    return dict(n=len(values),mean=mean(values),median=median(values),min=min(values),max=max(values),
                positive=sum(x>0. for x in values),negative=sum(x<0. for x in values))


def audit_switches(folder,row,score,profile):
    jobs=row['jobs']; p=folder/row['id']
    r=read(p/'result.json')
    adopted=events(p); origin=r['server_origin_ns']
    raw=r['requests']
    enabled={k for k,j in enumerate(jobs,1) if not j.get('optional')}
    installed=[]; uses=[]
    for d in sorted(score['decisions'],key=lambda q:q.get('commit_ns',q['decision_ns'])):
        if d['status']=='missing_or_stale':
            continue
        s=d['state_tag']; e=adopted[d['vehicle']].get(s)
        if not (e and raw[s-1]['vehicle']==d['vehicle'] and d['sample_ns']<=d['sample_latest_ns']
                <=d['freeze_ns']<=d['decision_ns'] and d['visible_ns']<=d['freeze_ns'] and
                e['adopted_ns']-origin<=d['sample_latest_ns']):
            raise ValueError(f"{row['id']}: decision used an unavailable state")
        if d['status']!='timing_installed':
            continue
        t=d['timing']; old=t['original_tag']; new=t['selected_tag']; cal=d['local_check']
        anchor=jobs[d['tag']-1]['risk_window']
        allowed={k+1 for k in anchor['timing_slots']}
        if not (old in enabled and new not in enabled and {old,new}<=allowed and
                jobs[old-1]['logical_job_id']==jobs[new-1]['logical_job_id'] and
                jobs[old-1]['model']==jobs[new-1]['model']==16 and
                d['cost_before_us']==d['cost_after_us'] and
                d['commit_ns']<min(jobs[old-1]['release_ms'],jobs[new-1]['release_ms'])*1e6):
            raise ValueError(f"{row['id']}: switch violates the committed table")
        enabled=(enabled-{old})|{new}
        end=cal['begin_us']; slack=None
        for tag in sorted(k for k in enabled if k>=cal['cursor']):
            job=jobs[tag-1]
            release=1000*job['release_ms']
            end=max(end,release+24000)+profile['costs'][str(job['model'])]['service_us']+80
            current=release+30000-end
            slack=current if slack is None else min(slack,current)
            if current<=0:
                raise ValueError(f"{row['id']}: full calendar disagrees, first failed tag {tag}")
        installed.append(dict(run=row['id'],anchor=d['tag'],vehicle=d['vehicle'],old=old,new=new,
            steps=cal['checked'],cursor=cal['cursor'],independent_slack_us=slack,**t))
        wind=score['wind']
        onset=wind['steps'][1]['return_ms'] if wind.get('valid') and row['condition']=='gust' else None
        uncertainty=score['clock_uncertainty_ms']
        crossing=next((g['crossing_ms'] for g in score.get('gate_points',[]) if g['vehicle']==d['vehicle']
                       and g['gate']==3 and 'crossing_ms' in g),None)
        if crossing is None:
            i=row['case']['vehicles'].index(d['vehicle'])
            tracks=read(p/'tracks.json')
            true=truth(tracks[d['vehicle']],origin,gate_frame(row['case'],i,3))
            crossing=true[2]*1000 if true else None
        result=time_row(raw[new-1],adopted[d['vehicle']],origin,crossing)
        uses.append(dict(run=row['id'],vehicle=d['vehicle'],old_tag=old,new_tag=new,
            decision_ns=d['decision_ns'],state_tag=s,estimated_gate_ms=d['sample_ns']/1e6+1000*d['tau_s'],
            old_release_ms=jobs[old-1]['release_ms'],sample_after_wind=(d['sample_ns']/1e6-onset>uncertainty
                if onset is not None else None),**result))
    actual={j['tag'] for j in raw if j['status']!='unused_opportunity'}
    if actual!=enabled:
        raise ValueError(f"{row['id']}: active tag set differs, unexpected={sorted(actual-enabled)[:5]}")
    return installed,uses


def audit_fleet(folder,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=read_rows(folder); profile=read(folder/'profile/profile.json')
    emit(out/'frozen_releases.csv',(
         dict(run=r['id'],arm=r['arm'],tag=i,logical_job_id=j['logical_job_id'],vehicle=j['vehicle'],
              release_ms=j['release_ms'],source_ms=j.get('original_release_ms',j['release_ms']),
              model=j['model'],active=not j.get('optional'),observer_only=r.get('observer_only',False),
              alias_Bphi=r.get('alias_Bphi'))
         for r in rows for i,j in enumerate(r['jobs'],1)),
         ['run','arm','tag','logical_job_id','vehicle','release_ms','source_ms','model','active','observer_only','alias_Bphi'])
    runs={}; decisions=[]; all_edits=[]; all_uses=[]
    for r in rows:
        s=inspect(folder,r)
        s['alias_Bphi']=r.get('alias_Bphi')
        s['observer_only']=r.get('observer_only',False)
        statuses=Counter(d['status'] for d in s.get('decisions',[]))
        s['decision_counts']=dict(statuses)
        s['targets']=r.get('targets',[])
        leaf=folder/r['id']
        if s.get('position_state')=='complete' and (leaf/'result.json').exists() and 'decisions' in s:
            s['starts']=initial(leaf)
            edits,uses=audit_switches(folder,r,s,profile)
            s['edits']=len(edits)
            all_edits.extend(edits); all_uses.extend(uses)
        for d in s.pop('decisions',[]):
            decisions.append(dict(run=r['id'],**d))
        runs[r['id']]=s
    forecasts=[d for r in runs.values() for d in r.pop('forecast_errors',[])]
    emit(out/'arrival_forecast.csv',forecasts)
    paired=[]
    peers=[]
    design={(r['block'],r['condition'],r['arm']):r['id'] for r in rows}
    for block,cond in sorted({k[:2] for k in design}):
        sides={arm:runs[v] for (blk,co,arm),v in design.items() if (blk,co)==(block,cond)}
        if 'Bphi' not in sides and sides.get('B',{}).get('alias_Bphi')=='B':
            sides['Bphi']=sides['B']
        for first,second in (('Aeq','B'),('Aeq','Bphi'),('Aeq','C4-T'),('B','Bphi'),('Bphi','C4-T'),
                             ('B','observe'),('Bphi','observe')):
            if first not in sides or second not in sides:
                continue
            a,b=sides[first],sides[second]
            w=compared_wind(a.get('wind',{}),b.get('wind',{}))
            complete=bool(a.get('finished') and b.get('finished') and a.get('clock_consistent') and b.get('clock_consistent'))
            same_wind=w is not None and w<=20
            st=start_comparison(a['starts'],b['starts']) if a.get('starts') and b.get('starts') else {}
            pair=dict(block=block,condition=cond,comparison=f'{second}-{first}',baseline=a['id'],trial=b['id'],
                      complete=complete,comparable=complete and same_wind,
                      strict=complete and same_wind and st.get('missing')==st.get('over')==0,wind_gap_ms=w,
                      aliased=a['id']==b['id'],start_dx_cm=st.get('max_dx_cm'))
            for key in ('min_cm','gate3_min_cm','gate3_bottom5_cm','bottom9_cm','bend_cm','dpu_us',
                        'wind_target_min_cm','api_busy_180ms_percent'):
                pair[key]=b[key]-a[key] if complete and a.get(key) is not None and b.get(key) is not None else None
            pair['dpu_delta_pct']=100*pair['dpu_us']/a['dpu_us'] if pair['dpu_us'] is not None else None
            def turns(r):
                return {(x['vehicle'],x['bend']):x['equivalent_cm'] for x in r.get('turns',[]) if 'equivalent_cm' in x}
            x,y=map(turns,(a,b))
            shared=x.keys() & y.keys()
            pair['common_bends']=len(shared)
            pair['common_bend_delta_cm']=mean(y[k]-x[k] for k in shared) if shared else None
            old={(g['vehicle'],g['gate']):g['cm'] for g in a.get('gate_points',[])}
            new={(g['vehicle'],g['gate']):g['cm'] for g in b.get('gate_points',[])}
            gt={k:new[k]-old[k] for k in old.keys() & new.keys()}
            peers.extend(dict(block=block,condition=cond,comparison=pair['comparison'],baseline=a['id'],
                trial=b['id'],vehicle=v,gate=g,base_cm=old[v,g],trial_cm=new[v,g],delta_cm=gt[v,g],
                wind_eval_target=v in b['targets']) for v,g in sorted(gt))
            for g in (2,3,4):
                scores=[x for (_,gate),x in gt.items() if gate==g]
                pair[f'gate{g}_mean_delta_cm']=mean(scores) if scores else None
                pair[f'gate{g}_improved']=sum(x>0. for x in scores)
                pair[f'gate{g}_worsened']=sum(x<0. for x in scores)
            by_others=[(value,key) for key,value in gt.items() if key[0] not in b['targets']]
            worst=min(by_others,default=None)
            if worst:
                pair.update(worst_non_target_cm=worst[0],worst_non_target=worst[1][0],worst_non_target_gate=worst[1][1])
            paired.append(pair)
    emit(out/'per_run.csv',runs.values(),['id','arm','block','shape','condition','position_state','finished','timing',
         'contact','n_requests','n_inferred','n_adopted','min_cm','gate3_min_cm','gate3_bottom5_cm','bottom9_cm',
         'bend_cm','dpu_us','api_busy_180ms_percent','queue_max_ms','adopt_slack_min_ms','adopt_slack_le3ms',
         'simultaneous_ready','decision_counts','edits','reason','observer_only'])
    emit(out/'per_gate.csv',[g for s in runs.values() for g in s.get('gate_points',[])])
    emit(out/'pairs.csv',paired)
    emit(out/'peer_margins.csv',peers)
    emit(out/'calendar_audit.csv',all_edits,['run','anchor','vehicle','old','new','steps','cursor','independent_slack_us'])
    emit(out/'adoptions.csv',all_uses,['run','vehicle','old_tag','new_tag','decision_ns','state_tag','estimated_gate_ms',
        'old_release_ms','sample_after_wind','tag','logical_job_id','status','original_ms','release_ms','model','sample_ms',
        'ready_ms','dpu_start_ms','dpu_end_ms','receive_ms','adopt_ms','receipt_ms','due_ms','lead_ms','api_us','command'])
    from json import dumps
    (out/'decisions.jsonl').write_text(''.join(dumps(d,ensure_ascii=False)+'\n' for d in decisions),encoding='utf-8')
    coverage={}
    rules=read(folder/'gate3_freeze.json').get('rule',{})
    for arm in sorted({r['arm'] for r in rows}):
        rr=[x for x in runs.values() if x['arm']==arm]
        cnt=Counter()
        for x in rr:
            cnt.update(x['decision_counts'])
        bs=[sz for x in rr for sz in x.get('batch_us',[])]
        tight_visibility=Counter()
        phase_errors=[]
        outside_deadzone=0
        for run in rr:
            own=[d for d in decisions if d['run']==run['id']]
            seen={d['vehicle'] for d in own}
            matched={d['vehicle'] for d in own if d['status']!='missing_or_stale'}
            tight={m['vehicle'] for m in sorted((g for g in run.get('gate_points',[]) if g['gate']==3),
                                               key=lambda g:g['cm'])[:9]}
            tight_visibility.update(total=len(tight),planned=len(tight&seen),visible=len(tight&matched))
            deadzone=rules.get('evaluations',{}).get(run['shape'],{}).get('deadzone_ms',15.)
            values=[abs(d['timing']['progress_error_ms']) for d in own if d.get('timing')]
            phase_errors.extend(values)
            outside_deadzone+=sum(x>=deadzone for x in values)
        coverage[arm]=dict(seen=sum(cnt.values()),matched=sum(cnt.values())-cnt['missing_or_stale'],
            changed=sum(x.get('edits',0) for x in rr),
            adopted=sum(x['status']=='adopted' for x in all_uses if runs[x['run']]['arm']==arm),
            tight_gate3=tight_visibility,phase_abs_ms=np.percentile(phase_errors,[50,95,99,100]).tolist() if phase_errors else [],
            outside_deadzone=outside_deadzone,decision_us=np.percentile(bs,[50,95,99,100]).tolist() if bs else [],statuses=cnt)
    coverage['arrival_forecast']={band:{key:describe([abs(d[key]) for d in forecasts if
        ((d['ahead_ms']<=650)==(band=='late'))]) for key in ('nominal_error_ms','progress_error_ms','plane_normal_error_ms')}
        for band in ('early','late')}
    write_json(out/'coverage_after.json',coverage)
    metrics=('min_cm','gate3_min_cm','gate3_bottom5_cm','bottom9_cm','bend_cm','common_bend_delta_cm',
             'dpu_delta_pct','wind_target_min_cm','api_busy_180ms_percent')
    sections={}
    for cond,label in sorted({(p['condition'],p['comparison']) for p in paired}):
        records=[p for p in paired if (p['condition'],p['comparison'])==(cond,label)]
        sections[f'{cond}/{label}']={level:{k:describe([r[k] for r in records if r[level] and r[k] is not None])
            for k in metrics} for level in ('complete','comparable','strict')}
    layers={(p['block'],p['condition']):p['wind_target_min_cm'] for p in paired
            if p['comparison']=='C4-T-Bphi' and p['comparable'] and p['wind_target_min_cm'] is not None}
    gust_difference={i:layers[i,'gust']-layers[i,'calm'] for i in range(1,7)
                     if (i,'gust') in layers and (i,'calm') in layers}
    write_json(out/'fleet_summary.json',dict(runs={name:{k:v for k,v in r.items() if k not in
        ('gate_points','starts','turns','batch_us','wind')} for name,r in runs.items()},
        pairs=paired,comparisons=sections,gust_difference_by_block=gust_difference,
        gust_difference=describe(list(gust_difference.values()))))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('historical','actions','fleet'))
    p.add_argument('source',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.mode=='historical':
        historical(a.source)
    elif a.mode=='actions':
        audit_actions(a.source,a.output)
    else:
        audit_fleet(a.source,a.output)
