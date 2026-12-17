"""Join installed edits and real dispatch to adopted commands on the right trial."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

from .admission_trial_identity import reconcile
from .block_reallocation_audit import verify_scores
from .fullroute_plan import write_json
from .gate_risk_audit import emit
from .online_admission_audit import aggregate, status
from .recovery_slack_audit import audit
from .run_fullroute import read


def project(calendar,first,at,services,active,models,known_ns,skip=None):
    """Recheck full remainder from recorded usable data and per-model service."""
    out={}
    for r in calendar[first-1:]:
        tag=r['tag']
        if tag not in active or tag==skip or r.get('dispatch_ns',known_ns+1)<known_ns or (
                r['status']=='missing_or_late_sample' and r.get('input_end_ns',known_ns+1)<known_ns):
            continue
        q,d=r['release_ms']*1000+24000,r['release_ms']*1000+30000
        if r.get('visible_ns',known_ns+1)<=known_ns:
            q=max(q,r['ready_ns']//1000)
            d=min(d,r['cutoff_ns']//1000-6000)
        begin=max(q,at)
        at=begin+services[models[tag]]
        out[tag]=(begin,at,d-at)
    return out


def action_rows(jobs,book,origin,services):
    actual=[]; unit=[]; orders=[]
    active={j['tag'] for j in jobs if not j.get('optional')}
    models={j['tag']: j.get('time_joint_model',{}).get('before',j['model']) for j in jobs}
    by_key={(j['vehicle'],j['release_ms']):j for j in jobs}
    approved=[j for j in jobs if j.get('admission_transfer',{}).get('installed')]
    changed=approved+[j for j in jobs if j['status']=='recovery_withdrawn']
    for j in sorted(changed,key=lambda r:(r['admission_transfer']['lock_acquired_ns']
                    if 'admission_transfer' in r and r['admission_transfer']['installed']
                    else r['recovery_admission']['at_ns'])):
        if j['status']=='recovery_withdrawn':
            active.discard(j['tag'])
            continue
        t=j['tag']; h=j['admission_transfer']; mode=j.get('time_joint_model',{})
        d=j.get('transfer_from')
        peer=mode.get('pair_donor') or None
        pick=next(x for x in h['donors'] if x['reason']=='installed')
        active.add(t); models[t]=j['model']
        known=h['lock_acquired_ns']
        prior_peer_model=models[peer] if peer else None
        if peer:models[peer]=jobs[peer-1]['model']
        audit_start=perf_counter_ns()
        effective=project(jobs,pick['range_first_tag'],pick['begin_us'],services,active,models,known,d)
        counter_models=dict(models) if peer else models
        if peer:counter_models[peer]=prior_peer_model
        retained=project(jobs,pick['range_first_tag'],pick['begin_us'],services,active,counter_models,known)
        full_recheck_us=(perf_counter_ns()-audit_start)/1000
        bottleneck=next((k for k,v in retained.items() if v[2]<=0),t)
        changed=effective.get(bottleneck)
        old=retained.get(bottleneck)
        before=next((x for x in reversed(jobs[:t-1]) if x['vehicle']==j['vehicle']
                     and x['tag'] in book),{})
        after=next((x for x in jobs[t:] if x['vehicle']==j['vehicle'] and x['tag'] in book),{})
        donor,successor={},{}
        if d:
            donor=jobs[d-1]
            successor=by_key[donor['vehicle'],donor['transfer_successor_ms']]
            active.remove(d)
        if peer:
            donor=jobs[peer-1]
            successor=next((x for x in jobs[peer:] if x['vehicle']==donor['vehicle'] and x['tag'] in book),{})
        ts=lambda e:(book[e['tag']]['adopted_ns']-origin)/1e6 if e.get('tag') in book else None
        at=ts(j); prev=ts(before); after_ms=ts(after)
        kind=('T+c' if mode['before']!=mode['after'] else 'T') if mode and not mode['was_enabled'] else (
            'c_swap' if peer else 'c+donor' if mode and d else 'c' if mode else 'T')
        actual.append(dict(tag=t,vehicle=j['vehicle'],release_ms=j['release_ms'],
            kind=kind,
            model=j['model'],inferred=j.get('inferred_model'),output=j.get('dnn_output'),
            prior_model=mode.get('before',16),next_model=after.get('inferred_model'), status=j['status'],
            adopt_ms=at,previous_adopt_ms=prev,next_adopt_ms=after_ms,
            actual_interval_ms=at-prev if prev is not None and at is not None else None,
            actual_next_interval_ms=after_ms-at if after_ms is not None and at is not None else None,
            donor_tag=d or peer,donor=donor.get('vehicle'),donor_successor_tag=successor.get('tag'),
            donor_successor_ms=ts(successor),donor_successor_status=successor.get('status'),
            target_actual_api_us=j.get('dpu_run_us'),delta_api_us=pick.get('delta_api_us',0),
            bottleneck_tag=bottleneck,predicted_transferred_us=old[1]-changed[1] if old and changed else None,
            predicted_bottleneck_without_us=old[2] if old else None,
            predicted_bottleneck_with_us=changed[2] if changed else None,
            modeled_suffix_first_nonpositive=next((k for k,v in effective.items() if v[2]<=0),None),
            full_recheck_jobs=len(effective),full_recheck_us=full_recheck_us,
            checked=h['checked'],state_count=h['owners'],elapsed_us=h['total_us'],lock_us=h['lock_us'], fixture=h['fixture']))
    for j in jobs:
        log=j.get('admission_transfer')
        if log:
            c=Counter(x['reason'] for x in log['donors'])
            unit.append(dict(tag=j['tag'],vehicle=j['vehicle'],elapsed_us=log['total_us'],
                lock_us=log['lock_us'],lock_wait_us=log['lock_wait_us'],checked=log['checked'],states=log['owners'],
                reasons=dict(c),detail=log))
        s=j.get('time_joint_dispatch')
        if not s:continue
        first,other=(jobs[s[k]-1] for k in ('head','peer'))
        if s['swapped'] and (s['selected']!=j['tag'] or other['tag']!=j['tag'] or
                             first['ready_ns']>s['at_ns'] or other['ready_ns']>s['at_ns']):
            raise ValueError('dispatch did not use the logged ready set')
        orders.append(dict(s,head_vehicle=first['vehicle'],peer_vehicle=other['vehicle'],
            head_dpu_ms=first.get('dpu_start_ns',0)/1e6,peer_dpu_ms=other.get('dpu_start_ns',0)/1e6,
            head_input_ms=first.get('ready_ns',0)/1e6,peer_input_ms=other.get('ready_ns',0)/1e6,
            head_adopt_ms=(book[first['tag']]['adopted_ns']-origin)/1e6 if first['tag'] in book else None,
            peer_adopt_ms=(book[other['tag']]['adopted_ns']-origin)/1e6 if other['tag'] in book else None,
            head_status=first['status'],peer_status=other['status'],
            head_model=first.get('inferred_model'),peer_model=other.get('inferred_model')))
    return actual,unit,orders


def sigma_margin_replay(stage,out):
    """Sensitivity only. Reusing frozen snapshots cannot predict new arrivals or adoption."""
    groups=read(stage/'time_joint_audit.json')['swaps']
    residual=[]
    for q in groups:
        if q['arm']!='C':continue
        begin=q['at_ns']/1000
        a,b=q['head_service_us'],q['peer_service_us']
        slack=min(q['head_cutoff_ns']/1000-(begin+a+b+6000),
                  q['peer_cutoff_ns']/1000-(begin+b+6000))
        residual.append((slack,q['head_status']==q['peer_status']=='adopted'))
    rows=[]
    for margin in (0,250,500,1000,1500,2000):
        accepted=[ok for slack,ok in residual if slack>=margin]
        rows.append(dict(extra_guard_us=margin,retained=len(accepted),held_back=len(residual)-len(accepted),
                         already_observed_nonadoption=sum(not ok for ok in accepted)))
    emit(out/'sigma_margin_sensitivity.csv',rows)


def decision_summary(choices,actions,swaps):
    from .time_joint_study import distribution
    dist=lambda values:distribution(values) if values else {}
    out={}
    for arm in sorted({q['arm'] for q in (*choices,*swaps)}):
        proposals=[q for q in choices if q['arm']==arm]
        accepted=[q for q in actions if q['arm']==arm]
        ordering=[q for q in swaps if q['arm']==arm]
        valid=[q['detail']['receiver'] for q in proposals if q['detail']['receiver']['valid']]
        reasons=Counter()
        for q in proposals:
            reasons.update(q['reasons'])
        out[arm]=dict(decisions=len(proposals),valid_receivers=len(valid),
            visible_error_exceed_8cm=sum(abs(q['error_m'])>=.08 for q in valid),
            visible_growth_exceed_8cms=sum(abs(q['error_rate_mps'])>=.08 for q in valid),
            reasons=reasons,installed=Counter(q['kind'] for q in accepted),
            installations_adopted=sum(q['status']=='adopted' for q in accepted),
            dispatch_swapped=len(ordering),
            both_adopted_after_swap=sum(q['head_status']==q['peer_status']=='adopted' for q in ordering),
            local={key:dist([q[key] for q in proposals])
                   for key in ('elapsed_us','lock_us','lock_wait_us','states','checked')},
            offline_two_suffix_passes={k:dist([q[k] for q in accepted])
                                       for k in ('full_recheck_jobs','full_recheck_us')})
    return out


def flight_aircraft(run,measure,requests,names):
    gates=defaultdict(list); bends=defaultdict(list); contacts=defaultdict(set); jobs=defaultdict(list)
    for g in measure.get('gate_points',[]):
        gates[g['vehicle']].append(g)
    for b in measure.get('turns',[]):
        if b.get('equivalent_cm') is not None:bends[b['vehicle']].append(b['equivalent_cm'])
    for c in measure.get('bar_events',[]):
        contacts[c['vehicle']].add(c['object_name'])
    for j in requests:
        jobs[j['vehicle']].append(j)
    for v in names:
        points=gates[v]
        worst=min(points,key=lambda g:g['cm'],default=None)
        calls=jobs[v]
        yield dict(run=run,vehicle=v,passed_gates=len(points),min_cm=worst['cm'] if worst else None,
                   min_gate=worst['gate'] if worst else None,bends=len(bends[v]),
                   bend_cm=mean(bends[v]) if bends[v] else None,bars='|'.join(sorted(contacts[v])),
                   adopted=sum(j['status']=='adopted' for j in calls),
                   first_failed_tag=next((j['tag'] for j in calls
                                          if j['status'] not in ('adopted','unused_opportunity','recovery_withdrawn')),None),
                   dpu_us=sum(j.get('dpu_run_us',0) for j in calls),
                   models=Counter(j['inferred_model'] for j in calls if 'inferred_model' in j))


def evaluate(out,stage,verify=False):
    folder=out/stage
    dest=out/('recompute' if verify else 'analysis')/stage
    dest.mkdir(parents=True,exist_ok=True)
    audit(folder,dest)
    data=read(dest/'audit.json')
    profile=read(folder/'profile/profile.json')
    services={int(m):v['service_us']+80 for m,v in profile['costs'].items()}
    from .frozen_schedule import open_schedule
    frozen,_=open_schedule(folder/'gate3_freeze.json')
    seven=any(k in frozen for k in ('seven_trials_sha256','base19_trials_sha256','base19_segment'))
    actions=[]; choices=[]; order=[]; runs=[]; samples=[]; aircraft=[]
    for r in data['runs']:
        path=folder/r['id']
        info={k:r.get(k) for k in ('id','arm','block','condition','finished','timing','contact','dpu_us','min_cm','bend_cm',
                                  'offered','on_time','mandatory','mandatory_on_time','wait95_ms','peak_api_180_pct','withdrawals',
                                  'whole_route_hypothetical_failure')}
        runs.append(info)
        if not all((path/f'{n}.json').exists() for n in ('result','adoption_wire','start_clock','config')):
            info['unknown']=True
            continue
        raw,wire,start,cfg=(read(path/f'{n}.json') for n in ('result','adoption_wire','start_clock','config'))
        seen,bad=reconcile(raw,wire,start['trial_id'],start['release_origin_ns'],cfg['trial_command_base'])
        if read(path/'adoption_audit.json')!=seen:raise RuntimeError('different receipt join')
        books={e['id']:e for p in seen.values() for e in p['events']}
        origin=raw['server_origin_ns']
        per=status(seen,bad,cfg['case'],origin)
        groups=action_rows(raw['requests'],books,origin,services)
        for dest_rows,values in zip((actions,choices,order),groups):
            dest_rows.extend(dict(run=info['id'],arm=info['arm'],condition=info['condition'],**q) for q in values)
        model_counts=Counter(j['inferred_model'] for j in raw['requests'] if 'inferred_model' in j)
        reasons=Counter(j['status'] for j in raw['requests'])
        if seven:
            measurement=path/'measurement.json'
            aircraft.extend(flight_aircraft(info['id'],read(measurement) if measurement.exists() else {},
                                           raw['requests'],cfg['case']['vehicles']))
        info.update(unknown=False,disputed=len(bad),gaps=sum(x['gap'] for x in per.values()),
            unestablished=sum(x['unestablished'] for x in per.values()),models=dict(model_counts),
            status=dict(reasons),installs=len(groups[0]),swaps=sum(x['swapped'] for x in groups[2]))
        for j in raw['requests']:
            if j['tag'] in books:
                e=books[j['tag']]
                samples.append((j['input_end_ns']-j['input_begin_ns'],
                                j['dpu_start_ns']-j['ready_ns'],j['dpu_run_us']*1000,
                                e['adopted_ns']-origin-j['command_send_ns']))
    pairs=[]
    gate={}
    for r in runs:
        measure=folder/r['id']/'measurement.json'
        points=read(measure).get('gate_points',[]) if measure.exists() else []
        gate[r['id']]={(q['vehicle'],q['gate']):q['cm'] for q in points}
    for p in data['pairs']:
        a=next(r for r in runs if (r['block'],r['condition'],r['arm'])==(p['block'],p['condition'],p['reference']))
        b=next(r for r in runs if (r['block'],r['condition'],r['arm'])==(p['block'],p['condition'],p['arm']))
        same=(p['finished_pair'] and p['wind_ok'] and not a.get('disputed') and not b.get('disputed')
              and (not seven or not (a['contact'] or b['contact'])))
        g0,g1=gate[a['id']],gate[b['id']]
        diff=[(g1[k]-g0[k],k[0],k[1]) for k in g0.keys()&g1.keys()] if same else []
        gate3=[x for x in diff if x[2]==3]
        donors={x['donor'] for x in actions if x['run']==b['id'] and x['donor']}
        donor=min((x for x in diff if x[1] in donors and x[2]==3),default=(None,None,None))
        worst=min(diff,default=(None,None,None))
        outrow=dict(p,comparable=same,cm_gain=p['min_cm_delta'] if same else None,
            bend_improvement_cm=-p['common_bend_cm'] if same and p['common_bend_cm'] is not None else None,
            dpu_percent=100*p['dpu_us_delta']/p['dpu_us_before'] if same and p['dpu_us_before'] else None,
            worst_delta_cm=worst[0],worst_vehicle=worst[1],worst_gate=worst[2],
            gate3_gains=sum(x[0]>0 for x in gate3),gate3_losses=sum(x[0]<0 for x in gate3),
            worst_donor_delta_cm=donor[0],worst_donor=donor[1],
            full_bends=same and p['common_bends']==p.get('planned_bends',90))
        pairs.append(outrow)
    emit(dest/'actions.csv',actions);emit(dest/'considered.csv',choices)
    emit(dest/'dispatch.csv',order);emit(dest/'pairs.csv',pairs);emit(dest/'runs.csv',runs)
    from .time_joint_study import distribution
    overhead={name:distribution([x[i]/1000 for x in samples]) for i,name in
        enumerate(('prepare_us','queue_us','api_us','send_to_adopt_us'))} if samples else {}
    swaps=[q for q in order if q['swapped']]
    summary=dict(runs=runs,actions=actions,pairs=pairs,contrasts=aggregate(pairs),
                 choices=len(choices),swaps=swaps,overhead=overhead)
    if seven:
        summary['decisions_by_arm']=decision_summary(choices,actions,swaps)
        emit(dest/'aircraft.csv',aircraft)
    write_json(dest/'time_joint_audit.json',summary)
    if stage=='formal':sigma_margin_replay(dest,dest)
    if verify:verify_scores(folder,dest)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('technical','development','formal','verify'))
    p.add_argument('out',type=Path)
    a=p.parse_args()
    if a.stage=='verify':
        for s in ('technical','development','formal'):evaluate(a.out,s,True)
    else:
        evaluate(a.out,a.stage)
