"""Offline evidence for Gate 3 blocks, adoption, and shared-device commitments."""
from argparse import ArgumentParser
from bisect import bisect_left
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from .block_reallocation import BUDGET_US, PREVIOUS, windows
from .fleet24 import check_calendar
from .fullroute_plan import write_json
from .gate3_timing import read_rows
from .gate3_timing_audit import events, inspect, time_row
from .gate_risk import gate_frame, truth
from .gate_risk_audit import emit
from .gust45 import compared_wind
from .run_fullroute import read
from .speed_ac_audit import initial, paired, statistics
from .speed_ac_study import flight_score


def historical(out):
    out.mkdir(parents=True,exist_ok=True)
    rows=read_rows(PREVIOUS/'formal')
    plate={}
    with (PREVIOUS/'analysis/formal/per_gate.csv').open(encoding='utf-8') as stream:
        for g in csv.DictReader(stream):
            plate[g['run'],g['vehicle'],int(g['gate'])]=float(g['cm'])
    by_site={}
    for r in rows:
        if r['arm'] in ('B','Aeq'):
            by_site.setdefault((r['block'],r['condition']),{})[r['arm']]=r
    margins=[]
    points=[]
    distributions=Counter()
    by_arm={}
    for key,table in by_site.items():
        for arm,row in table.items():
            c=row['case']; leaf=PREVIOUS/'formal'/row['id']
            raw=read(leaf/'result.json'); origin=raw['server_origin_ns']
            ad=events(leaf)
            tracks=read(leaf/'tracks.json')
            stages=windows(c,row['jobs']) if arm=='B' else {}
            lane={v:{} for v in c['vehicles']}
            for job in raw['requests']:
                lane[job['vehicle']][job['release_ms']]=job
            used=[]
            for i,v in enumerate(c['vehicles']):
                crossing=truth(tracks[v],origin,gate_frame(c,i,3))
                a=crossing[2]*1000 if crossing else None
                if a is not None:
                    used.append(sum(a-720<=(x['adopted_ns']-origin)/1e6<a for x in ad[v].values()))
                if arm!='B':
                    continue
                if row['condition']=='calm':
                    overlap=sum(int(c['gate_times'][i][1]*1000+.5)-720<=t<
                        int(c['gate_times'][i][1]*1000+.5) for b in ('E','L') for t in stages[v,b]['slots'])
                    distributions[f"{c['shape']}/{overlap}"]+=1
                for kind in ('E','L'):
                    s=stages[v,kind]
                    neighbors=[o for (o,q),p in stages.items() if o!=v and q==kind and not p['locked'] and
                               abs(s['slots'][0]-p['slots'][0])<=24]
                    for t in s['slots']:
                        z=time_row(lane[v][t],ad[v],origin,a)
                        points.append(dict(run=row['id'],shape=c['shape'],condition=row['condition'],
                            vehicle=v,segment=kind,freeze_ms=s['freeze'],gate2_locked=s['locked'],
                            nearby_editable=len(neighbors),B_enabled=True,outside_B_candidate=False,
                            previous_release_ms=t-90,next_release_ms=t+90,
                            actual_gate3_ms=a,**z))
            by_arm[row['id']]=dict(valid_aircraft=len(used),adopted_before_720=mean(used) if used else None)
        base,route=table['Aeq'],table['B']
        minimum=lambda row:min(plate[row['id'],v,g] for v in row['case']['vehicles'] for g in range(1,5))
        delta=[plate[route['id'],v,3]-plate[base['id'],v,3] for v in route['case']['vehicles']]
        margins.append(dict(block=key[0],condition=key[1],b_minus_a_min_cm=minimum(route)-minimum(base),
            improved_gate3=sum(y>0 for y in delta),aircraft=len(delta)))
    emit(out/'block_opportunities.csv',points)
    emit(out/'previous_pairs.csv',margins)
    write_json(out/'historical.json',dict(paired=margins,windows=len(points),overlaps=distributions,
        gate3_before720=by_arm,with_crossing=sum(p['actual_gate3_ms'] is not None for p in points),
        in_gate_preceding=sum(p['lead_ms'] is not None and p['lead_ms']>0. for p in points),
        after_gate=sum(p['lead_ms'] is not None and p['lead_ms']<=0. for p in points)))


def switched(row,raw,profile,tracks,adoption):
    jobs=row['jobs']; origin=raw['server_origin_ns']
    enabled={k for k,j in enumerate(jobs,1) if not j.get('optional')}
    audit=[]
    for entry in sorted((x for j in raw['requests'] for x in j.get('block_attempts',[])
                         if x.get('status')=='block_installed'),key=lambda x:x['commit_ns']):
        off=set(entry['off_tags']); on=set(entry['on_tags'])
        if not off<=enabled or enabled&on or len(off)!=2 or len(on) not in (0,2):
            raise ValueError(f"invalid block agreement in {row['id']}")
        d=entry['donor_anchor']; r=entry['receiver_anchor']
        for anchor,alter in ((d,off),(r,on)):
            if not anchor:
                continue
            meta=jobs[anchor-1]['risk_window']
            j=raw['requests'][anchor-1]
            s=j.get('risk_decision',{})
            if (alter!={meta['mid']+1,meta['second']+1} or s['status']!='block_observed'
                    or not (s['visible_ns']<=s['freeze_ns']<=entry['commit_ns']<j['release_ns'])):
                raise ValueError(f"stale or partial block in {row['id']}")
        tests={}
        for label,selected in (('base',enabled),('only_add',enabled|on),('only_remove',enabled-off),
                               ('exchange',(enabled-off)|on)):
            seq=[dict(j,optional=tag not in selected) for tag,j in enumerate(jobs,1)]
            check=check_calendar(seq,profile,BUDGET_US)
            end=entry['begin_us']
            first_failed=None
            slack=float('inf')
            for tag in sorted(key for key in selected if key>=entry['cursor']):
                j=jobs[tag-1]
                t=j['release_ms']*1000
                end=max(end,t+24000)+profile['costs']['16']['service_us']+80
                slack=min(slack,t+30000-end)
                if end>=t+30000 and first_failed is None:
                    first_failed=tag
            tests[label]=dict(local_slack_us=slack,local_first_failed_tag=first_failed,
                              offline_slack_us=check['min_slack_us'],first_failed=check['first_failed'],
                              reserved_api_us=check['reserved_us'],reason=check['reason'])
            if label=='exchange' and (first_failed is not None or not check['feasible']):
                raise ValueError(f"full calendar rejected accepted block in {row['id']}")
        old_count=len(enabled); enabled=(enabled-off)|on
        assert len(enabled)==old_count-2+len(on)
        counts=[]
        for tag in sorted(on):
            j=raw['requests'][tag-1]; v=j['vehicle']; i=row['case']['vehicles'].index(v)
            t0=truth(tracks[v],origin,gate_frame(row['case'],i,3))
            counts.append(dict(vehicle=v,**time_row(j,adoption[v],origin,t0[2]*1000 if t0 else None)))
        audit.append(dict(run=row['id'],**entry,checks=tests,commands=counts))
    actual={j['tag'] for j in raw['requests'] if j['status']!='unused_opportunity'}
    if enabled!=actual:
        raise ValueError(f"board executed unexpected or partial blocks in {row['id']}")
    return audit


def run_score(folder,row,profile):
    score=inspect(folder,row); raw_path=folder/row['id']/'result.json'
    path=raw_path.parent
    score.update(target=row.get('target'),wind_targets=row.get('targets',[]))
    if not raw_path.exists() or score.get('missing_audit'):
        return score
    raw=read(raw_path); origin=raw['server_origin_ns']
    ad=events(path); tracks=read(path/'tracks.json'); c=row['case']
    score['wind']=score['wind'] if raw.get('clock_consistent') else dict(valid=False)
    margins={(g['vehicle'],g['gate']):g['cm'] for g in score.get('gate_points',[])}
    current={}
    for v,trace in tracks.items():
        if v not in c['vehicles']:
            continue
        i=c['vehicles'].index(v)
        for g in (2,3,4):
            p=truth(trace,origin,gate_frame(c,i,g))
            if p:
                current[v,g]=p[2]*1000
    grouped={s['owner']:[] for s in row.get('segments',[])}
    for j in raw['requests']:
        if j['vehicle'] in grouped:
            grouped[j['vehicle']].append(j)
    states={}
    replaced=[]
    for s in row.get('segments',[]):
        v=s['owner']
        seq=grouped[v]
        a=next((j for j in seq if j['release_ms']==s['left']),None)
        state=a.get('risk_decision') if a else None
        if state and state.get('sample_ns') is not None:
            previous=ad[v].get(state['state_tag'])
            if not previous or previous['adopted_ns']-origin>state['sample_latest_ns'] or not (
                    state['sample_latest_ns']<=state['freeze_ns'] and state['visible_ns']<=state['freeze_ns']):
                raise ValueError(f"PS state or matching adoption not visible at freeze in {row['id']}")
        states[f"{v}/{s['kind']}"]=state
        for j in seq:
            if j['release_ms'] in s['slots']:
                replaced.append(dict(run=row['id'],vehicle=v,segment=s['kind'],**time_row(j,ad[v],origin,current.get((v,3)))))
    score['states']=states
    score['block_adoptions']=replaced
    score['commitments']=switched(row,raw,profile,tracks,ad)
    score['attempts']=[dict(anchor=j['tag'],vehicle=j['vehicle'],**a) for j in raw['requests']
                       for a in j.get('block_attempts',[])]
    score['_queue']=[(j['dpu_start_ns']-j['ready_ns'])/1e6 for j in raw['requests']
                     if 'dpu_start_ns' in j]
    score['_adopted_slack']=[(j['cutoff_ns']-j['adoption_upper_ns'])/1e6 for j in raw['requests']
                             if j['status']=='adopted']
    contacts={}
    for event in score.get('bar_events',[]):
        v=event['vehicle']
        if v in contacts or not tracks.get(v):
            continue
        lane=tracks[v]
        stamp=event['sim_ns']
        k=bisect_left(lane,stamp,key=lambda p:p['sim_ns'])
        if 0<k<len(lane):
            a,b=lane[k-1:k+1]
            delta=b['sim_ns']-a['sim_ns']
            if 0<delta<=100_000_000:
                when=a['host_ns']+(b['host_ns']-a['host_ns'])*(stamp-a['sim_ns'])/delta
                contacts[v]=(event['object_name'],(when-origin)/1e6)
    def ms(job,key):
        return job[key]/1e6 if key in job else None
    score['failed_requests']=[]
    for j in raw['requests']:
        if j['status'] in ('adopted','unused_opportunity'):
            continue
        ready,dispatch=ms(j,'ready_ns'),ms(j,'dispatch_ns')
        pole,collision_ms=contacts.get(j['vehicle'],(None,None))
        score['failed_requests'].append(dict(run=row['id'],tag=j['tag'],vehicle=j['vehicle'],
            release_ms=j['release_ms'],status=j['status'],ready_ms=ready,dispatch_ms=dispatch,
            ready_wait_to_dispatch_ms=dispatch-ready if ready is not None and dispatch is not None else None,
            cutoff_ms=ms(j,'cutoff_ns'),peer_ready=j.get('ready_count'),contact_object=pole,
            estimated_first_contact_ms=collision_ms))
    score['crossings']={f'{v}/{g}':t for (v,g),t in current.items()}
    score['margin_lookup']={f'{v}/{g}':m for (v,g),m in margins.items()}
    return score


def compare(off,on,lane,kind):
    key=f'{lane}/{kind}'
    states=[r.get('states',{}).get(key) for r in (off,on)]
    a,b=states
    pos=vel=attitude=None
    if all(x and 'position' in x for x in states):
        pos=float(np.linalg.norm(np.asarray(a['position'])-b['position']))
        vel=float(np.linalg.norm(np.asarray(a['velocity'])-b['velocity']))
        attitude=float(2*np.degrees(np.arccos(np.clip(abs(np.dot(a['quaternion'],b['quaternion'])),0,1))))
    wind=compared_wind(off.get('wind',{}),on.get('wind',{}))
    def d(old,new):
        return new-old if old is not None and new is not None else None
    commands=[[j for j in r.get('block_adoptions',[]) if j['vehicle']==lane and j['segment']==kind] for r in (off,on)]
    side_keys=[f'{lane}/{g}' for g in (2,3,4)]
    p,q=[r.get('margin_lookup',{}) for r in (off,on)]
    ta,tb=[r.get('crossings',{}) for r in (off,on)]
    deadlines=[min(j['release_ms'] for j in group) for group in commands if group]
    first_delta=min(deadlines,default=float('inf'))
    neighbor={k:d(p[k],q[k]) for k in p.keys()&q.keys() if
              k not in side_keys and k in ta and k in tb and min(ta[k],tb[k])>=first_delta}
    target={g:d(p.get(f'{lane}/{g}'),q.get(f'{lane}/{g}')) for g in (2,3,4)}
    pair_count=sum(j['adopt_ms'] is not None for j in commands[1])
    before=sum(j['lead_ms'] is not None and j['lead_ms']>0 for j in commands[1])
    api=[sum(j.get('api_us') or 0 for j in group) for group in commands]
    onset=off.get('wind',{}).get('steps',[])
    after_wind=a['sample_ns']/1e6>onset[1]['return_ms'] if (
        a and a.get('sample_ns') is not None and len(onset)>1 and onset[1]['vector'][1]) else None
    return dict(off=off['id'],on=on['id'],shape=on['shape'],block=on['block'],condition=on['condition'],
                kind=kind,modes=f"{off['arm']}->{on['arm']}",target=lane,position_gap_m=pos,
                velocity_gap=vel,attitude_gap_deg=attitude,wind_gap_ms=wind,
                strict=bool(pos is not None and pos<=.035 and vel<=.15 and attitude<=3 and wind is not None and wind<=20),
                completed=bool(off.get('finished') and on.get('finished') and off.get('timing') and on.get('timing')),
                contact_change=on.get('contact')!=off.get('contact'),no_contact=on.get('contact') is False and off.get('contact') is False,
                gate2_cm=target[2],gate3_cm=target[3],gate4_cm=target[4],
                action_preceded_gate2=ta.get(side_keys[0],0)>=first_delta and tb.get(side_keys[0],0)>=first_delta,
                fleet_cm=d(off.get('min_cm'),on.get('min_cm')),peer_cm=min(neighbor.values(),default=None),
                bend_cm=d(off.get('bend_cm'),on.get('bend_cm')),dpu_us=d(off.get('dpu_us'),on.get('dpu_us')),
                requested_block_dpu_us=api[1]-api[0],sample_after_first_nonzero_wind=after_wind,
                adopted_off=sum(j['adopt_ms'] is not None for j in commands[0]),adopted_on=pair_count,
                adopted_before_gate=before,ey_m=a.get('ey_m') if a else None,vy_mps=a.get('vy_mps') if a else None,
                tau_s=a.get('tau_s') if a else None,predicted_margin_cm=100*a['margin_m'] if a and 'margin_m' in a else None,
                base_margin_cm=p.get(side_keys[1]))


def difference(old,new):
    return new-old if old is not None and new is not None else None


def flight_pair(a,b):
    strict=paired(a.get('launch',{}),b.get('launch',{}),a['aircraft'])
    wind=compared_wind(a.get('wind',{}),b.get('wind',{}))
    completed=all(r.get('finished',False) and r.get('contact') is False for r in (a,b))
    valid=completed and all(r.get('wind',{}).get('valid',False) for r in (a,b))
    turns=[{(t['vehicle'],t['bend']):t['equivalent_cm'] for t in r.get('turns',[])
            if t.get('equivalent_cm') is not None} for r in (a,b)]
    ta,tb=turns
    common=ta.keys()&tb.keys()
    dpu_pct=100*(b['dpu_us']/a['dpu_us']-1) if a.get('dpu_us') and b.get('dpu_us') is not None else None
    y=dict(block=a['block'],condition=a['condition'],shape=a['shape'],before=a['id'],after=b['id'],
           contrast=f"{b['arm']}-{a['arm']}",valid=valid,complete=completed,
           strict=valid and strict['pass_'] and wind is not None and wind<=20,wind_gap_ms=wind,
           start_matched=len(strict['aircraft']),start_strict_aircraft=sum(x['position_m']<=.035 and
              x['velocity_mps']<=.18 and x['angle_rad']<=.09 for x in strict['aircraft'].values()),
           start_position_max_cm=100*max((v['position_m'] for v in strict['aircraft'].values()),default=0.)
               if strict['aircraft'] else None,
           common_bends=len(common),common_bend_cm=mean(tb[k]-ta[k] for k in sorted(common)) if common else None,
           dpu_pct=dpu_pct,near_equal_api=abs(dpu_pct)<=3 if dpu_pct is not None and completed else None,
           contact_before=a.get('contact'),contact_after=b.get('contact'),
           timing_before=a.get('timing'),timing_after=b.get('timing'),
           both_timing=a.get('timing') is True and b.get('timing') is True)
    for k in ('min_cm','gate3_min_cm','gate3_bottom5_cm','wind_target_min_cm','bend_cm','dpu_us',
              'n_adopted','api_busy_180ms_percent','queue_max_ms','adopt_slack_min_ms'):
        y[k+'_before']=a.get(k)
        y[k+'_after']=b.get(k)
        y[k]=difference(a.get(k),b.get(k))
    return y


def summarize_pairs(rows):
    output={}
    for contrast in sorted({r['contrast'] for r in rows}):
        data=[r for r in rows if r['contrast']==contrast]
        group={}
        for threshold in ('valid','strict'):
            values=[r for r in data if r[threshold] and r['min_cm'] is not None]
            selected={}
            for condition in ('calm','wind+','wind-'):
                q=[r for r in values if r['condition']==condition]
                selected[condition]=statistics([r['min_cm'] for r in q])
                selected[condition]['auxiliary']={k:statistics([r[k] for r in q if r[k] is not None])
                    for k in ('gate3_bottom5_cm','wind_target_min_cm','common_bend_cm','dpu_us','dpu_pct','n_adopted')}
            by_layout={}
            for r in values:
                by_layout.setdefault(r['block'],{})[r['condition']]=r['min_cm']
            gust={k:mean((v['wind+'],v['wind-'])) for k,v in by_layout.items() if {'wind+','wind-'}<=v.keys()}
            selected['wind_layout_mean']=statistics(list(gust.values()))
            selected['wind_minus_calm']=statistics([v-by_layout[k]['calm'] for k,v in gust.items()
                                                     if 'calm' in by_layout[k]])
            selected['incomplete_wind_layouts']=sorted({r['block'] for r in data}-set(gust))
            journal=list(gust.values())
            selected['wind_leave_one_layout_out']=statistics([mean(journal[:i]+journal[i+1:])
                for i in range(len(journal))] if len(journal)>1 else [])
            group[threshold]=selected
        output[contrast]=group
    return output


def distribution(values):
    return dict(n=len(values),p50=float(np.quantile(values,.5)) if values else None,
                p95=float(np.quantile(values,.95)) if values else None,
                p99=float(np.quantile(values,.99)) if values else None,
                maximum=max(values,default=None))


def audit(folder,out):
    out.mkdir(parents=True,exist_ok=True)
    plan=read(folder/'gate3_freeze.json')
    profile=read(folder/'profile/profile.json')
    runs=[run_score(folder,r,profile) for r in plan['rows']]
    for r,entry in zip(runs,plan['rows']):
        r['coverage']=entry.get('coverage',{})
        r['aircraft']=len(entry['case']['vehicles'])
        r['configured_jobs']=sum(not j.get('optional') for j in entry['jobs'])
        if r['aircraft']==45 and r.get('clock_consistent'):
            r['launch']=initial(folder/r['id'])
    emit(out/'per_run.csv',runs,('id','arm','block','shape','condition','position_state','reason','finished','timing',
        'contact','min_cm','gate3_min_cm','gate3_bottom5_cm','bottom9_cm','bend_cm','dpu_us','n_requests','n_inferred',
        'n_adopted','api_busy_180ms_percent','queue_max_ms','adopt_slack_min_ms','adopt_slack_le3ms'))
    emit(out/'per_gate.csv',[g for r in runs for g in r.get('gate_points',[])])
    emit(out/'adoptions.csv',[d for r in runs for d in r.get('block_adoptions',[])])
    actions=[]
    pairs=[]
    interactions=[]
    peer_effects=[]
    allocation_changes=[]
    blocks={}
    for r in runs:
        blocks.setdefault((r['shape'],r['block'],r['condition']),{})[r['arm']]=r
    for (shape,number,condition),block in blocks.items():
        v=next(iter(block.values()))['target']
        for a,b,k in (('00','10','E'),('01','11','E'),('00','01','L'),('10','11','L'),('11','repeat','L')):
            if a in block and b in block:
                actions.append(compare(block[a],block[b],v,k))
        if {'00','10','01','11'}<=block.keys():
            r=dict(shape=shape,block=number,condition=condition,target=v)
            for k in ('min_cm','bend_cm','dpu_us'):
                a,b,c,d=(block[key].get(k) for key in ('00','10','01','11'))
                r[k+'_late_vs_early']=difference(b,c)
                r[k+'_interaction']=d-b-c+a if all(x is not None for x in (a,b,c,d)) else None
            for g in (2,3,4):
                a,b,c,d=(block[key].get('margin_lookup',{}).get(f'{v}/{g}') for key in ('00','10','01','11'))
                r[f'gate{g}_late_vs_early_cm']=difference(b,c)
                r[f'gate{g}_interaction_cm']=d-b-c+a if all(x is not None for x in (a,b,c,d)) else None
            interactions.append(r)
        for a,b in (('Aeq','Bq'),('Aeq','rotate'),('Aeq','Bshort'),('Bq','C5'),('Bq','rotate'),('Bfull','C5-S'),
                    ('Bshort','C5-S'),('Bfull','Bshort'),('Bfull','Eonly'),('Bfull','Lonly'),('Eonly','Lonly')):
            if not {a,b}<=block.keys():
                continue
            before,after=block[a],block[b]
            pair=flight_pair(before,after)
            pairs.append(pair)
            old,new=(r.get('margin_lookup',{}) for r in (before,after))
            for k in sorted(old.keys()&new.keys()):
                v,g=k.split('/')
                peer_effects.append(dict(contrast=pair['contrast'],block=number,condition=condition,
                                         vehicle=v,gate=int(g),before_cm=old[k],after_cm=new[k],
                                         delta_cm=new[k]-old[k],wind_target=v in after['wind_targets']))
            prior,new_jobs=({j['logical_job_id']:j for j in r.get('block_adoptions',[])
                             if j['status']!='unused_opportunity'} for r in (before,after))
            if before.get('block_adoptions') and after.get('block_adoptions'):
                for added,left,right in ((False,prior,new_jobs),(True,new_jobs,prior)):
                    for identity in sorted(left.keys()-right.keys()):
                        j=left[identity]
                        k=j['vehicle']+'/3'
                        allocation_changes.append(dict(contrast=pair['contrast'],block=number,condition=condition,
                            before=before['id'],after=after['id'],direction='added' if added else 'removed',
                            valid_pair=pair['valid'],vehicle=j['vehicle'],segment=j['segment'],
                            job=identity,actual_release_ms=j['release_ms'],dpu_begin_ms=j['dpu_start_ms'],
                            dpu_end_ms=j['dpu_end_ms'],adopt_ms=j['adopt_ms'],lead_ms=j['lead_ms'],
                            dpu_us=j['api_us'],gate3_change_cm=difference(old.get(k),new.get(k))))
    emit(out/'action_effects.csv',actions)
    emit(out/'factorial_effects.csv',interactions)
    emit(out/'flight_pairs.csv',pairs)
    emit(out/'peer_gate_differences.csv',peer_effects)
    emit(out/'allocation_changes.csv',allocation_changes)
    emit(out/'decisions.csv',[dict(run=r['id'],**x) for r in runs for x in r.get('decisions',[])])
    emit(out/'attempts.csv',[dict(run=r['id'],**x) for r in runs for x in r.get('attempts',[])])
    emit(out/'failed_requests.csv',[x for r in runs for x in r.get('failed_requests',[])])
    layers={}
    for arm in sorted({r['arm'] for r in runs}):
        q=[r for r in runs if r['arm']==arm]
        z=[x for r in q for x in r.get('commitments',[])]
        layers[arm]=dict(planned=len(q),completed=sum(r.get('finished') is True for r in q),
            timing=sum(r.get('timing') is True for r in q),contact=sum(r.get('contact') is True for r in q),
            unknown_contact=sum(r.get('contact') is None for r in q),
            observer=Counter(x.get('status','no_status') for r in q for x in r.get('decisions',[])),
            candidate_states=Counter('supported' if x['supported'] else 'uncovered' for r in q
                                     for x in r.get('attempts',[]) if 'supported' in x),
            commit_results=Counter(x.get('status','score_only') for r in q for x in r.get('attempts',[])),
            installed=len(z),both_adopted=sum(len(x['commands'])==2 and
                all(c['adopt_ms'] is not None for c in x['commands']) for x in z),
            both_before_gate=sum(len(x['commands'])==2 and
                all(c['lead_ms'] is not None and c['lead_ms']>0 for c in x['commands']) for x in z),
            decision_us=distribution([v for r in q for v in r.get('batch_us',[])]),
            ready_queue_ms=distribution([v for r in q for v in r.pop('_queue',[])]),
            adopted_slack_ms=distribution([v for r in q for v in r.pop('_adopted_slack',[])]))
    write_json(out/'summary.json',dict(stage=plan['stage'],layers=layers,contrasts=summarize_pairs(pairs)))
    write_json(out/'block_audit.json',dict(runs=runs,actions=actions,pairs=pairs,stage=plan['stage']))
    return runs,actions


def verify_scores(folder,out):
    from .frozen_schedule import open_schedule
    _,rows=open_schedule(folder/'gate3_freeze.json')
    costs=read(folder/'profile/profile.json')['costs']
    fields=('finished','timing','contact','min_cm','bend_cm','dpu_us','gate_points','turns','bar_events')
    comparisons=[]
    for row in rows:
        path=folder/row['id']
        saved=path/'measurement.json'
        if not saved.exists() or not (path/'result.json').exists():
            comparisons.append(dict(run=row['id'],result='no_raw_flight'))
            continue
        truth=flight_score(path,row['case'],costs)
        recorded=read(saved)
        diff=[k for k in fields if truth.get(k)!=recorded.get(k)]
        comparisons.append(dict(run=row['id'],result='mismatch' if diff else 'match',different=';'.join(diff)))
    out.mkdir(parents=True,exist_ok=True)
    emit(out/'score_verification.csv',comparisons)
    if any(x['result']=='mismatch' for x in comparisons):
        raise ValueError(f'saved flight score disagrees with raw log in {folder}')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('action',choices=('historical','audit','verify-scores'))
    parser.add_argument('folder',type=Path)
    parser.add_argument('--output',type=Path)
    a=parser.parse_args()
    if a.action=='historical':
        historical(a.folder)
    elif a.action=='verify-scores':
        verify_scores(a.folder,a.output)
    else:
        audit(a.folder,a.output)
