"""Recompute 45-aircraft release identities, actual adoption, wind and paired flight scores."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
import csv
from pathlib import Path
from statistics import mean, median

from .elastic45 import BUDGET, N, bend_jobs
from .elastic45_report import device_pressure, genuine_crossings, ordered_check
from .elastic45_replay import Calendar
from .fleet24_report import flight
from .fullroute_plan import reference, write_json
from .gust45 import PREVIOUS, compared_wind, job_key, logged_proposals, route_jobs, thresholds, wind_measure
from .large_pool_equal_audit import common_prefix
from .model16_flights import bucket
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_audit import paired, statistics


def same_adoption(j,event,origin):
    return (j.get('inferred_model')==16 and event and event.get('accepted') and event.get('adopted_ns') and
            event['previous']==j.get('sample_adopted_id') and event['expires_ns']==origin+j['cutoff_ns'] and
            origin+j['release_ns']<=event['received_ns']<=event['taken_ns']<=event['adopted_ns'])


def journal(folder):
    books=read(folder/'adoption_audit.json')
    return {v:{e['id']:e for e in a.get('events',[]) if e.get('accepted') and e.get('adopted_ns')}
            for v,a in books.items()}


def historical(out,prior):
    audited=read(prior/'audit.json')
    summary=read(prior/'comparison_summary.json')
    pressure=read(prior/'device_window_pressure.json')
    cases=[]; added=[]; growth=[]
    for name,flight_ in audited['trials'].items():
        if not name.endswith('_C1') or not (prior/name/'result.json').exists():continue
        path=prior/name
        raw=read(path/'result.json');case=read(path/'config.json')['case']
        base={job_key(j) for j in bend_jobs(case,720,'B')}
        options=route_jobs(case)
        adopted=journal(path); rows=raw['requests']
        arm=dict(id=name,groups=sum('rate_group' in j for j in rows),
                 protected=sum(j.get('rate_selection')=='protected' for j in rows),
                 B=len(base),C2_uncovered=sum(j.get('rate_role')=='candidate' for j in options),
                 shared_midpoints=sum(j.get('rate_role')=='protected' for j in options),
                 shaft=case['shape'], direction=case['direction'])
        cases.append(arm)
        for j in rows:
            p=j.get('rate_proposal')
            if p and name.startswith('formal_'):growth.append(dict(id=name,tag=j['tag'],growth_cm=p['growth_m']*100))
            if j.get('rate_selection')!='installed':continue
            ev=adopted[j['vehicle']].get(j['tag']); origin=raw['server_origin_ns']
            added.append(dict(id=name,key=job_key(j),tag=j['tag'],overlap_B=job_key(j) in base,
                              actual_adoption_ms=(ev['adopted_ns']-origin)/1e6 if same_adoption(j,ev,origin) else None))
    formal_at=[s for s in cases if s['id'].startswith('formal_')]
    strict=summary['formal']['C1-Aeq']['matched_complete']
    old_B=[(k,v['rolling_180']) for k,v in pressure.items() if k.startswith('formal') and k.endswith('_B')]
    write_json(out/'old_recheck.json',dict(cases=cases,extra=added,strict_C1_Aeq=strict,
        strict_C1_B=summary['formal']['C1-B']['matched_complete'],
        formal_state_scores=len(growth),formal_rate_batches=sum(s['groups'] for s in formal_at),
        max_growth=max(growth,key=lambda r:r['growth_cm']),
        original_growth_threshold_cm=.08*(.015*2030/100/.75)**.5*100,
        B_rolling_peak=max(old_B,key=lambda x:x[1]['api_ms']),source_sha=digest(prior/'audit.json')))


def runtime_checks(jobs,case,raw,profile):
    releases=[j['release_ms']*1000 for j in jobs]
    active=[not j.get('optional') for j in jobs]
    data=raw['requests']
    full_checks=[]; versions=set(); keys=set()
    service=profile['costs']['16']['service_us']+80
    api=profile['costs']['16']['api_us']
    origin=raw['server_origin_ns']
    groups=sorted(((j,g) for j in data if (g:=j.get('rate_group'))),key=lambda v:v[1]['started_ns'])
    freeze={bucket(j['release_ms']):g['frozen_ns'] for j,g in groups}
    required_growth=case['rate_elastic']['require_growth']
    for spec,j in zip(jobs,data):
        if 'rate_proposal' not in j:continue
        p=j['rate_proposal']; w=data[p['anchor']-1]; li=case['layouts'][j['worker']]
        h=(p['forecast_release_ns']-p['sample_ns'])/1e9
        x,y,_=p['position'];vx,vy,_=p['velocity'];x0=reference(li,0)[0]
        ey=y-reference(li,(x-x0)/5)[1];f=y+vy*h-reference(li,(x+vx*h-x0)/5)[1]
        bound=spec['rate_bound_m'];value=max(0.,abs(f)-bound)/(api/1000) if bound>=0 and h>0 and (
            not required_growth or abs(f)>abs(ey)) else 0.
        if max(abs(p['ey_m']-ey),abs(p['predicted_ey_m']-f),abs(value-p['gain']))>1e-6 or p['state_tag']!=w['tag'] or (
                w['vehicle']!=j['vehicle'] or w['release_ms']+90!=j['release_ms']):
            raise ValueError(f"inconsistent visible state for {raw['trial_id']} #{j['tag']}")
        versions.add((j['tag'],p['state_tag']))
    for first,g in groups:
        ranked=[data[tag-1] for tag in g['eligible']]
        if ranked!=sorted(ranked,key=lambda j:(-j['rate_proposal']['gain'],j['release_ms'],j['tag'])):
            raise ValueError('unexpected ordering')
        for j in ranked:
            p=j['rate_proposal']; idx=j['tag']-1
            if not ((j['tag'],p['anchor']) in versions and p['gain']>0 and
                    p['visible_ns']<=g['frozen_ns']==freeze[bucket(j['release_ms'])] and
                    p['sample_latest_ns']<=g['frozen_ns'] and g['started_ns']-p['sample_ns']<=36_000_000):
                raise ValueError('selected a state unavailable at freeze')
            detail=j.get('rate_check')
            if not detail:continue
            cursor=detail['cursor']-1
            fail=ordered_check(active,releases,idx,cursor,detail['begin_us'],service)
            status=j['rate_selection']
            if status=='installed':
                key=(j['vehicle'],j['rate_gate'])
                if not case['rate_elastic']['gust_enable'] or fail is not None or key in keys or len(keys)>=90 or (
                        detail['commit_ns']+1e6>=j['release_ns'] or detail['commit_ns']-p['sample_ns']>36e6 or
                        detail['checked']>128):
                    raise ValueError(f"unsafe local acceptance: {raw['trial_id']} #{j['tag']}")
                keys.add(key);active[idx]=True
            if status=='calendar_rejected' and fail!=detail['end']:raise ValueError('calendar rejection does not match full scan')
            impacted=sorted({data[k]['vehicle'] for k in range(cursor,cursor+detail['checked']) if active[k]})
            full_checks.append(dict(tag=j['tag'],status=status,full_failure=fail,affected_scan=impacted,**detail))
        if sum(active)>6389 or sum(active)*api>BUDGET:raise ValueError('budget disagreement')
    if sum(j.get('rate_selection')=='installed' for j in data)!=len(keys):raise ValueError('unmatched installation')
    return dict(full_checks=full_checks,scored=len(versions),decision_us=[g['elapsed_us'] for _,g in groups])


def timeline(out,row,profile=None):
    path=out/row['id']
    ids=('config.json','result.json','adoption_audit.json','start_clock.json','tracks.json','contact.json','gates.json')
    wind=wind_measure(path,row)
    if not all((path/n).exists() for n in ids):
        problem=read(path/'failure.json') if (path/'failure.json').exists() else None
        return dict(id=row['id'],wind=wind,reason=problem,started=(path/'start_clock.json').exists())
    profile=profile or read(out/'profile/profile.json')
    cfg=read(path/'config.json');raw=read(path/'result.json');launch=read(path/'start_clock.json')
    c=cfg['case'];jobs=cfg['jobs']; origin=raw['server_origin_ns']; arm=row['arm']
    if cfg['trial_id']!=raw['trial_id'] or launch['trial_id']!=raw['trial_id'] or origin!=launch['release_origin_ns'] or (
            cfg['trial_id']!=row['id'] or len(jobs)!=len(raw['requests'])):
        raise ValueError(f'incorrect trial identity for {path}')
    source_case=row['case']
    for k in ('layouts','bends','vehicles','initial_offsets','gate_times'):
        if c[k]!=source_case[k]:raise ValueError(f'flight geometry changed in {path}')
    if 'wind' in cfg or 'targets' in c or 'direction' in cfg['joint18']:raise ValueError('private wind script leaked to PS')
    base={job_key(j) for j in bend_jobs(c,720,'B')}
    plan={job_key(j) for j in jobs if not j.get('optional')}
    if arm in ('B','C2') and plan!=base:raise ValueError('mandatory route table differs')
    data=raw['requests'];planned_order=[job_key(j) for j in jobs];observed_order=[job_key(j) for j in data]
    if planned_order!=observed_order or any(j.get('inferred_model',16)!=16 for j in data):
        raise ValueError('board requests changed the frozen table or model')
    schedule=sorted((j for j in data if 'dpu_start_ns' in j),key=lambda j:j['dispatch_ns'])
    if any(a['tag']>=b['tag'] for a,b in zip(schedule,schedule[1:])):raise ValueError('changed DPU order')
    cal=runtime_checks(jobs,c,raw,profile) if 'rate_elastic' in c else {}
    s=flight(path,c,dict(row,key=arm,jobs=jobs,budget_us=BUDGET),profile,strict_adoption=False)
    if 'flow' not in s:return dict(s,started=True,wind=wind)
    if s.get('unmatched_adoptions'):s['finished']=False
    s['actual_gates']=genuine_crossings(s,c['body_plus_margin_m'])
    books=journal(path); margin={(g['vehicle'],g['gate']):g['cm'] for g in s['gate_points']}
    waves=wind.get('steps',[]); on=waves[1]['return_ms'] if len(waves)>1 else None
    unique=[]; planned_failure=[]
    span=(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])/1e6
    groups={bucket(j['release_ms']):j['rate_group'] for j in data if 'rate_group' in j}
    for j in data:
        selected=j.get('rate_selection')=='installed' if arm=='C2' else arm=='B+' and job_key(j) in plan-base
        if not selected:
            if job_key(j) in plan and j['status']!='adopted':planned_failure.append(j)
            continue
        if job_key(j) in base:raise ValueError('reported ordinary B update as an extra')
        v=j['vehicle'];gate=j['rate_gate'];ev=books.get(v,{}).get(j['tag'])
        applied=(ev['adopted_ns']-origin)/1e6 if same_adoption(j,ev,origin) else None
        adopted=applied is not None and j.get('adoption_upper_ns',1e30)<=j['cutoff_ns']
        pass_ms=s['flow']['gate_windows'][v][str(gate)]['crossing_ms']
        diff=pass_ms-applied if pass_ms is not None and applied is not None else None
        region=None
        if diff is not None:
            region='uncertain' if any(abs(diff-l)<=span for l in (0,90,180)) else (
                'before_180' if diff>180 else 'before_90_180' if diff>90 else 'before_0_90' if diff>0 else 'after_gate')
        group=groups.get(bucket(j['release_ms']),{})
        unique.append(dict(vehicle=v,gate=gate,release_ms=j['release_ms'],tag=j['tag'],key=job_key(j),
            status=j['status'],adopted=adopted,adopt_ms=applied,gate_ms=pass_ms,lead_ms=diff,lead_band=region,
            before_target=bool(adopted and diff is not None and diff>span),target_member=v in row['targets'] and gate==2,
            after_wind=applied>on if applied is not None and on is not None else None,
            proposal=j.get('rate_proposal'),check=j.get('rate_check'),freeze_ns=group.get('frozen_ns'),
            ready_ns=j.get('ready_ns'),dpu_start_ns=j.get('dpu_start_ns'),dpu_done_ns=j.get('dpu_done_ns'),
            received_ns=ev['received_ns']-origin if applied is not None else None,
            receipt_ns=j.get('receipt_ns'),rates=j.get('command_rates_throttle'),
            own_clearance_cm=margin.get((v,gate)),api_us=j.get('dpu_run_us',0)))
    target=[(v,margin.get((v,2))) for v in row['targets']]
    m=min((x[1],x[0]) for x in target) if all(x is not None for _,x in target) else (None,None)
    target_after=all((t:=s['flow']['gate_windows'][v]['2']['crossing_ms']) is not None and t>on
                     for v in row['targets']) if on is not None else False
    s.update(id=row['id'],wind=wind,started=True,unique=unique,plan_size=len(plan),origin_ns=origin,
             first_committed_issue=planned_failure[0] if planned_failure else None,calendar=cal,
             target_min=m[0],target_worst=m[1],target=target,target_after=target_after,
           statuses=dict(Counter(j['rate_selection'] for j in data if 'rate_selection' in j)),
             worst_gate=min(s['gate_points'],key=lambda j:j['cm'],default=None),
             peer_min=min((y for (v,k),y in margin.items() if v not in row['targets']),default=None))
    return s


def compare(out,a,b,src,dst):
    s,t=src,dst
    wgap=compared_wind(s.get('wind',{}),t.get('wind',{}))
    initial=paired(s.get('initial',{}),t.get('initial',{}),N)
    ok=bool(s.get('finished') and t.get('finished'))
    wind_ok=wgap is not None and wgap<=20 and s.get('target_after') and t.get('target_after')
    strict=ok and initial['pass_'] and wind_ok
    shared=common_prefix(out,[(a,s),(b,t)]) if not ok else None
    def diff(k):
        return t[k]-s[k] if s.get(k) is not None and t.get(k) is not None else None

    g1={(g['vehicle'],g['gate']):g['cm'] for g in s.get('gate_points',[])}
    g2={(g['vehicle'],g['gate']):g['cm'] for g in t.get('gate_points',[])}
    peers=[]
    for v in sorted(s.get('initial',{}).keys()&t.get('initial',{}).keys()):
        left=[(m,k) for (a0,k),m in g1.items() if a0==v];right=[(m,k) for (a0,k),m in g2.items() if a0==v]
        if left and right:
            l,lg=min(left);r,rg=min(right)
            peers.append(dict(vehicle=v,baseline=l,trial=r,diff_cm=r-l,gate_before=lg,gate_after=rg))
    peers.sort(key=lambda p:p['diff_cm'])
    targets={v for v,m in s.get('target',[])}
    target={v:g2[v,2]-g1[v,2] for v in sorted(targets) if (v,2) in g1 and (v,2) in g2}
    before={tuple(j['key']) for j in s.get('unique',[]) if j['adopt_ms'] is not None and j['after_wind'] is False}
    after={tuple(j['key']) for j in t.get('unique',[]) if j['adopt_ms'] is not None and j['after_wind'] is False}
    ex=[list(j) for j in sorted(before^after)]
    bends=[{(g['vehicle'],g['bend']):g['equivalent_cm'] for g in x.get('turns',[]) if 'equivalent_cm' in g} for x in (s,t)]
    overlap=bends[0].keys()&bends[1].keys()
    counts=[sum(j['adopted'] for j in x.get('unique',[])) for x in (s,t)]
    cost=[sum(j['api_us'] for j in x.get('unique',[])) for x in (s,t)]
    cost_rel=diff('dpu_us')/s['dpu_us'] if ok and s.get('dpu_us') else None
    return dict(baseline=a,trial=b,finished=ok,strict=strict,initial=initial,wind_valid=bool(wind_ok),wind_gap_ms=wgap,
                full_prefix=shared,bend_common_count=len(overlap),bend_common=mean(bends[1][k]-bends[0][k] for k in overlap) if overlap else None,
                deltas={k:diff(k) for k in ('target_min','min_cm','bend_cm','dpu_us','peer_min','actual_gates','on_time')},
                relative_cost=cost_rel,target_deltas=target,target_mean=mean(target.values()) if len(target)==15 else None,
                worst_target=[s.get('target_worst'),t.get('target_worst')],peers=peers,prewind_unique_difference=ex,
                added_counts=counts,added_api_us=cost,
                near_extra_match=(abs(counts[1]-counts[0])<=max(1,max(counts)*.10) and cost_rel is not None and abs(cost_rel)<=.03))


def write_tables(out,records,pairs):
    def emit(stem,header,rows):
        with (out/(stem+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(header);writer.writerows(rows)
    cols=('id','stage','condition','arm','started','finished','contact','actual_gates','planned','on_time','min_cm',
          'bend_cm','target_min','peer_min','dpu_us','plan_size','target_worst','target_after','reason')
    emit('逐场表',cols+('wind_valid','unique_installed','unique_on_time','worst_gate'),
         ([s.get(k) for k in cols]+[s.get('wind',{}).get('valid'),len(s.get('unique',[])),
           sum(j['adopted'] for j in s.get('unique',[])),s.get('worst_gate')] for s in records.values()))
    cols=('vehicle','gate','release_ms','tag','adopted','adopt_ms','gate_ms','lead_band','before_target',
          'target_member','after_wind','status','api_us','received_ns','receipt_ns')
    emit('现场独有命令',('trial',)+cols,([name]+[j.get(k) for k in cols] for name,r in records.items() if r['arm']=='C2' for j in r.get('unique',[])))
    emit('逐机逐门',('trial','vehicle','gate','clearance_cm','target_member'),
         ((name,g['vehicle'],g['gate'],g['cm'],g['gate']==2 and g['vehicle'] in s['targets'])
          for name,s in records.items() for g in s.get('gate_points',[])))
    cols=('baseline','trial','block','condition','strict','finished','wind_gap_ms','target_mean','bend_common_count','bend_common','relative_cost')
    delta=('target_min','min_cm','bend_cm','dpu_us','peer_min','actual_gates','on_time')
    emit('逐对表',('comparison',)+cols+delta+('prewind_unique','worst_peer','added_calls','added_api_us'),
         ([label]+[p[k] for k in cols]+[p['deltas'][k] for k in delta]+
          [p['prewind_unique_difference'],p['peers'][:3],p['added_counts'],p['added_api_us']]
          for label,rows in pairs.items() for p in rows))


def startup_diagnosis(out):
    reports=[]
    for path in sorted(out.glob('technical_*_audit.json')):
        for block,p in enumerate(read(path),1):
            distances=p['starts']['aircraft']
            records=[]
            for clock,frames in zip(p['clocks'],p['frames']):
                if clock is None:
                    records.append(None)
                    continue
                origin=clock['release_origin_ns']
                first={v:(n['host_ns']-origin)/1e6 for v,r in frames.items()
                       if r and (n:=next((j for j in r if j['position'][0]>r[0]['position'][0]+.002),None))}
                before=[[j for j in lane if j['host_ns']<=origin] for lane in frames.values()]
                marks=[v[-1]['sim_ns'] for v in before if v]
                records.append(dict(request_ms=(clock['resume_call_ns']-origin)/1e6,
                    return_ms=(clock['resumed_ns']-origin)/1e6,first_motion_sample_ms=statistics(list(first.values())),
                    physical_stamp_before_origin_ns=[min(marks),max(marks)] if marks else None))
            failed=[dict(vehicle=v,**d) for v,d in distances.items() if
                    d['position_m']>.035 or d['velocity_mps']>.18 or d['angle_rad']>.09]
            reports.append(dict(sequence=path.stem,block=block,ids=p['ids'],qualified=p['starts']['pass_'],
                 failed=sorted(failed,key=lambda z:-z['position_m']),paired_planes=len(distances),
                 position_cm=statistics([100*d['position_m'] for d in distances.values()]),
                 velocity_mps=statistics([d['velocity_mps'] for d in distances.values()]),
                 angle_rad=statistics([d['angle_rad'] for d in distances.values()]),clock=records))
    write_json(out/'起点与物理帧诊断.json',reports)


def shadow(out,rows,profile):
    """Leave one recorded calm B flight out; estimate decisions without reflying the aircraft."""
    report={};p=profile['costs']['16'];service=p['service_us']+80
    for row in rows:
        folder=out/row['id']
        if not (folder/'result.json').exists():continue
        bounds,_=thresholds(out,[r for r in rows if r['id']!=row['id']])
        raw=read(folder/'result.json');plan=read(folder/'config.json')['jobs']
        groups={bucket(j['release_ms']):g['frozen_ns'] for j in raw['requests'] if (g:=j.get('rate_group'))}
        cal=Calendar(plan,sum(j.get('rate_role')=='protected' for j in plan),service)
        proposed=[]; admitted=set(); tally=Counter(); checks=[]
        for j,a in logged_proposals(folder):
            b=bounds[j['rate_group_key']].get('bound_m')
            if b is None:tally['unsupported']+=1;continue
            tally['scoreable']+=1
            if not (abs(a['predicted_ey_m'])>b and abs(a['predicted_ey_m'])>abs(a['ey_m'])):continue
            freeze=groups[bucket(j['release_ms'])]//1000
            proposed.append((freeze,-(abs(a['predicted_ey_m'])-b),j['release_ms'],j['tag'],j,a))
        busy_source=[(j['dpu_start_ns']//1000,j['dpu_done_ns']//1000) for j in raw['requests'] if 'dpu_done_ns' in j]
        busy_source.sort(); starts=[a for a,_ in busy_source]
        for time,neg,release,tag,j,a in sorted(proposed):
            key=j['vehicle'],j['rate_gate']
            if key in admitted:status,count='gate_limit',0
            elif len(admitted)>=90:status,count='whole_budget',0
            else:
                cursor=min(tag-1,bisect_right(cal.ends,time))
                busy=max(time,cal.ends[cursor-1] if cursor else 0)
                i=bisect_right(starts,time)-1
                if i>=0 and busy_source[i][1]>time:busy=max(busy,busy_source[i][0]+service)
                status,count=cal.admit(tag-1,cursor,busy)
                if status=='installed':admitted.add(key)
            tally[status]+=1
            checks.append(dict(vehicle=j['vehicle'],gate=j['rate_gate'],release_ms=release,tag=tag,score_m=-neg,
                               freeze_us=time,visible_ns=a['visible_ns'],status=status,checked=count))
        report[row['id']]=dict(calibration_flights=[r['id'] for r in rows if r['id']!=row['id']],
                              counts=dict(tally),proposed=checks)
    write_json(out/'无风资格样本留一回放.json',dict(scope='technical B only; no official calibration, wind, or physical outcome',trials=report))


def audit(out):
    manifests=[p for pattern in ('technical_*_freeze.json','dev_*_freeze.json','formal_freeze.json') for p in sorted(out.glob(pattern))]
    rows={r['id']:r for f in manifests for r in read(f)['rows']}
    profile=read(out/'profile/profile.json')
    records={}
    for name,r in rows.items():
        s=timeline(out,r,profile)
        s.update(arm=r['arm'],stage=name.split('_')[0],condition='gust' if r['direction'] else 'calm',
                 block=r['block'],targets=r['targets'])
        if flow:=s.get('flow'):
            s['device_queue']={k:flow[k] for k in ('calls','max_ready','contended','wait_p95_ms','clock_span_us')}
        for key in ('branches','raw237_by_aircraft','events','flow'):
            s.pop(key,None)
        records[name]=s
    f=out/'formal_freeze.json';pairs={};gust_change={}
    if f.exists():
        grouped={(r['block'],r['condition'],r['arm']):r['id'] for r in read(f)['rows']}
        for label,a,b in (('B-A','A','B'),('B-Aeq','Aeq','B'),('C2-A','A','C2'),('C2-Aeq','Aeq','C2'),
                          ('C2-B','B','C2'),('C2-B+','B+','C2')):
            pairs[label]=[dict(block=i,condition=w,**compare(out,x,y,records[x],records[y]))
                          for i in range(1,7) for w in ('calm','gust')
                          if (x:=grouped.get((i,w,a))) and (y:=grouped.get((i,w,b)))]
        for i in range(1,7):
            r={p['condition']:p for p in pairs['C2-B'] if p['block']==i}
            if len(r)!=2:continue
            cal,gus=r['calm'],r['gust']
            cross=[paired(records[cal[k]].get('initial',{}),records[gus[k]].get('initial',{}),N) for k in ('baseline','trial')]
            ok=all(p['pass_'] for p in cross) and cal['strict'] and gus['strict']
            d=[r[w]['deltas']['target_min'] for w in ('calm','gust')]
            gust_change[i]=dict(qualified=ok,delta_cm=d[1]-d[0] if ok and None not in d else None,cross=cross)
    write_tables(out,records,pairs)
    verdict={label:{w:{selector:{k:statistics([p['deltas'][k] for p in rows if p['condition']==w and p[selector] and p['deltas'][k] is not None])
                         for k in ('target_min','min_cm','bend_cm','dpu_us')} for selector in ('finished','strict')}
                    for w in ('calm','gust')} for label,rows in pairs.items()}
    write_json(out/'audit.json',dict(trials=records,pairs=pairs,gust_interaction=gust_change,summary=verdict))
    startup_diagnosis(out)
    device_pressure(out,('dev_','formal_','retry_','technical_','boundary_'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--previous',type=Path,default=PREVIOUS)
    p.add_argument('--historical',action='store_true')
    p.add_argument('--shadow',action='store_true')
    a=p.parse_args()
    if a.historical:historical(a.output,a.previous)
    elif a.shadow:
        rows=[r for f in sorted(a.output.glob('technical_*_freeze.json')) for r in read(f)['rows']]
        shadow(a.output,rows,read(a.output/'profile/profile.json'))
    else:audit(a.output)
