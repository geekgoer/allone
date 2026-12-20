"""One-flight-at-a-time independent audit of fixed and feedback operations."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import mean, median

import numpy as np

from .admission_trial_identity import reconcile
from .capacity_study import api_intervals, union
from .frozen_schedule import open_schedule
from .fullroute_plan import gates, write_json
from .gate_rescue19 import geometry
from .gate_risk_audit import emit
from .local53_fleet_audit import per_lane, match, next_gate_time
from .parallel48_fleet import ROOT, BUDGET
from .fleet24 import check_calendar
from .phase_capacity_screen import aligned
from .route_gust_audit import wind_evidence
from .run_fullroute import read, track_metrics


MS=1_000_000
SKIP='fleet48_not_committed'


def quantiles(values):
    x=list(values)
    return dict(mean=mean(x),p95=float(np.percentile(x,95)),p99=float(np.percentile(x,99)),maximum=max(x)) if x else {}


def feedback_choice(edge,valid,eta2,eta3,projected,ey,slope,clearance,prior):
    if not valid:return edge in (1,2)
    outward=abs(ey)>.03 and ey*slope>0 and abs(slope)>.08
    risk=outward or (0<eta3<.8 and abs(projected)>clearance-.07)
    if edge<2:return (eta2<=(.83 if prior else .74) and eta3>0) or risk
    return eta3>=(-.38 if prior else -.31) or (eta3>-.52 and risk)


def peak(intervals,ms):
    if not intervals:return 0
    from bisect import bisect_right
    intervals=sorted(intervals); merged=[]
    for a,b in intervals:
        if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:merged.append((a,b))
    starts=[a for a,b in merged]; sums=np.r_[0,np.cumsum([b-a for a,b in merged])]
    def acc(t):
        k=bisect_right(starts,t)-1
        return sums[k]+min(t,merged[k][1])-starts[k] if k>=0 else 0
    w=ms*MS
    return int(max(acc(t+w)-acc(t) for a,b in merged for t in (a,b-w))//1000)


def trial(folder,row,dest):
    p=folder/row['id']; marker=folder/'positions'/f'{row["id"]}.json'
    reg=read(marker) if marker.is_file() else {}
    meta=dict(id=row['id'],block=row['block'],arm=row['arm'],condition=row['condition'],direction=row['direction'],
              gust_batch=row['gust_batch'],slot=row['order'],state=reg.get('state','not_run'),n=row['n'],
              offered=len(row['jobs']),unknown=row['n'])
    needed=('config','result','contact','gates','start_clock','tracks','adoption_wire','wind')
    missing=[f for f in needed if not (p/f'{f}.json').is_file()]
    if missing:return dict(meta,missing=';'.join(missing)),[]
    cfg,raw,contact,actors,start,tracks,wire,wind=(read(p/f'{f}.json') for f in needed)
    origin=start['release_origin_ns']; c=row['case']
    assert cfg['case']==c and cfg['jobs']==row['jobs'] and raw['trial_command_span']==32768 and cfg['budget_us']==raw['budget_us']
    assert raw['fleet48_mode']==c['fleet48_mode']
    journal,issues=reconcile(raw,wire,reg['nonce'],origin,cfg['trial_command_base']); del wire
    dest.mkdir(exist_ok=True,parents=True)
    emit(dest/f'{row["id"]}_identity_issues.csv',issues)
    bad={r['vehicle'] for r in issues}; geometry(c,actors)
    by=defaultdict(list); hits=defaultdict(list); decisions=[]
    requests=raw['requests']; assert len(requests)==len(row['jobs'])
    prior=defaultdict(bool)
    for tag,(j,f) in enumerate(zip(requests,row['jobs'],strict=True),1):
        assert j['tag']==tag and j['wire_id']==cfg['trial_command_base']+tag and j['model']==f['model']
        assert j.get('inferred_model',f['model'])==f['model'] and j['vehicle']==f['vehicle'] and j['release_ms']==f['release_ms']
        if 'fleet48_feedback' in j:
            a=j['fleet48_feedback']; assert 'feedback_edge' in f and bool(a['kept'])==(j['status']!=SKIP)
            assert not a['kept'] or a['commit_ns']<j['release_ns']
            assert a['wanted']==feedback_choice(a['edge'],a['valid'],a['eta2_s'],a['eta3_s'],a['projected_gate3_m'],
                a['ey_m'],a['slope_mps'],c['recovery']['half_width_m'],prior[j['vehicle']])
            prior[j['vehicle']]=a['kept']
            if a['valid']:assert a['sample_server_ns']<=origin+a['seen_ns']+raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
            decisions.append(dict(trial=row['id'],tag=tag,vehicle=j['vehicle'],release_ms=j['release_ms'],
                                  original_route_slot=f['feedback_edge'] in (1,2),status=j['status'],**a))
        if j['status']==SKIP:
            assert 'input_begin_ns' not in j and 'command_send_ns' not in j
        else:by[j['vehicle']].append(j)
    for e in contact['events']:hits[e['vehicle']].append(e)
    if decisions:
        # Replay both complete fixed-order calendars with the same contractual
        # service envelope. This audits admission monotonicity; observed EDF
        # ordering and real delivered deadlines are audited separately below.
        full=check_calendar(row['jobs'],cfg['joint18'],BUDGET)
        elected=check_calendar([f for f,j in zip(row['jobs'],requests,strict=True) if j['status']!=SKIP],cfg['joint18'],BUDGET)
        reference={(x['vehicle'],x['release_us']):x['end_us'] for x in full['rows']}
        violated=[x for x in elected['rows'] if x['end_us']>reference[x['vehicle'],x['release_us']]]
        meta.update(replay_full_slack_us=full['min_slack_us'],replay_elected_slack_us=elected['min_slack_us'],
                    replay_monotonic_violations=len(violated),replay_first_violation=violated[0] if violated else None)
        assert full['feasible'] and elected['feasible'] and not violated
    aircraft=[]; commands=[]
    flags=wind_evidence(wind,dict(Drone2=tracks['Drone2']),origin,row,30)
    gust_start=next((r['return_ms'] for r in flags['steps'] if any(r['vector'])),None)
    for i,v in enumerate(c['vehicles']):
        track=tracks.get(v,[])
        q,cmd=per_lane(c,i,by[v],track,journal[v],hits[v],origin,row['bounds'][v],
                          raw['clock_consistent'] and v not in bad)
        min_gate=None; min_gate_after_wind=None; min_gate_ms=None
        if q['min_cm'] is not None:
            margins=track_metrics([t for t in track if t['host_ns']>=origin],c,i,None)['margin_by_gate_m']
            finite=[(m,k) for k,m in enumerate(margins,1) if m is not None]
            if finite:
                _,min_gate=min(finite)
                min_gate_ms=next_gate_time(track,list(gates(c,i))[min_gate-1],origin)
                min_gate_after_wind=min_gate_ms>=gust_start if min_gate_ms is not None and gust_start is not None else None
        snap=aligned(track,origin)
        last_before_contact=max((x for x in cmd if x['adopt_ms'] is not None and q['contact_lo_ms'] is not None and
                                 x['adopt_ms']<=q['contact_lo_ms']),key=lambda x:x['adopt_ms'],default={})
        aircraft.append(dict(q,id=row['id'],block=row['block'],arm=row['arm'],condition=row['condition'],
                             initial=snap,gust_target=row['shifts_ms'][i]==(row['gust_batch']-4)*1650,
                             min_gate=min_gate,min_gate_ms=min_gate_ms,min_gate_after_wind=min_gate_after_wind,
                             last_precontact_tag=last_before_contact.get('tag'),last_precontact_model=last_before_contact.get('model'),
                             last_precontact_adopt_ms=last_before_contact.get('adopt_ms')))
        commands.extend(cmd)
    command_lanes=defaultdict(dict)
    for x in commands:command_lanes[x['vehicle']][x['tag']]=x
    evidence_by_vehicle={a['vehicle']:a for a in aircraft}
    for d in decisions:
        same=command_lanes[d['vehicle']]
        base=[x for x in same.values() if x['role']=='base' and x['release_ms']>d['release_ms']][:2]
        command=same.get(d['tag'],{}); state=evidence_by_vehicle[d['vehicle']]
        adoption=command.get('adopt_ms'); gate=state['gate3_ms']
        d.update(adopted=bool(command.get('on_time')),model=command.get('model'),adopt_ms=adoption,
                 before_gate3=(adoption<gate) if adoption is not None and gate is not None else None,
                 gate3_ms=gate,first_rod=state['first_rod'],third_cm=state['third_cm'],
                 next_two=[dict(tag=x['tag'],on_time=x['on_time'],adopt_ms=x['adopt_ms']) for x in base])
    emit(dest/f'{row["id"]}_feedback.csv',decisions);emit(dest/f'{row["id"]}_commands.csv',commands)
    intervals=[t for j in requests for t in api_intervals(j)]
    assert sum(j['api_us'] for j in commands)==raw['dpu_us']
    all_clean=all(a['clean_finish'] is True for a in aircraft)
    worst=min((a for a in aircraft if a['min_cm'] is not None),key=lambda a:a['min_cm'],default={})
    gust_margins=[a['third_cm'] for a in aircraft if a['gust_target'] and a['third_cm'] is not None and
                  gust_start is not None and a['gate3_ms'] is not None and a['gate3_ms']>=gust_start]
    observed_bends=[a['bend_cm'] for a in aircraft if a['bend_cm'] is not None]
    team_result=('clean' if all_clean else 'failed' if any(a['contact'] is True or a['clean_finish'] is False
                                                         for a in aircraft) else 'unknown')
    meta.update(unknown=sum(not a['known'] for a in aircraft),contact=sum(a['contact'] is True for a in aircraft),
                clean=sum(a['clean_finish'] is True for a in aircraft),gaps_over250=sum(a['max_gap_ms']>250 for a in aircraft),
                incomplete_no_contact=sum(a['known'] and a['contact'] is False and a['clean_finish'] is False for a in aircraft),
                max_gap_ms=max(a['max_gap_ms'] for a in aircraft),max_miss_streak=max(a['max_miss_streak'] for a in aircraft),
                ordered_gates=sum(a['ordered_gates'] for a in aircraft),all_clean=all_clean,team_result=team_result,
                committed=len(commands),on_time=sum(x['on_time'] for x in commands),
                base_on_time=sum(x['on_time'] and x['role']=='base' for x in commands),base_planned=sum(j['study_role']=='base' for j in row['jobs']),
                extra_on_time=sum(x['on_time'] and x['role']=='inserted' for x in commands),
                all_on_time=all(x['on_time'] for x in commands),api_us=raw['dpu_us'],service_us=sum(x['ps_service_us'] for x in commands),
                peak53=peak(intervals,53),peak106=peak(intervals,106),peak180=peak(intervals,180),
                queue_ms=quantiles(x['dpu_start_ms']-x['ready_ms'] for x in commands if x['dpu_start_ms'] is not None),
                adoption_ms=quantiles(x['adopt_ms']-x['sample_ms'] for x in commands if x['adopt_ms'] is not None and x['sample_ms'] is not None),
                feedback_cpu_us=quantiles(d['cpu_us'] for d in decisions),feedback_lock_us=quantiles(d['lock_us'] for d in decisions),
                feedback_total_us=quantiles((d['commit_ns']-d['at_ns'])/1000 for d in decisions),
                handoff_ms=quantiles((j['command_send_ns']-j['dpu_done_ns'])/MS for j in requests if 'dpu_done_ns' in j and 'command_send_ns' in j),
                edges=len(decisions),new_edges=sum(d['kept'] and not d['original_route_slot'] for d in decisions),
                new_adopted=sum(d['adopted'] and not d['original_route_slot'] for d in decisions),
                new_before_gate3=sum(d['adopted'] and d['before_gate3'] is True and not d['original_route_slot'] for d in decisions),
                removed_edges=sum(not d['kept'] and d['original_route_slot'] for d in decisions),
                edge_valid=sum(d['valid'] for d in decisions),edge_kept=sum(d['kept'] for d in decisions),
                edge_adopted=sum(d['adopted'] for d in decisions),
                edge_next2_pass=sum(d['kept'] and len(d['next_two'])==2 and all(e['on_time'] for e in d['next_two']) for d in decisions),
                rejected=sum(d['wanted'] and not d['kept'] for d in decisions),wind_valid=flags['valid'],wind_lag_ms=flags['max_error_ms'],
                wind_world=flags['steps'],clock_width_us=(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])/1000,
                min_cm=min(a['min_cm'] for a in aircraft) if all(a['min_cm'] is not None for a in aircraft) else None,
                min_observed_cm=worst.get('min_cm'),min_vehicle=worst.get('vehicle'),min_gate=worst.get('min_gate'),
                min_gate_after_wind=worst.get('min_gate_after_wind'),gust_third_min_cm=min(gust_margins,default=None),
                gust_third_n=len(gust_margins),bend_cm=mean(observed_bends) if len(observed_bends)==row['n'] else None,
                observed_bend_cm=mean(observed_bends) if observed_bends else None,observed_bend_n=len(observed_bends),
                statuses=dict(Counter(j['status'] for j in requests)),models=dict(Counter(j.get('inferred_model') for j in requests if 'inferred_model' in j)))
    return meta,aircraft


def select(root,meta,aircraft,tables):
    scores={}
    for arm,grid in tables.items():
        r=[x for x in meta if x['arm']==arm]
        if not r or any('api_us' not in x for x in r):continue
        q=[x for x in aircraft if x['arm']==arm]
        scores[arm]=(sum(x['all_clean'] and x['all_on_time'] for x in r),sum(x['all_clean'] for x in r),
                     sum(x['clean'] for x in r),-sum(x['contact'] for x in r),-sum(x['gaps_over250'] for x in r),
                     min((x['min_cm'] for x in q if x['min_cm'] is not None),default=-100.),
                     -mean([x['bend_cm'] for x in q if x['bend_cm'] is not None] or [1000]),-mean(x['api_us'] for x in r))
    if not scores:raise ValueError('No complete development comparison')
    online=mean(x['api_us'] for x in meta if x['arm']=='C' and 'api_us' in x)
    best=max(scores,key=scores.get); near=[a for a,s in scores.items() if abs(-s[-1]-online)<=.03*online]
    equal=max(near,key=scores.get) if near else min(scores,key=lambda a:abs(-scores[a][-1]-online))
    write_json(root/'fleet48/selected.json',dict(main=tables[best],equal=tables[equal],main_arm=best,equal_arm=equal,
        near_cost=near,online_development_api_us=online,scores=scores))


def compare_supplement(dest,meta,aircraft):
    base=dest.parent/'formal'
    if not (base/'formal_trials.csv').exists():return
    def load(name):
        with (base/name).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))
    index={(int(x['block']),x['condition'],x['arm']):x for x in load('formal_trials.csv')}
    fleet=load('formal_aircraft.csv'); pairs=[]
    for r in meta:
        for key in ('A','C'):
            a=index.get((r['block'],r['condition'],key),{})
            z=dict(block=r['block'],condition=r['condition'],reference=a.get('id'),candidate=r['id'],
                   reference_arm=key,candidate_arm=r['arm'])
            if a.get('api_us') and r.get('api_us') is not None:
                z.update({f'delta_{n}':r[n]-float(a[n]) if a.get(n) and r.get(n) is not None else None for n in
                    ('api_us','clean','contact','on_time','min_cm','gust_third_min_cm','peak106')})
                cr={x['vehicle']:x for x in aircraft if x['id']==r['id']}
                bend=[cr[x['vehicle']]['bend_cm']-float(x['bend_cm']) for x in fleet if x['id']==a['id'] and
                      x['clean_finish']=='True' and x['bend_cm'] and cr[x['vehicle']]['clean_finish'] and cr[x['vehicle']]['bend_cm'] is not None]
                z.update(reference_clean=a['all_clean']=='True',candidate_clean=r['all_clean'],
                         wind_valid=a['wind_valid']=='True' and r['wind_valid'],
                         common_bend_lanes=len(bend),delta_common_bend_cm=mean(bend) if bend else None)
            pairs.append(z)
    emit(dest/'supplement_pairs.csv',pairs)


def run(root,stage,dest,selection=None):
    folder=root/'fleet48'/stage; _,rows=open_schedule(folder/'gate3_freeze.json')
    dest.mkdir(parents=True,exist_ok=True)
    meta=[]; aircraft=[]
    for r in rows:
        m,a=trial(folder,r,dest/'per_trial'); meta.append(m); aircraft.extend(a)
        print(r['id'],m.get('clean'),m.get('contact'),m.get('on_time'),m.get('new_adopted'),flush=True)
    emit(dest/f'{stage}_trials.csv',meta); emit(dest/f'{stage}_aircraft.csv',aircraft)
    if selection:select(root,meta,aircraft,read(selection)['tables'])
    if stage=='supplement':compare_supplement(dest,meta,aircraft)
    if stage=='formal':
        pairs=[]; peers=[]; contacts=[]
        for block in range(1,7):
            for wind in (False,True):
                subset=[x for x in meta if x['block']==block and (x['condition']!='calm')==wind]
                a=next(x for x in subset if x['arm']=='A'); c=next(x for x in subset if x['arm']=='C')
                row=dict(block=block,condition=a['condition'],static=a['id'],online=c['id'])
                if 'api_us' in a and 'api_us' in c:
                    for k in ('api_us','clean','contact','on_time','min_cm','bend_cm','gaps_over250','ordered_gates','peak53','peak106','peak180',
                              'gust_third_min_cm'):
                        row['delta_'+k]=c[k]-a[k] if a.get(k) is not None and c.get(k) is not None else None
                    row.update(both_timing=a['all_on_time'] and c['all_on_time'],static_clean=a['all_clean'],online_clean=c['all_clean'],
                               near_cost=abs(row['delta_api_us'])<=.03*a['api_us'],wind_valid=a['wind_valid'] and c['wind_valid'],
                               online_new_adopted=c['new_adopted'],online_removed=c['removed_edges'],
                               static_team=a['team_result'],online_team=c['team_result'])
                    b={x['vehicle']:x for x in aircraft if x['id']==c['id']}
                    cp=[]
                    for x in (x for x in aircraft if x['id']==a['id']):
                        y=b[x['vehicle']]; both=x['clean_finish'] and y['clean_finish']
                        initial=match(x['initial'],y['initial'])
                        if both and x['bend_cm'] is not None and y['bend_cm'] is not None:
                            cp.append(y['bend_cm']-x['bend_cm'])
                        peers.append(dict(block=block,condition=a['condition'],vehicle=x['vehicle'],static=a['id'],online=c['id'],
                            static_clean=x['clean_finish'],online_clean=y['clean_finish'],static_contact=x['contact'],online_contact=y['contact'],
                            initial=initial,gust_target=x['gust_target'],
                            delta_min_cm=y['min_cm']-x['min_cm'] if both else None,
                            delta_bend_cm=y['bend_cm']-x['bend_cm'] if both and x['bend_cm'] is not None and y['bend_cm'] is not None else None))
                        if x['contact'] or y['contact']:
                            fields=('first_rod','contact_lo_ms','contact_hi_ms','precontact_miss_tag','last_precontact_tag',
                                    'last_precontact_adopt_ms','gate3_ms','third_cm','gate3_lead_360_adopted',
                                    'difficult_on_time','clean_finish','base_max_gap_ms')
                            contacts.append(dict(block=block,condition=a['condition'],vehicle=x['vehicle'],static=a['id'],online=c['id'],
                                initial_match=initial,**{f'{arm}_{k}':v[k] for arm,v in (('A',x),('C',y)) for k in fields}))
                    row.update(common_bend_lanes=len(cp),delta_common_bend_cm=mean(cp) if cp else None)
                pairs.append(row)
        emit(dest/'formal_pairs.csv',pairs); emit(dest/'formal_aircraft_pairs.csv',peers)
        emit(dest/'formal_contacts.csv',contacts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage'); p.add_argument('root',type=Path,nargs='?',default=ROOT)
    p.add_argument('--dest',type=Path); p.add_argument('--candidate-tables',type=Path)
    a=p.parse_args(); run(a.root,a.stage,a.dest or a.root/'analysis'/a.stage,a.candidate_tables)
