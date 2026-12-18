"""Frozen three-lane control interventions and independent receipt audit."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import mean

import numpy as np

from .admission_trial_identity import reconcile
from .base19_trials import BUDGET_US, PLUGIN, configure, freeze_campaign
from .fleet24 import check_calendar
from .frozen_schedule import open_schedule
from .fullroute_plan import gates, write_json
from .gate_risk import gate_frame
from .gate_risk_audit import emit
from .phase_capacity_screen import aligned
from .route_gust_audit import wind_evidence
from .run_exit_period import next_gate_time
from .run_fullroute import read, track_metrics
from .run_single_period_contrast import digest
from .seven_trials import MODELS
from .speed_ac_audit import paired
from .turn_score import spatial_score

ROOT=Path('controller_architecture_study/results')
OLD=ROOT/'central_45_risk_lite_20261217_002'
ANCHOR=OLD/'formal/formal_6_minus_A'
DEV=(('B53','M24'),('B53','M22'),('F90','M16'),('F60','M20'),('F57','M21'),('Equal','M23'))
HOLDOUT=((16,-1),(43,0),(66,-1),(43,-1),(92,1),(92,-1))
WINDOW=(8524,9987)


def acceleration(layout):
    peaks=[]
    for seg in layout['segments']:
        poly=np.polynomial.Polynomial(seg['coefficients'][1]).deriv(2)
        dt=seg['duration']
        points=[0.,dt]+[float(x.real) for x in poly.deriv().roots() if abs(x.imag)<1e-9 and 0<x.real<dt]
        peaks.append(max(abs(poly(x)) for x in points))
    return float(max(peaks))


def anchor():
    c=read(ANCHOR/'config.json')['case']; i=c['vehicles'].index('Drone11')
    assert c['initial_phase_ms'][i]==23 and c['initial_offsets'][i]==[-.015,-.025]
    assert c['speed_mps']==5 and (c['route_finish_ms'],c['duration_ms'])==(21600,22140)
    assert abs(acceleration(c['layouts'][i])-4.4)<.01
    assert (round(c['gate_times'][i][1]*1000)-720,round(c['gate_times'][i][2]*1000)+360)==WINDOW
    return c,i


def geometry(case, actors, indices=None):
    by={a['name']:a for a in actors}
    evidence=[]
    for i,v in enumerate(case['vehicles']):
        if indices is not None and i not in indices: continue
        gate=list(gates(case,i))[2]
        lo,hi=(by[f'FullRoute_{v}_3_{side}'] for side in ('left','right'))
        q=np.array(gate.orientation); yaw=2*np.arctan2(q[3],q[0]); axis=np.array([-np.sin(yaw),np.cos(yaw),0.])
        left,right=(np.asarray(a['position']) for a in (lo,hi))
        opening=float((right-left)@axis-lo['actor_scale'][1]-hi['actor_scale'][1])
        peak=acceleration(case['layouts'][i]); assert abs(peak-4.4)<.01
        assert abs(opening-1.620)<.0002 and abs(lo['actor_scale'][1]+hi['actor_scale'][1]-.150)<1e-5
        assert np.linalg.norm((left+right)/2-gate.center-case['offsets'][i])<.0002
        assert all(abs(np.array(a['orientation'])@q)>1-1e-6 and 'static mesh' in a['collision_body'] for a in (lo,hi))
        evidence.append(dict(vehicle=v,opening_m=opening,reference_peak_mps2=peak,bar_width_m=.15,yaw_rad=float(yaw)))
    return evidence


def scene():
    old,i=anchor(); c=deepcopy(old)
    c['vehicles']=['Drone1','Drone2','Drone3']
    for key in ('layouts','bends','gate_times','score_spans_m','initial_offsets','lane_sources'):
        c[key]=[deepcopy(old[key][i]) for _ in range(3)]
    c['offsets']=[[0.,-66.+20*j,0.] for j in range(3)]
    c['gate_widths']={v:{'3':old['gate_widths']['Drone11']['3']} for v in c['vehicles']}
    return c


def lane(action,phi,horizon,window=WINDOW):
    base=list(range(phi,horizon,106)); a=max(t for t in base if t<=window[0]); b=min(t for t in base if t>window[1])
    period=106; model=19
    if action.startswith('F'):
        fields=action[1:].split('/')
        period=int(fields[-1]); model=int(fields[0]) if len(fields)==2 else 19
    if action=='Equal':
        target=len(base)+(b-a)//106
        period=min(range(53,107),key=lambda t:(abs(len(range(a%t,horizon,t))-target),-t))
    if action.startswith(('F','Equal')):
        return [(t,period,model) for t in range(a%period,horizon,period)],a,b
    if action in ('A','A2'):
        return [(t,106,19) for t in base],a,b
    if action.startswith('M'):
        m=int(action[1:]); return [(t,106,m if a<=t<b else 19) for t in base],a,b
    # A non-dividing period is distributed across the full reserved block so
    # the final interval back to the base grid is also legal.
    fields=action[1:].split('/'); p=int(fields[-1]); model=int(fields[0]) if len(fields)==2 else 19
    spans=max(1,round((b-a)/p))
    inner=[a+(b-a)*i//spans for i in range(spans+1)]
    assert all(53<=y-x<=106 for x,y in zip(inner,inner[1:]))
    items=[(t,106,19) for t in base if t<a or t>=b]
    return sorted(items+[(x,y-x,model) for x,y in zip(inner,inner[1:])]),a,b


def make(n,phase,wind,actions,rotation,profile):
    c=scene(); roles=actions[rotation:]+actions[:rotation]
    if n in (1,2): assert len(set(roles))==3
    # Same-phase is primary. If necessary, only a small fixed stagger can
    # alter the base phase. The frozen table explicitly records any change.
    for shift in ((0,0,0),(0,3,6)):
        jobs=[]; bounds={}
        c['initial_phase_ms']=[(phase+d)%106 for d in shift]
        for i,act in enumerate(roles):
            seq,a,b=lane(act,c['initial_phase_ms'][i],c['duration_ms'])
            v=c['vehicles'][i]; bounds[v]=[a,b]
            for t,p,m in seq:
                segment=2*sum(t>=end*1000 for _,end in c['bends'][i])+int(any(begin*1000<=t<end*1000 for begin,end in c['bends'][i]))
                jobs.append(dict(vehicle=v,priority=i,release_ms=t,period_ms=p,model=m,segment=segment,
                                 optional=False,recovery_role='base'))
        jobs.sort(key=lambda j:(j['release_ms'],j['priority']))
        checked=check_calendar(jobs,profile,BUDGET_US)
        if checked['feasible']:break
    else:
        raise ValueError(f'no admissible three-lane configuration at {n}: {checked["reason"]}')
    assert {j['model'] for j in jobs}<=set(MODELS)
    c=configure(c,jobs,65,sigma=False)
    c['recovery'].update(hetero_grid=True,admission=False,half_width_m=.81-c['body_plus_margin_m'])
    wave=[[t,[0.,-wind*v[1] if wind else 0.,0.]] for t,v in read(ANCHOR/'wind.json')['schedule']]
    stage='technical' if n<=2 else 'development' if n<=14 else 'diagnostic' if n<=16 else 'confirmation'
    condition={-1:'wind-',0:'calm',1:'wind+'}[wind]
    return dict(id=f'rescue_{n:02d}',batch=stage,block=n,order=n,condition=condition,arm='triple',case=c,jobs=jobs,
                wind=wave,phase_ms=phase,stagger_ms=shift,roles=dict(zip(c['vehicles'],roles)),bounds=bounds,
                targets=c['vehicles'],inner_width_m=1.620,direction=wind)


def screen_rows(profile,fast=53):
    spec=[(1,23,('A','A2','F53'),0),(2,77,('A','A2','F53'),1)]
    for i,(p,order,base) in enumerate(((23,range(6),0),(77,range(5,-1,-1),1))):
        for k,j in enumerate(order):
            freq,model=DEV[j]
            if fast==60 and freq=='B53': freq='B60'
            spec.append((3+i*6+k,p,('A',freq,model),(j+base)%3))
    return [make(n,p,-1,x,r,profile) for n,p,x,r in spec]


def store(out, row, profile):
    target=out/f'slot_{row["order"]:02d}'
    existing=target/'gate3_freeze.json'
    if existing.is_file():
        _,records=open_schedule(existing); old=next(records)
        if any(old[k]!=row[k] for k in ('case','jobs','roles','wind')):
            raise ValueError(f'frozen slot {row["order"]} differs')
        return
    freeze_campaign(target,[row],row['batch'],profile,out/'runtime/arm_resources/ps_central_admission',
        rescue_source_sha256=digest(Path(__file__)),anchor_configuration_sha256=digest(ANCHOR/'config.json'))


def freeze(out, stage):
    profile=out/'runtime/seven_profile.json'
    board=read(profile)
    assert tuple(board['allowed_models'])==MODELS and board['seven_models']
    cal=read(out/'runtime/width_calibration.json')
    assert cal['engine_named_contacts_verified'] and 1.62 in cal['inner_m']
    assert digest(PLUGIN)==(ROOT/'central_bend_severity_20261210_001/plugin_hash.txt').read_text().strip().lower()
    c,i=anchor()
    evidence=geometry(c,read(ANCHOR/'gates.json'),[i])
    old=read(ANCHOR/'result.json'); origin=read(ANCHOR/'start_clock.json')['release_origin_ns']
    wire,issues=reconcile(old,read(ANCHOR/'adoption_wire.json'),old['trial_id'],origin,read(ANCHOR/'config.json')['trial_command_base'])
    assert not issues and len(old['requests'])==9400 and sum(len(v['events']) for v in wire.values())==9400
    assert all(j['status']=='adopted' and j['inferred_model']==19 for j in old['requests'])
    hits={e['vehicle'] for e in read(ANCHOR/'contact.json')['events'] if '_3_left' in e['object_name']}
    write_json(out/'analysis/anchor.json',dict(path=str(ANCHOR),source_sha256={n:digest(ANCHOR/n) for n in (
        'config.json','wind.json','gates.json','result.json','adoption_wire.json','contact.json')},
        contacts=sorted(hits),geometry=evidence[0],wind=read(ANCHOR/'wind.json')['schedule']))
    technical=screen_rows(board)[:2]
    if stage=='technical':
        for row in technical: store(out,row,profile)
        return
    rows,_,_=audit(out)
    fast=53 if any(r.get('admitted_valid') and r['role']=='F53' for r in rows if r['slot']<=2) else 60
    if stage=='development':
        for row in screen_rows(board,fast)[2:]: store(out,row,profile)
        return
    selection=read(out/'analysis/selection.json')
    if stage=='diagnostic':
        actions=selection['diagnostic_actions']
        if actions:
            for slot,phase in zip((15,16),selection['diagnostic_phases']):
                store(out,make(slot,phase,-1,tuple(actions),slot%3,board),profile)
    elif stage=='confirmation':
        # The diagnostics may have established the first eligible local
        # action. Keep the original development decision separately frozen.
        candidates=[q for q in audit(out)[1] if q['stage']=='diagnostic' and q['action'].startswith(('B','M')) and q['outcome']=='rescue']
        if not selection.get('holdout_action') and candidates:
            selection=deepcopy(selection)
            selection['holdout_action']=candidates[0]['action']
            selection['holdout_basis']='first strict diagnostic rescue'
        if not selection.get('holdout_action'): return
        frozen=out/'analysis/confirmation_selection.json'
        if frozen.exists():
            if read(frozen)!=selection: raise ValueError('confirmation candidate changed')
        else:
            write_json(frozen,selection)
        for n,(p,w) in enumerate(HOLDOUT,17):
            store(out,make(n,p,w,('A',selection['holdout_action'],selection['fixed_action']), (n-17)%3,board),profile)


def crossing_contact(lane,hit,origin):
    if hit is None: return None,None
    t=hit['sim_ns']; x=[s['host_ns'] for s in lane if s['sim_ns']<t]; y=[s['host_ns'] for s in lane if s['sim_ns']>=t]
    return ((max(x)-origin)/1e6 if x else None,(min(y)-origin)/1e6 if y else None)


def path_points(lane,frame,origin,events,contact_hi):
    center,normal,right,*_=frame; result=[]
    for s in lane:
        t=(s['host_ns']-origin)/1e6
        if t<8000 or t>10600 or (contact_hi is not None and t>=contact_hi): continue
        p=np.asarray(s['position'])-center; v=np.asarray(s['velocity']); q=np.asarray(s['quaternion'])
        j=next((e for e in reversed(events) if e['adopted_ms'] is not None and e['adopted_ms']<=t),None)
        roll=np.degrees(np.arctan2(2*(q[0]*q[1]+q[2]*q[3]),1-2*(q[1]**2+q[2]**2)))
        result.append(dict(t_ms=t,along_m=float(p@normal),right_m=float(p@right),right_mps=float(v@right),
            roll_deg=float(roll),tag=j['tag'] if j else None,adopted_ms=j['adopted_ms'] if j else None,
            roll_command=j['roll_command'] if j else None))
    return result


def spatial_sample(path,distance):
    for a,b in zip(path,path[1:]):
        if a['along_m']<=distance<b['along_m'] and b['t_ms']-a['t_ms']<=50:
            alpha=(distance-a['along_m'])/(b['along_m']-a['along_m'])
            row={k:a[k]+alpha*(b[k]-a[k]) for k in ('t_ms','right_m','right_mps','roll_deg')}
            # Commands are discrete. A transition inside the bracket has
            # unknown identity until the receipt timestamp is checked.
            seen=next((x for x in (b,a) if x['adopted_ms'] is not None and x['adopted_ms']<=row['t_ms']),None)
            row.update({k:seen[k] if seen else None for k in ('tag','adopted_ms','roll_command')})
            return row
    return {}


def aligned_paths(paths,pairs):
    groups={}
    for p in paths:
        groups.setdefault((p['slot'],p['role']),[]).append(p)
    result=[]
    for pair in pairs:
        base=groups.get((pair['slot'],'A'),[]); candidate=groups.get((pair['slot'],pair['action']),[])
        if not base or not candidate: continue
        last=min(max(x['along_m'] for x in base),max(x['along_m'] for x in candidate))-.0001
        for label,distance in (('2 m',-2.),('1 m',-1.),('0.5 m',-.5),('last_common',last)):
            a=spatial_sample(base,distance); b=spatial_sample(candidate,distance)
            row=dict(slot=pair['slot'],action=pair['action'],point=label,along_m=distance,strict=pair['strict'])
            row.update({f'{arm}_{k}':v for arm,obs in (('base',a),('candidate',b)) for k,v in obs.items()})
            result.append(row)
    return result


def command_valid(job,event,previous_stamp,previous_version,due):
    stamp=job.get('sample_server_ns')
    return bool(event and job['status']=='adopted' and job.get('inferred_model')==job['model'] and
                stamp is not None and (previous_stamp is None or stamp>previous_stamp) and
                job.get('sample_adopted_id')==previous_version and event.get('previous')==previous_version and
                0<=event.get('adopted_ns',-1)-stamp<=36_000_000 and
                0<=job.get('ready_ns',-1)<=job.get('dpu_start_ns',-1)<=job.get('dpu_done_ns',-1)<=job.get('command_send_ns',-1) and
                len(job.get('raw237',()))==237 and np.isfinite(job['raw237']).all() and
                job.get('adoption_upper_ns',float('inf'))<=due and not job.get('saturated_input_channels'))


def inspect(out,folder,row,plane_only=False):
    p=folder/row['id']; position=folder/'positions'/f'{p.name}.json'; reg=read(position) if position.exists() else {}
    ledger=dict(slot=row['order'],trial=p.name,phase_ms=row['phase_ms'],stage=row['batch'],state=reg.get('state','not_run'),
        wind=row['direction'],expected=len(row['jobs']),role_order=';'.join(row['roles'].values()),position=str(position),
        stagger_ms=row['stagger_ms'],min_reservation_slack_us=row['admission']['min_slack_us'],nonce=reg.get('nonce'))
    needed=('config','result','adoption_wire','adoption_audit','contact','gates','wind','tracks','start_clock')
    if not reg.get('nonce') or any(not (p/f'{n}.json').exists() for n in needed):
        return ledger,[dict(slot=row['order'],aircraft=v,role=act,stage=row['batch'],evidence=str(p),known=False)
                       for v,act in row['roles'].items()],[],[],[]
    cfg,raw,wire,saved,contact,actors,wind,tr,start=(read(p/f'{n}.json') for n in needed)
    origin=start['release_origin_ns']; reconciled,issues=reconcile(raw,wire,reg['nonce'],origin,cfg['trial_command_base'])
    assert reconciled==saved and not issues and cfg['jobs']==row['jobs'] and cfg['case']==row['case']
    assert len(raw['requests'])==len(row['jobs'])
    for i,(j,f) in enumerate(zip(raw['requests'],row['jobs']),1):
        assert j['tag']==i and all(j[k]==f[k] for k in ('vehicle','release_ms','period_ms','model'))
        assert j.get('inferred_model',j['model'])==j['model'] and j['model'] in MODELS
    geoms={g['vehicle']:g for g in geometry(row['case'],actors)}
    flags=wind_evidence(wind,dict(Drone2=tr['Drone2']),origin,row,30)
    ledger.update(wind_valid=flags['valid'],wind_max_lag_ms=flags['max_error_ms'],wind_zero=flags['cleanup_zero'],
                  wind_returns_ms=';'.join(str(x['return_ms']) for x in flags['steps']),clock_consistent=raw['clock_consistent'],
                  command_base=cfg['trial_command_base'],release_origin_ns=origin)
    plane=[]; commands=[]; paths=[]; comparisons=[]; details={}
    for i,(v,act) in enumerate(row['roles'].items()):
        a,b=row['bounds'][v]; own=[j for j in raw['requests'] if j['vehicle']==v]
        per={e['id']:e for e in saved[v]['events'] if e['accepted']}; track=[s for s in tr[v] if s['host_ns']>=origin]
        first_sim=track[0]['sim_ns']; hits=sorted((e for e in contact['events'] if e['vehicle']==v and
            e['sim_ns']>=first_sim and e['object_name'].startswith('FullRoute_')),key=lambda e:e['sim_ns'])
        hit=hits[0] if hits else None; lo,hi=crossing_contact(tr[v],hit,origin)
        cut=[s for s in track if not hit or s['sim_ns']<hit['sim_ns']]
        case=row['case']; frame=gate_frame(case,i,3); metrics=track_metrics(track,case,i,None)
        contact_offset=np.asarray(hit['position'])-frame[0] if hit else None
        gate_times=[next_gate_time(track,g,origin) for g in gates(case,i)]
        ordered=all(t is not None for t in gate_times) and all(x<y for x,y in zip(gate_times,gate_times[1:]))
        endpoint=list(gates(case,i))[-1]; orientation=endpoint.orientation; yaw=2*np.arctan2(orientation[3],orientation[0]);
        ended=float((np.array(track[-1]['position'])-endpoint.center)@np.array([np.cos(yaw),np.sin(yaw),0.]))>.62
        actual=[]; previous_stamp=None; previous_version=0
        for ix,j in enumerate(own):
            rel=j['release_ms']; ev=per.get(j['tag'],{}); adopt=(ev['adopted_ns']-origin) if ev else None
            stamp=j.get('sample_server_ns'); nxt=own[ix+1]['release_ms'] if ix+1<len(own) else None
            due=min(j.get('cutoff_ns',rel*1e6+55e6),nxt*1e6 if nxt is not None else float('inf'))
            valid=command_valid(j,ev,previous_stamp,previous_version,due)
            item=dict(slot=row['order'],aircraft=v,role=act,tag=j['tag'],release_ms=rel,model=j.get('inferred_model'),
                scheduled_model=j['model'],scheduled_period_ms=j['period_ms'],adopted_ms=adopt/1e6 if ev else None,
                due_ms=due/1e6,upper_ms=j.get('adoption_upper_ns',0)/1e6,valid=valid,ready_ms=j.get('ready_ns',0)/1e6,
                dpu_start_ms=j.get('dpu_start_ns',0)/1e6,dpu_done_ms=j.get('dpu_done_ns',0)/1e6,
                send_ms=j.get('command_send_ns',0)/1e6,received_ms=(ev['received_ns']-origin)/1e6 if ev else None,
                receipt_ms=j.get('receipt_ns',0)/1e6,sample_relative_ms=(stamp-origin)/1e6 if stamp else None,
                previous_model_tag=j.get('sample_adopted_id'),dpu_us=j.get('dpu_run_us',0),
                service_us=j.get('ps_dpu_service_us',0),
                roll_command=j.get('command_rates_throttle',[None])[0],status=j['status'])
            if plane_only: item['taken_ms']=(ev['taken_ns']-origin)/1e6 if ev else None
            previous_stamp=stamp if stamp else previous_stamp; previous_version=j['tag'] if ev else previous_version
            actual.append(item)
        commands.extend(actual)
        sure=[e for e in actual if not hit or lo is not None and e['due_ms']<=lo]
        uncertainty=bool(hit and (hi is None or lo is None or any(not e['valid'] for e in actual if lo<e['due_ms']<=hi)))
        times=[e['adopted_ms'] for e in actual if e['adopted_ms'] is not None]
        gaps=np.diff(times); max_gap=float(max(gaps,default=0.))
        prior_times=[t for t in times if not hit or hi is not None and t<=hi]
        before_gap=float(max(np.diff(prior_times),default=0.))
        win=[e for e in actual if a<=e['release_ms']<b]
        recovery=next((e for e in actual if e['release_ms']==b),None) if act.startswith(('B','M')) else None
        points=path_points(cut,frame,origin,[e for e in actual if e['adopted_ms'] is not None],hi)
        paths.extend(dict(slot=row['order'],aircraft=v,role=act,**e) for e in points)
        bends=[spatial_score(cut,origin,case['layouts'][i],l,h).get('equivalent_cm') for l,h in case['score_spans_m'][i]]
        safe=not hits and not metrics['contacts'] and metrics['aperture_crossings']==4 and ended and ordered
        before_gate3=[e for e in actual if e['valid'] and gate_times[2] is not None and e['upper_ms']<=gate_times[2]]
        r=dict(slot=row['order'],aircraft=v,role=act,stage=row['batch'],known=True,phase_ms=case['initial_phase_ms'][i],
            wind=row['direction'],window_a=a,window_b=b,wind_valid=flags['valid'],
            admitted_valid=all(e['valid'] for e in actual) and max_gap<=250 and raw['clock_consistent'],
            precontact_valid=bool(sure) and all(e['valid'] for e in sure) and before_gap<=250 and not uncertainty and raw['clock_consistent'],
            first_rod=hit['object_name'] if hit else None,contact_ms_lo=lo,contact_ms_hi=hi,
            contact_along_m=float(contact_offset@frame[1]) if hit else None,
            contact_right_cm=float(100*(contact_offset@frame[2])) if hit else None,
            contact_sim_ns=hit['sim_ns'] if hit else None,clean_finish=bool(safe),direct_gate3=metrics['aperture_crossings']>=3,
            gate_times_ms=gate_times,ordered_gates=ordered,third_plane_ms=gate_times[2],
            window_adopted_before_gate3=sum(a<=e['release_ms']<b for e in before_gate3),
            third_cm=100*metrics['margin_by_gate_m'][2] if metrics['margin_by_gate_m'][2] is not None else None,
            other_min_cm=min((100*x for k,x in enumerate(metrics['margin_by_gate_m']) if k!=2 and x is not None),default=None),
            bend_cm=mean(bends) if all(x is not None for x in bends) else None,planned=len(actual),adopted=len(times),
            unique_samples=len({j.get('sample_server_ns') for j in own if j.get('sample_server_ns')}),
            median_adopt_gap_ms=float(np.median(gaps)) if len(gaps) else None,max_adopt_gap_ms=max_gap,
            latency_p95_ms=float(np.percentile([e['adopted_ms']-e['release_ms'] for e in actual if e['adopted_ms'] is not None],95)) if times else None,
            window_calls=len(win),window_dpu_us=sum(e['dpu_us'] for e in win),total_dpu_us=sum(e['dpu_us'] for e in actual),
            window_service_us=sum(e['service_us'] for e in win),total_service_us=sum(e['service_us'] for e in actual),
            recovery_valid=recovery['valid'] if recovery else None,evidence=str(p),**{k:x for k,x in geoms[v].items() if k!='vehicle'})
        if plane_only:
            r.update(apertures=metrics['aperture_crossings'],min_cm=100*metrics['min_margin_m'] if metrics['min_margin_m'] is not None else None)
        details[act]=(v,r,actual); plane.append(r)
    if plane_only: return ledger,plane,commands,paths,dict(tracks=tr,wind=flags,origin=origin)
    origin_states={role:aligned(tr[v],origin) for role,(v,_,_) in details.items()}
    base_v,base,base_events=details['A']; base_spec={(e['release_ms'],e['scheduled_model']) for e in base_events}
    for act,(v,r,items) in details.items():
        if act=='A': continue
        # The two diagnostic slots may use a fixed phase stagger for
        # admission. A phase change itself is not the local intervention.
        compare_spec=base_spec
        if act.startswith(('B','M')):
            ordinary,*_=lane('A',r['phase_ms'],row['case']['duration_ms'])
            compare_spec={(t,m) for t,_,m in ordinary}
        first=next((e for e in items if (e['release_ms'],e['scheduled_model']) not in compare_spec),None)
        start_check=paired({'plane':origin_states['A']},{'plane':origin_states[act]},1) if origin_states['A'] and origin_states[act] else {}
        match=start_check.get('pass_',False); pre=None; pre_y=None; pre_vy=None
        if act.startswith(('M','B')):
            at=origin+min(r['window_a'],base['window_a'])*1_000_000
            # Use the same pre-intervention time and never bracket it with a post-change sample.
            past={k:[s for s in tr[k] if s['host_ns']<at] for k in (base_v,v)}
            if all(past.values()):
                t=min(past[k][-1]['host_ns'] for k in past)-1
                sa,sb=(aligned(past[k],t) for k in past)
                if sa and sb:
                    pre=paired({'plane':sa},{'plane':sb},1)
                    pre_y=sb['position'][1]-sa['position'][1]
                    pre_vy=sb['velocity'][1]-sa['velocity'][1]
            match=match and bool(pre and pre['pass_'])
        strict=bool(match and ledger['wind_valid'] and base['precontact_valid'] and r['precontact_valid'])
        if not strict: outcome='inconclusive'
        elif base['first_rod'] and '_3_' in base['first_rod'] and r['clean_finish'] and r['admitted_valid'] and first and first['valid'] and (
                base['contact_ms_lo'] is not None and first['upper_ms']<=base['contact_ms_lo']) and r['recovery_valid'] is not False:
            outcome='rescue'
        elif act=='A2' and bool(base['first_rod'])!=bool(r['first_rod']): outcome='same_table_one_contact'
        elif base['clean_finish'] and r['first_rod']: outcome='new_contact'
        elif base['first_rod'] and r['first_rod']: outcome='both_contact'
        elif base['clean_finish'] and r['clean_finish'] and r['admitted_valid']: outcome='both_pass'
        else: outcome='inconclusive'
        origin_delta=origin_states[act]['position'][1]-origin_states['A']['position'][1] if origin_states[act] and origin_states['A'] else None
        velocity_delta=origin_states[act]['velocity'][1]-origin_states['A']['velocity'][1] if origin_states[act] and origin_states['A'] else None
        before=min(t for t in (base['contact_ms_lo'],r['contact_ms_lo'],base['window_b'],r['window_b']) if t is not None)
        def cost_before(events,start):
            return sum(e['dpu_us'] for e in events if start<=e['release_ms'] and 0<e['dpu_done_ms']<=before)
        comparisons.append(dict(slot=row['order'],stage=row['batch'],phase_ms=row['phase_ms'],wind=row['direction'],
            action=act,aircraft=v,baseline=base_v,strict=strict,pair_start=start_check.get('aircraft',{}).get('plane'),
            pair_before=pre.get('aircraft',{}).get('plane') if pre else None,pair_start_ok=start_check.get('pass_'),
            pair_before_ok=pre.get('pass_') if pre else None,wind_valid=ledger['wind_valid'],baseline_rod=base['first_rod'],
            candidate_rod=r['first_rod'],candidate_clean=r['clean_finish'],candidate_timing=r['admitted_valid'],
            baseline_contact_earliest_ms=base['contact_ms_lo'],first_changed_ms=first['adopted_ms'] if first else None,
            first_changed_release_ms=first['release_ms'] if first else None,
            first_changed_tag=first['tag'] if first else None,first_changed_model=first['model'] if first else None,
            first_changed_period_ms=first['scheduled_period_ms'] if first else None,outcome=outcome,
            lateral_start_delta_m=origin_delta,lateral_velocity_delta_mps=velocity_delta,
            pre_lateral_delta_m=pre_y,pre_lateral_velocity_delta_mps=pre_vy,
            baseline_third_cm=base['third_cm'],third_cm=r['third_cm'],extra_window_dpu_us=r['window_dpu_us']-base['window_dpu_us'],
            extra_total_dpu_us=r['total_dpu_us']-base['total_dpu_us'],window_services_delta_us=r['window_service_us']-base['window_service_us'],
            common_before_ms=before,base_precontact_window_us=cost_before(base_events,base['window_a']),
            candidate_precontact_window_us=cost_before(items,r['window_a'])))
    return ledger,plane,commands,paths,comparisons


def select(planes,pairs):
    counts=[]
    for action in sorted(set(x['action'] for x in pairs if x['stage']=='development')):
        lines=[q for q in pairs if q['stage']=='development' and q['action']==action]; tally=Counter(x['outcome'] for x in lines)
        clean=[q for q in planes if q['stage']=='development' and q['role']==action and q.get('admitted_valid') and q.get('clean_finish')]
        planned=4 if action.startswith('B') else 2
        counts.append(dict(action=action,counts=dict(tally),planned=planned,observed=len(lines),
            rescues=tally['rescue'],new_contacts=tally['new_contact'],clean_valid=len(clean),
            rescue_phases=len({q['phase_ms'] for q in lines if q['outcome']=='rescue'}),
            worst_other_cm=min((r['other_min_cm'] for r in clean if r['other_min_cm'] is not None),default=-999.),
            mean_window_us=mean([q['extra_window_dpu_us'] for q in lines]) if lines else 0))
    key=lambda r:((r['rescues']-r['new_contacts'])/r['planned'],r['rescue_phases'],r['worst_other_cm'],-r['mean_window_us'])
    ordered=sorted(counts,key=key,reverse=True)
    local=[r for r in ordered if r['action'].startswith(('B','M')) and r['rescues'] and not r['new_contacts']]
    fixed=[r for r in ordered if r['action'] in ('F60','F90','Equal','F57') and r['clean_valid']]
    # Keep the strongest observed control alternative, including an expensive
    # one. The subsequent capacity check distinguishes physical and reserved
    # feasibility; it must not hide a fixed alternative that flew better.
    fixed.sort(key=lambda r:((r['rescues']-r['new_contacts'])/r['planned'],
                         r['clean_valid']/r['planned'],r['action'] in ('Equal','F90'),key(r)),reverse=True)
    holdout=local[0]['action'] if local else None
    action=None; phases=[23,77]
    fast='B53' if any(q.get('admitted_valid') and q['role']=='F53' for q in planes if q['slot']<=2) else 'B60'
    if holdout:
        action=['A',holdout,'F'+(holdout[1:]+'/106' if holdout.startswith('M') else holdout[1:])]
    elif fixed and fixed[0]['rescues']:
        selected=fixed[0]['action']
        if selected.startswith('F'): action=['A',selected,'B'+selected[1:]]
    elif not any(p.get('first_rod') and p['role']=='A' for p in planes):
        models=[r for r in ordered if r['action'].startswith('M')]
        if models: action=['A',fast,models[0]['action']]; phases=[37,84]
    else:
        models=[r for r in ordered if r['action'].startswith('M') and not r['new_contacts']]
        if models and fast=='B53': action=['A',fast,'B'+models[0]['action'][1:]+'/53']
    return dict(development_candidates=ordered,holdout_action=holdout,fixed_action=(fixed[0]['action'] if fixed else 'F90'),
                diagnostic_actions=action,diagnostic_phases=phases)


def audit(out):
    out=out.resolve()
    ledger=[]; planes=[]; commands=[]; paths=[]; pairs=[]
    for f in sorted(out.glob('slot_*/gate3_freeze.json')):
        _,rows=open_schedule(f)
        row=next(rows)
        try:
            l,p,c,t,q=inspect(out,f.parent,row)
        except (AssertionError, KeyError, ValueError, IndexError, TypeError) as error:
            import traceback
            error_file=out/'analysis'/f'audit_error_{row["order"]:02d}.txt'
            error_file.write_text(traceback.format_exc(),encoding='utf-8')
            position=f.parent/'positions'/f'{row["id"]}.json'
            l=dict(slot=row['order'],trial=row['id'],stage=row['batch'],state=read(position).get('state','audit_failed') if position.exists() else 'not_run',
                   wind=row['direction'],audit_error=str(error_file))
            p=[dict(slot=row['order'],aircraft=v,role=act,stage=row['batch'],known=False,evidence=str(f.parent/row['id'])) for v,act in row['roles'].items()]
            c,t,q=[],[],[]
        ledger.append(l); planes.extend(p); commands.extend(c); paths.extend(t); pairs.extend(q)
    dest=out/'analysis'
    for name,data in (('trial_manifest',ledger),('per_plane',planes),('command_adoptions',commands),('path_samples',paths),('paired_outcomes',pairs)):
        emit(dest/(name+'.csv'),data)
    emit(dest/'same_distance.csv',aligned_paths(paths,pairs))
    seen=[r for r in ledger if r.get('command_base') is not None]
    assert len({r['nonce'] for r in seen})==len({r['command_base'] for r in seen})==len(seen)
    cross_wind=[]
    for i,left in enumerate(seen):
        for right in seen[i+1:]:
            if left['wind']!=right['wind']: continue
            a,b=(list(map(float,x['wind_returns_ms'].split(';'))) for x in (left,right))
            lag=max((abs(x-y) for x,y in zip(a,b)),default=None) if len(a)==len(b) else None
            cross_wind.append(dict(slot_a=left['slot'],slot_b=right['slot'],wind=left['wind'],
                                  corresponding_max_diff_ms=lag,strict_cross_run=lag is not None and lag<=20 and
                                  left['wind_valid'] and right['wind_valid']))
    emit(dest/'cross_run_wind.csv',cross_wind)
    selected=dest/'selection.json'
    if len([r for r in ledger if r['stage']=='development' and r['state'] not in ('not_run','started')])==12 and not selected.exists():
        write_json(selected,select(planes,pairs))
    return planes,pairs,ledger


def evidence_hashes(out):
    entries=[]
    names=('config.json','result.json','adoption_wire.json','adoption_audit.json','adoption_isolation.json',
           'contact.json','contact.log','gates.json','wind.json','tracks.json','start_clock.json',
           'measurement.json','board.stdout','board.log','failure.json')
    for f in sorted(out.glob('slot_*/gate3_freeze.json')):
        _,rows=open_schedule(f); spec=next(rows)
        files=[f,f.parent/'sim_model16.json',f.parent/'positions'/f'{spec["id"]}.json']
        files.extend(sorted(f.parent.glob('engine_*.log')))
        files.extend((f.parent/'runtime'/n) for n in ('plugin_hash.txt','board_verify.log','board_binary.txt'))
        files.extend(f.parent/spec['id']/n for n in names)
        for path in files:
            entries.append(dict(slot=spec['order'],file=str(path.relative_to(out)),
                                exists=path.is_file(),sha256=digest(path) if path.is_file() else None))
    emit(out/'analysis/raw_hashes.csv',entries)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','verify','hashes')); p.add_argument('out',type=Path)
    p.add_argument('--stage',choices=('technical','development','diagnostic','confirmation'),default='technical')
    a=p.parse_args()
    if a.action=='verify': audit(a.out.resolve())
    elif a.action=='hashes': evidence_hashes(a.out.resolve())
    else: freeze(a.out.resolve(),a.stage)


if __name__=='__main__': main()
