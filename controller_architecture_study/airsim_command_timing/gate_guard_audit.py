"""Recompute paired interventions using independent adoption and engine contact logs."""
from collections import Counter
from itertools import pairwise
from math import acos
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .collision_study import GATE, TARGET, audit
from .fullroute_plan import VEHICLES, gates, write_json
from .gate_guard_study import HISTORY, table
from .run_fullroute import read
from ..held_control_safety import GateHoldAnalyzer, HoldBounds

LIMITS=(.035,.18,.09)
SIM_STEP_MS=3


def align(track, timestamp, time='host_ns', max_gap=50e6):
    for a,b in pairwise(track):
        if a[time]<=timestamp<=b[time] and 0<b[time]-a[time]<=max_gap:
            f=(timestamp-a[time])/(b[time]-a[time])
            result={k:(1-f)*np.asarray(a[k])+f*np.asarray(b[k]) for k in ('position','velocity','quaternion')}
            result['quaternion']/=np.linalg.norm(result['quaternion'])
            return result
    return None


def frame(case):
    gate=list(gates(case,VEHICLES.index(TARGET)))[GATE-1]
    qw,_,_,qz=gate.orientation
    c,s=1-2*qz*qz,2*qw*qz
    return gate.center,np.array([[c,s,0],[-s,c,0],[0,0,1.]])


def separation(position, center, basis, bars, offset, radius):
    relative=np.array([basis@(position-(np.array(bar['position'])-offset)) for bar in bars])
    # The logged scale is the component scale of a two-metre EditorCube.
    sizes=np.array([bar['scale'] for bar in bars])
    return np.max(np.abs(relative)-sizes-radius,axis=1)


def contact_reference():
    found=[]
    for folder in sorted(HISTORY.glob('formal_*')):
        if not folder.is_dir():
            continue
        cfg=read(folder/'config.json')['case']
        bars=[b for b in read(folder/'gates.json') if b['name'].startswith(f'FullRoute_{TARGET}_{GATE}_')]
        relevant=[e for e in read(folder/'contact_events.json') if e['vehicle']==TARGET and e['object_name'] in {b['name'] for b in bars}]
        if not relevant:
            continue
        hit=min(relevant,key=lambda e:e['sim_ns'])
        center,basis=frame(cfg)
        gaps=separation(np.array(hit['position']),center,basis,bars,np.array(cfg['offsets'][1]),.525)
        found.append(dict(trial=folder.name,object=hit['object_name'],sim_ns=hit['sim_ns'],gap_cm=100*float(gaps[
            next(i for i,b in enumerate(bars) if b['name']==hit['object_name'])])))
    return found


def engine_overlap_audit(calibration):
    rows=[]
    for probe in calibration['probes']:
        if probe['contacts']:
            first=min(probe['contacts'],key=lambda e:e['sim_ns'])
            detail=next((line.split() for line in probe['details'] if line.split()[0]==str(first['sim_ns'])),[])
            q=np.asarray(list(map(float,detail[4:8]))) if detail else None
            half=np.asarray(list(map(float,detail[18:21])))*np.abs(list(map(float,detail[21:24])))/100 if detail else None
            bar=next(b for b in probe['bars'] if b['name']==first['object_name'])
            # Geometric bounds of MyComp, not the convex collision mesh.
            row=dict(probe=probe['label'],episode=first,component=detail[2] if detail else None,
                     hit_component=detail[3] if detail else None,quaternion=q.tolist() if q is not None else None,
                     local_bounds_half_m=half.tolist() if half is not None else None,
                     impact_point=list(map(float,detail[8:11])) if detail else None,
                     center_to_front_face_m=bar['position'][0]-bar['scale'][0]-first['position'][0])
        else:
            row=dict(probe=probe['label'],clear=True)
        rows.append(row)
    return rows


def rotation(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])


def geometry_trace(out, reports, geometry):
    example=next((name for name,r in reports.items() if name.startswith('both_hit_') and r.get('events')),None)
    trained=[r for r in geometry if r['probe'] in ('left','right','top','bottom','roll_left','diagonal') and 'local_bounds_half_m' in r]
    if not example or not trained:
        return None
    half=np.asarray(trained[0]['local_bounds_half_m'])
    left=next(r for r in trained if r['probe']=='left')
    # Side-contact measurements from straight calibration set only. Offset is
    # an empirical broad-phase allowance, not an exact UE collision shape.
    pad=max(r['center_to_front_face_m'] for r in trained if r['probe'] in ('left','right'))-half[0]
    samples=[]
    for name in (example,'only_old_C_hit_F'):
        folder=out/name
        if not (folder/'flight_audit.json').exists():
            continue
        case=read(folder/'config.json')['case']
        raw,tracks,_=flight_data(folder)
        center,basis=frame(case)
        bars=[b for b in read(folder/'gates.json') if b['name'].startswith(f'FullRoute_{TARGET}_{GATE}_')]
        offset=np.array(case['offsets'][1]); begin=raw['server_origin_ns']
        history=[]
        for row in tracks[TARGET]:
            t=(row['host_ns']-begin)/1e6
            if not 18600<=t<=20050:
                continue
            p=np.asarray(row['position'])
            support=np.abs(basis@rotation(row['quaternion']))@half+pad
            history.append(dict(t_ms=t,old_cm=100*float(min(separation(p,center,basis,bars,offset,.525))),
                                proxy_cm=100*float(min(separation(p,center,basis,bars,offset,support)))))
        samples.append(dict(trial=name,first_hit_ms=first_hit(reports[name],raw,tracks),trace=history))
    heldout=[]
    for r in geometry:
        if not r['probe'].startswith('heldout') or 'episode' not in r:
            continue
        support=np.abs(rotation(r['quaternion']))[0]@half+pad
        heldout.append(dict(probe=r['probe'],normal_residual_cm=100*(r['center_to_front_face_m']-float(support))))
    return dict(empirical_padding_m=float(pad),local_bounds_half_m=half.tolist(),source_component=left['component'],
                heldout=heldout,examples=samples)


def flight_data(folder):
    raw=read(folder/'result.json')
    journal=read(folder/'adoption_audit.json')
    adoption={e['id']:e['adopted_ns'] for v in VEHICLES for e in journal[v]['events'] if e.get('adopted_ns')}
    return raw,read(folder/'tracks.json'),adoption


def first_hit(report,raw,tracks):
    if not report.get('events'):
        return None
    e=min(report['events'],key=lambda row:row['sim_ns'])
    track=tracks[e['vehicle']]
    for a,b in pairwise(track):
        if a['sim_ns']<=e['sim_ns']<=b['sim_ns'] and b['sim_ns']>a['sim_ns']:
            f=(e['sim_ns']-a['sim_ns'])/(b['sim_ns']-a['sim_ns'])
            return (a['host_ns']+f*(b['host_ns']-a['host_ns'])-raw['server_origin_ns'])/1e6
    return None


def event_rows(raw,adoption,start):
    result=[]
    for row in raw['requests']:
        if row['vehicle']!=TARGET or not start<=row['release_ms']<=start+240:
            continue
        t=adoption.get(row['tag'])
        if t:
            t=(t-raw['server_origin_ns'])/1e6
        result.append(dict(release_ms=row['release_ms'],model=row.get('inferred_model'),adopted_ms=t,
            earliest_motion_ms=t+3*SIM_STEP_MS if t is not None else None, status=row['status'],
            raw_output=row.get('dnn_output'), applied_rates_throttle=row.get('command_rates_throttle'),
            state_version=row.get('sample_adopted_id'),input_ready_ms=row.get('ready_ns',0)/1e6 or None,
            dpu_start_ms=row.get('dpu_start_ns',0)/1e6 or None,dpu_done_ms=row.get('dpu_done_ns',0)/1e6 or None,
            sent_ms=row.get('command_send_ns',0)/1e6 or None,receipt_ms=row.get('receipt_ns',0)/1e6 or None))
    return result


def observed_rates(track,stamp):
    for a,b in pairwise(track):
        if a['host_ns']<=stamp<=b['host_ns'] and 0<b['sim_ns']-a['sim_ns']<=60e6:
            r0,r1=map(rotation,(a['quaternion'],b['quaternion']))
            r=r0.T@r1
            dt=(b['sim_ns']-a['sim_ns'])/1e9
            return ((np.array([r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1]])/(2*dt)).tolist())
    return None


def pair(out,base,trial,start,res):
    folders=(out/base,out/trial)
    if any(not (f/'adoption_audit.json').exists() for f in folders):
        return dict(reference=base,trial=trial,start_ms=start,comparable=False,result=res,error='missing adoption evidence')
    obs=[flight_data(f) for f in folders]
    changes=[]
    for v in VEHICLES:
        a,b=(align(track[v],raw['server_origin_ns']+(start+25)*1e6) for raw,track,_ in obs)
        if a is None or b is None:
            changes.append(dict(vehicle=v,qualified=False))
            continue
        d=(float(np.linalg.norm(b['position']-a['position'])),float(np.linalg.norm(b['velocity']-a['velocity'])),
           2*acos(min(1.,abs(float(b['quaternion']@a['quaternion'])))))
        changes.append(dict(vehicle=v,position_m=d[0],velocity_mps=d[1],angle_rad=d[2],
                            qualified=all(x<=y for x,y in zip(d,LIMITS))))
    pre=[event_rows(raw,adoption,start) for raw,_,adoption in obs]
    for events,(raw,track,_) in zip(pre,obs):
        for e in events:
            if e['adopted_ms'] is not None:
                e['orientation_difference_rate_rad_s']=observed_rates(track[TARGET],raw['server_origin_ns']+e['adopted_ms']*1e6)
    adopted_matched=[bool(a and a[0]['release_ms']==start and a[0]['adopted_ms'] is not None and a[0]['model']==5) for a in pre]
    prefix_times=[[ (r['release_ms'],r.get('inferred_model'),r['status']) for r in raw['requests']
                   if r['vehicle']==TARGET and start-400<=r['release_ms']<=start] for raw,_,_ in obs]
    contacts=[first_hit(report,r,t) for report,(r,t,a) in zip(res,obs)]
    latest=min((value for value in contacts if value is not None),default=19250.)
    common_time=min(latest-40.,19250.)
    course=read(folders[0]/'config.json')['case']
    center,basis=frame(course)
    measurements=[]
    for raw,t,_ in obs:
        common=align(t[TARGET],raw['server_origin_ns']+common_time*1e6)
        measurements.append([*map(float,basis@(common['position']-center)),*map(float,basis@common['velocity'])] if common else None)
    before=all(ch['qualified'] for ch in changes) and all(adopted_matched) and prefix_times[0]==prefix_times[1]
    margins={v:((res[1]['margin_by_vehicle_m'][v]-res[0]['margin_by_vehicle_m'][v])*100
                if all(r.get('margin_by_vehicle_m',{}).get(v) is not None for r in res) else None) for v in VEHICLES}
    exposure=[]
    for raw,_,adoption in obs:
        by_vehicle={}
        for v in VEHICLES:
            stamps=sorted(adoption[r['tag']] for r in raw['requests'] if r['vehicle']==v and r['tag'] in adoption)
            by_vehicle[v]=dict(max_gap_ms=max(((b-a)/1e6 for a,b in pairwise(stamps)),default=None),
                               inference_rejected=sum(r['status']=='inference_rejected' and r['vehicle']==v for r in raw['requests']))
        exposure.append(by_vehicle)
    control_prefix={(r['release_ms'],r['model']) for r in pre[0]}
    unique=next((r for r in pre[1] if r['adopted_ms'] and (r['release_ms'],r['model']) not in control_prefix),None)
    observed_reaction=None
    if unique:
        for t in np.arange(unique['earliest_motion_ms'],latest,10):
            a,b=(align(track[TARGET],raw['server_origin_ns']+t*1e6) for raw,track,_ in obs)
            if a is not None and b is not None:
                pos=float((basis@(b['position']-a['position']))[1])
                speed=float((basis@(b['velocity']-a['velocity']))[1])
                if abs(pos)>.025 and abs(speed)>.06:
                    observed_reaction=dict(at_ms=float(t),lateral_shift_m=pos,lateral_speed_delta_mps=speed,
                                           lead_from_earliest_thrust_ms=float(t-unique['earliest_motion_ms']))
                    break
    return dict(reference=base,trial=trial,start_ms=start,comparable=before,pre_state=changes,prefix_matched=prefix_times[0]==prefix_times[1],
                result=[{k:r.get(k) for k in ('contact','complete','target_margin_m','bend_cm','dpu_us','on_time','planned','wind_valid')}
                        for r in res], scheduled_and_adopted=pre,contact_ms=contacts,common_precontact_ms=common_time,
                local_xyz_v_at_common=measurements,margin_delta_cm=margins,exposure=exposure,
                first_different_adoption=unique,lead_to_F_contact_ms=(contacts[0]-unique['earliest_motion_ms']
                                  if unique and contacts[0] is not None else None),precontact_divergence=observed_reaction,
                dpu_delta_us=(res[1]['dpu_us']-res[0]['dpu_us']) if all(r.get('dpu_us') is not None for r in res) else None)


def shadow(out,name,report):
    folder=out/name
    raw,tracks,adoption=flight_data(folder)
    case=read(folder/'config.json')['case']
    bars=[b for b in read(folder/'gates.json') if b['name'].startswith(f'FullRoute_{TARGET}_{GATE}_')]
    center,basis=frame(case)
    offset=np.asarray(case['offsets'][1])
    active={r['tag']:r for r in raw['requests'] if r['vehicle']==TARGET}
    bar_thickness=case['bar_m']
    opening=case['gate_widths'][TARGET][str(GATE)]-bar_thickness
    bounded=GateHoldAnalyzer([list(gates(case,1))[GATE-1]],opening,
               HoldBounds(2.,.01,.05,.15,10.,'historical Route B engineering assumptions'),
               net_height=case['height_m']-bar_thickness,thickness=bar_thickness)
    thrust=read(Path('configs/thrust_calibration.json'))
    history=[]
    hit=first_hit(report,raw,tracks)
    for row in active.values():
        if not 17800<=row['release_ms']<=19440 or row['tag'] not in adoption:
            continue
        decide=row['ready_ns']/1e6
        if hit is not None and decide>=hit:
            break
        # Use only the incoming sample and the old command ID it acknowledges.
        p=np.asarray(row['position']); v=np.asarray(row['velocity'])
        t_x=(row['sample_server_ns']-raw['server_origin_ns'])/1e6
        previous=active.get(row['sample_adopted_id'],{})
        command=previous.get('command_rates_throttle')
        location=basis@(p-center)
        vx,vy,_=basis@v
        dt=np.arange(151)/1000
        short=np.array([min(separation(p+v*s,center,basis,bars,offset,.525)) for s in dt])
        first=np.flatnonzero(short<=0)
        B_ms=int(first[0]) if len(first) else 150
        eta=(-.62-.075-location[0])/vx*1000 if vx>.25 else 9999.
        eta_ms=max(0.,eta)
        projected=location[1]+vy*eta_ms/1000
        earliest_t=row['release_ms']+60+6+3*SIM_STEP_MS
        latest_t=row['release_ms']+60+55+3*SIM_STEP_MS
        f_next=row['release_ms']+80+6+3*SIM_STEP_MS
        B_hold=None
        if command:
            u=thrust['hover_thrust_accel']+(command[3]-thrust['hover_throttle'])*thrust['thrust_accel_per_throttle']
            nominal=[u,*command[:3]]
            s=SimpleNamespace(position=p,velocity=v,quaternion=row['quaternion'])
            B_hold=bounded.analyze(s,nominal)['budget_s']*1000
        history.append(dict(release_ms=row['release_ms'],seen_ms=decide,sample_ms=t_x,
               installed_old_id=row['sample_adopted_id'],old_command_rates_throttle=command,
               incoming_mps=float(vy),local_side_m=float(location[1]),
               projected_side_m=float(projected),edge_ms=t_x+eta, B_cv_ms=B_ms, B_truncated=not len(first),
               B_nominal_hold_ms=B_hold, nominal_hold_deadline_ms=t_x+B_hold if B_hold is not None else None,
               early_effect_ms=earliest_t,late_effect_ms=latest_t,early_F_effect_ms=f_next,
               now_margin_ms=t_x+eta-earliest_t,next_margin_ms=t_x+eta-earliest_t-80,
               warn_growth=bool(0<eta<=620 and location[1]*vy>0 and abs(vy)>.08),
               warn_short=bool(len(first) and t_x+B_ms<f_next),
               warn_hold=bool(0<eta<=620 and B_hold is not None and t_x+B_hold<f_next),
               warn_motion=bool(0<eta<=620 and abs(projected)>.13)))
    return dict(trial=name,contact=report['contact'],hit_ms=hit,shadow=history)


def summarize(out):
    plan=read(out/'development_freeze.json')
    calibration=read(out/'contact_calibration.json')
    reports={n:audit(out/n) for n in plan['trials'] if (out/n/'intervention.json').exists()}
    records=[]
    extra_fixed=set()
    for n,spec in plan['trials'].items():
        other=plan['refs'][spec['case']] if spec['action']!='F' else n[:-1]+'1' if n.startswith('repeat_') and n.endswith('_2') else None
        if n in reports and other in reports:
            records.append(pair(out,other,n,spec['start_ms'],[reports[other],reports[n]]))
    if (out/'extra_development_freeze.json').exists():
        extra=read(out/'extra_development_freeze.json')
        extra_fixed=set(extra['refs'].values())
        for n,spec in extra['trials'].items():
            if n in reports or not (out/n/'intervention.json').exists():
                continue
            reports[n]=audit(out/n)
        for n,spec in extra['trials'].items():
            other=extra['refs'][spec['case']]
            if n!=other and n in reports and other in reports:
                records.append(pair(out,other,n,spec['start_ms'],[reports[other],reports[n]]))
    identity={}
    for name in reports:
        folder=out/name
        if not (folder/'result.json').exists():
            continue
        cfg=read(folder/'config.json')
        raw=read(folder/'result.json')
        spec=read(folder/'intervention.json')
        wanted=table(plan,spec)
        assert cfg['jobs']==wanted, f'flight calendar mismatch: {name}'
        reserved=sum(plan['costs'][str(row['model'])]['api_us'] for row in wanted)
        command=raw['requests']
        bounds=[(r['receipt_ns']-r['release_ns'])/1e6 for r in command if 'receipt_ns' in r]
        identity[name]=dict(calendar_exact=True,reserved_api_us=reserved,actual_api_us=raw['dpu_us'],
            receipt_p99_ms=float(np.percentile(bounds,99)) if bounds else None,
            samples_exact_237=sum(len(r.get('raw237',[]))==237 for r in command),
            unique_ids=len({r['tag'] for r in command})==len(command),dispatcher=raw['ready_policy'])
    screened={k:Counter() for k in ('warn_growth','warn_short','warn_hold','warn_motion')}
    extra_screened={k:Counter() for k in screened}
    fixed=set(plan['refs'].values())|extra_fixed
    shadows=[shadow(out,n,reports[n]) for n in reports if (n in fixed or n.startswith('repeat_')) and (out/n/'result.json').exists()]
    for vehicle in shadows:
        for k,counts in (extra_screened if vehicle['trial'] in extra_fixed else screened).items():
            first=next((r for r in vehicle['shadow'] if r[k]),None)
            label=vehicle['contact']
            counts['hit_alert' if label else 'clear_alert']+=bool(first)
            counts['hit_missed' if label else 'clear_without_alert']+=not bool(first)
            if first and vehicle['hit_ms'] is not None:
                counts['total_hit_lead_ms']+=vehicle['hit_ms']-first['seen_ms']
    actions=Counter()
    rescues=[]
    regressions=[]
    for rec in records:
        if rec['trial'].startswith('repeat_'):
            continue
        valid=rec['comparable'] and all(r.get('wind_valid') for r in rec['result'])
        fixed,edit=rec['result']
        actions['pairs']+=1
        actions['comparable']+=valid
        if fixed['contact'] is True and edit['complete']:
            rescues.append(dict(trial=rec['trial'],comparable=valid))
        if fixed['complete'] and edit['contact'] is True:
            regressions.append(dict(trial=rec['trial'],comparable=valid))
    geo=engine_overlap_audit(calibration)
    write_json(out/'development_summary.json',dict(calibration_pass=calibration['passed'],old_geometry=contact_reference(),
       geometry=geo,geometry_trace=geometry_trace(out,reports,geo),trials=reports,paired=records,matching_limits=LIMITS,identity=identity,
       early_window_prediction_note='constant velocity and historical fixed F lead, not old-command dynamics',
       shadows=shadows,shadow_counts=screened,extra_shadow_counts=extra_screened,
       actions=actions,rescues=rescues,regressions=regressions))


if __name__=='__main__':
    import sys
    summarize(Path(sys.argv[1]))
