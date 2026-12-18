"""Freeze and audit short, isolated control comparisons for Gate 3."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .admission_trial_identity import reconcile
from .base19_trials import BUDGET_US, configure, freeze_campaign, trial, wind
from .block_reallocation import content_hash
from .frozen_schedule import open_schedule
from .fullroute_plan import gates, reference, write_json
from .gate_risk import gate_frame, truth
from .gate_risk_audit import emit
from .gate_risk_trials import case as route_case
from .large_pool_flight import measure_case
from .run_fullroute import read, track_metrics
from .run_single_period_contrast import digest
from .seven_trials import MODELS
from .speed_ac_audit import paired
from .speed_ac_study import table


RESULTS = Path('controller_architecture_study/results')
PREV = RESULTS/'central_45_risk_lite_20261217_002'
COMBOS = {'period16': ((16,180),(16,90)), 'model22': ((19,90),(22,90)),
          'period19': ((19,106),(19,53))}
WIDTHS = (1.595,1.620,1.645)
SLOTS = ('L','H','B')


def window(c,i):
    return round(c['gate_times'][i][1]*1000)-720, round(c['gate_times'][i][2]*1000)+360


def scene(n,direction,seed,width):
    src=route_case(3,('single',4.40,direction,seed))
    result=deepcopy(src)
    result['vehicles']=[f'Drone{i+1}' for i in range(n)]
    result['offsets']=[[0.,-66.+20*i,0.] for i in range(n)]
    result['gate_widths']={v:{'3':width+src['bar_m']} for v in result['vehicles']}
    result['initial_offsets']=[deepcopy(src['initial_offsets'][1]) for _ in range(n)]
    for field in ('layouts','bends','gate_times','score_spans_m'):
        result[field]=[deepcopy(src[field][1]) for _ in range(n)]
    for i,g in enumerate(result['gate_times']):
        assert all(a<b for a,b in zip(g,g[1:])), (i,g)
        j=result['layouts'][i]
        for boundary in j['segments'][1:]:
            t=boundary['start_time']
            for order in range(3):
                assert max(abs(reference(j,t,order)-reference(j,t-1.e-9,order)))<1e-7
    result['physical_gate_audit']=True
    result['initial_phase_ms']=[0]*n
    result.pop('geometry',None)
    return result


def schedule(c,assignments):
    configs=[(p,m) for _,(m,p),_ in assignments]
    jobs=table(c,configs)
    for row in jobs:
        row['optional']=False
        row['recovery_role']='base'
    for i,(mode,low,high) in enumerate(assignments):
        if mode!='B':
            continue
        m_l,p_l=low; m_h,p_h=high
        assert p_l%p_h==0
        lo,hi=window(c,i)
        lane=[t for t in jobs if t['priority']==i]
        at=next(q['release_ms'] for q in lane if q['release_ms']>=lo)
        back=next(q['release_ms'] for q in lane if q['release_ms']>hi)
        add=[]
        for row in lane:
            t=row['release_ms']
            if at<=t<back:
                row.update(model=m_h,period_ms=p_h)
                end=min(t+p_l,back,c['duration_ms'])
                for mid in range(t+p_h,end,p_h):
                    add.append(dict(row,release_ms=mid))
        jobs.extend(add)
    assert all(j['model'] in MODELS for j in jobs)
    return sorted(jobs,key=lambda j:(j['release_ms'],j['priority']))


def switches(jobs,roles,high):
    result={}
    for v,mode in roles.items():
        if mode!='B':
            continue
        lane=[j for j in jobs if j['vehicle']==v]
        start=next(i for i,j in enumerate(lane) if (j['model'],j['period_ms'])==high)
        end=next(i for i in range(start+1,len(lane)) if (lane[i]['model'],lane[i]['period_ms'])!=high)
        assert all((j['model'],j['period_ms'])!=high for j in lane[end:])
        result[v]=[lane[start]['release_ms'],lane[end]['release_ms']]
    return result


def make_row(attempt,combo,width,direction,rotation):
    low,high=COMBOS[combo]
    c=scene(3,direction,27178 if direction==1 else 27179,width)
    slots=SLOTS[rotation:]+SLOTS[:rotation]
    c['initial_phase_ms']=[0,3,6]
    jobs=schedule(c,[(slot,high if slot=='H' else low,high) for slot in slots])
    c=configure(c,jobs,65,sigma=False)
    c['recovery'].update(hetero_grid=True,admission=False,half_width_m=width/2-c['body_plus_margin_m'])
    c['api_budget_us']=BUDGET_US
    prefix=f'screen_{attempt}'
    roles=dict(zip(c['vehicles'],slots))
    return trial(c,jobs,prefix,attempt,'calm','LHB',1,wind(10400,0,0),content_hash(c),
                 combo=combo,direction=direction,rotation=rotation,inner_width_m=width,
                 physical_roles=roles, source_fixed='screen',
                 target_window_ms=[window(c,i) for i in range(3)],
                 scheduled_switch=switches(jobs,roles,high))


def freeze(out,attempt,combo,width,direction,rotation):
    runtime=out/'runtime'
    profile=runtime/'seven_profile.json'
    calibration=read(runtime/'width_calibration.json')
    assert width in calibration['inner_m'] and calibration['engine_named_contacts_verified']
    assert tuple(read(profile)['allowed_models'])==MODELS
    row=make_row(attempt,combo,width,direction,rotation)
    stage=row['batch']
    existing=out/stage/'gate3_freeze.json'
    if existing.is_file():
        _,saved=open_schedule(existing)
        recorded=next(saved)
        if any(recorded[k]!=row[k] for k in ('id','case','jobs','physical_roles','wind')):
            raise ValueError(f'{stage} already has a different frozen first attempt')
    freeze_campaign(out/stage,[row],stage,profile,runtime/'arm_resources/ps_central_admission',
                    phase_capacity_screen_sha256=digest(Path(__file__)),calibration_sha256=digest(runtime/'width_calibration.json'))


def aligned(lane,t):
    before=max((x for x in lane if x['host_ns']<=t),key=lambda x:x['host_ns'],default=None)
    after=min((x for x in lane if x['host_ns']>t),key=lambda x:x['host_ns'],default=None)
    if before is None or after is None or after['host_ns']-before['host_ns']>50_000_000:
        return None
    f=(t-before['host_ns'])/(after['host_ns']-before['host_ns'])
    return {k:[a+f*(b-a) for a,b in zip(before[k],after[k])] for k in ('position','velocity','quaternion')}


def inspect(out, row):
    folder=out/row['batch']/row['id']; case=row['case']
    pf=folder.parent/'positions'/f"{row['id']}.json"
    position=read(pf) if pf.exists() else {}
    empty=[dict(trial=row['id'],direction=row['direction'],combo=row['combo'],inner_width_m=row['inner_width_m'],
                aircraft=v,arm=arm,registration=position.get('state','not_run'),evidence=str(folder),
                layout_sha256=row['layout_sha256'],frozen_sha256=digest(folder.parent/'gate3_freeze.json'))
           for v,arm in row['physical_roles'].items()]
    required=('measurement','tracks','result','config','adoption_wire','adoption_audit','start_clock','contact')
    if not position.get('nonce') or any(not (folder/f'{n}.json').exists() for n in required):
        return empty,[]
    m,tr,raw,cfg,wire,saved,start,journal=[read(folder/f'{n}.json') for n in required]
    assert row['jobs']==cfg['jobs']
    # Re-run the flight scorer before interpreting the audited short-window
    # evidence. Use the same preserved native-contact and adoption files.
    profile=read(out/'runtime/seven_profile.json')
    rescored=measure_case(folder,case,profile['costs'],MODELS)
    assert m==json.loads(json.dumps(rescored))
    origin=start['release_origin_ns']
    seen,issues=reconcile(raw,wire,position['nonce'],origin,cfg['trial_command_base'])
    assert not issues and seen==saved
    assert all(j.get('inferred_model',j['model']) in MODELS for j in raw['requests'])
    assert all(x in journal['events'] for x in m['bar_events'])
    roles={t['arm']:t['aircraft'] for t in empty}
    lo_hi=COMBOS[row['combo']]
    boundaries=switches(row['jobs'],row['physical_roles'],lo_hi[1])
    first=boundaries[roles['B']][0]
    prepared={arm:s for arm,v in roles.items() if (s:=aligned(tr[v],origin+int(first*1e6))) is not None}
    check=paired({'track':prepared['L']},{'track':prepared['B']},1) if {'L','B'}<=prepared.keys() else {}
    commands=[]
    for i,r in enumerate(empty):
        v=r['aircraft']; lo,hi=window(case,i); arm=r['arm']; low,high=COMBOS[row['combo']]
        evs={e['id']:e for e in saved[v]['events'] if e['accepted']}
        jobs=[j for j in raw['requests'] if j['vehicle']==v]
        hits=sorted((h for h in m['bar_events'] if h['vehicle']==v),key=lambda h:h['sim_ns'])
        gate_points={g['gate']:g['cm'] for g in m['gate_points'] if g['vehicle']==v}
        own_track=[q for q in tr[v] if q['host_ns']>=origin]
        metrics=track_metrics(own_track,case,i,None)
        last_gate=list(gates(case,i))[-1]
        yaw=2*np.arctan2(last_gate.orientation[3],last_gate.orientation[0])
        tail=np.array(own_track[-1]['position'])-last_gate.center if own_track else np.zeros(3)
        ended=(tail[0]*np.cos(yaw)+tail[1]*np.sin(yaw))>.62
        hit=hits[0] if hits else None
        contact_rel=contact_high=None
        if hit:
            last=max((x['host_ns'] for x in tr[v] if x['sim_ns']<hit['sim_ns']),default=None)
            next_=min((x['host_ns'] for x in tr[v] if x['sim_ns']>=hit['sim_ns']),default=None)
            contact_rel=(last-origin)/1e6 if last is not None else None
            contact_high=(next_-origin)/1e6 if next_ is not None else None
        judged=[j for j in jobs if not hit or contact_high is not None and j['release_ms']<=contact_high]
        def on_time(j):
            event=evs.get(j['tag'])
            return event is not None and j['status']=='adopted' and (
                j['period_ms']>=55 or event['adopted_ns']-origin<=(j['release_ms']+j['period_ms'])*1_000_000)
        band=[j for j in jobs if lo<=j['release_ms']<=hi]
        cross=truth(tr[v],origin,gate_frame(case,i,3))
        used=[j for j in band if on_time(j) and j['inferred_model']==high[0] and j['period_ms']==high[1]]
        for j in band:
            ev=evs.get(j['tag'])
            commands.append(dict(trial=row['id'],aircraft=v,arm=arm,tag=j['tag'],release_ms=j['release_ms'],
                adopted_ms=(ev['adopted_ns']-origin)/1e6 if ev else None,model=j.get('inferred_model'),
                period_ms=j['period_ms'],status=j['status'],dpu_us=j.get('dpu_run_us')))
        after=(next((j for j in jobs if arm=='B' and
                       j['release_ms']==boundaries[v][1]),None) if v in boundaries else None)
        prior_actions=[evs[j['tag']]['adopted_ns'] for j in judged if j['tag'] in evs]
        latest=[b-a for a,b in zip(prior_actions,prior_actions[1:])]
        state=[q for q in tr[v] if lo<=(q['host_ns']-origin)/1e6<=hi]
        ay=[]
        for a,b in zip(state,state[3:]):
            dt=(b['host_ns']-a['host_ns'])/1e9
            if .055<=dt<=.14:
                ay.append((b['velocity'][1]-a['velocity'][1])/dt)
        raw_range=np.asarray([j['raw237'] for j in band if 'raw237' in j])
        r.update(seed=27178 if row['direction']==1 else 27179,phase_ms=case['initial_phase_ms'][i],
            planned_model_period=str(low if arm!='H' else high), window_from_ms=lo,window_to_ms=hi,
            regime_release_ms=boundaries.get(v,[None,None])[0],
            resume_release_ms=boundaries.get(v,[None,None])[1],
            adopted_before_contact=len(prior_actions),all_on_time=all(on_time(j) for j in jobs),
            precontact_on_time=bool(judged) and all(on_time(j) for j in judged) if contact_rel is not None or not hit else None,
            precontact_interval_under_250ms=max(latest,default=0)<=250_000_000,
            precontact_input_clipped=sum(bool(j.get('saturated_input_channels')) for j in judged),
            first_rod=hit['object_name'] if hit else None,contact_sim_ns=hit['sim_ns'] if hit else None,
            contact_gate=hit['object_name'].split('_')[2] if hit else None,
            contact_earliest_ms=contact_rel,contact_latest_ms=contact_high,
            contact_x_m=hit['position'][0] if hit else None,contact_y_m=hit['position'][1] if hit else None,
            third_cross_ms=1000*cross[2] if cross else None,third_cross_side_cm=100*cross[0] if cross else None,
            observed_lateral_accel_peak_mps2=max(map(abs,ay),default=None),
            window_raw237_min=float(raw_range.min()) if raw_range.size else None,
            window_raw237_max=float(raw_range.max()) if raw_range.size else None,
            window_input_clips=sum(bool(j.get('saturated_input_channels')) for j in band),
            stack_finished=m['finished'],stack_timing=m['timing'],
            finished=bool(metrics['aperture_crossings']==4 and ended and not hits and not metrics['contacts']),
            passed_gate1=1 in gate_points,
            third_net_cm=gate_points.get(3),minimum_net_cm=min(gate_points.values()) if gate_points else None,
            enhanced_adopted=len(used),first_high_adopted_ms=(evs[used[0]['tag']]['adopted_ns']-origin)/1e6 if used else None,
            window_actual_dpu_us=sum(j.get('dpu_run_us',0) for j in band),
            total_actual_dpu_us=sum(j.get('dpu_run_us',0) for j in jobs),
            resume_tag=after['tag'] if after else None,resume_adopted=on_time(after) if after else None,
            pair_pre_split_pass=check.get('pass_'),pre_split_match=check.get('aircraft',{}).get('track'))
    return empty,commands


def audit(out):
    envelope=[]; commands=[]; bounds={}; registrations=[]
    for path in sorted(out.glob('screen_*/gate3_freeze.json')):
        freeze_meta,rows=open_schedule(path)
        assert freeze_meta['binary_sha256']==digest(out/'runtime/arm_resources/ps_central_admission')
        for row in rows:
            planes,events=inspect(out,row)
            envelope.extend(planes); commands.extend(events)
            ledger=path.parent/'positions'/f"{row['id']}.json"
            registrations.append(dict(id=row['id'],state='not_run') if not ledger.exists() else read(ledger))
            a,b,c=({r['arm']:r for r in planes}[mode] for mode in SLOTS)
            rescue=bool(a.get('passed_gate1') and a.get('contact_gate') in ('2','3') and a.get('precontact_on_time') and
                a.get('precontact_interval_under_250ms') and a.get('precontact_input_clipped')==0 and
                b.get('all_on_time') and b.get('finished') and b.get('enhanced_adopted') and
                c.get('finished') and c.get('all_on_time') and c.get('enhanced_adopted') and
                c.get('pair_pre_split_pass') and c.get('resume_adopted'))
            key=row['combo'],row['inner_width_m']
            bounds.setdefault(key,[]).append(dict(trial=row['id'],direction=row['direction'],passed=rescue,
                low_actual_contact=a.get('first_rod'),high_pass=b.get('finished'),limited_pass=c.get('finished')))
    dest=out/'analysis'; dest.mkdir(exist_ok=True)
    emit(dest/'control_envelope.csv',envelope)
    emit(dest/'control_adoptions.csv',commands)
    emit(dest/'first_attempts.csv',registrations)
    interval=[dict(combo=k[0],width=k[1],N=3,actual_K=None,observed=len(group),physical_rescues=sum(q['passed'] for q in group),
        physical_repeated=len({q['direction'] for q in group if q['passed']})==2,device_status='not_run',
        fixed_alternative_status='not_validated',execution=group) for k,group in bounds.items()]
    interval.extend(dict(combo=combo,width=None,N=None,actual_K=None,observed=0,physical_rescues=None,
        physical_repeated=None,device_status='estimate_only',fixed_alternative_status='not_validated',execution=[])
        for combo in COMBOS if all(k[0]!=combo for k in bounds))
    emit(dest/'candidate_intervals.csv',interval)
    write_json(dest/'screen_summary.json',interval)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','verify'))
    p.add_argument('out',type=Path)
    p.add_argument('--attempt',type=int,choices=range(1,7))
    p.add_argument('--combo',choices=COMBOS)
    p.add_argument('--width',type=float,choices=WIDTHS)
    p.add_argument('--direction',type=int,choices=(-1,1))
    p.add_argument('--rotation',type=int,choices=range(3),default=0)
    a=p.parse_args()
    if a.action=='freeze':
        freeze(a.out,a.attempt,a.combo,a.width,a.direction,a.rotation)
    else:
        audit(a.out)


if __name__=='__main__':
    main()
