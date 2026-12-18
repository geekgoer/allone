"""Audit every frozen flight against native contact and versioned adoption records."""
from collections import Counter
from pathlib import Path
import argparse
import traceback

import numpy as np

from .gate_rescue19 import aligned, evidence_hashes, inspect, spatial_sample
from .frozen_schedule import open_schedule
from .fullroute_plan import write_json
from .gate_risk import gate_frame
from .gate_risk_audit import emit
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_audit import paired

PAIRS_MAIN=(('A','B53'),('A','F60'),('F60','B53'))
PAIRS_FIXED=(('Equal','B53'),('F82','B53'))


def common_state(tracks,vehicles,origin,before=None):
    """Bracket the same time with only samples taken before the intervention."""
    tracks=[tracks[v] for v in vehicles]
    if before is None:
        t=origin
    else:
        tracks=[[r for r in tr if r['host_ns']<before] for tr in tracks]
        if not all(tracks):
            return None,None
        t=min(tr[-1]['host_ns'] for tr in tracks)-1
    return (t-origin)/1e6,[aligned(tr,t) for tr in tracks]


def compare_states(states):
    if not states or not all(states): return {},None,None
    a,b=states
    return (paired({'plane':a},{'plane':b},1),
            b['position'][1]-a['position'][1],b['velocity'][1]-a['velocity'][1])


def flight_pairs(spec,planes,commands,paths,context):
    by={p['role']:p for p in planes}; rows=[]; marks=[]
    for ref,arm in PAIRS_MAIN if spec['order']<=12 else PAIRS_FIXED:
        a,b=by[ref],by[arm]
        row=dict(slot=spec['order'],phase_ms=spec['phase_ms'],wind=spec['direction'],reference=ref,candidate=arm,
                 reference_vehicle=a['aircraft'],candidate_vehicle=b['aircraft'],outcome='unknown',strict=False)
        rows.append(row)
        if not context or not a['known'] or not b['known']:
            row['issues']='missing_flight_evidence'
            continue
        tr,o,flags=context['tracks'],context['origin'],context['wind']
        v=a['aircraft'],b['aircraft']
        frame=gate_frame(spec['case'],spec['case']['vehicles'].index(v[0]),3)
        arms={name:[j for j in commands if j['role']==name] for name in (ref,arm)}
        start_ms,start=common_state(tr,v,o); initial,_,_=compare_states(start)
        _,pre_a=common_state(tr,v,o,o+min(a['window_a'],b['window_a'])*1_000_000)
        first_window,dy,dvy=compare_states(pre_a)
        extras=[j for j in arms[arm] if j['extra']]
        first=extras[0] if extras else None
        if first:
            time_first,start_extra=common_state(tr,v,o,o+first['release_ms']*1_000_000)
            before_extra,ey,evy=compare_states(start_extra)
            # The original period at a is still present and may have been applied
            # before the first extra. This remains a separate descriptive check.
            row.update(before_extra_observed_ms=time_first,before_extra_pair=before_extra.get('aircraft',{}).get('plane'),
                       before_extra_world_y_delta_cm=100*ey if ey is not None else None,before_extra_world_vy_delta_mps=evy,
                       before_extra_left_delta_cm=100*float((np.array(start_extra[0]['position'])-start_extra[1]['position'])@frame[2])
                           if start_extra and all(start_extra) else None,
                       before_extra_left_velocity_delta_mps=float((np.array(start_extra[0]['velocity'])-start_extra[1]['velocity'])@frame[2])
                           if start_extra and all(start_extra) else None)
        until=min(t for t in (a['contact_ms_lo'],b['contact_ms_lo'],a['window_b'],b['window_b']) if t is not None)
        for name,p in ((ref,a),(arm,b)):
            own=arms[name]; window=[j for j in own if p['window_a']<=j['release_ms'] and 0<j['dpu_done_ms']<=until]
            adopted=[j for j in own if j['valid'] and j['upper_ms']<=until]
            a_row=next((j for j in own if j['release_ms']==p['window_a']),{})
            prefix='ref' if name==ref else 'candidate'
            row.update({f'{prefix}_common_window_api_us':sum(j['dpu_us'] for j in window),
                        f'{prefix}_common_window_service_us':sum(j['service_us'] for j in window),
                        f'{prefix}_last3':[(j['tag'],round(j['adopted_ms'],6)) for j in adopted[-3:]],
                        f'{prefix}_a_sample_ms':a_row.get('sample_relative_ms'),
                        f'{prefix}_a_adopt_ms':a_row.get('adopted_ms'),
                        f'{prefix}_a_wait_ms':a_row['dpu_start_ms']-a_row['ready_ms'] if a_row else None})
        passed_initial=bool(initial.get('pass_'))
        passed_pre=bool(first_window.get('pass_')) if (ref,arm)==('A','B53') else True
        issues=[]
        if not flags['valid']: issues.append('wind_invalid')
        if not passed_initial: issues.append('initial_mismatch_or_missing')
        if not passed_pre: issues.append('pre_action_mismatch_or_missing')
        if not a['precontact_valid'] or not b['precontact_valid']: issues.append('timing_or_receipt')
        strict=not issues
        outcome='unknown'
        if a['first_rod'] and b['first_rod']: outcome='both_contact'
        elif a['clean_finish'] and b['clean_finish']: outcome='both_pass'
        elif a['clean_finish'] and b['first_rod']: outcome='new_contact'
        elif a['first_rod'] and b['clean_finish']: outcome='left_hit_right_pass'
        decision=outcome if strict else 'unknown'
        if decision=='left_hit_right_pass':
            distinct=first if first else next((j for j in arms[arm] if j['release_ms'] not in
                                              {k['release_ms'] for k in arms[ref]}),None)
            if ('_3_' in a['first_rod'] and distinct and distinct['valid'] and a['contact_ms_lo'] is not None
                and distinct['upper_ms']<a['contact_ms_lo'] and b['admitted_valid'] and b['recovery_valid'] is not False):
                decision='rescue'
            else:
                decision='unknown'; issues.append('changed_command_order_or_recovery')
        if decision=='both_pass' and not (a['admitted_valid'] and b['admitted_valid']):
            decision='unknown'; issues.append('flight_timing')
        row.update(outcome=decision,physical=outcome,strict=strict and decision!='unknown',issues=';'.join(issues),
                   initial=initial.get('aircraft',{}).get('plane'),pre_a=first_window.get('aircraft',{}).get('plane'),
                   pre_a_world_y_delta_cm=100*dy if dy is not None else None,pre_a_world_vy_delta_mps=dvy,
                   ref_rod=a['first_rod'],candidate_rod=b['first_rod'],ref_contact_lo_ms=a['contact_ms_lo'],
                   candidate_contact_lo_ms=b['contact_ms_lo'],first_extra_tag=first['tag'] if first else None,
                   first_extra_release_ms=first['release_ms'] if first else None,
                   first_extra_adopt_ms=first['adopted_ms'] if first else None,common_precontact_until_ms=until,
                   ref_third_cm=a['third_cm'],candidate_third_cm=b['third_cm'],
                   ref_min_cm=a['min_cm'],candidate_min_cm=b['min_cm'],
                   ref_bend_cm=a['bend_cm'],candidate_bend_cm=b['bend_cm'],
                   extra_total_api_us=b['total_dpu_us']-a['total_dpu_us'],extra_window_api_us=b['window_dpu_us']-a['window_dpu_us'],
                   extra_total_service_us=b['total_service_us']-a['total_service_us'],extra_window_service_us=b['window_service_us']-a['window_service_us'],
                   relative_api_delta=(b['total_dpu_us']-a['total_dpu_us'])/a['total_dpu_us'] if a['total_dpu_us'] else None,
                   raw=a['evidence'])
        traces=[[p for p in paths if p['role']==r] for r in (ref,arm)]
        if all(traces):
            last=min(0.,*(max(p['along_m'] for p in tr) for tr in traces))-.0001
            for label,d in (('2 m',-2.),('1 m',-1.),('0.5 m',-.5),('last_common',last)):
                mark=dict(slot=spec['order'],reference=ref,candidate=arm,point=label,along_m=d)
                for tag,trace in zip(('ref','candidate'),traces):
                    mark.update({f'{tag}_{k}':val for k,val in spatial_sample(trace,d).items()})
                marks.append(mark)
    return rows,marks


def wind_latency(planes,commands,metadata):
    rows=[]
    if not metadata:return rows
    steps=metadata['wind']['steps']
    if len(steps)!=6:return rows
    for p in planes:
        for name,k in (('onset',1),('maximum',4)):
            e=steps[k]; lo,hi=e['call_ms'],e['return_ms']
            q=[j for j in commands if j['aircraft']==p['aircraft'] and j['valid'] and j['sample_relative_ms'] is not None]
            if p['contact_ms_lo'] is not None: q=[j for j in q if j['upper_ms']<p['contact_ms_lo']]
            unknown=[j for j in q if lo<=j['sample_relative_ms']<hi]
            j=next((j for j in q if j['sample_relative_ms']>=hi),{})
            rows.append(dict(slot=p['slot'],role=p['role'],aircraft=p['aircraft'],phase_ms=p['phase_ms'],wind=p['wind'],event=name,
                             wind_call_ms=lo,wind_return_ms=hi,overlapping_tags=';'.join(str(j['tag']) for j in unknown),
                             tag=j.get('tag'),first_definite_sample_ms=j.get('sample_relative_ms'),adopted_ms=j.get('adopted_ms'),
                             latency_min_ms=j['adopted_ms']-hi if j else None,latency_max_ms=j['adopted_ms']-lo if j else None))
    return rows


def audit(out):
    out=out.resolve(); d=out/'analysis'
    plan=read(d/'flight_freeze.json')
    manifest=[]; planes=[]; commands=[]; paths=[]; pairs=[]; same_distance=[]; gust=[]
    for item in plan['rows']:
        n=item['slot']; f=out/f'slot_{n:02d}/gate3_freeze.json'
        assert digest(f)==item['sha256']
        _,rows=open_schedule(f); spec=next(rows)
        try:
            l,p,c,t,context=inspect(out,f.parent,spec,plane_only=True)
        except (AssertionError,ValueError,KeyError,IndexError,TypeError) as error:
            source=f.parent/spec['id']
            status=f.parent/'positions'/f'{spec["id"]}.json'
            (d/f'flight_audit_error_{n:02d}.txt').write_text(traceback.format_exc(),encoding='utf-8')
            l=dict(slot=n,expected=item['planned'],state=read(status).get('state') if status.is_file() else 'not_run',
                   audit_error=f'{type(error).__name__}: {error}')
            p=[dict(slot=n,known=False,aircraft=v,role=r,stage=spec['batch'],evidence=str(source)) for v,r in spec['roles'].items()]
            c,t,context=[],[],None
        l.update(phase_ms=spec['phase_ms'],wind=spec['direction'],stage=spec['batch'],freeze_sha256=item['sha256'])
        for j in c:
            phi=spec['phase_ms']
            j['extra']=j['role']=='B53' and (j['release_ms']-phi)%106==53
        if context:
            expected_extras=sum(1 for j in c if j['extra'])
            local=next(x for x in p if x['role']=='B53')
            assert expected_extras==(local['window_b']-local['window_a'])//106
            assert all(j['scheduled_model']==19 for j in c)
        q,s=flight_pairs(spec,p,c,t,context)
        manifest.append(l); planes.extend(p); commands.extend(c); paths.extend(t); pairs.extend(q)
        same_distance.extend(s); gust.extend(wind_latency(p,c,context))
    seen=[r for r in manifest if r.get('command_base') is not None]
    assert len({r['command_base'] for r in seen})==len({r['nonce'] for r in seen})==len(seen)
    cross=[]
    for i,r in enumerate(seen):
        for s in seen[i+1:]:
            if r['wind']!=s['wind']:continue
            a,b=[list(map(float,x['wind_returns_ms'].split(';'))) for x in (r,s)]
            lag=max(abs(x-y) for x,y in zip(a,b)) if len(a)==len(b) and a and b else None
            cross.append(dict(first=r['slot'],second=s['slot'],max_difference_ms=lag,pass_=lag is not None and lag<=20
                              and r['wind_valid'] and s['wind_valid']))
    for fname,rows in (('flight_manifest',manifest),('flight_planes',planes),('adoptions',commands),('flight_paths',paths),
                       ('flight_pairs',pairs),('flight_same_distance',same_distance),('wind_latency',gust),('cross_run_wind',cross)):
        emit(d/(fname+'.csv'),rows)
    primary=[r for r in pairs if r['slot']<=10 and r['reference']=='A' and r['candidate']=='B53']
    rescued=[r for r in primary if r['outcome']=='rescue']
    local=[p for p in planes if p['slot']<=12 and p['role']=='B53']
    checks=dict(reverse_rescues=len(rescued),phases=sorted({r['phase_ms'] for r in rescued}),
                new_phase_rescues=sum(7<=r['slot']<=10 for r in rescued),extra_contact=sum(r['outcome']=='new_contact' for r in primary),
                original_hit_slots=[r['slot'] for r in primary if r.get('ref_rod')],
                local_clean_on_time=sum(p.get('clean_finish') and p.get('admitted_valid') for p in local if p['known']),
                control_on_time_clean=sum(p['slot'] in (11,12) and bool(p.get('clean_finish') and p.get('admitted_valid')) for p in local))
    checks['local_gate']=checks['reverse_rescues']>=3 and len(checks['phases'])>=2 and checks['new_phase_rescues']>=1 and (
        checks['extra_contact']==0 and checks['control_on_time_clean']==2)
    write_json(d/'flight_checks.json',dict(**checks,recorded=len(seen),planned=18,
                                          registered=sum(r['state']!='not_run' for r in manifest),
                                          raw_commands=len(commands),valid_commands=sum(j['valid'] for j in commands),
                                          launch_states=dict(Counter(r['state'] for r in manifest)),first_run_denominator=13926))
    evidence_hashes(out)
    supplement=out/'supplement_slot_17'
    frozen=supplement/'gate3_freeze.json'
    if frozen.is_file():
        assert digest(frozen)==plan['rows'][16]['sha256']
        _,rows=open_schedule(frozen); spec=next(rows)
        ledger,planes,commands,paths,context=inspect(out,supplement,spec,plane_only=True)
        for j in commands: j['extra']=j['role']=='B53' and (j['release_ms']-spec['phase_ms'])%106==53
        comparisons,_=flight_pairs(spec,planes,commands,paths,context)
        write_json(d/'flight_supplement_17.json',dict(registration=ledger,planes=planes,pairs=comparisons,
                                                   raw_commands=len(commands),valid_commands=sum(j['valid'] for j in commands)))
        files=[frozen,supplement/'sim_model16.json',*sorted((supplement/'positions').glob('*.json')),
               *sorted((supplement/spec['id']).glob('*')),*sorted(supplement.glob('engine_*.log'))]
        emit(d/'flight_supplement_17_hashes.csv',[dict(file=str(f.relative_to(out)),sha256=digest(f))
                                                for f in files if f.is_file()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('out',type=Path)
    audit(p.parse_args().out)
