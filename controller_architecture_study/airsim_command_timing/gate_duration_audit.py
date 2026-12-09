"""Audit frozen releases, aircraft adoption, contact, and rear clearance."""
from collections import Counter
from math import acos
from pathlib import Path
import sys

import numpy as np

from .collision_study import audit
from .fullroute_plan import VEHICLES, write_json
from .gate_duration_study import LONG, OLD, START, TARGET
from .gate_guard_audit import LIMITS, align, first_hit, flight_data, frame, rotation, separation
from .run_fullroute import read


def matching(a,b,time,limit):
    changes=[]
    for v in VEHICLES:
        states=[]
        for flight in (a,b):
            origin=flight['origin_ns']
            track=[r for r in flight['tracks'][v] if r['host_ns']<origin+limit*1e6]
            states.append(align(track,origin+time*1e6))
        x,y=states
        if x is None or y is None:
            changes.append(dict(vehicle=v,pass_state=False))
            continue
        d=(float(np.linalg.norm(x['position']-y['position'])),float(np.linalg.norm(x['velocity']-y['velocity'])),
           2*acos(min(1.,abs(float(x['quaternion']@y['quaternion'])))))
        changes.append(dict(vehicle=v,position_m=d[0],velocity_mps=d[1],angle_rad=d[2],pass_state=all(k<=l for k,l in zip(d,LIMITS))))
    return changes


def read_flight(folder,table,plan):
    summary=audit(folder)
    if any(not (folder/n).exists() for n in ('result.json','tracks.json','adoption_audit.json','gates.json')):
        return dict(result=summary,qualified=False)
    raw,tracks,adoption=flight_data(folder)
    case=read(folder/'config.json')['case']
    file=read(folder/'config.json')
    table_exact=file['jobs']==table and len(raw['requests'])==len(table) and raw['ready_policy']=='edf' and all(
        (j['vehicle'],j['release_ms'],j['model'],j['period_ms'])==(r['vehicle'],r['release_ms'],r['model'],r['period_ms'])
        for j,r in zip(table,raw['requests']))
    origin=raw['server_origin_ns']
    hit=first_hit(summary,raw,tracks)
    if summary.get('events'):
        contact=min(summary['events'],key=lambda e:e['sim_ns'])
    else:
        contact=None
    center,basis=frame(case)
    pad=plan['geometry']['empirical_padding_m']
    half=np.asarray(plan['geometry']['local_bounds_half_m'])
    bars=[r for r in read(folder/'gates.json') if r['name'].startswith(f'FullRoute_{TARGET}_3_')]
    offset=np.asarray(case['offsets'][1])
    timeline=[]
    for row in tracks[TARGET]:
        stamp=(row['host_ns']-origin)/1e6
        if not 18000<=stamp<=22000:
            continue
        pose=np.asarray(row['position'])
        local=basis@(pose-center)
        vel=basis@np.asarray(row['velocity'])
        support=np.abs(basis@rotation(row['quaternion']))@half+pad
        timeline.append(dict(t_ms=stamp,normal_m=float(local[0]),lateral_m=float(local[1]),
             normal_speed_mps=float(vel[0]),lateral_speed_mps=float(vel[1]),quaternion=row['quaternion'],
             front_m=float(local[0]+support[0]+case['bar_m']/2),rear_m=float(local[0]-support[0]-case['bar_m']/2),
             lateral_gap_m={b['name'].rsplit('_',1)[-1]:float(g) for b,g in zip(bars,separation(pose,center,basis,bars,offset,support))
                            if b['name'].endswith(('_left','_right'))}))
    tail=None
    if contact is None and summary.get('contact') is False and timeline and timeline[-1]['rear_m']>0:
        last_negative=max((i for i,r in enumerate(timeline) if r['rear_m']<=0),default=-1)
        if 0<=last_negative<len(timeline)-1:
            tail=timeline[last_negative+1]['t_ms']
    coverage=(hit is not None and START<=hit<=LONG) if contact else (tail<=LONG if tail is not None else None)
    exposure={}
    timings=[]
    reservations=0
    use=0
    for v in VEHICLES:
        requests=[r for r in raw['requests'] if r['vehicle']==v]
        planned=[r for r in table if r['vehicle']==v]
        good=[r for r in requests if r['tag'] in adoption and adoption[r['tag']]<=origin+r.get('cutoff_ns',-1)]
        by_tag={r['tag']:r for r in good}
        clocks=sorted(adoption[tag] for tag in by_tag)
        exposure[v]=dict(planned=len(planned),on_time=len(good),max_adoption_gap_ms=max((b-a for a,b in zip(clocks,clocks[1:])),default=0)/1e6,
                         contact=sum(e['vehicle']==v for e in summary.get('events',[]))>0)
        if v==TARGET:
            relevant=[r for r in requests if START<r['release_ms']<=LONG]
            reservations=sum(plan['costs'][str(r['model'])]['api_us'] for r in planned if START<r['release_ms']<=LONG)
            use=sum(r.get('dpu_run_us',0) for r in relevant)
            for r in [r for r in requests if START<=r['release_ms']<=20400]:
                t=(adoption[r['tag']]-origin)/1e6 if r['tag'] in adoption else None
                timings.append(dict(tag=r['tag'],planned_release_ms=r['release_ms'],
                   wake_or_sampling_start_ms=r['input_begin_ns']/1e6 if 'input_begin_ns' in r else None,
                   actual_sample_ms=(r['sample_server_ns']-origin)/1e6 if 'sample_server_ns' in r else None,
                   ready_ms=r.get('ready_ns',0)/1e6 or None,dpu_start_ms=r.get('dpu_start_ns',0)/1e6 or None,
                   dpu_done_ms=r.get('dpu_done_ns',0)/1e6 or None,sent_ms=r.get('command_send_ns',0)/1e6 or None,
                   adopted_ms=t,earliest_thrust_ms=t+9 if t is not None else None,period_ms=r['period_ms'],
                   adopted_on_time=r['tag'] in by_tag,model=r.get('inferred_model'),output=r.get('dnn_output'),
                   sent_rates_throttle=r.get('command_rates_throttle')))
    prefix=[(r['release_ms'],r.get('inferred_model'),r['tag'] in adoption) for r in raw['requests']
            if r['vehicle']==TARGET and START-400<=r['release_ms']<=START]
    observed=summary.get('contact') is not None and (contact is None or hit is not None)
    qualified=all((table_exact,observed,raw['clock_consistent'],summary.get('wind_valid'),summary.get('covered'),raw['dpu_us']<=75000,
                   all(v['on_time']==v['planned'] for v in exposure.values())))
    return dict(result=summary,qualified=qualified,table_exact=table_exact,tracks=tracks,origin_ns=origin,timeline=timeline,exposure=exposure,
                hit_ms=hit,first_hit=contact,tail_clear_ms=tail,coverage=coverage,prefix=prefix,timing=timings,
                window_reserved_us=reservations,window_api_us=use,
                reserved_team_us=sum(plan['costs'][str(r['model'])]['api_us'] for r in table))


def point_at(trace,key,value):
    r=next(((a,b) for a,b in zip(trace,trace[1:]) if a[key]<=value<=b[key] and b[key]>a[key]),None)
    if r is None:
        return None
    a,b=r
    w=(value-a[key])/(b[key]-a[key])
    if b['t_ms']-a['t_ms']>50:
        return None
    point={k:float(a[k]+w*(b[k]-a[k])) for k in ('lateral_m','lateral_speed_mps','front_m','rear_m','t_ms')}
    q0,q1=np.array(a['quaternion']),np.array(b['quaternion'])
    q=(1-w)*q0+w*q1*(1 if q0@q1>=0 else -1)
    point['quaternion']=(q/np.linalg.norm(q)).tolist()
    point['lateral_gap_m']={side:float((1-w)*gap+w*b['lateral_gap_m'][side]) for side,gap in a['lateral_gap_m'].items()}
    return point


def contrast(a,b,first_different):
    if not all('tracks' in run for run in (a,b)):
        return dict(comparable=False,qualified=False)
    checks=matching(a,b,18425,18460)
    common=matching(a,b,18665,18700) if first_different==18700 else None
    comparable=all(r['pass_state'] for r in checks) and a['prefix']==b['prefix'] and all(r[2] for r in a['prefix'])
    limit=min((r['hit_ms'] for r in (a,b) if r['hit_ms'] is not None),default=LONG)
    shared=[[r for r in f['timeline'] if r['t_ms']<limit] for f in (a,b)]
    anchor=[point_at(s,'t_ms',first_different-30) for s in shared]
    matched_progress=[point_at(s,'normal_m',-.80) for s in shared]
    before_hit=[point_at(s,'t_ms',limit-34) for s in shared]
    if all(anchor):
        anchor_delta=anchor[1]['lateral_m']-anchor[0]['lateral_m']
    else:
        anchor_delta=None
    return dict(comparable=comparable,qualified=comparable and all(r['qualified'] for r in (a,b)),
                pre_state=checks,prior_to_LS_split=common,prefix_match=a['prefix']==b['prefix'],
                common_precontact_ms=limit,matched_progress_minus_080=matched_progress,matched_time_34ms_before=before_hit,
                pre_edit_delta_y_m=anchor_delta,
                drift_delta_y_m=matched_progress[1]['lateral_m']-matched_progress[0]['lateral_m']-anchor_delta
                    if all(matched_progress) and anchor_delta is not None else None)


def summarize(out):
    f=read(out/'duration_freeze.json')
    tables=read(out/'release_tables.json')
    f['geometry']=read(OLD/'development_summary.json')['geometry_trace']
    for name in ('replication_freeze.json',):
        if (out/name).exists():
            extra=read(out/name)
            f['cases'].update(extra['cases'])
            f['trials'].update(extra['trials'])
    flights={name:read_flight(out/name,tables[r['action']],f) for name,r in f['trials'].items() if (out/name/'flight_audit.json').exists()}
    blocks={}
    total={k:Counter() for k in ('L_F','L_S','S_F')}
    qualifiers=[]
    for block,case in f['cases'].items():
        names={arm:f'{block}_{arm}' for arm in 'FSL'}
        if not all(n in flights for n in names.values()):
            continue
        rows={arm:flights[n] for arm,n in names.items()}
        comparisons={k:contrast(rows[b],rows[a],t) for k,a,b,t in [('L_F','L','F',18460),('L_S','L','S',18700),('S_F','S','F',18460)]}
        outputs={a:x['result'] for a,x in rows.items()}
        for k,a,b in [('L_F','L','F'),('L_S','L','S'),('S_F','S','F')]:
            x,y=outputs[b]['contact'],outputs[a]['contact']
            kind='unknown' if None in (x,y) else f'ref_{int(x)}_test_{int(y)}'
            total[k][kind]+=1
            total[k]['test_minus_ref_complete']+=int(outputs[a]['complete'])-int(outputs[b]['complete'])
        eligible=all(r['qualified'] for r in comparisons.values()) and rows['L'].get('coverage') is True
        if eligible and outputs['F']['contact'] is True:
            qualifiers.append(dict(block=block,direction=case['direction'],short_hit=outputs['S']['contact'],long_hit=outputs['L']['contact'],
                                  short_complete=outputs['S']['complete'],long_complete=outputs['L']['complete']))
        blocks[block]=dict(scenario=case,ordering=case['order'],qualified=eligible,pairs=comparisons,results=names,
                           complete=[outputs[a]['complete'] for a in 'FSL'],contact=[outputs[a]['contact'] for a in 'FSL'])
    for row in flights.values():
        row.pop('tracks',None)
    write_json(out/'duration_summary.json',dict(trials=flights,blocks=blocks,fourfold=total,qualified_F_hit=qualifiers,
                sustained_rescues=[b for b in qualifiers if b['short_hit'] and b['long_complete']],
                both_actions_rescue=[b for b in qualifiers if b['short_complete'] and b['long_complete']],
                new_L_contact=[block for block,b in blocks.items() if b['contact'][2] is True and False in b['contact'][:2]],
                model='id 5, EDF, whole network',geometry_source=OLD.as_posix(),eligible_counts=sum(b['qualified'] for b in blocks.values())))


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
