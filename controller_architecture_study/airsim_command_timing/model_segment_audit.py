"""Reconcile crossover decisions, controls and actual three-aircraft trajectories."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .base19_segment import aircraft_stamp, gate_times, prefix_position, risk
from .admission_trial_identity import reconcile
from .frozen_schedule import open_schedule
from .fullroute_plan import write_json
from .gate_rescue19 import inspect, spatial_sample
from .gate_risk_audit import emit
from .local53_fleet_audit import match
from .model_segment_trials import DEFAULT, STAGES, estimated_cut
from .phase_capacity_screen import aligned
from .run_fullroute import read
from .seven_segment.seven_state_study import group_state, signals


MS=1_000_000
SCREEN=DEFAULT.parent/'central_model_cut_screen_20261219_001/relabelled/state_freeze_candidate.json'


def state(job,limits):
    if 'raw237' not in job or len(job['raw237'])!=237:
        return {'group':'unknown'}
    s=signals(np.array([job['raw237']],dtype=float))
    return dict(group=str(group_state(s,limits)[0]),**{k:float(v[0]) for k,v in s.items() if k!='valid'})


def snapshot_pair(tracks,v,ref,at):
    # Never use a track sample from after the trial intervention began.
    x=[r for r in tracks[v] if r['host_ns']<at]
    y=[r for r in tracks[ref] if r['host_ns']<at]
    if not x or not y:
        return {}
    shared=min(x[-1]['host_ns'],y[-1]['host_ns'])-1
    return match(aligned(x,shared),aligned(y,shared))


def model_trial(out,folder,row,limits):
    ledger,aircraft,commands,paths,context=inspect(out,folder,row,plane_only=True)
    if not commands:
        return ledger,aircraft,commands,[],[]
    p=folder/row['id']; raw=read(p/'result.json')
    clocks=read(p/'start_clock.json'); origin=clocks['release_origin_ns']
    req={(j['vehicle'],j['release_ms']):j for j in raw['requests']}
    trials={a['role']:a for a in aircraft}
    # Device timing and adoption causality are audited independently by inspect.
    for a in aircraft:
        v=a['aircraft']
        start,end=row['bounds'][v]
        j=req[v,start]; after=req[v,end]
        x=state(j,limits)
        cut=[x for x in paths if x['aircraft']==v]
        for meters in (2.,1.,.5):
            edge=spatial_sample(cut,-meters)
            if edge:
                for key,value in edge.items():
                    a[f'before_{meters:g}m_{key}']=value
        timeline=[e for e in commands if e['aircraft']==v and start-106<=e['release_ms']<=end]
        assert after['model']==19
        a.update(trial=row['id'],lead_ms=row['lead_ms'],**{f'input_{k}':v for k,v in x.items()},
                 window_good=sum(e['valid'] for e in timeline if start<=e['release_ms']<end),
                 next_base_ok=next(e['valid'] for e in timeline if e['release_ms']==end),
                 action_commands=timeline,hold_age_ms=((j['sample_server_ns']-req[v,start-106].get('adopt_server_ns',0))/MS
                    if j.get('sample_server_ns') and req[v,start-106].get('adopt_server_ns') else None))
    summaries=[]
    for a,b in (('once19','once22'),('once19','twice19'),('twice19','once22')):
        x,y=trials[a],trials[b]
        start=snapshot_pair(context['tracks'],x['aircraft'],y['aircraft'],origin+row['anchor']*MS)
        both_clean=bool(x['clean_finish'] and y['clean_finish'])
        q=dict(id=row['id'],block=row['block'],stage=row['batch'],lead_ms=row['lead_ms'],condition=row['condition'],
               reference=a,candidate=b,ref_lane=x['aircraft'],cand_lane=y['aircraft'],start=start,
               strict=bool(start.get('passed') and ledger['wind_valid'] and x['window_good']==x['window_calls'] and
                           y['window_good']==y['window_calls'] and x['next_base_ok'] and y['next_base_ok']),
               reference_clean=x['clean_finish'],candidate_clean=y['clean_finish'],reference_rod=x['first_rod'],
               candidate_rod=y['first_rod'],reference_group=x['input_group'],candidate_group=y['input_group'],
               delta_window_dpu_us=y['window_dpu_us']-x['window_dpu_us'],
               delta_window_service_us=y['window_service_us']-x['window_service_us'],
               both_clean=both_clean,delta_third_cm=y['third_cm']-x['third_cm'] if both_clean else None,
               delta_bend_cm=y['bend_cm']-x['bend_cm'] if both_clean and x['bend_cm'] is not None and y['bend_cm'] is not None else None)
        for meters in (2.,1.,.5):
            for key in ('right_m','right_mps','roll_deg'):
                field=f'before_{meters:g}m_{key}'
                if field in x and field in y:
                    q[f'delta_{field}']=y[field]-x[field]
        summaries.append(q)
    return ledger,aircraft,commands,paths,summaries


def segment_trial(out,folder,row,limits):
    p=folder/row['id']; marker=folder/'positions'/f'{row["id"]}.json'
    reg=read(marker) if marker.is_file() else {}
    ledger=dict(id=row['id'],arm=row['arm'],block=row['block'],gap_ms=row['gap_ms'],phase_ms=row['phase_ms'],
                cut=row['cut'],state=reg.get('state','not_run'),planned=len(row['jobs']))
    files=('result','config','adoption_wire','start_clock','tracks','contact')
    missing=[n for n in files if not (p/f'{n}.json').is_file()]
    if not reg.get('nonce') or missing:
        return dict(ledger,missing=';'.join(missing)),[],[]
    raw,cfg,wire,clock,tr,contacts=(read(p/f'{n}.json') for n in files)
    assert cfg['jobs']==row['jobs'] and cfg['case']==row['case'] and cfg['trial_id']==reg['nonce']
    origin=clock['release_origin_ns']
    reconciled,issues=reconcile(raw,wire,reg['nonce'],origin,cfg['trial_command_base'])
    books={v:{e['id']:e for e in lane['events']} for v,lane in reconciled.items()}
    observed=gate_times(row['case'],tr,origin)
    slots={(j['vehicle'],j['release_ms']):j for j in raw['requests']}
    assert len(slots)==len(row['jobs']) and all(j['model']==slots[j['vehicle'],j['release_ms']]['model'] for j in row['jobs'])
    next_mean=lambda j: f'{j["vehicle"]}:{j["release_ms"]}'
    def stamp(j):
        v=j['vehicle']; book=books[v]
        proof=aircraft_stamp(j,book.get(j['tag']),book.get(j.get('sample_adopted_id')),origin,observed[v],clock)
        proof.update(vehicle=v,contact_rods=';'.join(sorted({c['object_name'] for c in contacts['events']
            if c['vehicle']==v and c['object_name'].startswith('FullRoute_')})))
        return proof
    opportunities=[]
    for w in row['windows']:
        l,s=(slots[tuple(w[k])] for k in ('long','short'))
        head,tail=l.get('dpu_segments',[{},{}]); start=l.get('dpu_start_ns'); seen=s.get('visible_ns')
        arr=prefix_position(seen,start,head)
        actual=bool(l.get('segment_peer')==s['tag'] and s.get('segment_peer_of')==l['tag'] and
                    head.get('api_end_ns',0)<=s.get('dpu_api_start_ns',0)<s.get('dpu_api_end_ns',0)<=tail.get('api_start_ns',0))
        both=bool(start is not None and seen is not None and seen>start)
        ls,ss=state(l,limits),state(s,limits)
        lr,sr=risk(row['case'],l),risk(row['case'],s)
        succ={k:[stamp(slots[q['vehicle'],q['release_ms']+i*106]) for i in (1,2)] for k,q in [('long',l),('short',s)]}
        check=l.get('segment_yield_check',{})
        record=dict(id=row['id'],arm=row['arm'],block=row['block'],gap_ms=row['gap_ms'],phase_ms=row['phase_ms'],
             cut=row['cut'],long_id=next_mean(l),short_id=next_mean(s),long_group=ls['group'],short_group=ss['group'],
             long_ey=ls.get('ey'),long_vy=ls.get('vy'),short_ey=ss.get('ey'),short_vy=ss.get('vy'),
             long_risk=lr,short_risk=sr,opposite_trend=bool(ls.get('ey',0)*ls.get('vy',0)<0 and ss.get('ey',0)*ss.get('vy',0)>0),
             segment_started=bool(head.get('api_start_ns')),after_start=both,arrival=arr,
             shift_us=(seen-start)/1000 if start is not None and seen is not None else None,
             front=head,tail=tail,check=check,probe=l.get('segment_probe'),wait=l.get('segment_wait'),actual_yield=actual,
             long_evidence=stamp(l),short_evidence=stamp(s),later=succ)
        if actual:
            assert arr=='during_api' and l['segment_code']==0
        opportunities.append(record)
    return dict(ledger,error=None,clock_width_us=(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])/1000,
        clock_consistent=raw['clock_consistent'],issues=len(issues),dpu_us=raw['dpu_us'],
        contact=sum(bool({c['object_name'] for c in contacts['events'] if c['vehicle']==v and
                          c['object_name'].startswith('FullRoute_')}) for v in row['case']['vehicles'])),opportunities,issues


def choose_model(dest,pairs):
    # One strict rescue warrants repetition, while the causal admission
    # threshold still requires at least two independent improvements.
    scored=[]
    for lead in (520,360,240):
        rows=[p for p in pairs if p['lead_ms']==lead and p['reference']=='twice19' and p['strict']]
        gains=[p['delta_third_cm'] for p in rows if p['delta_third_cm'] is not None]
        rescues=sum(bool(p['reference_rod'] and p['candidate_clean']) for p in rows)
        costs=sum(bool(p['candidate_rod'] and p['reference_clean']) for p in rows)
        scored.append(dict(lead_ms=lead,n=len(rows),rescues=rescues,new_contacts=costs,
            median_cm=float(np.median(gains)) if gains else None,
            eligible=len(rows)>=2 and not costs and (rescues>=2 or sum(x>=1 for x in gains)>=2)))
    options=[p for p in scored if p['eligible']]
    priorities=options or [p for p in scored if p['rescues'] and not p['new_contacts']]
    lead=max(priorities,key=lambda p:(p['rescues'],p['median_cm'] or 0))['lead_ms'] if priorities else 360
    write_json(dest/'model_selection.json',dict(lead_ms=lead,qualified=bool(options),
        reason='independent check of the strongest development observation' if priorities else 'middle fallback',screen=scored))


def run(out,stage,dest):
    limits=read(SCREEN)['thresholds']
    folder=out/stage
    _,rows=open_schedule(folder/'gate3_freeze.json')
    dest.mkdir(parents=True,exist_ok=True)
    ledgers,planes,commands,paths,pairs,opportunities,issues=[],[],[],[],[],[],[]
    for row in rows:
        if stage.startswith('model'):
            l,p,c,t,q=model_trial(out,folder,row,limits)
            planes.extend(p);commands.extend(c);paths.extend(t);pairs.extend(q)
        else:
            l,o,error=segment_trial(out,folder,row,limits)
            opportunities.extend(o); issues.extend(dict(id=row['id'],**e) for e in error)
        ledgers.append(l)
    emit(dest/f'{stage}_ledger.csv',ledgers)
    if stage.startswith('model'):
        for name,values in [('aircraft',planes),('commands',commands),('paths',paths),('pairs',pairs)]:
            emit(dest/f'{stage}_{name}.csv',values)
        if stage=='model-development': choose_model(dest,pairs)
    else:
        write_json(dest/f'{stage}_opportunities.json',opportunities)
        emit(dest/f'{stage}_identity_issues.csv',issues)
    print(stage,len(ledgers),'slots',len(pairs),'pairs',dict(Counter(r['arrival'] for r in opportunities)),
          'actual yields',sum(r['actual_yield'] for r in opportunities),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=STAGES)
    p.add_argument('out',type=Path,nargs='?',default=DEFAULT)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    run(a.out,a.stage,a.dest or a.out/'analysis')
