"""Rebuild single-aircraft comparisons from the original tracks and receipts."""
import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import numpy as np

from .complement_plan import MODELS, OUT, VEHICLE, freeze, realtime_rows, short_rows, validate_geometry
from .pilot_runtime import read, sha, write
from .prepare import TRAIN
from ..airsim_command_timing.admission_trial_identity import reconcile
from ..airsim_command_timing.control_boundary_geometry import measure
from ..airsim_command_timing.fullroute_plan import gates, reference
from ..airsim_command_timing.gate_risk import gate_frame
from ..airsim_command_timing.gate_risk_audit import emit
from ..airsim_command_timing.gate_guard_audit import rotation
from ..airsim_command_timing.local53_fleet_audit import per_lane
from ..airsim_command_timing.phase_capacity_screen import aligned
from ..airsim_command_timing.route_gust_audit import wind_evidence
from ..airsim_command_timing.run_exit_period import next_gate_time
from ..airsim_command_timing.run_fullroute import track_metrics
from ..airsim_command_timing.speed_contact_plan import BODY
from ..airsim_command_timing.turn_score import spatial_score


STAGES=('tech','screen','holdout','timing','rttech','dev','formal')
RADIUS=(5.,4.,3.,2.,1.,.5,0.,-.5)


def phase_states(track, gate, origin, before_ms):
    center=np.asarray(gate.center)
    basis=rotation(gate.orientation).T
    points=[]
    values=np.array([basis@(np.asarray(p['position'])-center) for p in track])
    for x in RADIUS:
        i=next((i for i,(p,q) in enumerate(zip(values,values[1:])) if p[0]<-x<=q[0]),None)
        if i is None:continue
        a,b=track[i:i+2]
        ratio=(-x-values[i][0])/(values[i+1][0]-values[i][0])
        when=(a['host_ns']+(b['host_ns']-a['host_ns'])*ratio-origin)/1e6
        s=aligned(track,origin+round(when*1e6))
        speed=s.get('velocity') if s else None
        points.append(dict(remaining_m=x,t_ms=when,before_first=before_ms is not None and when<before_ms,
            right_m=float(values[i][1]+ratio*(values[i+1][1]-values[i][1])),
            lateral_velocity=None if speed is None else float(basis[1]@speed),
            quaternion=s.get('quaternion') if s else None))
    return points


def gate_evidence(c, track, bars, origin, contact):
    frame={x['name']:x for x in bars}
    cut=[t for t in track if not contact or t['sim_ns']<contact]
    metrics=track_metrics(cut,c,0,None)
    rows=[]
    for i,g in enumerate(gates(c,0)):
        names={name:f'FullRoute_{VEHICLE}_{g.index}_{name}' for name in ('left','right','top','bottom')}
        basis=rotation(g.orientation).T
        center=np.array(g.center)+c['offsets'][0]
        actors=[frame[n] for n in names.values()]
        boxes=[dict(name=k,center=(basis@(np.array(a['position'])-center)).tolist(),half=a['actor_scale'])
               for k,a in zip(names,actors)]
        open_m=boxes[1]['center'][1]-boxes[1]['half'][1]-boxes[0]['center'][1]-boxes[0]['half'][1]
        exp=c.get('gate_widths',{}).get(VEHICLE,{}).get(str(g.index),c['width_m'])-c['bar_m']
        assert abs(open_m-exp)<.002 and all(abs(np.array(a['orientation'])@g.orientation)>1-1e-6 for a in actors)
        material=[s for s in cut if abs(basis[0]@(np.array(s['position'])-g.center))<1.2]
        close=[measure(s['position'],s['quaternion'],g.center,basis,boxes,BODY,.043)
               for s in material]
        margin=metrics['margin_by_gate_m'][i]
        rows.append(dict(gate=g.index,opening_m=open_m,margin_cm=None if margin is None else 100*margin,
            before_contact_cross_ms=next_gate_time(cut,g,origin),
            min_expanded_bar_gap_cm=min((100*m['expanded'] for m in close),default=None),
            signed_side_gap_min_cm=min((100*min(m['side_gaps'][s] for s in ('left','right')) for m in close),default=None)))
    return rows


def retained(out,stage):
    f=out/'freeze'/f'{stage}.json'
    if not f.exists():return
    assert sha(f)==f.with_suffix('.sha256').read_text().strip()
    for p in sorted(out.glob(stage+'*')):
        if not p.is_dir() or not (p.name==stage or p.name.startswith(stage+'_')):continue
        for row in read(f):
            marker=p/'positions'/f"{row['id']}.json"
            if marker.exists():yield p/row['id'],row,read(marker),p.name


def real_data(path,row,marker):
    c=read(path/'config.json')['case']
    d=read(path/'result.json'); raw_wire=read(path/'adoption_wire.json')
    config=read(path/'config.json')
    origin=d['server_origin_ns']
    journal,issues=reconcile(d,raw_wire,marker['nonce'],origin,config['trial_command_base'])
    all_track=read(path/'tracks.json')[VEHICLE]
    clock=read(path/'start_clock.json')
    # The collector records the actual paused initial condition before the
    # resume RPC. The first successful input can be several releases later.
    paused=next((x for x in reversed(all_track) if x['host_ns']<clock['resume_call_ns']),None)
    track=[x for x in all_track if x['host_ns']>=origin]
    events=[x for x in read(path/'contact.json')['events'] if x['vehicle']==VEHICLE and
            (not track or x['sim_ns']>=track[0]['sim_ns'])]
    begin=row.get('begin',row.get('windows',[[0]])[0][0])
    end=row.get('stop',row.get('windows',[[0],[0]])[-1][-1]+106)
    q,commands=per_lane(c,0,d['requests'],track,journal[VEHICLE],events,origin,(begin,end),
                        bool(d['clock_consistent'] and not issues))
    assert len(commands)==len(config['jobs'])
    by={x['tag']:x for x in d['requests']}
    real_updates=raw_wire[VEHICLE].get('events',[])
    adopt_map={x['id']:x for x in real_updates}
    for x,planned in zip(commands,config['jobs'],strict=True):
        src=by[x['tag']]
        assert x['release_ms']==planned['release_ms']
        assert x['model'] is None or x['model']==planned['model']
        x['planned_model']=planned['model']
        x.update(sample_version=src.get('sample_adopted_id'),board_output=src.get('dnn_output'),
                 ready_count=src.get('ready_count'),edf_first_tag=src.get('edf_first_tag'),
                 native_command=src.get('command_rates_throttle'),state={k:src.get(k) for k in
                 ('position','velocity','quaternion','raw237')},
                 adopted_sim_ns=adopt_map.get(x['wire_id'],{}).get('applied_sim_ns'),
                 input_ms=(src['input_end_ns']-src['input_begin_ns'])/1e6 if
                 'input_begin_ns' in src and 'input_end_ns' in src else None)
    assert sum(x['api_us'] for x in commands)==d['dpu_us']
    q['paused_start']=paused
    return c,track,commands,events,read(path/'gates.json'),origin,issues,q


def step_data(path):
    p=read(path/'step.json'); c=p['spec']['case']
    track=p['track']; origin=p.get('physics_begin_ns')
    commands=[]
    for j in p['commands']:
        state=dict(j['state'],raw237=j.get('raw237'))
        known=p.get('journal',{}).get('events',[])
        match=next((a for a in known if a['id']==j['tag']),None)
        accepted=bool(match and j.get('adopted_wall_ns')==match['adopted_ns'])
        commands.append(dict(tag=j['tag'],previous=j['previous'],sample_version=j['previous'],
            release_ms=j['release_ms'],sample_ms=state['ms'],adopt_ms=(j['adopted_sim_ns']-origin)/1e6 if accepted else None,
            on_time=accepted and j.get('adoption_steps',999)<=12,model=j['model'],planned_model=j['model'],
            api_us=j.get('api_us',0),state=state,board_output=j.get('output'),native_command=j.get('command'),
            adoption_steps=j.get('adoption_steps'),adoption_sim_ns=j.get('adopted_sim_ns')))
    return c,track,commands,p['contacts'],p.get('bars',[]),origin,[],dict(error=p.get('error'),grid=p['qualified_grid'],
        unknown=p.get('collision_api',False) and not p['contacts'])


def summarize(path,row,marker,series):
    layout=row['case']['layouts'][0]
    g3=row['case']['gate_times'][0][2]
    out=dict(trial=row['id'],series=series,block=row['block'],arm=row['arm'],aliases=row.get('aliases',[row['arm']]),
             repeat=row.get('repeat',row['arm']=='repeat19'),direction=row['case']['direction'],wind=row['wind_sign'],
             shape=row['case']['shape'],g3_signed_accel=float(reference(layout,g3,2)[1]),
             lead=row.get('lead'),record=marker['state'],known=False,clean=False,bar_contact=None,
             anchor=row.get('begin',row.get('windows',[[26]])[0][0]))
    stepping=(path/'step.json').exists()
    required=('config','result','adoption_wire','contact','gates','tracks')
    if not stepping and not all((path/f'{x}.json').exists() for x in required):
        out['error']=read(path/'failure.json').get('error') if (path/'failure.json').exists() else marker.get('reason')
        return out,[],[],[]
    c,track,commands,events,bars,origin,issues,stats=step_data(path) if stepping else real_data(path,row,marker)
    weather=None if stepping or not (path/'wind.json').is_file() else wind_evidence(
        read(path/'wind.json'),{VEHICLE:track},origin,row,30)
    named=[e for e in events if e['object_name'] in {x['name'] for x in bars}]
    hit=min(named,key=lambda x:x['sim_ns'],default=None)
    unknown=stats.get('unknown') or (not events and any(x.get('collision') for x in track))
    known=bool(track and commands and not stats.get('error') and not unknown)
    alive=[t for t in track if not hit or t['sim_ns']<hit['sim_ns']]
    gate_rows=gate_evidence(c,track,bars,origin,hit['sim_ns'] if hit else None) if track and bars else []
    goal=[3] if 'begin' in row else [1,2,3,4]
    chosen=[x for x in gate_rows if x['gate'] in goal]
    reached=all(x['margin_cm'] is not None and x['margin_cm']>-100*c['body_plus_margin_m'] for x in chosen)
    end=origin+row['end']*10**6 if stepping and origin else (origin+c['route_finish_ms']*10**6 if origin else None)
    coverage=bool(track and end is not None and track[-1]['host_ns']>=end-200*10**6)
    span=[spatial_score(alive,origin,c['layouts'][0],*z) for z in c['score_spans_m'][0]] if alive else []
    if 'begin' in row and c['shape']!='single': span=span[-1:]
    complete_scores=[z['equivalent_cm'] for z in span if 'equivalent_cm' in z]
    first=next((x for x in commands if x['release_ms']==out['anchor']),{})
    if first.get('state',{}).get('position') is None: first={}
    window=next((x for x in gate_rows if x['gate']==3),{})
    gate_cross=window.get('before_contact_cross_ms')
    last_w=row.get('stop',row.get('windows',[[0],[0]])[-1][-1]+106)
    next2=[x for x in commands if x['release_ms']>=last_w][:2]
    kept=[k['adopt_ms'] for k in commands if k['on_time'] and k['adopt_ms'] is not None]
    matched_window=[k for k in commands if out['anchor']<=k['release_ms']<last_w]
    first_extra=next((x for x in matched_window if x['release_ms']==out['anchor']+53),None)
    fresh_extra=bool(first_extra and first_extra.get('sample_version')==first.get('tag') and
        first.get('adopt_ms') is not None and first_extra.get('sample_ms') is not None and
        first_extra['sample_ms']>=first['adopt_ms'])
    protected={}
    windows=[(3,out['anchor'],last_w)] if 'windows' not in row else [
        (g,win[0],win[-1]+106) for g,win in zip((2,3),row['windows'])]
    for gate,start,after in windows:
        here=[x for x in commands if start<=x['release_ms']<after]
        later=[x for x in commands if x['release_ms']>=after and x.get('role')!='inserted'][:2]
        crossing=next((x['before_contact_cross_ms'] for x in gate_rows if x['gate']==gate),None)
        protected[gate]=dict(api_us=sum(x['api_us'] for x in here),count=len(here),
            adopted=sum(x['on_time'] for x in here),
            before=sum(x['on_time'] and crossing is not None and x['adopt_ms']<crossing for x in here),
            next2=len(later)==2 and all(x['on_time'] for x in later),
            next2_releases=[x['release_ms'] for x in later],
            next2_adoption_ms=[x['adopt_ms'] for x in later])
    speed=[float(np.linalg.norm(x['velocity'])) for x in track]
    anchor_ms=first.get('sample_ms')
    prehistory=[aligned(track,origin+round((anchor_ms-dt)*1e6)) for dt in range(500,0,-50)] if anchor_ms is not None else None
    queues=[x['dpu_start_ms']-x['ready_ms'] for x in commands
            if x.get('dpu_start_ms') is not None and x.get('ready_ms') is not None]
    delivery=[x['adopt_ms']-x['sample_ms'] for x in commands
              if x.get('adopt_ms') is not None and x.get('sample_ms') is not None]
    out.update(known=known,error=stats.get('error'),physical_grid=stats.get('grid'),bar_contact=bool(hit) if known or hit else None,
        contact_name=hit['object_name'] if hit else None,contact_sim_ns=hit['sim_ns'] if hit else None,
        contact_ms=hit and (hit['sim_ns']-track[0]['sim_ns'])/1e6 if track else None,
        wind_valid=weather['valid'] if weather else None,wind_pulse=weather['steps'] if weather else None,
        clean=bool(known and not events and reached and coverage),coverage_to_end=coverage,unknown=bool(unknown),
        ordered=sum(x['margin_cm'] is not None for x in gate_rows),next2=len(next2)==2 and all(x['on_time'] for x in next2),
        counts=len(commands),ontime=sum(x['on_time'] for x in commands),window_calls=len(matched_window),
        max_gap_ms=max(np.diff(kept),default=0),api_us=sum(x['api_us'] for x in commands),
        ps_service_us=sum(x.get('ps_service_us',x['api_us']) for x in commands),
        queue_p95_ms=float(np.percentile(queues,95)) if queues else None,
        sample_to_adopt_p95_ms=float(np.percentile(delivery,95)) if delivery else None,
        window_api_us=sum(x['api_us'] for x in matched_window),
        by_window=protected,
        first_different_model=first.get('model'),first_different_adopt_ms=first.get('adopt_ms'),
        first_extra_adopt_ms=first_extra.get('adopt_ms') if first_extra else None,
        first_extra_uses_new_state=fresh_extra if first_extra else None,
        max_ready=max((x.get('ready_count') or 0 for x in commands),default=0),
        adopted_before_gate3=sum(k['on_time'] and gate_cross is not None and k['adopt_ms']<gate_cross for k in matched_window),
        clock_issues=len(issues),speed_ms_median=median(speed) if speed else None,speed_ms_max=max(speed,default=None),
        min_cm=min((x['margin_cm'] for x in gate_rows if x['margin_cm'] is not None),default=None),
        target_cm=min((x['margin_cm'] for x in gate_rows if x['gate'] in (2,3) and x['margin_cm'] is not None),default=None),
        gate2_cm=next((x['margin_cm'] for x in gate_rows if x['gate']==2),None),gate3_cm=window.get('margin_cm'),
        gate3_time=gate_cross,bend_cm=mean(complete_scores) if complete_scores and len(complete_scores)==len(span) else None,
        bend_spans=span,before=first.get('state'),before_frame=first.get('state',{}).get('frame'),
        before_sample_ms=first.get('sample_ms'),before_prev=first.get('sample_version'),
        prehistory=prehistory,
        before_start=stats.get('paused_start'),
        earliest_valid_sample=next((x['state'] for x in commands if x.get('state',{}).get('position') is not None),None))
    spatial=[]
    for g in list(gates(c,0))[1:3]:
        for mark in phase_states(alive,g,origin,out['before_sample_ms']): spatial.append(dict(mark,gate=g.index))
    return out,gate_rows,commands,spatial


def pos_delta(a,b):
    if not a or not b or any(a.get(k) is None or b.get(k) is None for k in ('position','velocity','quaternion')):
        return dict(pos=None,lat=None,vel=None,att=None,byte_equal=False,i8_equal=False)
    p=np.asarray(a['position'])-b['position']; v=np.asarray(a['velocity'])-b['velocity']
    q,r=[np.asarray(s['quaternion']) for s in (a,b)]
    has_raw=a.get('raw237') is not None and b.get('raw237') is not None
    x,y=(np.asarray(s['raw237'],dtype='f4') for s in (a,b)) if has_raw else (None,None)
    mean_,std_=normalization()
    def code(z):
        return np.clip(np.floor(16*(z-mean_)/std_+.5),-128,127).astype('i1')
    return dict(pos=float(np.linalg.norm(p)),lat=float(abs(p[1])),vel=float(np.linalg.norm(v)),
        att=float(2*np.arccos(np.clip(abs(q@r)/(np.linalg.norm(q)*np.linalg.norm(r)),0,1))),
        byte_equal=has_raw and np.array_equal(x,y),i8_equal=has_raw and np.array_equal(code(x),code(y)))


@lru_cache(maxsize=1)
def normalization():
    n=read(TRAIN/'normalization.json')
    return tuple(np.asarray(n[k],dtype='f4') for k in ('x_mean','x_std'))


def paired(a,b,stage):
    fixed_arms={'fixed19','fixed25','fixed26','fixed27','fixed28','fixed30','fixed_budget','repeat19'}
    starts_at_takeoff=stage in ('formal','dev','rttech') and bool(fixed_arms.intersection(a['aliases']+b['aliases']))
    key='before_start' if starts_at_takeoff else 'before'
    p=pos_delta(a.get(key),b.get(key))
    first=pos_delta(a.get('earliest_valid_sample'),b.get('earliest_valid_sample')) if starts_at_takeoff else p
    history=[pos_delta(x,y) for x,y in zip(a.get('prehistory') or [],b.get('prehistory') or [])]
    history=[x for x in history if x['pos'] is not None]
    real_ok=p['pos'] is not None and p['pos']<=.035 and p['vel']<=.18 and p['att']<=.09
    sample_ok=first['pos'] is not None and first['pos']<=.035 and first['vel']<=.18 and first['att']<=.09
    strict=bool(a.get('physical_grid') and b.get('physical_grid') and a['before_frame']==b['before_frame'] and
        a['before_prev']==b['before_prev'] and real_ok and p['pos']<=.01 and p['lat']<=.005 and p['vel']<=.05 and p['att']<=.02)
    usable=a['known'] and b['known'] and a['clean'] and b['clean']
    def delta(k):
        return b[k]-a[k] if usable and a[k] is not None and b[k] is not None else None
    denom=a.get('api_us')
    pct=100*(b['api_us']-denom)/denom if a.get('coverage_to_end') and b.get('coverage_to_end') and denom else None
    return dict(block=a['block'],direction=a['direction'],wind=a['wind'],lead=a.get('lead'),first=a['arm'],second=b['arm'],
        first_aliases=a['aliases'],second_aliases=b['aliases'],
        first_repeat=a.get('repeat',False),second_repeat=b.get('repeat',False),shape=a.get('shape'),
        first_id=a['trial'],second_id=b['trial'],start_only=starts_at_takeoff,**p,rt_qualified=real_ok,strict=strict,
        initial_valid_sample_pos=first['pos'],initial_valid_sample_vel=first['vel'],initial_valid_sample_att=first['att'],
        initial_valid_sample_qualified=sample_ok,
        prehistory_points=len(history),prehistory_max_pos=max((x['pos'] for x in history),default=None),
        prehistory_max_vel=max((x['vel'] for x in history),default=None),
        prehistory_max_att=max((x['att'] for x in history),default=None),
        known=a['known'] and b['known'],usable=usable,bar_first=a['bar_contact'],bar_second=b['bar_contact'],
        clean_first=a['clean'],clean_second=b['clean'],gap_first=a.get('max_gap_ms'),gap_second=b.get('max_gap_ms'),
        min_cm=delta('min_cm'),target_cm=delta('target_cm'),gate2_cm=delta('gate2_cm'),gate3_cm=delta('gate3_cm'),
        bend_cm=delta('bend_cm'),pct_api=pct,window_api_us=(
            b['window_api_us']-a['window_api_us'] if a.get('known') and b.get('known') else None),
        matched_cost=pct is not None and abs(pct)<=3)


def run(out,dest):
    dest.mkdir(parents=True,exist_ok=True)
    results={}
    for stage in STAGES:
        pairs=[]; states=[]; gates_out=[]; cmds=[]; groups=defaultdict(list)
        for path,row,marker,series in retained(out,stage):
            try:
                s,g,c,p=summarize(path,row,marker,series)
            except (FileNotFoundError,KeyError,ValueError,AssertionError) as exc:
                s=dict(trial=row['id'],series=series,block=row['block'],arm=row['arm'],aliases=row.get('aliases',[row['arm']]),
                       direction=row['case']['direction'],wind=row['wind_sign'],lead=row.get('lead'),
                       record=marker['state'],known=False,clean=False,bar_contact=None,error=repr(exc))
                g,c,p=[],[],[]
            states.append(s)
            gates_out.extend(dict(x,trial=s['trial'],series=series) for x in g)
            cmds.extend(dict({k:v for k,v in x.items() if k!='state'},trial=s['trial'],series=series) for x in c)
            emit(dest/f"{series}_{row['id']}_physical_positions.csv",p)
            groups[(series,s['block'],s.get('lead'))].append(s)
        for z in groups.values():
            for a,b in combinations(z,2):
                pairs.append(dict(paired(a,b,stage),series=a['series'],repeat=a['arm']==b['arm'] or
                                  {a['arm'],b['arm']}=={'fixed19','repeat19'}))
        if states:
            results[stage]=states
            emit(dest/f'{stage}_trials.csv',states)
            emit(dest/f'{stage}_paired.csv',pairs)
            emit(dest/f'{stage}_gates.csv',gates_out)
            emit(dest/f'{stage}_commands.csv',cmds)
            print(stage,len(states),sum(s['clean'] for s in states),sum(s['bar_contact'] is True for s in states),flush=True)
    return results


def select(out,stage,rows):
    if stage=='screen':
        ranks=[]
        for m in MODELS:
            s=[x for x in rows if x['arm']==str(m) and not x['repeat'] and x.get('coverage_to_end') is not None]
            margins=[x['gate3_cm'] for x in s if x.get('gate3_cm') is not None]
            ranks.append(dict(model=m,clean=sum(x['clean'] for x in s),contacts=sum(x['bar_contact'] is True for x in s),
                              no_gap=sum(x['max_gap_ms']<=250 and x['counts']==x['ontime'] for x in s),
                              worst=min(margins,default=-1e9),api_us=median([x['api_us'] for x in s]) if s else 1e9))
        best=max(ranks,key=lambda x:(x['clean'],-x['contacts'],x['no_gap'],x['worst'],-x['api_us'],-x['model']))
        selected=best['model'] if best['clean'] else 26
        groups=defaultdict(dict)
        for x in rows:
            if x.get('shape')=='single' and x.get('coverage_to_end') is not None:
                groups[(x['series'],x['block'])][(int(x['arm']),x['repeat'])]=x
        noise=[abs(a['gate3_cm']-b['gate3_cm']) for z in groups.values() for m in (25,30)
            for a,b in [(z.get((m,False)),z.get((m,True)))] if a and b and a['clean'] and b['clean']]
        floor=max(.5,float(np.percentile(noise,90))) if noise else None
        others=[]
        if floor is not None:
            for m,n in combinations(MODELS,2):
                if {m,n}=={28,30}:continue
                by=defaultdict(list)
                for z in groups.values():
                    a,b=z.get((m,False)),z.get((n,False))
                    if not a or not b or not a['clean'] or not b['clean']:continue
                    if a['ontime']!=a['counts'] or b['ontime']!=b['counts']:continue
                    rule=paired(a,b,'screen')
                    if rule['rt_qualified']:by[a['direction']].append(rule['gate3_cm'])
                if min(len(by[1]),len(by[-1]))<2:continue
                values=[median(by[d]) for d in (1,-1)]
                if values[0]*values[1]<0 and min(map(abs,values))>floor:
                    others.append(dict(models=[m,n],values=values,margin=min(map(abs,values))))
        other=max(others,key=lambda x:(x['margin'],-x['models'][0],-x['models'][1]),default=None)
        p=out/'freeze/selection.json'
        if not p.exists():
            write(p,dict(strongest=selected,ranks=ranks,primary=[28,30],noise_p90_floor_cm=floor,other_pair=other))
            p.with_suffix('.sha256').write_text(sha(p)+'\n',encoding='ascii')
            freeze(out,'holdout',short_rows('holdout',selected,other=other['models'] if other else ()))
        return selected
    ranks={}
    sel=read(out/'freeze/selection.json')
    uniform=max((x for x in sel['ranks'] if x['model'] in (28,30)),
                key=lambda x:(x['clean'],-x['contacts'],x['no_gap'],x['worst'],-x['api_us']))['model']
    for direction in (1,-1):
        d=[x for x in rows if x.get('direction')==direction and x.get('api_us') is not None]
        reference_row=next((x for x in d if x['arm']=='route' and x['clean']),None)
        fixed=[x for x in d if x['arm'].startswith('budget')]
        near=[x for x in fixed if reference_row and x['coverage_to_end'] and
              abs(x['api_us']/reference_row['api_us']-1)<=.03]
        pool=near or fixed
        scores=lambda x:(x['clean'],-(x['bar_contact'] is True),x['ontime']==x['counts'],
            x['target_cm'] if x['target_cm'] is not None else -1e9,-(x['bend_cm'] or 0),-x['api_us'])
        chosen=max(pool,key=scores,default=None)
        if chosen:
            cfg=next(read(p/'config.json') for p,r,_,_ in retained(out,'dev') if r['id']==chosen['trial'])
            model=cfg['jobs'][0]['model']; period=cfg['jobs'][0]['period_ms']
        else:
            model,period=25,101
        ranks[str(direction)]=dict(model=model,period=period,uniform=uniform,strongest=sel['strongest'],
            near_development=bool(near),
            candidates=[dict(arm=x['arm'],api_us=x['api_us'],target_cm=x['target_cm'],clean=x['clean']) for x in fixed],
            route_api_us=reference_row['api_us'] if reference_row else None)
    p=out/'freeze/multibend_selection.json'
    if not p.exists():
        write(p,ranks)
        p.with_suffix('.sha256').write_text(sha(p)+'\n',encoding='ascii')
        rows,grid=realtime_rows('formal',read(out/'runtime/profile.json')['costs'],ranks)
        check={str(block):validate_geometry(next(r['case'] for r in rows if r['block']==block))
               for block in range(1,7)}
        freeze(out,'formal',rows)
        write(out/'freeze/formal_fixed_search.json',grid)
        write(out/'freeze/formal_geometry.json',check)
    return ranks


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--dest',type=Path)
    parser.add_argument('--select',choices=('screen','dev'))
    args=parser.parse_args()
    values=run(args.out,args.dest or args.out/'analysis/flights')
    if args.select: print('selection',select(args.out,args.select,values[args.select]))
