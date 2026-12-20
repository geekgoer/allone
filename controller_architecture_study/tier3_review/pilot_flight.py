"""Freeze and audit three-aircraft crossovers on the private model bank."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from random import Random
from shutil import copyfile

import numpy as np

from .pilot_offline import TIMES, phase
from .pilot_runtime import OUT, read, sha, write
from ..airsim_command_timing.admission_trial_identity import reconcile
from ..airsim_command_timing.base19_trials import PLUGIN, configure
from ..airsim_command_timing.capacity_study import api_intervals
from ..airsim_command_timing.phase_capacity_screen import aligned
from ..airsim_command_timing.frozen_schedule import open_schedule
from ..airsim_command_timing.fullroute_plan import gates
from ..airsim_command_timing.gate3_timing import freeze as freeze_layout
from ..airsim_command_timing.gate_risk import gate_frame
from ..airsim_command_timing.gate_risk_audit import emit
from ..airsim_command_timing.local53_fleet_audit import per_lane, match
from ..airsim_command_timing.model_segment_trials import lane_geometry, releases, window_anchor
from ..airsim_command_timing.gate_rescue19 import ANCHOR, path_points
from ..airsim_command_timing.parallel48_model_audit import spatial_sample, observed_state
from ..airsim_command_timing.parallel48_audit import peak, quantiles
from ..airsim_command_timing.route_gust_audit import wind_evidence


STAGES=('technical','model','timing')
ARMS={'technical':('fixed19','fixed25','fixed28'),
      'model':('fixed26','switch','new_only'),'timing':('once30','twice25','once26')}
OPENING=1.77


def scene(seed, direction):
    c=lane_geometry(direction,[0,0,0],0.)
    rng=Random(seed)
    c['initial_offsets']=[[x+rng.uniform(-.012,.012) for x in offset] for offset in c['initial_offsets']]
    c['gate_widths']={v:{'3':OPENING+c['bar_m']} for v in c['vehicles']}
    c['pilot_seed']=seed
    return c


def blocks(stage):
    if stage=='technical':return [(121900,1,0,0,0)]
    if stage=='model':return [(122001,1,0,-17,0),(122002,1,1,28,0),(122003,-1,-1,45,0)]
    return [(122101,1,0,0,355),(122102,-1,-1,-33,355),
            (122101,1,0,0,143),(122102,-1,-1,-33,143)]


def rows(stage, background=25):
    arms=ARMS[stage]; pos=0
    old_wind=read(ANCHOR/'wind.json')['schedule']
    for block,(seed,direction,sign,shift,lead) in enumerate(blocks(stage),1):
        for n in range(3):
            rotation=(n+block-1)%3
            roles=arms[rotation:]+arms[:rotation]
            c=scene(seed,direction); vs=c['vehicles']; c['fleet48_gates']=[]
            for i in range(3):
                fs=[gate_frame(c,i,g)[:2] for g in (2,3)]
                c['fleet48_gates'].append([np.r_[center[:2],normal[:2]].tolist() for center,normal in fs])
            gate_ms=[round(g[2]*1000) for g in c['gate_times']]
            rng=Random(seed+19); staggers=[rng.randint(-3,3)+4*i for i in range(3)]
            base_phase=[(g - (455 if stage=='model' else 355)+ds)%106
                        for g,ds in zip(gate_ms,staggers)]
            c['initial_phase_ms']=base_phase
            additions=[]; change={}; bounds={}; anchors={}; expected={}
            for i,(v,role,g,p) in enumerate(zip(vs,roles,gate_ms,base_phase,strict=True)):
                base=list(range(p,c['duration_ms'],106))
                if stage=='technical':
                    selected={t:int(role[5:]) for t in base}; bounds[v]=[g-500,g]
                elif stage=='model':
                    mids=[t+53 for t in base if 0<g-(t+53)<=500 and g-(t+53)>=23]
                    additions.extend((i,t) for t in mids)
                    picked=[t for t in sorted(base+mids) if 0<g-t<=500]
                    selected={t:TIMES[role][phase((g-t)/1000)] for t in picked}; bounds[v]=[g-500,g]
                    assert {phase((g-t)/1000) for t in picked}=={0,1,2}
                else:
                    start=window_anchor(g/1000,p,lead); anchors[v]=start; bounds[v]=[start,start+106]
                    assert (300<g-start<=400 if lead==355 else 100<g-start<=200)
                    selected={start:int(role[-2:])}
                    if role=='twice25':
                        additions.append((i,start+53)); selected[start+53]=25
                change.update({(i,t):selected.get(t,background) for t in base})
                change.update({(i,t):selected[t] for lane,t in additions if lane==i})
                expected[v]=[[t,m] for t,m in selected.items() if bounds[v][0]<=t<bounds[v][1]]
                if stage!='timing':anchors[v]=min(t for t,_ in expected[v])
            jobs=releases(c,base_phase,change,additions)
            c=configure(c,jobs,65); c.update(fleet48_mode='fixed',fleet48_dispatch='D',api_budget_us=c['duration_ms']*1000)
            c['recovery'].update(hetero_grid=True,half_width_m=OPENING/2-c['body_plus_margin_m'])
            pos+=1
            yield dict(id=f'{stage}_{block:02d}_{rotation+1}',batch=stage,arm='triple',order=pos,block=block,
                case=c,jobs=jobs,roles=dict(zip(vs,roles)),bounds=bounds,anchors=anchors,expected=expected,
                phase_ms=base_phase,stagger_ms=staggers,lead_ms=lead,background=background,
                direction=direction,wind_direction=sign,condition='calm' if not sign else 'wind+' if sign>0 else 'wind-',
                wind=[[t+shift,[0.,sign*abs(w[1]),0.]] for t,w in old_wind])


def freeze(out,stage,background,runtime=None):
    r=runtime or out/'runtime'; folder=out/stage
    if (folder/'gate3_freeze.json').exists():raise FileExistsError(folder)
    planned=list(rows(stage,background)); binary=r/'arm_resources/ps_central_admission'
    freeze_layout(folder,planned,stage,53,profile_path=r/'profile.json',binary_sha256=sha(binary),
                  model_manifest_sha256=sha(r/'model_manifest.json'),plugin_sha256=sha(PLUGIN),
                  plan_source_sha256=sha(Path(__file__)),budget_us=22_140_000,
                  available_online=('known route and command-safe current samples; shadow only'))
    assert len(planned)==dict(technical=3,model=9,timing=12)[stage]
    assert all(p['admission']['feasible'] for p in planned)
    sim=read(folder/'sim_model16.json')
    for v,xyz in zip(planned[0]['case']['vehicles'],planned[0]['case']['offsets'],strict=True):
        sim['Vehicles'][v].update(zip('XYZ',xyz))
    write(folder/'sim_model16.json',sim)
    dest=folder/'runtime'; (dest/'arm_resources').mkdir(exist_ok=True)
    copyfile(binary,dest/'arm_resources/ps_central_admission')
    for f in ('board_binary.txt','goldens_board.json'):
        if (r/f).is_file():copyfile(r/f,dest/f)
    print(stage,len(planned),'min slack',min(p['admission']['min_slack_us'] for p in planned))


def check_geometry(c,actors):
    by={a['name']:a for a in actors}
    for i,v in enumerate(c['vehicles']):
        center,_,right,_,_=gate_frame(c,i,3); g=list(gates(c,i))[2]
        l,r=(by[f'FullRoute_{v}_3_{side}'] for side in ('left','right'))
        x,y=(np.asarray(k['position']) for k in (l,r))
        assert abs((y-x)@right-l['actor_scale'][1]-r['actor_scale'][1]-OPENING)<.0002
        assert np.linalg.norm((x+y)/2-center-c['offsets'][i])<.0002
        assert all('static mesh' in k['collision_body'] and abs(np.array(k['orientation'])@g.orientation)>1-1e-6 for k in (l,r))


def audit(out,stage,dest):
    folder=out/stage; _,stream=open_schedule(folder/'gate3_freeze.json'); planned=list(stream)
    dest.mkdir(parents=True,exist_ok=True); trials=[]; lane=[]; command=[]; spans=[]
    for row in planned:
        name=row['id']; p=folder/name; marker=folder/'positions'/f'{name}.json'
        state=read(marker)['state'] if marker.is_file() else 'not_run'; case=row['case']
        trial=dict(trial=name,block=row['block'],wind=row['condition'],lead_ms=row['lead_ms'],state=state,unknown=3)
        trials.append(trial)
        needed=('config','result','adoption_wire','contact','gates','wind','tracks','start_clock')
        missing=[f for f in needed if not (p/f'{f}.json').is_file()]
        if missing:
            trial['missing']=';'.join(missing); continue
        config,raw,wire,hits,actors,wind,tracks,clock=[read(p/f'{f}.json') for f in needed]
        origin=clock['release_origin_ns']; assert config['case']==case and config['jobs']==row['jobs']
        history,issues=reconcile(raw,wire,read(marker)['nonce'],origin,config['trial_command_base'])
        emit(dest/f'{name}_identity_issues.csv',issues)
        flags=wind_evidence(wind,dict(Drone2=tracks['Drone2']),origin,row,30)
        check_geometry(case,actors)
        by=defaultdict(list)
        for n,(j,f) in enumerate(zip(raw['requests'],row['jobs'],strict=True),1):
            assert j['tag']==n and all(j[k]==f[k] for k in ('vehicle','model','release_ms','period_ms'))
            assert j.get('inferred_model',f['model'])==f['model']
            by[j['vehicle']].append(j)
        own=[]; all_commands=[]
        for i,(v,role) in enumerate(row['roles'].items()):
            q,c=per_lane(case,i,by[v],tracks[v],history[v],[e for e in hits['events'] if e['vehicle']==v],origin,
                         row['bounds'][v],raw['clock_consistent'] and not any(x['vehicle']==v for x in issues))
            window=[x for x in c if x['release_ms'] in {t for t,m in row['expected'][v]}]
            after=[x for x in c if x['release_ms']>=row['bounds'][v][1] and x['role']=='base'][:2]
            anchor=row['anchors'][v]; first=next(x for x in c if x['release_ms']==anchor)
            prev=max((x for x in c if x['release_ms']<anchor),key=lambda x:x['release_ms']); frame=gate_frame(case,i,3)
            jmap={x['tag']:x for x in by[v]}; pre=observed_state(jmap[first['tag']],frame)
            early=observed_state(jmap[prev['tag']],frame)
            lane_track=[x for x in tracks[v] if x['host_ns']>=origin]
            path=path_points(lane_track,frame,origin,[dict(adopted_ms=x['adopt_ms'],tag=x['tag'],
                             roll_command=jmap[x['tag']].get('command_rates_throttle',[None])[0])
                             for x in c if x['adopt_ms'] is not None],q['contact_hi_ms'])
            p2=spatial_sample(path,-3.); position=aligned(tracks[v],origin+round(p2['t_ms']*1e6)) if p2 else None
            qs=dict(q,trial=name,block=row['block'],flight_role=role,wind=row['condition'],lead_ms=row['lead_ms'],anchor=anchor,
                    progress_before_action=bool(p2 and p2['t_ms']<anchor),window_expected=len(window),window_on_time=sum(x['on_time'] for x in window),
                    window_before_gate=sum(x['on_time'] and q['gate3_ms'] is not None and x['adopt_ms']<q['gate3_ms'] for x in window),
                    window_api_us=sum(x['api_us'] for x in window),window_service_us=sum(x['ps_service_us'] for x in window),
                    window_adopted_ms=[x['adopt_ms'] for x in window],window_actual_models=[x['model'] for x in window],
                    next2=len(after)==2 and all(x['on_time'] for x in after),next2_adopted_ms=[x['adopt_ms'] for x in after],
                    last_common_on_time=prev['on_time'],clock_width_us=(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])/1000,
                    wind_valid=flags['valid'],wind_returns=[x['return_ms'] for x in flags['steps']])
            own.append(qs); lane.append(qs)
            spans.append(dict(trial=name,block=row['block'],vehicle=v,role=role,lead_ms=row['lead_ms'],
                anchor=anchor,pre_action=pre,last_common=early,pose_at_3m=position,path=path))
            for x in c:
                j=jmap[x['tag']]; job=dict(x,trial=name,flight_role=role,window=x in window,after=x in after,
                    sample_version=j.get('sample_adopted_id'),physical_output=j.get('dnn_output'),
                    previous_output=jmap.get(x['previous'],{}).get('dnn_output'),
                    input_ms=(j['input_end_ns']-j['input_begin_ns'])/1e6 if j.get('input_end_ns') and j.get('input_begin_ns') else None,
                    sample_to_adoption_ms=x['adopt_ms']-x['sample_ms'] if x['adopt_ms'] is not None and x['sample_ms'] is not None else None,
                    sampled_tau_ms=case['gate_times'][i][2]*1000-x['sample_ms'] if x['sample_ms'] is not None else None,
                    planned_tau_ms=case['gate_times'][i][2]*1000-x['release_ms'],
                    input_status=j.get('status'),visible_ms=j['visible_ns']/1e6 if j.get('visible_ns') else None)
                all_commands.append(job)
                if x in window or x in after or not x['on_time']:command.append(job)
        assert raw['dpu_us']==sum(x['api_us'] for x in all_commands)
        intervals=[z for j in raw['requests'] for z in api_intervals(j)]
        trial.update(unknown=sum(not q['known'] for q in own),wind_valid=flags['valid'],contact=sum(q['contact'] is True for q in own),
            clean=sum(q['clean_finish'] is True for q in own),on_time=sum(x['on_time'] for x in all_commands),planned=len(all_commands),
            api_us=raw['dpu_us'],service_us=sum(x['ps_service_us'] for x in all_commands),version_issue=len(issues),
            gaps250=sum(q['max_gap_ms']>250 for q in own),finish_without_contact=all(q['clean_finish'] for q in own),
            peak53_us=peak(intervals,53),peak106_us=peak(intervals,106),peak180_us=peak(intervals,180),
            input_ms=quantiles(x['input_ms'] for x in all_commands if x['input_ms'] is not None),
            queue_ms=quantiles(x['dpu_start_ms']-x['ready_ms'] for x in all_commands if x['dpu_start_ms'] is not None),
            sample_to_adoption_ms=quantiles(x['sample_to_adoption_ms'] for x in all_commands if x['sample_to_adoption_ms'] is not None),
            send_to_receive_ms=quantiles(x['received_ms']-x['send_ms'] for x in all_commands if x['received_ms'] is not None and x['send_ms'] is not None))
        print(stage,name,trial['on_time'],trial['planned'],trial['contact'],flush=True)
    emit(dest/f'{stage}_trials.csv',trials); emit(dest/f'{stage}_aircraft.csv',lane); emit(dest/f'{stage}_commands.csv',command)
    write(dest/f'{stage}_trajectories.json',spans)
    by={(x['trial'],x['vehicle']):x for x in spans}; groups=defaultdict(dict); pairs=[]
    for x in lane:groups[x['block'],x['vehicle']][x['flight_role']]=x
    for block in sorted({r['block'] for r in planned}):
        for v in planned[0]['case']['vehicles']:
            for a,b in combinations(ARMS[stage],2):
                x,y=(groups[block,v].get(k) for k in (a,b))
                p=dict(block=block,vehicle=v,reference=a,candidate=b,known=bool(x and y and x['known'] and y['known']))
                pairs.append(p)
                if not (x and y):continue
                s,t=by[x['trial'],v],by[y['trial'],v]
                checks=[match(s[k],t[k]) for k in ('pose_at_3m','last_common','pre_action')]
                w0,w1=x['wind_returns'],y['wind_returns']
                p.update(reference_trial=x['trial'],candidate_trial=y['trial'],wind=x['wind'],lead_ms=x['lead_ms'],
                         reference_contact=x['contact'],candidate_contact=y['contact'],reference_clean=x['clean_finish'],
                         candidate_clean=y['clean_finish'],reference_next2=x['next2'],candidate_next2=y['next2'],
                         actions_and_successors_valid=bool(x['window_expected']==x['window_on_time'] and
                           y['window_expected']==y['window_on_time'] and x['next2'] and y['next2']),
                         pre_match=checks,strict=bool(p['known'] and all(q.get('passed') for q in checks) and x['progress_before_action'] and
                           y['progress_before_action'] and x['wind_valid'] and y['wind_valid'] and len(w0)==len(w1) and
                           all(abs(u-v)<=30 for u,v in zip(w0,w1)) and x['last_common_on_time'] and y['last_common_on_time']),
                         delta_window_api_us=y['window_api_us']-x['window_api_us'],
                         delta_window_service_us=y['window_service_us']-x['window_service_us'])
                for k in ('third_cm','bend_cm','min_cm','gate3_ms'):
                    p[f'delta_{k}']=y[k]-x[k] if x[k] is not None and y[k] is not None else None
    emit(dest/f'{stage}_pairs.csv',pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=('freeze','audit')); p.add_argument('stage',choices=STAGES)
    p.add_argument('--out',type=Path,default=OUT); p.add_argument('--dest',type=Path); p.add_argument('--runtime',type=Path)
    p.add_argument('--background',type=int,choices=(19,25),default=25)
    a=p.parse_args()
    if a.mode=='freeze':freeze(a.out,a.stage,a.background,a.runtime)
    else:audit(a.out,a.stage,a.dest or a.out/'analysis')
