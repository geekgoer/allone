"""Frozen board flight comparisons for the gate-risk scheduler."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copyfile
from statistics import median

import numpy as np

from .fleet24 import check_calendar
from .fullroute_plan import reference, write_json
from .gate_risk import PREVIOUS, gate_frame, truth
from .gust45 import compared_wind, wind_measure
from .gust45_continue import registered_run
from .large_pool_flight import geometry, run_case, scene
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_study import table


MODELS = (16,3,7)
BUDGET_US = 12_969_670
DEV = (('single',4.25,1,61),('single',4.25,-1,61),
       ('reverse',4.43,1,62),('reverse',4.43,-1,62))
ARMS = ('keep','mid','m3','m7')


def prepare(out, n):
    out.mkdir(parents=True,exist_ok=True)
    for sub in ('runtime','profile'):
        (out/sub).mkdir(exist_ok=True)
    if not (out/'profile/profile.json').exists():
        copyfile(PREVIOUS/'profile/profile.json',out/'profile/profile.json')
    if not (out/'sim_model16.json').exists():
        sim=read(PREVIOUS/'sim_model16.json')
        sim['Vehicles']={v:spec for v,spec in sim['Vehicles'].items() if int(v[5:])<=n}
        write_json(out/'sim_model16.json',sim)


def case(n, definition, phase=None):
    shape,level,direction,seed=definition
    c=scene(n,shape,level,direction,seed,True)
    c.update(fixed_order_calendar=True,resume_lead_ms=22,api_budget_us=BUDGET_US,
             initial_phase_ms=phase if phase is not None else [180*i//n for i in range(n)])
    geometry(c)
    return c


def route_table(c):
    rows=[]
    for j in table(c,[(180,16)]*len(c['vehicles']),True):
        times=c['gate_times'][j['priority']]
        if not j.get('optional'):
            rows.append(j)
        elif any(t-720<=j['release_ms']<t for t in (round(x*1000) for x in times[1:3])):
            rows.append(dict(j,optional=False,period_ms=90))
    return rows


def action_row(index, definition, arm, combo_model=None, wind_direction=0, *, late_window=False):
    c=case(3,definition)
    plane=((index-3) if late_window else (index-1))%3
    v=c['vehicles'][plane]
    gate=2 if index<=2 or late_window else 3
    ms=round(c['gate_times'][plane][gate-1]*1000)
    baseline=route_table(c)
    lane={j['release_ms']:j for j in baseline if j['vehicle']==v}
    if late_window:
        left=min(t for t in lane if ms-360<=t and t+145<ms and t+90 in lane)
        right=left+90
    else:
        left=max(t for t in lane if ms-1440<=t and t+180<ms-720 and
                 t+180 in lane and t+90 not in lane)
        right=left+180
    model=int(arm[1:]) if arm in ('m3','m7') else (combo_model if arm=='combo' else 16)
    add=arm in ('mid','combo')
    jobs=[dict(j,model=model) if j['vehicle']==v and j['release_ms'] in (left,right) else j for j in baseline]
    if add:
        jobs.append(dict(lane[left],release_ms=left+90,model=model,optional=False,period_ms=90))
    jobs.sort(key=lambda r:(r['release_ms'],r['priority']))
    start=ms-1800
    seq=[[start+t,[0.,wind_direction*w,0.]] for t,w in ((-250,0),(0,1),(50,2),(100,3),(150,4),(1000,0))]
    return dict(id=f'action_{index}_{arm}',block=index,arm=arm,model=model,case=c,jobs=jobs,target=v,
                gate=gate,gate_ms=ms,edited=(left,right),mid_ms=left+90 if add else None,
                wind=seq,wind_direction=wind_direction,window='late90' if late_window else 'ahead180')


def fly_row(out,args,client,profile,row):
    def execute(nonce):
        args.trial_nonce=nonce
        return run_case(out,args,client,row['id'],row['case'],[(180,16)]*len(row['case']['vehicles']),
                        profile,jobs=row['jobs'],wind=row.get('wind'))
    return registered_run(out,row,execute)


def action_evidence(out,row):
    folder=out/row['id']
    record=read(out/'positions'/f"{row['id']}.json")
    data=read(folder/'measurement.json') if (folder/'measurement.json').is_file() else {}
    fields=('finished','timing','contact','gate_points','min_cm','bend_cm','dpu_us','turns','wait95_ms')
    summary=dict(id=row['id'],block=row['block'],arm=row['arm'],target=row['target'],gate=row['gate'],
                 window=row.get('window','ahead180'),
                 state=record['state'],**{k:data.get(k) for k in fields})
    if row.get('wind_direction'):
        summary['wind']=wind_measure(folder,row)
    if not (folder/'result.json').is_file():
        return summary
    logs=read(folder/'result.json')
    if logs['trial_id']!=record['nonce']:
        raise ValueError('misidentified flight '+row['id'])
    p=read(folder/'adoption_audit.json')
    c=row['case']
    origin=logs['server_origin_ns']
    i=c['vehicles'].index(row['target'])
    v=row['target']
    track=read(folder/'tracks.json')[v]
    crossing=truth(track,origin,gate_frame(c,i,row['gate']))
    summary['gate_cross_ms']=1000*crossing[2] if crossing is not None else None
    ev={e['id']:e for e in p[v]['events'] if e['accepted'] and e['adopted_ns']}
    selected={*row['edited'],row['mid_ms']}
    commands=[]
    anchor=None
    for a in logs['requests']:
        if a['vehicle']!=v:
            continue
        if a['release_ms']<row['edited'][0] and 'quaternion' in a:
            anchor=a
        if a['release_ms'] not in selected:
            continue
        e=ev.get(a['tag'])
        if e and (e['previous']!=a.get('sample_adopted_id') or e['expires_ns']!=origin+a['cutoff_ns']):
            raise ValueError('adoption identity differs '+row['id'])
        adopted=(e['adopted_ns']-origin)/1e6 if e else None
        commands.append(dict(tag=a['tag'],model=a.get('inferred_model'),release_ms=a['release_ms'],
                             dpu_us=a.get('dpu_run_us'),adopt_ms=adopted,
                             age_ms=(e['adopted_ns']-a['sample_server_ns'])/1e6 if e and 'sample_server_ns' in a else None,
                             receipt_ms=a['receipt_ns']/1e6 if 'receipt_ns' in a else None,
                             before_gate=adopted is not None and crossing is not None and adopted<crossing[2]*1000,
                             status=a['status'],output=a.get('dnn_output')))
    if anchor:
        state={k:anchor[k] for k in ('position','velocity','quaternion','release_ms','tag')}
        q=(state['position'][0]-reference(c['layouts'][i],0.)[0])/5.
        e=state['position'][1]-reference(c['layouts'][i],q)[1]
        vy=state['velocity'][1]-reference(c['layouts'][i],q,1)[1]*state['velocity'][0]/5.
        summary['predictor_state']=dict(state,ey_m=float(e),growth_mps=float(np.sign(e)*vy),
                                        relative_speed_mps=float(vy))
    return dict(summary,commands=commands,model_histogram=Counter(
        r['inferred_model'] for r in logs['requests'] if r['status']=='adopted'))


def differences(scores):
    bases={r['block']:r for r in scores if r['arm']=='keep'}
    result=[]
    for r in scores:
        if r['arm']=='keep':
            continue
        a=bases[r['block']]
        def margin(x,v,g):
            return next((z['cm'] for z in x['gate_points'] or [] if (z['vehicle'],z['gate'])==(v,g)),None)
        def delta(k, sign=1):
            return sign*(r[k]-a[k]) if r[k] is not None and a[k] is not None else None
        def gate(v,g):
            m,n=margin(r,v,g),margin(a,v,g)
            return m-n if m is not None and n is not None else None
        p,q=a.get('predictor_state'),r.get('predictor_state')
        pos=float(np.linalg.norm(np.array(p['position'])-q['position'])) if p and q else None
        vel=float(np.linalg.norm(np.array(p['velocity'])-q['velocity'])) if p and q else None
        angle=float(2*np.degrees(np.arccos(np.clip(abs(np.dot(p['quaternion'],q['quaternion'])),0,1)))) if p and q else None
        wind_gap=compared_wind(a.get('wind',{}),r.get('wind',{}))
        valid_wind='wind' not in r or wind_gap is not None and wind_gap<=20.
        valid=bool(a['finished'] and r['finished'] and a['timing'] and r['timing'] and pos is not None and
                   pos<=.035 and vel<=.15 and angle<=3 and valid_wind and
                   all(x['before_gate'] for x in r.get('commands',[])))
        def window_api(s):
            u=[c['dpu_us'] for c in s.get('commands',[])]
            return sum(u) if u and all(x is not None for x in u) else None
        base_api=window_api(a); test_api=window_api(r)
        result.append(dict(id=r['id'],block=r['block'],arm=r['arm'],window=r.get('window','ahead180'),
                           qualifies=valid,position_gap_m=pos,wind_gap_ms=wind_gap,
                           velocity_gap_mps=vel,attitude_gap_deg=angle,
                           target_gain_cm=gate(r['target'],r['gate']),
                           next_gate_gain_cm=gate(r['target'],r['gate']+1),
                           fleet_min_gain_cm=delta('min_cm'),bend_gain_cm=delta('bend_cm',-1),
                           dpu_delta_us=delta('dpu_us'),
                           action_api_delta_us=test_api-base_api if base_api is not None and test_api is not None else None,
                           state=p,commands=r.get('commands'),
                           peer_gate_deltas={v:gate(v,r['gate']) for v in ('Drone1','Drone2','Drone3') if v!=r['target']}))
    return result


def recheck(out):
    if (out/'action_validation.json').is_file():
        rows=read(out/'action_validation.json')['rows']
    else:
        rows=read(out/'action_freeze.json')['rows']+read(out/'combination_freeze.json')['rows']
    scores=[action_evidence(out,r) for r in rows]
    write_json(out/'action_recomputed.json',dict(scores=scores,differences=differences(scores)))


def campaign(out,args,client,profile):
    if (out/'gate3_freeze.json').is_file():
        from .gate3_timing import campaign as timing_campaign
        return timing_campaign(out,args,client,profile)
    validation=out/'action_validation.json'
    if validation.is_file():
        rows=read(validation)['rows']
        for r in rows:
            fly_row(out,args,client,profile,r)
        scores=[action_evidence(out,r) for r in rows]
        write_json(out/'action_scores.json',scores)
        write_json(out/'action_effects.json',differences(scores))
        return
    if (out/'runtime_fixture.json').is_file():
        from .gate_risk_formal import smoke
        return smoke(out,args,client,profile)
    if (out/'formal_design.json').is_file():
        from .gate_risk_formal import campaign as formal_campaign
        return formal_campaign(out,args,client,profile)
    p=out/'action_freeze.json'
    if not p.exists():
        rows=[action_row(i,c,ARMS[(i+j-1)%len(ARMS)])
              for i,c in enumerate(DEV,1) for j in range(len(ARMS))]
        write_json(p,dict(rows=rows,profile_sha256=digest(out/'profile/profile.json')))
    frozen=read(p)
    if frozen['profile_sha256']!=digest(out/'profile/profile.json'):
        raise ValueError('action development profile changed')
    rows=frozen['rows']
    def run_rows(rows):
        for r in rows:
            fly_row(out,args,client,profile,r)
        return [action_evidence(out,r) for r in rows]
    first=run_rows(rows)
    compared=differences(first)
    selected=out/'combination_freeze.json'
    if not selected.exists():
        def quality(model):
            pairs=[r for r in compared if r['arm']==f'm{model}' and r['qualifies']]
            return (median(r['target_gain_cm'] for r in pairs) if pairs else -float('inf'),-model)
        model=max((3,7),key=quality)
        combo=[action_row(i,c,'combo',model) for i,c in enumerate(DEV,1)]
        write_json(selected,dict(model=model,actions_first_sha256=digest(p),rows=combo))
    combo=read(selected)['rows']
    more=run_rows(combo)
    write_json(out/'action_scores.json',first+more)
    write_json(out/'action_effects.json',differences(first+more))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--roster',type=int,choices=(3,45),default=3)
    parser.add_argument('--wind-validation',action='store_true')
    parser.add_argument('--recheck',action='store_true')
    args=parser.parse_args()
    if args.recheck:
        recheck(args.output)
        raise SystemExit
    prepare(args.output,args.roster)
    if args.wind_validation and not (args.output/'action_validation.json').exists():
        if args.roster!=3:
            parser.error('Wind validation uses the three-aircraft calibration roster')
        layouts=(('single',4.30,1,65),('single',4.30,-1,65))
        rows=[action_row(i,d,a,wind_direction=d[2],late_window=i>=3) for i,d in enumerate(layouts*2,1)
              for a in (('keep','m7') if i in (1,4) else ('m7','keep'))]
        write_json(args.output/'action_validation.json',dict(rows=rows,used_to_select_formal=False))
