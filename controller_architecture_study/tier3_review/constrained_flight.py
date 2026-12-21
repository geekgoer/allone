"""Freeze three-action controls and re-score original single-aircraft records."""
import argparse
import json
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from statistics import mean

import numpy as np

from .complement_audit import paired, pos_delta, summarize
from .complement_plan import OUT as OLD, case, freeze, wind
from .pilot_runtime import read, sha, write
from .prepare import RESULTS
from ..airsim_command_timing.fullroute_plan import reference
from ..airsim_command_timing.gate_risk import gate_frame
from ..airsim_command_timing.gate_risk_audit import emit
from ..airsim_command_timing.phase_capacity_screen import aligned

OUT=RESULTS/'central_constrained_switch_20261221_001'
ACTIONS=('K','M','H')
STAGES=('tech_fixed','develop_fixed','holdout_fixed','reference_fixed','late_state')


def apply_action(jobs,anchor,arm):
    jobs=[dict(j) for j in jobs]
    by={j['release_ms']:j for j in jobs}
    assert anchor in by and anchor+53 not in by and anchor+106 in by
    if arm=='M':
        by[anchor]['model']=26
    elif arm=='H':
        by[anchor]['period_ms']=53
        jobs.append(dict(by[anchor],release_ms=anchor+53,original_release_ms=anchor+53,study_role='inserted'))
        jobs.sort(key=lambda j:j['release_ms'])
    return jobs


def frozen_rows(stage):
    previous=read(OLD/'freeze/formal.json')
    prior=next(r for r in previous if r['arm']=='matched_period')
    published=prior['jobs']
    anchor=11050
    assert next(j for j in published if j['release_ms']==anchor)['model']==25
    cases=((30210,+1,0,0),) if stage=='tech_fixed' else (
        ((32201,1,0,0),(32405,-1,1,-57),(32518,1,-1,31),
         (32620,-1,0,0),(32884,1,1,53),(33105,-1,-1,-26))
        if stage=='develop_fixed' else
        ((34401,-1,0,0),(34552,1,-1,72),(34903,-1,1,-44),
         (35004,1,0,0),(35105,-1,-1,45),(35306,1,1,-65)))
    boards=list(permutations(ACTIONS))
    result=[]
    for block,(seed,direction,sign,jitter) in enumerate(cases,1):
        c=dict(prior['case'])
        fresh=case('multi',direction,seed)
        for k in ('layouts','bends','gate_times','score_spans_m','gate_widths','initial_offsets',
                  'fleet48_gates','direction','seed'):
            c[k]=fresh[k]
        arms=list(boards[(block-1)%len(boards)])
        if stage=='develop_fixed':
            arms.insert((block+1)%4,'repeat')
        if stage=='reference_fixed':
            arms=['F25','F19','F26']
            if block%2==0:arms.reverse()
            if block>2:break
        lead=round(c['gate_times'][0][2]*1000)-anchor
        for order,arm in enumerate(arms,1):
            if arm.startswith('F'):
                m=int(arm[1:])
                period=106 if m!=26 else 171
                jobs=[dict(published[0],model=m,release_ms=t,original_release_ms=t,period_ms=period)
                      for t in range(26,c['duration_ms'],period)]
            else:
                jobs=apply_action(published,anchor,arm)
            result.append(dict(id=f'{stage}_{block:02}_{arm}',case=c,jobs=jobs,block=block,arm=arm,
                batch=stage,aliases=[arm],order=order,wind=wind(c,sign,jitter),wind_sign=sign,
                windows=[prior['windows'][0],prior['windows'][1]],
                begin=anchor,stop=anchor+106,lead=lead,target_gate=3,repeat=arm=='repeat'))
    return result


def register(out):
    for stage in STAGES[:-1]:
        freeze(out,stage,frozen_rows(stage))
    write(out/'freeze/design.json',dict(anchor_ms=11050,mid_ms=11103,next_ms=11156,
        control='one target substitution in a shared real-time timetable (it already contains other extra updates)',
        all_primary_cases_innovated=True,shape='equal opposing turns',predictor_class='shrinking if lateral distance strictly increases faster than 0.05 m/s',
        previous_schedule=str(OLD/'freeze/formal.json'),previous_schedule_sha256=sha(OLD/'freeze/formal.json')))


def late_rows():
    # Previous independent single-bend samples show the outward phase at this
    # actual 9460 ms release, whereas development at 11050 ms was inward.
    rows=[]
    prior=next(r for r in read(OLD/'freeze/formal.json') if r['arm']=='matched_period')
    for b,(seed,direction,sign,jitter) in enumerate(
            ((37101,1,1,-29),(37315,-1,1,35),(37821,1,-1,53),(38016,-1,-1,-47)),1):
        c=dict(prior['case'])
        base=case('single',direction,seed)
        fields=('layouts','bends','gate_times','score_spans_m','gate_widths','initial_offsets',
                'fleet48_gates','direction','seed','shape','width_m','height_m','body_plus_margin_m')
        c.update({k:base[k] for k in fields})
        template=prior['jobs'][0]
        jobs=[dict(template,model=25,release_ms=t,original_release_ms=t,period_ms=106,study_role='base')
              for t in range(26,c['duration_ms'],106)]
        anchor=9460
        lead=round(base['gate_times'][0][2]*1000)-anchor
        for order,arm in enumerate(list(permutations(ACTIONS))[b-1],1):
            rows.append(dict(id=f'late_state_{b:02}_{arm}',case=c,jobs=apply_action(jobs,anchor,arm),
                block=b,arm=arm,batch='late_state',aliases=[arm],order=order,
                wind=wind(base,sign,jitter),wind_sign=sign,windows=[[anchor],[anchor]],
                begin=anchor,stop=anchor+106,lead=lead,target_gate=3,repeat=False))
    return rows


def state_features(c,s,age=None):
    center,normal,right,_,_=gate_frame(c,0,3)
    p=np.asarray(s['position'])
    v=np.asarray(s['velocity'])
    e=float((p-center)@right)
    dv=float(v@right)
    outward=dv if e>=0 else -dv
    progress=float(p[0]/5)
    lay=c['layouts'][0]
    ref=reference(lay,progress)
    refv=reference(lay,progress,1)
    return dict(e_m=e,v_mps=dv,lateral_m=p[1]-ref[1],trend_mps=v[1]-refv[1]*v[0]/5,
        outward_mps=outward,state_class='shrinking' if outward>.05 else 'other',
        signed_accel_mps2=float(reference(lay,progress,2)[1]),old_command_age_ms=age,
        eta_ms=float(1000*(center-p)@normal/max(float(v@normal),1.)))


def audit(out,dest):
    dest.mkdir(exist_ok=True,parents=True)
    trials=[]; command_rows=[]; gate_rows=[]; pairs=[]
    for stage in STAGES:
        f=out/'freeze'/f'{stage}.json'
        if not f.exists():continue
        assert sha(f)==f.with_suffix('.sha256').read_text().strip()
        block_results=defaultdict(dict)
        for r in read(f):
            p=out/stage/r['id']; marker=p.parent/'positions'/f"{r['id']}.json"
            if not marker.exists():
                trials.append(dict(trial=r['id'],series=stage,block=r['block'],arm=r['arm'],record='not_run'))
                continue
            a,g,cmd,spatial=summarize(p,r,read(marker),stage)
            trials.append(a)
            if not a.get('known'):continue
            d=read(p/'result.json')
            origin=d['server_origin_ns']
            track=read(p/'tracks.json')[r['case']['vehicles'][0]]
            a['clean']=bool(a['clean'] and a['ordered']==len(g))
            g3=next(x for x in g if x['gate']==3)
            g4=next(x for x in g if x['gate']==4)
            a['gate_after_cm']=g4['margin_cm']
            a['min_gate']=min((x for x in g if x['margin_cm'] is not None),
                key=lambda x:x['margin_cm'],default={}).get('gate')
            t=r['begin']; j={x['release_ms']:x for x in cmd}
            first=j.get(t,{})
            mid=j.get(t+53,{})
            if r['arm'] in ('K','M','H','repeat'):
                # Verify the two next base releases, not merely the next two
                # requests (one may be an already planned midpoint).
                successor=[j.get(t+offset,{}) for offset in (106,212)]
                a['next2']=all(x.get('on_time') and x.get('model')==25 for x in successor)
                a['next2_tags']=[x.get('tag') for x in successor]
                a['next2_adopt_ms']=[x.get('adopt_ms') for x in successor]
            prior=max((x for x in cmd if x['release_ms']<t and x['on_time']),key=lambda x:x['release_ms'],default={})
            age=first['sample_ms']-prior['adopt_ms'] if first.get('sample_ms') is not None and prior else None
            a.update(arm_order=r['order'],planned_lead_ms=r['lead'],eta_at_adopt_ms=(
                g3['before_contact_cross_ms']-first['adopt_ms']
                if g3['before_contact_cross_ms'] is not None and first.get('adopt_ms') is not None else None),
                model_t=first.get('model'),adopt_t=first.get('adopt_ms'),sample_t=first.get('sample_ms'),
                adopt_mid=mid.get('adopt_ms'),ancestor_id=first.get('sample_version'),prior_held=prior.get('native_command'),
                gate3_target=r['case']['gate_times'][0][2]*1000,release_t=t)
            if a.get('before'):
                a['features']=state_features(r['case'],a['before'],age)
            a['before_mid']=aligned(track,origin+int((t+43)*1e6))
            sample_time=first.get('sample_ms')
            a['before_same_distance']={}
            if sample_time is not None:
                # Both interpolation endpoints must precede the first request
                # whose model/timing can differ.
                for q in spatial:
                    if q['gate']!=3 or not q['before_first']:
                        continue
                    where=origin+round(q['t_ms']*1e6)
                    upper=next((v for v in track if v['host_ns']>=where),None)
                    if upper and upper['host_ns']<origin+sample_time*1e6:
                        a['before_same_distance'][str(q['remaining_m'])]=q
            for x in g:gate_rows.append(dict(x,trial=r['id'],stage=stage))
            for x in cmd:
                if t-500<=x['release_ms']<=t+318 or not x['on_time']:
                    command_rows.append(dict(x,trial=r['id'],stage=stage))
            block_results[r['block']][r['arm']]=a
        for block,z in block_results.items():
            for x,y in (('K','M'),('K','H'),('H','M'),('K','repeat')):
                a,b=z.get(x),z.get(y)
                if not a or not b:
                    if stage!='reference_fixed' and (x!='K' or y!='repeat' or stage=='develop_fixed'):
                        pairs.append(dict(stage=stage,block=block,first=x,second=y,known=False))
                    continue
                d=paired(a,b,stage)
                mid=pos_delta(a.get('before_mid'),b.get('before_mid'))
                common=set(a.get('before_same_distance',{}))&set(b.get('before_same_distance',{}))
                same=[(float(k),100*(b['before_same_distance'][k]['right_m']-a['before_same_distance'][k]['right_m']))
                      for k in sorted(common)]
                good=d['rt_qualified'] and a['wind_valid'] and b['wind_valid']
                pairs.append(dict(d,stage=stage,class_=a.get('features',{}).get('state_class'),
                    lateral_1cm=bool(good and d['lat']<=.01),wind_aligned=good,
                    end2_a=a['next2'],end2_b=b['next2'],
                    mid_state=mid if (x,y)==('K','H') else None,same_distance_before_cm=same,
                    base_a_on_time=a['counts']==a['ontime'],base_b_on_time=b['counts']==b['ontime'],
                    cost_a_us=a['api_us'],cost_b_us=b['api_us'],window_a_us=a['window_api_us'],window_b_us=b['window_api_us'],
                    next_gate_diff_cm=(b['gate_after_cm']-a['gate_after_cm']
                                      if a['gate_after_cm'] is not None and b['gate_after_cm'] is not None else None)))
    emit(dest/'flight_trials.csv',trials)
    emit(dest/'flight_pairs.csv',pairs)
    emit(dest/'flight_gates.csv',gate_rows)
    emit(dest/'flight_commands.csv',[{k:v for k,v in q.items() if k!='state'} for q in command_rows])
    # The interrupted reference slot remains in the primary denominator.
    # A later recovery is separately reported under its own trial identity.
    recovery=[]
    for r in frozen_rows('reference_fixed'):
        p=out/'reference_fixed_recovery'/r['id']
        marker=p.parent/'positions'/f"{r['id']}.json"
        if marker.exists():
            a,_,_,_=summarize(p,r,read(marker),'reference_fixed_recovery')
            recovery.append({k:a.get(k) for k in ('trial','arm','record','known','clean','bar_contact',
                'counts','ontime','api_us','min_cm','gate3_cm','bend_cm','error')})
    emit(dest/'reference_recovery.csv',recovery)
    (dest/'flight_trials.json').write_text(json.dumps(trials,indent=2,allow_nan=False,
        default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+'\n',encoding='utf-8')
    print('flight evidence',len(trials),sum(t.get('clean',False) for t in trials),len(pairs),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','audit'))
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    if a.mode=='freeze':register(a.out)
    else:audit(a.out,a.dest or a.out/'analysis')
