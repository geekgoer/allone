"""Audit 13 measured INT8 models on both previously collected input sources."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .complement_plan import OUT, case
from .pilot_offline import group_state, signals
from .pilot_runtime import OUT as PREVIOUS, read, sha, write
from .prepare import ALL, RESULTS, TRAIN
from ..airsim_command_timing.gate_duration_teacher import native_window, raw
from ..airsim_command_timing.gate_risk_audit import emit
from ..fast_convex_preprocess import encode


def data(path, kind):
    rows={}
    with path.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['phase']!=kind or int(r['status']):continue
            key=(int(r['input_index']),int(r['model_id']))
            assert key not in rows
            rows[key]=[float(r[f'u{k}']) for k in range(4)]
    return rows


def mirror_audit():
    output=[]
    flip=np.diag([1.,-1.,1.])
    for seconds in (1.5,7.1,8.0,9.6,11.4,13.0):
        layouts=[case('multi', d, 1)['layouts'][0] for d in (1,-1)]
        refs=[native_window(l).window(seconds,include_body_rates=False) for l in layouts]
        axis=np.array([.31,-.07,.08])
        q=np.r_[np.sqrt(1.-axis@axis),axis]
        reflected=q*np.array([1.,-1.,1.,-1.])
        pos=np.asarray(refs[0][0].position)+[.04,.12,.06]
        vel=np.asarray(refs[0][0].velocity)+[-.06,.35,.07]
        s=dict(position=pos,velocity=vel,quaternion=q)
        t=dict(position=flip@pos,velocity=flip@vel,quaternion=reflected)
        x,y=[encode(raw(z),r) for z,r in zip((s,t),refs)]
        for z,r,v in zip((s,t),refs,(x,y)):
            np.testing.assert_allclose(encode(raw(dict(z,quaternion=-z['quaternion'])),r),v,atol=1e-7)
        norm=read(TRAIN/'normalization.json')
        def packed(r):
            return ((r-np.asarray(norm['x_mean']))/np.asarray(norm['x_std'])*16).tolist()
        output.append(dict(t_s=seconds,reference_pos_reflection_max=float(max(abs(flip@refs[0][0].position-refs[1][0].position))),
                           reference_vel_reflection_max=float(max(abs(flip@refs[0][0].velocity-refs[1][0].velocity))),
                           position=[pos.tolist(),t['position'].tolist()],velocity=[vel.tolist(),t['velocity'].tolist()],
                           quaternion=[s['quaternion'].tolist(),t['quaternion'].tolist()],
                           body_rate=[[-.14,.28,.35],[.14,.28,-.35]],
                           raw=[x.tolist(),y.tolist()],scaled_input=[packed(x),packed(y)]))
    return output


def teacher_symmetry():
    from ..convex_teacher import ConvexTeacher

    teacher=ConvexTeacher()
    signs=np.array([1.,-1.,1.,-1.])
    audit=[]
    for example in mirror_audit():
        t=example['t_s']
        predictions=[]
        for i,d in enumerate((1,-1)):
            c=case('multi',d,1)
            ref=native_window(c['layouts'][0]).window(t,include_body_rates=False)
            state={k:example[k][i] for k in ('position','velocity','quaternion')}
            predictions.append(teacher.query(raw(state),ref)[0])
        delta=predictions[1]-signs*predictions[0]
        audit.append(dict(t_s=t,predictions=[x.tolist() for x in predictions],
                          mirrored_residual=delta.tolist()))
    return audit


def run(out,folder=None):
    folder=folder or out/'analysis/offline'
    folder.mkdir(exist_ok=True,parents=True)
    n=read(TRAIN/'normalization.json')
    std=np.asarray(n['u_std'])
    threshold=read(RESULTS/'central_model_cut_screen_20261219_001/relabelled/state_freeze_candidate.json')['thresholds']
    sources={}
    allrows=[]
    for name,section,kind,index in (
        ('fleet','offline','history','labels.json'),
        ('pilot','flight_inputs','flight','input_manifest.json')):
        root=PREVIOUS/section
        src=root/'device/measurements.csv'
        src_rows=read(root/index)['rows']
        groups=group_state(signals(np.load(root/'inputs.npz')['X']),threshold)
        direction={}
        pilot_gate_times={}
        if name=='pilot':
            for stage in ('model','timing'):
                from ..airsim_command_timing.frozen_schedule import open_schedule
                _,stream=open_schedule(PREVIOUS/stage/'gate3_freeze.json')
                for x in stream:
                    direction[x['id']]=(x['direction'],x['wind_direction'])
                    c=x['case']
                    pilot_gate_times.update({(x['id'],v):1000*t[2] for v,t in zip(c['vehicles'],c['gate_times'])})
        p=data(src,kind)
        sources[name]={str(x):sha(x) for x in (src,root/index,root/'inputs.npz')}
        for r in src_rows:
            i=r['index']
            if i is None or r['teacher'] is None or (name=='fleet' and (not r['core'] or r['duplicate_within'])) or r.get('passive'):
                continue
            d,w=direction.get(r['trial'],(r.get('direction'),r.get('wind')))
            u=np.asarray(r['teacher'])
            if name=='fleet':
                tau=r['tau_s']*1000
            else:
                t=pilot_gate_times[r['trial'],r['vehicle']]
                tau=t-1000*r['server_sample_s']
            age=int(np.floor(tau/100)*100)
            for m in ALL:
                pred=np.asarray(p[i,m])
                delta=pred-u
                allrows.append(dict(source=name,trial=r['trial'],vehicle=r['vehicle'],sample=i,
                    direction=d,wind=w,trend=str(groups[i]),time_bin_ms=age,model=m,
                    nmse1000=float(np.mean((delta/std)**2)*1000),
                    **{f'error_{k}':v for k,v in enumerate(delta.tolist())},
                    **{f'agree_{k}':int(np.sign(pred[k])==np.sign(u[k])) for k in range(4)}))
    emit(folder/'same_input.csv',allrows)
    per=defaultdict(list)
    for r in allrows:
        for key in ('direction','wind','trend','time_bin_ms'):
            if r[key] is not None:
                per[(r['source'],r['trial'],key,r[key],r['model'])].append(r)
    strata=[]
    for (source,trial,key,label,m),z in per.items():
        strata.append(dict(source=source,trial=trial,key=key,value=label,model=m,n=len(z),
            nmse=float(np.mean([r['nmse1000'] for r in z])),
            **{f'{tag}_{k}':float(np.mean([fn(r[f'error_{k}']) for r in z]))
               for tag,fn in (('bias',float),('mae',abs)) for k in range(4)},
            **{f'sign_{k}':float(np.mean([r[f'agree_{k}'] for r in z])) for k in range(4)}))
    emit(folder/'by_flight.csv',strata)
    per=defaultdict(list)
    for r in strata: per[(r['source'],r['key'],r['value'],r['model'])].append(r)
    means=[]
    for (source,key,label,m),z in per.items():
        means.append(dict(source=source,key=key,value=label,model=m,flights=len(z),
            **{k:float(np.mean([r[k] for r in z])) for k in z[0] if k=='nmse' or k.startswith(('mae_','bias_','sign_'))}))
    emit(folder/'flight_equal_weight.csv',means)
    check={(r['source'],r['key'],r['value'],r['model']):r for r in means}
    nominations=[]
    for key in ('direction','trend'):
        for label in {r['value'] for r in means if r['key']==key}:
            rows=[(check.get((name,key,label,29)),check.get((name,key,label,26))) for name in ('fleet','pilot')]
            if all(a and b and a['flights']>=2 and b['flights']>=2
                   and a['nmse']<b['nmse'] and a['mae_1']<b['mae_1'] for a,b in rows):
                nominations.append(dict(key=key,value=label,compare29_26=rows))
    write(folder/'identity.json',dict(sources=sources,predictions=len(allrows),model_29_nominations=nominations))
    checks=mirror_audit()
    write(folder/'mirror_check.json',checks)
    reproduce=RESULTS/'central_tier3_switch_review_20261220_001/paired_positions.csv'
    with reproduce.open(encoding='utf-8-sig') as f:
        before=list(csv.DictReader(f))
    old=[r for r in before if r['stage']=='timing' and r['candidate']=='twice25'
         and r['reference']=='once30']
    late=[r for r in old if r['lead']=='143']
    matches=RESULTS/'central_tier3_switch_review_20261220_001/gate_widths.csv'
    with matches.open(encoding='utf-8-sig') as f:
        sizes=list(csv.DictReader(f))
    write(folder/'prior_independent_check.json',dict(
        prior_pairs=len(old),late_pairs=len(late),late_clearance_gain_cm=mean(float(r['clearance']) for r in late),
        late_pre_sample_same_sign=sum(float(r['first_sample_cm'])*float(r['clearance'])>0 for r in late),
        late_position_at_comparable_distance_cm=mean(float(r['position_cm']) for r in late),
        source_priors={str(p):sha(p) for p in (reproduce,matches)},distinct_opening_m=sorted(
            {round(float(e['min_inner_m']),2) for e in sizes})))
    print('matched old output/teacher',len(allrows),'records; prior pair checks',len(before),'rows; 29 candidates:',nominations)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--dest',type=Path)
    p.add_argument('--teacher-symmetry',action='store_true')
    a=p.parse_args()
    if a.teacher_symmetry:
        folder=a.dest or a.out/'analysis/offline'
        folder.mkdir(exist_ok=True,parents=True)
        write(folder/'teacher_mirror.json',teacher_symmetry())
    else:
        run(a.out,a.dest)
