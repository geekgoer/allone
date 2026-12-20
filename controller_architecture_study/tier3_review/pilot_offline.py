"""Freeze independent RAW237 inputs and compare the preregistered model rules."""
import argparse
from collections import defaultdict
import csv
from itertools import groupby
from pathlib import Path

import numpy as np

from .prepare import ALL, RESULTS, TRAIN, read, sha, write
from .pilot_runtime import ACCEPT, OUT
from ..airsim_command_timing.frozen_schedule import open_schedule
from ..airsim_command_timing.gate_risk_audit import emit
from ..airsim_command_timing.seven_segment.seven_state_study import group_state, signals


HISTORY = RESULTS/'central_48_parallel_20261219_001'
TIMES = {'fixed26':(26,26,26),'switch':(26,20,30),'new_only':(26,30,30),
         'fixed30':(30,30,30),'only20':(26,20,20),'fixed19':(19,19,19),'fixed25':(25,25,25)}
FIVE_BINS={'new6_26_26_30_28_30':(26,26,30,28,30),'new6_26_30_26_28_30':(26,30,26,28,30)}


def phase(t):
    return 0 if t>.2 else 1 if t>.1 else 2


def freeze(out):
    d=out/'offline'; d.mkdir(parents=True,exist_ok=False)
    prior={r['sha256'] for r in read(ACCEPT/'flight_inputs.json')}
    with (HISTORY/'analysis/formal/formal_aircraft.csv').open(encoding='utf-8') as f:
        physical={(r['id'],r['vehicle']):r for r in csv.DictReader(f)}
    _,cases=open_schedule(HISTORY/'fleet48/formal/gate3_freeze.json')
    from hashlib import sha256
    rows=[]; vectors={}; found=set(); hashes={}
    for row in cases:
        name=row['id']; core=row['block'] in (1,2)
        hit={v for v in row['case']['vehicles'] if physical[name,v]['third_contact']=='True'}
        if not core and not hit:continue
        path=HISTORY/'fleet48/formal'/name
        hashes[name]={f:sha(path/f) for f in ('config.json','result.json','contact.json','tracks.json','adoption_wire.json')}
        if core: found.add((row['block'],row['condition'],row['arm']))
        gates=dict(zip(row['case']['vehicles'],row['case']['gate_times'],strict=True))
        data=read(path/'result.json'); origin=data['server_origin_ns']
        for j in data['requests']:
            stamp=j.get('sample_server_ns'); v=j['vehicle']
            if stamp is None or (not core and v not in hit):continue
            t=(stamp-origin)/1e9; left=gates[v][2]-t
            if not 0<left<=.5:continue
            p=physical[name,v]; lo=float(p['contact_lo_ms']) if p['contact_lo_ms'] else None
            e=dict(trial=name,block=row['block'],arm=row['arm'],wind=row['condition'],direction=row['direction'],
                   vehicle=v,tag=j['tag'],release_ms=j['release_ms'],sample_s=t,tau_s=left,core=core,
                   contact_aircraft=v in hit,precontact=lo is not None and t*1000<lo,
                   gate_ms=float(p['gate3_ms']) if p['gate3_ms'] else None,
                   original_model=j.get('inferred_model'),original_u=j.get('dnn_output'),
                   role=j['study_role'],adopted=j['status']=='adopted')
            if j.get('raw237'):
                x=np.asarray(j['raw237'],dtype='<f4'); assert x.shape==(237,) and np.isfinite(x).all()
                h=sha256(x.tobytes()).hexdigest(); e.update(hash=h,old_duplicate=h in prior,
                      duplicate_within=h in vectors)
                if h not in prior:vectors.setdefault(h,x)
            rows.append(e)
        del data
    assert len(found)==8 and len(vectors)>0
    X=np.stack(list(vectors.values())); index={h:i for i,h in enumerate(vectors)}
    for r in rows:r['index']=index.get(r.get('hash'))
    write(d/'freeze.json',dict(source=str(HISTORY),selection='First two layouts, both wind conditions, both arms',
          source_sha256=hashes,records=rows,model_ids=list(ALL),rules=TIMES,five_bins_from_prior=FIVE_BINS,prior_hashes=len(prior),
          same_route_family=True))
    np.savez(d/'inputs.npz',X=X)
    with (d/'inputs.txt').open('x',newline='\n') as f:
        for i,x in enumerate(X):print(i,' '.join(f'{v:.9g}' for v in x),file=f)
    with (d/'measure.schedule').open('x',newline='\n') as f:
        for m in ALL:
            for i in range(min(32,len(X))):print('warm',m,i,file=f)
        for i in range(len(X)):
            for m in ALL:print('history',m,i,file=f)
    print('frozen records',len(rows),'distinct',len(X),'prior overlaps',sum(bool(r.get('old_duplicate')) for r in rows))


def label(out,dest=None):
    from .labels import native_window, raw, ConvexTeacher, encode
    from ..airsim_command_timing.parallel48_model_diagnostic import teacher_contract
    from .prepare import OLD
    d=out/'offline'; frozen=read(d/'freeze.json'); X=np.load(d/'inputs.npz')['X']
    records=defaultdict(list)
    for r in frozen['records']:
        if r['index'] is not None:records[r['trial']].append(r)
    teacher=ConvexTeacher(); signature=teacher_contract(OLD,teacher); labels=[]
    for trial,rows in records.items():
        path=HISTORY/'fleet48/formal'/trial
        data=read(path/'result.json'); c=read(path/'config.json')['case']
        refs={v:native_window(layout) for v,layout in zip(c['vehicles'],c['layouts'],strict=True)}
        for f,h in frozen['source_sha256'][trial].items():assert sha(path/f)==h
        for r in rows:
            j=data['requests'][r['tag']-1]; x=X[r['index']]
            np.testing.assert_array_equal(x,np.asarray(j['raw237'],dtype='<f4'))
            state=raw(j); ref=refs[r['vehicle']].window(r['sample_s'],include_body_rates=False)
            gap=float(abs(encode(state,ref)-x).max()); u=None; reason=None
            if gap<=1e-4:
                try: u=teacher.query(state,ref)[0].tolist()
                except RuntimeError as e:reason=str(e)
            else:reason='reference mismatch'
            labels.append(dict(r,teacher=u,reencode_max_abs=gap,unavailable=reason))
        print(trial,len(rows),flush=True)
    if dest is not None:dest.mkdir(parents=True,exist_ok=True)
    write((dest or d)/'labels.json',dict(signature=signature,rows=labels))


def score(out,dest,labels=None):
    d=out/'offline'; dest.mkdir(parents=True,exist_ok=True)
    source=d/'device/measurements.csv'
    rows=read(labels or d/'labels.json')['rows']; X=np.load(d/'inputs.npz')['X']
    norm=read(TRAIN/'normalization.json'); std=np.asarray(norm['u_std']); mu=np.asarray(norm['u_mean'])
    with (ACCEPT/'timing.csv').open(encoding='utf-8-sig') as f:
        cost={int(r['id']):float(r['mixed_p50_us']) for r in csv.DictReader(f)}
    limits=read(RESULTS/'central_model_cut_screen_20261219_001/relabelled/state_freeze_candidate.json')['thresholds']
    groups=group_state(signals(X),limits); predictions={}; logs=[]
    with source.open(encoding='utf-8-sig') as f,(d/'measure.schedule').open(encoding='utf-8') as plan:
        for seq,(r,line) in enumerate(zip(csv.DictReader(f),plan,strict=True)):
            phase_name,m,i=line.split(); m,i=int(m),int(i)
            assert (int(r['request']),r['phase'],int(r['model_id']),int(r['input_index']),int(r['row_id']))==(seq,phase_name,m,i,i)
            if phase_name!='history':continue
            status=int(r['status']); value=None if status else np.array([float(r[f'u{k}']) for k in range(4)])
            code=None if status else np.array([int(r[f'q{k}']) for k in range(4)])
            if value is not None:np.testing.assert_allclose((value-mu)/std*16,code,atol=1e-4,rtol=0)
            predictions[i,m]=(value,code)
            logs.append(dict(index=i,model=m,status=status,saturation=int(r['saturation']),service_us=int(r['service_us'])))
    errors=[]; valid=[]; mismatches=[]
    for r in rows:
        i=r['index']; u=r['teacher']; e={}; status_models=0
        for m in ALL:
            p,code=predictions[i,m]
            if u is None or p is None:continue
            delta=(p-u)/std; e[m]=float(np.mean(delta**2)*1000); status_models+=1
            if m==r['original_model'] and r['original_u'] is not None:
                q=np.rint((r['original_u']-mu)/std*16).astype(int)
                if not np.array_equal(q,code):mismatches.append((r['trial'],r['tag'],m,q.tolist(),code.tolist()))
            errors.append(dict(trial=r['trial'],vehicle=r['vehicle'],tag=r['tag'],model=m,tau_ms=r['tau_s']*1000,
                  core=r['core'],condition=r['wind'],direction=r['direction'],segment=phase(r['tau_s']),
                  group=str(groups[i]),contact=r['contact_aircraft'],precontact=r['precontact'],
                  nmse1000=e[m],**{f'signed_{k}':float(delta[k]) for k in range(4)},
                  saturation_codes=int(np.isin(code,[-128,127]).sum())))
        if status_models==len(ALL):valid.append(dict(r,e=e,group=str(groups[i])))
    emit(dest/'board_input_outcome.csv',logs); emit(dest/'all_models_errors.csv',errors)
    write(dest/'identity.json',dict(requests=len(logs),rows=len(rows),valid=len(valid),model_code_mismatches=mismatches,
          unavailable=len(rows)-len(valid),source=sha(source)))
    assert not mismatches,mismatches[:4]
    core=[r for r in valid if r['core'] and not r['duplicate_within']]; result=[]; summaries=[]
    for prop in ('trial','wind','direction','contact_aircraft'):
        for value in sorted({r[prop] for r in core}):
            z=[r for r in core if r[prop]==value]
            for m in ALL:
                es=[r['e'][m] for r in z]
                summaries.append(dict(by=prop,value=value,model=m,n=len(es),mean=float(np.mean(es)),p95=float(np.percentile(es,95))))
    emit(dest/'model_strata.csv',summaries)
    groups_to_report=[('all',core),('precontact',[r for r in valid if r['precontact']])]
    for label,cohort in [('all',core),*[(n,[r for r in core if r['trial']==n]) for n in sorted({r['trial'] for r in core})]]:
        groups_to_report.extend((f'{label}/{k}',[r for r in cohort if phase(r['tau_s'])==k]) for k in range(3))
    emit(dest/'phase_models.csv',[dict(scope=name,model=m,n=len(z),mean=float(np.mean([r['e'][m] for r in z])),
         p95=float(np.percentile([r['e'][m] for r in z],95))) for name,z in groups_to_report if z for m in ALL])
    emit(dest/'planned_vs_actual_gate.csv',[dict(trial=r['trial'],vehicle=r['vehicle'],tag=r['tag'],
         planned_tau_ms=1000*r['tau_s'],measured_tau_ms=r['gate_ms']-1000*r['sample_s'],
         actual_minus_planned_ms=r['gate_ms']-1000*(r['sample_s']+r['tau_s']))
         for r in core if r['gate_ms'] is not None])
    for scope,z in [('all',core)]+[(n,[r for r in core if r['trial']==n]) for n in sorted({r['trial'] for r in core})]:
        for name,rule in {**TIMES,**FIVE_BINS}.items():
            v=[rule[phase(r['tau_s']) if len(rule)==3 else 5-int(np.ceil(10*r['tau_s']))] for r in z]
            result.append(dict(scope=scope,rule=name,n=len(z),error=float(np.mean([r['e'][m] for r,m in zip(z,v)])),
                               cost_us=float(np.mean([cost[m] for m in v]))))
        early=[r for r in z if phase(r['tau_s'])==0]
        for small in (25,28,'best_small'):
            if not early:continue
            budget=len(early)*cost[26]; lo=cost[25] if small=='best_small' else cost[small]
            base=np.array([min(r['e'][25],r['e'][28]) if small=='best_small' else r['e'][small] for r in early])
            high=np.array([r['e'][30] for r in early]); n=int((budget-len(early)*lo)//(cost[30]-lo))
            gain=np.sort(np.maximum(0,base-high))[::-1][:n].sum()
            result.append(dict(scope=scope,rule=f'early_oracle_{small}',n=len(early),error=float((base.sum()-gain)/len(early)),cost_us=cost[26]))
        if early:result.append(dict(scope=scope,rule='early_fixed26',n=len(early),error=float(np.mean([r['e'][26] for r in early])),cost_us=cost[26]))
    emit(dest/'fixed_timing_rules.csv',result)
    held=[]
    for _,group in groupby(sorted((r for r in core if r['arm']=='C'),key=lambda r:(r['trial'],r['vehicle'],r['release_ms'])),
                           key=lambda r:(r['trial'],r['vehicle'])):
        seq=list(group)
        for a,b in zip(seq,seq[1:]):
            if not (a['role']=='base' and b['role']=='inserted' and a['adopted'] and b['release_ms']-a['release_ms']==53):continue
            u0,u1=np.asarray(a['teacher']),np.asarray(b['teacher'])
            x=dict(trial=a['trial'],wind=a['wind'],direction=a['direction'],vehicle=a['vehicle'],first=a['tag'],second=b['tag'],
                   tau_ms=a['tau_s']*1000,interval_ms=(b['sample_s']-a['sample_s'])*1000,group=a['group'],
                   teacher_delta=float(np.mean(((u0-u1)/std)**2)*1000))
            for m in (26,30):
                p=predictions[a['index'],m][0]
                x[f'once{m}']=(a['e'][m]+float(np.mean(((p-u1)/std)**2)*1000))/2
            for m in (25,28):x[f'twice{m}']=(a['e'][m]+b['e'][m])/2
            held.append(x)
    emit(dest/'held_pairs.csv',held)
    hold_summary=[]
    for a,b in ((0,100),(100,200),(200,300),(300,400),(400,500)):
        for name in ('all',*sorted({r['trial'] for r in held})):
            z=[r for r in held if a<r['tau_ms']<=b and (name=='all' or r['trial']==name)]
            if z:hold_summary.append(dict(scope=name,lo=a,hi=b,n=len(z),once30_wins=sum(r['once30']<r['twice25'] for r in z),
                        **{k:float(np.mean([r[k] for r in z])) for k in ('once26','once30','twice25','twice28','teacher_delta')}))
    emit(dest/'held_summary.csv',hold_summary)
    print('scored',len(core),'core inputs and',len(held),'same-trajectory pairs')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=('freeze','label','score'))
    p.add_argument('--out',type=Path,default=OUT); p.add_argument('--dest',type=Path); p.add_argument('--labels',type=Path)
    a=p.parse_args()
    if a.mode=='score':score(a.out,a.dest or a.out/'analysis/offline',a.labels)
    elif a.mode=='label':label(a.out,a.dest)
    else:freeze(a.out)
