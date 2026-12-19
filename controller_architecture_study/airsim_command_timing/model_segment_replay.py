"""Select actual flight inputs and evaluate device timing separately from flight."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import struct

import numpy as np

from .fullroute_plan import write_json
from .gate_risk_audit import emit
from .model_cut_screen import MODELS
from .model_segment_audit import SCREEN, state
from .model_segment_trials import DEFAULT, OLD
from .run_fullroute import read
from .seven_segment.seven_state_study import DEFAULT_HANDOFF, group_state, signals, verify_package


def write_pairs(path,items):
    path.mkdir(exist_ok=True,parents=True)
    assert len(items)>0
    with (path/'pairs.raw').open('w',encoding='ascii',newline='\n') as inputs, \
         (path/'pairs.schedule').open('w',encoding='ascii',newline='\n') as schedule:
        provenance=[]
        for i,x in enumerate(items):
            for k,key in enumerate(('long_raw','short_raw')):
                inputs.write(f'{2*i+k} '+' '.join(format(z,'.9g') for z in x[key])+'\n')
            schedule.write(f'{i} {2*i} {2*i+1} {x["offset_us"]} {x["long_due_us"]} {x["short_due_us"]} {x["cut"]} 1\n')
            provenance.append({k:v for k,v in x.items() if not k.endswith('_raw')})
    write_json(path/'provenance.json',provenance)


def inputs_for_pair(x,y,start,source,limits):
    delta=(y['visible_ns']-start)//1000
    due_l=(x['cutoff_ns']-start)//1000-6000
    due_s=(y['cutoff_ns']-start)//1000-6000
    if not (0<delta<5000 and due_l>0 and due_s>0 and 'raw237' in x and 'raw237' in y):
        return None
    return dict(source=source,lead=x['tag'],follower=y['tag'],offset_us=delta,long_due_us=due_l,short_due_us=due_s,
        long_raw=x['raw237'],short_raw=y['raw237'],long_group=state(x,limits)['group'],short_group=state(y,limits)['group'])


def replay_input(out):
    limits=read(SCREEN)['thresholds']
    by_batch=defaultdict(list)
    earlier=OLD/'development'
    for path in sorted(earlier.glob('development_*_A0/result.json')):
        raw=read(path)['requests']
        order=sorted((j for j in raw if 'dpu_api_start_ns' in j),key=lambda j:j['dpu_api_start_ns'])
        rows=[]
        for x,y in zip(order,order[1:]):
            if x['model']!=22 or y['model']!=19 or x['vehicle']==y['vehicle'] or not (
                    x['dpu_api_start_ns']<y['visible_ns']<x['dpu_api_end_ns']):
                continue
            # In a logged whole-net pair, re-create relative eligibility and
            # real cutoffs. The replay never claims a matching aircraft trajectory.
            r=inputs_for_pair(x,y,x['dpu_start_ns'],path.parent.name,limits)
            if r: rows.append(r)
        rows.sort(key=lambda r:r['offset_us'])
        for i in np.linspace(0,len(rows)-1,min(14,len(rows)),dtype=int) if rows else ():
            by_batch['historical'].append(rows[i])
    folder=out/'segment-development'
    for row in read(folder/'gate3_freeze.json')['rows']:
        result=folder/row['id']/'result.json'
        if not result.is_file():continue
        slots={(j['vehicle'],j['release_ms']):j for j in read(result)['requests']}
        for pair in row['windows']:
            x,y=(slots[tuple(pair[n])] for n in ('long','short'))
            if 'dpu_start_ns' not in x or 'visible_ns' not in y:
                continue
            r=inputs_for_pair(x,y,x['dpu_start_ns'],row['id'],limits)
            if r:by_batch['new_development'].append(r)
    for key,rows in by_batch.items():
        write_pairs(out/'device'/key,[dict(r,cut=cut) for r in rows for cut in (4,5)])
    return {k:len(v) for k,v in by_batch.items()}


def model_inputs(out):
    limits=read(SCREEN)['thresholds']
    buckets=defaultdict(list)
    for path in sorted((out/'model-development').glob('model-development_*/result.json')):
        raw=read(path)
        offset=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
        for j in raw['requests']:
            if 'raw237' not in j:
                continue
            previous=j.get('sample_adopted_id',0)
            age=(j['sample_server_ns']-raw['requests'][previous-1]['adopt_server_ns'])/1e6 if previous else None
            s=state(j,limits)
            scene='straight' if abs(s.get('lat_accel',0))<.24 else 'bend'
            recovery='long_observed_hold' if age is not None and age>160 else 'regular_hold'
            near_gate=9150<=j['release_ms']<=9700
            bucket=(s['group'],scene,recovery,near_gate)
            buckets[bucket].append(dict(source=path.parent.name,tag=j['tag'],vehicle=j['vehicle'],
                release_ms=j['release_ms'],raw=j['raw237'],hold_age_ms=age,geometry=scene,near_gate=near_gate,
                clock_width_us=offset/1000,**s))
    rows=[values[k] for values in buckets.values() for k in np.linspace(0,len(values)-1,min(10,len(values)),dtype=int)]
    return write_model_batch(out/'device/all_models',rows)


def delayed_inputs(out):
    limits=read(SCREEN)['thresholds']
    root=out.parent/'central_60_admission_next2_20261219_001/formal'
    rows=[]
    for slot in (3,9,17):
        path,=sorted((root/f'slot_{slot:02d}').glob('formal_*/result.json'))
        data=read(path); buckets=defaultdict(dict)
        by_tag={j['tag']:j for j in data['requests']}
        for j in by_tag.values():
            preceding=by_tag.get(j.get('sample_adopted_id'))
            if (j.get('model')!=19 or not preceding or preceding['vehicle']!=j['vehicle']
                    or not j.get('raw237') or not j.get('sample_server_ns') or not preceding.get('adopt_server_ns')):
                continue
            age=(j['sample_server_ns']-preceding['adopt_server_ns'])/1e6
            if not 160<=age<=250:
                continue
            s=state(j,limits)
            group=s['group']; v=j['vehicle']
            if v not in buckets[group]:
                buckets[group][v]=dict(source=path.parent.name,tag=j['tag'],vehicle=v,release_ms=j['release_ms'],
                    preceding_tag=preceding['tag'],raw=j['raw237'],hold_age_ms=age,
                    geometry='straight' if abs(s['lat_accel'])<.24 else 'bend',**s)
        rows.extend(row for b in buckets.values() for row in list(b.values())[:4])
    return write_model_batch(out/'device/delayed_models',rows)


def write_model_batch(path,rows):
    path.mkdir(exist_ok=True,parents=True)
    write_vectors(path/'vectors.bin',[x['raw'] for x in rows])
    calls=[]
    for i,_ in enumerate(rows):
        for j in range(len(MODELS)):
            model=MODELS[(i+j)%len(MODELS)]
            at=len(calls)*4500
            calls.append(dict(id=len(calls)+1,input=i,model=model,release_us=at,ready_us=at))
    write_json(path/'schedule.json',dict(jobs=calls,record_output=True))
    write_json(path/'provenance.json',[{k:v for k,v in item.items() if k!='raw'} for item in rows])
    return len(rows)


def write_vectors(path,rows):
    vectors=np.asarray(rows,dtype='<f4')
    if not 0<len(vectors)<=10000 or vectors.shape!=(len(vectors),237):
        raise ValueError('RAW237 needs 1–10000 vectors of 237 floats')
    with path.open('wb') as stream:
        stream.write(struct.pack('<I',len(vectors)))
        vectors.tofile(stream)


def quality(out,handoff,dest=None):
    _,val,outputs,_,meta,_=verify_package(handoff)
    limits=read(SCREEN)['thresholds']
    sig=signals(val['X']); groups=group_state(sig,limits)
    std=np.array(meta['output_std']); y=val['U']
    order=(16,19,20,21,22,23,24)
    fits=dest or out/'analysis'; fits.mkdir(exist_ok=True,parents=True)
    cuts=[]
    for label in sorted(set(groups)):
        for geometry in ('straight','bend'):
            rows=(groups==label)&((abs(sig['lat_accel'])>=1.)==(geometry=='bend'))
            if not rows.any():continue
            err=((outputs[rows]-y[rows,None,:])/std)**2
            base=outputs[rows,order.index(19),:]
            for m in order:
                i=order.index(m); q=outputs[rows,i,:]
                cuts.append(dict(group=label,geometry=geometry,n=int(rows.sum()),model=m,teacher_mse=float(err[:,i,:].mean()),
                    error_delta_vs19=float((err[:,i,:]-err[:,order.index(19),:]).mean()),same_all_four=int((q==base).all(axis=1).sum()),
                    **{f'same_axis{k}':int((q[:,k]==base[:,k]).sum()) for k in range(4)},
                    **{f'axis{k}_mse':float(err[:,i,k].mean()) for k in range(4)}))
    emit(fits/'teacher_state_and_codes.csv',cuts)
    with (handoff/'fp32_and_frozen_int8_validation.csv').open(encoding='utf-8-sig',newline='') as stream:
        comparison=[]
        for row in csv.DictReader(stream):
            m=row['model_id']; q=float(row['int8_mse']); f=float(row['validation_mse'])
            assert abs(meta['validation_nmse'][int(m)]-q)<1e-8
            comparison.append(dict(model=m,shape=row['shape'],parameters=row['parameters'],fp32_mse=f,
                int8_mse=q,degradation=q/f,fp32_recovery_mse=float(row['combined_recovery']),
                int8_recovery_mse=float(row['int8_combined_recovery'])))
    emit(fits/'training_validation_fp32_int8.csv',comparison)
    write_json(fits/'model_package_verification.json',meta)


def device_audit(out,dest=None):
    dest=dest or out/'analysis'
    for batch,name in [('all_models','flight_input_seven_model_outputs.csv'),
                       ('delayed_models','long_hold_seven_model_outputs.csv')]:
        by_model=out/'device'/batch
        if (by_model/'device.jsonl').exists(): model_audit(dest,by_model,name)
    for stage in ('historical','new_development'):
        f=out/'device'/stage
        if (f/'device.csv').exists(): pair_audit(dest,stage,f)


def model_audit(dest,by_model,name):
    p=read(by_model/'provenance.json')
    sched=read(by_model/'schedule.json')['jobs']
    import json
    with (by_model/'device.jsonl').open(encoding='utf-8-sig') as stream:
        _,*rows=map(json.loads,stream)
    assert len(rows)==len(sched)==len(p)*7 and len({j['id'] for j in rows})==len(sched)
    groups=defaultdict(dict)
    for r,j in zip(rows,sched,strict=True):
        assert r['id']==j['id'] and r['model']==j['model']
        groups[j['input']][r['model']]=r
    result=[]
    for i,d in groups.items():
        for m,r in d.items():
            o=r.get('output'); b=d[19].get('output')
            valid=not r['status'] and not d[19]['status']
            result.append(dict(sample=i,**p[i],model=m,board_status=r['status'],service_us=r['service_us'],
                api_us=r['api_end_us']-r['api_start_us'],same_all=bool(valid and o==b),
                **{f'output{k}':o[k] for k in range(4)},
                **{f'delta{k}':o[k]-b[k] for k in range(4)}))
    emit(dest/name,result)


def pair_audit(dest,stage,f):
    evid=read(f/'provenance.json'); groups=defaultdict(dict)
    with (f/'device.csv').open(encoding='utf-8-sig',newline='') as stream:
        for r in csv.DictReader(stream):
            q={k:int(v) for k,v in r.items()}
            linked=evid[q['pair']]
            assert q['cut']==linked['cut'] and q['ready_us']==linked['offset_us']
            assert q['head_due_us']==linked['long_due_us'] and q['peer_due_us']==linked['short_due_us']
            assert q['method'] not in groups[q['pair']]
            groups[q['pair']][q['method']]=q
    assert set(groups)==set(range(len(evid))) and all(len(a)==4 for a in groups.values())
    table=[]
    for i,arms in groups.items():
        for r in arms.values():
            feasible=[arms[j]['peer_end_us'] for j in (0,1) if arms[j]['head_on_time'] and arms[j]['peer_on_time']]
            bounded=[arms[j]['peer_end_us'] for j in (0,1) if arms[j]['head_on_time'] and arms[j]['peer_on_time']
                     and (j==0 or arms[j]['ready_us']<=1200)]
            table.append(dict(r|evid[i],reference_gain_us=arms[0]['peer_end_us']-r['peer_end_us'],
                best_whole_gain_us=min(feasible)-r['peer_end_us'] if feasible else None,
                bounded_replay_whole_gain_us=min(bounded)-r['peer_end_us'] if bounded else None,
                long_delay_us=r['head_end_us']-arms[0]['head_end_us']))
    emit(dest/f'{stage}_device_pairs.csv',table)
    print(stage,'pairs',len(groups),'true interleaves',sum(a[3]['yielded'] for a in groups.values()),
          'matching',sum(r['matching'] for r in table),'/',len(table),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('inputs','model-inputs','delayed-inputs','quality','audit'))
    p.add_argument('out',type=Path,nargs='?',default=DEFAULT)
    a=p.parse_args()
    if a.action=='quality':quality(a.out,DEFAULT_HANDOFF)
    elif a.action=='inputs':print('seven-model vectors',model_inputs(a.out),'arrival replay batches',replay_input(a.out))
    elif a.action=='model-inputs':print('seven-model vectors',model_inputs(a.out))
    elif a.action=='delayed-inputs':print('historical long-hold vectors',delayed_inputs(a.out))
    else:device_audit(a.out)
