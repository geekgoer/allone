"""Evaluate each adopted flight-window input using the same resident model bank."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from .pilot_runtime import OUT, read, sha, write
from .prepare import ALL, TRAIN
from ..airsim_command_timing.frozen_schedule import open_schedule
from ..airsim_command_timing.gate_risk_audit import emit
from ..airsim_command_timing.phase_capacity_screen import aligned


def freeze(out):
    from .labels import native_window, raw, ConvexTeacher, encode
    d=out/'flight_inputs'; d.mkdir(parents=True,exist_ok=False)
    teacher=ConvexTeacher(); hashes={}; X=[]; index={}; rows=[]
    for stage in ('model','timing'):
        base=out/stage
        _,planned=open_schedule(base/'gate3_freeze.json')
        for r in planned:
            trial=r['id']; p=base/trial
            needed=('result.json','tracks.json','adoption_audit.json','start_clock.json')
            if not all((p/f).is_file() for f in needed):continue
            hashes[trial]={f:sha(p/f) for f in needed}
            data,tracks,wire,start=[read(p/f) for f in needed]; origin=start['release_origin_ns']
            c=r['case']; crows={(j['vehicle'],j['release_ms']):j for j in data['requests']}
            for v,layout in zip(c['vehicles'],c['layouts'],strict=True):
                guidance=native_window(layout); role=r['roles'][v]; anchor=r['anchors'][v]
                times=[(t,False) for t,_ in r['expected'][v]]
                if stage=='timing' and role!='twice25':times.append((anchor+53,True))
                events={e['id']:e for e in wire[v]['events'] if e['accepted']}
                for rel,passive in times:
                    j=crows.get((v,rel),{}); ev=events.get(j.get('tag'),{}); stamp=j.get('sample_server_ns'); issue=None; gap=None
                    t=(stamp-data['server_origin_ns'])/1e9 if stamp is not None and not passive else rel/1000
                    try:
                        state=aligned(tracks[v],origin+round(t*1e9)) if passive else j
                        if not state or 'position' not in state:raise ValueError('state unavailable')
                        ref=guidance.window(t,include_body_rates=False); s=raw(state)
                        encoded=encode(s,ref).astype('<f4'); x=encoded if passive else np.asarray(j['raw237'],dtype='<f4')
                        gap=float(abs(encoded-x).max())
                        if gap>1.e-4:raise ValueError('reference reconstruction differed')
                        y=teacher.query(s,ref)[0].tolist()
                        key=sha256(x.tobytes()).hexdigest()
                        if key not in index:index[key]=len(X); X.append(x)
                        k=index[key]
                    except (KeyError,ValueError,RuntimeError) as e:
                        issue=str(e); y=k=None
                    rows.append(dict(trial=trial,stage=stage,block=r['block'],vehicle=v,role=role,release_ms=rel,
                        anchor_ms=anchor,passive=passive,actual_adopt_ms=(ev['adopted_ns']-origin)/1e6 if ev else None,
                        server_sample_s=t,actual_model=j.get('inferred_model'),actual_output=j.get('dnn_output'),
                        tag=j.get('tag'),previous_tag=j.get('sample_adopted_id'),
                        error=issue,reencode_max_abs=gap,teacher=y,index=k))
        print(stage,'samples so far',len(rows),flush=True)
    X=np.stack(X); np.savez(d/'inputs.npz',X=X)
    write(d/'input_manifest.json',dict(sources=hashes,rows=rows,passive_definition='interpolated track at nominal midpoint; no new flight request'))
    with (d/'inputs.txt').open('x',newline='\n') as f:
        for i,x in enumerate(X):print(i,' '.join(f'{v:.9g}' for v in x),file=f)
    with (d/'measure.schedule').open('x',newline='\n') as f:
        for i in range(len(X)):
            for m in ALL:print('flight',m,i,file=f)


def score(out,dest):
    d=out/'flight_inputs'; src=d/'device/measurements.csv'; dest.mkdir(parents=True,exist_ok=True)
    norm=read(TRAIN/'normalization.json'); mu=np.array(norm['u_mean']); sigma=np.array(norm['u_std'])
    p={}; rejected=[]
    with src.open(encoding='utf-8') as f,(d/'measure.schedule').open(encoding='utf-8') as plan:
        for rid,(r,line) in enumerate(zip(csv.DictReader(f),plan,strict=True)):
            kind,model,idx=line.split(); model,idx=int(model),int(idx)
            assert (int(r['request']),r['phase'],int(r['model_id']),int(r['input_index']),int(r['row_id']))==(rid,kind,model,idx,idx)
            if int(r['status'])!=0:rejected.append((model,idx,r['status'])); continue
            p[idx,model]=np.array([float(r[f'u{axis}']) for axis in range(4)])
    results=[]; timing=[]; prev={}; actual_checks=0; missing=0
    for r in read(d/'input_manifest.json')['rows']:
        j=r['index']; y=r['teacher']; model=r['actual_model']; out_model=p.get((j,model)); row=dict(r); results.append(row)
        if j is None or y is None:missing+=1; continue
        if out_model is not None and r['actual_output'] is not None:
            np.testing.assert_array_equal(np.rint((out_model-mu)/sigma*16),np.rint((np.array(r['actual_output'])-mu)/sigma*16)); actual_checks+=1
        for m in ALL:
            u=p.get((j,m))
            if u is not None:row[f'mse{m}']=float(np.mean(((u-y)/sigma)**2)*1000)
        if r['stage']=='model':
            if (j,26) in p:
                for m in (20,30):
                    u=p.get((j,m))
                    if u is not None:row[f'output_delta{m}_vs26']=(u-p[j,26]).tolist()
        else:
            key=(r['trial'],r['vehicle'])
            if r['release_ms']==r['anchor_ms']:prev[key]=r
            elif key in prev:
                a=prev[key]; k=a['index']; m=a['actual_model']; q=p.get((k,m)); s=p.get((j,model)) if not r['passive'] else q
                z={}
                if q is not None and s is not None:
                    z['actual_two_point_mse']=float((np.mean(((q-a['teacher'])/sigma)**2)+np.mean(((s-y)/sigma)**2))*500)
                if all((idx,28) in p for idx in (k,j)):
                    z['twice28_proxy']=float((np.mean(((p[k,28]-a['teacher'])/sigma)**2)+np.mean(((p[j,28]-y)/sigma)**2))*500)
                timing.append(dict(trial=r['trial'],vehicle=r['vehicle'],block=r['block'],role=r['role'],passive_midpoint=r['passive'],**z))
    emit(dest/'flight_window_same_input.csv',results); emit(dest/'flight_timing_teacher_proxy.csv',timing)
    write(dest/'flight_input_checks.json',dict(samples=len(results),actual_code_checks=actual_checks,missing=missing,
                                               board_rejected=rejected,board_source_sha256=sha(src)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=('freeze','score')); p.add_argument('--out',type=Path,default=OUT); p.add_argument('--dest',type=Path)
    a=p.parse_args()
    if a.mode=='freeze':freeze(a.out)
    else:score(a.out,a.dest or a.out/'analysis'/'flight_inputs')
