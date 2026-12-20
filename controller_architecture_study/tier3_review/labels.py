"""Rebuild MPC labels on frozen flight states. No simulator, network or PS calls."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .prepare import FLEET, PAST, RESULTS, ROOT, read, sha, write
from ..airsim_command_timing.gate_duration_teacher import native_window, raw
from ..convex_teacher import ConvexTeacher
from ..fast_convex_preprocess import encode


def sources(meta):
    old=[]
    for kind in ('all_models','delayed_models'):
        old.extend(read(PAST/kind/'provenance.json'))
    assert len(old)==163
    by_file=defaultdict(list)
    for row in meta:
        if row['kind']=='fleet':
            p=FLEET/row['source']
        else:
            row.update(old.pop(0))
            name=row['source']
            if name.startswith('model-development_'):
                p=PAST.parent/'model-development'/name
            else:
                p,=(RESULTS/'central_60_admission_next2_20261219_001/formal').glob('*/'+name)
        by_file[p].append(row)
    assert not old
    return by_file


def label(out):
    teacher=ConvexTeacher()
    signature=json.loads(json.dumps(teacher.signature()))
    saved=read(RESULTS/'decision_convex_96k_v1/manifest.json')['config']['teacher']
    for k in ('teacher','settings','osqp_version','independent_zero_primal_dual_start'):
        assert signature[k]==saved[k]
    with (FLEET/'analysis/fleet_aircraft.csv').open(encoding='utf-8-sig') as f:
        aircraft={(r['id'],r['vehicle']):r for r in csv.DictReader(f) if r['n']=='48'}
    X=np.load(out/'inputs.npz')['X']
    meta=read(out/'flight_inputs.json')
    hashes={}
    for path,group in sources(meta).items():
        folder=str(path.relative_to(ROOT))
        hashes[folder]=[sha(path/f) for f in ('result.json','config.json')]
        data=read(path/'result.json')
        case=read(path/'config.json')['case']
        refs={v:native_window(layout) for v,layout in zip(case['vehicles'],case['layouts'])}
        jobs={j['tag']:j for j in data['requests']}
        for r in group:
            j=jobs[r['tag']]
            v=j['vehicle']
            assert v==r['vehicle']
            x=X[r['index']]
            np.testing.assert_array_equal(np.asarray(j['raw237'],dtype='<f4'),x)
            t=(j['sample_server_ns']-data['server_origin_ns'])*1e-9
            state=raw(j)
            ref=refs[v].window(t,include_body_rates=False)
            gap=float(abs(encode(state,ref)-x).max())
            r.update(reconstructed_gap=gap,folder=folder,sample=t)
            if r['kind']=='fleet':
                assert j['inferred_model']==19
                a=aircraft[path.name,v]
                r.update(original_u=j['dnn_output'],arm=a['arm'],third_contact=a['third_contact']=='True',
                         pre_contact=not a['contact_lo_ms'] or t*1000<float(a['contact_lo_ms']),
                         gate_ms=a['gate3_ms'],contact_ms=a['contact_lo_ms'])
            if gap>1.e-4:
                r['excluded']='reference mismatch'
                continue
            try:
                u,_=teacher.query(state,ref)
                r['teacher']=list(map(float,u))
            except RuntimeError as exc:
                r['excluded']=str(exc)
        del data, jobs
    print('labelled',sum('teacher' in r for r in meta),'of',len(meta),'max gap',max(r['reconstructed_gap'] for r in meta))
    write(out/'flight_labels.json',dict(teacher=signature,sources=hashes,rows=meta))


if __name__=='__main__':
    label(Path(sys.argv[1]))
