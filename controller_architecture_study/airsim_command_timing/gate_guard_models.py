"""Run each resident model on the same observed gate-approach RAW237 packets."""
import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median

import numpy as np

from .fullroute_plan import write_json
from .gate_guard_audit import frame, rotation
from .joint18_catalog import BUNDLE
from .joint18_board_stage import run_board
from .run_fullroute import read
from .run_single_period_contrast import digest


def freeze(out, flights):
    plan=read(flights/'development_freeze.json')
    sources={}
    rows=[]
    for name in plan['refs'].values():
        path=flights/name/'result.json'
        case=read(path.parent/'config.json')['case']
        center,basis=frame(case)
        sources[str(path)]=digest(path)
        requests=read(path)['requests']
        for r in requests:
            if (r['vehicle']=='Drone2' and 18640<=r['release_ms']<=19360 and
                    r.get('raw237') and r.get('inferred_model')==5 and r.get('dnn_output')):
                rows.append(dict(trial=name,tag=r['tag'],release_ms=r['release_ms'],raw237=r['raw237'],
                                 physical=r['dnn_output'],quaternion=r['quaternion'],
                                 gate_side=basis[1].tolist(),local_y_m=float(basis[1]@(np.asarray(r['position'])-center))))
    if len(rows)<20:
        raise ValueError('need at least 20 matched gate samples')
    out.mkdir()
    write_json(out/'inputs.json',rows)
    write_json(out/'freeze.json',dict(inputs_sha256=digest(out/'inputs.json'), sources=sources,
             board_registry_sha256=digest(BUNDLE/'dpu_model_registry.json'), models=list(range(1,19))))


def capture(out,host,port):
    plan=read(out/'freeze.json')
    registry=read(BUNDLE/'dpu_model_registry.json')
    assert digest(out/'inputs.json')==plan['inputs_sha256']
    codec=spec_from_file_location('release001_wire',BUNDLE/'windows/pool237_udp.py')
    module=module_from_spec(codec)
    codec.loader.exec_module(module)
    client=module.Client(host,port,int(registry['wire_tag_hex'],16),timeout_ms=110)
    inputs=read(out/'inputs.json')
    try:
        with (out/'requests.jsonl').open('x',encoding='utf-8',buffering=1) as f:
            for spec in registry['models']:
                model=spec['numeric_id']
                gold=np.loadtxt(BUNDLE/'golden'/(spec['id']+'.txt'))
                checks=[dict(raw237=x[:237],physical=x[237:241]) for x in gold[[0,10,20,31]]]
                for i,x in enumerate(checks+inputs):
                    try:
                        r=client.infer(model,x['raw237'])
                    except (OSError,ValueError) as error:
                        r=dict(error=str(error))
                    expected=x['physical'] if i<4 or model==5 else None
                    error=(max(abs(a-b) for a,b in zip(r['U_raw_physical'],expected))
                           if expected is not None and r.get('status')==0 else None)
                    f.write(json.dumps(dict(model=model,sample=i-4,check=('golden' if i<4 else 'flight_model5' if model==5 else 'flight'),
                                            golden_or_trace_error=error,**r),allow_nan=False)+'\n')
    finally:
        client.close()


def summarize(out):
    path=out/'requests.jsonl'
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    inputs=read(out/'inputs.json')
    scores={}
    for m in range(1,19):
        values=[r for r in rows if r['model']==m]
        selected=[r for r in values if r['sample']>=0 and r.get('status')==0]
        change=[np.array(r['U_raw_physical'])-inputs[r['sample']]['physical'] for r in selected]
        directional=[]
        def jerk(control,x):
            force,rx,ry,_=np.clip(control,[2,-3,-3,-2],[20,3,3,2])
            return -force*(np.asarray(x['gate_side'])@rotation(x['quaternion'])@np.array([ry,-rx,0.]))
        for row in selected:
            x=inputs[row['sample']]
            # Positive points away from the currently nearer side. This is a
            # rate-induced nominal acceleration derivative, not a trajectory guarantee.
            directional.append(float(-np.sign(x['local_y_m'])*(jerk(row['U_raw_physical'],x)-jerk(x['physical'],x))))
        scores[m]=dict(rows=len(values),good=len(selected),expected=len(inputs),
            golden_pass=sum(r['golden_or_trace_error'] is not None and r['golden_or_trace_error']<=1e-4 for r in values if r['check']=='golden'),
            status=Counter(str(r.get('status','error')) for r in values),
            saturation=sum(r['saturated_input_channels']>0 for r in selected),
            api_median_us=median(r['run_api_wall_us'] for r in selected) if selected else None,
            output_delta_median=np.median(change,axis=0).tolist() if change else None,
            output_abs_delta_median=np.median(np.abs(change),axis=0).tolist() if change else None,
            nominal_lateral_jerk_away_mps3=median(directional) if directional else None,
            nominal_lateral_jerk_away_positive=sum(x>1e-9 for x in directional),
            model5_match=sum(r['golden_or_trace_error'] is not None and r['golden_or_trace_error']<=1e-4 for r in selected) if m==5 else None)
    write_json(out/'summary.json',scores)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','run','audit'))
    p.add_argument('out',type=Path)
    p.add_argument('--flights',type=Path)
    args=p.parse_args()
    if args.action=='freeze':
        freeze(args.out,args.flights)
    elif args.action=='run':
        run_board(args.out,'192.168.77.2',5240,capture,summarize)
    else:
        summarize(args.out)
