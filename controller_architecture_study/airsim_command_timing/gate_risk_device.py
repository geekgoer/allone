"""Same-input device and teacher comparison for the frozen three-model menu."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .fullroute_plan import reference, write_json
from .gate_duration_teacher import native_window, raw, verify_teacher
from .gate_risk import PREVIOUS
from .gate_risk_trials import MODELS
from .joint18_board_stage import run_board
from .joint18_catalog import BUNDLE
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_proxy import query_client
from ..fast_convex_preprocess import encode


def samples(out):
    if (out/'same_inputs.json').exists():
        return read(out/'same_inputs.json')
    eligible=defaultdict(list)
    sources={}
    for name in ('dev_1_calm_B','dev_2_calm_B','dev_3_calm_B','dev_4_calm_B',
                 'dev_1_gust1800_B','dev_3_gust1800_B'):
        p=PREVIOUS/name
        f=p/'result.json'
        result=read(f)
        case=read(p/'config.json')['case']
        gust='gust' in name
        wd=read(p/'wind.json') if gust else None
        onset=(next(z['returned_ns'] for z in wd['rpc'] if any(z['wind']))-wd['origin_ns'])/1e6 if wd else None
        sources[name]=dict(result_sha256=digest(f),config_sha256=digest(p/'config.json'))
        for r in result['requests']:
            if r['status']!='adopted' or len(r.get('raw237',[]))!=237:
                continue
            i=r['worker']; layout=case['layouts'][i]; x=layout['segments'][0]['coefficients'][0]
            t=(r['position'][0]-x[0])/x[1]
            ref=r['route_progress']
            ey=r['position'][1]-ref['position'][1]
            dy=r['velocity'][1]-ref['velocity'][1]*r['velocity'][0]/x[1]
            spans=case['bends'][i]
            if gust:
                if not onset+90<r['release_ms']<onset+1250:
                    continue
                phase='after_gust'
            elif any(a<=t<b for a,b in spans):
                phase='reverse' if case['shape']=='reverse' and t>=spans[1][0] else 'outward' if ey*dy>0 else 'returning'
            else:
                if t>=spans[0][0]:
                    continue
                phase='straight'
            eligible[(phase,name)].append((r,layout,t))
    result=[]
    for (phase,name), values in sorted(eligible.items()):
        for i in np.linspace(0,len(values)-1,min(5,len(values)),dtype=int):
            r,layout,t=values[i]
            first_x=layout['segments'][0]['coefficients'][0][0]
            # Each online reference window's first x is encoded relative to current x.
            ref_time=(r['raw237'][7]+r['position'][0]-first_x)/5.
            result.append(dict(key=len(result),phase=phase,run=name,tag=r['tag'],vehicle=r['vehicle'],
                               t_s=t,ref_time=ref_time,layout=layout,raw237=r['raw237'],
                               state={k:r[k] for k in ('position','velocity','quaternion')}))
    write_json(out/'same_inputs.json',result)
    write_json(out/'input_sources.json',sources)
    return result


def bench(out,host,port):
    rows=samples(out)
    client=query_client(host,port)
    f=out/'model_requests.jsonl'
    try:
        with f.open('x',encoding='utf-8',buffering=1) as stream:
            order=[(mode,m,r) for mode in ('blocked','alternating')
                   for m,r in ([(m,r) for m in MODELS for r in rows] if mode=='blocked' else
                               [(m,r) for r in rows for m in MODELS])]
            previous=None
            for mode,m,r in order:
                try:
                    response=client.infer(m,r['raw237'])
                except (OSError,ValueError) as error:
                    response=dict(error=repr(error))
                stream.write(json.dumps(dict(mode=mode,model=m,key=r['key'],previous_model=previous,
                                              phase=r['phase'],**response))+'\n')
                previous=m
    finally:
        client.close()


def summarize(out):
    source=samples(out)
    labels={}
    try:
        teacher,identity=verify_teacher()
        for r in source:
            state=raw(r['state'])
            refs=native_window(r['layout']).window(r['ref_time'],include_body_rates=False)
            error=float(np.max(np.abs(encode(state,refs)-np.array(r['raw237']))))
            labels[r['key']]=dict(encoded_max=error,teacher=teacher.query(state,refs)[0].tolist() if error<=.001 else None)
    except (AssertionError,FileNotFoundError,ImportError) as error:
        identity=dict(error=repr(error))
    requests=[json.loads(x) for x in (out/'model_requests.jsonl').read_text().splitlines()]
    group=defaultdict(list)
    by_key={}
    for r in requests:
        group[r['mode'],r['phase'],r['model']].append(r)
        group[r['mode'],'all',r['model']].append(r)
        if r.get('status')==0:
            if r['actual_model_id']!=r['model']:
                raise ValueError('board returned a different model than requested')
            by_key[r['mode'],r['key'],r['model']]=np.array(r['U_raw_physical'])
    scale=np.array(read(BUNDLE/'normalization.json')['u_std'])
    output=[]
    for (mode,phase,m),rows in sorted(group.items()):
        valid=[r for r in rows if r.get('status')==0]
        delta=[by_key[mode,r['key'],m]-labels[r['key']]['teacher'] for r in valid
               if labels.get(r['key'],{}).get('teacher') is not None]
        effects=[by_key[mode,r['key'],m]-by_key[mode,r['key'],16] for r in valid if (mode,r['key'],16) in by_key]
        limits=np.array([[2.,-3.,-3.,-2.],[20.,3.,3.,2.]])
        def p99(field,seq=valid):
            return float(np.quantile([r[field] for r in seq],.99)) if seq else None
        output.append(dict(mode=mode,phase=phase,model=m,n=len(rows),ok=len(valid),teacher_n=len(delta),
                           api_p99_us=p99('run_api_wall_us'),service_p99_us=p99('board_service_us'),
                           saturation=sum(r.get('saturated_input_channels',0)>0 for r in rows),
                           command_clip=sum(any(np.array(r['U_raw_physical'])<limits[0]) or
                                            any(np.array(r['U_raw_physical'])>limits[1]) for r in valid),
                           mse=float(np.mean((np.asarray(delta)/scale)**2)) if delta else None,
                           channel_abs_p90=np.quantile(np.abs(delta),.9,axis=0).tolist() if delta else None,
                           output_delta_to16_p90=np.quantile(np.abs(effects),.9,axis=0).tolist() if effects else None))
    write_json(out/'model_summary.json',dict(teacher_identity=identity,labels=labels,rows=output))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('mode',choices=('prepare','board','audit'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=='board':
        run_board(a.out,'192.168.77.2',5241,bench,lambda _:None,
                  ssh_options=('-b','192.168.125.1','-o','ConnectTimeout=5'),
                  private_directory='route_b_sched_bench')
    else:
        (samples if a.mode=='prepare' else summarize)(a.out)
