"""Profile the ten allowed release001 models on the existing board."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .fullroute_plan import write_json
from .joint18_board_stage import BUNDLE, SOURCE, run_board
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_proxy import GOLDEN_TOLERANCE, query_client


MODELS=(18,8,11,14,3,16,7,17,2,6)


def capture(out,host,port):
    meta=SOURCE/'development_rows.json'
    data=SOURCE/'development_predictions.npz'
    rows=read(meta)
    subset=[i for i,r in enumerate(rows) if r['split']=='development']
    registry={r['numeric_id']:r['id'] for r in read(BUNDLE/'dpu_model_registry.json')['models']}
    files=[meta,data,*[BUNDLE/'golden'/(registry[m]+'.txt') for m in MODELS]]
    write_json(out/'profile_freeze.json',dict(models=list(MODELS),rows=subset,inputs={str(p):digest(p) for p in files}))
    client=query_client(host,port)
    raw=np.load(data)['raw237']
    with (out/'golden_ten.jsonl').open('x',encoding='utf-8',buffering=1) as f:
        for m in MODELS:
            for i,row in enumerate(np.loadtxt(BUNDLE/'golden'/(registry[m]+'.txt'))):
                answer=client.infer(m,row[:237]); error=float(np.max(abs(answer['U_raw_physical']-row[237:241])))
                ok=answer['status']==0 and answer['actual_model_id']==m and error<=GOLDEN_TOLERANCE
                f.write(json.dumps(dict(model=m,row=i,error=error,pass_=ok,**answer))+'\n')
    check=(out/'golden_ten.jsonl').read_text(encoding='utf-8').splitlines()
    if len(check)!=320 or not all(json.loads(x)['pass_'] for x in check):raise RuntimeError('ten-model goldens did not qualify')
    with (out/'stage_requests.jsonl').open('x',encoding='utf-8',buffering=1) as f:
        for i in subset:
            for m in MODELS:
                try:
                    answer=client.infer(m,raw[i]); r=dict(model=m,row=i,**answer)
                except (OSError,ValueError) as e:
                    r=dict(model=m,row=i,error=repr(e))
                f.write(json.dumps(r)+'\n')


def summarize(out):
    f=out/'stage_requests.jsonl'
    if not f.exists():return
    freeze=read(out/'profile_freeze.json')
    if any(digest(Path(p))!=h for p,h in freeze['inputs'].items()):raise RuntimeError('profile input changed')
    rows=read(SOURCE/'development_rows.json')
    teacher=np.load(SOURCE/'development_predictions.npz')['teacher']
    scale=np.asarray(read(BUNDLE/'normalization.json')['u_std'])
    results=[json.loads(line) for line in f.read_text(encoding='utf-8').splitlines()]
    expected={(m,i) for i in freeze['rows'] for m in MODELS}
    if len(results)!=len(expected) or {(r['model'],r['row']) for r in results}!=expected:
        raise RuntimeError('missing or repeated profile first attempts')
    if any(r.get('status')==0 and r['actual_model_id']!=r['model'] for r in results):
        raise RuntimeError('runtime model ID mismatch')
    groups={r['group']:{} for r in rows if r['split']=='development'}
    costs={}; models={}
    for m in MODELS:
        tried=[r for r in results if r['model']==m]
        good=[r for r in tried if r.get('status')==0]
        timing={name:{str(q):float(np.percentile([r[name] for r in good],q)) for q in (50,95,99,100)}
                for name in ('run_api_wall_us','board_service_us','rtt_us')}
        costs[str(m)]=dict(api_us=int(np.ceil(timing['run_api_wall_us']['99'])),
                           service_us=int(np.ceil(timing['board_service_us']['99'])))
        for name in groups:
            bucket=[r for r in good if rows[r['row']]['group']==name]
            delta=[(r['U_raw_physical']-teacher[r['row']])/scale for r in bucket]
            if not delta:raise RuntimeError(f'no valid ID {m} observations for {name}')
            groups[name][str(m)]=float(np.mean(np.square(delta)))
        models[str(m)]=dict(attempts=len(tried),successful=len(good),timing_us=timing,
                            outcomes=Counter(r.get('status','transport') for r in tried))
    write_json(out/'profile.json',dict(models=models,rows_per_stage=Counter(rows[i]['group'] for i in freeze['rows']),
               phase_mse=groups,costs=costs,default_model=8,price_per_100us=.015))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path);parser.add_argument('--read-only',action='store_true');a=parser.parse_args()
    if a.read_only:summarize(a.out)
    else:run_board(a.out,'192.168.77.2',5241,capture,summarize,
                   ssh_options=('-b','192.168.125.1','-o','ConnectTimeout=5'))
