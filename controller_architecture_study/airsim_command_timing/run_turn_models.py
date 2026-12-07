"""Compare resident DNN models on the same frozen 100 ms schedule."""

import argparse
from collections import Counter
from pathlib import Path
import shlex
from statistics import median
import subprocess

import numpy as np

from environment import Gate
from .fullroute_plan import write_json
from .run_fullroute import read
from .run_single_dnn_actions import trial
from .run_single_insert import board_calendars
from .run_single_period_contrast import MS, digest
from .run_turn_score import ORDER, assess, pair
from .run_whole_bend_rate import BEGIN, END, LIMITS, ROUTES, calendars

MODELS = {5:'main18_plain_mlp_h2_w128_seed0',13:'main18_plain_mlp_h4_w512_seed0',11:'main18_plain_mlp_h4_w1024_seed0'}
KERNELS = {5:'rq_80f10f44f81f',13:'rq_5fd992e42812',11:'rq_73c051a35e68'}
RATE_TO_MODEL = {200:5,100:13,50:11}
MODEL_ORDER = tuple(tuple((r,tuple(RATE_TO_MODEL[t] for t in tiers)) for r,tiers in b) for b in ORDER[:3])
GOLDEN_DIR = '/home/root/board_package_requant18_release001/golden'
TOLERANCE = .0001  # release001 physical-output tolerance


def tables():
    releases = calendars()['100']
    return {str(m):[dict(r,model=m if BEGIN<=r['release_ms']<END else 5) for r in releases] for m in MODELS}


def board_command(args, command):
    board=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',args.board,shlex.join(command)]
    ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',args.jump,shlex.join(board)] if args.jump else board
    return subprocess.check_output(ssh,text=True,timeout=40)


def freeze(args):
    old=args.source/'protocol.json'
    assert read(old.with_name('sha256.json'))[old.name]==digest(old)
    plan=read(old)
    files={}
    for model,name in MODELS.items():
        file=args.goldens/f'{name}.txt'
        values=np.loadtxt(file)
        assert values.shape==(32,245) and np.isfinite(values).all()
        files[str(model)]=dict(name=file.name,sha256=digest(file))
    plan.update(model_tables=tables(),model_order=MODEL_ORDER,golden_files=files,golden_tolerance=TOLERANCE,
                source_protocol_sha256=digest(old),source_base_commit=args.revision,model_runner_sha256=digest(Path(__file__)))
    (args.out/'freeze').mkdir()
    write_json(args.out/'freeze/protocol.json',plan)
    write_json(args.out/'freeze/sha256.json',{'protocol.json':digest(args.out/'freeze/protocol.json')})


def check_board(args, plan):
    import json

    observed=board_calendars(args,'--whole-model-calendars')
    write_json(args.out/'board_calendars.json',observed)
    assert observed==dict(calendars=plan['model_tables'],limits_ms=LIMITS)
    files=list(plan['golden_files'].values())
    hashes=board_command(args,['sha256sum',*(f'{GOLDEN_DIR}/{v["name"]}' for v in files)])
    (args.out/'board_golden_sha256.txt').write_text(hashes,encoding='utf8')
    assert hashes.splitlines()==[f'{v["sha256"]}  {GOLDEN_DIR}/{v["name"]}' for v in files]
    result=json.loads(board_command(args,[args.binary,'--whole-model-goldens',GOLDEN_DIR]))
    write_json(args.out/'golden_measurements.json',result)
    assert result['wire_tag_hex']=='9253dd1fc87f8d7f'
    checked={}
    for row in result['models']:
        identity=row['identity']
        id=identity['id']
        assert id not in checked and identity['model']==MODELS[id] and identity['kernel']==KERNELS[id]
        assert (identity['input_scale'],identity['output_scale'],identity['input_size'],identity['output_size'])==(16,.0625,240,4)
        assert len(row['rows'])==32
        actual=np.array([r['actual'] for r in row['rows']],dtype=float)
        expected=np.array([r['reference'] for r in row['rows']],dtype=float)
        error=np.max(np.abs(actual-expected))
        checked[id]=dict(identity=row['identity'],rows=32,max_abs_error=float(error),
                         passed=bool(np.isfinite(error) and error<=TOLERANCE and all(r['status']==0 for r in row['rows'])))
    write_json(args.out/'golden_summary.json',checked)
    assert set(checked)==set(MODELS) and all(v['passed'] for v in checked.values())
    print('Board tables and all 96 LocalDpu golden vectors verified.',flush=True)


def measurement(raw, plan, lane, model):
    data=assess(raw,dict(plan,calendars={'100':plan['model_tables'][str(model)]}),lane,100)
    events={r['tag']:r['server_event'] for r in data['audit']}
    window=[]
    transitions=[]
    previous=None
    for r in raw['requests']:
        if 'inferred_model' not in r:
            continue
        m=r['inferred_model']
        event=events.get(r['tag'],{})
        item=dict(tag=r['tag'],release_ms=r['release_ns']/MS,model=m,ps_status=r['status'],
                  actual_adoption_server_ns=event.get('adopted_ns') or None,
                  adoption_from_sample_ms=(event['adopted_ns']-r['sample_server_ns'])/MS if event.get('adopted_ns') else None,
                  dpu_run_us=r['dpu_run_us'],dpu_call_us=r['dpu_call_us'],
                  dispatch_to_run_us=r.get('dpu_dispatch_to_run_us'),dpu_switched=r['dpu_switched'])
        if BEGIN<=item['release_ms']<END:
            window.append(item)
        if item['release_ms'] in (BEGIN,END):
            transitions.append(dict(item,previous=previous))
        previous=m
    exact=len(transitions)==2 and [(t['previous'],t['model']) for t in transitions]==[(5,model),(model,5)]
    boundary_ok=bool(data['valid_table'] and exact and
        all(t['actual_adoption_server_ns'] and t['dpu_switched']==(model!=5) and t['ps_status']=='adopted'
            for t in transitions))
    return dict(data,window_model=model,window_inferences=window,transitions=transitions,boundary_ok=boundary_ok,
                delivery_ok=bool(data['delivery_ok'] and boundary_ok))


def comparison(runs):
    by_action={}
    for m in (13,11):
        for lane in ROUTES:
            blocks=[pair(*(runs[f'{k:02}_{lane}_{id}'] for id in (5,m))) for k in range(1,4)]
            eligible=[p for p in blocks if p['eligible']]
            medians={k:median(v[k] for v in eligible) if eligible else None
                     for k in ('gain_cm','delta_dpu_ms','margin_change_cm')}
            by_action[f'{lane}_5_to_{m}']=dict(blocks=blocks,eligible=len(eligible),attempted=3,medians=medians)
    return dict(runs=runs,comparisons=by_action,counts=dict(attempted=len(runs),
                delivered=sum(bool(v.get('delivery_ok')) for v in runs.values()),
                crossed=sum(bool(v.get('flight_ok')) for v in runs.values()),
                scored=sum('equivalent_cm' in v.get('space',{}) for v in runs.values()),
                contacts=sum(bool(v.get('collision')) for v in runs.values()),
                statuses=dict(sum((Counter(v.get('counts',{})) for v in runs.values()),Counter()))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','check-board','run','replay'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--goldens',type=Path)
    parser.add_argument('--revision')
    parser.add_argument('--binary')
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    args=parser.parse_args()
    if args.mode=='freeze':
        return freeze(args)
    root=args.out
    manifest=root/'freeze/protocol.json'
    plan=read(manifest)
    assert read(manifest.with_name('sha256.json'))[manifest.name]==digest(manifest)
    assert plan['model_runner_sha256']==digest(Path(__file__)) and plan['model_tables']==tables()
    assert plan['model_order']==[[[r,list(t)] for r,t in block] for block in MODEL_ORDER]
    if args.mode=='check-board':
        return check_board(args,plan)
    client=None
    if args.mode=='run':
        import airsim
        assert all(v['passed'] for v in read(root/'golden_summary.json').values())
        client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
        assert client.ping()
        args.width,args.direction=plan['geometry']['width_m'],1
        args.whole_model_study=True

    def collect(folder,name,lane,model):
        args.output=root/folder
        raw=args.output/f'{name}.json'
        fail=args.output/f'{name}.failure.json'
        if client:
            route=plan['routes'][lane]
            try:
                trial(args,client,lane,False,'reference',name,dict(route,bend_period_ms=100,window_model=model,
                      gate=Gate(1,route['gate_center'],route['gate_orientation']),adoption_audit=True))
            except Exception as exc:
                write_json(fail,dict(failure=repr(exc)))
        try:
            result=measurement(read(raw),plan,lane,model) if raw.is_file() else read(fail) if fail.is_file() else dict(failure='missing_attempt')
        except (KeyError,ValueError,TypeError,AssertionError) as exc:
            result=dict(failure=f'scoring_error: {exc!r}')
        print(name,result.get('counts',result.get('failure')),result.get('space',{}).get('equivalent_cm'),flush=True)
        return result

    if client:
        (root/'preflight').mkdir()
    probe={}
    for m in (13,11):
        for i in (1,2):
            name=f'bend_{m}_{i}'
            if not client and not any((root/'preflight').glob(f'{name}.*')):
                break
            probe[name]=collect('preflight',name,ROUTES[1],m)
            if probe[name].get('boundary_ok'):
                break
    passed=all(any(probe.get(f'bend_{m}_{i}',{}).get('boundary_ok') for i in (1,2)) for m in (13,11))
    write_json(root/'preflight_summary.json',dict(passed=passed,runs=probe))
    if not passed:
        print('STOP: switch and restoration not yet confirmed',flush=True)
        return
    if client:
        (root/'formal').mkdir()
    formal={f'{i:02}_{lane}_{m}':collect('formal',f'{i:02}_{lane}_{m}',lane,m)
            for i,block in enumerate(plan['model_order'],1) for lane,models in block for m in models}
    output=comparison(formal)
    write_json(root/'comparison.json',output)
    print(output['counts'],flush=True)


if __name__=='__main__':
    main()
