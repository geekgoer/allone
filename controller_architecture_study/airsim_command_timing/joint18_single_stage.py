"""Frozen single-loop development tests for the stage-ranked release001 model."""
from argparse import ArgumentParser
from pathlib import Path

from environment import Gate
from .fullroute_plan import write_json
from .joint18_catalog import RESULTS
from .run_fullroute import read
from .run_single_dnn_actions import trial
from .run_single_period_contrast import digest
from .run_turn_score import assess, pair
from .run_whole_bend_rate import ROUTES
from .run_exit_period import aligned_state

SOURCE = RESULTS/'central_turn_models_20261207_001/freeze/protocol.json'
ARMS = dict(fixed5=dict(model=5,begin_ms=0,end_ms=6361),
            fixed9=dict(model=9,begin_ms=0,end_ms=6361),
            entry9=dict(model=9,begin_ms=2460,end_ms=3960))
ORDER = (('fixed5','fixed9','entry9'),('entry9','fixed5','fixed9'),('fixed9','entry9','fixed5'))


def freeze(out):
    phase=read(out/'phase_summary.json')
    assert 9 in phase['stages']['entry/outward'] and phase['models']['9']['successes']==846
    plan=read(SOURCE)
    plan['calendars']={'100':plan['model_tables']['5']}
    plan['source_sha256']=digest(SOURCE)
    plan['arms']=ARMS
    plan['trials']=[dict(name=f'{i:02d}_{lane}_{arm}', lane=lane,arm=arm)
                    for i,order in enumerate(ORDER,1) for lane in (ROUTES if i%2 else ROUTES[::-1]) for arm in order]
    plan['gain_threshold_cm']=1.
    plan['margin_tolerance_cm']=1.30
    plan['label']='development only, hypothesis stage model 9'
    target=out/'single_freeze.json'
    if target.exists():
        raise FileExistsError(target)
    write_json(target,plan)


def assess_stage(raw, plan, lane, arm):
    config=plan['arms'][arm]
    wanted=[dict(row,model=config['model'] if config['begin_ms']<=row['release_ms']<config['end_ms'] else 5)
            for row in plan['calendars']['100']]
    local=dict(plan,calendars={'100':wanted})
    result=assess(raw,local,lane,100)
    origin=raw['server_origin_ns']
    result['pre_first_release']=aligned_state(raw['trace'],origin-20_000_000,origin,50_000_000)
    assert raw['planned_jobs']==wanted
    assert all(r['inferred_model']==expected['model']
               for r,expected in zip(raw['requests'],wanted) if 'inferred_model' in r)
    result['api_ms']=sum(r.get('dpu_run_us',0) for r in raw['requests'])/1000
    result['model_counts']={str(i):sum(r.get('inferred_model')==i for r in raw['requests']) for i in (5,9)}
    return result


def rescore(out):
    protocol=read(out/'single_freeze.json')
    records={}
    for row in protocol['trials']:
        p=out/'single'/row['name']
        if p.with_suffix('.json').exists():
            records[row['name']]=assess_stage(read(p.with_suffix('.json')),protocol,row['lane'],row['arm'])
        elif p.with_suffix('.failure.json').exists():
            records[row['name']]=read(p.with_suffix('.failure.json'))
    groups={}
    for lane in ROUTES:
        for variant in ('fixed9','entry9'):
            rows=[]
            for j in range(1,4):
                a,b=(records.get(f'{j:02d}_{lane}_{arm}') for arm in ('fixed5',variant))
                if a is None or b is None:
                    continue
                r=pair(a,b)
                # fixed9 changes the common prefix, so only use the initial
                # alignment already present in both records for that comparison.
                if variant=='fixed9':
                    from .run_exit_period import difference
                    from .run_single_period_contrast import STATE_LIMITS
                    first,second=a.get('pre_first_release'),b.get('pre_first_release')
                    aligned=difference(first,second) if first and second else None
                    state_ok=aligned is not None and all(v<=limit for v,limit in zip(aligned,STATE_LIMITS))
                    r.update(state_ok=state_ok,state_delta=aligned,
                             eligible=bool(state_ok and r['executed'] and r['trajectory_ok'] and r['flight_ok']))
                r.update(block=j, full_api_delta_ms=b['api_ms']-a['api_ms'] if 'api_ms' in a and 'api_ms' in b else None)
                r['passes']=bool(r['eligible'] and r['gain_cm']>=1. and r['margin_change_cm']>=-1.30)
                rows.append(r)
            groups[f'{lane}/{variant}']=dict(rows=rows,attempted=len(rows),eligible=sum(r['eligible'] for r in rows),
                                            passes=sum(r['passes'] for r in rows))
    write_json(out/'single_summary.json',dict(records=records,groups=groups))


def run(out,args):
    import airsim
    protocol=read(out/'single_freeze.json')
    if protocol['source_sha256']!=digest(SOURCE):
        raise RuntimeError('original geometry or scoring constraints changed')
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    if not client.ping():
        raise RuntimeError('isolated AirSim unavailable')
    args.width,args.direction=protocol['geometry']['width_m'],1
    args.joint18=True
    args.output=out/'single'
    args.output.mkdir(exist_ok=True)
    for row in protocol['trials']:
        name,lane,arm=(row[k] for k in ('name','lane','arm'))
        failure=args.output/(name+'.failure.json')
        if (args.output/(name+'.json')).exists() or failure.exists():
            continue
        if (args.output/(name+'.log')).exists():
            write_json(failure,dict(failure='interrupted first attempt'))
            continue
        route=protocol['routes'][lane]
        try:
            trial(args,client,lane,False,'reference',name,dict(route,bend_period_ms=100,
                  stage_upgrade=protocol['arms'][arm],adoption_audit=True,
                  gate=Gate(1,route['gate_center'],route['gate_orientation'])))
        except Exception as exc:
            write_json(failure,dict(failure=repr(exc)))
        rescore(out)
        obs=read(out/'single_summary.json')['records'][name]
        print(name,obs.get('failure'),obs.get('delivery_ok'),obs.get('space',{}).get('equivalent_cm'),flush=True)
        if obs.get('failure') and 'before READY' in obs['failure']:
            break


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','run','rescore'))
    p.add_argument('out',type=Path)
    p.add_argument('--binary')
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    args=p.parse_args()
    if args.mode=='run':
        run(args.out,args)
    else:
        (freeze if args.mode=='freeze' else rescore)(args.out)
