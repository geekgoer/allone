"""Recheck the 5 -> 11 action in exactly three frozen bend pairs."""

import argparse
from collections import Counter
from pathlib import Path

from environment import Gate
from .fullroute_plan import write_json
from .run_fullroute import read
from .run_single_dnn_actions import trial
from .run_single_insert import board_calendars
from .run_single_period_contrast import MS, digest
from .run_turn_models import board_command, measurement, tables
from .run_turn_score import pair
from .run_whole_bend_rate import LIMITS


ORDER = ((5,11),(11,5),(5,11))
BEND = 'bend_1500'
MIN_GAIN_CM, MAX_LOSS_CM = 1.,1.30
WINDOW_COMMANDS = 30


def freeze(out, source, revision):
    manifest=source/'freeze/protocol.json'
    assert read(manifest.with_name('sha256.json'))[manifest.name]==digest(manifest)
    plan=read(manifest)
    assert plan['model_tables']==tables() and plan['limits_ms']==LIMITS
    assert all(v['passed'] for v in read(source/'golden_summary.json').values())
    plan.update(source_protocol_sha256=digest(manifest),repeat_source_commit=revision,
                repeat_runner_sha256=digest(Path(__file__)),repeat_order=ORDER,
                repeat_min_gain_cm=MIN_GAIN_CM,repeat_max_loss_cm=MAX_LOSS_CM,
                board_binary_sha256=(source/'arm_build/SHA256SUMS.txt').read_text().split()[0],
                blocks_dll_sha256=(source/'blocks_dll.sha256.txt').read_text().strip().lower())
    (out/'freeze').mkdir()
    target=out/'freeze/protocol.json'
    write_json(target,plan)
    write_json(target.with_name('sha256.json'),{target.name:digest(target)})


def timed_failures(raw, measurement):
    width=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
    failures=[]
    for a,r in zip(measurement['audit'],raw['requests']):
        if a['ps_status']=='adopted' and a['status']=='confirmed':
            continue
        adopted=a['server_event'].get('adopted_ns')
        relative=adopted-raw['server_origin_ns'] if adopted else None
        failures.append(dict(a,model=r.get('inferred_model'),planned_model=r['model'],
                             cutoff_ps_ms=r['cutoff_ns']/MS if 'cutoff_ns' in r else None,
                             actual_adoption_ps_ms=[(relative-width)/MS,relative/MS] if relative is not None else None,
                             ps_receipt_ms=r['receipt_ns']/MS if 'receipt_ns' in r else None,
                             ps_poll_finished_ms=r['receipt_check_end_ns']/MS if 'receipt_check_end_ns' in r else None))
    return failures


def summarize(runs, min_gain, max_loss):
    pairs=[]
    for i,order in enumerate(ORDER,1):
        a,b=(runs[f'{i:02}_{model}'] for model in (5,11))
        row=pair(a,b)
        both_windows=all(sum(t['dpu_run_us']>0 for t in v.get('window_inferences',[]))==WINDOW_COMMANDS
                         for v in (a,b))
        row.update(index=i,order=order,full_window_cost=both_windows,
                   extra_dpu_per_command_ms=row['delta_dpu_ms']/WINDOW_COMMANDS if both_windows else None)
        row['joint_pass']=row['eligible'] and row['gain_cm']>=min_gain and row['margin_change_cm']>=-max_loss
        row['margin_risk']=row['eligible'] and row['margin_change_cm']<-max_loss
        pairs.append(row)
    n=sum(r['eligible'] for r in pairs)
    passed=sum(r['joint_pass'] for r in pairs)
    return dict(runs=runs,pairs=pairs,eligible=n,joint_pass=passed,margin_risks=[p['index'] for p in pairs if p['margin_risk']],
                decision='insufficient_pairs' if n<2 else 'candidate' if passed>=2 else 'joint_benefit_not_repeated',
                counts=dict(attempted=len(runs),delivered=sum(bool(v.get('delivery_ok')) for v in runs.values()),
                    crossed=sum(bool(v.get('flight_ok')) for v in runs.values()),
                    scored=sum('equivalent_cm' in v.get('space',{}) for v in runs.values()),
                    contacts=sum(bool(v.get('collision')) for v in runs.values()),
                    statuses=dict(sum((Counter(v.get('counts',{})) for v in runs.values()),Counter()))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','check-board','run','replay'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--revision')
    parser.add_argument('--binary')
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    args=parser.parse_args()
    root=args.out
    if args.mode=='freeze':
        return freeze(root,args.source,args.revision)
    path=root/'freeze/protocol.json'
    assert read(path.with_name('sha256.json'))[path.name]==digest(path)
    plan=read(path)
    assert plan['repeat_runner_sha256']==digest(Path(__file__))
    assert plan['repeat_order']==[list(t) for t in ORDER]
    if args.mode=='check-board':
        assert digest(root/'Blocks_audit/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll')==plan['blocks_dll_sha256']
        board_sha=board_command(args,['sha256sum',args.binary]).split()[0]
        assert board_sha==plan['board_binary_sha256']
        observed=board_calendars(args,'--whole-model-calendars')
        assert observed==dict(calendars=plan['model_tables'],limits_ms=LIMITS)
        write_json(root/'board_calendars.json',observed)
        print('Prior board binary, Blocks DLL, and release/model table verified.',flush=True)
        return
    client=None
    args.output=root/'formal'
    if args.mode=='run':
        import airsim
        assert read(root/'board_calendars.json')==dict(calendars=plan['model_tables'],limits_ms=LIMITS)
        client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
        assert client.ping()
        args.width,args.direction=plan['geometry']['width_m'],1
        args.whole_model_study=True
        args.output.mkdir()
    route=plan['routes'][BEND]
    runs={}
    for i,order in enumerate(plan['repeat_order'],1):
        for model in order:
            name=f'{i:02}_{model}'
            fail=args.output/f'{name}.failure.json'
            raw=args.output/f'{name}.json'
            if client:
                try:
                    trial(args,client,BEND,False,'reference',name,dict(route,bend_period_ms=100,window_model=model,
                          gate=Gate(1,route['gate_center'],route['gate_orientation']),adoption_audit=True))
                except Exception as exc:
                    write_json(fail,dict(failure=repr(exc)))
            try:
                if raw.is_file():
                    trace=read(raw)
                    row=measurement(trace,plan,BEND,model)
                    row['timed_failures']=timed_failures(trace,row)
                else:
                    row=read(fail) if fail.is_file() else dict(failure='missing_attempt')
            except (KeyError,ValueError,TypeError,AssertionError) as exc:
                row=dict(failure=f'scoring_error: {exc!r}')
            runs[name]=row
            print(name,row.get('counts',row.get('failure')),row.get('space',{}).get('equivalent_cm'),flush=True)
    report=summarize(runs,plan['repeat_min_gain_cm'],plan['repeat_max_loss_cm'])
    write_json(root/'comparison.json',report)
    print(report['counts'],report['decision'],flush=True)


if __name__=='__main__':
    main()
