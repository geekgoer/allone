"""Complete the three terminally interrupted trials without overwriting evidence."""

import argparse
from collections import Counter
from pathlib import Path

from environment import Gate
from .fullroute_plan import write_json
from .run_fullroute import read
from .run_single_dnn_actions import trial
from .run_single_period_contrast import digest
from .run_turn_score import assess, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('run','replay'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--binary')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    args = parser.parse_args()
    out = args.out
    frozen = out/'freeze'
    plan = read(frozen/'protocol.json')
    formal = read(frozen/'formal.json')
    for name,summary in (('protocol.json','sha256.json'),('formal.json','formal.sha256.json')):
        assert digest(frozen/name)==read(frozen/summary)[name]
    original = read(out/'comparison.json')
    runs = original['runs'].copy()
    interrupted = ('06_straight_100','06_straight_200','06_straight_50')
    assert tuple(runs)[-3:]==interrupted and all('failure' in runs[n] for n in interrupted)
    lane = 'straight'
    route = plan['routes'][lane]
    args.output = folder = out/'continuation'
    if args.mode=='run':
        import airsim
        folder.mkdir()
        client = airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
        assert client.ping()
        args.width,args.direction=plan['geometry']['width_m'],1
        write_json(folder/'order.json',list(interrupted))
    else:
        assert read(folder/'order.json')==list(interrupted)
    for name in interrupted:
        rate = int(name.rsplit('_',1)[1])
        raw,fail = (folder/f'{name}{ext}' for ext in ('.json','.failure.json'))
        if args.mode=='run':
            try:
                trial(args,client,lane,False,'reference',name,dict(route,
                    gate=Gate(1,route['gate_center'],route['gate_orientation']),
                    bend_period_ms=rate,adoption_audit=True))
            except Exception as exc:
                write_json(fail,dict(failure=repr(exc)))
        runs[name] = assess(read(raw),plan,lane,rate) if raw.is_file() else read(fail)
        print(name,runs[name].get('counts',runs[name].get('failure')),flush=True)
    delta = formal['delta_cm']
    write_json(folder/'comparison.json',dict(delta_cm=delta,runs=runs,
        interrupted_first_attempts=list(interrupted),original_comparison_sha256=digest(out/'comparison.json'),
        contrasts=contrasts(runs,plan['order'],delta),
        counts=dict(attempted=len(runs),delivered=sum(bool(v.get('delivery_ok')) for v in runs.values()),
                    scored=sum('equivalent_cm' in v.get('space',{}) for v in runs.values()),
                    crossed_with_clearance=sum(bool(v.get('flight_ok')) for v in runs.values()),
                    statuses=dict(sum((Counter(v.get('counts',{})) for v in runs.values()),Counter())))))


if __name__=='__main__':
    main()
