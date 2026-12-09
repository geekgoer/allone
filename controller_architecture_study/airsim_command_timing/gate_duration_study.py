"""Freeze and execute same-start short and sustained 60 ms gate updates."""
import argparse
from itertools import permutations
from pathlib import Path

from .fullroute_plan import VEHICLES, write_json
from .gate_guard_study import run_one
from .joint18_catalog import BUNDLE, RESULTS
from .run_fullroute import read
from .run_single_period_contrast import digest
from .route_gust import wind_steps

OLD=RESULTS/'central_gate_guard_20261209_001'
START,SHORT,LONG=18400,18640,20320
TARGET='Drone2'
NEW=[[.018,.025],[-.018,-.024],[-.026,.038]]
RECHECK=([[-.018,-.012],[.018,.024],[.031,-.046]],[[.03,.038],[-.031,.015],[.013,-.02]])


def replay_tables(plan):
    base=plan['arms']['F']
    tables={}
    diffs={}
    for arm,end in [('F',START),('S',SHORT),('L',LONG)]:
        template=next(row for row in base if row['vehicle']==TARGET and row['release_ms']==START)
        changed=[dict(template,release_ms=t,period_ms=60,segment=next(r['segment'] for r in reversed(base)
                      if r['vehicle']==TARGET and r['release_ms']<=t)) for t in range(START+60,end+1,60)]
        unchanged=[row for row in base if row['vehicle']!=TARGET or not START<row['release_ms']<=end]
        fleet=sorted(unchanged+changed,key=lambda r:(r['release_ms'],r['priority']))
        before={(r['vehicle'],r['release_ms']):r for r in base}
        after={(r['vehicle'],r['release_ms']):r for r in fleet}
        assert len(after)==len(fleet)=={'F':900,'S':901,'L':908}[arm]
        assert all(r['model']==5 and not r.get('optional') for r in fleet)
        assert all(before.get(k)==r for k,r in after.items() if k[0]!=TARGET or not START<k[1]<=end)
        assert all(after.get(k)==r for k,r in before.items() if k[0]!=TARGET or not START<k[1]<=end)
        for v in VEHICLES:
            lane=[r for r in fleet if r['vehicle']==v]
            assert all(b['release_ms']-a['release_ms']==b['period_ms'] for a,b in zip(lane,lane[1:]))
        cost=sum(plan['costs'][str(r['model'])]['api_us'] for r in fleet)
        assert cost=={'F':73800,'S':73882,'L':74456}[arm] and cost<=plan['budget_us']
        diffs[arm]=dict(total=len(fleet),cost_us=cost,removed=[before[k] for k in sorted(before.keys()-after.keys())],
                        added=[after[k] for k in sorted(after.keys()-before.keys())],
                        field_changes=[dict(before=before[k],after=after[k]) for k in sorted(after.keys()&before.keys()) if after[k]!=before[k]])
        tables[arm]=fleet
    target=lambda a:[r for r in tables[a] if r['vehicle']==TARGET and r['release_ms']<=SHORT]
    assert target('S')==target('L')
    for a,last,next_release in [('S',SHORT,18720),('L',LONG,20400)]:
        lane={r['release_ms']:r for r in tables[a] if r['vehicle']==TARGET}
        assert lane[last]['period_ms']==60 and lane[next_release]['period_ms']==80
        assert min(k for k in lane if k>last)==next_release
    return tables,diffs


def freeze(out):
    source=OLD/'development_freeze.json'
    extra=OLD/'extra_development_freeze.json'
    previous=read(source)
    tables,diff=replay_tables(previous)
    initial=[c['initial'] for c in read(extra)['cases'].values()]+[NEW]
    assert len(initial)==3 and initial[0]!=initial[1] and NEW not in initial[:2]
    offsets, trials={},{}
    scenarios=[(i,d) for i in (1,2,3) for d in (1,-1)]
    for block,((i,d),seq) in enumerate(zip(scenarios,permutations('FSL')),1):
        key=f'b{block:02d}'
        offsets[key]=dict(start_id=i,initial=initial[i-1],direction=d,opening=1.348,wind=wind_steps(previous['wave'],d),order=seq)
        for arm in seq:
            trials[f'{key}_{arm}']=dict(case=key,action=arm,start_ms=START)
    offsets['preflight']=dict(initial=[[-.014,.032],[.027,-.035],[0.,.019]],direction=-1,opening=1.348,
                              wind=wind_steps(previous['wave'],-1))
    inputs=[source,extra,OLD/'arm_resources/ps_central_admission',OLD/'Blocks_joint18/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll',
            BUNDLE/'dpu_model_registry.json',BUNDLE/'normalization.json']
    assert not (out/'duration_freeze.json').exists()
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'release_tables.json',tables)
    write_json(out/'release_diff.json',diff)
    write_json(out/'duration_freeze.json',dict(case=previous['case'],costs=previous['costs'],budget_us=75000,wave=previous['wave'],
             cases=offsets,trials=trials,preflight=dict(case='preflight',action='L',start_ms=START),
             hashes={str(p):digest(p) for p in inputs},table_sha256=digest(out/'release_tables.json'),
             pairing=dict(t_ms=18425,second_t_ms=18665,thresholds=[.035,.18,.09],prefix_ms=400),
             selection=dict(start_ms=START,short_end_ms=SHORT,long_end_ms=LONG)))


def preflight_ok(out,directory):
    f=out/directory
    if not (f/'result.json').exists() or not (f/'adoption_audit.json').exists():
        return dict(passed=False,reason='missing preflight logs')
    raw=read(f/'result.json')
    adopted={r['id']:r for r in read(f/'adoption_audit.json')[TARGET]['events']}
    target=[r for r in raw['requests'] if r['vehicle']==TARGET and START<r['release_ms']<=LONG]
    on_time=sum(bool(adopted.get(r['tag'],{}).get('adopted_ns')) and r['status']=='adopted' for r in target)
    after=next((r for r in raw['requests'] if r['vehicle']==TARGET and r['release_ms']>LONG),None)
    checks=dict(expected_window=[r['release_ms'] for r in target]==list(range(START+60,LONG+1,60)),
                all_model5=all(r.get('inferred_model')==5 for r in target),on_time=on_time==32,
                restored=bool(after and after['release_ms']==20400 and after['period_ms']==80 and after['status']=='adopted'),
                commands_logged=all('dnn_output' in r and 'command_rates_throttle' in r for r in target),
                clock=raw['clock_consistent'],within_budget=raw['dpu_us']<=75000)
    return dict(passed=all(checks.values()),checks=checks,window_adopted=on_time,actual_api_us=raw['dpu_us'])


def freeze_recheck(out,direction):
    target=out/'replication_freeze.json'
    assert not target.exists()
    plan=read(out/'duration_freeze.json')
    cases,trials={},{}
    for i,initial in enumerate(RECHECK,1):
        key=f'rep{i:02d}'
        order='LSF' if i==1 else 'FSL'
        cases[key]=dict(start_id=i,initial=initial,direction=direction,opening=1.348,wind=wind_steps(plan['wave'],direction),order=order)
        for arm in order:
            trials[f'{key}_{arm}']=dict(case=key,action=arm,start_ms=START)
    write_json(target,dict(cases=cases,trials=trials))


def run(out,args):
    import airsim

    args.joint18=True
    plan=read(out/'duration_freeze.json')
    if digest(out/'release_tables.json')!=plan['table_sha256'] or not all(digest(Path(p))==h for p,h in plan['hashes'].items()):
        raise ValueError('frozen calendars or inputs changed')
    expected_dll=next(h for p,h in plan['hashes'].items() if p.endswith('UE4Editor-AirSim.dll'))
    assert digest(out/'Blocks_joint18/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll')==expected_dll
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    if not client.ping():
        raise RuntimeError('isolated AirSim unavailable')
    log=out/'Blocks_joint18/Saved/Logs/Blocks.log'
    tables=read(out/'release_tables.json')
    pilot='preflight_L'
    run_one(out,args,client,plan,pilot,plan['preflight'],log,tables['L'])
    verdict=preflight_ok(out,pilot)
    write_json(out/'preflight_audit.json',verdict)
    print('PREFLIGHT',verdict,flush=True)
    if not verdict['passed']:
        return
    if (out/'replication_freeze.json').exists():
        extra=read(out/'replication_freeze.json')
        plan['cases'].update(extra['cases'])
        plan['trials'].update(extra['trials'])
    for name,spec in plan['trials'].items():
        run_one(out,args,client,plan,name,spec,log,tables[spec['action']])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','gateduration','freeze-recheck'))
    p.add_argument('out',type=Path)
    p.add_argument('--direction',type=int,choices=(-1,1),default=1)
    p.add_argument('--binary')
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    args=p.parse_args()
    if args.action=='freeze':
        freeze(args.out)
    elif args.action=='freeze-recheck':
        freeze_recheck(args.out,args.direction)
    else:
        run(args.out,args)
