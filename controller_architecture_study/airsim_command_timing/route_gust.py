"""Run the frozen whole-route A/C comparison, with wind only on the simulator side."""
import argparse
from pathlib import Path

from .fullroute_plan import VEHICLES, write_json
from .joint18_catalog import RESULTS
from .run_fullroute import fly, read
from .run_joint_policy import score
from .run_single_period_contrast import digest


SOURCE = RESULTS/'central_strong_schedule_formal_20261208_001'
WIND_SOURCE = RESULTS/'central_gate_gust_formal_20261208_001'
TASK = Path('docs/tmp/Route-B全航程固定A与在线C突风对照执行计划_20261208.md')
MODULE = Path(__file__).parent.relative_to(Path.cwd())
ORDER = (
    ('zero_A','gust_C','zero_C','gust_A'),
    ('gust_A','zero_C','gust_C','zero_A'),
    ('zero_C','gust_C','zero_A','gust_A'),
    ('gust_A','zero_A','gust_C','zero_C'),
    ('gust_C','zero_A','gust_A','zero_C'),
    ('zero_C','gust_A','zero_A','gust_C'),
)


def settings(plan, arm):
    cfg = dict(costs=plan['costs'], ready_policy='edf')
    if arm == 'C':
        cfg.update(ready_policy='joint18_v1', phase_mse=plan['phase_mse'], bends=plan['case']['bends'],
                   price_per_100us=plan['price_per_100us'])
    return cfg


def wind_steps(wave, direction):
    return [[ms, [direction*x for x in vector]] for ms,vector in wave]


def freeze(out, preflight=None):
    target = out/'route_gust_freeze.json'
    if target.exists():
        raise FileExistsError(target)
    source = SOURCE/'joint_policy_freeze.json'
    wind_source = WIND_SOURCE/'02_gust_P/wind.json'
    original = read(source)
    plan = {key:original[key] for key in ('case','budget_us','costs','phase_mse','price_per_100us')}
    plan['arms'] = {arm:original['arms'][arm] for arm in ('A','C')}
    assert plan['budget_us'] == 75000
    for i, v in enumerate(VEHICLES):
        period,model = ((80,5),(80,5),(100,9))[i]
        a = [r for r in plan['arms']['A'] if r['vehicle']==v]
        assert a and all(r['model']==model and not r.get('optional') for r in a)
        assert all(t['release_ms']-s['release_ms']==period for s,t in zip(a,a[1:]))
        c = [r for r in plan['arms']['C'] if r['vehicle']==v]
        assert any(r.get('optional') for r in c)
        assert all(r['release_ms']%180==90 if r.get('optional') else r['release_ms']%180==0 for r in c)
    for arm in ('A','C'):
        baseline = read(SOURCE/f'01_{arm}/config.json')
        assert baseline['joint18'] == settings(plan,arm) and baseline['jobs'] == plan['arms'][arm]
    assert set(map(int,plan['costs'])) == set(range(1,19))
    for name,expected in original['experiment_identity']['scoring_sha256'].items():
        assert digest(Path(name)) == expected
    wave = read(wind_source)['schedule']
    assert [t for t,_ in wave] == [17950,18000,18050,18100,18150,18950,19000,19050,19100,19150]
    wind_binary = WIND_SOURCE/'arm_resources/SHA256SUMS.txt'
    arm_sha = wind_binary.read_text().split()[0]
    assert arm_sha == read(WIND_SOURCE/'wind_freeze.json')['arm_sha256']
    simulator = WIND_SOURCE/'Blocks_joint18/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll'
    plan.update(arm_sha256=arm_sha,previous_arm_sha256=original['experiment_identity']['arm_sha256'],
                simulator_sha256=digest(simulator), checks=dict(step_error_ms=30,pair_error_ms=20),
                task_commit='ba63495', wave=wave)
    files=[source,wind_source,wind_binary,TASK,*[MODULE/n for n in ('route_gust.py','run_fullroute.py','run_joint_policy.py',
           'turn_score.py','joint_policy_acceptance.py','fullroute_plan.py')]]
    if preflight is None:
        tests = (('smoke_pos_C',1),('smoke_neg_C',-1),('smoke_zero_A',0))
        plan['trials'] = {name:dict(arm=name[-1], direction=d, wind=wind_steps(wave,d),
                                   initial=[[0.,0.]]*3) for name,d in tests}
        plan['phase'] = 'preflight'
    else:
        verdict = preflight/'technical_audit.json'
        if not read(verdict)['passed']:
            raise ValueError('wind and full-route technical preflight did not qualify')
        files.extend((preflight/'route_gust_freeze.json',verdict,MODULE/'route_gust_audit.py'))
        trials = {}
        for block, order in enumerate(ORDER,1):
            assert set(order)=={'zero_A','gust_A','zero_C','gust_C'}
            initial = original['trials'][f'{block:02d}_A']['initial_offsets']
            assert original['trials'][f'{block:02d}_C']['initial_offsets'] == initial
            for cell in order:
                condition,arm = cell.split('_')
                direction = (1 if block%2 else -1) if condition=='gust' else 0
                trials[f'{block:02d}_{cell}'] = dict(block=block,condition=condition,arm=arm,direction=direction,
                                                   initial=initial,wind=wind_steps(wave,direction))
        for prefix in ('zero','gust'):
            assert sum(o.index(prefix+'_A')<o.index(prefix+'_C') for o in ORDER)==3
        plan.update(phase='formal',trials=trials)
    plan['sources'] = {p.as_posix():digest(p) for p in files}
    out.mkdir(parents=True,exist_ok=True)
    write_json(target,plan)


def run(out, args):
    import airsim

    plan = read(out/'route_gust_freeze.json')
    assert all(digest(Path(p))==h for p,h in plan['sources'].items())
    assert (out/'arm_resources/SHA256SUMS.txt').read_text().split()[0] == plan['arm_sha256']
    assert digest(out/'Blocks_joint18/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll')==plan['simulator_sha256']
    args.joint18=True
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    if not client.ping():
        raise RuntimeError('isolated AirSim unavailable')
    for slot,spec in plan['trials'].items():
        folder=out/slot
        if folder.exists():
            print('Preserving first attempt',slot,flush=True)
            continue
        arm=spec['arm']
        print('RUN',slot,flush=True)
        try:
            fly(args,client,folder,{**plan['case'],'initial_offsets':spec['initial']},plan['arms'][arm],
                plan['budget_us'],joint18=settings(plan,arm),mode='PIPE',wind=spec['wind'])
            measured=score(folder)
            write_json(folder/'joint_score.json',measured)
            print(slot,{k:measured[k] for k in ('on_time','planned','dpu_us','added_updates','different_from_edf')},flush=True)
        except Exception as error:
            folder.mkdir(exist_ok=True)
            write_json(folder/'failure.json',dict(error=repr(error)))
            print(slot,repr(error),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','routegust'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--preflight',type=Path)
    parser.add_argument('--binary')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    args=parser.parse_args()
    if args.action=='freeze':
        freeze(args.out,args.preflight)
    else:
        run(args.out,args)
