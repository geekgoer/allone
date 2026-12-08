"""Run identical online control with either EDF or the existing sigma dispatcher."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import subprocess

from .fullroute_plan import VEHICLES, gates, write_json
from .joint18_catalog import RESULTS
from .route_gust import settings
from .run_exit_period import next_gate_time
from .run_fullroute import fly, read
from .run_single_period_contrast import digest


OLD = RESULTS/'central_ac_gust_formal_20261208_001'
ROOT = Path(__file__).parent.relative_to(Path.cwd())
MS = 1_000_000


def config(plan, mode):
    return dict(settings(plan,'C'),joint_dispatch=mode)


def candidates(plan):
    focus=defaultdict(list)
    files={}
    for block in range(1,7):
        folder=OLD/f'{block:02d}_zero_C'
        for n in ('result.json','tracks.json','adoption_audit.json'):
            files[(folder/n).as_posix()]=digest(folder/n)
        board=read(folder/'result.json')
        tracks=read(folder/'tracks.json')
        events=read(folder/'adoption_audit.json')
        origin=board['server_origin_ns']
        jobs=[r for r in board['requests'] if 'dpu_start_ns' in r]
        for i,v in enumerate(VEHICLES):
            ts={n:next_gate_time(tracks[v],g,origin) for n,g in enumerate(gates(plan['case'],i),1)}
            adop={e['id']:(e['adopted_ns']-origin)/MS for e in events[v]['events'] if e.get('adopted_ns')}
            for r in jobs:
                t=r['release_ms']
                d=r.get('joint_decision')
                if r['vehicle']!=v or t%180 or not d or r['tag'] not in adop:
                    continue
                for n in (2,3):
                    lead=(ts[n] or 0)-adop[r['tag']]
                    if not 350<=lead<=1400:
                        continue
                    contenders=[p for p in jobs if p.get('visible_ns',float('inf'))<=r['dispatch_ns']<=p['dpu_start_ns']]
                    overlap=(len(contenders)==r['ready_count'] and len(contenders)>1 and r in contenders)
                    # A candidate may also have waited while another ready task was first.
                    if not overlap:
                        overlap=any(p['ready_count']>1 and r['visible_ns']<=p['dispatch_ns']<r['dispatch_ns']
                                    for p in jobs)
                    focus[v,n,t].append(dict(block=block,overlap=overlap,lead_ms=lead,growth_mps=d['growth_mps']))
    ranked=[]
    for (v,n,t),xs in focus.items():
        count=sum(x['overlap'] for x in xs)
        if count>=2 and len(xs)>=4:
            ranked.append(dict(vehicle=v,gate=n,release_ms=t,overlap_blocks=count,lead_median_ms=median(x['lead_ms'] for x in xs),
                               growth_median_mps=median(x['growth_mps'] for x in xs),blocks=xs))
    chosen=[]
    for v in VEHICLES:
        for n in (2,3):
            rows=[r for r in ranked if (r['vehicle'],r['gate'])==(v,n)]
            chosen.extend(sorted(rows,key=lambda r:(-r['overlap_blocks'],-r['growth_median_mps'],r['release_ms']))[:3])
    if not chosen:
        raise ValueError('historical data provide no repeated gate-relevant contention')
    return chosen,files


def same_input(plan,out):
    binary=out/'joint_policy_probe.exe'
    if not binary.is_file():
        raise FileNotFoundError('build joint_policy_probe.exe in the preflight folder first')
    errors=plan['phase_mse']
    lines=[]
    for name in ('straight','entry','exit'):
        for trend in ('other','outward'):
            for i in range(1,19):
                cost=plan['costs'][str(i)]
                lines.append(f"{i} {cost['api_us']} {cost['service_us']+80} {errors[name+'/'+trend][str(i)]:.17g}")
    states=[f"state {g} {growth} {plan['price_per_100us']} {room} {end} {mid}"
            for g in range(6) for growth in (0,.15,.35,.65,1.2,2.5) for room in (60,250,600,3000,75000)
            for end,mid in ((2000,2000),(500,200),(500,0))]
    # First row EDF tag is owner zero in these fixtures; assert sigma output separately.
    fixtures=[('single','ready 1 0 0 800 9000 0 1',0),
              ('same_first','ready 2 0 0 800 9000 0 1 1 250 10000 20 .1',0),
              ('different_first','ready 2 0 0 800 9000 0 1 1 250 10000 20 5',1),
              ('deadline_guard','ready 2 0 0 800 6900 0 1 1 250 10000 20 5',0)]
    runs={}
    for mode in ('edf','sigma'):
        cfg=config(plan,mode)
        assert cfg.pop('joint_dispatch')==mode and cfg==settings(plan,'C')
        data=lines+states+[r[1] for r in fixtures]
        result=subprocess.run([str(binary.resolve())],input='\n'.join(data)+'\n',capture_output=True,text=True,check=True)
        runs[mode]=result.stdout.splitlines()
    assert runs['edf']==runs['sigma'] and len(runs['edf'])==len(states)+len(fixtures)
    examples=[]
    for (name,line,expected),actual in zip(fixtures,runs['edf'][len(states):]):
        assert int(actual)==expected
        examples.append(dict(name=name,edf=0,sigma=int(actual),input=line))
    write_json(out/'same_input.json',dict(configs={m:config(plan,m) for m in runs},n=len(states),probe_sha=digest(binary),
               inputs=states,outputs=runs['edf'][:len(states)],ready_fixtures=examples,
               selected_calls=dict(Counter(int(r.split()[1]) for r in runs['edf'][:len(states)]))))


def freeze(out, pre=None):
    path=out/'dispatch_freeze.json'
    if path.exists():
        raise FileExistsError(path)
    source=OLD/'route_gust_freeze.json'
    old=read(source)
    plan={k:old[k] for k in ('case','arms','budget_us','phase_mse','costs','price_per_100us','wave','checks','simulator_sha256')}
    plan['arms']={'C':plan['arms']['C']}
    out.mkdir(parents=True,exist_ok=True)
    files={source.as_posix():digest(source)}
    if pre is None:
        keys,evidence=candidates(plan)
        files.update(evidence)
        plan['keys']=keys
        same_input(plan,out)
        files[(out/'same_input.json').as_posix()]=digest(out/'same_input.json')
        plan['trials']={f'smoke_{m}':dict(old['trials']['01_gust_C'],dispatch=m) for m in ('edf','sigma')}
        plan.update(phase='preflight')
        build=out
    else:
        prefile=pre/'dispatch_freeze.json'
        verdict=pre/'technical_audit.json'
        p=read(prefile)
        if not read(verdict)['passed']:
            raise ValueError('both complete online modes must pass the technical flight')
        for n in (prefile,verdict,pre/'same_input.json'):
            files[n.as_posix()]=digest(n)
        plan['keys']=p['keys']
        plan['trials']={n[:-1]+mode:dict(old['trials'][n[:-1]+'C'],dispatch=mode) for n in old['trials']
                        for mode in ('edf' if n.endswith('A') else 'sigma',)}
        plan.update(phase='formal')
        build=pre
    plan['arm_sha256']=(build/'arm_resources/SHA256SUMS.txt').read_text().split()[0]
    for name in ('dispatch_duel.py','dispatch_duel_audit.py','resource_pipeline.hpp','joint_policy.hpp','run_fullroute.py',
                 'joint_policy_acceptance.py','turn_score.py','route_gust.py','route_gust_audit.py'):
        files[(ROOT/name).as_posix()]=digest(ROOT/name)
    plan['sources']=files
    write_json(path,plan)


def run(args):
    import airsim

    out=args.out
    plan=read(out/'dispatch_freeze.json')
    assert all(digest(Path(n))==h for n,h in plan['sources'].items())
    assert (out/'arm_resources/SHA256SUMS.txt').read_text().split()[0]==plan['arm_sha256']
    assert digest(out/'Blocks_joint18/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll')==plan['simulator_sha256']
    args.joint18=True
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    if not client.ping():
        raise RuntimeError('isolated AirSim unavailable')
    for slot,spec in plan['trials'].items():
        folder=out/slot
        if folder.exists():
            print('Preserved',slot,flush=True)
            continue
        print('RUN',slot,flush=True)
        try:
            fly(args,client,folder,{**plan['case'],'initial_offsets':spec['initial']},plan['arms']['C'],plan['budget_us'],
                joint18=config(plan,spec['dispatch']),mode='PIPE',wind=spec['wind'])
        except Exception as exc:
            folder.mkdir(exist_ok=True)
            write_json(folder/'failure.json',dict(error=repr(exc)))
            print(slot,repr(exc),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','dispatchduel'))
    p.add_argument('out',type=Path)
    p.add_argument('--preflight',type=Path)
    p.add_argument('--binary')
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    a=p.parse_args()
    if a.action=='freeze':
        freeze(a.out,a.preflight)
    else:
        run(a)
