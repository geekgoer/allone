"""Evaluate both PS decision functions on recorded inputs, keeping the original trajectories."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from subprocess import PIPE, Popen

from .fullroute_plan import SPEED, VEHICLES, reference, write_json
from .joint18_catalog import RESULTS, phase
from .run_fullroute import read


def state(row, case):
    i=VEHICLES.index(row['vehicle'])
    x,y,_=row['position']
    vx,vy,_=row['velocity']
    t=max(0.,x/SPEED)
    path=case['layouts'][i]
    e=y-reference(path,t)[1]
    rate=vy-reference(path,t,1)[1]*vx/SPEED
    group=('straight','entry','exit').index(phase(t,case['bends'][i]))*2+int(abs(e)>.01 and e*rate>0)
    return group,float(abs(rate) if e*rate>=0 else 0.)


def replay(probe, plan, folder):
    case=read(folder/'config.json')['case']
    rows=read(folder/'result.json')['requests']
    anchors={(r['vehicle'],r['release_ms']) for r in rows}
    grid=sorted((t+step,v) for v,t in anchors for step in (0,90) if not step or (v,t+180) in anchors)
    # Same protected footprint as the board, including optional peer slots.
    neighbors={a:[b for b in grid if abs(a[0]-b[0])<55] for a in grid}
    cap={a:min(6000//len(neighbors[b]) for b in members) for a,members in neighbors.items()}
    reserved=len(anchors)*plan['costs']['9']['api_us']
    modes=Counter()
    groups=Counter()
    traces=[]
    def ask(line):
        probe.stdin.write(line+'\n')
        probe.stdin.flush()
        answer=probe.stdout.readline().split()
        if not answer:
            raise RuntimeError('policy probe exited')
        return list(map(int,answer))
    for row in sorted((r for r in rows if 'ready_ns' in r),key=lambda r:r['ready_ns']):
        v,t=row['vehicle'],row['release_ms']
        if not row['sample_adopted_id'] or (v,t+180) not in anchors:
            continue
        g,growth=state(row,case)
        room=plan['budget_us']-reserved+plan['costs']['9']['api_us']
        m,n,cost=ask(f"state {g} {growth} {plan['price_per_100us']} {room} {cap[t+180,v]} {cap[t+90,v]}")
        if not n:
            raise RuntimeError('baseline disappeared from replay budget')
        reserved+=cost-plan['costs']['9']['api_us']
        modes[f'{m}/{180//n}']+=1
        groups[g]+=1
        traces.append(dict(tag=row['tag'],vehicle=v,group=g,model=m,period_ms=180//n,reserved_us=reserved))
    # One-step order counterfactuals at observed dispatch time, using original costs and releases.
    dispatched=sorted((r for r in rows if 'dispatch_ns' in r and 'visible_ns' in r),key=lambda r:r['dispatch_ns'])
    contested=changed=0
    for i,row in enumerate(dispatched):
        at=row['dispatch_ns']
        ready=[r for r in dispatched[i:] if r['visible_ns']<=at]
        if len(ready)<2:
            continue
        assert len({r['vehicle'] for r in ready})==len(ready)<=3
        msg=[]
        for r in ready:
            owner=VEHICLES.index(r['vehicle'])
            weight=1+state(r,case)[1]*.180/.08
            service=plan['costs'][str(r['model'])]['service_us']+80
            msg.append(f"{owner} {service} {r['cutoff_ns']//1000} {r['ready_ns']//1000} {weight}")
        selected,=ask(f"ready {len(ready)} {at//1000} "+' '.join(msg))
        edf=min(ready,key=lambda r:(r['cutoff_ns'],r['ready_ns'],r['tag']))
        changed+=int(VEHICLES[selected]!=edf['vehicle'])
        contested+=1
    return dict(modes=dict(modes),groups=dict(groups),reserved_us=reserved,contested=contested,
                different_from_edf=changed,choices=traces)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('probe',type=Path)
    a=p.parse_args()
    plan=read(a.out/'joint_policy_freeze.json')
    root=RESULTS/'central_resource_pipeline_20261208_002/pipeline'
    results={}
    with Popen([str(a.probe.resolve())],stdin=PIPE,stdout=PIPE,text=True) as exe:
        for ph in ('straight','entry','exit'):
            for direction in ('other','outward'):
                for i in range(1,19):
                    c=plan['costs'][str(i)]
                    e=plan['phase_mse'][f'{ph}/{direction}'][str(i)]
                    exe.stdin.write(f"{i} {c['api_us']} {c['service_us']+80} {e}\n")
        exe.stdin.flush()
        for folder in sorted(root.iterdir()):
            if (folder/'result.json').is_file():
                results[folder.name]=replay(exe,plan,folder)
        exe.stdin.close()
        if exe.wait()!=0 or len(results)!=6:
            raise RuntimeError('incomplete replay')
    write_json(a.out/'joint_policy_replay.json',results)
    for case,data in results.items():
        print(case,{k:v for k,v in data.items() if k not in ('choices','groups')})
