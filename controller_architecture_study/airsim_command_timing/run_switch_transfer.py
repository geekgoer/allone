"""Three-aircraft development gate for the single-aircraft switchback action."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from statistics import median

from .fullroute_plan import SPEED, VEHICLES, calendar, write_json
from .joint18_catalog import SCENE, RESULTS
from .run_fullroute import fly, read
from .run_joint18_stage import summarize
from .run_switchback import SOURCE, LANE
from .run_single_period_contrast import digest
from .run_single_period_contrast import STATE_LIMITS
from .run_exit_period import aligned_state, difference


def freeze(out):
    solo=read(out/'switch_summary.json')
    assert len(solo['records'])==16 and solo['comparisons']['fixed9>state']['qualified']
    evidence=solo['comparisons']['fixed9>state']['pairs']
    valid=[e for e in evidence if e['eligible']]
    guard=dict(gain_cm=min(e['gain_cm'] for e in valid),margin_delta_cm=min(e['margin_delta_cm'] for e in valid),
               margin_cm=min(solo['records'][f'{e["block"]:02d}_state']['margin_cm'] for e in valid))
    original=read(SCENE)
    # Transfer the short bend's lateral shape, preserving the staggered
    # three-aircraft geometry and the original 24 s route and spacing.
    short=read(SOURCE)['routes'][LANE]
    up,down=[p['coefficients'][1] for p in short['layout']['segments'][1:3]]
    old=RESULTS/'central_joint18_stage2_20261207_001/mechanism_freeze.json'
    profile=read(old)
    windows=[]
    for i,bends in enumerate(original['bends']):
        y=[]
        start=0.
        for k,(a,b) in enumerate(bends):
            direction=1 if k==0 else -1
            y.extend(((start,a,[0.]*6),(a,a+1.5,[direction*t for t in up]),
                      (a+1.5,b,[direction*t for t in down])))
            windows.append(dict(vehicle=VEHICLES[i],action_id=f'{i}_{k}',from_s=a+.91,until_s=a+1.39,
                model=5,step_ms=0,cooldown_ms=120,prefer='c',qualified={'c':{VEHICLES[i]:guard}},
                switchback=dict(reversal_s=a+1.5,direction=direction,lookahead_s=.34,vy_min=.84)))
            start=b
        y.append((start,24,[0.]*6))
        original['layouts'][i]['segments']=[dict(start_time=p,duration=q-p,heading_orientation=[1,0,0,0],
            coefficients=[[SPEED*p,SPEED,0,0,0,0],side,[-3,0,0,0,0,0]]) for p,q,side in y]
        original['gate_times'][i]=[2.,bends[0][0]+2.07,bends[1][0]+2.07,23.7]
    a=[dict(j,model=9) for j in calendar(original,[180]*3)]
    b=deepcopy(a)
    for w in windows:
        cutoff=(w['switchback']['reversal_s']-.18)*1000
        future=[j for j in b if j['vehicle']==w['vehicle'] and j['release_ms']>=cutoff][:2]
        for job in future:
            job['model']=5
    orders=(('A','C','B','C'),)
    order=[{'id':f'{i:02d}_{arm}','arm':arm} for i,arm in enumerate(orders[0],1)]
    path=out/'transfer_freeze.json'
    if path.exists():
        raise FileExistsError(path)
    write_json(path,dict(case=original,arms={'A':a,'B':b,'C':a},windows=windows,costs=profile['costs'],
        budget_us=44400,order=order,guard=guard,sources={f.as_posix():digest(f) for f in
        (out/'switch_summary.json',SOURCE,SCENE,old)},label='three-aircraft development only'))


def rescore(out):
    plan=read(out/'transfer_freeze.json')
    rows={}
    for slot in plan['order']:
        p=out/'transfer'/slot['id']
        if (p/'result.json').exists() or (p/'failure.json').exists():
            rows[slot['id']]=summarize(p)
    baseline=rows.get('01_A',{})
    for slot,r in rows.items():
        if slot.endswith('_C') and baseline.get('phase_scores') and r.get('phase_scores'):
            r['against_A_margin_cm']={v:(r['phase_scores'][v]['min_margin_m']-baseline['phase_scores'][v]['min_margin_m'])*100
                if None not in (r['phase_scores'][v]['min_margin_m'],baseline['phase_scores'][v]['min_margin_m']) else None
                for v in VEHICLES}
            r['against_A_gain_cm']=baseline['team_turn_cm']-r['team_turn_cm'] if None not in (
                baseline['team_turn_cm'],r['team_turn_cm']) else None
    write_json(out/'transfer_summary.json',dict(runs=rows))
    gate=[]
    for k,r in rows.items():
        if k.endswith('_C'):
            executed=r.get('edited_commands',[])
            gate.append(dict(trial=k,accepted=bool(r.get('installed',0) and executed and all(e['on_time'] for e in executed)
                and r.get('all_crossed') and r['actual_ontime']==r['planned'] and
                all(x is not None and x>=-1.30 for x in r.get('against_A_margin_cm',{}).values())
                and len(r.get('against_A_margin_cm',{}))==3)))
    if len(gate)==2:
        write_json(out/'transfer_gate.json',dict(trials=gate,qualified=all(x['accepted'] for x in gate)))


def freeze_formal(out):
    gate=read(out/'transfer_gate.json')
    if not gate['qualified']:
        raise RuntimeError('three-aircraft development did not qualify')
    plan=read(out/'transfer_freeze.json')
    plan['sources'][(out/'transfer_gate.json').as_posix()]=digest(out/'transfer_gate.json')
    plan['order']=[]
    conditions=[
        ((.04,-.08),(-.03,.06),(.02,.08)),
        ((-.02,.08),(.04,-.06),(-.01,.10)),
        ((.01,.12),(-.04,.04),(.04,-.06)),
        ((-.03,-.03),(.02,.08),(-.04,-.03)),
        ((.05,.04),(-.01,-.10),(.02,.03)),
        ((-.03,.09),(-.05,-.07),(.03,-.04)),
    ]
    for block,order in enumerate(permutations('ABC'),1):
        for arm in order:
            plan['order'].append(dict(id=f'{block:02d}_{arm}',arm=arm,initial_offsets=conditions[block-1]))
    p=out/'formal_freeze.json'
    if p.exists():
        raise FileExistsError(p)
    write_json(p,plan)


def rescore_formal(out):
    plan=read(out/'formal_freeze.json')
    trial={}
    for slot in plan['order']:
        p=out/'formal'/slot['id']
        if (p/'result.json').exists() or (p/'failure.json').exists():
            trial[slot['id']]=summarize(p)
        if (p/'result.json').exists():
            origin=read(p/'result.json')['server_origin_ns']
            tracks=read(p/'tracks.json')
            trial[slot['id']]['comparison_initial']={v:aligned_state(tracks.get(v,[]),origin-20_000_000,
                                                                    origin,50_000_000) for v in VEHICLES}
            # Additional diagnostic inside the shared command prefix. Preserve
            # the primary pre-release pairing, including missing brackets.
            raw=read(p/'result.json')
            prefix=[(r['vehicle'],r['release_ms'],r.get('inferred_model'),r['status']) for r in raw['requests']
                    if r['release_ms']<2100]
            trial[slot['id']]['prefix_commands']=prefix
            trial[slot['id']]['prefix_initial']={v:aligned_state(tracks.get(v,[]),origin+2_000_000_000,
                                                                 origin+2_100_000_000,50_000_000) for v in VEHICLES}
    pairs=[]
    for block in range(1,7):
        for arm in 'AB':
            x,y=(trial.get(f'{block:02d}_{a}') for a in (arm,'C'))
            if not (x and y):
                continue
            states={}
            later={}
            for v in VEHICLES:
                q,s=x.get('comparison_initial',{}).get(v),y.get('comparison_initial',{}).get(v)
                states[v]=difference(q,s) if q and s else None
                q,s=x.get('prefix_initial',{}).get(v),y.get('prefix_initial',{}).get(v)
                later[v]=difference(q,s) if q and s else None
            state_ok=all(r and all(v<=cap for v,cap in zip(r,STATE_LIMITS)) for r in states.values())
            paired=bool(state_ok and all(t.get('all_crossed') and t['actual_ontime']==t['planned'] and
                                        t.get('team_turn_cm') is not None for t in (x,y)))
            dx,dy=x.get('dpu_us'),y.get('dpu_us')
            gain=None if any(t.get('team_turn_cm') is None for t in (x,y)) else x['team_turn_cm']-y['team_turn_cm']
            margins={v:100*(y['phase_scores'][v]['min_margin_m']-x['phase_scores'][v]['min_margin_m'])
                if all(t.get('phase_scores',{}).get(v,{}).get('min_margin_m') is not None for t in (x,y)) else None
                for v in VEHICLES}
            pairs.append(dict(block=block,against=arm,paired=paired,state=states,gain_cm=gain,gate_changes_cm=margins,
                dpu_delta_us=dy-dx if None not in (dx,dy) else None,
                prefix_state=later,prefix_matches=bool(x.get('prefix_commands') and
                    x.get('prefix_commands')==y.get('prefix_commands') and
                    all(r and all(v<=cap for v,cap in zip(r,STATE_LIMITS)) for r in later.values())),
                actual_matched=bool(paired and dx and dy and abs(dy-dx)/dx<=.05)))
    metrics={}
    for arm in 'ABC':
        rows=[r for k,r in trial.items() if k.endswith('_'+arm)]
        finished=[r for r in rows if r.get('team_turn_cm') is not None]
        metrics[arm]=dict(planned=6,observed=len(rows),scored=len(finished),passed_gates=sum(
            bool(r.get('all_crossed')) for r in rows),contacts=sum(bool(r.get('contacts')) for r in rows),
            commands=sum(r.get('planned',0) for r in rows),timely=sum(r.get('actual_ontime',0) for r in rows),
            confirmations=sum(r.get('ps_ontime',0) for r in rows),installed=sum(r.get('installed',0) for r in rows),
            triggers=sum(r.get('triggers',0) for r in rows),
            zero_install=sum(r.get('installed',0)==0 for r in rows),
            reasons=dict(sum((Counter(r.get('candidate_status',{})) for r in rows),Counter())),
            median_turn_cm=median(r['team_turn_cm'] for r in finished) if finished else None,
            median_api_us=median(r['dpu_us'] for r in finished) if finished else None)
    write_json(out/'formal_summary.json',dict(trials=trial,planned=18,pairs=pairs,metrics=metrics))


def run(out,args):
    import airsim
    formal=args.mode=='formal'
    group='formal' if formal else 'transfer'
    plan=read(out/(group+'_freeze.json'))
    assert all(digest(Path(p))==h for p,h in plan['sources'].items())
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    assert client.ping()
    args.joint18=True
    (out/group).mkdir(exist_ok=True)
    for slot in plan['order']:
        p=out/group/slot['id']
        if p.exists():
            if not (p/'result.json').exists() and not (p/'failure.json').exists():
                write_json(p/'failure.json',dict(error='interrupted first attempt'))
            continue
        arm=slot['arm']
        case=plan['case'].copy()
        if formal:
            case['initial_offsets']=slot['initial_offsets']
        try:
            fly(args,client,p,case,plan['arms'][arm],plan['budget_us'],
                joint18=dict(mode='online' if arm=='C' else 'fixed',costs=plan['costs'],
                             windows=plan['windows'] if arm=='C' else []))
        except Exception as e:
            write_json(p/'failure.json',dict(error=repr(e)))
        (rescore_formal if formal else rescore)(out)
        r=read(out/(group+'_summary.json'))['trials' if formal else 'runs'][slot['id']]
        print(slot['id'],{k:r.get(k) for k in ('error','installed','actual_ontime','team_turn_cm','min_gate_margin_cm',
                                               'dpu_us','against_A_margin_cm')},flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','run','rescore','freeze-formal','formal','rescore-formal'))
    p.add_argument('out',type=Path)
    p.add_argument('--binary')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    a=p.parse_args()
    if a.mode in ('run','formal'):
        run(a.out,a)
    else:
        {'freeze':freeze,'rescore':rescore,'freeze-formal':freeze_formal,'rescore-formal':rescore_formal}[a.mode](a.out)
