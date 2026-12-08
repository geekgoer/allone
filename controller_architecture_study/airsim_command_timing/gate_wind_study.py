"""Freeze and run a single gate-window intervention with identical timed wind."""
import argparse
from collections import Counter, defaultdict
from math import cos, sin, atan2
from pathlib import Path
from statistics import median

from gate_route import segment_gate_crossing
from .fullroute_plan import VEHICLES, gates, write_json
from .joint18_catalog import RESULTS
from .run_exit_period import aligned_state, difference, next_gate_time
from .run_fullroute import fly, read, track_metrics
from .run_single_period_contrast import digest, STATE_LIMITS
from .strong_route_audit import state_at
from .turn_score import spatial_score


SOURCE=RESULTS/'central_strong_schedule_formal_20261208_001'
MS=1_000_000


def load_trial(path):
    raw=read(path/'result.json')
    audits=read(path/'adoption_audit.json')
    journals={(v,e['id']):e for v,a in audits.items() if a.get('enabled') and a.get('vehicle')==v for e in a['events']}
    adopted={}
    for r in raw['requests']:
        ev=journals.get((r['vehicle'],r['tag']),{})
        t=ev.get('adopted_ns')
        if (t and ev['accepted'] and ev['expires_ns']==raw['server_origin_ns']+r['cutoff_ns'] and
                ev['previous']==r['sample_adopted_id'] and ev['received_ns']<=ev['taken_ns']<=t<=ev['expires_ns']):
            adopted[r['tag']]=(t-raw['server_origin_ns'])/MS
    return raw,read(path/'tracks.json'),adopted


def discover(case):
    grid=defaultdict(list)
    categories=Counter()
    examples={}
    evidence={}
    for block in range(1,7):
        trials=[]
        for arm in ('B','C'):
            folder=SOURCE/f'{block:02d}_{arm}'
            trials.append(load_trial(folder))
            for name in ('result.json','adoption_audit.json','tracks.json'):
                p=folder/name
                evidence[p.as_posix()]=digest(p)
        for i,v in enumerate(VEHICLES):
            rows=[{r['release_ms']:r for r in raw['requests'] if r['vehicle']==v and r['status']!='unused_opportunity'}
                  for raw,_,_ in trials]
            margins=[{n:next_gate_time(tracks[v],gate,raw['server_origin_ns']) for n,gate in enumerate(gates(case,i),1)}
                     for raw,tracks,_ in trials]
            for t in range(0,23781,180):
                changed=[u for u in (t+90,t+180) if rows[0].get(u,{}).get('model')!=rows[1].get(u,{}).get('model')]
                if not changed:
                    continue
                first=changed[0]
                if first not in rows[1]:
                    chosen=0
                else:
                    chosen=1
                gate_num=next((g for g,(a,b) in enumerate(case['bends'][i],2) if a*1000<=first<b*1000),None)
                if gate_num is None:
                    gate_num=next((g for g,(a,b) in enumerate(case['bends'][i],2) if a*1000-700<=first<a*1000),None)
                    phase='approach'
                else:
                    phase='bend'
                if gate_num is None:
                    categories['outside_searched_bends']+=1
                    continue
                comparisons=[]
                for j in (0,1):
                    tick=trials[j][2].get(rows[j].get(first,{}).get('tag'))
                    crossing=margins[j][gate_num]
                    if first in rows[j] and tick is not None and crossing is not None:
                        comparisons.append(crossing-tick)
                early=comparisons and min(comparisons)>50
                late=comparisons and max(comparisons)<-50
                key=phase+('_early' if early else '_late' if late else '_close')
                categories[key]+=1
                examples.setdefault(key,dict(block=block,aircraft=v,gate=gate_num,first_release_ms=first,lead_ms=comparisons))
                # This implementation allows one new midpoint on a long B gap.
                if not early or min(comparisons)<450 or first!=t+90 or chosen!=1 or first in rows[0] or not all(
                        u in rows[0] for u in (t,t+180)) or t+180 not in rows[1]:
                    continue
                raw,tr,ids=trials[1]
                old,base_track,_=trials[0]
                when=ids[rows[1][first]['tag']]
                def dy(ms):
                    prev=state_at(base_track[v],old['server_origin_ns']+round(ms*MS))
                    after=state_at(tr[v],raw['server_origin_ns']+round(ms*MS))
                    return after['velocity'][1]-prev['velocity'][1] if prev and after else None
                baseline=dy(when)
                response=None
                if baseline is not None:
                    for delay in range(25,401,25):
                        diff=[dy(when+delay+s) for s in (0,25)]
                        if None not in diff and all(abs(x-baseline)>=.05 for x in diff):
                            response=delay
                            break
                grid[v,gate_num,t].append(dict(block=block,lead_ms=min(comparisons),first_adopted_ms=when,
                    nominal_b_gate_ms=margins[0][gate_num],movement_proxy_ms=response))
    candidates=[dict(vehicle=v,gate=g,probe_ms=t,blocks=seq) for (v,g,t),seq in grid.items()]
    if not candidates:
        raise ValueError('no historical gate cell with measurable lead')
    candidates.sort(key=lambda q:(-sum(x['movement_proxy_ms'] is not None for x in q['blocks']),
                                  -len(q['blocks']),-median(x['lead_ms'] for x in q['blocks'])))
    return candidates,categories,examples,evidence


def wave(probe, cmd, amplitude):
    # Clocks follow the board-announced route origin, not wall-clock start.
    steps=[(-950,0),(-900,.25),(-850,.50),(-800,.75),(-750,1),
           (50,1),(100,.75),(150,.50),(200,.25),(250,0)]
    return [[probe+t,[amplitude*v*m for v in cmd]+[0.]] for t,m in steps]


def preflight(out):
    base=SOURCE/'joint_policy_freeze.json'
    p=read(base)
    candidates,categories,examples,evidence=discover(p['case'])
    pick=candidates[0]
    observed=[r['movement_proxy_ms'] for r in pick['blocks'] if r['movement_proxy_ms'] is not None]
    if len(observed)<2:
        raise ValueError('the historical early window lacks a repeated lateral velocity proxy')
    g=list(gates(p['case'],VEHICLES.index(pick['vehicle'])))[pick['gate']-1]
    yaw=2*atan2(float(g.orientation[3]),float(g.orientation[0]))
    patch=dict(vehicle=pick['vehicle'],probe_ms=pick['probe_ms'],gate=pick['gate'],side=-1,
               geometry=dict(x=float(g.center[0]),y=float(g.center[1]),nx=cos(yaw),ny=sin(yaw)),
               min_error_m=.065,min_growth_mps=.25,reaction_s=max(observed)/1000)
    base_jobs=p['arms']['B']
    row=next(j for j in base_jobs if j['vehicle']==pick['vehicle'] and j['release_ms']==pick['probe_ms'])
    loans=[*base_jobs,dict(row,release_ms=row['release_ms']+90,period_ms=90,optional=True)]
    p['jobs']=sorted(loans,key=lambda j:(j['release_ms'],j['priority']))
    p['patch']=patch
    p['old_log']=dict(candidates=candidates,counts=dict(categories),examples=examples)
    p['samples']={f'pre{i}_{key}':dict(wind=wave(pick['probe_ms'],[sin(yaw),-cos(yaw)],amp),enabled=False,
                    condition=key,initial=[[0,0]]*3) for i,order in enumerate((('zero','low','high'),('high','low','zero')),1)
                    for key in order for amp in ({'zero':0.,'low':4.,'high':6.}[key],)}
    p['sources']={base.as_posix():digest(base),**evidence}
    freeze(out,p)


def freeze(out,p):
    out.mkdir(parents=True,exist_ok=True)
    path=out/'wind_freeze.json'
    if path.exists():
        raise FileExistsError(path)
    write_json(path,p)


def result(path, plan):
    spec=plan['patch']
    if not (path/'result.json').is_file():
        p=path/'failure.json'
        return dict(error=read(p)['error'] if p.is_file() else 'no result')
    raw,tracks,adopted=load_trial(path)
    wind=read(path/'wind.json')
    case=read(path/'config.json')['case']
    assert raw['ready_policy']=='edf' and wind['origin_ns']==raw['server_origin_ns']
    assert raw['dpu_us']==sum(r.get('dpu_run_us',0) for r in raw['requests'])
    source=next(r for r in raw['requests'] if r['vehicle']==spec['vehicle'] and r['release_ms']==spec['probe_ms'])
    dec=source['gate_decision']
    statuses=Counter(r['status'] for r in raw['requests'])
    actual={(r['vehicle'],r['release_ms']):r for r in raw['requests'] if r['status']!='unused_opportunity'}
    proposed={(r['vehicle'],r['release_ms']):r['model'] for r in plan['jobs'] if not r.get('optional')}
    changed=sorted((t,v) for v,t in proposed.keys()|actual.keys()
                   if proposed.get((v,t))!=actual.get((v,t),{}).get('model'))
    if dec['status']=='installed':
        assert changed and all(v==spec['vehicle'] and t in (spec['probe_ms']+90,spec['probe_ms']+180) for t,v in changed)
    else:
        assert not changed
    targets=[actual[v,t] for t,v in changed]
    assert all(r.get('inferred_model',r['model'])==r['model'] for r in actual.values())
    v0=spec['vehicle']; i=VEHICLES.index(v0)
    path0=tracks.get(v0,[])
    origin=raw['server_origin_ns']
    gate=list(gates(case,i))[spec['gate']-1]
    crossing=next((m for a,b in zip(path0,path0[1:]) if
                   (m:=segment_gate_crossing(a['position'],b['position'],gate))),None)
    gate_time=next_gate_time(path0,gate,origin)
    starts=case['bends'][i][spec['gate']-2][0]
    all_planes={v:track_metrics(tracks.get(v,[]),case,j,origin) for j,v in enumerate(VEHICLES)}
    first_step=origin+wind['schedule'][1][0]*MS
    aligned={v:aligned_state(tracks[v],first_step-30*MS,first_step,50*MS) for v in VEHICLES}
    start_probe=dec.get('sample_server_ns')
    w_return=[w for w in wind['rpc'] if 'target_ms' in w]
    max_late=max((abs((r['returned_ns']-origin)/MS-r['target_ms']) for r in w_return),default=None)
    model_changes=[dict(tag=r['tag'],release_ms=r['release_ms'],model=r.get('inferred_model'),adopted_ms=adopted.get(r['tag']))
                   for r in targets]
    return dict(gate_y_cm=100*crossing.lateral_offset if crossing else None,
        gate_z_cm=100*crossing.vertical_offset if crossing else None,gate_ms=gate_time,
        target_margin_cm=100*all_planes[v0]['margin_by_gate_m'][spec['gate']-1] if crossing else None,
        bend_cm=spatial_score(path0,origin,case['layouts'][i],starts*1.6).get('equivalent_cm'),
        allies={v:100*q['min_margin_m'] if q['plane_crossings']==q['gates'] else None for v,q in all_planes.items() if v!=v0},
        team_margin_cm=min((100*q['min_margin_m'] for q in all_planes.values())) if all(q['plane_crossings']==q['gates'] for q in all_planes.values()) else None,
        physical=all_planes,decision=dec,decision_sample_ms=(start_probe-origin)/MS if start_probe else None,
        source_tag=source['tag'],first_changed=model_changes[0] if model_changes else None,changed=model_changes,
        actual_ontime=len(adopted),planned=len(actual),statuses=dict(statuses),dpu_us=raw['dpu_us'],
        window_dpu_us=sum(r.get('dpu_run_us',0) for r in raw['requests'] if spec['probe_ms']<r['release_ms']<=spec['probe_ms']+180),
        clock_consistent=raw['clock_consistent'],wind_return_max_error_ms=max_late,
        wind_valid=not wind['error'] and len(w_return)==len(wind['schedule']) and max_late is not None and max_late<=30,
        first_wind_return_ms=next(((r['returned_ns']-origin)/MS for r in w_return if any(r['wind'])),None),prewind=aligned)


def formal(out, pre):
    p=read(pre/'wind_freeze.json')
    obs={k:result(pre/k,p) for k in p['samples']}
    write_json(pre/'preflight_summary.json',obs)
    usable=lambda r:r.get('wind_valid') and r.get('decision_sample_ms') is not None and r['clock_consistent'] and r['actual_ontime']==r['planned'] and r['target_margin_cm'] is not None
    zero=[obs[f'pre{i}_zero'] for i in (1,2)]
    if not all(map(usable,zero)):
        raise ValueError('two usable no-wind B references are needed')
    sign=p['patch']['side']
    normal=max(sign*r['decision']['ey_m'] for r in zero)
    threshold=normal+.012
    chosen=None
    for name in ('low','high'):
        rows=[obs[f'pre{i}_{name}'] for i in (1,2)]
        matched=all('prewind' in x and 'prewind' in z and all(
            x['prewind'][v] and z['prewind'][v] and
            all(d<=limit for d,limit in zip(difference(x['prewind'][v],z['prewind'][v]),STATE_LIMITS))
            for v in VEHICLES) for x,z in zip(rows,zero))
        if matched and all(usable(r) and sign*r['decision']['ey_m']>=threshold+.005 and
               sign*r['decision']['slope_mps']>=.25 and sign*r['decision']['projected_gate_y_m']>0
               and r['decision']['eta_s']>=.45 and r['first_wind_return_ms']<r['decision_sample_ms'] for r in rows):
            chosen=name
            break
    if chosen is None:
        raise ValueError('neither side wind amplitude produced a repeatable timely, outward B state')
    zero_cmd=p['samples']['pre1_zero']['wind']; gust=p['samples'][f'pre1_{chosen}']['wind']
    initial=[[[.02,-.02],[-.015,.035],[0.,.02]],
             [[-.03,.04],[.018,-.035],[.012,.025]],
             [[.012,.025],[.041,.06],[-.03,-.027]]]
    p['patch']['min_error_m']=round(threshold,6)
    orders=(('zero_B','zero_P','gust_P','gust_B'),('gust_B','gust_P','zero_P','zero_B'),('zero_P','zero_B','gust_B','gust_P'))
    p['samples']={f'{i:02d}_{cell}':dict(wind=gust if cell.startswith('gust') else zero_cmd,enabled=cell.endswith('P'),
                  condition=cell.split('_')[0],initial=initial[i-1]) for i,order in enumerate(orders,1) for cell in order}
    p.update(preflight=dict(choice=chosen,zero_max_outward_m=normal),gates=dict(wind_pair_ms=20.,
                   state_limits=STATE_LIMITS,onset_min_cm=2.,min_benefit_cm=1.30,
                   max_tracking_loss_cm=1.,max_ally_loss_cm=1.30))
    p['sources'].update({x.as_posix():digest(x) for x in (pre/'wind_freeze.json',pre/'preflight_summary.json')})
    p['arm_sha256']=(pre/'arm_resources/SHA256SUMS.txt').read_text().split()[0]
    source_files=[Path('controller_architecture_study/airsim_command_timing')/n for n in
                  ('gate_wind_study.py','gate_wind_acceptance.py','run_fullroute.py','resource_pipeline.hpp','joint_policy.hpp','turn_score.py')]
    p['sources'].update({x.as_posix():digest(x) for x in source_files})
    freeze(out,p)


def run(out,args):
    import airsim

    p=read(out/'wind_freeze.json')
    assert all(digest(Path(n))==h for n,h in p['sources'].items())
    actual=(out/'arm_resources/SHA256SUMS.txt').read_text().split()[0]
    assert not p.get('arm_sha256') or actual==p['arm_sha256']
    args.joint18=True
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    assert client.ping()
    for key,s in p['samples'].items():
        folder=out/key
        if folder.exists():
            print('Preserved',key,flush=True)
            continue
        cfg=dict(costs=p['costs'],ready_policy='edf',phase_mse=p['phase_mse'],bends=p['case']['bends'],
                 price_per_100us=p['price_per_100us'],gate_patch={**p['patch'],'enable':s['enabled']})
        case={**p['case'],'initial_offsets':s['initial']}
        print('RUN',key,flush=True)
        try:
            fly(args,client,folder,case,p['jobs'],p['budget_us'],joint18=cfg,mode='PIPE',wind=s['wind'])
            measured=result(folder,p)
            write_json(folder/'summary.json',measured)
            print(key,{n:measured.get(n) for n in ('actual_ontime','planned','dpu_us','target_margin_cm','decision','wind_valid')},flush=True)
        except Exception as error:
            folder.mkdir(exist_ok=True)
            write_json(folder/'failure.json',dict(error=repr(error)))
            print(key,repr(error),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('preflight','formal','gatesidewind'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--preflight',type=Path)
    parser.add_argument('--binary')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    a=parser.parse_args()
    if a.action=='preflight':
        preflight(a.out)
    elif a.action=='formal':
        formal(a.out,a.preflight)
    else:
        run(a.out,a)
