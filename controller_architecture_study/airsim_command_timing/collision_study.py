"""Calibrate named AirSim contacts, then freeze and run a three-aircraft comparison."""
import argparse
from collections import Counter
from math import comb
from pathlib import Path
import re
from statistics import mean
from time import sleep

import numpy as np

from environment import Gate
from gate_visualization import spawn_gate_sequence
from gate_route import segment_gate_crossing
from .fullroute_plan import calendar, gates, VEHICLES, write_json
from .joint18_catalog import RESULTS
from .route_gust import settings, wind_steps
from .run_fullroute import fly, read, track_metrics
from .run_joint_policy import score
from .run_single_period_contrast import digest

SOURCE = RESULTS/'central_ac_gust_formal_20261208_001'
TARGET = 'Drone2'
GATE = 3
OPENINGS = (2.05, 1.26, 1.14)
TECHNICAL_LOG = 'contact_technical_verified.json'
CONTACT_PATTERN = re.compile(r'FALCON_GATE_CONTACT (\S+) (\d+) (\S+) ([\d.-]+) ([\d.-]+) ([\d.-]+)')


def freeze(out):
    source = SOURCE/'route_gust_freeze.json'
    plan = read(source)
    plan['arms']['F'] = calendar(plan['case'], [80]*3)
    assert len(plan['arms']['F']) == 900
    assert len(plan['arms']['F'])*plan['costs']['5']['api_us'] <= plan['budget_us']
    starts = [plan['trials'][f'{i:02d}_zero_A']['initial'] for i in range(1,7)]
    plan.update(source_sha256=digest(source), starts=starts, target=[TARGET,GATE],
                experiment_source_sha256={str(Path(__file__).parent.relative_to(Path.cwd())/name):digest(Path(__file__).with_name(name))
                                          for name in ('collision_study.py','prepare_contact_blocks.py','run_fullroute.py')},
                openings_m=OPENINGS, qualification='same aperture: both hit and clean completion observed, with centered negative control clear',
                normal={f'normal_{i}_{arm}':dict(block=i,arm=arm,initial=starts[i-1],direction=0)
                        for i,order in enumerate(('FAC','CAF'),1) for arm in order},
                development={f'dev_{j}_{label}':dict(arm='A',initial=[[0.,0.]]*3,direction=direction,opening=width)
                             for j,width in enumerate(OPENINGS) for label,direction in (('pos',1),('neg',-1))})
    path = out/'collision_freeze.json'
    with path.open('x', encoding='utf-8') as f:
        import json
        json.dump(plan,f,indent=2)


def contact_journal(path, offset):
    with path.open('rb') as f:
        f.seek(offset)
        lines=f.read().decode('utf-8',errors='replace').splitlines()
    return [dict(vehicle=m[1],sim_ns=int(m[2]),object_name=m[3],position=[float(x) for x in m.groups()[3:]],
                 log_line=line) for line in lines if (m:=CONTACT_PATTERN.search(line))]


def technical(client, out, case, log, *, openings=OPENINGS, both_sides=False):
    import airsim
    reports = []
    tests=[('positive',openings[0],(openings[0]+case['bar_m'])/2)]
    if both_sides:
        tests.append(('negative',openings[0],-(openings[0]+case['bar_m'])/2))
    tests.extend(('center',width,0.) for width in openings)
    for label, opening, lateral in tests:
        width=opening+case['bar_m']
        start=log.stat().st_size
        client.reset()
        client.simSetWind(airsim.Vector3r())
        client.simPause(False)
        v=VEHICLES[0]
        orientation=airsim.Quaternionr(0.,0.,0.,1.)
        pose=lambda x: airsim.Pose(airsim.Vector3r(float(x),lateral,-3.),orientation)
        client.simSetVehiclePose(pose(0.),True,vehicle_name=v)
        sleep(.12)
        offset=np.array(case['offsets'][0])
        gate=Gate(1,np.array([.95,0.,-3.])+offset,[1.,0.,0.,0.])
        with spawn_gate_sequence(client,[gate],width=width,height=case['height_m'],
                thickness=case['bar_m'],object_prefix='CollisionCalibration_') as frame:
            before=client.simGetCollisionInfo(vehicle_name=v)
            samples=[]
            for x in np.linspace(0.,1.6,41):
                client.simSetVehiclePose(pose(x),False,vehicle_name=v)
                sleep(.04)
                p=client.simGetVehiclePose(vehicle_name=v).position
                samples.append(dict(requested_x=float(x),position=[p.x_val,p.y_val,p.z_val]))
            client.simPause(True)
            last=client.simGetCollisionInfo(vehicle_name=v)
            sleep(.075)
            observed=contact_journal(log,start)
            named=[e for e in observed if e['object_name'] in frame.object_names and e['vehicle']==v]
            report=dict(label=label,samples=samples,contacts=named,
                        all_events=observed,gate=dict(center=gate.center.tolist(),bar_names=frame.object_names,net_opening_m=opening))
            report['before']=dict(has_collided=before.has_collided,time_stamp=before.time_stamp,object_name=before.object_name)
            report['after']=dict(has_collided=last.has_collided,time_stamp=last.time_stamp,object_name=last.object_name)
            reports.append(report)
    hits=reports[:2 if both_sides else 1]
    centers=reports[len(hits):]
    clear=[n['gate']['net_opening_m'] for n in centers if not n['before']['has_collided']
           and not n['contacts'] and not n['after']['has_collided'] and max(r['position'][0] for r in n['samples'])>.95]
    passed=bool(clear) and all(p['contacts'] and not p['before']['has_collided'] and
            p['after']['time_stamp'] in {ev['sim_ns'] for ev in p['contacts']} for p in hits)
    if both_sides:
        passed=passed and len(clear)==len(openings) and not (
            {q['object_name'] for q in hits[0]['contacts']} & {q['object_name'] for q in hits[1]['contacts']})
    write_json(out/TECHNICAL_LOG,dict(passed=passed,clear_openings_m=clear,cases=reports))
    client.simPause(False)
    return passed


def audit(folder):
    if not all((folder/name).exists() for name in ['tracks.json','gates.json','result.json']):
        return dict(contact=None, complete=False, error=read(folder/'failure.json') if (folder/'failure.json').exists() else 'missing results')
    tracks = read(folder/'tracks.json')
    raw = read(folder/'result.json')
    case = read(folder/'config.json')['case']
    origin = raw['server_origin_ns']
    names = {b['name'] for b in read(folder/'gates.json')}
    event_file=folder/'contact_events.json'
    observations=read(event_file) if event_file.exists() else None
    def in_flight(event):
        track=tracks.get(event['vehicle'],[])
        if not track:
            return False
        first=max((r['sim_ns'] for r in track if r['host_ns']<=origin),default=track[0]['sim_ns'])
        last=next((r['sim_ns'] for r in track if r['host_ns']>=origin+case['duration_ms']*1e6),track[-1]['sim_ns'])
        return first<=event['sim_ns']<=last
    events=[event for event in observations or [] if event['vehicle'] in VEHICLES and event['object_name'] in names]
    try:
        measured = score(folder)
    except (KeyError, ValueError, OSError, AssertionError) as error:
        return dict(contact=True if events else None, complete=False,events=events,error=repr(error),dpu_us=raw['dpu_us'])
    lanes = {v: measured['quality'][v]['gates'] for v in VEHICLES}
    by_vehicle = {v: lanes[v]['min_margin_m'] for v in VEHICLES}
    covered = all(tracks.get(v) and tracks[v][0]['host_ns'] <= origin and
                  tracks[v][-1]['host_ns'] >= origin+case['duration_ms']*1e6-100e6 and
                  max((b['host_ns']-a['host_ns'] for a,b in zip(tracks[v],tracks[v][1:])),default=1e9) <= 250e6
                  for v in VEHICLES)
    other = sorted({event['object_name'] for event in observations or [] if event['object_name'] not in names and in_flight(event)})
    complete = (covered and observations is not None and not events and not other
                and all(l['gates']==l['aperture_crossings'] for l in lanes.values()))
    bends = [b.get('equivalent_cm') for v in VEHICLES for b in measured['quality'][v]['bends']]
    times = [r['ready_ns']-r['release_ns'] for r in raw['requests'] if 'ready_ns' in r]
    target_gate=list(gates(case,VEHICLES.index(TARGET)))[GATE-1]
    lane=tracks.get(TARGET,[])
    cross=next((b['host_ns'] for a,b in zip(lane,lane[1:])
                if segment_gate_crossing(a['position'],b['position'],target_gate)),None)
    decimated=[]
    for i,v in enumerate(VEHICLES):
        sparse=track_metrics(tracks.get(v,[])[::2],case,i,None)['margin_by_gate_m']
        decimated.extend(abs(a-b)*100 for a,b in zip(lanes[v]['margin_by_gate_m'],sparse) if a is not None and b is not None)
    wind=read(folder/'wind.json') if (folder/'wind.json').exists() else {}
    wind_errors=[abs((r['returned_ns']-origin)/1e6-r['target_ms']) for r in wind.get('rpc',[]) if 'target_ms' in r]
    wind_valid=not wind.get('error') and len(wind_errors)==len(wind.get('schedule',[])) and max(wind_errors,default=999)<=30
    return dict(contact=True if events else False if covered and observations is not None else None, complete=complete, covered=covered,
                events=events, other_contacts=other, min_margin_m=min((x for x in by_vehicle.values() if x is not None),default=None),
                margin_by_vehicle_m=by_vehicle, lanes=lanes, bend_cm=mean(bends) if None not in bends else None,
                dpu_us=measured['dpu_us'], on_time=measured['on_time'], planned=measured['planned'],
                target_margin_m=lanes[TARGET]['margin_by_gate_m'][GATE-1],
                target_plane_observed_ms=(cross-origin)/1e6 if cross else None,
                decimation_delta_max_cm=max(decimated,default=None), wind_valid=wind_valid,
                input_ready_p99_ms=float(np.percentile(times,99)/1e6) if times else None,
                statuses=dict(Counter(r['status'] for r in raw['requests'])))


def run_set(out, args, client, plan, trials, log):
    for slot,spec in trials.items():
        folder=out/slot
        if folder.exists():
            continue
        arm=spec['arm']
        case=dict(plan['case'],initial_offsets=spec['initial'],physical_gate_audit=True)
        if 'opening' in spec:
            case['gate_widths']={TARGET:{str(GATE):spec['opening']+case['bar_m']}}
        print('RUN',slot,flush=True)
        start=log.stat().st_size
        try:
            fly(args,client,folder,case,plan['arms'][arm],plan['budget_us'],joint18=settings(plan,arm),
                mode='PIPE',wind=wind_steps(plan['wave'],spec['direction']))
        except Exception as error:
            folder.mkdir(exist_ok=True)
            write_json(folder/'failure.json',dict(error=repr(error)))
        write_json(folder/'contact_events.json',contact_journal(log,start))
        record=audit(folder)
        write_json(folder/'collision_audit.json',record)
        print(slot,{k:record.get(k) for k in ('contact','complete','dpu_us','error')},flush=True)


def choose_formal(out, plan):
    normal = {name:audit(out/name) for name in plan['normal']}
    development = {name:audit(out/name) for name in plan['development']}
    def rank(arm):
        runs=[r for name,r in normal.items() if name.endswith('_'+arm)]
        if any(r.get('dpu_us') is None or r['dpu_us']>plan['budget_us'] for r in runs):
            return (-1,0.,0.)
        return (sum(r['complete'] for r in runs), mean(r.get('min_margin_m') or -10. for r in runs),
                -mean(r.get('dpu_us',float('inf')) for r in runs))
    baseline=max(('F','A'),key=rank)
    profiles=development_profiles(plan,development)
    eligible=[width for width,trials in profiles.items()
              if any(r['contact'] is True for r in trials) and any(r['complete'] for r in trials)]
    freeze=dict(baseline=baseline,ranks={a:rank(a) for a in ('F','A')},opening=max(eligible,default=None),trials={})
    if eligible and rank(baseline)[0]>0:
        for block in range(1,13):
            for arm in ((baseline,'C') if block%4 in (1,2) else ('C',baseline)):
                freeze['trials'][f'formal_{block:02d}_{arm}']=dict(block=block,arm=arm,opening=freeze['opening'],
                    direction=1 if block%2 else -1,initial=plan['starts'][(block-1)//2])
        for block in (1,2):
            for arm in ((baseline,'C') if block==1 else ('C',baseline)):
                freeze['trials'][f'anchor_{block:02d}_{arm}']=dict(block=block,arm=arm,opening=freeze['opening'],
                    direction=0,initial=plan['starts'][block-1])
    return freeze


def development_profiles(plan, audits):
    widths={spec['opening'] for spec in plan['development'].values()}
    result={}
    for width in widths:
        trials=[audits[n] for n,s in plan['development'].items() if s['opening']==width]
        if len(trials)==2 and all(r.get('wind_valid') for r in trials):
            result[width]=trials
    return result


def refine(out, plan, checked, second=False):
    name=out/('development_refinement_2_freeze.json' if second else 'development_refinement_freeze.json')
    if name.exists():
        return read(name)
    before=development_profiles(plan,{n:audit(out/n) for n in plan['development']})
    clear=[w for w,t in before.items() if all(r['complete'] for r in t)]
    hit=[w for w,t in before.items() if all(r['contact'] is True for r in t)]
    more={}
    if clear and hit and min(clear)>max(hit)>=min(checked):
        lo,hi=max(hit),min(clear)
        for i,ratio in enumerate((1/3,2/3),1):
            width=round(lo+ratio*(hi-lo),3)
            for label,direction in (('pos',1),('neg',-1)):
                more[f'refine_{i+2*second}_{label}']=dict(arm='A',initial=[[0.,0.]]*3,direction=direction,opening=width)
    write_json(name,more)
    return more


def summarize(out):
    plan=read(out/'collision_freeze.json')
    formal_path=out/'formal_freeze_2.json' if (out/'formal_freeze_2.json').exists() else out/'formal_freeze.json'
    formal=read(formal_path) if formal_path.exists() else {}
    for name in ('development_refinement_freeze.json','development_refinement_2_freeze.json'):
        if (out/name).exists():
            plan['development'].update(read(out/name))
    trials={n:audit(out/n) for n in [*plan['normal'],*plan['development'],*formal.get('trials',{})] if (out/n).exists()}
    pairs={}
    discordant={}
    for block in range(1,13):
        a,c=(trials.get(f'formal_{block:02d}_{arm}') for arm in (formal.get('baseline'),'C'))
        if a and c:
            pairs[block]=[a['contact'],c['contact']]
            if None not in pairs[block] and a['contact']!=c['contact']:
                for arm, trial in zip((formal['baseline'],'C'),(a,c)):
                    name=f'formal_{block:02d}_{arm}'
                    folder=out/name
                    tracks=read(folder/'tracks.json')
                    raw=read(folder/'result.json')
                    event=min(trial['events'],key=lambda e:e['sim_ns']) if trial['events'] else None
                    vehicle=event['vehicle'] if event else TARGET
                    endpoint=trial['target_plane_observed_ms']
                    if event and tracks.get(vehicle):
                        end=min(tracks[vehicle],key=lambda t:abs(t['sim_ns']-event['sim_ns']))
                        endpoint=(end['host_ns']-raw['server_origin_ns'])/1e6
                    if endpoint is not None:
                        discordant[name]=dict(event=event, end_ms=endpoint, vehicle=vehicle,
                            timeline=[r for r in raw['requests'] if r['vehicle']==vehicle
                                      and endpoint-1000<=r['release_ms']<=endpoint+100],
                            aircraft=trial['margin_by_vehicle_m'])
    counts=Counter('unknown' if None in p else f'fixed_{int(p[0])}_C_{int(p[1])}' for p in pairs.values())
    valid=[int(c)-int(a) for a,c in pairs.values() if a is not None and c is not None]
    a,c=counts['fixed_1_C_0'],counts['fixed_0_C_1']
    clusters=[[int(pairs[i][1])-int(pairs[i][0]) for i in (j,j+1)] for j in range(1,12,2)
              if all(i in pairs and None not in pairs[i] for i in (j,j+1))]
    interval=None
    cluster_limit=None
    if len(clusters)>=2 and len(set(np.mean(clusters,axis=1)))>1:
        sampled=np.random.default_rng(1209).choice(np.mean(clusters,axis=1),(10000,len(clusters)))
        interval=np.percentile(sampled.mean(axis=1),[2.5,97.5]).tolist()
    if clusters and all(x==0 for cluster in clusters for x in cluster):
        # An exact two-sided conservative range under independent start blocks.
        upper=1-.025**(1/len(clusters))
        cluster_limit=[-upper,upper]
    unknown=[(a,c) for a,c in pairs.values() if None in (a,c)]
    limits=([(sum(valid)+sum((c if c is not None else 0)-(a if a is not None else 1) for a,c in unknown))/len(pairs),
             (sum(valid)+sum((c if c is not None else 1)-(a if a is not None else 0) for a,c in unknown))/len(pairs)]
            if pairs else None)
    write_json(out/'collision_summary.json',dict(trials=trials,pairs=pairs,fourfold=counts,
        risk_difference_C_minus_fixed=mean(valid) if valid else None, missing_risk_difference_range=limits,
        clustered_bootstrap_ci_95=interval, zero_discordance_cluster_bound_95=cluster_limit,
        complete_start_clusters=len(clusters),
        exact_mcnemar_descriptive=min(1.,2*sum(comb(a+c,i)/2**(a+c) for i in range(min(a,c)+1))) if valid else None,
        discordant=discordant))


def run(out,args,technical_only=False):
    import airsim
    args.joint18=True
    plan=read(out/'collision_freeze.json')
    assert digest(SOURCE/'route_gust_freeze.json')==plan['source_sha256']
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    if not client.ping():
        raise RuntimeError('isolated AirSim unavailable')
    log=out/'Blocks_joint18/Saved/Logs/Blocks.log'
    calibration=out/TECHNICAL_LOG
    if not calibration.exists():
        technical(client,out,plan['case'],log)
    calibration_result=read(calibration)
    qualified=calibration_result['passed']
    print('CONTACT CALIBRATION',qualified,flush=True)
    if technical_only:
        return
    run_set(out,args,client,plan,plan['normal'],log)
    if qualified:
        run_set(out,args,client,plan,{n:s for n,s in plan['development'].items()
                                   if s['opening'] in calibration_result['clear_openings_m']},log)
        target=out/'formal_freeze.json'
        first_refinement=out/'development_refinement_freeze.json'
        retry=target.exists() and not read(target)['trials'] and first_refinement.exists()
        if retry:
            target=out/'formal_freeze_2.json'
            plan['development'].update(read(first_refinement))
        if not target.exists():
            comparison=choose_formal(out,plan)
            if comparison['opening'] is None:
                extra=refine(out,plan,calibration_result['clear_openings_m'],second=retry)
                run_set(out,args,client,plan,extra,log)
                plan['development'].update(extra)
                comparison=choose_formal(out,plan)
            write_json(target,comparison)
        run_set(out,args,client,plan,read(target)['trials'],log)
    summarize(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','collision','technical','audit'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--binary')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    args=parser.parse_args()
    if args.action=='freeze':
        freeze(args.out)
    elif args.action=='audit':
        summarize(args.out)
    else:
        run(args.out,args,args.action=='technical')
