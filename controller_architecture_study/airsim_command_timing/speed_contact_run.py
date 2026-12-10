"""Run the frozen three-aircraft speed/contact trial on the existing DPU pipeline."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from .collision_study import TECHNICAL_LOG, contact_journal, technical
from .fullroute_plan import VEHICLES, reference, write_json
from .gate_duration_teacher import native_window, raw
from .run_fullroute import fly, read
from .run_single_period_contrast import digest
from .speed_ac_study import flight_score, table
from .speed_contact_plan import RATES, gust
from ..fast_convex_preprocess import encode


def wind_check(folder, spec):
    if not spec['direction']:
        return dict(valid=True,trigger=None)
    f=folder/'wind.json'
    if not f.exists():return dict(valid=False,trigger=None,reason='missing wind trace')
    data=read(f); rows=data['rpc']
    trigger=next((r for r in rows if r.get('trigger')),None)
    calls=[r for r in rows if 'target_ms' in r]
    out=dict(valid=False,trigger=trigger)
    if trigger:
        delays=[(r['returned_ns']-trigger['host_ns'])/1e6-r['target_ms'] for r in calls]
        out.update(max_lateness_ms=max(map(abs,delays),default=None),
                   overshoot_m=trigger['x_m']-spec['trigger_x_m'],
                   cleared=bool(rows and rows[-1].get('cleanup') and rows[-1]['wind']==[0.,0.,0.]))
        out['valid']=(not data['error'] and len(calls)==len(spec['schedule']) and max(map(abs,delays),default=999)<=30
                      and 0<=out['overshoot_m']<=.25 and out['cleared'])
    return out


def check_packets(folder, all_samples=False):
    cfg=read(folder/'config.json'); r=read(folder/'result.json'); case=cfg['case']; origin=r['server_origin_ns']
    rows=[]
    for i,v in enumerate(VEHICLES):
        layout=case['layouts'][i]; native=native_window(layout)
        lane=[j for j in r['requests'] if j['vehicle']==v and 'raw237' in j]
        if not lane:continue
        timings=[0.,*[sum(z)/2 for z in case['bends'][i]],case['route_finish_ms']/1000-.25]
        requested=lane if all_samples else [min(lane,key=lambda z:abs(z['release_ms']/1000-t)) for t in timings]
        for j in requested:
            ts=(j['sample_server_ns']-origin)/1e9
            refs=native.window(ts,include_body_rates=False)
            pack=encode(raw(j),refs)
            x=j.get('route_progress')
            rows.append(dict(vehicle=v,tag=j['tag'],time_s=ts,packet_max_abs=float(max(abs(pack-j['raw237']))),
                max_reference_disagreement=max(float(np.max(abs(reference(layout,x['s'],k)-x[field])))
                                               for k,field in enumerate(('position','velocity','acceleration'))) if x else None,
                ref_quaternion=refs[0].orientation.tolist(),ref_specific_thrust_mps2=float(np.linalg.norm(
                    np.array([0.,0.,9.80665])-refs[0].acceleration))))
    return rows


def study(out,args):
    import airsim

    freeze=out/'design_freeze.json'; design=read(freeze)
    assert all(digest(Path(p))==h for p,h in design['inputs'].items())
    args.joint18=True; args.jump_options=('-b','192.168.125.1')
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    if not client.ping():raise RuntimeError('private Blocks instance unavailable')
    log=out/'engine_contact.log'
    calibration=out/'contact_calibration'
    if not args.bend_severity and not (calibration/TECHNICAL_LOG).exists():
        calibration.mkdir(exist_ok=True)
        offset=log.stat().st_size
        good=technical(client,calibration,design['routes']['development']['5.0']['case'],log)
        with log.open('rb') as source:
            source.seek(offset); (calibration/'calibration.log').write_bytes(source.read())
        if not good:raise RuntimeError('positive/negative contact calibration failed')
    if not args.bend_severity and not read(calibration/TECHNICAL_LOG)['passed']:
        raise RuntimeError('contact calibration failed')

    def execute(name,case,arm,setup,wind,jobs,budget):
        original=out/name; path=original
        if original.is_dir():
            if (original/'result.json').is_file():
                return flight_score(original,case,design['costs'])
            if not (original/'failure.json').exists():
                write_json(original/'failure.json',dict(error='launcher interrupted before producing result.json'))
            # Do not replace an original, even when it never reached takeoff.
            if not args.retry_technical or (original/'contact.json').exists() and any(
                    r['object_name'].startswith('FullRoute_') for r in read(original/'contact.json')['events']):
                return flight_score(original,case,design['costs'])
            parent=out/'retries'; parent.mkdir(exist_ok=True)
            for i in range(1,1000):
                path=parent/f'{name}_{i:02d}'
                if not path.exists():break
                if (path/'result.json').exists():return flight_score(path,case,design['costs'])
        cfg=dict(costs=design['costs'],ready_policy='edf' if arm=='A' else 'joint18_v1')
        if arm=='C':cfg.update(phase_mse=design['phase_mse'],bends=case['bends'],
                               price_per_100us=design['price_per_100us'],joint_dispatch='sigma')
        offset=log.stat().st_size
        if path!=original: print('RECOVERY',name,path.name,flush=True)
        try:
            fly(args,client,path,dict(case,initial_offsets=setup),jobs,budget,joint18=cfg,mode='PIPE',
                wind=wind if wind['direction'] else None)
        except Exception as error:
            path.mkdir(exist_ok=True);write_json(path/'failure.json',dict(error=repr(error)))
        finally:
            write_json(path/'contact.json',dict(events=contact_journal(log,offset)))
            with log.open('rb') as source:
                source.seek(offset); (path/'contact.log').write_bytes(source.read())
        result=flight_score(path,case,design['costs'])
        result.update(wind=wind_check(path,wind),slot=name)
        write_json(path/'measurement.json',result)
        print(name,{k:result.get(k) for k in ('finished','timing','contact','min_cm','bend_cm','dpu_us','error','wind')},flush=True)
        if 'error' in result and result['error']:
            message=(path/'board.log').read_text(encoding='utf-8',errors='replace') if (path/'board.log').exists() else ''
            if any(x in message for x in ('No route to host','Connection timed out','Connection refused','Connection reset')):
                raise ConnectionError(f'Board unavailable at {path}')
        return result

    if args.bend_severity:
        from .bend_severity_run import run
        run(out,design,client,log,execute,args.binary)
        return

    target=out/'formal_freeze.json'
    if target.exists():
        formal=read(target)
        if formal['design_sha256']!=digest(freeze) or formal['selection_sha256']!=digest(out/'static_selection.json'):
            raise ValueError('frozen formal calendars changed')
        for row in formal['trials']:
            case=design['routes'][row['route']][row['speed']]['case']
            execute(row['id'],case,row['arm'],row['initial_offsets'],row['wind'],row['jobs'],row['budget_us'])
        return

    chosen={}; integration={}
    for s in map(str,RATES):
        p=design['routes']['development'][s]; case=p['case']; budget=p['budget_us']
        w=gust(case,1); v=s.replace('.','p')
        pre=execute(f'pre_{v}_C',case,'C',design['initial_offsets'][0],w,p['C'],budget)
        path=out/f'pre_{v}_C'
        if not (path/'result.json').is_file():
            completed=sorted((out/'retries').glob(f'pre_{v}_C_*/result.json'))
            if completed:path=completed[0].parent
        checks=check_packets(path) if (path/'result.json').is_file() else []
        integration[s]=dict(packets=checks,wind=wind_check(path,w),pre=pre)
        write_json(out/'preflight.json',integration)
        if (not integration[s]['wind']['valid'] or len(checks)<9 or max(x['packet_max_abs'] for x in checks)>2.e-5
                or not pre.get('clock_consistent') or not pre.get('forward_speed_mps') or
                any(abs(x-float(s))>.55 for x in pre['forward_speed_mps'].values())):
            raise RuntimeError(f'{s} m/s reference, wind, clock or RAW237 qualification failed; see preflight.json')
        trials={}
        tables=design['fixed'][s]['tables']
        for b,start in enumerate(design['initial_offsets'],1):
            names=list(tables if b==1 else reversed(tables))
            for n in names:
                obs=execute(f'dev_{v}_{b}_{n}',case,'A',start,gust(case,0),tables[n]['jobs'],budget)
                trials.setdefault(n,[]).append(obs)
        def rank(k):
            a=trials[k]; clean=[r for r in a if r['finished'] and r.get('dpu_us',1e9)<=budget]
            planned=sum(r.get('planned',1) for r in a)
            return (-len(clean),-sum(r.get('on_time',0) for r in a)/max(1,planned),
                    -mean([r['min_cm'] for r in clean] or [-1.e6]),
                    mean([r['bend_cm'] for r in clean if r['bend_cm'] is not None] or [1.e6]),k)
        ranked=sorted(trials,key=rank)
        chosen[s]=dict(selected=ranked[0],configuration=tables[ranked[0]]['config'],
                       candidates=trials,ranking=ranked,keys={k:rank(k) for k in ranked})
    write_json(out/'static_selection.json',chosen)

    trials=[]
    for pair in design['pairs']:
        s=pair['speed']; profile=design['routes'][pair['route']][s]; case=profile['case']
        for arm in pair['arms']:
            jobs=table(case,chosen[s]['configuration']) if arm=='A' else profile['C']
            assert sum(design['costs'][str(r['model'])]['api_us'] for r in jobs if not r.get('optional'))<=profile['budget_us']
            trials.append(dict(pair,arm=arm,id=f"formal_{pair['pair']:02d}_{arm}",jobs=jobs,budget_us=profile['budget_us']))
    write_json(target,dict(trials=trials,design_sha256=digest(freeze),selection_sha256=digest(out/'static_selection.json')))
    for row in trials:
        case=design['routes'][row['route']][row['speed']]['case']
        execute(row['id'],case,row['arm'],row['initial_offsets'],row['wind'],row['jobs'],row['budget_us'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run']);p.add_argument('out',type=Path)
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--port',type=int,default=41593);p.add_argument('--binary',required=True)
    p.add_argument('--jump',default='vitis-vm');p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    p.add_argument('--retry-technical',action='store_true')
    p.add_argument('--bend-severity',action='store_true')
    a=p.parse_args()
    study(a.out,a)
