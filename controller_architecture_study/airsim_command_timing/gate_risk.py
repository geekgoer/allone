"""Fit and evaluate a signed gate-plane prediction using baseline-only flight logs."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import defaultdict
import csv
from math import ceil, sin, cos, atan2
from pathlib import Path

import numpy as np

from .fullroute_plan import reference, write_json
from .gust45 import logged_proposals
from .gust45_audit import same_adoption
from .model16_flights import bucket
from .run_fullroute import read

HORIZON = (.36, .72, 1.8)
METHODS = ('current', 'coast', 'fit')
PREVIOUS = Path('controller_architecture_study/results/central_45_route_gust_formal_20261214_001')


def gate_frame(case, plane, gate):
    layout = case['layouts'][plane]
    t = case['gate_times'][plane][gate-1]
    center = reference(layout, t)
    velocity = reference(layout, t, 1)
    yaw = atan2(velocity[1], velocity[0])
    normal = np.array([cos(yaw), sin(yaw), 0.])
    right = np.array([-sin(yaw), cos(yaw), 0.])
    v = case['vehicles'][plane]
    width = case.get('gate_widths', {}).get(v, {}).get(str(gate), case['width_m'])
    return center, normal, right, (width-case['bar_m'])/2, (case['height_m']-case['bar_m'])/2


def features(layout, frame, position, velocity, elapsed=0.):
    center, normal, right, half_width, half_height = frame
    p, v = np.asarray(position), np.asarray(velocity)
    forward = reference(layout, 0., 1)[0]
    progress = (p[0]-reference(layout, 0.)[0])/forward
    relative_p = p-reference(layout, progress)
    relative_v = v-reference(layout, progress, 1)*(v[0]/forward)
    vn = v @ normal
    # Time to the plane uses current normal speed. Lateral prediction below
    # models motion relative to the route at that same forward progress.
    tau = float((center-p) @ normal / vn) if vn > 1. else -1.
    return dict(tau_s=tau, lead_s=tau-elapsed, ey_m=float(relative_p @ right),
                ez_m=float(-relative_p[2]), vy_mps=float(relative_v @ right),
                vz_mps=float(-relative_v[2]), half_width_m=half_width, half_height_m=half_height)


def truth(track, origin, frame):
    center, normal, right, _, _ = frame
    eligible = [r for r in track if r['host_ns'] >= origin]
    pts = np.asarray([r['position'] for r in eligible])
    if len(pts) < 2:
        return None
    d = (pts-center) @ normal
    ix = np.flatnonzero((d[:-1] <= 0) & (d[1:] > 0))
    if not len(ix):
        return None
    i = ix[0]
    frac = -d[i]/(d[i+1]-d[i])
    if eligible[i+1]['host_ns']-eligible[i]['host_ns'] > 50_000_000:
        return None
    p = pts[i]+frac*(pts[i+1]-pts[i])-center
    t = eligible[i]['host_ns']+frac*(eligible[i+1]['host_ns']-eligible[i]['host_ns'])
    return float(p @ right), float(-p[2]), float((t-origin)/1e9)


def collect(folder, split):
    if not (folder/'result.json').is_file():
        return []
    case = read(folder/'config.json')['case']
    result = read(folder/'result.json')
    if not result['clock_consistent']:
        return []
    origin = result['server_origin_ns']
    jobs = {r['tag']:r for r in result['requests']}
    adoption = {v:{x['id']:x for x in a['events']} for v,a in read(folder/'adoption_audit.json').items()}
    freezes = {bucket(j['release_ms']):j['rate_group']['frozen_ns']
               for j in jobs.values() if 'rate_group' in j}
    tracks = read(folder/'tracks.json')
    frames, targets = {}, {}
    for i,v in enumerate(case['vehicles']):
        for g in range(2,4):
            frames[i,g] = gate_frame(case, i, g)
            targets[i,g] = truth(tracks[v], origin, frames[i,g])
    body = case['body_plus_margin_m']
    rows = []
    for job,state in logged_proposals(folder):
        v, k, g = job['vehicle'], job['worker'], job['rate_gate']
        anchor = jobs[state['anchor']]
        ev = adoption[v].get(anchor['tag'])
        if (targets[k,g] is None or state['state_tag'] != anchor['tag'] or anchor['vehicle'] != v
                or not same_adoption(anchor, ev, origin)
                or not state['adopted_ns'] <= state['sample_ns']):
            continue
        decide = freezes[bucket(job['release_ms'])]
        feature = features(case['layouts'][k], frames[k,g], state['position'], state['velocity'],
                           (decide-state['sample_ns'])/1e9)
        if not (0 < feature['lead_s'] and 0 < feature['tau_s'] <= HORIZON[-1]):
            continue
        yy, zz, t = targets[k,g]
        rows.append(dict(run=folder.name, split=split, shape=case['shape'], vehicle=v, gate=g,
                         tag=job['tag'], model=16, state_tag=anchor['tag'], sample_ns=state['sample_ns'],
                         sample_latest_ns=state['sample_latest_ns'], visible_ns=state['visible_ns'],
                         decision_ns=decide, release_ms=job['release_ms'],
                         last_sent_ns=anchor['command_send_ns'], last_dpu_start_ns=anchor['dpu_start_ns'],
                         last_dpu_done_ns=anchor['dpu_done_ns'], last_received_ns=ev['received_ns']-origin,
                         last_adopted_ns=ev['adopted_ns']-origin, last_receipt_ns=anchor['receipt_ns'],
                         last_command=anchor['command_rates_throttle'], preceding_quat=anchor['quaternion'],
                         body_m=body, **feature, actual_y_m=yy, actual_z_m=zz, actual_cross_s=t,
                         actual_contact=False))
    # The archived run already records engine contacts separately from plane geometry.
    contact = read(folder/'contact.json')['events']
    names = str(contact)
    for row in rows:
        row['actual_contact'] = any(f"FullRoute_{row['vehicle']}_{row['gate']}_{side}" in names
                                    for side in ('left','right','top','bottom'))
    return rows


def band(t, horizons=HORIZON):
    return next(i for i,h in enumerate(horizons) if t <= h)


def design(rows, axis):
    return np.array([[r['e'+axis+'_m'], r['tau_s']*r['v'+axis+'_mps'],1.] for r in rows])


def fit(rows, horizons=HORIZON):
    result = {}
    for idx in range(len(horizons)):
        candidates = [r for r in rows if band(r['tau_s'], horizons) == idx]
        if len(candidates) < 30 or len({r['run'] for r in candidates}) < 2:
            candidates = rows
        result[str(idx)] = {
            axis:[float(x) for x in np.linalg.lstsq(design(candidates,axis),
                  [r[f'actual_{axis}_m'] for r in candidates],rcond=None)[0]] for axis in 'yz'
        }
    return result


def offset(r, method, coefficients, horizons=HORIZON):
    if method == 'current':
        return r['ey_m'],r['ez_m']
    if method == 'coast':
        return tuple(r[f'e{a}_m']+r['tau_s']*r[f'v{a}_mps'] for a in 'yz')
    w = coefficients[str(band(r['tau_s'],horizons))]
    return tuple(w[a][0]*r[f'e{a}_m']+w[a][1]*r['tau_s']*r[f'v{a}_mps']+w[a][2] for a in 'yz')


def clearance(r, y, z):
    edges = np.array([r['half_width_m']+y, r['half_width_m']-y,
                      r['half_height_m']-z, r['half_height_m']+z])
    return float(edges.min()-r['body_m']),int(np.argmin(edges))


def samples(rows, horizons):
    unique = {}
    for r in sorted(rows,key=lambda x:x['decision_ns']):
        unique.setdefault((r['run'],r['vehicle'],r['gate'],band(r['tau_s'],horizons)),r)
    return list(unique.values())


def metrics(rows, method, coefficients, horizons, error_pad=0.):
    values=defaultdict(list)
    pair_errors=[]
    for r in samples(rows,horizons):
        b = band(r['tau_s'],horizons)
        y,z=offset(r,method,coefficients,horizons)
        m,side=clearance(r,y,z)
        actual,actual_side=clearance(r,r['actual_y_m'],r['actual_z_m'])
        values[r['run'],b].append((m,actual,r['lead_s']))
        pair_errors.append((abs(y-r['actual_y_m']),abs(z-r['actual_z_m']),side==actual_side,
                            abs((r['sample_ns']/1e9+r['tau_s'])-r['actual_cross_s']),m-actual))
    if not pair_errors:
        return {}
    x=np.asarray(pair_errors)
    alarms={}
    for frac in (.05,.10):
        hits,total=0,0
        lead=[]
        for entries in values.values():
            k=ceil(len(entries)*frac)
            worst=sorted(range(len(entries)),key=lambda i:entries[i][1])[:k]
            flagged=sorted(range(len(entries)),key=lambda i:entries[i][0])[:k]
            found=set(worst)&set(flagged)
            total+=k
            hits+=len(found)
            lead.extend(entries[i][2] for i in found)
        alarms[str(frac)]=dict(hits=hits,total=total,recall=hits/total,
                               warning_median_s=float(np.median(lead)) if lead else None)
    return dict(n=len(x),runs=len({r['run'] for r in rows}),median_y_cm=100*float(np.median(x[:,0])),
                p90_y_cm=100*float(np.quantile(x[:,0],.90)),median_z_cm=100*float(np.median(x[:,1])),
                p90_z_cm=100*float(np.quantile(x[:,1],.90)),side=float(x[:,2].mean()),
                median_eta_ms=1000*float(np.median(x[:,3])),p90_eta_ms=1000*float(np.quantile(x[:,3],.9)),
                coverage=float(np.mean(x[:,4]<=error_pad)),alarms=alarms)


def run(out, prior=PREVIOUS):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for p in sorted(prior.glob('*_B')):
        if p.name.startswith('dev_') and '_calm_' in p.name:
            split='select' if p.name.startswith('dev_4_') else 'fit'
        elif p.name.startswith('formal_'):
            split='historical_holdout'
        else:
            continue
        rows.extend(collect(p,split))
    if not rows:
        raise ValueError('No verifiable baseline observations')
    fit_rows=[r for r in rows if r['split']=='fit']
    choose=[r for r in rows if r['split']=='select']
    horizons=HORIZON
    coeff=fit(fit_rows,horizons)
    selection={m:metrics(choose,m,coeff,horizons) for m in METHODS}
    selected=max(METHODS,key=lambda m:(selection[m]['alarms']['0.05']['recall'],
                                     -selection[m]['median_y_cm'],-METHODS.index(m)))
    calibration=[]
    for run_id in sorted({r['run'] for r in fit_rows}):
        tr=[r for r in fit_rows if r['run']!=run_id]
        va=samples([r for r in fit_rows if r['run']==run_id],horizons)
        weights=fit(tr,horizons)
        error=[clearance(r,*offset(r,selected,weights,horizons))[0]-
               clearance(r,r['actual_y_m'],r['actual_z_m'])[0] for r in va]
        calibration.append(dict(run=run_id,n=len(error),optimism_p95_m=float(np.quantile(error,.95))))
    pad=max(0.,*(r['optimism_p95_m'] for r in calibration))
    fixed=samples(fit_rows,horizons)
    margins=[clearance(r,*offset(r,selected,coeff,horizons))[0]-pad for r in fixed]
    stats={split:{m:metrics([r for r in rows if r['split']==split],m,coeff,horizons,
                             pad if m==selected else 0.) for m in METHODS}
           for split in ('fit','select','historical_holdout')}
    for r in rows:
        for m in METHODS:
            y,z=offset(r,m,coeff,horizons)
            r.update({f'{m}_y_m':y,f'{m}_z_m':z,f'{m}_net_m':clearance(r,y,z)[0]})
    with (out/'risk_rows.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/'risk_fit.json',dict(selected=selected,from_baseline='B',horizons=horizons,
               coefficients=coeff,pad_m=pad,calibration=calibration,metrics=stats,
               warning_quantiles_m={str(q):float(np.quantile(margins,q)) for q in (.05,.10)},
               rows=len(rows),contact_labels=sum(r['actual_contact'] for r in rows)))


def grouped_validation(out):
    with (out/'risk_rows.csv').open(encoding='utf-8') as stream:
        raw=list(csv.DictReader(stream))
    keys=('ey_m','ez_m','vy_mps','vz_mps','tau_s','lead_s','half_width_m','half_height_m',
          'body_m','actual_y_m','actual_z_m','actual_cross_s','sample_ns','decision_ns')
    rows=[r|{k:float(r[k]) for k in keys} for r in raw]
    dev=[r for r in rows if r['split'] in ('fit','select')]
    historical=[r for r in rows if r['split']=='historical_holdout']
    result={}
    for family in sorted({r['shape'] for r in dev}):
        matched=[r for r in dev if r['shape']==family]
        other=[r for r in dev if r['shape']!=family]
        weights=fit(other)
        result[family]=dict(fitting_runs=sorted({r['run'] for r in other}),
            selection_runs=sorted({r['run'] for r in matched}),
            metrics={m:metrics(matched,m,weights,HORIZON) for m in METHODS})
    suffix=fit(dev)
    result['all_dev_to_historical']={m:metrics(historical,m,suffix,HORIZON) for m in METHODS}
    candidates=[r for r in historical if .03<r['ey_m']<.08 and r['vy_mps']*r['ey_m']!=0]
    best=None
    for a in (r for r in candidates if r['vy_mps']<-.02):
        for b in (r for r in candidates if r['vy_mps']>.02 and r['run']==a['run'] and r['gate']==a['gate']):
            score=abs(a['ey_m']-b['ey_m'])+0.05*abs(a['tau_s']-b['tau_s'])
            if best is None or score<best[0]:
                best=score,a,b
    result['outward_and_returning']=[] if best is None else [
        {k:r[k] for k in ('run','vehicle','gate','tag','tau_s','ey_m','vy_mps','actual_y_m')} for r in best[1:]]
    write_json(out/'risk_grouped_validation.json',result)


def near_gate_validation(out, prior):
    rows=[]
    for p in sorted(prior.glob('*_B')):
        if not (p/'result.json').exists() or not ('_calm_' in p.name or p.name.startswith('formal_')):
            continue
        config=read(p/'config.json'); case=config['case']
        raw=read(p/'result.json')
        if not raw['clock_consistent']:
            continue
        origin=raw['server_origin_ns']
        skew=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
        events=read(p/'adoption_audit.json')
        tracks=read(p/'tracks.json')
        by_plane=defaultdict(list)
        releases=defaultdict(list)
        for j in config['jobs']:
            if not j.get('optional'):
                releases[j['vehicle']].append(j['release_ms'])
        for j in raw['requests']:
            if 'visible_ns' in j and j.get('sample_adopted_id'):
                by_plane[j['worker']].append(j)
        for i,v in enumerate(case['vehicles']):
            ev={e['id']:e for e in events[v]['events'] if e['accepted'] and e['adopted_ns']}
            layout=case['layouts'][i]
            for g in (2,3):
                frame=gate_frame(case,i,g)
                actual=truth(tracks[v],origin,frame)
                if actual is None:continue
                yy,zz,t=actual
                nominal=case['gate_times'][i][g-1]
                for j in by_plane[i]:
                    high=j['sample_server_ns']-origin
                    visible=j['visible_ns']
                    if not nominal-2.1<=high/1e9<nominal+.25:
                        continue
                    anchor=ev.get(j['sample_adopted_id'])
                    if not anchor or anchor['adopted_ns']>j['sample_server_ns'] or high>visible or visible-high+skew>36e6:
                        continue
                    feat=features(layout,frame,j['position'],j['velocity'],(visible-high+skew)/1e9)
                    if not (0.<feat['lead_s'] and feat['tau_s']<=HORIZON[-1]):
                        continue
                    future=releases[v]
                    begin=bisect_left(future,visible/1e6+55.)
                    # Count only releases that still have an open 55 ms freeze
                    # window and whose release deadline is before the estimated gate.
                    end=bisect_left(future,(high-skew)/1e6+feat['tau_s']*1e3-55.)
                    rows.append(dict(run=p.name,split='dev' if p.name.startswith('dev') else 'historical',
                        shape=case['shape'],vehicle=v,gate=g,tag=j['tag'],state_tag=anchor['id'],
                        sample_ns=high-skew,sample_latest_ns=high,decision_ns=visible,body_m=case['body_plus_margin_m'],
                        editable_releases_before_predicted_gate=max(0,end-begin),
                        actual_y_m=yy,actual_z_m=zz,actual_cross_s=t,**feat))
    first=samples(rows,HORIZON)
    training=[r for r in first if r['split']=='dev']
    frozen=fit(training)
    validation=[r for r in first if r['split']=='historical']
    summary={str(h):{m:metrics([r for r in validation if band(r['tau_s'])==i],m,frozen,HORIZON)
                     for m in METHODS} for i,h in enumerate(HORIZON)}
    editable={}
    for i,h in enumerate(HORIZON):
        mine=[r['editable_releases_before_predicted_gate'] for r in validation if band(r['tau_s'])==i]
        editable[str(h)]=dict(n=len(mine),one=sum(x>=1 for x in mine),two=sum(x>=2 for x in mine))
    write_json(out/'risk_near_gate_validation.json',dict(status='archived closer states, C3 unchanged',
        observed_input_states=len(rows),scored=len(first),training=len(training),validation=len(validation),
        by_horizon=summary,editable_sequence=editable))
    with (out/'risk_near_gate_rows.csv').open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(first[0]))
        w.writeheader()
        w.writerows(first)


if __name__ == '__main__':
    parser=ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--prior',type=Path,default=PREVIOUS)
    parser.add_argument('--grouped',action='store_true')
    parser.add_argument('--near',action='store_true')
    argv=parser.parse_args()
    if argv.near:
        near_gate_validation(argv.output,argv.prior)
    elif argv.grouped:
        grouped_validation(argv.output)
    else:
        run(argv.output,argv.prior)
