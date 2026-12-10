"""Freeze mirrored 5 m/s layouts before the fixed-table development flights."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from .fullroute_plan import VEHICLES, gates, reference, write_json
from .gate_duration_teacher import native_window, raw
from .joint18_catalog import BUNDLE, RESULTS
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_study import FORMAL, table
from .speed_contact_plan import GEOMETRY, make_case, min_bar_gap
from .turn_score import spatial_score
from ..fast_convex_preprocess import encode


SPEED=5.
BUDGET=67500
PREVIOUS=RESULTS/'central_speed_contact_20261210_001'
LEVELS=(2.,3.,4.,5.)
FIXED={
    '5_85': ((85,5),)*3,
    '9_195': ((195,9),)*3,
    'mixed_195': ((195,9),(195,12),(195,12)),
    '9_180': ((180,9),)*3,
}


def build(shape,level,direction,old):
    original=GEOMETRY[shape]
    slopes=np.array([s[2] for s in original])
    peaks=1.5*SPEED**2*abs(np.diff(np.r_[0.,slopes]))/[s[1] for s in original]
    factor=float(max(peaks))/level
    resized=[(a+(1-factor)*length/2,length*factor,direction*m) for a,length,m in original]
    case=make_case(shape,SPEED,old,resized)
    case.update(severity=level,direction=direction,shape=shape)
    return case


def validate(case,norm,level):
    info=[]; sampled=[]
    for i,layout in enumerate(case['layouts']):
        times=np.unique(np.r_[np.linspace(0.,21.6,2161),[p['start_time'] for p in layout['segments']],
                             [p['start_time']+p['duration']/2 for p in layout['segments']]])
        for p in layout['segments'][1:]:
            for degree in range(3):
                np.testing.assert_allclose(reference(layout,p['start_time']-1.e-9,degree),
                                           reference(layout,p['start_time'],degree),atol=2.e-7)
        win=native_window(layout)
        position,velocity,acceleration,_=win._evaluate(times)
        speed=np.linalg.norm(velocity,axis=1)
        peak=float(max(abs(acceleration[:,1])))
        assert abs(peak-level)<.02 and np.allclose(velocity[:,0],SPEED)
        specific=np.linalg.norm(acceleration-[0.,0.,9.80665],axis=1)
        tilt=np.arctan2(acceleration[:,1],9.80665)
        roll_rate=0.
        for p in layout['segments']:
            c=p['coefficients'][1]
            for endpoint in (0.,p['duration']):
                jerk=6*c[3]+24*c[4]*endpoint+60*c[5]*endpoint**2
                roll_rate=max(roll_rate,abs(jerk)/9.80665)
        polygon=9.80665*np.tan(np.deg2rad(35.))*np.cos(np.pi/8)
        assert peak<=6. and peak<polygon and min(specific)>2. and max(specific)<20.
        assert layout['duration']>=case['duration_ms']/1000+2.
        values=[]
        for t in np.linspace(0,case['duration_ms']/1000,161):
            ref=win.window(t,include_body_rates=False)
            assert len(ref)==21
            f=encode(raw(dict(position=ref[0].position,velocity=ref[0].velocity,quaternion=ref[0].orientation)),ref)
            values.append((f.astype(np.float32)-norm[0])/norm[1]*16)
        values=np.array(values)
        assert np.all(values<128.) and np.all(values>-129.)
        spans=case['score_spans_m'][i]
        clean=[]
        for error in (0.,.02):
            trajectory=[dict(host_ns=j*1_000_000,position=(p+[0,error,0]).tolist()) for j,p in enumerate(position)]
            clean.extend(spatial_score(trajectory,0,layout,start,end)['equivalent_cm'] for start,end in spans)
        np.testing.assert_allclose(clean,[0.,0.,2.,2.],atol=.005)
        gate_list=list(gates(case,i))
        yaw=[float(2*np.arctan2(g.orientation[3],g.orientation[0])) for g in gate_list]
        info.append(dict(aircraft=VEHICLES[i],peak_mps2=peak,peak_speed_mps=float(max(speed)),
            peak_tilt_deg=float(np.rad2deg(max(abs(tilt)))),thrust_range_mps2=[float(min(specific)),float(max(specific))],
            peak_roll_rate_bound_radps=roll_rate,roll_rate_exceeds_native_limit=roll_rate>3.,
            packed_min=float(np.min(values)),packed_max=float(np.max(values)),
            spans_m=spans,gate_x_m=[g.center[0] for g in gate_list],gate_yaw_rad=yaw,
            gate_distances_m=[float(np.linalg.norm(b.center-a.center)) for a,b in zip(gate_list,gate_list[1:])],
            bars=[min_bar_gap(case,i,g) for g in gate_list],checks_cm=clean))
        x=np.linspace(0.,108.,2161)
        sampled.append(win._evaluate(x/SPEED)[0]+case['offsets'][i])
    # Bound separation at the same along-course x. Gate-near separation below
    # uses each peer's curve, including a ±2 m window in world x.
    lanes=min(float(min(abs(b[:,1]-a[:,1]))) for a,b in zip(sampled,sampled[1:]))
    peers=[]
    for i in range(3):
        for g in gates(case,i):
            center=g.center+case['offsets'][i]
            for j in range(3):
                if i==j:continue
                near=sampled[j][abs(sampled[j][:,0]-center[0])<=2.]
                peers.append(float(min(np.linalg.norm(near-center,axis=1))))
    assert lanes>3. and min(peers)>3.
    return dict(aircraft=info,min_peer_y_m=lanes,min_peer_gate_center_m=min(peers))


def condition(shape,level,direction,width='normal'):
    return f'{width}_{shape}_{level:g}_{"orig" if direction==1 else "mirror"}'


def freeze(out):
    path=out/'design_freeze.json'
    if path.exists():raise FileExistsError(path)
    source=FORMAL/'joint_policy_freeze.json'; old=read(source)
    prior=PREVIOUS/'design_freeze.json'; baseline=read(prior)
    n=BUNDLE/'normalization.json'; norm=[np.asarray(read(n)[k],dtype=np.float32) for k in ('x_mean','x_std')]
    routes={}; checks={}; dev={}
    seed=baseline['initial_offsets'][0]
    for level in LEVELS:
        for shape in ('single','reverse'):
            for direction in (1,-1):
                case=build(shape,level,direction,old)
                key=condition(shape,level,direction)
                audit=validate(case,norm,level)
                for width in ('normal','narrow') if level>=4 else ('normal',):
                    key=condition(shape,level,direction,width)
                    case=deepcopy(case); case['width_class']=width
                    if width=='narrow':
                        case['gate_widths']={v:{'3':1.55} for v in VEHICLES}
                    entry=deepcopy(audit)
                    if width=='narrow':
                        for i,r in enumerate(entry['aircraft']):
                            r['bars'][2]=min_bar_gap(case,i,list(gates(case,i))[2])
                    routes[key]=case;checks[key]=entry
    for direction in (1,-1):
        case=build('development',4.5,direction,old)
        key=condition('development',4.5,direction)
        dev[key]=case;checks[key]=validate(case,norm,4.5)
    for level in LEVELS:
        for shape in ('single','reverse'):
            a,b=[routes[condition(shape,level,d)] for d in (1,-1)]
            for l,m in zip(a['layouts'],b['layouts']):
                ra,rb=[native_window(w)._evaluate(np.linspace(0.,21.6,401)) for w in (l,m)]
                for x,y in zip(ra[:3],rb[:3]):np.testing.assert_allclose(x*[1,-1,1],y,atol=1.e-10)
    # A/C are adjacent, with two A-first pairs in every width/level cell.
    forms=[('single',1),('reverse',-1),('single',-1),('reverse',1)]
    order=[(2.,'normal'),(4.,'narrow'),(5.,'normal'),(3.,'normal'),(5.,'narrow'),(4.,'normal')]
    pairs=[]
    for i,(shape,direction) in enumerate(forms):
        cells=order[i:]+order[:i]
        for level,width in cells:
            key=condition(shape,level,direction,width)
            arms='AC' if (i+order.index((level,width)))%2==0 else 'CA'
            pairs.append(dict(pair=len(pairs)+1,route=key,level=level,shape=shape,dir=direction,width=width,
                              speed='5.0',arms=arms,initial_offsets=[[direction*y,direction*v] for y,v in seed]))
    assert len({r['route'] for r in pairs})==len(pairs)==24
    costs=old['costs']
    fixed={}
    arbitrary=next(iter(dev.values()))
    for name,cfg in FIXED.items():
        rows=table(arbitrary,cfg)
        price=sum(costs[str(r['model'])]['api_us'] for r in rows)
        local=sum(costs[str(m)]['service_us']+80 for _,m in cfg)
        fixed[name]=dict(config=cfg,reserve_us=price,local_55ms_us=local,
                         qualified=price<=BUDGET and local<=6000 and max(p for p,m in cfg)+55<=250)
    out.mkdir(parents=True,exist_ok=True)
    write_json(path,dict(routes=routes,development=dev,checks=checks,pairs=pairs,initial=seed,fixed=fixed,
                         costs=costs,phase_mse=old['phase_mse'],price_per_100us=old['price_per_100us'],
                         inputs={f.as_posix():digest(f) for f in (source,prior,n)}))
    print(f'Frozen {len(pairs)} pairs and {sum(x["qualified"] for x in fixed.values())} fixed-table candidates',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    freeze(p.parse_args().out)
