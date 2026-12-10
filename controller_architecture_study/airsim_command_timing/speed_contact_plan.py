"""Freeze aerodynamically feasible 4.5/5/5.5 m/s chamber routes before flight."""
import argparse
from math import ceil
from pathlib import Path

import numpy as np

from .fullroute_plan import VEHICLES, gates, reference, write_json
from .gate_duration_teacher import native_window, raw
from .gate_guard_audit import rotation
from .joint18_catalog import BUNDLE, RESULTS
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_study import FORMAL, TAIL_MS, nominations, table
from .turn_score import spatial_score
from ..fast_convex_preprocess import encode


RATES=(4.5,5.0,5.5)
LENGTH=108.
BODY=np.array([.490847,.490847,.146496])
WIND=RESULTS/'central_gate_gust_formal_20261208_001/02_gust_P/wind.json'
GEOMETRY={
    'single': ((47.,8.2,.45),),
    'reverse': ((34.,10.0,.32),(54.,11.8,-.36)),
    'development': ((38.,9.5,.40),(68.,13.0,-.31)),
}


def lane(shape, shift, speed, geometry=None):
    segments=[]
    def add(a,b,y,v,c3=0.,c4=0.):
        if b>a:
            coeff=[[a,1.,0.,0.,0.,0.],[y,v,0.,c3,c4,0.],[-3.,0.,0.,0.,0.,0.]]
            segments.append(dict(start_time=a/speed,duration=(b-a)/speed,heading_orientation=[1.,0.,0.,0.],
                                 coefficients=(np.asarray(coeff)*speed**np.arange(6)).tolist()))
    x=y=m=0.
    zones=[]
    for start,span,slope in (GEOMETRY[shape] if geometry is None else geometry):
        start+=shift
        add(x,start,y,m)
        y+=(start-x)*m
        delta=slope-m; end=start+span
        # Cubic smoothstep in slope keeps position, velocity and acceleration continuous.
        add(start,end,y,m,delta/span**2,-.5*delta/span**3)
        y+=span*(m+slope)/2; x=end; m=slope
        zones.append((start,end))
    add(x,LENGTH+3*speed,y,m)
    refs=([17.,zones[0][0]+.27*(zones[0][1]-zones[0][0]),
           zones[0][0]+.77*(zones[0][1]-zones[0][0]),95.]
          if shape=='single' else [17.,zones[0][0]+.36*(zones[0][1]-zones[0][0]),
                                   zones[1][0]+.38*(zones[1][1]-zones[1][0]),95.])
    spans=zones if len(zones)==2 else [(zones[0][0],sum(zones[0])/2),(sum(zones[0])/2,zones[0][1])]
    return dict(duration=LENGTH/speed+3,segments=segments),zones,refs,spans


def make_case(shape,speed,old,geometry=None):
    end=round(1000*LENGTH/speed)
    routes=[lane(shape,k,speed,geometry) for k in (-4.,0.,4.5)]
    case={k:old['case'][k] for k in ('width_m','height_m','bar_m','body_plus_margin_m','offsets')}
    case.update(layouts=[x[0] for x in routes],bends=[(np.array(x[1])/speed).tolist() for x in routes],
                gate_times=[(np.array(x[2])/speed).tolist() for x in routes],score_spans_m=[x[3] for x in routes],
                initial_phase_ms=[0,0,0],route_finish_ms=end,duration_ms=end+TAIL_MS,physical_gate_audit=True,
                name=shape,speed_mps=speed)
    return case


def min_bar_gap(case,i,gate):
    # A lower bound on separation along the gate box axes, with the same
    # padded body envelope used in the previous contact sweep.
    layout=case['layouts'][i]; speed=case['speed_mps']; basis=rotation(gate.orientation).T
    w=case.get('gate_widths',{}).get(VEHICLES[i],{}).get(str(gate.index),case['width_m'])
    h,b=map(case.__getitem__,('height_m','bar_m'))
    centers=np.array([[0,-w/2,0],[0,w/2,0],[0,0,-h/2],[0,0,h/2]])
    edges=np.array([[b,b,h],[b,b,h],[b,w,b],[b,w,b]])/2
    gaps=[]
    window=native_window(layout) if case.get('severity') else None
    for x in np.linspace(gate.center[0]-2.,gate.center[0]+2.,201 if window else 401):
        p=reference(layout,x/speed)
        if window:
            q=window.window(x/speed,horizon=1,include_body_rates=False)[0].orientation
        else:
            roll=np.arctan2(reference(layout,x/speed,2)[1],9.80665)
            q=[np.cos(roll/2),np.sin(roll/2),0.,0.]
        support=abs(basis@rotation(q))@BODY
        rel=basis@(p-gate.center)-centers
        gaps.append(np.max(abs(rel)-edges-support-.043,axis=1))
    return dict(zip(('left','right','top','bottom'),np.min(gaps,axis=0).tolist()))


def geometry(case,norm):
    rows=[]; speed=case['speed_mps']
    for i,layout in enumerate(case['layouts']):
        t=np.r_[np.linspace(0,LENGTH/speed,1001),[w['start_time'] for w in layout['segments']]]
        for p in layout['segments'][1:]:
            for d in range(3):
                np.testing.assert_allclose(reference(layout,p['start_time']-1.e-9,d),
                                           reference(layout,p['start_time'],d),atol=1.e-7)
        pos=np.stack([reference(layout,x) for x in t]); vel=np.stack([reference(layout,x,1) for x in t])
        acc=np.stack([reference(layout,x,2) for x in t]); norms=np.linalg.norm(vel,axis=1)
        curv=abs(np.cross(vel,acc)[:,2])/norms**3
        win=native_window(layout); range_max=0.; bad=[]
        for tm in np.linspace(0,case['duration_ms']/1000,241):
            refs=win.window(tm,include_body_rates=False); z=refs[0]
            a=reference(layout,tm,2); roll=np.arctan2(a[1],9.80665)
            s=dict(position=z.position,velocity=z.velocity,quaternion=[np.cos(roll/2),np.sin(roll/2),0.,0.])
            q=(encode(raw(s),refs).astype(np.float32)-norm[0])/norm[1]*16
            bad.extend(np.flatnonzero((q>=128)|(q<=-129)).tolist())
            range_max=max(range_max,float(np.max(abs(q))))
        scores=[]
        for err in (0.,.02):
            trace=[dict(host_ns=j*20_000_000,position=(p+[0,err,0]).tolist())
                   for j,p in enumerate(reference(layout,t) for t in np.linspace(0,layout['duration'],3000))]
            scores.extend(spatial_score(trace,0,layout,a,b)['equivalent_cm'] for a,b in case['score_spans_m'][i])
        np.testing.assert_allclose(scores,[0.,0.,2.,2.],atol=.005)
        gp=[dict(center=g.center.tolist(),quaternion=g.orientation.tolist(),radii_clearance_m=min_bar_gap(case,i,g))
            for g in gates(case,i)]
        peak=float(np.max(np.linalg.norm(acc[:,:2],axis=1)))
        assert peak<=3 and max(norms)<=8 and not bad
        assert all(min(g['radii_clearance_m'].values())>0 for g in gp)
        rows.append(dict(vehicle=VEHICLES[i],peak_total_speed_mps=float(max(norms)),peak_xy_mps2=peak,
                         minimum_curvature_radius_m=float(1/max(curv)),
                         peak_tilt_deg=float(np.rad2deg(np.arctan2(peak,9.80665))),
                         peak_command_accel_mps2=float(np.hypot(peak,9.80665)),
                         packed_MAX_abs=range_max,quantization_bad=sorted(set(bad)),gates=gp,scores_cm=scores))
    return rows


def gust(case,direction):
    i=1
    gate_index=1 if case['name']=='single' else 2
    gate=list(gates(case,i))[gate_index]
    speed=case['speed_mps']; layout=case['layouts'][i]; gate_x=float(gate.center[0])
    x=np.linspace(gate_x-6,gate_x,301)
    step=np.linalg.norm(np.diff([reference(layout,u/speed) for u in x],axis=0),axis=1)
    dist=np.r_[np.cumsum(step[::-1])[::-1],0.]
    trigger=float(np.interp(3.,dist[::-1],x[::-1]))
    normal=rotation(gate.orientation)[:,1]
    wave=read(WIND)['schedule']
    return dict(vehicle=VEHICLES[i],gate=gate_index+1,trigger_x_m=trigger,gate_x_m=gate_x,distance_m=3.,
                direction=direction,global_wind=True,
                schedule=[(t-wave[0][0],(normal*(-direction)*np.linalg.norm(v)).tolist()) for t,v in wave])


def freeze(out):
    file=out/'design_freeze.json'
    if file.exists():raise FileExistsError(file)
    source=FORMAL/'joint_policy_freeze.json'; old=read(source)
    norm_path=BUNDLE/'normalization.json'; n=read(norm_path)
    norm=[np.asarray(n[k],dtype=np.float32) for k in ('x_mean','x_std')]
    routes={}; checks={}; costs=old['costs']; fixed={}
    for shape in GEOMETRY:
        routes[shape]={}; checks[shape]={}
        for s in RATES:
            case=make_case(shape,s,old); key=str(s); checks[shape][key]=geometry(case,norm)
            budget=round(3125*case['route_finish_ms']/1000)
            routes[shape][key]=dict(case=case,budget_us=budget,C=table(case,[(180,9)]*3,True))
            if shape=='development':
                p=next(p for p in range(70,196,5) if 3*ceil(case['duration_ms']/p)*costs['5']['api_us']<=budget)
                fixed[key]=nominations(case,old,budget,{'small_fast':((p,5),)*3})
                assert len(fixed[key]['tables'])==3
    initial=old['initial_conditions'][:2]
    # Each route has the same condition within a speed. Rotate the speed order
    # between initial states and directions, and swap which arm flies first.
    order=[('single',5.,1,0),('reverse',4.5,1,0),('single',5.5,1,0),('reverse',5.,1,0),
           ('single',4.5,1,0),('reverse',5.5,1,0),('single',5.,1,1),('reverse',5.,1,1),
           ('single',5.5,1,1),('reverse',4.5,1,1),('single',4.5,1,1),('reverse',5.5,1,1),
           ('single',5.,2,0),('reverse',5.,2,0),('single',5.,2,-1),('reverse',5.,2,-1)]
    pairs=[]; by_group={}
    for k,(shape,s,seed,direction) in enumerate(order,1):
        key=str(s); row=routes[shape][key]; group=(shape,s); i=by_group.get(group,0); by_group[group]=i+1
        arms='AC' if (i+int(shape=='reverse')+int(s==4.5))%2==0 else 'CA'
        pairs.append(dict(pair=k,route=shape,speed=key,seed=seed,initial_offsets=initial[seed-1],
                          wind=gust(row['case'],direction),arms=arms))
    assert len(order)==len(set(order))==16
    assert all(len([r for r in pairs if r['speed']==str(s) and r['arms']=='AC'])==n
               for s,n in zip(RATES,(2,4,2)))
    out.mkdir(parents=True,exist_ok=True)
    write_json(file,dict(routes=routes,checks=checks,costs=costs,phase_mse=old['phase_mse'],
                         price_per_100us=old['price_per_100us'],fixed=fixed,initial_offsets=initial,pairs=pairs,
                         inputs={f.as_posix():digest(f) for f in (source,WIND,norm_path)}))
    print('Frozen 3 geometries, 3 speeds, 16 formal pairs and 9 fixed candidate tables',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    freeze(p.parse_args().out)
