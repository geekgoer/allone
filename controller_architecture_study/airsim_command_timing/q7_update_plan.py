"""Frozen single-aircraft Q7 route, timing tables and paired spatial scoring."""
import argparse
from copy import deepcopy
from pathlib import Path
import random

import numpy as np

from .control_boundary_plan import CAL, DLL, OLD, STEP
from .fullroute_plan import gates, reference, write_json
from .gate_duration_teacher import native_window
from .gate_guard_audit import rotation
from .joint18_catalog import RESULTS
from .run_fullroute import read
from .run_single_period_contrast import digest
from .turn_score import equivalent_cm


SOURCE=RESULTS/'central_control_boundary_20261210_001/freeze.json'
SWEEP=SOURCE.with_name('geometry_sweep_rendered.json')
SPEEDS=(1.,1.25,1.5)
PERIODS=(40,60,80,120,160,200)
WARM_MS=480
TAIL_MS=960
WIND_LABEL={0:'zero',1:'pos',-1:'neg'}
SEED=1210


def scaled_layout(base,k):
    """Retimed original curve with a common lead-in and straight end extension."""
    lead=WARM_MS/1000
    end=base['duration']/k
    layout=deepcopy(base)
    for r in layout['segments']:
        r['start_time']=r['start_time']/k+lead
        r['duration']/=k
        r['coefficients']=(np.asarray(r['coefficients'])*k**np.arange(6)).tolist()
    def straight(start,duration,p,v,heading):
        return dict(start_time=start,duration=duration,heading_orientation=heading,
                    coefficients=np.c_[p,v,np.zeros((3,4))].tolist())
    first,last=layout['segments'][0],layout['segments'][-1]
    start_v=k*reference(base,0,1)
    layout['segments'].insert(0,straight(0.,lead,reference(base,0)-lead*start_v,start_v,first['heading_orientation']))
    layout['segments'].append(straight(end+lead,3.,reference(base,base['duration']),
                                      k*reference(base,base['duration'],1),last['heading_orientation']))
    layout['duration']=end+lead+3.
    return layout


def make_route(case,seed,index,k):
    raw=case['layouts'][index]
    gate_list=[]
    for g,when in zip(gates(case,index),case['gate_times'][index]):
        basis=rotation(g.orientation).T
        vel=reference(raw,when,1)*k
        width=1.498 if g.index==3 else case['width_m']
        gate_list.append(dict(index=g.index,center=g.center.tolist(),quaternion=g.orientation.tolist(),width=width,
                              height=case['height_m'],thickness=case['bar_m'],nominal_ms=when*1000/k,
                              leave_ms=when*1000/k+1000*(.60+case['bar_m']/2)/(basis@vel)[0]))
    accel=np.concatenate([[reference(raw,t,2)*k*k for t in np.linspace(r['start_time'],r['start_time']+r['duration'],501)]
                          for r in raw['segments']]); gravity=9.80665
    v=np.linalg.norm(accel[:,:2],axis=1)
    thrust=np.linalg.norm(accel-[0,0,gravity],axis=1)
    polygon=max(np.max(accel[:,0]*np.cos(a)+accel[:,1]*np.sin(a)+np.tan(np.deg2rad(35))*np.cos(np.pi/8)*accel[:,2])
                for a in np.arange(8)*np.pi/4)
    max_tilt=float(np.rad2deg(np.max(np.arctan2(v,gravity-accel[:,2]))))
    feasible=bool(np.all(np.abs(accel)<=np.array((6.,6.,5.))) and min(thrust)>=2 and max(thrust)<=20
                  and polygon<=gravity*np.tan(np.deg2rad(35))*np.cos(np.pi/8))
    gate3=gate_list[2]; bend=case['bends'][index]
    original=case['gate_times'][1][2]
    anchor=(case['gate_times'][index][2]+18.-original)*1000/k
    wind_direction=-rotation(gate3['quaternion'])[:,1]
    wind=[[anchor+t-18000,(wind_direction*np.linalg.norm(x)).tolist()] for t,x in seed['wind']]
    limit=raw['duration']*1000/k
    zones=[((a*1000/k),g['leave_ms']) for (a,b),g in zip(bend,gate_list[1:3])]
    straight=[ref_x(raw,a) for a in (2.6,bend[0][0]-.5)]
    spans=[straight,*[[ref_x(raw,a),ref_x(raw,b)] for a,b in bend]]
    return dict(speed=k,layout=scaled_layout(raw,k),original=raw,offset=case['offsets'][index],gates=gate_list,
                zones=zones,bends_ms=[[1000*a/k,1000*b/k] for a,b in bend],score_spans_m=spans,wind=wind,
                horizon_ms=limit,observation_end_ms=limit+TAIL_MS,feasible=feasible,
                peaks=dict(axis_accel_mps2=np.max(abs(accel),axis=0).tolist(),tilt_deg=max_tilt,thrust=[float(min(thrust)),float(max(thrust))]),
                holdout_distinct=(index!=1), max_hold_ms=200)


def ref_x(layout,t):
    return float(reference(layout,t)[0])


def fixed(h,period):
    return np.arange(0.,h,period).tolist()


def slots(h,times):
    warm=fixed(WARM_MS,80)
    return [(int(round((t+WARM_MS)*1e6/STEP)),float(t),kind)
            for seq,kind in (([t-WARM_MS for t in warm],'warm'),(times,'route'),([h+t for t in fixed(TAIL_MS,80)],'tail'))
            for t in seq]


def table_info(route, table):
    h=route['horizon_ms']; grid=slots(h,table)
    assert table[0]==0. and table[-1]<h and len({x[0] for x in grid})==len(grid)
    intervals=np.diff([*table,h])
    return dict(times_ms=table,N=len(table),min_gap_ms=float(min(np.diff(table))),
                max_gap_ms=float(max(intervals)),last_ms=table[-1],effective_ms=h/len(table))


def in_zone(mid,zones):
    return any(a<=mid<b for a,b in zones)


def make_tables(route,p,whole_bend=True):
    h=route['horizon_ms']
    end_of_bend=[b for _,b in route['bends_ms']]
    zones=[(max(0,a-p),max(b,end) if whole_bend else b) for (a,b),end in zip(route['zones'],end_of_bend)]
    merged=[]
    for left,right in sorted(zones):
        if merged and left<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(merged[-1][1],right))
        else:
            merged.append((left,right))
    zones=merged
    base=fixed(h,p); longer=next((x for x in PERIODS if x>p and x<=route['max_hold_ms']),None)
    sparse=[0.]
    while sparse[-1]+p<h:
        t=sparse[-1]
        step=longer if longer and all(t+longer<=a or t>=b for a,b in zones) else p
        if t+step>=h:
            break
        sparse.append(t+step)
    # Move ordinary slots into the hardest still splittable interval. The
    # available donor list is computed on the current table after each move.
    same=base.copy(); moves=[]
    while True:
        target=[]
        for a,b in zip(same,same[1:]):
            mid=(a+b)/2
            if b-a>=80 and in_zone(mid,zones):
                vel=reference(route['original'],mid*route['speed']/1000,1)
                acc=reference(route['original'],mid*route['speed']/1000,2)
                curve=abs(vel[0]*acc[1]-vel[1]*acc[0])/np.linalg.norm(vel[:2])**3
                target.append((-curve,mid))
        donor=next((t for a,t,b in zip(same,same[1:],same[2:]) if b-a<=route['max_hold_ms']
                    and all(b<=l or a>=r for l,r in zones)),None)
        if not target or donor is None:
            break
        _,mid=min(target); same.remove(donor); same.append(mid); same.sort(); moves.append([donor,mid])
    assert len(same)==len(base) and (not moves or min(np.diff(same))>=40)
    return dict(A=table_info(route,base),Bsave=table_info(route,sparse),Bequal=table_info(route,same),
                AN=table_info(route,fixed(h,h/len(sparse))[:len(sparse)]),protected_ms=zones,moves=moves,
                longer_period_ms=longer)


def spatial(route, track):
    if len(track)<2:
        return [None]*3
    xyz=np.array([x['position'] for x in track]); t=np.array([x['t_ms'] for x in track]); x=xyz[:,0]
    straight_speed=float(reference(route['original'],0.,1)[0]); start=ref_x(route['original'],0.)
    result=[]
    for a,b in route['score_spans_m']:
        entrants=np.flatnonzero((x[:-1]<a)&(a<=x[1:])); exits=np.flatnonzero((x[:-1]<b)&(b<=x[1:]))
        if not len(entrants) or not len(exits) or exits[0]<entrants[0]:
            result.append(None); continue
        sl=slice(entrants[0],exits[0]+2); xs=x[sl]
        if min(np.diff(xs))<=0 or max(np.diff(t[sl]))>12.2:
            result.append(None); continue
        grid=a+(np.arange(480)+.5)/480*(b-a)
        ys=np.interp(grid,xs,xyz[sl,1]); source=route['original']
        yr=np.array([reference(source,(d-start)/straight_speed)[1] for d in grid])
        result.append(equivalent_cm((ys-yr)*100))
    return result


def freeze(out):
    out.mkdir(parents=True,exist_ok=False)
    seed=read(SOURCE); case=seed['case']
    routes={name:{str(k):make_route(case,seed,i,k) for k in SPEEDS} for i,name in ((1,'dev'),(0,'holdout'))}
    assert all(routes['dev'][str(k)]['score_spans_m']!=routes['holdout'][str(k)]['score_spans_m'] for k in SPEEDS)
    checks=[]
    for name,by_speed in routes.items():
        for route in by_speed.values():
            layout=native_window(route['layout']); k=route['speed']; base=route['original']
            for time in (.3,7.,13.,23.7):
                ref=layout.window(time/k+WARM_MS/1000,horizon=1,include_body_rates=False)[0]
                for i,key in enumerate(('position','velocity','acceleration')):
                    np.testing.assert_allclose(getattr(ref,key),k**i*reference(base,time,i),atol=1e-9)
            for offset in (0.,.02):
                mock=[dict(t_ms=float(t)*1000/k,position=(reference(base,t)+[0,offset,0]).tolist())
                      for t in np.linspace(0,24,3201)]
                scores=spatial(route,mock)
                np.testing.assert_allclose(scores,np.full(3,100*offset),atol=.003)
                checks.append(dict(route=name,speed=k,offset_m=offset,score_cm=scores))
    # Both the measured track density and the analytic path use the original x
    # coordinate, which has a constant positive derivative on these two routes.
    all_tables=[]
    for r in routes['dev'].values():
        for period in PERIODS:
            t=make_tables(r,period)
            assert t['Bsave']['N']==t['AN']['N'] and t['A']['N']==t['Bequal']['N']
            assert t['Bsave']['max_gap_ms']<=200 and t['Bequal']['max_gap_ms']<=200
            all_tables.append(dict(speed=r['speed'],period=period,counts={k:t[k]['N'] for k in ('A','Bsave','Bequal','AN')}))
    for zones in ([],[(300.,1100.),(1100.,1800.)],[(0.,24000.)]):
        mock=dict(routes['dev']['1.0'],zones=zones,bends_ms=zones)
        table=make_tables(mock,80)
        assert table['Bequal']['N']==table['A']['N']
        if not zones or zones[0][0]==0:
            assert not table['moves']
    assert read(SWEEP)['controls_pass']
    sources=[SOURCE,SWEEP,OLD/DLL,CAL,Path(__file__)]
    write_json(out/'freeze.json',dict(routes=routes,offsets={'dev':[0.,.025],'holdout':[-.018,.033]},
                base_periods=[40,80,160], seed=SEED,deadline_ms=55., min_improvement_cm=1.,min_saving=.10,
                nominal_physics_step_ns=STEP, warm_ms=WARM_MS, tail_ms=TAIL_MS,
                source_files={str(x):digest(x) for x in sources}, control='QPConfig(attitude_gain=7), 20 steps / 100 ms',
                same_quality='all clean and timely; two initial states with scorable matches; median worst-turn loss <=1 cm',
                fixed_200_rule='200 ms is the screened upper bound; runs only after all 160-ms rows qualify',
                checked_score=checks,checked_tables=all_tables))


def grouped_cases(freeze,route_name,maps,stage):
    """Randomize within each paired block using the frozen seed."""
    groups=[]; rng=random.Random(freeze['seed'])
    for speed,table in maps.items():
        for i,offset in enumerate(freeze['offsets'][route_name]):
            for wind in (0,1,-1):
                order=list(table)
                rng.shuffle(order)
                for label in order:
                    row=table[label]
                    key=f'{stage}_{speed}_{i+1}_{WIND_LABEL[wind]}_{label}'
                    groups.append(dict(id=key,route=route_name,speed=speed,initial=i+1,offset=offset,
                                       wind=wind,label=label,table=row['times_ms']))
    return groups


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('out',type=Path)
    freeze(p.parse_args().out)
