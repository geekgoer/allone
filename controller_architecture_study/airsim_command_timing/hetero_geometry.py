"""Blinded development-only gate-width projection from uncollided trajectories."""
import argparse
from pathlib import Path

import numpy as np

from .fullroute_plan import write_json
from .gate_risk import gate_frame
from .gate_risk_audit import emit
from .hetero_history import CURRENT, PREVIOUS
from .run_fullroute import read


OFFSETS_CM=(0.,.1,.25,.5,1.,2.,4.,6.,8.,10.)


def required_inner(case, lane, plane, origin):
    """Intersection with a longitudinal slab, enlarged by the body radius."""
    center,normal,right,_,half_height=gate_frame(case,plane,3)
    rows=[r for r in lane if r['host_ns']>=origin]
    if len(rows)<2:
        return None
    xyz=np.asarray([r['position'] for r in rows],dtype=float)-center
    x=xyz@normal
    body=case['body_plus_margin_m']
    margin=body+case['bar_m']/2
    index=np.flatnonzero((x[:-1]<-margin)&(x[1:]>=-margin))
    if not len(index):
        return None
    start=int(index[0])
    index=np.flatnonzero((x[start:-1]<margin)&(x[start+1:]>=margin))
    if not len(index):
        return None
    end=int(index[0])+start
    part=xyz[start:end+2]
    distance=x[start:end+2]
    if np.any(np.diff(distance)<=0):
        return None
    gaps=np.diff([r['host_ns'] for r in rows[start:end+2]])/1e6
    if max(gaps)>50:
        return None
    points=np.sort(np.r_[-margin, distance[(-margin<distance)&(distance<margin)], margin])
    lateral=np.interp(points,distance,part@right)
    z=np.interp(points,distance,part[:,2])
    return dict(required_inner_m=float(2*(max(abs(lateral))+body)),
                vertical_clear=bool(max(abs(z))+body<=half_height),max_gap_ms=float(max(gaps)))


def analyze(out):
    records=[]
    fleet=[]
    for stage in ('development','guarded'):
        folders=sorted((PREVIOUS/stage).glob('*/measurement.json'))
        for measurement in folders:
            if not (measurement.parent/'result.json').exists():
                continue
            folder=measurement.parent
            s=read(measurement)
            if not s.get('finished') or s.get('contact') is not False:
                continue
            case=read(folder/'config.json')['case']
            trace=read(folder/'tracks.json')
            origin=read(folder/'start_clock.json')['release_origin_ns']
            widths=[]
            vertical=[]
            for i,v in enumerate(case['vehicles']):
                mark=required_inner(case,trace.get(v,[]),i,origin)
                records.append(dict(run=folder.name,vehicle=v,stage=stage,available=mark is not None,**(mark or {})))
                if mark is not None:
                    widths.append(mark['required_inner_m'])
                    vertical.append(mark['vertical_clear'])
            if len(widths)==len(case['vehicles']) and all(vertical):
                fleet.append((folder.name,max(widths)))
    if len(fleet)<5:
        raise ValueError('Too few complete fleet trajectories to propose width levels')
    values=[w for _,w in fleet]
    q50=round(float(np.median(values)),3)
    narrow=q50-.05
    wide=q50+.05
    curve=[dict(extra_cm=dx,inner_m=round(narrow+dx/100,5),eligible_fleets=len(values),
                projected_fleets_clear=sum(w<=narrow+dx/100 for w in values))
           for dx in OFFSETS_CM]
    emit(out/'development_gate_geometry.csv',records)
    emit(out/'development_geometric_width_curve.csv',curve)
    write_json(out/'width_proposal.json',dict(scope='development_geometric_only',frozen=False,
        models_blinded_for_selection=True,excluded_rows=sum(not r['available'] for r in records),
        inner_m=[round(narrow,3),q50,round(wide,3)],source_fleets=fleet,
        needs_air_sim_contact_calibration=True,curve=curve))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=CURRENT/'offline')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    analyze(args.output)


if __name__=='__main__':
    main()
