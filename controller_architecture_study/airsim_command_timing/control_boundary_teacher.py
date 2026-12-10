"""Separate diagnostic teachers; Q3.5 retains the published label contract."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from ..convex_teacher import ConvexTeacher, QPConfig, osqp_module
from .gate_duration_teacher import native_window, physical_to_native, raw, verify_teacher
from .gate_guard_audit import frame, rotation
from .run_fullroute import read
from .fullroute_plan import write_json


class GateTeacher(ConvexTeacher):
    def __init__(self, center, basis, bars, half, pad):
        super().__init__()
        self.center, self.basis = center, basis
        self.half, self.pad = np.array(half), pad
        sides = {r['name']:r for r in bars}
        left, right = sides['left'], sides['right']
        self.left = left['center'][1]+left['half'][1]
        self.right = right['center'][1]-right['half'][1]
        self.front = min(b['center'][0]-b['half'][0] for b in (left,right))
        self.rear = max(b['center'][0]+b['half'][0] for b in (left,right))
        n = self.settings.horizon
        lateral = sparse.csc_matrix(np.einsum('j,ijk->ik', basis[1], self.position_map.reshape(n,3,3*n)))
        eye, zero = sparse.eye(n), sparse.csc_matrix((n,3*n))
        base = sparse.hstack((self.constraints,sparse.csc_matrix((self.constraints.shape[0],n))))
        self.gate_a = sparse.vstack((base,sparse.hstack((lateral,zero,-eye)),
                                    sparse.hstack((-lateral,zero,-eye)),sparse.hstack((zero,zero,eye))),format='csc')
        self.gate_h = sparse.block_diag((self.hessian,160*eye),format='csc')
        self.gate_l = np.r_[self.lower,np.full(2*n,-np.inf),np.zeros(n)]
        self.gate_solver = osqp_module().OSQP()
        self.gate_solver.setup(P=sparse.triu(self.gate_h,format='csc'),q=np.zeros(7*n),A=self.gate_a,
                              l=self.gate_l,u=np.r_[self.upper,np.full(3*n,np.inf)],verbose=False,
                              eps_abs=self.settings.eps_abs,eps_rel=self.settings.eps_rel,
                              max_iter=self.settings.max_iter,adaptive_rho=False,rho=.1,polishing=False,warm_starting=True)

    def _problem(self, q, upper, state, references):
        n = self.settings.horizon
        local = (np.array([r.position for r in references[1:]])-self.center)@self.basis.T
        support = np.array([np.abs(self.basis@rotation(r.orientation))@self.half+self.pad for r in references[1:]])
        overlap = (local[:,0]+support[:,0]>=self.front)&(local[:,0]-support[:,0]<=self.rear)
        active = overlap | np.r_[False,overlap[:-1]] | np.r_[overlap[1:],False]
        if not active.any():
            return super()._problem(q, upper, state, references)
        low, high = self.left+support[:,1], self.right-support[:,1]
        free_side = ((state.position-self.center)+np.arange(1,n+1)[:,None]*self.settings.prediction_dt*state.velocity)@self.basis[1]
        extra = dict(gate_points=np.flatnonzero(active).tolist(),gate_geometry_conflict=np.flatnonzero(active&(low>high)).tolist(),
                     gate_low=low[active].tolist(),gate_high=high[active].tolist())
        return (self.gate_solver,self.gate_h,self.gate_a,np.r_[q,np.zeros(n)],self.gate_l,
                np.r_[upper,np.where(active,high-free_side,np.inf),np.where(active,free_side-low,np.inf),np.full(n,np.inf)],extra)


def setup(out):
    provenance, geometry = read(out/'freeze.json'), read(out/'geometry.json')
    case = provenance['case']
    window = native_window(case['layouts'][1])
    center,basis = frame(case)
    teacher, identity = verify_teacher()
    models = {'Q3.5':teacher,'Q7':ConvexTeacher(replace(QPConfig(),attitude_gain=7.)),
              'Q10':ConvexTeacher(replace(QPConfig(),attitude_gain=10.)),
              'Qgate':GateTeacher(center,basis,geometry['bars'],geometry['body_half'],geometry['pad'])}
    return window,models,identity


def worker(out):
    window, models, identity = setup(out)
    print(json.dumps({'identity':identity}),flush=True)
    for line in sys.stdin:
        try:
            s=json.loads(line)
            refs=window.window(s['reference_s'],include_body_rates=False)
            output, info=models[s['controller']].query(raw(s),refs)
            print(json.dumps(dict(output=output.tolist(),diagnostics=info),default=lambda v:v.tolist()),flush=True)
        except (ValueError,RuntimeError) as exc:
            print(json.dumps(dict(error=str(exc))),flush=True)


def verify(out):
    window, models, identity = setup(out)
    center,basis = frame(read(out/'freeze.json')['case'])
    def query(t,name,offset=0.):
        refs=window.window(t,include_body_rates=False)
        init=refs[0]
        state=raw(dict(position=init.position+offset*basis[1],velocity=init.velocity,quaternion=init.orientation))
        return models[name].query(state,refs)
    baseline=query(16.,'Q3.5')[0]
    inactive=query(16.,'Qgate')
    assert np.array_equal(baseline,inactive[0]) and 'gate_points' not in inactive[1]
    rows=[]
    for t in (17.6,18.4,19.3,19.62,20.1):
        for offset in (-.25,0.,.25):
            for name in models:
                u,details=query(t,name,offset)
                assert np.all(u>=[2.,-3.,-3.,-2.]) and np.all(u<=[20.,3.,3.,2.])
                rows.append(dict(t_s=t,offset_m=offset,teacher=name,output=u.tolist(),
                                 **(details|{'first_acceleration':details['first_acceleration'].tolist()})))
    for offset in (-.25,.25):
        base,gate=(query(19.3,m,offset)[1] for m in ('Q3.5','Qgate'))
        assert gate['gate_points'] and min(gate['gate_slack'])>=-2e-5
        assert offset*((gate['first_acceleration']-base['first_acceleration'])@basis[1])<0
    write_json(out/'teacher_offline.json',dict(identity=identity,unconstrained_bit_exact=True,synthetic_reference_state_queries=rows,
              qualification='candidate diagnostics on requested queries, no flight or model deployment claim'))


def compare_teacher_actions(out, attempt):
    from falcon_paper_fidelity.motion_primitive import _zup_flu_attitude
    from state_adapter import normalize_quaternion, quaternion_inverse, quaternion_multiply, quaternion_to_rotation_vector
    from statistics import median

    window, models, identity=setup(out)
    base=models['Q3.5']; cal=identity['calibration']; cases=[]
    root=out/'technical'/attempt if attempt else out/'first_runs'
    for path in sorted(root.glob('*/report.json')):
        r=read(path); c=r['spec']['controller']
        if r['spec'].get('stage') not in ('teacher','geometry_teacher') or c=='Q3.5':
            continue
        checked=[]
        for row in r['commands']:
            if row['controller']!=c:
                continue
            s=row['state']; refs=window.window(s['reference_s'],include_body_rates=False)
            info=row['details']; original=base.query(raw(s),refs)[0]
            native_base=physical_to_native(original,cal)
            desired=normalize_quaternion(_zup_flu_attitude(info['first_acceleration'],refs[0].orientation,9.80665)*[1.,1.,-1.,-1.])
            angle=quaternion_to_rotation_vector(quaternion_multiply(quaternion_inverse(s['quaternion']),desired))
            u=row['output']; native=row['command']
            checked.append(dict(t_ms=row['sample_ms'],attitude_error_rad=angle.tolist(),actual_rate_rps=s['angular_velocity'],
                                native_delta=(np.array(native)-native_base).tolist(),gate_points=info.get('gate_points',[]),
                                gate_slack=info.get('gate_slack',[]),gate_geometry_conflict=info.get('gate_geometry_conflict',[]),
                                rate_clip=any(abs(x)>=lim-1e-5 for x,lim in zip(u[1:],(3,3,2))),
                                throttle_clip=min(abs(native[3]-cal['min_throttle']),abs(native[3]-cal['max_throttle']))<=1e-6))
        tail=r.get('tail_clear_ms'); after=[q for q in r.get('local_track',{}).get('rows',[]) if tail is not None and q[0]>=tail]
        cases.append(dict(trial=path.parent.name,controller=c,outcome=r['outcome'],rows=checked,
                          median_abs_native_delta=[median(abs(row['native_delta'][i]) for row in checked) for i in range(4)] if checked else None,
                          points_enabled=sum(bool(x['gate_points']) for x in checked),
                          max_slack_m=max((max(x['gate_slack'],default=0) for x in checked),default=0),
                          clipped_rate_commands=sum(x['rate_clip'] for x in checked),
                          clipped_throttle_commands=sum(x['throttle_clip'] for x in checked),
                          post_tail_roll_deg=[float(np.rad2deg(stat(x[9] for x in after))) for stat in (min,max)] if after else None))
    write_json(out/'teacher_actions.json',dict(cases=cases,qualification='Q3.5 comparison is evaluated on each actual diagnostic state; it is not a second simulated flight.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('worker','verify','compare-actions'))
    p.add_argument('out',type=Path)
    p.add_argument('--attempt')
    a=p.parse_args()
    if a.action=='compare-actions':
        compare_teacher_actions(a.out,a.attempt)
    else:
        {'worker':worker,'verify':verify}[a.action](a.out)
