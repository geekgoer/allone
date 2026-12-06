import math

import numpy as np
import pytest

from controller_architecture_study.airsim_command_timing.run_turn_score import audit_rows, pair
from controller_architecture_study.airsim_command_timing.turn_score import END_M, START_M, equivalent_cm, spatial_score


STRAIGHT = dict(duration=8,segments=[dict(start_time=0,duration=8,
                coefficients=[[0,1.6,0,0,0,0],[0]*6,[-3,0,0,0,0,0]])])


def trace(y, spacing=.04):
    return [dict(host_ns=round(i*25e6*spacing/.04),position=[float(x),y(x),-3.])
            for i,x in enumerate(np.arange(START_M-.02,END_M+.05,spacing))]


def test_fourth_power_examples():
    assert equivalent_cm([0,0,0])==0
    assert equivalent_cm([10,-10,10])==10
    assert equivalent_cm([0,0,0,20])==pytest.approx(20/math.sqrt(2))
    assert spatial_score(trace(lambda x: .10),0,STRAIGHT)['equivalent_cm']==pytest.approx(10)


def test_fixed_spatial_grid_is_independent_of_logged_density():
    y = lambda x: .02*x+.01
    a = spatial_score(trace(y),0,STRAIGHT)
    b = spatial_score(trace(y,.02),0,STRAIGHT)
    assert a['points']==b['points']==480
    assert a['equivalent_cm']==pytest.approx(b['equivalent_cm'])


def test_reject_truncated_and_gapped_trajectory():
    t = trace(lambda x: 0.)
    assert spatial_score(t[:-3],0,STRAIGHT)['gap']=='incomplete_spatial_interval'
    assert spatial_score(t[:10]+t[12:],0,STRAIGHT)['gap']=='sampling_gap'
    t[11]['position'][0] = t[10]['position'][0]-.02
    assert spatial_score(t,0,STRAIGHT)['gap']=='backward_recrossing'


def test_leaving_a_good_score_does_not_rescue_a_missed_gate():
    state = dict(position=[0,0,0],velocity=[0,0,0],quaternion=[1,0,0,0])
    a = dict(pre_state=state,prior_version=14,space=dict(equivalent_cm=12),delivery_ok=True,flight_ok=True)
    b = dict(a,space=dict(equivalent_cm=8),flight_ok=False)
    p = pair(a,b)
    assert p['gain_cm']==4 and not p['eligible'] and not p['flight_ok']


def test_post_flight_adoption_does_not_promote_unconfirmed_online_result():
    raw = dict(server_origin_ns=100,requests=[dict(tag=1,vehicle='Drone1',release_ns=0,status='adoption_unconfirmed',
              cutoff_ns=75,sample_server_ns=101,sample_adopted_id=0)],
              adoption_audit={'journal':dict(vehicle='Drone1',enabled=True,events=[
                  dict(id=1,previous=0,received_ns=105,expires_ns=175,taken_ns=120,adopted_ns=121,accepted=True)])})
    ok,rows = audit_rows(raw)
    assert not ok and rows[0]['status']=='adopted_ps_receipt_unconfirmed'
    raw['requests'][0].update(status='adopted',adopt_server_ns=121,receipt_ns=30)
    assert audit_rows(raw)[0]
