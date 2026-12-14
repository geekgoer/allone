from collections import Counter

from controller_architecture_study.airsim_command_timing.elastic45 import bend_jobs
from controller_architecture_study.airsim_command_timing.gust45 import admitted, fixed, job_key, route_jobs, wind_spec
from controller_architecture_study.airsim_command_timing.gust45_audit import same_adoption


PROFILE={'costs':{'16':{'api_us':2030,'service_us':2047}}}


def scene():
    return dict(vehicles=[f'Drone{i+1}' for i in range(45)],duration_ms=22140,shape='single',
                initial_phase_ms=list(range(0,180,4)),bends=[[(9.0,10.0)]]*45,
                gate_times=[[2.0,9.6,10.0,20.0]]*45)


def test_b_is_exact_when_shadow_has_no_dispatch():
    c=scene()
    base={job_key(j) for j in bend_jobs(c,720,'B')}
    grid=route_jobs(c)
    mandatory=[job_key(j) for j in grid if not j.get('optional')]
    assert len(mandatory)==len(base) and set(mandatory)==base
    genuine=[j for j in grid if j.get('rate_role')=='candidate']
    assert not base.intersection(job_key(j) for j in genuine)
    assert all(j['rate_gate']==2 for j in genuine if 8200<=j['release_ms']<8880)
    assert all(j['release_ms']<8880 for j in genuine)


def test_wind_targets_and_cadence_are_independent_of_arm():
    c=scene();g=wind_spec(c,1,-1,1800);z=wind_spec(c,1,0,1800)
    assert g['targets']==z['targets']==c['vehicles'][15:30]
    assert g['onset_ms']==7800 and g['wind'][1]==[7800,[0.,-1.,0.]]
    assert [x[0] for x in g['wind']]==[x[0] for x in z['wind']]
    assert g['wind'][-1]==[8800,[0.,0.,0.]]
    assert all(y==[0.,0.,0.] for _,y in z['wind'])


def test_inferred_request_identity_rejects_previous_trial_and_bad_order():
    j=dict(inferred_model=16,sample_adopted_id=4,release_ns=100,cutoff_ns=200)
    event=dict(accepted=True,previous=4,expires_ns=1200,received_ns=1110,taken_ns=1112,adopted_ns=1113)
    assert same_adoption(j,event,1000)
    assert not same_adoption(j,event,1100)
    assert not same_adoption(j,dict(event,previous=5),1000)
    assert not same_adoption(j,dict(event,received_ns=1114),1000)


def test_fixed_keeps_each_period_and_count_bound():
    c=scene(); _,jobs,check=fixed(c,'156',PROFILE)
    assert check['feasible'] and check['calls']==6387
    assert {j['period_ms'] for j in jobs}=={156}
    assert Counter(j['vehicle'] for j in jobs).total()==check['calls']
    j=dict(jobs[-1],release_ms=22139)
    assert admitted(jobs+[j]*3,PROFILE)['reason']=='whole_flight_count_budget'
