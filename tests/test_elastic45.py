from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import pytest

from controller_architecture_study.airsim_command_timing.elastic45 import bend_jobs, in_window
from controller_architecture_study.airsim_command_timing.elastic45_replay import Calendar, peak, score
from controller_architecture_study.airsim_command_timing.elastic45_report import runtime_check
from controller_architecture_study.airsim_command_timing.fullroute_plan import route
from controller_architecture_study.airsim_command_timing.model16_flights import bucket, setup_case


def scene():
    lanes=[f'Drone{i}' for i in range(1,46)]
    return dict(vehicles=lanes, duration_ms=22140, initial_phase_ms=list(range(0,180,4)),
                bends=[[(9.0,10.0)]]*45, gate_times=[[2.0,9.9,10.0,20.0]]*45)


def test_overlap_and_unused_windows_preserve_phase():
    c=scene()
    jobs=bend_jobs(c,720,'C1')
    extra=[j for j in jobs if j.get('rate_role')]
    assert len({(j['vehicle'],j['release_ms']) for j in extra})==len(extra)
    assert all(j['optional']==(j['rate_role']!='protected') for j in extra)
    assert sum(not j.get('rate_role') for j in jobs)==5535
    assert any(j['vehicle']=='Drone1' and j['rate_role']=='candidate' for j in extra)
    assert any(j['vehicle']=='Drone45' and j['rate_role']=='candidate' for j in extra)
    assert in_window(9900,[9900,10000],360) and not in_window(10000,[9900,10000],360)
    assert bucket(179)!=bucket(180)
    assert peak([174,178,182,186])['rolling']==4


def test_negative_growth_does_not_reward_an_extra_call():
    q=route([(8.,10.)])
    assert score([1.,.02],[5.,.1],100_000_000,180,q,2030,.015)<0
    assert score([1.,.02],[5.,.6],100_000_000,180,q,2030,.015)>0


def test_calendar_budget_scanning_and_peer_protection():
    jobs=bend_jobs(setup_case(45,'reverse',4.75,1,4),720,'C1')
    n=sum(j.get('rate_role')=='protected' for j in jobs)
    cal=Calendar(jobs,n,2127)
    i=next(i for i,j in enumerate(jobs) if j.get('rate_role')=='candidate')
    assert cal.admit(i,i+1,0)[0]=='decision_expired'
    assert cal.admit(i,i-128,0)[0]=='scan_limit'
    assert cal.admit(i,i,jobs[i]['release_ms']*1000+30000)[0]=='calendar_rejected'
    cal.count=853
    assert cal.admit(i,i,0)[0]=='installed'
    assert cal.admit(i+1,i+1,0)[0]=='whole_budget'


def test_more_than_seven_midpoints_in_a_cycle_can_be_reserved():
    c=setup_case(45,'reverse',4.75,1,4)
    jobs=bend_jobs(c,1080,'C1')
    cal=Calendar(jobs,180,2127)
    extra=Counter(j['release_ms']//180 for j in jobs if j.get('rate_role')=='protected')
    epoch=max(extra,key=extra.get)
    assert extra[epoch]>7
    assert cal.count==180 and cal.count<854


def test_runtime_audit_rejects_a_receipt_never_visible_at_freeze():
    layout=route([(8.,10.)])
    position=[1.,.02,0.]
    velocity=[5.,.9,0.]
    sample=181_000_000
    frozen=215_000_000
    proposal=dict(anchor=1,state_tag=1,position=position,velocity=velocity,sample_ns=sample,
                  sample_latest_ns=sample,visible_ns=frozen+1,
                  gain=score(position,velocity,sample,270,layout,2030,.015))
    jobs=[dict(release_ms=180),dict(release_ms=270,optional=True,rate_role='candidate',tag=2,worker=0,
              rate_proposal=proposal,rate_selection='no_request',
              rate_group=dict(eligible=[2],frozen_ns=frozen,started_ns=frozen,whole_used=0))]
    profile=dict(costs={'16':dict(api_us=2030,service_us=2047)},price_per_100us=.015)
    with pytest.raises(ValueError,match='ineligible state'):
        runtime_check(dict(requests=jobs),dict(layouts=[layout]),profile)


def test_one_budget_for_two_concurrent_submissions():
    jobs=bend_jobs(setup_case(45,'reverse',4.75,1,4),720,'C1')
    n=sum(j.get('rate_role')=='protected' for j in jobs)
    cal=Calendar(jobs,n,2127)
    lock=Lock()
    cal.count=853
    ids=[i for i,j in enumerate(jobs) if j.get('rate_role')=='candidate'][:2]
    def submit(i):
        with lock:return cal.admit(i,i,0)[0]
    with ThreadPoolExecutor(max_workers=2) as pool:
        result=Counter(pool.map(submit,ids))
    assert result=={'installed':1,'whole_budget':1}
