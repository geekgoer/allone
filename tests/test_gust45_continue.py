from pathlib import Path

import pytest

from controller_architecture_study.airsim_command_timing.elastic45_report import ordered_check
from controller_architecture_study.airsim_command_timing.fullroute_plan import route
from controller_architecture_study.airsim_command_timing.gust45_audit import (
    compare, interaction, lower_tail, runtime_checks, start_comparison, wind_layers)
from controller_architecture_study.airsim_command_timing.gust45_continue import formal_rows, registered_run


def test_zero_triggers_still_freezes_all_core_positions(monkeypatch):
    import controller_architecture_study.airsim_command_timing.gust45_continue as run

    monkeypatch.setattr(run,'fixed',lambda *_:(None,None,{'feasible':True}))
    monkeypatch.setattr(run,'route_jobs',lambda *_:[])
    monkeypatch.setattr(run,'admitted',lambda *_:{'feasible':True})
    c=dict(vehicles=[f'Drone{i}' for i in range(1,46)],gate_times=[[3,9,10,19]]*45)
    scenes=dict(holdout=[dict(case=c,band=0,sign=1,shift=0,gust_first=b) for b in (0,1,1,0,0,1)])
    rows,_=formal_rows(scenes,{},['156'],None,{},1800,0)
    assert len(rows)==36 and all(r['batch']=='core' for r in rows)
    assert [r['arm'] for r in rows[:6]]==['A','B','C2','C2','B','A']
    assert all(r['case']['resume_lead_ms']==22 for r in rows)
    rows,_=formal_rows(scenes,{},['156'],'170',{},1800,6)
    assert len(rows)==54 and rows[36]['batch']=='cost'
    assert all('wind' not in r['case'] and 'targets' not in r['case'] for r in rows)


def test_identity_is_opaque_and_interrupted_first_runs_are_preserved(tmp_path):
    touched=[]
    def execute(nonce):
        touched.append(nonce)
        return {'finished':True, 'timing':True}
    r=dict(id='formal_01_gust_B',batch='core',order=1)
    assert registered_run(tmp_path,r,execute)['finished']
    registered_run(tmp_path,r,execute)
    assert len(touched)==1 and len(touched[0])==32 and 'gust' not in touched[0]
    folder=tmp_path/'formal_02_gust_B';folder.mkdir();(folder/'board.log').write_text('first')
    r2=dict(r,id=folder.name,order=2)
    assert not registered_run(tmp_path,r2,execute)['finished']
    assert (folder/'board.log').read_text()=='first' and len(touched)==1


def test_wind_after_adoption_and_using_wind_after_state_are_distinct():
    onset={'call_ms':100,'return_ms':105}
    proposal=dict(sample_ns=96_000_000,sample_latest_ns=98_000_000,visible_ns=103_000_000)
    r=wind_layers(proposal,110_000_000,135,onset,1_200_000)
    assert r['after_wind'] and r['sample_relation']=='before' and not r['postwind_state']
    r=wind_layers(dict(proposal,sample_ns=102_000_000,sample_latest_ns=106_000_000),110_000_000,135,onset,1_200_000)
    assert r['sample_relation']=='uncertain' and not r['postwind_state']
    r=wind_layers(dict(proposal,sample_ns=107_000_000,sample_latest_ns=108_000_000,visible_ns=109_000_000),
                  110_000_000,135,onset,1_200_000)
    assert r['sample_relation']=='after' and r['postwind_state']


def test_longitudinal_pair_failure_remains_label_and_main_keeps_net_clearance(tmp_path):
    a={f'Drone{i}':dict(position=[0.,0.,-3.],velocity=[5.,0.,0.],quaternion=[1.,0.,0.,0.]) for i in range(1,46)}
    b={v:dict(s,position=[.055,0.,-3.]) for v,s in a.items()}
    assert not start_comparison(a,b)['pass_'] and start_comparison(a,b)['longitudinal_only']==45
    start=dict(wind=dict(valid=True,steps=[{'return_ms':100}]),finished=True,clock_consistent=True,
               target_after=True,dpu_us=5000,min_cm=12.,bend_cm=None,target_min=9.,target_deltas={})
    p=compare(tmp_path,'A','B',dict(start,initial=a),dict(start,initial=b,min_cm=12.5,target_min=10.))
    assert p['main'] and not p['strict'] and p['deltas']['bend_cm'] is None and p['deltas']['min_cm']==.5
    q=dict(p,deltas=dict(p['deltas'],target_min=2.))
    r=interaction(p,q,[start_comparison(a,b),start_comparison(a,b)])
    assert r['delta_cm']==1 and r['strict_delta_cm'] is None


def test_five_percent_uses_nine_distinct_gates_and_requires_all_180():
    rows=[dict(vehicle=str(i//4),gate=i%4+1,cm=i+1.) for i in range(180)]
    assert lower_tail(rows)==5.
    assert lower_tail(rows[:-1]) is None


def test_independent_c2_validation_activates_valid_state_rejects_stale_and_preserves_B():
    layout=route([])
    case=dict(layouts=[layout],rate_elastic=dict(gust_enable=True,require_growth=True))
    jobs=[dict(vehicle='Drone1',release_ms=r) for r in (0,90,180)]
    jobs[1].update(optional=True,rate_bound_m=.04,rate_gate=2)
    p=dict(anchor=1,state_tag=1,sample_ns=8_000_000,sample_latest_ns=9_000_000,visible_ns=10_000_000,
           forecast_release_ns=180_000_000,position=[.04,.02,-3.],velocity=[5.,.5,0.],
           ey_m=.02,predicted_ey_m=.106,gain=(.106-.04)/2.03)
    group=dict(started_ns=35_000_000,frozen_ns=35_000_000,eligible=[2],elapsed_us=19)
    row=dict(jobs[1],tag=2,worker=0,release_ns=90_000_000,rate_proposal=p,rate_group=group,
             rate_selection='installed',rate_check=dict(cursor=2,begin_us=35000,checked=2,end=3,commit_ns=35_020_000))
    requests=[dict(jobs[0],tag=1),row,dict(jobs[2],tag=3)]
    raw=dict(server_origin_ns=0,trial_id='synthetic C2 audit fixture',requests=requests)
    profile=dict(costs={'16':dict(api_us=2030,service_us=2047)})
    assert runtime_checks(jobs,case,raw,profile)['full_checks'][0]['full_failure'] is None
    group['started_ns']=55_000_000
    with pytest.raises(ValueError,match='state unavailable'):
        runtime_checks(jobs,case,raw,profile)
    group['eligible']=[];row['rate_selection']='state_missing_or_stale';row.pop('rate_check')
    assert runtime_checks(jobs,case,raw,profile)['full_checks']==[]
    case['rate_elastic']['gust_enable']=False
    group.update(eligible=[2],started_ns=35_000_000);row['rate_selection']='shadow_request'
    assert runtime_checks(jobs,case,raw,profile)['full_checks']==[]
    assert ordered_check([True,False,True],[0,0,0],1,0,0,2127)==3
