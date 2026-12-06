from copy import deepcopy

from controller_architecture_study.airsim_command_timing.run_whole_bend_rate import (
    BEGIN, END, MS, RATES, ROUTES, calendars, errors, score, summarize, timing, validate_calendar,
)
from controller_architecture_study.airsim_command_timing.run_single_period_contrast import plan_route


def test_nested_window_and_static_timing_bounds():
    checks=validate_calendar(calendars())
    assert [checks[str(t)]['tasks'] for t in RATES]==[35,50,80]
    assert [checks[str(t)]['window'] for t in RATES]==[15,30,60]
    assert checks['200']['hold_upper_ms']==228
    assert checks['50']['min_nominal_gap_after_task_ms']==5


def test_time_weighted_error_includes_endpoints_and_refuses_gap():
    track=[dict(host_ns=t*MS,position=[t*.0016,.01+(t-BEGIN)*.00001,-3])
           for t in range(BEGIN-10,END+30,25)]
    r=errors(track,0,plan_route(0)['layout'])
    assert abs(r['mean_cm']-2.5)<1e-8 and abs(r['peak_cm']-4)<1e-8 and abs(r['progress_m']-4.8)<1e-8
    r=errors(track[:20]+track[25:],0,plan_route(0)['layout'])
    assert r['gap']=='nonmonotonic_or_sampling_gap'
    assert 'gap' in errors(track[1:],0,plan_route(0)['layout'])


def test_timing_counts_uncertain_gate_and_conservative_hold():
    def row(t,at):
        return dict(release_ns=t*MS,adoption_upper_ns=at*MS,sample_server_ns=(t+3)*MS,
                    adopt_server_ns=at*MS,status='adopted')
    rows=[row(2340,2360),row(BEGIN,2484),row(BEGIN+200,2684),row(END,5483)]
    result=timing(rows,2*MS,dict(lo_ns=2683*MS,hi_ns=2690*MS))
    assert result['window_before_gate']==1 and result['gate_boundary_uncertain']==1
    assert result['intervals'][0]['upper_ms']==126
    assert result['max_hold_interval_ms']>240
    assert result['actual_in_window']==2


def test_development_gate_keeps_bad_or_unmatched_trials_in_counts():
    state=dict(position=[0,0,0],velocity=[0,0,0],quaternion=[1,0,0,0])
    runs={f'{k:02}_{lane}_{rate}':dict(pre_state=deepcopy(state),prior_version=14,timing_ok=True,
          collision=[],missed_gate=False,margin_cm=40,route=lane,rate_ms=rate,
          trajectory=dict(mean_cm=(4 if rate==200 else 2) if lane=='bend_1500' else 1),
          window_dpu_us=(200000//rate)) for k in range(1,4) for lane in ROUTES for rate in RATES}
    result=summarize(runs,RATES)
    assert result['advance'] and result['primary_comparable_blocks']==3
    assert result['contrasts']['200_to_100']['blocks'][0]['interaction_cm_per_extra_dpu_ms']==2
    runs['02_straight_100']['pre_state']['position'][0]=.036
    runs['03_bend_1500_100']['collision']=['gate']
    result=summarize(runs,RATES)
    assert result['attempts']==18 and result['contacts']==1 and result['primary_comparable_blocks']==1
    assert not result['advance'] and not result['primary_no_added_flight_failure']


def test_score_checks_live_model_and_includes_restored_tail():
    plan=dict(calendars=calendars(),routes={'straight':plan_route(0)},geometry=dict(body_m=.525))
    for rate in RATES:
        rows=[dict(tag=i+1,vehicle='Drone1',status='adopted',model=5,inferred_model=5,dpu_done_ns=(j+4)*MS,
                   sample_adopted_id=i,dpu_run_us=76,sample_server_ns=(j+3)*MS,release_ns=j*MS,
                   actual_release_ns=j*MS,command_send_ns=(j+20)*MS,adopt_server_ns=(j+22)*MS,
                   adoption_upper_ns=(j+22)*MS,cutoff_ns=(j+38)*MS)
              for i,job in enumerate(plan['calendars'][str(rate)]) for j in [job['release_ms']]]
        track=[dict(host_ns=t*MS,host_begin_ns=t*MS-1000,host_end_ns=t*MS+1000,sim_ns=t*MS,
                    position=[.0016*t,.01,-3],velocity=[1.6,0,0],quaternion=[1,0,0,0])
               for t in range(0,6421,20)]
        raw=dict(requests=rows,trace=track,planned_jobs=plan['calendars'][str(rate)],server_origin_ns=0,
                 clock_offset_ns=[0,MS],clock_consistent=True,metrics=dict(contacts=[],gate_body_margin_m=.49))
        measured=score(raw,plan,'straight',rate)
        assert measured['timing_ok'] and measured['prior_version']==14
        assert measured['window_inferred']==3000//rate and measured['window_rate_hz']==1000/rate
        assert measured['timing']['window_before_gate']==2000//rate
        rows[-1]['inferred_model']=11
        assert not score(raw,plan,'straight',rate)['timing_ok']
