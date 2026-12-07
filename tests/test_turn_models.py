from controller_architecture_study.airsim_command_timing import run_turn_models as experiment
from controller_architecture_study.airsim_command_timing import repeat_bend_models as repeat


def test_model_tables_change_only_the_30_window_slots():
    tables=experiment.tables()
    baseline=tables['5']
    assert len(baseline)==50 and all(r['model']==5 for r in baseline)
    for model in (13,11):
        other=tables[str(model)]
        assert [r['release_ms'] for r in other]==[r['release_ms'] for r in baseline]
        assert [r['release_ms'] for a,r in zip(baseline,other) if a!=r]==list(range(2460,5460,100))
        assert all(r['model']==model for r in other[14:44])


def test_summary_preserves_pair_denominators_and_margin_sign():
    s=dict(position=[0,0,0],velocity=[0,0,0],quaternion=[1,0,0,0])
    good=dict(pre_state=s,prior_version=14,delivery_ok=True,flight_ok=True)
    runs={}
    for i in (1,2,3):
        for lane in experiment.ROUTES:
            for model,err,margin,cost in ((5,12,40,2250),(13,10,39,19000),(11,13,42,36000)):
                runs[f'{i:02}_{lane}_{model}']=dict(good,space=dict(equivalent_cm=err),
                                                   margin_cm=margin,window_dpu_us=cost)
    runs['02_bend_1500_13']=dict(failure='sample timeout')
    v=experiment.comparison(runs)['comparisons']
    assert v['bend_1500_5_to_13']['eligible']==2 and v['bend_1500_5_to_13']['attempted']==3
    assert v['bend_1500_5_to_13']['medians']==dict(gain_cm=2,delta_dpu_ms=16.75,margin_change_cm=-1)
    assert v['straight_5_to_11']['medians']['gain_cm']==-1


def test_repeat_uses_two_joint_passes_and_preserves_margin_risk():
    state=dict(position=[0,0,0],velocity=[0,0,0],quaternion=[1,0,0,0])
    runs={}
    for k in (1,2,3):
        for model,err,margin,cost in ((5,17,40,2300),(11,15,39 if k!=3 else 38,39200)):
            runs[f'{k:02}_{model}']=dict(pre_state=state,prior_version=14,delivery_ok=True,flight_ok=True,
                space=dict(equivalent_cm=err),margin_cm=margin,window_dpu_us=cost,
                window_inferences=[dict(dpu_run_us=1)]*30)
    score=repeat.summarize(runs,1.,1.30)
    assert score['decision']=='candidate' and score['joint_pass']==2 and score['margin_risks']==[3]
    assert score['pairs'][0]['extra_dpu_per_command_ms']==1.23
    runs['02_5']=runs['03_5']=dict(failure='lost connection')
    score=repeat.summarize(runs,1.,1.30)
    assert score['decision']=='insufficient_pairs' and score['counts']['attempted']==6


def test_repeat_separates_actual_adoption_from_missing_ps_receipt():
    raw=dict(clock_offset_ns=[10,2000010],server_origin_ns=5000000,requests=[
        dict(model=11,inferred_model=11,cutoff_ns=25000000,receipt_check_end_ns=60000000)])
    assessment=dict(audit=[dict(ps_status='adoption_unconfirmed',status='adopted_ps_receipt_unconfirmed',
                                server_event=dict(adopted_ns=25000000))])
    failure,=repeat.timed_failures(raw,assessment)
    assert failure['actual_adoption_ps_ms']==[18.,20.]
    assert failure['cutoff_ps_ms']==25 and failure['ps_receipt_ms'] is None
    assert failure['ps_poll_finished_ms']==60 and failure['model']==11
