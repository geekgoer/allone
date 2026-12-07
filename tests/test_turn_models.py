from controller_architecture_study.airsim_command_timing import run_turn_models as experiment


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
