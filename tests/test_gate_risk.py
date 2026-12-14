import pytest

from controller_architecture_study.airsim_command_timing.gate_risk import clearance, features, gate_frame, offset, truth
from controller_architecture_study.airsim_command_timing.gate_risk_audit import audited_edits
from controller_architecture_study.airsim_command_timing.gate_risk_formal import risk_grid


def geometry():
    layout = dict(duration=3., segments=[dict(start_time=0., duration=3.,
        coefficients=[[0.,5.],[0.,0.],[-3.,0.]])])
    return dict(layouts=[layout], gate_times=[[.2,1.5,2.8]], vehicles=['Drone1'],
                shape='single', width_m=2.15, height_m=2.65, bar_m=.15,
                body_plus_margin_m=.5)


def test_gate_prediction_preserves_sign_and_distinguishes_returning():
    case = geometry()
    frame = gate_frame(case,0,2)
    layout = case['layouts'][0]
    out = features(layout,frame,[5.,.10,-2.95],[5.,.12,0.])
    back = features(layout,frame,[5.,.10,-2.95],[5.,-.12,0.])
    assert out['tau_s']==pytest.approx(.5)
    assert offset(out,'current',{})==offset(back,'current',{})
    assert offset(out,'coast',{})[0]==pytest.approx(.16)
    assert offset(back,'coast',{})[0]==pytest.approx(.04)
    row=out|dict(body_m=.5)
    assert clearance(row,.16,-.05)==pytest.approx((.34,1))
    assert clearance(row,-.16,-.05)==pytest.approx((.34,0))


def test_gate_truth_interpolates_physical_plane_and_excludes_gaps():
    frame = gate_frame(geometry(),0,2)
    p=[dict(host_ns=1_000_000,position=[7.4,.1,-3.]),
       dict(host_ns=21_000_000,position=[7.6,.2,-3.])]
    assert truth(p,1_000_000,frame)==pytest.approx((.15,0.,.01))
    p[1]['host_ns']=75_000_000
    assert truth(p,1_000_000,frame) is None


def test_optional_calendar_identifies_only_new_time():
    jobs=[dict(vehicle='Drone1',release_ms=t,model=16,priority=0,period_ms=180,segment=0)
          for t in (360,540,720)]
    off=risk_grid(geometry(),jobs,dict(enable=False))
    assert off==jobs
    enabled=risk_grid(geometry(),jobs,dict(enable=True))
    assert [r['release_ms'] for r in enabled if not r.get('optional')]==[360,540,720]
    j=next(r for r in enabled if r['release_ms']==540)
    opt=j['risk_window']
    assert enabled[opt['mid']]['release_ms']==630
    assert enabled[opt['second']]['release_ms']==720


def test_full_audit_rejects_installed_unpermitted_or_late_edit():
    first={'vehicle':'Drone1','release_ms':180,'priority':0,'model':16}
    added=first|dict(release_ms=270,optional=True)
    second=first|dict(release_ms=360)
    plan=[first,added,second]
    event=dict(status='installed',selected_action=4,selected_model=3,mid_tag=2,second_tag=3,
               decision_ns=126e6,commit_ns=127e6,cost_after_us=7200,visible_ns=124e6,
               sample_ns=122e6,sample_latest_ns=123e6,freeze_ns=125e6,adopted_ns=8e6,
               local_check=dict(scan=3,cursor=1,at_ns=126e6,begin_us=126000))
    seen=[r|dict(tag=i+1,release_ns=r['release_ms']*1e6,model=3,inferred_model=3,status='adopted')
          for i,r in enumerate(plan)]
    seen[0]['risk_decision']=event
    cost={'16':dict(api_us=2030,service_us=2050),'3':dict(api_us=2400,service_us=2412)}
    result=audited_edits(dict(id='synthetic',jobs=plan),seen,cost)
    assert result['new_calls']==1 and result['model_edits']==3
    assert result['edits'][0]['scan']==3
    event['commit_ns']=181e6
    with pytest.raises(ValueError,match='clock bounds'):
        audited_edits(dict(id='synthetic',jobs=plan),seen,cost)
