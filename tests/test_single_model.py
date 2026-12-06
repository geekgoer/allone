from copy import deepcopy

from controller_architecture_study.airsim_command_timing.run_single_model import calendars, compare_pair


def test_model_calendars_share_all_releases_and_restore_model_five():
    tables=calendars(list(range(0,5401,180)))
    old,new=tables['baseline'],tables['swap']
    assert len(old)==len(new)==31
    assert [(a['release_ms'],a['model'],b['model']) for a,b in zip(old,new) if a!=b]==[(3780,5,11)]
    assert new[22]=={'release_ms':3960,'model':5}


def test_model_pair_vetoes_rejection_missing_receipt_late_inference_or_skew():
    state=dict(position=[0,0,0],velocity=[0,0,0],quaternion=[1,0,0,0])
    old=dict(pre_state=state,common_prior=True,schedule_ok=True,clock_ok=True,planned=31,adopted=31,
             target=dict(status='adopted',tag=22,model=5,sample_version=21,receipt_ms=3805,
                         gate_relation='before',dpu_done_ms=3784,
                         sample_interval_ms=[3781,3782],adopt_interval_ms=[3801,3802],dpu_us=80),
             successor=dict(status='adopted',tag=23,model=5),motion=dict(growth_cm=10),
             clearance_cm=40,contacts=[],dpu_us=2350)
    new=deepcopy(old)
    new['target']['model']=11
    assert compare_pair(old,new)['eligible']
    for scope,change,reason in (
        ('target',dict(status='inference_rejected_or_late',dpu_status=2),'target_input_or_inference_rejected'),
        ('target',dict(receipt_ms=None),'target_adoption_unconfirmed'),
        ('target',dict(dpu_done_ms=3800.1),'target_missed_send_alignment'),
        ('target',dict(adopt_interval_ms=[3805,3806.1]),'adopt_time_unmatched'),
        ('target',dict(sample_interval_ms=[3785,3786.1]),'sample_time_unmatched'),
        ('successor',dict(model=11),'incomplete_or_successor_not_restored'),
    ):
        broken=deepcopy(new)
        broken[scope].update(change)
        result=compare_pair(old,broken)
        assert not result['eligible'] and reason in result['reasons']
