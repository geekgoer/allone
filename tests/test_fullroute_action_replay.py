from controller_architecture_study.airsim_command_timing.replay_fullroute_actions import (
    Candidate, choose, controller_view,
)


def test_receipt_seen_when_delivered_to_ps_and_not_when_applied():
    events=controller_view([dict(vehicle='Drone1',tag=9,adopt_server_ns=10,adoption_upper_ns=11,
        receipt_ns=180,ready_ns=15,dpu_start_ns=20,dpu_done_ns=22,dpu_run_us=2,
        sample_adopted_id=7,position=[0.,0.,0.],velocity=[0.,0.,0.])])
    assert [t for t,kind,*_ in events if kind==0]==[180]
    assert next(e[3]['sample_adopted_id'] for e in events if e[1]==1)==7


def test_selection_checks_peer_budget_and_reserved_windows():
    def candidate(action,cost,start,gains):
        return Candidate(action,'Drone1',cost,start,start+10,(4,7),gains,(0,0))

    options=[
        candidate('expensive',150,10_000_000,(4,0)),
        candidate('peer_loss',0,10_000_000,(4,-2)),
        candidate('clashes',20,20_000_000,(4,0)),
        candidate('too_late',0,2_000_000,(4,0)),
        Candidate('missing','Drone1',20,10_000_000,10_000_010),
        candidate('gain',20,10_000_000,(2,0)),
    ]
    result=choose(options,now=0,used=100,reserved=100,budget=300,noise_cm=1,
                  peer_tolerance_cm=1,device_noise_us=5,protected=[(20_000_000,20_000_020)])
    assert result['action']=='gain'
    assert [row['reason'] for row in result['assessed'][1:]]==[
        'future_budget','peer_quality','outside_reservation','already_released_or_commit_late',
        'effect_or_peer_unknown','feasible']


def test_default_retained_when_value_unknown_and_savings_needs_quality():
    missing=Candidate('unknown','Drone1',-50,10_000_000,11_000_000)
    first=Candidate('save','Drone1',-50,10_000_000,11_000_000,(4,7),(-.2,.4),(.1,.1))
    args=dict(now=0,used=20,reserved=80,budget=100,noise_cm=1,
              peer_tolerance_cm=1,device_noise_us=5)
    assert choose([missing],**args)['action']=='default'
    assert choose([missing,first],**args)['action']=='save'
