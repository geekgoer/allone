from controller_architecture_study.airsim_command_timing.replay_fullroute_actions import (
    Candidate, choose, controller_view,
)
from controller_architecture_study.airsim_command_timing import exit_period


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


def synthetic_recovery():
    anchor=7140
    def job(name,t,i):
        return dict(vehicle=name,release_ms=t,period_ms=180,priority=i,model=5,segment=2)
    jobs=[job('Drone1',t,0) for t in (7140,7320,7500,7680)]
    jobs.extend(job('Drone2',t,1) for t in (7245,7425,7605))
    jobs.extend(job('Drone3',t,2) for t in (7290,7470,7650))
    jobs.sort(key=lambda row: row['release_ms'])
    _,calendar=exit_period.comparison(jobs,'Drone1',anchor)
    packet=dict(known_ms=7169,sample_ms=7168,version=1,known_version=1,adopt_ms=7152,y_m=.12)
    evidence=[dict(source='synthetic',context=[180,135,5,540,'recovery','Drone1',anchor],
                   admitted=True,state=dict(y_m=[.1,.2]),gain_cm=[3,0,0],uncertainty_cm=[.2,.1,.1],
                   baseline_cm=[4,7,8],noise_cm=1.30)]
    completed={('Drone1',anchor)}
    ledger=exit_period.cost_account(jobs,7170,completed,110,{5:100})
    args=dict(now=7170,anchor=anchor,target='Drone1',target_obs=packet,peers=[packet,packet],
              evidence=evidence,calendar=calendar,ledger=ledger,budget=1200,version_after=[1,1,1])
    blocked_jobs=[job('Drone1',t,0) for t in (7140,7320,7500,7680)]
    blocked_jobs.extend(job('Drone3',t,2) for t in (7271,7285,7299,7313))
    blocked_jobs.sort(key=lambda row: row['release_ms'])
    _,blocked=exit_period.comparison(blocked_jobs,'Drone1',anchor)
    variations=dict(gap={},stale=dict(peers=[dict(packet,sample_ms=7120),packet]),
                    clash=dict(calendar=blocked),budget=dict(budget=1050),late=dict(submit=7275),
                    changed=dict(version_after=[1,1,2]),no_evidence=dict(evidence=[]),
                    expired=dict(target_obs=dict(packet,adopt_lower_ms=7010)),
                    new_cost=dict(ledger_after=dict(ledger,completed_us=250)),
                    stale_at_commit=dict(peers=[dict(packet,sample_ms=7135,adopt_ms=7120),packet]),
                    fresh_at_commit=dict(target_obs=dict(packet,sample_ms=7137,adopt_ms=7120),evidence=evidence[0]))
    return {k:exit_period.select(**(args|v)) for k,v in variations.items()}


def test_recovery_selection_synthetic_positive_and_each_independent_veto():
    result=synthetic_recovery()
    assert result['gap']['calendar']['peer_before']==result['gap']['calendar']['peer_after']
    assert result['gap']['ledger']==dict(completed_us=110,committed_us=0,remaining_us=900)
    assert result['clash']['calendar']['job']==('Drone1',7275)
    assert {x['job'][0] for x in result['clash']['calendar']['conflicts']}=={'Drone3'}
    assert {name:r['reason'] for name,r in result.items()}==dict(
        gap='install',stale='state_stale_or_unmatched',clash='path_or_hold_deadline',
        budget='extra_budget',late='commit_late',changed='version_changed',no_evidence='no_matching_effect',
        expired='observed_hold_deadline',new_cost='extra_budget',
        stale_at_commit='state_expired_at_submit',fresh_at_commit='install')
    assert result['stale_at_commit']['state_valid']==[True,True,True]
    assert result['stale_at_commit']['state_valid_at_submit']==[True,False,True]


def test_dpu_ledger_does_not_double_count_a_released_job():
    jobs=[dict(vehicle='Drone1',release_ms=t,model=5) for t in (0,40,80)]
    assert exit_period.cost_account(jobs,50,{('Drone1',0)},140,{5:100})==dict(
        completed_us=140,committed_us=100,remaining_us=100)
