from controller_architecture_study.airsim_command_timing.joint18_catalog import pareto, phase
from controller_architecture_study.airsim_command_timing.joint18_replay import (
    Booking, Calendar, Job, choose, quality_guard, segment_options, status_view,
)


def test_cost_frontier_and_phase():
    assert pareto([(90,.035,5),(120,.01,9),(140,.015,10),(300,.005,11)])==[5,9,11]
    assert [phase(t,[(4,7)]) for t in (3,4,5.5,7.4,7.5)]==['straight','entry','exit','exit','straight']


def test_overlap_propagates_and_keeps_unaffected_bookings():
    jobs=[Job(i,v,r,r+60000,5,100) for i,(v,r) in enumerate(
          (('a',10000),('b',24000),('c',38000),('d',90000)))]
    cal=Calendar(jobs)
    assert cal.base_error is None
    alt=Job(0,'a',10000,70000,11,9000)
    patches,impact,failure=cal.propose({0:alt},None,0,{})
    assert failure is None and impact=={0,1,2}
    assert cal.verify(patches,full=True) is None
    assert patches[1].start==patches[0].end and patches[2].start==patches[1].end
    assert 3 not in patches
    assert cal.propose({0:alt},None,0,{},locked=(1,))[2]==['published_or_commit_window']


def test_edit_protects_next_same_vehicle_hold():
    cal=Calendar([Job(0,'a',60000,130000,5,100),Job(1,'a',280000,335000,5,100)])
    alt=Job(0,'a',20000,130000,5,100)
    patches,impact,failure=cal.propose({0:alt},None,0,{})
    assert impact=={0} and failure==['hold_bridge',1]
    assert cal.verify(patches,full=True)==failure


def test_future_ack_does_not_make_snapshot_valid():
    row=dict(position=[1,0,0],velocity=[1.6,0,0],sample_server_ns=100_000_000,sample_adopted_id=4,tag=5)
    events=[(90_000_000,4,'Drone1',dict(tag=4)),(103_000_000,1,'Drone1',row),
            (106_000_000,0,'Drone1',dict(tag=4))]
    raw=dict(server_origin_ns=0,clock_offset_ns=[0,1_000_000])
    layout=dict(duration=5,segments=[dict(start_time=0,duration=5,
                      coefficients=[[0,1.6,0,0,0,0],[0]*6,[-3,0,0,0,0,0]])])
    old=status_view(events,raw,104_000_000,'Drone1',layout,[])
    assert not old['valid'] and old['ps_known_tag'] is None
    assert status_view(events,raw,106_000_000,'Drone1',layout,[])['valid']
    assert not status_view(events,raw,140_000_000,'Drone1',layout,[])['valid']


def test_quality_and_segmentation_gate():
    assert quality_guard({'a':dict(gain_cm=2,margin_cm=0)},['a','b'],0)==('physical_effect_unverified',None)
    assert quality_guard({'a':dict(gain_cm=2,margin_cm=-1.4)},['a'],0)==('peer_or_margin_loss',None)
    assert quality_guard({'a':dict(gain_cm=2,margin_cm=.1)},['a'],1)==('ready_to_revalidate',2)
    assert choose([dict(action='c',decision='ready_to_revalidate',gain_cm=2,extra_us=3)])=='c'
    s=segment_options(0,900,2550,3300,1312,587,755,1312,11)
    assert not s['whole']['feasible'] and not s['defer']['feasible'] and s['reserved_boundary']['feasible']
    assert segment_options(0,900,2550,3300,1312,587,755,1312,13)=={}
