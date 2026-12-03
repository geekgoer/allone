"""Regression checks for the frozen calendars and failure denominators."""

import hashlib
import json

import numpy as np
import pytest

from controller_architecture_study.airsim_command_timing.fullroute_plan import (
    calendar, check_scene, freeze_equal_calls, reference, scene, write_calendar, write_json,
)
from controller_architecture_study.airsim_command_timing.run_central_admission import VEHICLES
from controller_architecture_study.airsim_command_timing.run_fullroute import jobs, summarize


def test_freeze_agrees_on_ties_and_preserves_periods():
    case = scene()
    check_scene(case)
    periods = [150, 165, 180]
    fixed = calendar(case, periods)
    assert fixed == calendar(case, periods, 0)
    burst = calendar(case, [180]*3, 135)
    for plane, name in enumerate(VEHICLES):
        assert {r['period_ms'] for r in fixed if r['vehicle']==name} == {periods[plane]}
        assert {r['period_ms'] for r in burst if r['vehicle']==name} == {135, 180}
    assert all((a['release_ms'], a['priority']) < (b['release_ms'], b['priority'])
               for a, b in zip(burst, burst[1:]))


@pytest.mark.parametrize('end,has_board,crossings', [(24,True,18),(12,True,7),(24,False,18)])
def test_route_denominator_with_partial_and_missing_board(tmp_path, end, has_board, crossings):
    case = scene()
    origin = 100_000_000
    rows = calendar(case,[165]*3)
    write_json(tmp_path/'config.json',dict(case=case,jobs=rows,budget_us=44400))
    tracks = {name:[dict(host_ns=origin+int(round(t*1e9)),position=reference(case['layouts'][i],t).tolist(),
                         collision=None) for t in np.arange(-.1,end+.01,.05)]
              for i,name in enumerate(VEHICLES)}
    write_json(tmp_path/'tracks.json',tracks)
    if has_board:
        board_rows=[dict(job,tag=i+1,status='adopted',dpu_run_us=75,dpu_start_ns=job['release_ms']*1_000_000)
                    for i,job in enumerate(rows)]
        write_json(tmp_path/'result.json',dict(server_origin_ns=origin,requests=board_rows,
                                             clock_consistent=True,dpu_us=75*len(rows)))
    result=summarize(tmp_path)
    assert result['total_gates']==18
    assert result['plane_crossings']==crossings
    assert result['planned']==len(rows)
    assert result['qualified']==(end==24 and has_board)
    if not has_board:
        assert result['status']=={'unobserved':len(rows)}
        assert result['dpu_us'] is None


@pytest.mark.parametrize('height_offset,apertures,clear,complete', [(3.,0,0,False),(1.,18,0,True)])
def test_plane_crossing_distinguishes_aperture_and_body(tmp_path,height_offset,apertures,clear,complete):
    case=scene()
    write_json(tmp_path/'config.json',dict(case=case,jobs=[],budget_us=44400))
    tracks={}
    for i,name in enumerate(VEHICLES):
        tracks[name]=[dict(position=(reference(case['layouts'][i],t)+[0,0,height_offset]).tolist(),collision=None)
                      for t in np.arange(0,24.01,.05)]
    write_json(tmp_path/'tracks.json',tracks)
    result=summarize(tmp_path)
    assert result['plane_crossings']==18
    assert result['aperture_crossings']==apertures
    assert result['body_clear_crossings']==clear
    assert result['complete'] is complete


def test_equal_calls_keeps_frozen_b_and_balances_each_aircraft(tmp_path):
    original=tmp_path/'original'
    source=original/'freeze'
    held=original/'heldout'
    source.mkdir(parents=True)
    held.mkdir()
    case=scene()
    write_json(source/'route.json',case)
    b=held/'B_releases.csv'
    write_calendar(b,calendar(case,[180]*3,150))
    write_json(held/'frozen_selection.json',dict(b='b180_150',net_tolerance_m=.013,
               rmse_tolerance_m=.01,spent_tolerance_fraction=.05))
    write_json(source/'sha256.json',{name:hashlib.sha256(p.read_bytes()).hexdigest()
               for name,p in [('route.json',source/'route.json'),('b180_150.csv',b)]})
    new=tmp_path/'new'
    freeze_equal_calls(new,original)
    assert (new/'b180_150.csv').read_bytes()==b.read_bytes()
    for name in ('a172','b180_150'):
        rows=jobs(new/(name+'.csv'))
        assert all(sum(r['vehicle']==v for r in rows)==140 for v in VEHICLES)
        if name=='a172':
            assert {r['period_ms'] for r in rows}=={172}
    matrix=json.loads((new/'matrix.json').read_bytes())
    assert [row[1] for row in matrix]==['a172','b180_150','b180_150','a172']*3
def test_exit_period_matches_common_time_and_rejects_post_cut_data():
    from controller_architecture_study.airsim_command_timing.run_exit_period import aligned_state

    def state(t,x,sign):
        return dict(host_ns=t,host_begin_ns=t-1,host_end_ns=t+1,position=[x,0,0],
                    velocity=[1,0,0],quaternion=[sign,0,0,0],sim_ns=1000+t)
    track=[state(90,0,1),state(110,2,-1)]
    obs=aligned_state(track,100,120,25)
    assert obs['position']==[1,0,0] and obs['quaternion']==[1,0,0,0] and obs['sim_ns']==1100
    assert aligned_state(track,100,110,25) is None
    assert aligned_state(track,100,120,21) is None


def test_exit_period_requires_matching_applied_and_last_sent_version():
    from controller_architecture_study.airsim_command_timing.run_exit_period import matching_packet

    origin=10**9
    raw=dict(server_origin_ns=origin,clock_offset_ns=[0,1000000],
             requests=[dict(vehicle='Drone1',tag=7,command_send_ns=9000000,
                            adopt_server_ns=origin+10000000,receipt_ns=30000000)])
    probe=dict(finished_ns=32000000)
    packet=dict(vehicle='Drone1',valid=True,known_ns=31000000,sample_server_ns=origin+29000000,
                version=7,last_sent_version=7,adopted_server_ns=origin+10000000)
    assert matching_packet(raw,probe,packet,55)
    assert not matching_packet(raw,probe,dict(packet,last_sent_version=8),55)
    assert not matching_packet(raw,probe,packet,32)
