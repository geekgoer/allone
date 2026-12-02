"""Regression checks for the frozen calendars and failure denominators."""

import numpy as np
import pytest

from controller_architecture_study.airsim_command_timing.fullroute_plan import (
    calendar, check_scene, reference, scene, write_json,
)
from controller_architecture_study.airsim_command_timing.run_central_admission import VEHICLES
from controller_architecture_study.airsim_command_timing.run_fullroute import summarize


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
