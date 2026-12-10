"""Score the same spatial interval for every update rate."""

import numpy as np

from environment import Gate
from gate_route import segment_gate_crossing
from .fullroute_plan import SPEED, reference
from .run_single_dnn_actions import BODY, HEIGHT, THICKNESS
from .run_single_period_contrast import MS


START_M, END_M = 3.936, 8.736
GRID_M = START_M + (np.arange(480) + .5) * .01
MAX_GAP_MS = 50


def equivalent_cm(error_cm):
    return float(np.mean(np.abs(error_cm)**4)**.25)


def spatial_score(track, origin, layout, start_m=START_M, end_m=None):
    if len(track) < 2:
        return dict(gap='missing_trajectory')
    xyz = np.asarray([p['position'] for p in track], dtype=float)
    time = np.asarray([p['host_ns'] - origin for p in track], dtype=float)/MS
    if not np.isfinite(xyz).all():
        return dict(gap='nonfinite_position')
    if np.any(np.diff(time) <= 0):
        return dict(gap='nonmonotonic_timestamp')
    x = xyz[:,0]

    def first_forward(target):
        return next((i for i in range(len(x)-1) if x[i] < target <= x[i+1]), None)

    if end_m is None:
        end_m = start_m+(END_M-START_M)
        grid_m = start_m+(GRID_M-START_M)
    else:
        grid_m = start_m+(np.arange(len(GRID_M))+.5)*(end_m-start_m)/len(GRID_M)
    entry, exit = first_forward(start_m), first_forward(end_m)
    if entry is None or exit is None or entry > exit:
        return dict(gap='incomplete_spatial_interval',entered=entry is not None)
    gaps = np.diff(time[entry:exit+2])
    if max(gaps) > MAX_GAP_MS:
        return dict(gap='sampling_gap',max_gap_ms=float(max(gaps)))
    grid = np.r_[start_m,grid_m,end_m]
    for a,b in zip(x[entry:exit+1],x[entry+1:exit+2]):
        if a>b and np.searchsorted(grid,a,side='right')>np.searchsorted(grid,b,side='right'):
            return dict(gap='backward_recrossing')
    idx = np.asarray([first_forward(target) for target in grid])
    fraction = (grid-x[idx])/(x[idx+1]-x[idx])
    interpolated = xyz[idx] + fraction[:,None]*(xyz[idx+1]-xyz[idx])
    when = time[idx] + fraction*(time[idx+1]-time[idx])
    forward=reference(layout,0.,1)[0]
    zero=reference(layout,0.)[0]
    ref = np.asarray([reference(layout, (v-zero)/forward) for v in grid_m])
    error = 100*(interpolated[1:-1,1:]-ref[:,1:])
    return dict(equivalent_cm=equivalent_cm(error[:,0]),mean_cm=float(np.mean(abs(error[:,0]))),
                peak_cm=float(max(abs(error[:,0]))),max_height_cm=float(max(abs(error[:,1]))),
                entry_ms=float(when[0]),exit_ms=float(when[-1]),duration_ms=float(when[-1]-when[0]),
                max_gap_ms=float(max(gaps)),points=len(GRID_M))


def virtual_margin(track, width):
    gate = Gate(1,[6.336,.68,-3.],[1.,0.,0.,0.])
    for a,b in zip(track,track[1:]):
        if not a['position'][0] < 6.336 <= b['position'][0]:
            continue
        crossing = segment_gate_crossing(a['position'],b['position'],gate)
        if crossing is not None:
            return 100*(min((width-THICKNESS)/2-abs(crossing.lateral_offset),
                            (HEIGHT-THICKNESS)/2-abs(crossing.vertical_offset))-BODY)
    return None
