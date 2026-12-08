"""Explain the spatial score and physical crossing for the paired first hard bend."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gate_route import segment_gate_crossing
from .fullroute_plan import SPEED, gates, reference
from .run_fullroute import read
from .turn_score import equivalent_cm


def plot(root, output):
    plan = read(root / 'window_freeze.json')
    summary = read(root / 'window_summary.json')
    case = plan['case']
    layout = case['layouts'][0]
    start = plan['graded_start_s'] * SPEED
    target = next(w for w in plan['score_windows'] if w['start_s'] == plan['graded_start_s'])
    gate = list(gates(case, 0))[target['gate']]
    grid = start + (np.arange(480) + 0.5) * .01
    ref = np.array([reference(layout, x/SPEED)[1] for x in grid])
    pairs = [row['block'] for row in summary['contrasts'] if row['paired']]
    fig, axes = plt.subplots(2, len(pairs), figsize=(10, 6.2), sharex=True,
                             sharey='row', squeeze=False)
    styles = [('keep', '180 ms', '#0072B2', '-', 'o'), ('fast', '100 ms', '#AB4600', '--', 's')]
    for col, block in enumerate(pairs):
        path_ax, error_ax = axes[:, col]
        path_ax.plot(grid-start, ref*100, ':', color='#34383D', lw=2, label='参考路线')
        path_ax.scatter(gate.center[0]-start, gate.center[1]*100, marker='D',
                        s=28, color='#34383D', label='门中心', zorder=4)
        path_ax.set_title(f'第 {block} 对', loc='left')
        for arm, label, color, ls, marker in styles:
            name = f'{block:02d}_{arm}'
            trace = read(root / 'window' / name / 'tracks.json')['Drone1']
            pos = np.array([row['position'] for row in trace])
            mask = (pos[:, 0] > start-.2) & (pos[:, 0] < grid[-1]+.2)
            bend = pos[mask]
            assert np.all(np.diff(bend[:, 0]) > 0)
            y = np.interp(grid, bend[:, 0], bend[:, 1])
            err = 100*(y-ref)
            score = equivalent_cm(err)
            reported = next(w for w in summary['records'][name]['segments']
                            if w['start_s'] == target['start_s'])
            assert abs(score-reported['equivalent_cm']) < 1e-6
            hit = next(c for a,b in zip(bend, bend[1:]) if (c := segment_gate_crossing(a,b,gate)))
            x_gate = hit.point[0]
            path_ax.plot(grid-start, y*100, ls, color=color, lw=2, label=label)
            path_ax.scatter(x_gate-start, hit.point[1]*100, marker=marker, color=color, s=27, zorder=5)
            error_ax.plot(grid-start, err, ls, color=color, lw=2)
            error_ax.scatter(x_gate-start, (hit.point[1]-reference(layout,x_gate/SPEED)[1])*100,
                             marker=marker, color=color, s=27, zorder=5)
        for ax in (path_ax, error_ax):
            ax.axvline(grid[np.argmax(ref)]-start, color='#A8A8A8', lw=.8, zorder=0)
            ax.grid(axis='y', alpha=.18)
            ax.spines[['top','right']].set_visible(False)
        error_ax.axhline(0, color='#747474', lw=.8)
        error_ax.set_xlabel('沿前进方向距弯起点（米）')
        error_ax.set_xlim(0,4.8)
    axes[0,0].set_ylabel('横向位置（厘米）')
    axes[1,0].set_ylabel('相对参考线的横向偏差（厘米）')
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(.5,.94))
    fig.suptitle('同一困难弯中，贴近弯顶与居中穿门发生在两个位置', fontsize=15)
    fig.subplots_adjust(top=.81, bottom=.18, hspace=.18, wspace=.12, left=.095, right=.98)
    fig.text(.095,.038,'灰竖线为参考弯顶，圆点和方点为两种周期的实门交点。下图零线表示恰好贴线。\n'
             '模型均为 9。第 2 对的保持组中断，图中呈现全部两对完整配对。', fontsize=9)
    fig.savefig(output, dpi=170, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],
                         'axes.unicode_minus':False})
    plot(args.root, args.output)
