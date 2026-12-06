"""Show each pair on the same tracking-error axis, using saved raw traces."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt

from .run_exit_period import aligned_state
from .run_fullroute import read
from .run_single_insert import GRID, INSERT, MS, OBSERVE, lateral_cm


def plot(root, model=False):
    plan=read(root/'freeze/protocol.json')
    report=read(root/'comparison.json')
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
    fig,axes=plt.subplots(3,1,sharex=True,sharey=True,figsize=(10,9),layout='constrained')
    times=range(3580,4661,10)
    if model:
        from .run_single_model import TARGET, OBSERVE as observe
        action=TARGET
        lanes={'baseline':('第 22 条用模型 5','#0072B2','-'),'swap':('第 22 条用模型 11','#D55E00','--')}
    else:
        action,observe=INSERT,OBSERVE
        lanes={'baseline':('默认 180 ms','#0072B2','-'),'insert':('额外一条','#D55E00','--')}
    grid=plan['grid_ms'] if model else GRID
    for pair,ax in zip(report['pairs'],axes):
        n=pair['pair']
        ax.axvspan(grid[0]/1000,grid[-1]/1000,color='.88',alpha=.45,label='计算偏差增长量的窗口')
        ax.axvline(observe/1000,color='.55',ls=':',lw=1,label='配对时刻')
        for arm,(label,color,line) in lanes.items():
            key=f'{n:02}_{arm}'
            path=root/'formal'/f'{key}.json'
            if not path.is_file():
                ax.text(.03,.9 if arm=='baseline' else .8,f'{label} 缺失',transform=ax.transAxes,color=color)
                continue
            r=report['runs'][key]
            raw=read(path)
            origin=raw['server_origin_ns']
            points=[aligned_state(raw['trace'],origin+t*MS,float('inf'),50*MS) for t in times]
            errors=[lateral_cm(p['position'],plan['route']['layout']) if p else None for p in points]
            ax.plot([t/1000 for t in times],errors,color=color,ls=line,label=label)
            gate=r['crossing_ms'] if model else (r['gate_times_ms'] or {}).get('estimate_ms')
            if gate is not None:
                ax.axvline(gate/1000,color=color,ls=':',lw=1.2,
                           label='各自穿门' if arm=='baseline' else None)
            adopted=(r['target' if model else 'insert'] or {}).get('adoption_upper_ms')
            if adopted is not None:
                ax.axvline(adopted/1000,color=color,lw=1.3,ls=line,
                           label=('各自采用第 22 条' if model else '额外命令采用')
                                 if arm==('baseline' if model else 'insert') else None)
        ax.set(title=f"区组 {n} · {'可比' if pair['eligible'] else '不可比或执行不完整'}",ylabel='绝对横偏（cm）')
        ax.spines[['top','right']].set_visible(False)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,ncols=3,loc='outside upper center')
    label='比较的发布' if model else '额外发布'
    axes[-1].set(xlabel=f'航程时间（秒），{label}在 {action/1000:.3f} 秒',xlim=(3.58,4.66))
    fig.savefig(root/'paired_drift.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    plot(Path(sys.argv[1]),'--model' in sys.argv[2:])
