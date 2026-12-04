"""Plot the frozen single-aircraft routes and every formal block."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from .fullroute_plan import reference
from .run_fullroute import read
from .run_single_period_contrast import ANCHOR


def plot(root):
    protocol=read(root/'freeze/protocol.json')
    chosen=read(root/'selection.json')['bend'] if (root/'selection.json').is_file() else 'bend_1500'
    summary=read(root/'comparison.json') if (root/'comparison.json').is_file() else None
    colors={'long':'#0072B2','short':'#D55E00'}
    styles={'long':'-','short':'--'}
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
    fig,axes=plt.subplots(2,1,figsize=(10,6),layout='constrained')
    for key,label,color in (('straight','直段','#0072B2'),(chosen,'短弯','#D55E00')):
        plan=protocol['routes'][key]
        points=np.array([reference(plan['layout'],t)[:2] for t in np.linspace(0,5.4,361)])
        axes[0].plot(*points.T,color=color,label=label)
        center=np.array(plan['gate_center'][:2])
        heading=plan['gate_yaw']
        across=np.array([-np.sin(heading),np.cos(heading)])
        bar=np.array([center-across*1.1,center+across*1.1])
        axes[0].plot(*bar.T,color=color,ls=':',alpha=.8)
        axes[0].scatter(*center,color=color,marker='D')
    axes[0].axvline(1.6*ANCHOR/1000,color='.5',ls='--',label='窗口锚点')
    axes[0].set(xlabel='前向位置（m）',ylabel='横向位置（m）',title='单机参考与评分门')
    axes[0].set_aspect('equal',adjustable='datalim')
    axes[0].legend(frameon=False,ncols=3)
    for level,arm in enumerate(('long','short')):
        ticks=[t-ANCHOR for t in protocol[arm] if ANCHOR-180<=t<=ANCHOR+720]
        axes[1].scatter(ticks,[level]*len(ticks),marker='|',s=150,color='.42',
                        label='计划发布' if level==0 else None)
        if summary:
            for offset,lane,marker in ((.12,'straight','o'),(.26,'bend','^')):
                times=[c['adoption_upper_ms'] for c in summary['runs'][f'01_{lane}_{arm}'].get('commands',[])
                       if c['adoption_upper_ms'] is not None and 0<=c['adoption_upper_ms']<=750]
                axes[1].scatter(times,[level+offset]*len(times),marker=marker,s=25,color=colors[arm],
                                label=('直段采用' if lane=='straight' else '短弯采用') if level==0 else None)
    axes[1].axvline(500,color='.4',ls=':',label='参考到门时刻')
    axes[1].set(yticks=[0,1],yticklabels=['180 ms','135 ms'],xlabel='相对锚点时间（ms）',
                title='冻结发布表和区组 1 的实际采用' if summary else '冻结发布表',ylim=(-.5,1.65))
    axes[1].legend(frameon=False,ncols=4,loc='upper left')
    fig.savefig(root/'route_and_releases.png',dpi=180)
    plt.close(fig)
    if not summary:
        return
    preflight=read(root/'preflight_summary.json')
    fig,axes=plt.subplots(2,3,figsize=(14,7.8),layout='constrained')
    for row,(lane,label,key) in enumerate((('straight','直段','straight'),('bend','紧凑短弯',chosen))):
        wire,err,margin=axes[row]
        for b in summary['blocks']:
            n=b['block']
            passed=b[lane]['comparable']
            for arm in ('long','short'):
                r=summary['runs'][f'{n:02}_{lane}_{arm}']
                if 'failure' in r:
                    margin.text(n,.06,f'{arm} 缺失',transform=margin.get_xaxis_transform(),fontsize=8)
                    continue
                color=colors[arm]
                alpha=.75 if passed else .28
                adopted=[x for x in r['commands'] if x['adoption_upper_ms'] is not None and x['command_wire']]
                wire.step([x['adoption_upper_ms'] for x in adopted],[x['command_wire'][0] for x in adopted],
                          where='post',color=color,ls=styles[arm],alpha=alpha)
                wire.scatter([x['adoption_upper_ms'] for x in adopted],[x['command_wire'][0] for x in adopted],
                             color=color,marker='|',s=22,alpha=alpha)
                trace=r['trajectory']
                err.plot([v[0] for v in trace],[100*v[1] for v in trace],color=color,ls=styles[arm],alpha=alpha)
                if r['crossing_ms']:
                    for ax in (wire,err):
                        ax.axvline(r['crossing_ms']['estimate_ms'],color=color,ls=':',alpha=alpha*.45)
                if r['clearance_cm'] is not None:
                    marker='x' if r['timely_adopted']!=r['planned'] else ('o' if passed else 's')
                    margin.scatter(n+(-.12 if arm=='long' else .12),r['clearance_cm'],color=color,
                                   marker=marker,alpha=.9 if passed else .6)
        pilot=preflight[key]['clearance_cm']
        margin.scatter(0,pilot,marker='D',facecolors='none',edgecolors='.35')
        wire.set(title=f'{label} · 实际采用的横滚角速度',ylabel='rad/s',xlim=(0,700),xlabel='相对锚点（ms）')
        err.set(title=f'{label} · 横向跟踪误差',ylabel='cm',xlim=(0,700),xlabel='相对锚点（ms）')
        margin.set(title=f'{label} · 评分门机体净空',ylabel='cm',xticks=(0,1,2,3),
                   xticklabels=('预飞','区组 1','区组 2','区组 3'))
    for col in range(3):
        lo=min(a.get_ylim()[0] for a in axes[:,col])
        hi=max(a.get_ylim()[1] for a in axes[:,col])
        for a in axes[:,col]:
            a.set_ylim(lo,hi)
            a.spines[['top','right']].set_visible(False)
    fig.suptitle('蓝实线 180 ms · 橙虚线 135 ms  |  竖点线：穿门  |  ○ 合格对 · □ 不合格对 · × 时序失败 · ◇ 预飞')
    fig.savefig(root/'commands_tracking_clearance.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
