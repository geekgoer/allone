"""Three evidence figures for the equal-cost online admission comparison."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .run_fullroute import read


def save(fig,out,name):
    fig.savefig(out/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(out/f'{name}.png',dpi=210,bbox_inches='tight')
    plt.close(fig)


def paired(data,out):
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    samples=[p for p in data['pairs'] if (p['reference'],p['arm'])==('A','C')]
    axes[0].set_ylabel('布局')
    for ax,(key,label) in zip(axes,(
        ('cm_gain','最紧净空增加（cm）'),('bend_improvement_cm','整弯横偏减少（cm）'),
        ('dpu_percent','DPU 实耗变化（%）'))):
        for k,(wind,shape,color,title) in enumerate((
            ('calm','o','#295685','无风'),('wind+','s','#ad471a','正风'),('wind-','^','#007b68','反风'))):
            fitted=[p for p in samples if p['condition']==wind and p[key] is not None]
            ax.scatter([p[key] for p in fitted],[p['block']+(k-1)*.19 for p in fitted],
                       marker=shape,color=color,label=title)
            for point in samples:
                if point['condition']==wind and point[key] is None:
                    ax.scatter(.02,point['block']+(k-1)*.19,marker='x',color=color,
                               transform=ax.get_yaxis_transform())
        ax.axvline(0,color='.4',lw=.8)
        ax.set(xlabel=label,yticks=range(1,7),ylim=(6.5,.5))
        ax.grid(axis='y',alpha=.2)
    axes[-1].legend(frameon=False)
    fig.suptitle('45 机在线组相对全程固定 · 叉号为缺测或不可比')
    save(fig,out,'01_全程固定与在线组逐布局配对')


def pressure(data,out):
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    samples=[r for r in data['runs'] if r['arm'] in ('A','C')]
    colors=('#295685','#007b68')
    for i,(key,lab) in enumerate((('A','全程固定'),('C','在线组'))):
        group=[g for g in samples if g['arm']==key]
        for k,field in enumerate(('wait95_ms','peak_api_180_pct')):
            for g in group:
                v=g[field]
                if v is not None:
                    axes[k].scatter(i+((g['block']%4)-1.5)*.05,v,color=colors[i],alpha=.7,
                                    marker='o' if g['finished'] else 'x')
            axes[k].set(xticks=(0,1),xticklabels=('全程固定','在线组'))
        count=(sum(g['mandatory_on_time'] < g['mandatory'] for g in group if not g['unknown']),
               sum(bool(g.get('aircraft_gaps')) for g in group),
               sum(bool(g.get('unestablished')) for g in group),
               sum(bool(g.get('disputed')) for g in group),sum(g.get('unknown',True) for g in group))
        axes[-1].bar(np.arange(5)+(i-0.5)*.3,count,width=.27,color=colors[i],label=lab)
    axes[0].set_ylabel('就绪至开算 P95（ms）')
    axes[1].set_ylabel('最忙 180 ms 的设备占用（%）')
    axes[2].set(xticks=range(5),xticklabels=('基础失约','断更','未建立','回执有疑','缺记录'),ylabel='场数')
    axes[2].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[2].legend(frameon=False,fontsize=8)
    for ax in axes:ax.grid(axis='y',alpha=.22)
    fig.suptitle('DPU 忙段与基础控制连续性')
    save(fig,out,'02_忙段排队与控制连续性')


def transfer(stages,out):
    actions=[(stage,row) for stage,data in stages for row in data['actions']]
    if not actions:
        return
    stage,act=next(((stage,a) for stage,a in actions if a['installed']),
                   next(((stage,a) for stage,a in actions if a['receiver']['valid']),actions[0]))
    fig,ax=plt.subplots(figsize=(10.5,3.8),layout='constrained')
    freeze=act['freeze_ns']/1e6
    marks=[(act['release_ms']-freeze,2,'受益方的原定加频时刻','#295685','o')]
    if act['installed']:
        marks.append((act['donor_release_ms']-freeze,1,'让出方原定加频位置','#ad471a','x'))
        if act.get('target_adopt_ns') is not None:
            marks.append((act['target_adopt_ns']/1e6-freeze,2,'受益机飞控采用','#007b68','D'))
        if act.get('donor_successor_adopt_ns') is not None:
            marks.append((act['donor_successor_adopt_ns']/1e6-freeze,0,'让出机下一条基础控制采用','#007b68','s'))
        ax.axvline(act['donor_hold_earliest_ns']/1e6-freeze,color='#ad471a',ls='--',label='让出机旧命令到期')
    else:
        for item in act['donors']:
            if item['valid']:
                marks.append((item['visible_ns']/1e6-freeze,1,'让出方状态可见','#ad471a','x'))
                break
    ax.axvline(0,color='.4',lw=.8,label='开始决策')
    for x,y,name,color,marker in marks:
        ax.scatter(x,y,color=color,marker=marker,s=45,label=name,zorder=3)
    label={'formal':'正式飞行','development':'开发飞行','technical':'三机技术场'}[stage]
    event='实际加频交换' if act['installed'] else '保留原日历'
    if act['fixture']:
        label+='（强制测试）'
    peer=act.get('donor','候选让出方')
    ax.set(xticks=ax.get_xticks(),xlabel='距发布前决策的时间（ms）',ylim=(-.45,2.45),
        yticks=(0,1,2),yticklabels=(peer+'（后继）',peer,act['vehicle']),
        title=f'{label} · {event} · {act["run"]}')
    ax.grid(axis='x',alpha=.2)
    ax.legend(frameon=False,ncols=2,loc='upper center',bbox_to_anchor=(.5,-.23))
    save(fig,out,'03_加频决定与飞控采用时间线')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                         'pdf.fonttype':42,'axes.unicode_minus':False})
    figs=args.root/'figures'
    figs.mkdir(exist_ok=True)
    data=[(s,read(args.root/'analysis'/s/'online_audit.json')) for s in ('formal','development','technical')]
    paired(data[0][1],figs)
    pressure(data[0][1],figs)
    transfer(data,figs)
