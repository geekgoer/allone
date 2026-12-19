"""Chinese plots for fixed inputs and independent closed-loop trials."""
import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .gate_rescue19_figures import load,save,setup

ARMS=('EO','ED','EP','LO','LD','LP')
COLORS=dict(O='#637480',D='#3175A6',P='#008461')
MARKERS=dict(E='o',L='s')


def num(x):
    return float(x) if x else np.nan


def example(out,dest):
    rows=load(out/'replay/drone16.csv')
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    for i,r in enumerate(rows):
        x=float(r['release_ms'])
        if x<650 or x>1210:
            continue
        color='#16816C' if r['adopt_ms'] else '#B24C2E'
        ax.scatter(x,1,marker='o',facecolor='white',edgecolor=color,s=40)
        if r['visible_ns'] and r['dispatch_ns']:
            a,b=[num(r[k])/1e6 for k in ('visible_ns','dispatch_ns')]
            ax.plot([a,b],[2,2],c='#B28C43',lw=5,solid_capstyle='butt')
            ax.scatter(b,2,c=color,marker='|' if r['adopt_ms'] else 'x')
        if r['dpu_start_ns']:
            a,b=[num(r[k])/1e6 for k in ('dpu_start_ns','dpu_done_ns')]
            ax.plot([a,b],[2,2],c='#3175A6',lw=5,solid_capstyle='butt')
        if r['adopt_ms']:
            ax.scatter(num(r['adopt_ms']),3,c=color,marker='o')
        elif r['status']=='missing_or_late_sample':
            ax.text(x,1.24,'20 次读空',ha='center',fontsize=9)
    hold=907.598+250
    ax.axvspan(907.598,hold,color='#16816C',alpha=.08)
    ax.axvline(hold,color='#B24C2E',ls='--')
    ax.annotate('旧命令到期（实际采用 + 250 ms）',(hold,3.1),xytext=(hold-10,3.7),
                ha='right',arrowprops={'arrowstyle':'->','lw':.8})
    ax.text(874,3.24,'漏一次后接上',ha='center',color='#086E52')
    ax.text(1033,1-.23,'连续两次开算前超期',ha='center',color='#9B381E')
    ax.set(xlim=(640,1250),ylim=(.5,4),yticks=[1,2,3],yticklabels=['请求发布','队列与推理','飞控采用'],
           xlabel='自起跑起的时间（毫秒）',title='历史 60 机局部加频场 · 16 号机连续失约')
    ax.legend(handles=[Line2D([],[],c='#B28C43',lw=4,label='输入可见到派发'),
                       Line2D([],[],c='#3175A6',lw=4,label='推理路径'),
                       Line2D([],[],c='#B24C2E',marker='x',ls='',label='开算前超期')],
              loc='upper left',ncol=3,frameon=False,fontsize=9)
    ax.grid(axis='x',alpha=.2)
    save(fig,dest,'01_历史16号机断更时间线')


def main_trials(out,dest):
    rows=load(out/'analysis/formal_trials.csv')
    fig,axes=plt.subplots(2,2,figsize=(11,6.8),layout='constrained',sharex=True)
    for ax,(key,title) in zip(axes.flat,[('long_gap','超过 250 ms 无按期更新'),
                  ('contact','实际碰杆'),('clean','无接触完赛'),('unknown','物理证据未知')]):
        for i,arm in enumerate(ARMS):
            selected=[r for r in rows if r['arm']==arm]
            for r in selected:
                x=int(r['block'])+(i-2.5)*.115
                has_result=bool(r.get('dispatches'))
                if has_result:
                    ax.scatter(x,num(r.get(key)),c=COLORS[arm[1]],marker=MARKERS[arm[0]],s=43)
                else:
                    ax.scatter(x,.97,transform=ax.get_xaxis_transform(),marker='x',c='#555',s=32)
        ax.set(title=title,ylabel='飞机数／60',xticks=range(4,9),
               xticklabels=['4 反风','5 无风','6 反风','7 反风','8 反风'])
        ax.grid(axis='y',alpha=.2)
        ax.set_xlim(3.56,8.44)
    handles=[Line2D([],[],color=COLORS[a[1]],marker=MARKERS[a[0]],ls='',label=a) for a in ARMS]
    fig.legend(handles=handles,loc='outside upper center',ncol=6,frameon=False)
    fig.supxlabel('E 全程 99 ms　L 局部 53 ms　O 原派发　D 就绪 EDF　P 接续保护。叉号为缺失首跑。每点一场。',fontsize=9)
    save(fig,dest,'02_六种组合整队结果')


def companion(out,dest):
    rows=load(out/'analysis/formal_trials.csv')
    fig,axes=plt.subplots(3,1,figsize=(11,8),layout='constrained',sharex=True)
    for ax,(field,title) in zip(axes,[('clean_wind','预定迎风 9 架无接触完赛'),('clean_others','其他 51 架无接触完赛'),
                                     ('api_us','整场 DPU API 实耗（秒）')]):
        for i,arm in enumerate(ARMS):
            for r in [q for q in rows if q['arm']==arm]:
                x=int(r['block'])+(i-2.5)*.115
                if r.get('dispatches'):
                    y=num(r.get(field))/(1e6 if field=='api_us' else 1)
                    ax.scatter(x,y,c=COLORS[arm[1]],marker=MARKERS[arm[0]],s=42)
                else:
                    ax.scatter(x,.97,transform=ax.get_xaxis_transform(),marker='x',c='#555',s=30)
        ax.set_title(title)
        ax.grid(axis='y',alpha=.2)
    axes[-1].set(xticks=range(4,9),xticklabels=['4 反风','5 无风','6 反风','7 反风','8 反风'],
                xlim=(3.56,8.44),xlabel='冻结区组（每一组合每区组一场）')
    handles=[Line2D([],[],color=COLORS[a[1]],marker=MARKERS[a[0]],ls='',label=a) for a in ARMS]
    fig.legend(handles=handles,loc='outside upper center',ncol=6,frameon=False)
    fig.supxlabel('E 全程 99 ms　L 局部 53 ms　O 原派发　D 就绪 EDF　P 接续保护。实耗随断更而下降时仍按实际值画出。',fontsize=9)
    save(fig,dest,'03_迎风机群与同伴代价')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    root=p.parse_args().out
    setup()
    dest=root/'figures'
    dest.mkdir(exist_ok=True)
    example(root,dest)
    if (root/'analysis/formal_trials.csv').is_file():
        main_trials(root,dest)
        companion(root,dest)
