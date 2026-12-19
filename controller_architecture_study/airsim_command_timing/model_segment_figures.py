"""Render flight, teacher fit and device evidence without combining their units."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .gate_rescue19_figures import COLORS, Line2D, load, plt, save, setup
from .model_segment_trials import DEFAULT


ARMS={'once19':'一次 19','once22':'一次 22','twice19':'两次 19'}


def flights(source,out):
    refs=('once19','twice19')
    fig,axes=plt.subplots(2,2,figsize=(10.4,7.2),sharey='row',layout='constrained')
    markers={'calm':'o','wind-':'v','wind+':'^'}
    for col,stage in enumerate(('model-development','model-holdout')):
        data=load(source/f'{stage}_pairs.csv')
        for row,(field,unit) in enumerate((('delta_third_cm','第三门净空变化（cm）'),('delta_bend_cm','整弯等效横偏变化（cm）'))):
            ax=axes[row,col]; ax.axhline(0,c='#777777',lw=.8,ls=':')
            for k,ref in enumerate(refs):
                subset=[r for r in data if r['candidate']=='once22' and r['reference']==ref]
                for r in subset:
                    x=int(r['block'])+(.11 if k else -.11)
                    if r[field]:
                        face='none' if r['strict']!='True' else COLORS[k]
                        ax.scatter(x,float(r[field]),edgecolors=COLORS[k],facecolors=face,marker=markers[r['condition']],s=48)
                    if row==0 and (r['candidate_rod'] or r['reference_rod']):
                        code='均碰杆' if r['candidate_rod'] and r['reference_rod'] else '22 碰杆' if r['candidate_rod'] else f'{ARMS[ref]}碰杆'
                        ax.text(x,.96-k*.12,code,color=COLORS[k],transform=ax.get_xaxis_transform(),
                                fontsize=8,rotation=25,va='top',ha='center')
            ax.set(xlim=(.5,6.5),xticks=range(1,7),xlabel='三机区组',ylabel=unit if col==0 else '')
            if row==0: ax.set_title(('开发六场','独立复验六场')[col])
    key=[Line2D([],[],marker='o',color=COLORS[k],ls='',label=f'一次 22 减{ARMS[ref]}') for k,ref in enumerate(refs)]
    key.extend(Line2D([],[],marker=m,color='#565656',ls='',label=label)
               for m,label in zip(markers.values(),('无风','负向风','正向风'),strict=True))
    fig.legend(handles=key,loc='outside lower center',ncol=5,frameon=False,fontsize=9)
    fig.suptitle('同一基础发布表下，两种使用额外 DPU 时间的办法')
    save(fig,out,'01_换模与加频首跑')


def trajectory(source,out):
    rows=load(source/'model-development_aircraft.csv')
    candidates=[r for r in rows if r['first_rod'] and r['role']=='twice19']
    if not candidates:
        return
    trial=candidates[0]['trial']; slot=candidates[0]['slot']
    paths=[r for r in load(source/'model-development_paths.csv') if r['slot']==slot]
    fig,axes=plt.subplots(2,1,figsize=(9.2,6.8),sharex=True,layout='constrained')
    for k,(role,label) in enumerate(ARMS.items()):
        a=next(r for r in rows if r['trial']==trial and r['role']==role)
        pts=[r for r in paths if r['role']==role and
             (not a['contact_ms_lo'] or float(r['t_ms'])<float(a['contact_ms_lo']))]
        x=[float(r['along_m']) for r in pts]
        axes[0].plot(x,[100*float(r['right_m']) for r in pts],label=label,color=COLORS[k],lw=1.8)
        axes[1].plot(x,[float(r['right_mps']) for r in pts],color=COLORS[k],lw=1.8)
        if a['first_rod'] and a['contact_along_m']:
            axes[0].scatter(float(a['contact_along_m']),float(a['contact_right_cm']),color='#B23A33',s=90,marker='X',zorder=5,
                label='门杆接触回调')
    axes[0].set(ylabel='机心横向位置（cm）',title=f'开发区组 {slot} 的接触前轨迹 · 各机自己的门坐标')
    axes[0].legend(ncol=4,frameon=False,fontsize=9)
    axes[1].set(xlabel='到第三门平面的沿程位置（m）',ylabel='横向速度（m/s）',xlim=(-2,.15))
    for ax in axes: ax.axvline(0,c='#757575',lw=.7,ls=':')
    save(fig,out,'02_开发区组近门轨迹')


def segment(source,out):
    trace=load(source/'segment_development_gate.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.2,5),layout='constrained',gridspec_kw={'width_ratios':[1,1.65]})
    a,b=axes; counts=Counter(r['arrival'] for r in trace)
    labels={'already_ready':'开始前已就绪','before_api':'开算后、前段开始前','during_api':'前段运行期间','no_prefix':'未执行前段','after_api':'前段结束后'}
    a.barh(list(reversed(labels.values())),[counts[k] for k in reversed(labels)],color='#3969AC')
    a.set(xlabel='窗口数',title=f'三机联仿：{len(trace)} 个指定窗口，0 次实际让行',xticks=range(0,13,2))
    data=[r for stage in ('historical','new_development') for r in load(source/f'{stage}_device_pairs.csv')
          if r['method']=='3' and r['yielded']=='1']
    for cut in (4,5):
        rows=[r for r in data if r['cut']==str(cut)]
        for i,field in enumerate(('reference_gain_us','best_whole_gain_us','long_delay_us')):
            y=i+(cut-4.5)*.26
            v=np.array([float(r[field])/1000 for r in rows]); offset=np.linspace(-.065,.065,len(v))
            b.scatter(v,y+offset,color=COLORS[cut-4],s=15,alpha=.5)
            b.scatter(np.median(v),y,s=54,marker='|',color=COLORS[cut-4],label=f'第 {cut} 层后切开（{len(rows)}）' if i==0 else None)
    b.axvline(0,c='#777777',lw=.7,ls=':')
    b.set(xlabel='设备完成时间差（ms）',yticks=range(3),yticklabels=['短机对立即整网提前','短机对先知等待提前','长机对立即整网推迟'],
        title='真板回放：仅展示前段真实插入的记录')
    b.legend(loc='upper left',frameon=False,fontsize=8)
    fig.suptitle('分段能改变设备完成时刻，飞控采用需要闭环证据')
    save(fig,out,'03_分段机会与设备代价')


def run(source,out):
    setup(); out.mkdir(exist_ok=True,parents=True)
    flights(source,out); trajectory(source,out); segment(source,out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path,nargs='?',default=DEFAULT)
    p.add_argument('--source',type=Path)
    p.add_argument('--dest',type=Path)
    args=p.parse_args()
    run(args.source or args.out/'analysis',args.dest or args.out/'figures')
