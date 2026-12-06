"""Draw the full-rate comparison and the first complete trajectory block."""

import argparse
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from .fullroute_plan import reference
from .run_fullroute import read
from .run_whole_bend_rate import BEGIN, END, MS, ROUTES, RATES


STYLES=dict(straight=('#0072B2','直道'),bend_1500=('#D55E00','弯道'))
RATE_STYLES={200:('#0072B2','-'),100:('#D55E00','--'),50:('#009E73','-.')}


def draw_cost(out,runs):
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    omitted=[]
    never_entered=[]
    for route,(color,label) in STYLES.items():
        centers=[]
        for rate in RATES:
            points=[]
            for k,marker in enumerate(('o','s','^'),1):
                name=f'{k:02}_{route}_{rate}'
                if name not in runs:
                    continue
                run=runs[name]
                if run.get('window_published')==0:
                    never_entered.append(f'{label} {rate} ms 区组{k}')
                    continue
                mean=run.get('trajectory',{}).get('mean_cm')
                if mean is None:
                    omitted.append(f'{label} {rate} ms 区组{k}')
                    continue
                cost=run['window_dpu_us']/1000
                clean=run['timing_ok'] and not run['collision'] and not run['missed_gate']
                ax.scatter(cost,mean,color=color,marker=marker if clean else 'x',zorder=3)
                if clean:
                    points.append((cost,mean))
            if points:
                x,y=(median(v) for v in zip(*points))
                centers.append((x,y))
                ax.annotate(f'{rate} ms',(x,y),xytext=(5,5),textcoords='offset points',fontsize=8,color=color)
            else:
                centers.append((np.nan,np.nan))
        ax.plot(*np.array(centers).T,color=color,ls='-' if route=='straight' else '--',label=label)
    title='整段误差与 DPU 用时'
    ax.set(xlabel='窗口 DPU API 时间（ms）',ylabel='三秒内平均绝对横偏（cm）',
           title=title+' · 合成校验' if out.name=='synthetic_checks' else title)
    ax.margins(x=.09)
    ax.legend(frameon=False,loc='center right')
    fig.text(.5,.005,'○ 区组1　□ 区组2　△ 区组3　× 时序失败、接触或漏门'
             + ('\n窗口前停发，未计入曲线：'+'、'.join(never_entered) if never_entered else '')
             + ('\n缺完整轨迹：'+'、'.join(omitted) if omitted else ''),
             ha='center',va='bottom',wrap=True,fontsize=9)
    bottom={0:.04,1:.09,2:.13}[bool(never_entered)+bool(omitted)]
    fig.get_layout_engine().set(rect=(0,bottom,1,1-bottom))
    fig.savefig(out/'quality_vs_dpu.png',dpi=180)
    plt.close(fig)


def draw_tracks(out,runs,routes):
    block=next((k for k in range(1,4) if all(
        runs[name].get('timing_ok') and 'mean_cm' in runs[name].get('trajectory',{})
        for name in runs if name.startswith(f'{k:02}_'))),None)
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex='col',sharey='col',layout='constrained')
    use=block or 1
    for lane,(ax,timeline) in zip(ROUTES,axes):
        route=routes[lane]
        layout=route['layout']
        ref=np.array([reference(layout,t) for t in np.linspace(BEGIN/1000,END/1000,301)])
        ax.plot(ref[:,0],ref[:,1],c='.3',ls=':',label='参考轨迹')
        x,y,_=route['gate_center']
        angle=route['gate_yaw']
        dx,dy=-1.1*np.sin(angle),1.1*np.cos(angle)
        ax.plot([x-dx,x+dx],[y-dy,y+dy],c='.4',lw=1.5,label='评分门')
        missing=[]
        for rate in RATES:
            name=f'{use:02}_{lane}_{rate}'
            if name not in runs:
                continue
            path=out/'formal'/f'{name}.json'
            if not path.is_file():
                missing.append(f'{rate} ms')
                continue
            raw=read(path)
            origin=raw['server_origin_ns']
            t=np.array([(q['host_ns']-origin)/MS for q in raw['trace']])
            q=np.array([q['position'][:2] for q in raw['trace']])
            color,style=RATE_STYLES[rate]
            run=runs[name]
            has_trace='mean_cm' in run.get('trajectory',{})
            if not has_trace:
                missing.append(f'{rate} ms')
            else:
                time=np.concatenate(([BEGIN],t[(t>BEGIN)&(t<END)],[END]))
                xy=np.column_stack([np.interp(time,t,p) for p in q.T])
                suffix='（未按时）' if not run.get('timing_ok') else ''
                ax.plot(*xy.T,color=color,ls=style,label=f'{rate} ms{suffix}')
            adopted=[u['adoption_upper_ns']/MS/1000 for u in raw['requests'] if 'adoption_upper_ns' in u and
                     BEGIN*MS<=u['release_ns']<END*MS]
            timeline.scatter(adopted,[rate]*len(adopted),marker='|',color=color,s=55)
            if run.get('crossing_ms') is not None:
                timeline.scatter(run['crossing_ms']/1000,rate,marker='D',color=color,s=25)
        if missing:
            ax.text(.02,.04,'缺完整轨迹：'+'、'.join(missing),transform=ax.transAxes)
        ax.set(title=STYLES[lane][1],xlabel='纵向位置（m）',ylabel='横向位置（m）')
        ax.legend(frameon=False,fontsize=8)
        timeline.set(xlabel='航程时间（s）',ylabel='发布周期（ms）',title='刻线为采用上界，菱形为实际穿门',
                     yticks=RATES,xlim=(2.43,5.48))
    fig.suptitle(f'区组 {use} · 整段轨迹与实际采用'
                 + (' · 合成校验' if out.name=='synthetic_checks' else '')
                 + ('（无完整区组，展示首组可用记录）' if block is None else
                    '（此前区组存在缺测或时序失败）' if block!=1 else ''))
    fig.savefig(out/'tracks_and_adoptions.png',dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    out=args.out
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    result=read(out/'comparison.json')
    draw_cost(out,result['runs'])
    draw_tracks(out,result['runs'],read(out/'freeze/protocol.json')['routes'])


if __name__=='__main__':
    main()
