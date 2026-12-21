"""Chinese plots distinguishing historical replay, device time and flight outcomes."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .constrained_flight import OUT
from .pilot_runtime import read
from ..airsim_command_timing.fullroute_plan import reference

COLORS={'K':'#4E5C6A','M':'#235C89','H':'#A34930'}
ARMS={'K':'保持一次25','M':'升级一次26','H':'连续两次25'}


def table(path):
    if not path.exists():return []
    with path.open(encoding='utf-8-sig') as s:return list(csv.DictReader(s))


def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'))
    fig.savefig(out/(name+'.png'),dpi=320)
    plt.close(fig)


def fleet(source,dest):
    rows=read(source/'resources.json')
    keys=('planned_points','visible','evaluated','forks','robust')
    labs=('计划位置','状态可见','可试排','资源分叉','稳健分叉')
    fig,axs=plt.subplots(1,len(rows),figsize=(11,3.6),sharey=True,layout='constrained')
    mx=max(q['planned_points'] for q in rows)
    for ax,r in zip(axs,rows):
        y=np.arange(len(keys))
        counts=[r[k] for k in keys]
        ax.barh(y,counts,color=['#7B8FA4','#77918B','#486E88','#AD674B','#9C482D'])
        for v,j in zip(counts,y):ax.text(v+mx*.026,j,f'{v:,}',va='center',fontsize=8)
        ax.set(yticks=y,yticklabels=labs,xlim=(0,mx*1.17),xlabel='门前基础任务位置数',title=r['source'])
    axs[0].invert_yaxis()
    fig.suptitle('不同历史负载下，能在当前发布点比较三种动作的位置')
    save(fig,dest,'01_资源准入逐层筛查')


def device(source,dest):
    rows=table(source/'device_requests.csv')
    if not rows:return
    z=read(source/'device_summary.json')
    selected=next((x for x in z if x['device_robust']),z[-1])
    key=selected['key']
    example=[q for q in rows if q['key']==key and q['rep']=='0']
    target=min(float(q['ready_us']) for q in example if q['target']=='True')
    fig,(a,b)=plt.subplots(2,1,figsize=(9,4.9),layout='constrained',gridspec_kw={'height_ratios':[1.2,1]})
    for y,arm in enumerate(('K','M','H')):
        zz=[q for q in example if q['action']==arm]
        visible=[q for q in zz if -8<=(float(q['start_us'])-target)/1000<=75]
        for q in visible:
            st=(float(q['start_us'])-target)/1000
            end=(float(q['end_us'])-target)/1000
            match=q['target']=='True'
            a.broken_barh([(st,end-st)],(y-.32,.64),facecolors=COLORS[arm] if match else '.75',
                          hatch='///' if q['device_on_time']!='True' else None)
        for q in zz:
            if q['target']=='True':
                t=(float(q['due_us'])-target)/1000
                a.scatter(t,y,marker='|',s=135,c='#262626')
                b.scatter(y,float(q['device_slack_us'])/1000,s=58,
                          marker='s' if int(q['tag'])<0 else 'o',color=COLORS[arm])
        misses=[q for q in zz if q['device_on_time']!='True']
        b.text(y,.03,f'逾期 {len(misses)}/{len(zz)}',transform=b.get_xaxis_transform(),ha='center',va='bottom',fontsize=9)
    a.set(yticks=range(3),yticklabels=list(ARMS.values()),xlabel='相对首个目标输入可见时刻 (ms)',
          title=f'板端重放 {key} · 灰色为同伴，竖线为目标设备期限，斜纹为逾期')
    b.set(xticks=range(3),xticklabels=list(ARMS.values()),ylabel='目标设备余量 (ms)',
          title='实心圆为当前任务，方形为 H 的第二条；底部为窗口全部请求')
    b.axhline(0,color='.47',lw=1)
    save(fig,dest,'02_真实DPU窗口与余量')


def flight(audit,dest):
    p=table(audit/'flight_pairs.csv')
    if not p:return
    fig,axs=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    variants=(('K','M','M−K'),('K','H','H−K'),('H','M','M−H'))
    for i,(base,test,label) in enumerate(variants):
        rows=[q for q in p if q['first']==base and q['second']==test and q['stage'] in ('develop_fixed','holdout_fixed')]
        for j,(ax,col,title) in enumerate(zip(axs,('gate3_cm','bend_cm','window_api_us'),
                    ('第三门净空差 (cm)','整弯横偏差 (cm)','动作窗口 API 差 (ms)'))):
            for q in rows:
                if not q.get(col):continue
                marker='o' if q['stage']=='holdout_fixed' else '^'
                value=float(q[col])/(1000 if col.endswith('_us') else 1)
                x=i+(float(q['block'])-3.5)*.04
                good=q.get('lateral_1cm')=='True'
                ax.scatter(x,value,marker=marker,s=38,
                           facecolors=COLORS[test] if good else 'none',edgecolors=COLORS[test])
            ax.set(xticks=range(3),xticklabels=[p[2] for p in variants],ylabel=title)
            if i==0:ax.axhline(0,color='.5',lw=.8)
    fig.suptitle('逐初态配对 · 三角为开发，圆为留出，实心表示干预前横向差≤1 cm')
    save(fig,dest,'03_三动作配对飞行收益')
    late=[q for q in p if q['stage']=='late_state' and q['first']=='K' and q.get('gate3_cm')]
    if late:
        fig,axs=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
        for ax,key,label in zip(axs,('gate3_cm','bend_cm'),('第三门净空差 (cm)','整弯横偏差 (cm)')):
            for q in late:
                i=int(q['block']); a=q['second']
                ax.scatter(i+(-.11 if a=='M' else .11),float(q[key]),color=COLORS[a],
                    marker='o' if q['lateral_1cm']=='True' else 'x',label=ARMS[a])
            ax.set(xticks=range(1,5),xlabel='独立初态编号',ylabel=label)
            ax.axhline(0,color='.5',lw=.8)
        handles,labels=axs[0].get_legend_handles_labels()
        legend=dict(zip(labels,handles))
        axs[0].legend(legend.values(),legend.keys(),fontsize=8)
        fig.suptitle('探索性单弯较晚窗口，相对保持一次25')
        save(fig,dest,'05_较晚窗口三动作对照')


def trajectory(out,audit,dest,positive=False):
    p=table(audit/'flight_pairs.csv')
    rows=[q for q in p if q['stage']=='holdout_fixed' and q['first']=='K' and q['second']=='M' and q.get('gate3_cm')]
    if not rows:return
    example=next((q for q in rows if (float(q['gate3_cm'])>0)==positive),None)
    if example is None:return
    fig,(a,b)=plt.subplots(2,1,figsize=(8.2,5.2),layout='constrained',sharex=True,
                          gridspec_kw={'height_ratios':[2,1]})
    for i,arm,trial in zip((0,1),('K','M'),(example['first_id'],example['second_id'])):
        folder=out/'holdout_fixed'/trial
        d=read(folder/'result.json')
        c=read(folder/'config.json')['case']
        o=d['server_origin_ns']
        gate=next(x for x in table(audit/'flight_gates.csv') if x['trial']==trial and x['gate']=='3')
        tr=read(folder/'tracks.json')['Drone2']
        js=[j for j in d['requests'] if 10980<=j['release_ms']<=11370]
        t=np.array([(s['host_ns']-o)/1e6-11050 for s in tr])
        off=np.array([100*(s['position'][1]-reference(c['layouts'][0],s['position'][0]/5)[1]) for s in tr])
        keep=(t>=-500)&(t<=550)
        a.plot(t[keep],off[keep],label=f"{ARMS[arm]}，净空 {float(gate['margin_cm']):.2f} cm",
               color=COLORS[arm],ls='-' if arm=='K' else '--')
        cross=float(gate['before_contact_cross_ms'])-11050
        a.axvline(cross,color=COLORS[arm],ls=':')
        for q in js:
            if not q.get('dpu_start_ns') or not q.get('adopt_server_ns'):continue
            st=q['dpu_start_ns']/1e6-11050
            end=q['dpu_done_ns']/1e6-11050
            adoption=(q['adopt_server_ns']-o)/1e6-11050
            b.broken_barh([(st,end-st)],(i-.15,.3),facecolors=COLORS[arm])
            b.scatter(adoption,i,marker='v',s=32,color=COLORS[arm])
    label='改善例' if positive else '不改善例'
    a.set(ylabel='相对参考线的横向偏差 (cm)',title=f"新初态 {example['block']}，留出中按编号选出的{label}")
    a.legend()
    b.set(yticks=(0,1),yticklabels=(ARMS['K'],ARMS['M']),xlabel='相对 11.050 s 发布位置的时间 (ms)',
          title='细条为真板计算，三角为飞控采用，竖虚线为穿门',xlim=(-500,550))
    b.axvline(0,color='.6',lw=.8)
    save(fig,dest,'06_真实采用到过门的改善例' if positive else '04_真实采用到过门的反例')


def run(out,audit,replay,device_path,dest):
    dest.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
        'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fleet(replay,dest)
    device(device_path,dest)
    flight(audit,dest)
    trajectory(out,audit,dest)
    trajectory(out,audit,dest,True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--audit',type=Path)
    p.add_argument('--replay',type=Path)
    p.add_argument('--device',type=Path)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    run(a.out,a.audit or a.out/'analysis',a.replay or a.out/'replay',a.device or a.out/'replay/device',a.dest or a.out/'figures')
