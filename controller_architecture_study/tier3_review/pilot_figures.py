"""Chinese plots with every frozen case retained and a CSV source for each panel."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .pilot_runtime import OUT, read
from ..airsim_command_timing.gate_rescue19_figures import setup, save


def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def offline(source,dest):
    d=source/'offline'; rows=load(d/'fixed_timing_rules.csv'); held=load(d/'held_summary.csv')
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    names={'fixed26':'全 26','switch':'26→20→30','new_only':'26→30→30','fixed30':'全 30','only20':'26→20→20'}
    for r in rows:
        if r['scope']!='all' or r['rule'] not in names:continue
        x=float(r['cost_us'])/1000; y=float(r['error']); axs[0].scatter(x,y,color='#24649a',s=36)
        axs[0].annotate(names[r['rule']],(x,y),xytext=(3,7 if r['rule']!='switch' else -13),textcoords='offset points',fontsize=9)
    axs[0].set(xlabel='每次名义设备服务（ms）',ylabel='教师误差（千倍归一化均方）',title='独立历史输入，2,782 条')
    p=[r for r in held if r['scope']=='all']; x=[(int(r['lo'])+int(r['hi']))/2 for r in p]
    for key,name,color,marker in (('once30','一次 30','#a64034','s'),('once26','一次 26','#ae6f12','D'),
                                  ('twice25','两次 25','#24649a','o'),('twice28','两次 28','#368170','^')):
        axs[1].plot(x,[float(r[key]) for r in p],label=name,color=color,marker=marker,ls='-' if key.startswith('once') else '--')
    axs[1].set(xlabel='首次采样距计划第三门（ms）',ylabel='区间两点教师误差',title='同历史轨迹代理，810 对',xticks=x,
               xticklabels=[f"{r['lo']}–{r['hi']}" for r in p],ylim=(0,None))
    axs[1].legend(frameon=False); save(fig,dest,'01_独立输入选模与设备成本')


def flight(source,dest):
    markers=('o','s','^'); colors=('#24649a','#a64034','#368170')
    for stage,refs in (('model',('fixed26','switch','new_only')),('timing',('once30','twice25','once26'))):
        f=source/f'{stage}_pairs.csv'
        if not f.is_file():continue
        rows=load(f); pairs=[r for r in rows if r['reference']==refs[0]]
        title='固定更新表' if stage=='model' else '一次大模型与两次小模型'
        fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained',sharex=True)
        for ax,key,label,k in zip(axs.flat,('delta_third_cm','delta_bend_cm','delta_window_api_us','contact'),
                   ('第三门净空差（cm）','整弯等效横偏差（cm）','窗口 DPU 实耗差（ms）','触杆差（+1 为候选新增）'),
                   (1,1,.001,1),strict=True):
            ax.axhline(0,color='.6',ls=':')
            for r in pairs:
                id=refs.index(r['candidate']); vehicle=int(r['vehicle'][-1]); x=int(r['block'])+(vehicle-2)*.075+(id-1.5)*.26
                value=(int(r['candidate_contact']=='True')-int(r['reference_contact']=='True') if key=='contact' else
                       float(r[key])*k if r.get(key) else None)
                if value is not None and r['known']=='True':
                    ax.scatter(x,value,s=29,color=colors[id] if r.get('strict')=='True' else 'none',edgecolors=colors[id],marker=markers[id])
                elif r['known']!='True' or key!='contact':
                    ax.text(x,.025,'缺',transform=ax.get_xaxis_transform(),fontsize=7,ha='center')
            ax.set(ylabel=label,xticks=sorted({int(r['block']) for r in pairs}))
        fig.suptitle(title+'的同机对照，实心为严格配对'); names={'switch':'分时 26→20→30','new_only':'后段升 30','twice25':'两次 25','once26':'一次 26'}
        fig.legend(handles=[Line2D([],[],marker=markers[i],ls='',color=colors[i],label=names[refs[i]]) for i in (1,2)],
                   ncols=2,loc='outside lower center',frameon=False)
        for ax in axs[-1]:ax.set_xlabel('独立工况区组')
        save(fig,dest,'02_固定更新表换模配对' if stage=='model' else '03_一次与两次更新同机配对')
    d=source/'timing_trajectories.json'
    if not d.is_file():return
    paths=read(d); cmd=load(source/'timing_commands.csv'); tr=load(source/'timing_aircraft.csv')
    fig,axs=plt.subplots(2,2,figsize=(11,7.8),layout='constrained',sharex=True)
    types=('once30','twice25','once26')
    for col,block in enumerate((2,4)):
        top,low=axs[:,col]
        for i,role in enumerate(types):
            r=next((x for x in paths if x['block']==block and x['vehicle']=='Drone1' and x['role']==role),None)
            if r is None:continue
            label=('一次 30','两次 25','一次 26')[i]; anchor=r['anchor']
            path=[p for p in r['path'] if -125<=p['t_ms']-anchor<=525]
            lane=next(x for x in tr if x['trial']==r['trial'] and x['vehicle']=='Drone1')
            top.plot([p['t_ms']-anchor for p in path],[p['right_m']*100 for p in path],color=colors[i],label=label)
            if lane['contact_hi_ms']:
                t=float(lane['contact_hi_ms'])-anchor; top.axvline(t,color=colors[i],ls='-.',alpha=.65)
            elif lane['gate3_ms']:top.axvline(float(lane['gate3_ms'])-anchor,color=colors[i],ls=':',alpha=.65)
            z=[x for x in cmd if x['trial']==r['trial'] and x['vehicle']=='Drone1' and x['window']=='True']
            for x in z:
                t=float(x['release_ms'])-anchor; low.scatter(t,i,facecolor='white',edgecolor=colors[i],marker=markers[i])
                if x['adopt_ms']:
                    l=float(x['adopt_ms'])-anchor; low.plot((t,l),(i,i),color=colors[i]); low.scatter(l,i,color=colors[i],marker=markers[i])
        top.set(xlim=(-120,520),ylabel='相对第三门右向偏差（cm）',title='反向风，约距计划门 '+('355' if block==2 else '143')+' ms')
        low.set(xlabel='相对该机干预首条发布时间（ms）',yticks=(0,1,2),yticklabels=('一次 30','两次 25','一次 26'))
    axs[0,0].legend(frameon=False)
    bottom=min(ax.get_ylim()[0] for ax in axs[0]); top=max(ax.get_ylim()[1] for ax in axs[0])
    for ax in axs[0]:ax.set_ylim(bottom,top)
    fig.suptitle('同号 Drone1 的门前轨迹与采用时刻，空心为发布，实心为采用')
    save(fig,dest,'04_同机轨迹和真实采用')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,default=OUT); p.add_argument('--source',type=Path); p.add_argument('--dest',type=Path)
    a=p.parse_args(); s=a.source or a.out/'analysis'; d=a.dest or a.out/'figures'; d.mkdir(parents=True,exist_ok=True); setup()
    if (s/'offline/fixed_timing_rules.csv').is_file():offline(s,d)
    flight(s,d)
