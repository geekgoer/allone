"""Plot first-run evidence from the capacity and contact audit outputs."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def capacity(folder):
    data=read(folder/'capacity_summary.json')
    names=['observed_3_historical','observed_6_historical','observed_12_historical',
           'observed_12_offset','legacy_12_aligned','heavy_12_aligned']
    labels=['真实轨迹 3 路','真实轨迹复制 6 路','真实轨迹复制 12 路','12 路错峰',
            '诊断 12 路 · 11／20 ms','诊断 12 路 · 6／180 ms']
    fig,(ax,trace)=plt.subplots(2,1,figsize=(10,7.5),layout='constrained')
    x=np.arange(len(names))
    ax.bar(x-.18,[data[n]['offered']*100 for n in names],.34,color='#487fba',label='按请求与历史耗时估算')
    for i,n in enumerate(names):
        m=data[n].get('measured')
        if m and m['rows']==data[n]['requests']:
            ax.bar(i+.18,m['api_busy']*100,.34,color='#cf6a28',hatch='//',label='真板 DPU API 区间占比' if i==0 else '')
        else:
            ax.text(i+.18,2,'缺',ha='center',color='0.35')
    ax.set(xticks=x,xticklabels=labels,ylabel='全程负载（%）',ylim=(0,105))
    ax.tick_params(axis='x',labelrotation=10)
    ax.legend(loc='upper left')
    for n,style,color in zip(names[2::],[ ':','-.','--','-'],['#176994','#48917d','#cf6a28','#623d9b']):
        m=data[n].get('measured')
        if m and m['rows']==data[n]['requests']:
            trace.stairs(np.array(m['busy_1s'])*100,np.arange(25),label=labels[names.index(n)],linestyle=style,color=color,linewidth=2)
    trace.axhline(70,color='.4',lw=1,label='工程目标下限（70%）')
    trace.set(xlabel='每档回放时间（秒）',ylabel='单秒 API 区间占比（%）',xlim=(0,24),ylim=(0,105))
    trace.legend(loc='center right')
    fig.savefig(folder/'capacity_api_busy.png',dpi=160)
    plt.close(fig)


def contact(folder):
    data=read(folder/'contact_technical_verified.json')
    fig,(ax,observed)=plt.subplots(1,2,figsize=(10,4.35),layout='constrained')
    for index,case in enumerate(data['cases']):
        track=case['samples']
        hit=bool(case['contacts'])
        positive=case['label']=='positive'
        ax.plot([r['position'][0] for r in track],[r['position'][1] for r in track],
                '-' if positive else '--',color='#2878b5' if positive else '#b34b32',
                label='对准门杆扫掠' if positive else '三档居中扫掠（轨迹重合）' if index==1 else None)
        if hit:
            p=case['contacts'][0]['position']
            ax.scatter(p[0],p[1],marker='x',s=90,zorder=5,color='black')
    ax.axvline(data['cases'][0]['gate']['center'][0],color='.4',lw=1)
    ax.set(xlabel='航向位置（米）',ylabel='横向位置（米）',title='AirSim 门杆接触校准')
    ax.legend(fontsize=8)
    summary=read(folder/'collision_summary.json')
    titles={False:'无门杆接触',True:'有门杆接触',None:'观测不全'}
    stage=[(n,r) for n,r in summary['trials'].items() if n.startswith('formal')]
    if not stage:
        stage=[(n,r) for n,r in summary['trials'].items() if n.startswith(('dev','refine'))]
    observed.set(title='临界门对照' if any(n.startswith('formal') for n,_ in stage) else '临界门开发筛查')
    if stage:
        labels=[name.removeprefix('formal_').removeprefix('dev_') for name,_ in stage]
        y={False:0,True:1,None:2}
        for state,marker,color in ((False,'o','#24785c'),(True,'x','#b34b32'),(None,'s','#777777')):
            indices=[i for i,(_,r) in enumerate(stage) if r['contact'] is state]
            observed.scatter(indices,[y[state]]*len(indices),marker=marker,color=color,zorder=4)
        observed.set(xticks=range(len(stage)),xticklabels=labels,yticks=[0,1,2],yticklabels=list(titles.values()),ylim=(-.4,2.4))
        if any(n.startswith('formal') for n,_ in stage):
            observed.set_xlabel('配对编号 · F 为固定，C 为在线')
        observed.tick_params(axis='x',labelrotation=90)
    else:
        observed.set_axis_off()
        observed.text(.5,.5,'尚无临界门首跑',ha='center',va='center',transform=observed.transAxes)
    fig.savefig(folder/'physical_gate_contacts.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capacity',type=Path)
    parser.add_argument('--contact',type=Path)
    args=parser.parse_args()
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'], 'axes.unicode_minus':False})
    if args.capacity:
        capacity(args.capacity)
    if args.contact:
        contact(args.contact)
