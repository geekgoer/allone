"""Figures for the device-time, action and closed-loop evidence."""
from argparse import ArgumentParser
from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np

from .online_admission_figures import paired, save
from .run_fullroute import read
from .time_joint_study import MODELS


def device(out,where):
    x=list(csv.DictReader((out/'audit/time_transfer.csv').open(encoding='utf-8')))
    x=[r for r in x if r['layout']=='1']
    fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
    for k,(source,name) in enumerate((('historical','历史成本'),('measured','本轮真板成本'))):
        points=[float(r['target_slack_us'])/1000 for r in x if r['profile']==source]
        if points:ax.bar(np.arange(5)+(k-.5)*.34,points,.32,label=name)
    ax.axhline(0,color='.4',lw=.8)
    ax.set(xticks=range(5),xticklabels=('保留所有','去掉\n9.250 s','去掉\n9.266 s',
        '去掉\n9.274 s','去掉\n9.450 s'),ylabel='目标设备期限余量（ms）')
    ax.legend(frameon=False)
    ax.set_title('省下一次推理，时间能不能传给 Drone25 的 9.276 s 请求')
    save(fig,where,'01_释放时间与目标剩余预算')


def actions(out,where,data):
    price=read(out/'device/cost_summary.json')['models']
    plan=read(out/'formal/profile/profile.json')
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for m in MODELS:
        x=price[str(m)]['reserved_service_us']/1000
        y=plan['phase_mse']['entry/outward'][str(m)]
        ax[0].scatter(x,y*1000)
        ax[0].annotate(str(m),(x,y*1000),xytext=(4,4),textcoords='offset points')
    ax[0].axvline(6,color='.5',ls='--',label='预约连续设备窗口')
    ax[0].set(xlabel='一个模型的服务预留（ms）',ylabel=r'入弯外偏阶段教师 MSE（$\times 10^{-3}$）')
    ax[0].legend(frameon=False,fontsize=8)
    labels=('T','c','T+c','c+donor')
    for i,name in enumerate(labels):
        z=[r for r in data['actions'] if r['arm']=='C' and r['kind']==name]
        ax[1].bar(i,len(z),.58,color='#295685')
        ax[1].bar(i,sum(r['status']=='adopted' for r in z),.34,color='#1d8b71')
    ax[1].set(xticks=range(len(labels)),xticklabels=('只加频','只换模','加频并换模','换模且同伴让出'),
              ylabel='正式在线 C 的实际动作次数')
    ax[1].bar([],[],color='#295685',label='安装')
    ax[1].bar([],[],color='#1d8b71',label='按时采用')
    ax[1].legend(frameon=False)
    fig.suptitle('模型的计算代价、候选依据与现场实际采用')
    save(fig,where,'02_模型时间与动作采用')


def dispatch(out,where,data):
    selected=data['swaps']
    if not selected:
        selected=read(out/'analysis/technical/time_joint_audit.json')['swaps']
    if not selected:
        p=out/'analysis/formal/dispatch.csv'
        selected=list(csv.DictReader(p.open(encoding='utf-8'))) if p.stat().st_size else []
    if not selected:return
    q=next((x for x in selected if x.get('head_status')=='adopted' and
            x.get('peer_status')=='adopted' and x.get('head_model')!=x.get('peer_model')),selected[0])
    start=float(q['at_ns'])/1e6
    fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
    for i,k in enumerate(('head','peer')):
        ys=(q.get(k+'_input_ms'),q.get(k+'_dpu_ms'),q.get(k+'_adopt_ms'))
        for j,(t,s,lab) in enumerate(zip(ys,('o','s','D'),('输入已就绪','DPU 实际开算','飞控实际采用'))):
            if t not in (None,''):
                ax.scatter(float(t)-start,i,marker=s,s=55,color=('#295685','#ad471a','#007b68')[j],
                    label=lab if i==0 else None,zorder=2)
    ax.axvline(0,color='.45',lw=.9,label='DPU 空闲时选择')
    ax.set(yticks=(0,1),yticklabels=(q['head_vehicle']+'（原先）',q['peer_vehicle']+'（原后）'),
           ylim=(-.45,1.45),xlabel='距派发决定（ms）',title=q['run']+' · '+('实际换序' if q['swapped'] in (True,'True') else '保留原序'))
    ax.grid(axis='x',alpha=.2);ax.legend(frameon=False,loc='upper center',ncols=2,bbox_to_anchor=(.5,-.2))
    save(fig,where,'03_真实就绪派发与采用')


def peers(data,where):
    pairs=[q for q in data['pairs'] if q['arm']=='C' and q['reference'] in ('A','B','S') and q['comparable']]
    fig,ax=plt.subplots(figsize=(8.1,4.3),layout='constrained')
    for i,(base,lab) in enumerate((('A','全程固定'),('B','单模型在线'),('S','关闭换序'))):
        group=[q for q in pairs if q['reference']==base]
        for q in group:
            dx=(q['block']-3.5)*.052
            ax.scatter(i+dx,q['worst_delta_cm'],color='#295685',s=17,alpha=.55)
            if q['worst_donor_delta_cm'] is not None:
                ax.scatter(i+dx,q['worst_donor_delta_cm'],marker='d',color='#ad471a',s=30)
    ax.scatter([],[],color='#295685',s=17,label='整队最不利的单机单门变化')
    ax.scatter([],[],marker='d',color='#ad471a',s=30,label='主动让出者的第三门最不利变化')
    ax.axhline(0,color='.4',lw=.8)
    ax.set(xticks=range(3),xticklabels=('全程固定','单模型在线','关闭换序'),
           ylabel='联合 C 相对各组的净空差（cm）',title='全队均值改善时，也核对飞得更紧的同伴')
    ax.legend(frameon=False)
    ax.grid(axis='y',alpha=.2)
    save(fig,where,'05_最不利单机与让出同伴')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('root',type=Path)
    out=p.parse_args().root
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                         'pdf.fonttype':42,'axes.unicode_minus':False})
    d=out/'figures';d.mkdir(exist_ok=True)
    device(out,d)
    formal=out/'analysis/formal/time_joint_audit.json'
    if formal.exists():
        data=read(formal)
        actions(out,d,data)
        dispatch(out,d,data)
        paired(data,d)
        peers(data,d)
