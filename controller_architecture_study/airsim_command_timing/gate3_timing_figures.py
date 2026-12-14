"""Publication figures for the four Gate 3 questions."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .gust45_figures import save
from .run_fullroute import read


def rows(p):
    if not p.is_file():
        return []
    with p.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def history(out,dst):
    data=rows(out/'offline/window_map.csv')
    if not data:
        return
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.4),sharex=True,sharey=True,layout='constrained')
    for ax,shape,label in zip(axes,['single','reverse'],['单弯','反向双弯']):
        rs=[r for r in data if r['shape']==shape]
        key=(rs[0]['run'],rs[0]['vehicle'])
        chosen=[r for r in rs if (r['run'],r['vehicle'])==key]
        gate2=(float(chosen[0]['gate2_cross_ms'])-float(chosen[0]['gate3_cross_ms']))
        ax.axvline(0,color='#333333',lw=1,label='第 3 门')
        ax.axvline(gate2,color='#b24d2b',ls='--',lw=1,label='第 2 门')
        for r in chosen:
            y=int(r['number'])
            center=float(r['t'])-float(r['gate3_cross_ms'])
            ax.plot([center-30,center+30],[y,y],color='#898989',lw=3,alpha=.65)
            ax.scatter(center,y,color='#315d80',marker='|',s=95)
            ax.scatter(-float(r['lead_ms']),y,color='#008570',marker='s',s=26)
        ax.scatter([],[],color='#315d80',marker='|',label='原发布与 ±30 ms')
        ax.scatter([],[],color='#008570',marker='s',label='飞控采用')
        ax.set(yticks=range(1,5),yticklabels=('第 1 次','第 2 次','第 3 次','第 4 次'),
               title=label+' · '+key[1],xlabel='相对真实穿过第 3 门的时刻（ms）',ylim=(.6,4.4))
        ax.grid(axis='x',alpha=.2)
        ax.legend(fontsize=8,frameon=False,loc='upper left')
    fig.suptitle('第三道门前四次加密更新 · 每类一条原表真板轨迹')
    save(dst,fig,'01_第三门前四个更新时刻')


def effects(out,dst):
    audits=[out/'analysis'/name/'action_summary.json' for name in ('development','replication','extension')]
    data=[(path.parent.name,r) for path in audits if path.is_file() for r in read(path)['effects']]
    if not data:
        return
    fig,axs=plt.subplots(2,2,figsize=(9.2,6.0),sharex=True,sharey=True,layout='constrained')
    colors={'E-':'#315d80','E+':'#b24d2b','L-':'#315d80','L+':'#b24d2b','K3':'#785296',
            'K7':'#008570','repeat':'#555555','M4-':'#315d80'}
    markers={'E-':'^','E+':'v','L-':'^','L+':'v','K3':'D','K7':'s','repeat':'x','M4-':'<'}
    repeats=[abs(r['delta_gate3_cm']) for _,r in data if r['arm']=='repeat' and r['delta_gate3_cm'] is not None]
    noise=max(1.,float(np.median(repeats))) if repeats else 1.
    for shape,panels,name in zip(('single','reverse'),axs,('单弯','反向双弯')):
        for cond,ax,weather in zip(('calm','gust'),panels,('无风','突风')):
            group=[r for _,r in data if r['shape']==shape and r['condition']==cond]
            ax.axhspan(-noise,noise,color='#eeeeee',zorder=0)
            for r in group:
                x=r['action_lead_ms']; y=r['delta_gate3_cm']; a=r['arm']
                if x is None or y is None:
                    continue
                opts=dict(edgecolors=colors[a],facecolors=colors[a] if r['qualified'] else 'none')
                if a=='repeat':
                    opts=dict(color=colors[a])
                ax.scatter(x,y,marker=markers[a],s=37,alpha=.85,**opts)
            ax.axhline(0,color='#555555',lw=.75)
            ax.axvline(0,color='#777777',ls=':',lw=.75)
            ax.set(title=name+' · '+weather+f'（{len(group)} 对）')
            ax.grid(alpha=.15)
    for ax in axs[-1]:
        ax.set_xlabel('该条命令采用时距离第 3 门（ms，正数为门前）')
    for ax in axs[:,0]:
        ax.set_ylabel('比原表多留的净空（cm）')
    for arm,label in (('E-','提前'),('E+','推迟'),('K3','换模型 3'),('K7','换模型 7'),('repeat','同表重复')):
        axs[0,0].scatter([],[],c=colors[arm],marker=markers[arm],label=label)
    axs[0,0].legend(ncol=2,fontsize=7,frameon=False,loc='best')
    fig.suptitle(f'同等次数如何改变穿门 · 灰带 ±{noise:.2f} cm · 空心点未达到严格配对')
    save(dst,fig,'02_同次数的净空收益')


def timeline(out,dst,raw_source):
    base=out/'analysis/technical'
    commands=rows(base/'midpoint_adoption.csv')
    tracks=rows(base/'track_gate3.csv')
    if not commands or not tracks:
        return
    fig,(a,b)=plt.subplots(2,1,figsize=(8.8,5.3),layout='constrained')
    variants=(('B0','原表','#315d80'),('E-','提前预排','#008570'),('force_early','现场安装的早移','#b24d2b'))
    events=(('发布','release_ms','|'),('采样','sample_ms','o'),('开始','dpu_start_ms','^'),
            ('结束','dpu_end_ms','D'),('飞控采用','adopt_ms','s'),('回执','receipt_ms','v'))
    reference=min(float(r['original_ms']) for r in commands if r['arm']=='B0')
    for y,(arm,label,color) in enumerate(variants):
        j=next((q for q in commands if q['arm']==arm and float(q['original_ms'])==reference),None)
        if j is None:
            continue
        for text,field,marker in events:
            if j[field]:
                a.scatter(float(j[field])-reference,y,color=color,marker=marker,s=36)
        if arm=='force_early':
            raw=read(raw_source/'technical/dev_1_force_early/result.json')
            decision=next(x['risk_decision'] for x in raw['requests'] if x.get('risk_decision',{}).get('status')=='timing_installed')
            for label,key,style in (('匹配状态到达','visible_ns',':'),('PS 提交','commit_ns','--')):
                a.axvline(decision[key]/1e6-reference,color='#777777',lw=1,ls=style,label=label)
        q=[(float(t['longitudinal_m']),float(t['lateral_cm'])) for t in tracks if t['run']==f'dev_1_{arm}' and
           -4<=float(t['longitudinal_m'])<=.65]
        if q:
            b.plot(*np.array(q).T,color=color,label=label,ls=('-','--','-.')[y])
    for text,_,marker in events:
        a.scatter([],[],color='#414141',marker=marker,s=32,label=text)
    a.axvline(0,color='#777777',lw=.8,ls=':')
    a.set(yticks=range(3),yticklabels=[stem[1] for stem in variants],ylim=(-.45,2.9),
          xlabel='相对原表发布（ms）')
    a.legend(fontsize=7,ncol=8,frameon=False,loc='upper center')
    b.axvline(0,color='#777777',lw=.8,ls=':')
    b.set(xlabel='距门面的沿程位置（m）',ylabel='门横轴位置（cm）')
    b.legend(fontsize=8,frameon=False)
    for ax in (a,b): ax.grid(alpha=.18)
    fig.suptitle('同一条控制从计划到采用 · 三机技术对照，现场动作由测试许可')
    save(dst,fig,'03_同一逻辑命令的采用与轨迹')


def formal(out,dst):
    p=out/'analysis/formal/fleet_summary.json'
    if not p.is_file():
        return
    data=read(p)['runs']
    fig,axes=plt.subplots(2,4,figsize=(12,5.5),layout='constrained')
    colors=('#315d80','#008570','#785296','#b24d2b')
    marks=('s','o','D','^')
    names=('Aeq','B','Bphi','C4-T')
    merged=not any(r['arm']=='Bphi' for r in data.values())
    for i,(cond,weather) in enumerate((('calm','无风'),('gust','突风'))):
        for k,(metric,label) in enumerate((('min_cm','最紧净空（cm）'),('bend_cm','整弯横偏（cm）'),
                                          ('dpu_us','实际 DPU（ms）'),('contact','接触与完赛'))):
            ax=axes[i,k]
            for j,arm in enumerate(names):
                subset=[r for r in data.values() if (r['condition'],r['arm'])==(cond,arm)]
                symbol='B（同 Bφ）' if arm=='B' and merged else arm
                if arm=='C4-T' and subset and all(r.get('observer_only') for r in subset):
                    symbol='C4-T 观察'
                for n,r in enumerate(subset):
                    y=r.get(metric)
                    if metric=='contact':
                        y=2 if y is True else 0 if r.get('finished') and y is False else 1
                    if y is not None:
                        ax.scatter(r['block']+(j-1.5)*.15,y/(1000 if metric=='dpu_us' else 1),
                                   c=colors[j],marker=marks[j],s=33,label=symbol if n==0 else None)
                    else:
                        ax.scatter(r['block']+(j-1.5)*.15,.045,c=colors[j],marker='x',
                                   s=33,transform=ax.get_xaxis_transform(),label=symbol if n==0 else None)
            ax.set(title=weather+' · '+label,xticks=range(1,7),xlim=(.6,6.4))
            if i: ax.set_xlabel('预先冻结的区组')
            if k==3: ax.set(yticks=(0,1,2),yticklabels=('无接触完赛','失败或未知','碰杆'),ylim=(-.4,2.4))
            ax.grid(alpha=.18)
    axes[0,0].legend(fontsize=8,frameon=False,ncol=2)
    fig.suptitle('45 机同预算正式首跑 · 叉号表示该指标缺失')
    save(dst,fig,'04_四十五机逐区组正式对照')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('figures',type=Path)
    parser.add_argument('--raw',type=Path)
    a=parser.parse_args()
    a.figures.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    for draw in (history,effects,formal):
        draw(a.out,a.figures)
    timeline(a.out,a.figures,a.raw or a.out)
