"""Draw measured phase rankings, installation evidence and flight coverage."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .run_fullroute import read
from .fullroute_plan import SPEED, reference


def draw(out):
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    board=read(out/'phase_summary.json')
    fig,axes=plt.subplots(3,2,figsize=(11,8),sharex=True,sharey=True,layout='constrained')
    phases=['直段 · 偏差扩大','直段 · 其他','入弯 · 偏差扩大','入弯 · 其他','出弯 · 偏差扩大','出弯 · 其他']
    for ax,(group,frontier),title in zip(axes.flat,board['stages'].items(),phases):
        for i,r in board['models'].items():
            stats=r['groups']['development'].get(group)
            if not stats:
                continue
            t=r['costs']['run_api_wall_us']['p99']/1000
            ax.scatter(t,stats['int8_mse'],marker='^' if int(i) in frontier else 'o',
                       color='#D55E00' if int(i) in frontier else '#0072B2',s=25)
            offset={'4':(-11,-9),'12':(5,5),'13':(-13,5),'15':(5,-8),'18':(-10,-8),'8':(-11,7)}
            ax.annotate(i,(t,stats['int8_mse']),xytext=offset.get(i,(4,4)),textcoords='offset points',fontsize=8)
        ax.set(title=title,xscale='log',yscale='log',xlim=(.058,15),ylim=(.0036,.15))
    axes[1,0].set_ylabel('INT8 对教师的标准化均方误差')
    for ax in axes[-1]:
        ax.set_xlabel('真板 DPU API P99（毫秒）')
    fig.suptitle('真板十八模型 · 同一批开发状态 · 三角标记成本与误差前沿')
    fig.savefig(out/'phase_int8.png',dpi=160)
    plt.close(fig)
    old=read(out/'historical_versions.json')
    current=(read(out/'mechanism_summary.json')['observed'] if (out/'mechanism_summary.json').exists() else {})
    installed=[(run,d) for run in current.values() for d in run.get('decisions',[]) if d['status']=='installed']
    fig,axes=plt.subplots(2 if installed else 1,1,figsize=(10,4.4 if installed else 2.8),
                          layout='constrained',squeeze=False)
    ax=axes[0,0]
    r=next(row for row in old['events'] if row['expected']==97)
    instant=r['ready_ns']
    a=[('输入就绪',r['ready_ns']),('发令',r['sent_ns']),('确认新命令',r['ack_ns']),
       ('旧规则复核',instant+3_000_000)]
    for i,(name,t) in enumerate(a):
        x=(t-instant)/1e6
        ax.scatter(x,0,c='#D55E00' if i==3 else '#0072B2')
        ax.annotate(name,(x,0),xytext=(5,13 if i%2==0 else -24),textcoords='offset points',fontsize=9)
    ax.axhline(0,lw=.7,c='gray')
    ax.set(title='历史失败 · 旧状态停在 94，正常发出并确认 97',xlim=(-.14,3.5),ylim=(-1,1),yticks=[],
           xlabel='距输入就绪的毫秒数')
    if installed:
        run,d=installed[0]
        ax=axes[1,0]
        first=next(c for c in d['candidates'] if c['decision']=='installed')
        found={int(k):v for k,v in run['all_adoptions'].items()}
        affected=[found[p['id']] for p in first['patch'] if p['id'] in found and found[p['id']]['on_time']]
        br=d['prepared_ns']/1e6
        events=[('预备',br),('匹配确认',d['confirmed_ns']/1e6),('安装',d['finished_ns']/1e6)]+[
                e for a in affected for e in [('修改后发布',a['release_ms']),('飞控采用',a['adoption_upper_ns']/1e6)]]
        for i,(title,t) in enumerate(events):
            ax.scatter(t-br,i,color='#009E73' if title=='飞控采用' else '#0072B2')
            ax.annotate(title,(t-br,i),xytext=(5,1),textcoords='offset points',fontsize=9)
        ax.set_title('本轮机制试飞 · 匹配新状态后安装并查到采用')
        ax.set(xlabel='距预备的毫秒数',yticks=[],xlim=(-8,max(t-br for _,t in events)*1.12))
    fig.savefig(out/'version_timeline.png',dpi=160)
    plt.close(fig)
    if current:
        decisions=[d for run in current.values() for d in run.get('decisions',[])]
        fig,(a,b)=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
        verdict=Counter(c['decision'] for d in decisions for c in d['candidates'])
        labels={'installed':'安装','shadow':'影子通过','one_install_per_observation':'同次已选别案',
                'waiting_matching_sample':'缺匹配采样','waiting_ack':'等采用','deadline_or_hold':'时序或保持',
                'missing_matching_state':'缺同伴匹配状态','demand_vanished':'重新确认无需求'}
        entries=verdict.most_common()
        a.barh(range(len(entries)),[v for _,v in entries],color='#0072B2')
        a.set(yticks=range(len(entries)),yticklabels=[labels.get(k,k) for k,_ in entries],
              xlabel='候选数',title='三机开发与机制试飞的逐案结果')
        a.invert_yaxis()
        counts=Counter(len(c['affected']) for d in decisions for c in d['candidates'] if c['patch'])
        b.bar([1,2,3],[counts[k] for k in (1,2,3)],color='#009E73')
        b.set(xticks=(1,2,3),xlabel='候选涉及的飞机数',ylabel='候选数',title='根据预约重叠确定范围')
        fig.savefig(out/'mechanism_funnel.png',dpi=160)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(8.7,4.5),layout='constrained')
        styles={'fixed5':('固定 5','#0072B2','o'),'fixed9':('固定 9','#D55E00','^'),
                'routeB':('预排 B','#009E73','s'),'mechanism':('安装机制组','#9B56A1','D'),
                'shadow':('影子组','#7B7B7B','v')}
        used=set()
        for key,r in current.items():
            if r.get('team_turn_cm') is not None:
                seq,arm=key.split('_',1)
                label,color,mark=styles[arm]
                ax.scatter(r['dpu_us']/1000,r['team_turn_cm'],c=color,marker=mark,label=label if arm not in used else None)
                offsets={'02':(8,5),'07':(-16,4),'01':(9,5),'10':(9,-6)}
                ax.annotate(seq,(r['dpu_us']/1000,r['team_turn_cm']),xytext=offsets.get(seq,(6,4)),
                            textcoords='offset points',fontsize=8)
                used.add(arm)
        ax.set(xlabel='真板 DPU API 实耗（毫秒）',ylabel='全队六弯等效横偏（厘米）',
               title='三机开发与机制试次 · 同一 44.4 毫秒上限')
        ax.legend(frameon=False,ncol=3,loc='upper center')
        ax.set_ylim(4.5,6.26)
        fig.savefig(out/'mechanism_flight_scores.png',dpi=160)
        plt.close(fig)
    if (out/'single_summary.json').exists():
        fig,axes=plt.subplots(1,3,figsize=(11,3.6),sharey=True,layout='constrained')
        for block,ax in enumerate(axes,1):
            for arm,label,color in (('fixed5','固定 5','#333333'),('fixed9','固定 9','#0072B2'),
                                    ('entry9','入弯使用 9','#D55E00')):
                file=out/'single'/f'{block:02}_bend_1500_{arm}.json'
                if not file.exists():
                    continue
                raw=read(file)
                x,y=np.asarray([r['position'][:2] for r in raw['trace']]).T
                ok=(x>=3.8)&(x<=8.85)
                e=[100*(p-reference(raw['config']['layout'],t/SPEED)[1]) for t,p in zip(x[ok],y[ok])]
                ax.plot(x[ok],e,color=color,label=label)
                ax.axvline(raw['gate']['center'][0],c='#666666',lw=.75,ls=':')
            ax.axhline(0,c='gray',lw=.6)
            ax.set_title(f'区组 {block}')
            ax.set_xlabel('纵向位置（米）')
        axes[0].set_ylabel('相对参考轨迹的横偏（厘米）')
        axes[0].legend(frameon=False,fontsize=8)
        fig.suptitle('单机弯道开发 · 点线标实门 · 未配对合格的轨迹也保留')
        fig.savefig(out/'short_model_bend.png',dpi=160)
        plt.close(fig)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    draw(p.parse_args().out)
