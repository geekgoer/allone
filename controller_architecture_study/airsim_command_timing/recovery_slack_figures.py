"""Plot old incidents and new frozen flight comparisons, with source denominators."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .gust45_figures import save
from .run_fullroute import read

COLORS=('#2d5f94','#008570','#bd5836','#775599','#555555')
LABELS={'Aeq':'全程固定','Bq':'路线预排','B1':'静态预留','B2':'基础优先','C6':'恢复余量'}


def incidents(out,data):
    rows=[r for r in data['incidents'] if r['stage']=='formal' and r['named_contact']]
    fig,ax=plt.subplots(len(rows),2,figsize=(11,7),squeeze=False,layout='constrained')
    for row,(a,b) in zip(rows,ax):
        t=row['last_adopt_us']; h=t+250000
        pts=[(t,'上一条采用'),(row['dispatch_us'],'本次未算'),(row['next_enabled_release_us'],'下一次发布'),(h,'250 ms 到期')]
        y=(.23,.62,.25,.78)
        for k,((time,label),yy) in enumerate(zip(pts,y)):
            a.scatter((time-t)/1000,yy,color=COLORS[k],marker=('o','X','v','|')[k],s=78)
            a.annotate(label,((time-t)/1000,yy),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
        a.set(ylim=(0,1.15),xlim=(-26,385),yticks=[],title=f"{row['vehicle']} · 请求 {row['tag']}")
        g=row['trajectory']
        tr=[(g.get('forward'),'首次过门'),(g.get('contact'),'具名碰杆')]
        for k,(x,l) in enumerate(tr):
            if x:
                xx=(x[0]-t)/1000
                b.errorbar(xx,.3+k*.28,xerr=x[1]/2000,color=COLORS[k],fmt=('o','X')[k])
                b.annotate(l,(xx,.3+k*.28),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
        if 'max_forward_us' in g:
            n=(g['max_forward_us']-t)/1000
            b.axvline(n,ls=':',lw=.8,color=COLORS[4])
            b.annotate(f"最远前进 {g['max_forward_m']:.2f} m",(n,.78),xytext=(0,4),ha='center',
                       textcoords='offset points',fontsize=8)
        b.set(xlim=(-140,3800),ylim=(0,1.05),yticks=[],title='同一条飞行轨迹')
    for a in ax[-1]:a.set_xlabel('距上一条采用（ms）')
    fig.suptitle('三架飞机首次穿过第三门后，均折返回门杆附近')
    save(out,fig,'01_旧实验从第一次漏更到折返碰杆')


def decision_plot(out,data,new):
    x=[r for r in data['incidents'] if r['stage']=='formal' and r['status']=='late_before_dpu']
    fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for i,r in enumerate(x):
        mark='X' if r['named_contact'] else 'o'
        ax[0].scatter(i,r['next_enabled_gap_us']/1000,marker=mark,color=COLORS[2 if r['named_contact'] else 0],s=33)
    ax[0].axhline(0,color=COLORS[4],lw=.8);ax[0].axhline(55,color=COLORS[4],lw=.8,ls='--',label='粗筛交付 55 ms')
    ax[0].set(xlabel='首失约架次（每架每场只计一次）',ylabel='下一次发布到保持期限的余量（ms）')
    ax[0].legend(frameon=False)
    d=data['dispatch']['formal']
    counts=(d.get('visible_dispatches',0),d.get('original_diff_from_edf',0),
            d.get('at_most_one',0),d.get('cannot_both_rank_differ',0),len(new.get('swaps',[])))
    names=('有就绪快照','真实 EDF 会换人','相邻两条至多一条','上述情形基础／余量排序分歧','本轮记录实际交换')
    ax[1].barh(names,[max(1,n) for n in counts],color=COLORS[:len(counts)])
    for i,n in enumerate(counts):
        ax[1].text(max(1,n)*1.08,i,f'{n:,}',va='center')
    ax[1].set(xscale='log',xlim=(.8,max(counts)*2.5),xlabel='决策次数（对数轴，零值标零）')
    ax[1].invert_yaxis()
    fig.suptitle('恢复余量把能接上与接不上区分开，换序仍受设备时间限制')
    save(out,fig,'02_恢复余量与派发判断')


def cost_plot(out,data):
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.4),layout='constrained')
    arms=[a for a in LABELS if any(r['arm']==a for r in data['runs'])]
    for i,arm in enumerate(arms):
        color=COLORS[i]
        for r in data['runs']:
            if r['arm']!=arm or r.get('wait95_ms') is None:continue
            ax[0].scatter(i+(r['block']%5-2)*.045,r['wait95_ms'],s=27,marker='X' if r['contact'] else 'o',
                          edgecolor=color,facecolor=color if r['timing'] else 'none')
            ax[1].scatter(r['dpu_us']/1000,r.get('withdrawals',0),s=30,marker='X' if r['contact'] else 'o',
                          color=color,alpha=.6)
        ax[1].scatter([],[],s=26,color=color,label=LABELS[arm])
    ax[0].set(xticks=range(len(arms)),xticklabels=[LABELS[a] for a in arms],ylabel='各场实测就绪排队 P95（ms）')
    ax[1].set(xlabel='整场 DPU 实耗（ms）',ylabel='起飞后主动撤回条数')
    ax[1].legend(frameon=False,fontsize=8)
    for a in ax:a.grid(alpha=.2)
    fig.suptitle('等待、算力和主动撤回 · 叉号为具名碰杆')
    save(out,fig,'03_设备排队与实际撤回')


def formal_plot(out,data):
    fig,ax=plt.subplots(2,2,figsize=(10.5,6.7),layout='constrained')
    arms=[a for a in LABELS if any(r['arm']==a for r in data['runs'])]
    wind={'calm':0,'wind+':1,'wind-':2}
    for i,arm in enumerate(arms):
        color=COLORS[i]
        selected=[r for r in data['runs'] if r['arm']==arm]
        ax[0,0].bar(i-.15,sum(bool(s.get('continuity_gaps')) for s in selected),width=.28,color=color,
                    alpha=.55,label='断更' if i==0 else None)
        ax[0,0].bar(i+.15,sum(s['contact'] is True for s in selected),width=.28,color=color,hatch='//',
                    label='碰杆' if i==0 else None)
        n=len(selected)
        ax[0,0].text(i-.32,n*.78,f"{sum(r['finished'] is True for r in selected)}/{n}",fontsize=8)
        for a,m,label in ((ax[0,1],'min_cm','最紧过门净空（cm）'),(ax[1,0],'bend_cm','整弯横偏（cm）'),
                          (ax[1,1],'dpu_us','全场 DPU 实耗（ms）')):
            for r in selected:
                v=r.get(m); x=r['block']+(i-2)*.11
                z=('o','s','^')[wind[r['condition']]]
                if v is not None and (r['finished'] or m=='dpu_us'):
                    a.scatter(x,v if m!='dpu_us' else v/1000,s=25,marker=z if r['finished'] else 'x',
                              color=color,alpha=.8)
                else:
                    a.scatter(x,.04,marker='x',color=color,s=18,transform=a.get_xaxis_transform())
            a.set(xlabel='冻结布局',ylabel=label,xticks=sorted({r['block'] for r in data['runs']}))
    ax[0,0].set(xticks=range(len(arms)),xticklabels=[LABELS[k] for k in arms],ylabel='发生场数',
                 yticks=range(0,19,3),ylim=(0,18))
    ax[0,0].legend(loc='upper center',ncols=2,frameon=False)
    ax[0,0].set_title('数字为无接触完赛／首跑')
    handles=[plt.Line2D([],[],ls='',marker='o',color=COLORS[i],label=LABELS[a]) for i,a in enumerate(arms)]
    handles.extend(plt.Line2D([],[],ls='',marker=z,color='#333',label=l) for z,l in
                   (('o','无风'),('s','正风'),('^','反风'),('x','缺测或未完赛')))
    fig.legend(handles=handles,loc='outside lower center',ncols=5,frameon=False,fontsize=8)
    for a in ax.flat:a.grid(axis='y',alpha=.2)
    fig.suptitle('45 机正式首跑 · 断更、碰杆与闭环质量')
    save(out,fig,'04_正式首跑的连续性和飞行结果')


def control_window(out,root,stage,data):
    misses=[x for x in data['incidents'] if x.get('prior_visible_swap') and x.get('named_contact')]
    withdrawn=[x for x in data['withdrawals'] if x.get('next_adopt_us')]
    if not (misses or withdrawn):return
    fig,ax=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
    if misses:
        r=misses[0]
        q=r['prior_visible_swap'];first=r['previous_device']
        actual=(q['before_slack_us'],q['after_slack_us'],q['peer_slack_us'])
        ax[0].barh(['维持原序：后机','改序反事实：后机','改序反事实：先机'],
                   [v/1000 for v in actual],color=COLORS[:3])
        ax[0].axvline(0,color=COLORS[4],lw=.9)
        ax[0].set(xlabel='设备与交付余量（ms）',
                  title=f"{r['vehicle']} 与 {first['vehicle']} · 均已就绪")
    if withdrawn:
        r=withdrawn[0]
        flight=read(root/stage/r['run']/'result.json')
        journal=flight['requests']
        path=root/stage/r['run']/'adoption_audit.json'
        views=read(path)[r['vehicle']]['events']
        t=r['release_ms']
        reference=flight['server_origin_ns']
        lookup={x['id']:(x['adopted_ns']-reference)/1e6 for x in views if x.get('accepted') and x.get('adopted_ns')}
        for i,k in enumerate((r['old_version'],r['tag'],r['next_base'])):
            j=journal[k-1]
            ax[1].scatter(j['release_ms']-t,i,s=38,edgecolor=COLORS[0],facecolor='none',label='发布位置' if i==0 else None)
            if k in lookup:
                ax[1].scatter(lookup[k]-t,i,s=42,marker='d',color=COLORS[1],label='飞控采用' if i==0 else None)
                ax[1].plot([j['release_ms']-t,lookup[k]-t],[i,i],color=COLORS[0],lw=.9)
        ax[1].axvline(r['next_adopt_us']/1000+r['actual_hold_left_us']/1000-t,color=COLORS[2],ls='--',lw=.8,
                      label='旧控制保持期限')
        ax[1].set(yticks=range(3),yticklabels=['原来在用','额外更新（撤回）','下一条基础更新'],
                  xlabel='距撤回任务原定发布时间（ms）',title=f"{r['run']} · {r['vehicle']}")
        ax[1].legend(frameon=False,fontsize=8)
    fig.suptitle('设备快饱和时，临时换先后和提前少接一次的区别')
    save(out,fig,'05_就绪任务交换与真实恢复窗口')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('root',type=Path)
    a=p.parse_args()
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                         'pdf.fonttype':42,'axes.unicode_minus':False})
    out=a.root/'figures';out.mkdir(exist_ok=True)
    old=a.root/'audit/historical_full/audit.json'
    previous=read(old if old.exists() else a.root/'audit/historical/audit.json')
    development=read(a.root/'analysis/development/audit.json')
    incidents(out,previous);decision_plot(out,previous,development);cost_plot(out,development)
    alternate=dict(development,incidents=previous['incidents'])
    control_window(out,a.root,'development',alternate)
    formal=a.root/'analysis/formal/audit.json'
    if formal.exists():formal_plot(out,read(formal))
