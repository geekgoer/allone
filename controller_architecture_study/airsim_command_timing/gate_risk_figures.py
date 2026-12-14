"""Publication plots with known denominators and unpaired trials left visible."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .gate_risk import PREVIOUS, gate_frame, truth
from .gust45_figures import save
from .run_fullroute import read


COLORS={'A':'#315d80','B':'#008570','C3':'#b24d2b','Aeq':'#785296'}
SYMBOLS={'A':'s','B':'o','C3':'^','Aeq':'v'}


def risk_figure(out):
    f=read(out/'risk_fit.json')
    with (out/'risk_rows.csv').open(encoding='utf-8') as stream:
        rows=[r for r in csv.DictReader(stream) if r['split']=='historical_holdout']
    k=f['selected']
    selected={}
    for r in sorted(rows,key=lambda x:float(x['decision_ns'])):
        t=float(r['tau_s'])
        band=next(i for i,s in enumerate(f['horizons']) if t<=s)
        selected.setdefault((r['run'],r['vehicle'],r['gate'],band),r)
    rows=list(selected.values())
    fig,ax=plt.subplots(1,2,figsize=(9.2,3.7),layout='constrained')
    y=100*np.array([float(r['actual_y_m']) for r in rows])
    pred=100*np.array([float(r[k+'_y_m']) for r in rows])
    r=np.max(np.abs(np.r_[y,pred]))*1.05
    ax[0].plot([-r,r],[-r,r],ls='--',lw=1,color='#555555')
    ax[0].scatter(y,pred,s=12,facecolor='#008570',alpha=.4,edgecolor='none')
    ax[0].set(xlim=(-r,r),ylim=(-r,r),xlabel='原表下实际穿门横向位置（cm）',
              ylabel='决策时预计穿门横向位置（cm）',title=f'冻结方法 · {len(rows)} 个机门时间段')
    ax[0].set_aspect('equal')
    stats=f['metrics']['historical_holdout']
    for i,(m,label) in enumerate(zip(('current','coast','fit'),('当前偏差','匀速外推','分段拟合'))):
        d=stats[m]['alarms']['0.05']
        ax[1].barh(i,d['hits'],color=('#315d80','#008570','#b24d2b')[i])
        ax[1].text(d['hits']+.22,i,f"{d['hits']}／{d['total']}",va='center',fontsize=9)
    ax[1].set(yticks=range(3),yticklabels=('当前偏差','匀速外推','分段拟合'),
              xlabel='命中的实际最紧机门数',title='每个时间段使用相同的 5% 提醒名额')
    ax[1].set_xlim(0,1.25*max(d['alarms']['0.05']['hits'] for d in stats.values())+2)
    for a in ax:a.grid(alpha=.2,axis='x')
    fig.suptitle('照原表飞时，能提前辨认最紧的门吗？')
    save(out,fig,'01_过门位置预测与提醒命中')


def approach_figure(out):
    f=out/'risk_grouped_validation.json'
    if not f.is_file():return
    examples=read(f)['outward_and_returning']
    if not examples:return
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.6),layout='constrained',sharey=True)
    for ax,e,label in zip(axes,examples,('已在向左回','还在向右滑')):
        p=PREVIOUS/e['run']
        raw=read(p/'result.json')
        cfg=read(p/'config.json')['case']
        v=e['vehicle'];g=int(e['gate'])
        frame=gate_frame(cfg,cfg['vehicles'].index(v),g)
        track=read(p/'tracks.json')[v]
        origin=raw['server_origin_ns']; y,z,end=truth(track,origin,frame)
        j=next(j for j in raw['requests'] if j['tag']==int(e['tag']))
        s=j['rate_proposal']['sample_ns']/1e9
        delta=lambda row:(row['host_ns']-origin)/1e9-end
        scope=[(delta(row),100*((np.array(row['position'])-frame[0]) @ frame[2]))
               for row in track if -2.0<=delta(row)<=.05]
        x,d=np.array(scope).T
        ax.plot(x,d,color='#315d80',label='原表下的实际轨迹')
        ax.axvline(s-end,color='#777777',ls=':',lw=1)
        ax.scatter(0,100*e['ey_m'],marker='x',s=50,color='#b24d2b',label='当前横偏法的预计穿门')
        ax.scatter(0,100*(e['ey_m']+e['tau_s']*e['vy_mps']),marker='^',s=45,facecolor='none',
                   edgecolor='#008570',label='匀速外推的预计穿门')
        ax.scatter(0,100*y,s=25,color='#315d80',label='真实穿门')
        ax.set(title=f"{v} · {label}",xlabel='相对真实穿门时间（s）')
        ax.grid(alpha=.22)
    axes[0].set_ylabel('沿门横轴带符号位置（cm）')
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('两架飞机当时横偏相近，后面仍有反向弯和多次控制')
    save(out,fig,'01b_相近偏差不同横速的真实门前轨迹')


def horizon_figure(out):
    path=out/'risk_near_gate_validation.json'
    if not path.is_file():return
    f=read(path)
    keys=('0.36','0.72','1.8')
    x=np.arange(len(keys))
    fig,axs=plt.subplots(1,2,figsize=(9.2,3.8),layout='constrained')
    for offset,method,word,color,marker in ((-.18,'current','当前偏差','#315d80','o'),
            (0.,'coast','匀速外推','#008570','s'),(.18,'fit','分段拟合','#b24d2b','^')):
        rate=[f['by_horizon'][k][method]['alarms']['0.05'] for k in keys]
        count=[r['hits'] for r in rate]
        y=[f['by_horizon'][k][method]['median_y_cm'] for k in keys]
        axs[0].scatter(x+offset,count,color=color,marker=marker,label=word,s=45)
        axs[1].scatter(x+offset,y,color=color,marker=marker,label=word,s=45)
    for ax in axs:
        ax.set(xticks=x,xticklabels=('0–0.36','0.36–0.72','0.72–1.80'),
               xlabel='决策时预计距门（s）')
        ax.grid(alpha=.22,axis='y')
    axs[0].set(ylabel='命中的最紧机门数',ylim=(-1,33),title='每档 55 个提醒名额')
    axs[1].set(ylabel='横向落点绝对误差中位数（cm）',ylim=(0,14),title='每档 990 个机门')
    axs[0].legend(frameon=False,fontsize=8)
    fig.suptitle('临近门时更容易认出净空最紧的飞机 · 原表历史留出')
    save(out,fig,'01c_不同提前量下的风险识别')


def action_figure(out):
    path=out/'actions/action_effects.json'
    if not path.is_file():return
    rows=read(path)
    arms=('mid','m3','m7','combo')
    fig,axs=plt.subplots(1,2,figsize=(9.2,3.8),layout='constrained',sharey=True)
    for ax,blocks,name in zip(axs,((1,2),(3,4)),('单弯','反向双弯')):
        for r in rows:
            j=r['block']
            if j not in blocks or r['target_gain_cm'] is None:continue
            x=arms.index(r['arm'])+(-.07 if j==blocks[0] else .07)
            color='#315d80' if j==blocks[0] else '#b24d2b'
            ax.scatter(x,r['target_gain_cm'],marker='o' if j==blocks[0] else 's',s=48,
                       edgecolor=color,facecolor=color if r['qualifies'] else 'none')
        ax.axhline(0,color='#555555',lw=.8)
        ax.axhline(1,color='#777777',lw=.7,ls=':')
        ax.set(xticks=range(4),xticklabels=['插一次','换模型 3','换模型 7','插入加换模'],title=name)
        ax.grid(alpha=.18,axis='y')
    axs[0].scatter([],[],marker='o',color='#315d80',label='原向')
    axs[0].scatter([],[],marker='s',color='#b24d2b',label='镜像')
    axs[0].legend(frameon=False,fontsize=8)
    axs[0].set_ylabel('目标门净空相对原表变化（cm）')
    fig.suptitle('两种方向的配对首跑 · 空心表示超过配对门槛或未完整采用')
    save(out,fig,'02_动作收益与方向')


def formal_figure(out):
    path=out/'audit.json'
    if not path.is_file():return
    audit=read(path)
    fig,axes=plt.subplots(2,4,figsize=(12,5.4),layout='constrained')
    for i,(cond,label) in enumerate((('calm','无风'),('gust','突风'))):
        for j,(metric,title) in enumerate((('min_cm','最紧净空（cm）'),('bend_cm','整弯横偏（cm）'),
                                           ('dpu_us','实际 DPU（ms）'),('outcome','接触及完赛'))):
            ax=axes[i,j]
            for k,arm in enumerate(COLORS):
                offset=(k-1.5)*.14
                rows=[p for p in audit['runs'].values() if p['condition']==cond and p['arm']==arm]
                for n,r in enumerate(rows):
                    score=r.get(metric) if j<3 else 2 if r['contact'] is True else 0 if r['finished'] else 1
                    ax.scatter(r['block']+offset,score/(1000 if j==2 else 1) if score is not None else .04,
                               color=COLORS[arm],marker=SYMBOLS[arm] if score is not None else 'x',
                               transform=ax.transData if score is not None else ax.get_xaxis_transform(),
                               alpha=.87,s=34,label=arm if n==0 else None)
            ax.set(xticks=range(1,7),xlim=(.6,6.4),title=f'{label} · {title}')
            if j==3:
                ax.set(ylim=(-.4,2.4),yticks=(0,1,2),yticklabels=('无接触完赛','未完赛或未知','碰杆'))
            if i:ax.set_xlabel('冻结区组')
            ax.grid(alpha=.2)
    if axes[0,0].get_legend_handles_labels()[0]:axes[0,0].legend(frameon=False,ncol=4,fontsize=8)
    fig.suptitle('45 机正式首跑 · 叉号为缺少该指标')
    save(out,fig,'04_正式首跑飞行与算力')


def use_timeline(out):
    source=out
    folder=None
    trials=[]
    if (out/'audit.json').is_file():
        trials=list(read(out/'audit.json')['runs'].values())
        target=next(((r,d) for r in trials for d in r.get('decisions',[])
                     if d.get('adoptions')),None)
        if target is not None:
            folder=out/target[0]['id']; mark='45 机正式闭环'
    fixture=out/'fixture/install_mixed'
    if folder is None and (fixture/'result.json').exists():
        folder=fixture;mark='三机验证 · 人工许可的动作'
    if folder is None:
        return
    cfg=read(folder/'config.json')['case']
    data=read(folder/'result.json')
    adopt=read(folder/'adoption_audit.json')
    jobs=data['requests']
    origin=data['server_origin_ns']
    decision=next((j for j in jobs if j.get('risk_decision',{}).get('status')=='installed'),None)
    if decision is None:return
    d=decision['risk_decision'];v=decision['vehicle']
    receiver=[j for j in jobs if j.get('risk_application')==decision['tag']]
    a=min(j['release_ms'] for j in receiver)
    b=max(j['release_ms'] for j in receiver)
    peer=[j for j in jobs if j['vehicle']!=v and a-90<=j['release_ms']<=b+90 and 'dpu_start_ns' in j]
    peer=min(peer,key=lambda j:min(abs(j['release_ms']-q['release_ms']) for q in receiver),default=None)
    fig,(ax,trajectory)=plt.subplots(2,1,figsize=(9.2,5.3),layout='constrained')
    shown=receiver+([peer] if peer else [])
    markers=[('发布','release_ns','|','#315d80'),('就绪','ready_ns','o','#008570'),
             ('DPU 完成','dpu_done_ns','D','#785296'),('回执','receipt_ns','^','#b24d2b')]
    for i,j in enumerate(shown):
        for title,key,m,color in markers:
            if key in j:ax.scatter(j[key]/1e6-a,i,s=31,marker=m,color=color,label=title if i==0 else None)
        ev=next((e for e in adopt[j['vehicle']]['events'] if e['id']==j['tag'] and e['accepted']),None)
        if ev and ev.get('adopted_ns'):
            ax.scatter((ev['adopted_ns']-origin)/1e6-a,i,s=40,marker='s',facecolors='none',
                       edgecolors='#282828',label='飞控采用' if i==0 else None)
        if 'dpu_start_ns' in j:
            ax.plot([j[k]/1e6-a for k in ('dpu_start_ns','dpu_done_ns')],[i,i],color='#444444',lw=2)
    ax.axvline(d['commit_ns']/1e6-a,color='#b24d2b',ls='--',lw=1,label='提交')
    ax.axvline(d['visible_ns']/1e6-a,color='#008570',ls=':',lw=1,label='匹配状态可见')
    ax.set(yticks=range(len(shown)),yticklabels=[f"{j['vehicle']} · #{j['tag']}" for j in shown],
           xlabel='相对第一条改动发布的时间（ms）',title='状态、提交与实际采用')
    ax.legend(ncol=4,fontsize=8,frameon=False);ax.grid(alpha=.18,axis='x')
    t=read(folder/'tracks.json')[v]
    g=gate_frame(cfg,cfg['vehicles'].index(v),d['gate'])
    observed=truth(t,origin,g)
    if observed:
        end=observed[2]*1000
        pts=[((r['host_ns']-origin)/1e6,(np.array(r['position'])-g[0]) @ g[2])
             for r in t if a-150<=(r['host_ns']-origin)/1e6<=end+50]
        if pts:
            x,y=np.asarray(pts).T
            trajectory.plot(x-a,y*100,color='#315d80',label='沿门横轴的实际位置')
            trajectory.scatter(end-a,d['y_m']*100,color='#b24d2b',marker='x',label='预测穿门位置')
            trajectory.axvline(end-a,color='#555555',lw=.7,ls=':')
    trajectory.set(xlabel='相对第一条改动发布的时间（ms）',ylabel='横向位置（cm）')
    if trajectory.get_legend_handles_labels()[0]:trajectory.legend(frameon=False,fontsize=8)
    fig.suptitle(mark+' · 同一 DPU 上的目标机和相邻请求')
    save(source,fig,'03_改动安装与机侧采用')


def overlap_figure(out):
    paths=[out/'summary.json',out/'formal_1_calm_C3/config.json',
           out/'action_wind_validation/action_effects.json']
    if not all(path.is_file() for path in paths):
        return
    summary,config,actions=map(read,paths)
    rule=config['case']['gate_risk']
    family='single/2'
    window=next(job['risk_window'] for job in config['jobs']
                if job.get('risk_window',{}).get('key')==family)
    danger=100*(window['half_width']-window['body']-rule['pad_m']-rule['threshold_m'])
    support=100*rule['effects'][family][0]['max_abs_ey']
    counts=[v['risk_overlap'] for k,v in summary['denominators'].items() if k.endswith('/C3')]
    low=sum(x['low'] for x in counts)
    both=sum(x['both'] for x in counts)
    fig,(left,right)=plt.subplots(1,2,figsize=(9.2,3.5),layout='constrained')
    limit=7.0
    left.barh(1,support,color='#008570',height=.24)
    left.barh(0,limit-danger,left=danger,color='#b24d2b',height=.24)
    left.text(support,1.20,f'{support:.2f} cm',ha='center',fontsize=8)
    left.text(danger,.20,f'{danger:.2f} cm',ha='center',fontsize=8)
    left.set(xlim=(0,limit),ylim=(-.40,1.65),yticks=(0,1),
             yticklabels=('左右杆风险','已测换模范围'),xlabel='当前横偏绝对值（cm）',
             title=f'正式 C3 · {low} 个低净空窗，{both} 个满足两项')
    left.grid(alpha=.22,axis='x')
    for i,window_kind in enumerate(('ahead180','late90')):
        rows=[r for r in actions if r['window']==window_kind]
        for j,r in enumerate(rows):
            c=('#315d80','#b24d2b')[j]
            right.scatter(i+(-.07,.07)[j],r['target_gain_cm'],color=c,s=45,
                          marker=('o','s')[j],label=('原向','镜像')[j] if i==0 else None)
    right.axhline(0,color='#555555',lw=.8)
    right.set(xlim=(-.30,1.30),xticks=(0,1),xticklabels=('早窗','临门'),
              ylabel='目标门净空变化（cm）',title='有风时两次换 7 · 四对均完整采用')
    right.legend(frameon=False,fontsize=8)
    right.grid(alpha=.22,axis='y')
    fig.suptitle('风险达到阈值时，已有动作证据无法覆盖')
    save(out,fig,'05_预警覆盖与受扰换模结果')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('out',type=Path)
    a=p.parse_args()
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    risk_figure(a.out)
    approach_figure(a.out)
    horizon_figure(a.out)
    action_figure(a.out)
    formal_figure(a.out)
    use_timeline(a.out)
    overlap_figure(a.out)
