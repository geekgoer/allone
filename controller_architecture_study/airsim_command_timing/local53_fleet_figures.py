"""Plot Chinese summaries and the first eligible trajectory examples."""
import argparse
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np

from .gate_rescue19_figures import load, save, setup
from .gate_risk import gate_frame
from .run_fullroute import read

COLORS = dict(A='#4F6473',E='#2F69A4',M='#695DA2',L='#08795C',H='#B54C23')
ARMS = dict(A='固定 106 ms',E='固定 99 ms',M='固定 82 ms',L='局部 53 ms',H='请求 60 ms／尽力')
ROLES = dict(A='固定 106',B53='局部 53',F60='固定 60')
MARKERS = dict(A='s',E='o',M='D',L='P',H='^')


def swap_grid(out,dest):
    rows=load(out/'analysis/swap_aircraft.csv')
    plans=read(out/'analysis/swap_freeze.json')['rows']
    keyed={(int(r['slot']),r['aircraft']):r for r in rows if r['known']=='True'}
    fig,ax=plt.subplots(figsize=(9,5.4),layout='constrained')
    for m in plans:
        n=m['slot']
        for i,(v,role) in enumerate(m['roles'].items()):
            r=keyed.get((n,v))
            if r is None: color,mark,label='#767676','s','无飞行记录'
            elif r['first_rod']: color,mark,label='#B54C23','X','碰杆'
            elif r['clean_finish']=='True': color,mark,label='#08795C','o','无接触完赛'
            else: color,mark,label='#695DA2','v','未完赛或未知'
            ax.scatter(i-.27,n,marker=mark,c=color,s=40)
            ax.text(i-.17,n,f'{ROLES[role]}  {label}',va='center',fontsize=8.5)
    ax.set(xlim=(-.4,2.7),xticks=range(3),xticklabels=['无人机 1','无人机 2','无人机 3'],
           yticks=[m['slot'] for m in plans],yticklabels=[f"{m['slot']:02d}　{m['phase_ms']} ms" for m in plans],
           ylim=(9.65,.35),title='交换机号后的同场对照')
    ax.xaxis.tick_top()
    ax.set_ylabel('位置编号与首发相位')
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.20)
    fig.supxlabel('恢复运行配置后的补采与已起飞原始位置合画。登记的启动失败保留在逐场表。',fontsize=8.5)
    save(fig,dest,'01_交换机号与真实碰杆')


def fleet_grid(out,dest):
    rows=load(out/'analysis/fleet_trials.csv')
    fig,axes=plt.subplots(2,2,figsize=(12,6.8),layout='constrained',sharex='col')
    for k,n in enumerate((48,60)):
        selected=[r for r in rows if int(r['n'])==n]
        blocks=sorted({int(r['block']) for r in selected})
        for r in selected:
            arm=r['arm']
            x=blocks.index(int(r['block']))+(list(ARMS).index(arm)-2)*.145
            for ax,key in zip(axes[:,k],('contact_aircraft','clean_finished')):
                if not r.get(key) or int(r.get('unknown') or 0)>0:
                    ax.scatter(x,.90,transform=ax.get_xaxis_transform(),marker='x',c=COLORS[arm],s=27)
                else:
                    ax.scatter(x,int(r[key]),marker=MARKERS[arm],c=COLORS[arm],s=37)
        axes[0,k].set_title(f'{n} 架同时飞行')
        axes[1,k].set_xticks(range(len(blocks)),[f'{b}\n'+('无风' if b in (2,5) else '反风') for b in blocks])
        for ax in axes[:,k]:
            ax.grid(axis='y',alpha=.2)
            ax.set_xlim(-.5,len(blocks)-.5)
    axes[0,0].set_ylabel('整趟碰到实体门杆的飞机数')
    axes[1,0].set_ylabel('无接触完赛的飞机数')
    axes[1,0].set_xlabel('区组（同航道、同风设置）')
    for arm,name in ARMS.items():
        axes[0,0].scatter([],[],c=COLORS[arm],marker=MARKERS[arm],label=name,s=25)
    axes[0,0].legend(loc='upper center',ncol=2,frameon=True,fontsize=8)
    fig.supxlabel('叉号表示原首跑未取得整队完整证据。每个可评分的点代表一次独立启动。',fontsize=9)
    save(fig,dest,'02_整队碰杆与完赛')


def trajectory_choices(out):
    d=out/'analysis'
    fleet=load(d/'fleet_trials.csv') if (d/'fleet_trials.csv').is_file() else []
    slots={r['id']:r for r in fleet}
    pairs=load(d/'fleet_pair_aircraft.csv') if slots else []
    chosen=[]
    labels=dict(fixed_hit_local_pass='固定碰杆，局部通过',fixed_pass_local_hit='固定通过，局部碰杆',
                both_pass='双方通过')
    for typ in labels:
        r=next((q for q in pairs if q['fixed']=='E' and q['outcome']==typ and q['strict']=='True'),None)
        if r is None:
            r=next((q for q in pairs if q['fixed']=='E' and q['outcome']==typ),None)
        if r:
            chosen.append((f"区组 {r['block']} · {labels[typ]}",
                           [(slots[r[k]]['source'],r['vehicle'],a)
                            for k,a in [('fixed_point','E'),('local_point','L')]]))
        if len(chosen)==2:
            return chosen
    if chosen:
        return chosen
    manifests={(r['slot'],r['attempt']):r for r in load(d/'swap_trials.csv')}
    entries=load(d/'swap_pairs.csv')
    for typ in ('left_hit_right_pass','new_contact','both_pass'):
        r=next((q for q in entries if q['reference']=='A' and q['candidate']=='B53' and q.get('physical')==typ),None)
        if r:
            src=manifests[r['slot'],r['attempt']]['source']
            chosen.append((f"换号位置 {r['slot']}",[(src,r['reference_vehicle'],'A'),(src,r['candidate_vehicle'],'L')]))
        if len(chosen)==2:
            break
    return chosen


def trajectories(out,dest):
    choices=trajectory_choices(out)
    if not choices:
        return
    fig,axes=plt.subplots(2,len(choices),squeeze=False,figsize=(6.6*len(choices),6.8),layout='constrained')
    for k,(title,lanes) in enumerate(choices):
        ax,b=axes[:,k]
        for i,(source,v,arm) in enumerate(lanes):
            p=out/source
            cfg=read(p/'config.json')['case']
            idx=cfg['vehicles'].index(v)
            o=read(p/'start_clock.json')['release_origin_ns']
            center,normal,right,half,_=gate_frame(cfg,idx,3)
            track=read(p/'tracks.json')[v]
            hits=[e for e in read(p/'contact.json')['events']
                  if e['vehicle']==v and e['object_name'].startswith('FullRoute_')]
            contact=min(hits,key=lambda e:e['sim_ns'],default=None)
            tr=[s for s in track if s['host_ns']>=o and (not contact or s['sim_ns']<contact['sim_ns'])]
            xy=np.asarray([s['position'] for s in tr])-center
            along=xy@normal
            side=xy@right
            show=(along>=-6)&(along<=1)
            ax.plot(along[show],side[show]*100,color=COLORS[arm],label=f'{ARMS[arm]} · {v[5:]} 号机',lw=1.6)
            if contact and '_3_' in contact['object_name']:
                rel=np.asarray(contact['position'])-center
                ax.scatter([rel@normal],[100*(rel@right)],c=COLORS[arm],marker='X',s=70)
            qt=cfg['gate_times'][idx][2]
            if i==0:
                ax.plot([0,0],[-half*100,half*100],color='#AAA',lw=.8)
            events=read(p/'adoption_audit.json')[v]['events']
            relative=[(e['adopted_ns']-o)/1e9-qt for e in events if e['accepted'] and e['adopted_ns']]
            b.scatter(relative,[i]*len(relative),c=COLORS[arm],marker='|',s=65)
            if contact:
                near=next((s for s in track if s['sim_ns']>=contact['sim_ns']),None)
                if near:
                    t=(near['host_ns']-o)/1e9-qt
                    b.scatter([t],[i],c=COLORS[arm],marker='X',s=46)
        ax.legend(frameon=False,fontsize=8,loc='upper left')
        ax.grid(alpha=.22)
        ax.set(xlim=(-6,1),xlabel='距第三门平面的有符号距离（米）',ylabel='以门中心为零，向右为正（厘米）',
               title=title)
        b.axvline(0,color='#AAA',lw=.8)
        b.set(yticks=[0,1],yticklabels=['固定','局部加频'],ylim=(-.6,1.6),xlim=(-1.5,.3),
              xlabel='相对第三门参考时刻（秒）',title='飞控实际采用与具名碰杆')
        b.grid(axis='x',alpha=.2)
    fig.supxlabel('竖标为独立机侧回执确认的实际采用。叉号为具名接触，时刻按轨迹包络定位。',fontsize=9)
    save(fig,dest,'03_门前轨迹与命令采用')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    out=p.parse_args().out
    setup()
    dest=out/'figures'
    dest.mkdir(exist_ok=True)
    swap_grid(out,dest)
    if (out/'analysis/fleet_trials.csv').is_file():
        fleet_grid(out,dest)
    trajectories(out,dest)
