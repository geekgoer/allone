"""Chinese first-wave, successor and fleet figures from preserved evidence."""
import argparse
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np

from .admission_next2_history import DEFAULT, HISTORY, load, MS
from .gate_rescue19_figures import save, setup
from .gate_risk_audit import emit
from .run_fullroute import read


ARMS={'EP':'99 固定／旧保护','EQ':'99 固定／两次检查','AQ':'106 固定／两次检查',
      'LD':'局部加频／就绪 EDF','LP':'局部加频／旧保护','LG':'加频准入／旧保护','LQ':'加频准入／两次检查'}
COLORS=['#8B7063','#AE5500','#7163AB','#2B6794','#4B8DBA','#258B69','#135243']


def first_wave(out,dest):
    old=load(out/'replay/historical_terminal.csv')
    opportunities=load(out/'replay/historical_first_batch.csv')
    fig,axes=plt.subplots(3,1,figsize=(10,7.9),sharex=True,layout='constrained')
    for ax,stage in zip(axes[:2],('LD','LP')):
        for i,block in enumerate(range(4,9)):
            rows=[r for r in opportunities if r['arm']==stage and int(r['block'])==block]
            first,second=float(rows[0]['first_ms']),float(rows[0]['second_ms'])
            ax.plot([first,second],[i,i],color='#5B9DCC',lw=7,alpha=.25)
            releases=[float(r['release_ms']) for r in rows]
            ax.scatter(releases,np.full(len(rows),i),s=5,marker='|',color='#2B6794',alpha=.45)
            misses=[r for r in old if int(r['block'])==block and r['arm']==stage and r['first_group']=='False']
            for n,r in enumerate(misses):
                ax.scatter(float(r['release_ms']),i+((n%5)-2)*.05,color='#B24C2E',s=23,marker='x')
        ax.set_yticks(range(5),[f'区组 {b}' for b in range(4,9)])
        ax.set_title(f'上轮 {ARMS[stage]}')
        ax.set_xlim(0,8000)
        ax.grid(axis='x',alpha=.18)
    record=read(HISTORY/'formal/slot_02/formal_02_LD/result.json')['requests']
    queue=[j for j in record if 'visible_ns' in j]
    visible=np.sort([j['visible_ns'] for j in queue]); left=np.sort([
        j.get('dispatch_ns',j.get('dispatch_guard_ns',10**18)) for j in queue])
    times=np.arange(0,8001,5,dtype=np.int64)*MS
    assert times[-1]==8000*MS
    depth=np.searchsorted(visible,times,side='right')-np.searchsorted(left,times,side='right')
    emit(out/'replay/plot_queue.csv',[dict(time_ms=t//MS,depth=d) for t,d in zip(times,depth)])
    axes[2].plot(times/MS,depth,color='#2B6794',lw=1)
    batch=[r for r in opportunities if r['block']=='4' and r['arm']=='LD']
    axes[2].axvspan(float(batch[0]['first_ms']),float(batch[0]['second_ms']),color='#5B9DCC',alpha=.22)
    axes[2].set_ylabel('可见待派发请求数')
    axes[2].set_title('上轮区组 4，就绪 EDF 队列')
    axes[2].set_xlabel('起飞后时间（毫秒）。蓝色为第一批加频，红叉为其他飞机最终断更的首条失约。')
    save(fig,dest,'01_历史第一批加频与其他机断更')


def successor_example(out,dest):
    analysis=out/'analysis'
    groups=sorted((analysis/'per_trial').glob('*_admission_events.csv'))
    events=[]
    for path in groups:
        for r in load(path):
            if r.get('donor_vehicle') and r.get('actual_b2_tag'):
                events.append(r)
    event=next((r for r in events if r['arm']=='LQ' and r['reason_name']=='accepted' and r.get('b1_finish_ns','0')!='0'),None)
    if not event:
        event=next((r for r in events if r['arm']=='LQ' and r['reason_name']=='successor_loss'),None)
    if not event:
        event=next((r for r in events if r['arm']=='EQ' and r.get('actual_b2_tag')),None)
    if not event:
        return
    donor_tag=int(event['donor']) or int(event['initial_donor'])
    command=next(j for j in load(analysis/'per_trial'/f'{event["id"]}_commands.csv') if int(j['tag'])==donor_tag)
    event.update({f'actual_donor0_{k}':command[k] for k in ('release_ms','due_ms','adopt_ms','outcome')})
    emit(analysis/'plotted_successor.csv',[event])
    fig,ax=plt.subplots(figsize=(10,5.9),layout='constrained')
    at=float(event['at_ns'])/MS
    ax.axvline(0,color='#6B7C86',ls=':',label='检查时刻')
    actual_label=prediction_label=True
    slots=[('target0','优先机当前请求'),('target1','优先机基础更新 1'),('target2','优先机基础更新 2'),
           ('donor0','让行机当前请求'),('b1','让行机基础更新 1'),('b2','让行机基础更新 2')]
    for i,(k,_) in zip(range(6,0,-1),slots):
        release_data,due_data=event.get(f'actual_{k}_release_ms'),event.get(f'actual_{k}_due_ms')
        if not release_data or not due_data:
            ax.annotate('无对应记录',(0,i),xytext=(5,0),textcoords='offset points')
            continue
        release,due=float(release_data)-at,float(due_data)-at
        ax.plot([release,due],[i,i],lw=5,color='#C6D6DE',label='发布到真实截止' if i==6 else None)
        ax.scatter(due,i,color='#B24C2E',marker='|',s=110)
        pred=int(event.get(f'{k}_finish_ns') or 0)
        if pred:
            ax.scatter(pred/MS-at,i+.12,color='#3175A6',marker='^',s=55,label='预计采用' if prediction_label else None)
            prediction_label=False
        actual=event.get(f'actual_{k}_adopt_ms')
        if actual:
            ax.scatter(float(actual)-at,i,color='#17816B',s=48,label='飞控实际采用' if actual_label else None)
            actual_label=False
        else:
            ax.scatter(due,i,color='#B24C2E',marker='x',s=50)
            ax.annotate('无采用记录',(due,i),xytext=(5,6),textcoords='offset points')
    hold=event.get('donor_hold_ns')
    if hold:
        ax.axvline(int(hold)/MS-at,color='#A36B46',ls='--',label='让行前旧命令期限')
    ax.set_ylim(.65,6.55)
    ax.set_yticks(range(6,0,-1),[label for _,label in slots])
    action='同意前移' if event['reason_name']=='accepted' else '保留 EDF'
    ax.set_title(f'{event["id"]} · {event["vehicle"]} 请求前移 · {action}\n被检查飞机 {event["donor_vehicle"]}')
    ax.set_xlabel('相对检查时刻（毫秒）')
    ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,-.33))
    save(fig,dest,'02_受影响飞机的两次基础更新')


def fleet(out,dest):
    rows=load(out/'analysis/formal_trials.csv')
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for ax,(field,title,scale) in zip(axes.flat,(
        ('contact','真实碰杆架数',1),('clean','无接触完赛架数',1),('long_gap','长断更架数',1),('api_us','DPU 实耗（秒）',1e-6))):
        for i,(arm,name) in enumerate(ARMS.items()):
            arm_rows=[r for r in rows if r['arm']==arm]
            raw=[]
            for j,r in enumerate(arm_rows):
                if r.get(field):
                    v=float(r[field])*scale
                    raw.append(v)
                    ax.scatter(i+(j-2)*.065,v,s=27,marker=('s' if r['wind']=='calm' else 'o'),
                               facecolor='white' if r['wind']=='calm' else COLORS[i],edgecolor=COLORS[i],lw=1.05)
                else:
                    ax.scatter(i+(j-2)*.065,0,s=32,marker='x',color='#555555')
            if raw:
                ax.scatter(i,float(np.mean(raw)),s=71,marker='_',linewidth=2.2,color='#20272B')
        ax.set_title(title)
        ax.set_xticks(range(len(ARMS)),list(ARMS.values()),rotation=27,ha='right',fontsize=8)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('60 架共用一块 DPU。空方块为无风，圆点为反向阵风，横线为完整场次的均值，叉号为缺测。')
    save(fig,dest,'03_七种方法的正式首跑')


def main(out):
    setup()
    dest=out/'figures'
    dest.mkdir(exist_ok=True,parents=True)
    first_wave(out,dest)
    if (out/'analysis/formal_trials.csv').exists():
        successor_example(out,dest)
        fleet(out,dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path,nargs='?',default=DEFAULT)
    main(p.parse_args().out)
