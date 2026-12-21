"""Publication figures for named contacts, contention and actual command adoption."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .contact48_plan import OUT

BLUE='#245984'
RED='#AC5039'
GRAY='#6C747C'


def table(p):
    if not p.exists():return []
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def save(fig,dest,name):
    fig.savefig(dest/(name+'.pdf'))
    fig.savefig(dest/(name+'.png'),dpi=320)
    plt.close(fig)


def collisions(pairs,dest):
    p=[x for x in pairs if x['comparison']=='main']
    if not p:return
    fig,(a,b)=plt.subplots(2,1,figsize=(9,5.6),layout='constrained',sharex=True)
    t=np.arange(len(p))
    for ax,key,label in ((a,'contact','至少碰一次实体门杆的飞机数'),
                         (b,'clean','无接触完成四道门的飞机数')):
        for name,d,col,shape in (('A',-.16,GRAY,'o'),('C',.16,BLUE,'s')):
            valid=[bool(r.get(name+'_'+key)) for r in p]
            values=[int(x[name+'_'+key]) if z else np.nan for x,z in zip(p,valid)]
            ax.scatter(t+d,values,s=42,label='逐机全程固定' if name=='A' else '困难段动态加频',color=col,marker=shape)
            for i,ok in enumerate(valid):
                if not ok:ax.text(i+d,.06,'×',transform=ax.get_xaxis_transform(),ha='center',color=col)
        ax.axvspan(11.5,len(p)-.5,color='.92',zorder=-3)
        ax.set_ylabel(label)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis='y',lw=.4,alpha=.45)
    a.legend(loc='upper right')
    b.set(xticks=t,xticklabels=[x['block'] for x in p],xlabel='独立布局编号（灰底为无风）',xlim=(-.55,len(p)-.45))
    fig.suptitle('48 机实际碰杆及无接触完赛，按冻结区组显示首跑')
    save(fig,dest,'01_具名碰杆与全队完赛')


def pressure(trials,dest):
    fig,axs=plt.subplots(1,3,figsize=(10,3.9),layout='constrained')
    keys=(('api_busy_ratio','全程 API 占用 (%)',100),
          ('peak106','106 ms 峰值 API 占用 (%)',100/(106000)),
          ('queue_over3_count','排队超过 3 ms 的请求 (%)',1))
    for ax,(key,label,scale) in zip(axs,keys):
        for i,(a,col,s) in enumerate((('A',GRAY,'o'),('C',BLUE,'s'),('F',RED,'^'))):
            series=[q for q in trials if q['arm']==a and q.get(key)]
            y=[float(q[key])*scale if key!='queue_over3_count' else 100*int(q[key])/int(q['started'])
               for q in series]
            widths=[i+(int(q['block'])-8.5)*.024 for q in series]
            ax.scatter(widths,y,s=25,marker=s,color=col,alpha=.78)
        ax.set(xticks=(0,1,2),xticklabels=('逐机固定','动态加频','同模型固定'),ylabel=label)
    fig.suptitle('DPU 实际忙时与队列，每点一场，保持三种指标的时间口径')
    save(fig,dest,'02_DPU占用与真实排队')


def timing(out,analysis,dest):
    trials=table(analysis/'formal_trials.csv')
    cases=table(analysis/'formal_adverse_aircraft.csv')
    aircraft=table(analysis/'formal_aircraft.csv')
    atlas={(q['id'],q['vehicle']):q for q in aircraft}
    choose=next((q for q in cases if q['comparison']=='main' and q['A_contact']=='True' and q['C_contact']=='False'),None)
    if choose is None:
        choose=next((q for q in cases if q['comparison']=='main' and q['C_contact']=='True' and q['A_contact']=='False'),None)
    if choose is None and trials:
        b=next((t for t in trials if t['arm']=='C' and t.get('api_us')),None)
        if b is None:return
        a=next(q for q in trials if q['block']==b['block'] and q['arm']=='A')
        choose=dict(block=b['block'],vehicle='Drone1',first=a['id'],second=b['id'])
    if choose is None:return
    fig,(a,b)=plt.subplots(2,1,figsize=(8.7,4.8),layout='constrained')
    v=choose['vehicle']
    marks=[q for q in table(analysis/'formal_distances.csv') if q['vehicle']==v]
    for i,(name,col,label) in enumerate(((choose['first'],GRAY,'逐机全程固定'),(choose['second'],BLUE,'困难段动态加频'))):
        ph=atlas.get((name,v),{})
        anchor=ph.get('contact_lo_ms') or ph.get('gate3_ms')
        if not anchor:continue
        t=float(anchor)
        rows=table(analysis/'per_trial'/f'{name}_commands.csv')
        d=[q for q in rows if q['vehicle']==v and q['adopt_ms'] and -740<=float(q['adopt_ms'])-t<=3]
        for q in d:
            ready=float(q['dpu_start_ms'])-t
            end=float(q['dpu_done_ms'])-t
            a.broken_barh([(ready,end-ready)],(i-.16,.32),facecolors=col,alpha=.85)
            a.scatter(float(q['adopt_ms'])-t,i,s=32,marker='s' if q['role']=='inserted' else 'o',color=col)
        trajectory=[q for q in marks if q['id']==name]
        if trajectory:
            b.plot([float(q['remaining_m']) for q in trajectory],[100*float(q['right_m']) for q in trajectory],
                   'o-',color=col,label=label)
    a.axvspan(-360,0,color='.94',zorder=-3)
    a.axvline(0,color='.4',ls=':')
    a.set(xlabel='相对实际穿门或首次碰杆下界的时间 (ms)',yticks=(0,1),
          yticklabels=('逐机固定','动态加频'),xlim=(-735,5),
          title=f"布局 {choose['block']}，{v}，计算区间与飞控实际采用（方形为中点）")
    b.set(xlabel='离第三道门的纵向距离 (m)',ylabel='横偏 (cm)')
    b.invert_xaxis()
    if b.lines:b.legend()
    save(fig,dest,'03_同机门前实际采用与轨迹')


def dispatch(out,dest):
    data=table(out/'audit_old/ready_reject_examples.csv')
    if not data:return
    import json
    report=json.loads((out/'audit_old/dispatch_screen.json').read_text(encoding='utf-8'))
    fig,ax=plt.subplots(figsize=(7.4,3.1),layout='constrained')
    vals=[float(x['estimate_us'])/1000 for x in data]
    ax.hist(vals,bins=np.arange(.25,6.01,.25),color=BLUE)
    ax.axvline(report['threshold_us']/1000,ls='--',color=RED,label='冻结采用分辨门槛')
    ax.set(xlabel='若把就绪候选提前，设备端预计提前量 (ms)',ylabel='候选数',
           title='旧正式批中全部未通过采用提前检查的候选')
    ax.legend()
    save(fig,dest,'04_派发影子候选的提前量')


def run(out,analysis,dest):
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
        'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'font.size':10})
    dest.mkdir(parents=True,exist_ok=True)
    collisions(table(analysis/'formal_pairs.csv'),dest)
    trials=table(analysis/'formal_trials.csv')
    if any(q.get('api_us') for q in trials):
        pressure(trials,dest)
        timing(out,analysis,dest)
    dispatch(out,dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--analysis',type=Path)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    run(a.out,a.analysis or a.out/'analysis/formal',a.dest or a.out/'figures')
