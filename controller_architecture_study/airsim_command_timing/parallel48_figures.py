"""Chinese publication figures and a concise ledger for all frozen 48-aircraft runs."""
import argparse
import ast
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np
from matplotlib.ticker import MaxNLocator

from .gate_rescue19_figures import COLORS, Line2D, load, plt, save, setup
from .fullroute_plan import write_json
from .run_fullroute import read
from .parallel48_fleet import ROOT


def number(r,key):
    return float(r[key]) if r.get(key) else None


def statistics(source,dest,stage):
    path=source/stage/f'{stage}_trials.csv'
    if not path.exists():return
    rows=load(path)
    arms=tuple(dict.fromkeys(r['arm'] for r in rows))
    names={'A':'逐机固定 A','C':'现场加频 C','B':'路线预排 B','E':'近等实耗固定 E',
           'A99':'固定19／99','S':'搜索固定','M':'固定混配'}
    fig,axes=plt.subplots(2,2,figsize=(10.4,6.8),layout='constrained',sharex='col',sharey='row')
    summary=[]
    for col,wind in enumerate((False,True)):
        a,b=axes[:,col]
        for i,arm in enumerate(arms):
            part=sorted([r for r in rows if r['arm']==arm and (r['condition']!='calm')==wind],key=lambda r:int(r['block']))
            if not part:continue
            valid=[r for r in part if r.get('api_us')]
            n=len(part); contact=sum(int(r['contact']) for r in valid); passed=sum(r['all_clean']=='True' for r in valid)
            timing=sum(r['all_clean']==r['all_on_time']=='True' for r in valid)
            a.bar(i,n,color='#e5e5e5',label='全部冻结场次' if i==0 else None,width=.68)
            a.bar(i,passed,color='#8ab6ab',label='全队无接触完赛' if i==0 else None,width=.68)
            a.bar(i,timing,color='#267d71',label='全队按期且无接触完赛' if i==0 else None,width=.68)
            a.text(i,n+.13,f'{timing}/{passed}/{n}',ha='center',fontsize=9)
            b.bar(i,contact,color='#b9453b',width=.6)
            b.text(i,contact+.12,str(contact) if len(valid)==n else f'{contact}（缺{n-len(valid)}场）',ha='center',fontsize=9)
            summary.append(dict(arm=arm,weather='gust' if wind else 'calm',n=n,valid=len(valid),unknown_aircraft=sum(int(r.get('unknown') or 0) for r in part),
                fleet_clean=passed,fleet_clean_on_time=timing,contact_aircraft=contact,
                clean_aircraft=sum(int(r['clean']) for r in valid),base_on_time=sum(int(r['base_on_time']) for r in valid),
                base_demand=sum(int(r['base_planned']) for r in valid),extra_on_time=sum(int(r['extra_on_time']) for r in valid),
                extra_new_adopted=sum(int(r['new_adopted']) for r in valid),edges_removed=sum(int(r['removed_edges']) for r in valid),
                hold_gaps=sum(int(r['gaps_over250']) for r in valid),
                mean_api_us=mean(int(r['api_us']) for r in valid) if valid else None))
        a.set(title='突风' if wind else '无风',ylabel='场次' if col==0 else '')
        b.set(ylabel='具名碰杆架次' if col==0 else '',xticks=range(len(arms)),xticklabels=[names.get(x,x) for x in arms])
    for ax,field in zip(axes[:,0],('n','contact_aircraft'),strict=True):
        ax.set_ylim(0,max(1,max(r[field] for r in summary))*1.18)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,fontsize=8,loc='outside lower center',ncol=3)
    title,stem={'formal':('正式','01_全队结果'),'development':('开发','00_开发首跑'),
                'supplement':('路线预排补充','03_路线预排补充')}[stage]
    fig.suptitle(title+'首跑的全队结果（柱上数字保留全部分母）')
    save(fig,dest,stem)
    if stage=='formal':
        pairs=load(source/stage/'formal_pairs.csv')
        keys=('delta_min_cm','delta_common_bend_cm','delta_api_us','delta_peak106')
        labels=('全队最紧净空（cm）','共同可评飞机的整弯横偏（cm）','DPU 实耗（ms）','最忙106 ms内的DPU实耗（ms）')
        scales=(1.,1.,.001,.001)
        fig,axes=plt.subplots(2,2,figsize=(10.5,6.9),layout='constrained')
        for ax,key,ylabel,scale in zip(axes.flat,keys,labels,scales,strict=True):
            ax.axhline(0,color='#666666',ls=':',lw=.8)
            for r in pairs:
                wet=r['condition']!='calm'; x=int(r['block'])+(.14 if wet else -.14); y=number(r,key)
                if y is None:
                    ax.text(x,.03,'缺',transform=ax.get_xaxis_transform(),ha='center',color='#666666',fontsize=8)
                else:
                    color=COLORS[int(wet)]
                    ax.scatter(x,y*scale,marker='^' if wet else 'o',facecolor=color if r['near_cost']=='True' else 'none',edgecolor=color,s=52)
            ax.set(ylabel=ylabel,xlabel='独立布局区组',xticks=range(1,7),xlim=(.5,6.5))
        key=[Line2D([],[],color=COLORS[i],ls='',marker=m,label=l) for i,(m,l) in enumerate((('o','无风'),('^','突风')))]
        fig.legend(handles=key,loc='outside lower center',ncol=2,frameon=False)
        fig.suptitle('现场加频 C 减逐机固定 A（实心为实耗差不超过 3%）')
        save(fig,dest,'02_同预算配对')
        complete=[r for r in pairs if r.get('static_clean') and r.get('static_team')!='unknown' and r.get('online_team')!='unknown']
        paired=Counter(('both' if r['static_clean']==r['online_clean']=='True' else
            'only_A' if r['static_clean']=='True' else 'only_C' if r['online_clean']=='True' else 'neither') for r in complete)
        paired['unknown']=len(pairs)-len(complete)
        write_json(dest/'formal_summary.json',dict(summary=summary,paired=dict(paired),
            pair_near=sum(r.get('near_cost')=='True' for r in pairs),
            median_delta={k:median(v) if (v:=[float(r[k]) for r in pairs if r.get(k)]) else None for k in keys}))
    else:
        write_json(dest/f'{stage}_summary.json',summary)


def trace_timeline(root,source,dest):
    trace_dir=source/'trace'
    rows=[r for stage in ('segment-development','segment-phase')
          if (dev:=trace_dir/f'{stage}_physical_steps.csv').is_file() for r in load(dev)]
    picked=next((r for r in rows if r.get('trace_valid')=='True' and r.get('actual_yield')=='True'),None)
    if picked is None:
        picked=next((r for r in rows if r.get('trace_valid')=='True' and r.get('peer') and 'new_during_prefix' in r['peer'] and
                     "'new_during_prefix': True" in r['peer']),None)
    fig,axes=plt.subplots(2,1,figsize=(10.2,6.8),layout='constrained')
    a,b=axes
    if picked:
        peer=ast.literal_eval(picked['peer'])['peer']
        companion=next((p for p in rows if p['trial']==picked['trial'] and int(p['tag'])==peer),None)
        if companion:
            origin=int(picked['origin_ns']); zero=min(float(r['release_ms']) for r in (picked,companion))
            for i,r in enumerate((picked,companion)):
                times=[(int(r[k])/1e6-zero,l) for k,l in [('input_visible_ns','输入就绪'),('device_done_ns','设备结束')]
                       if r.get(k)]
                if r.get('front'):
                    prefix=ast.literal_eval(r['front'])[0]
                    times.extend((prefix[k]/1e6-zero,l) for k,l in [('api_start_ns','前段开始'),('api_end_ns','切口')]
                                 if prefix.get(k))
                times.extend(((int(r[k])-origin)/1e6-zero,l) for k,l in [('received_ns','机侧收到'),
                    ('taken_ns',f"取件步 {r['take_aligned']}"),('first_integration_wall_ns',f"积分步 {r['integrate_aligned']}")]
                    if r.get(k))
                times.sort()
                a.hlines(i,min(t for t,_ in times),max(t for t,_ in times),color=COLORS[i])
                for j,(time,label) in enumerate(times):
                    a.scatter(time,i,color=COLORS[i],s=28,zorder=3)
                    a.annotate(label,(time,i),xytext=(0,8+15*(j%3)),textcoords='offset points',
                               ha='center',va='bottom',fontsize=8,rotation=14)
            a.set(xlabel='相对两条命令中较早发布的时间（ms）',yticks=(0,1),
                  yticklabels=[picked['vehicle']+' 长任务',companion['vehicle']+' 短任务'],ylim=(-.3,1.68),
                  title='短模型的输入在长模型前段运行时就绪')
    else:
        old=root/'segment/parallel48_segment_windows.json'
        witness=next((r for r in read(old) if r.get('short')==270 and r.get('long')==269),None) if old.is_file() else None
        if witness:
            modes=[('whole','整网立即'),('recorded_prediction_wait','限等回放'),('yield','段间让行回放')]
            for y,(key,label) in enumerate(modes):
                candidate=witness['options'].get('5_'+key)
                if not candidate:continue
                lo,s=(candidate[f'{x}_end_us']/1000 for x in ('long','short'))
                a.hlines(y,min(lo,s),max(lo,s),color='#aaaaaa',lw=1)
                a.scatter(lo,y,color=COLORS[0],label='长任务结束' if y==0 else None)
                a.scatter(s,y,color=COLORS[1],marker='D',label='短任务结束' if y==0 else None)
            a.axvline(witness['relative_us']/1000,ls=':',color='#555555',lw=.8,label='短输入首次可见')
            a.set(yticks=range(3),yticklabels=[label for _,label in modes],xlabel='相对长任务开始（ms）',
                  title='历史 #269／#270，同一可见时间的设备回放（仅设备结果）')
            a.legend(loc='upper center',ncol=3,frameon=False,fontsize=8)
        else:
            a.axis('off'); a.text(.05,.6,'新场次尚无可核对的前段到达与积分步证据',transform=a.transAxes)
    delay=trace_dir/'delay_physical_steps.csv'
    p=load(delay) if delay.is_file() else []
    usable=[r for r in p if r.get('trace_valid')=='True' and r.get('take_aligned') and r.get('integrate_aligned')]
    if usable:
        baseline={r['block']:int(r['take_aligned']) for r in usable if r['deferred_frames']=='[]'}
        usable=sorted((r for r in usable if r['block'] in baseline),key=lambda r:r['trial'])
        labels=[]
        for i,r in enumerate(usable):
            f=int(r['take_aligned'])-baseline[r['block']]; k=int(r['integrate_aligned'])-baseline[r['block']]
            color=COLORS[int(r['block'])-1]; labels.append(f"工况 {r['block']} · 注入 {len(ast.literal_eval(r['deferred_frames']))} 步")
            b.plot([f,k],[i,i],lw=1.6,color=color)
            b.scatter(f,i,marker='o',facecolor='white',edgecolor=color,s=40,zorder=3)
            b.scatter(k,i,marker='o',color=color,s=40,zorder=3)
            b.text(k+.13,i,'目标机碰杆' if r.get('first_rod') else '目标机无接触',fontsize=8,va='center')
        b.set(xlabel='相对同工况零延迟场取件的物理步',yticks=range(len(usable)),yticklabels=labels,
              title='空心为取件，实心为该条命令首次参与积分')
        b.invert_yaxis(); b.yaxis.set_ticks_position('none'); b.xaxis.set_major_locator(MaxNLocator(integer=True))
        b.margins(x=.19)
    else:
        b.axis('off'); b.text(.05,.55,'没有可用于比较的真实积分步记录',transform=b.transAxes)
    fig.suptitle('从设备完成到物理生效，中间还要等飞控取件')
    save(fig,dest,'04_命令取件与物理积分')


def run(source,dest):
    setup(); dest.mkdir(exist_ok=True,parents=True)
    for stage in ('development','formal','supplement'):statistics(source,dest,stage)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--source',type=Path); p.add_argument('--dest',type=Path); a=p.parse_args()
    source=a.source or a.root/'analysis'; dest=a.dest or a.root/'figures'
    run(source,dest)
    if (a.root/'segment').is_dir(): trace_timeline(a.root,source,dest)
