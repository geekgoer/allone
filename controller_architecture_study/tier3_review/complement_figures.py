"""Write Chinese PDF and PNG figures from the single-aircraft trial ledger."""
import argparse
import ast
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .complement_audit import retained
from .complement_plan import OUT, VEHICLE
from .pilot_runtime import read
from ..airsim_command_timing.fullroute_plan import reference

ARMS={'fixed19':'固定19','fixed25':'固定25','fixed26':'固定26','fixed27':'固定27','fixed28':'固定28','fixed30':'固定30',
      'fixed_budget':'近等成本固定','uniform':'两弯同型','route':'按弯换模','reverse':'互换分配',
      'period':'只调周期','joint':'周期与模型','matched_period':'联合同周期','repeat19':'固定19重复'}
COLORS=('#255886','#A43F34','#267765','#7C6295','#A66D2A','#5B6872')


def data(p):
    with p.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))


def number(row,key):
    return float(row[key]) if row.get(key) not in ('',None) else None


def save(fig, dest, name):
    fig.savefig(dest/(name+'.pdf'))
    fig.savefig(dest/(name+'.png'),dpi=320)
    plt.close(fig)


def plot(out, audit, dest):
    dest.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
        'axes.unicode_minus':False,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
        'font.size':10})
    if (audit/'screen_trials.csv').exists():
        allrows=data(audit/'screen_trials.csv')
        z=[r for r in allrows if r.get('known')=='True' and number(r,'gate3_cm') is not None]
        frm,axs=plt.subplots(1,2,figsize=(9.5,3.8),sharey=True,layout='constrained')
        for d,ax in zip((1,-1),axs):
            models=sorted({int(r['arm']) for r in z})
            for i,m in enumerate(models):
                for r in z:
                    if int(r['arm'])!=m or int(r['direction'])!=d:continue
                    wind=int(r['wind'])
                    ax.scatter(i+.17*wind,number(r,'gate3_cm'),marker={-1:'v',0:'o',1:'^'}[wind],
                               facecolor=COLORS[wind+1],edgecolor='black' if r['repeat']=='True' else 'none',s=30)
            ax.set(xticks=range(len(models)),xticklabels=models,xlim=(-.5,len(models)-.5),
                   xlabel='DNN 模型', title='原向' if d==1 else '镜像')
            ax.axhline(0,color='.55',lw=.8)
        axs[0].set_ylabel('第三门机体净空 (cm)')
        frm.suptitle('六档模型的短航程结果 · ▲ 正风、▼ 反风、● 无风，黑边为同表重复')
        if z: save(frm,dest,'01_六档模型分方向净空')
        else:plt.close(frm)
    if (audit/'formal_trials.csv').exists():
        vals=[r for r in data(audit/'formal_trials.csv') if r['series']=='formal']
        by=defaultdict(list)
        allcounts=defaultdict(list)
        for r in vals:
            if r.get('aliases'):
                for arm in ast.literal_eval(r['aliases']):
                    allcounts[arm].append(r)
                    if number(r,'api_us') is not None and number(r,'min_cm') is not None and r.get('clean')=='True':
                        by[arm].append(r)
        fig,(a,b)=plt.subplots(1,2,figsize=(11,4.5),gridspec_kw={'width_ratios':[1.6,1]},layout='constrained')
        for i,(k,z) in enumerate(by.items()):
            x=[number(q,'api_us')/1000 for q in z]
            y=[number(q,'min_cm') for q in z]
            paint=COLORS[i%len(COLORS)]
            a.scatter(x,y,c=paint,alpha=.27,s=19,marker='o')
            a.scatter(mean(x),mean(y),c=paint,s=52,marker=('o','s','^','v','D')[i%5],label=ARMS[k])
        a.set(xlabel='整趟 DPU API 实耗 (ms)',ylabel='全航程最紧净空 (cm)',title='点为无接触完赛首跑，大点为各组均值')
        if by:a.legend(fontsize=8,ncol=2)
        keys=list(allcounts)
        labels=[ARMS[k] for k in keys]
        clean=[sum(r['clean']=='True' for r in allcounts[k]) for k in keys]
        contact=[sum(r['bar_contact']=='True' for r in allcounts[k]) for k in keys]
        other=[len(allcounts[k])-u-v for k,u,v in zip(keys,clean,contact)]
        y=np.arange(len(keys))
        b.barh(y,clean,color='#267765',label='无接触完赛')
        b.barh(y,contact,left=clean,color='#A43F34',label='具名碰杆')
        b.barh(y,other,left=np.array(clean)+contact,color='.72',label='其他或缺测')
        b.set(yticks=y,yticklabels=labels,xlabel='首跑场数',title='首跑结局（含失败）')
        b.invert_yaxis()
        if keys:b.legend(fontsize=8)
        save(fig,dest,'04_多弯全航程质量和实耗')
    example(out,audit,dest)


def example(out,audit,dest):
    if (audit/'screen_paired.csv').exists():
        pairs=data(audit/'screen_paired.csv')
        options=[r for r in pairs if {r['first'],r['second']}=={'28','30'} and r['rt_qualified']=='True'
                 and r['gate3_cm']]
        if options:
            # Earliest valid block, independent of size and sign of the result.
            row=min(options,key=lambda x:int(x['block']))
            paths=[out/row['series']/row[k] for k in ('first_id','second_id')]
            fig,ax=plt.subplots(figsize=(7.3,3.8),layout='constrained')
            for i,p in enumerate(paths):
                c=read(p/'config.json')['case']
                result=read(p/'result.json')
                trace=read(p/'tracks.json')[VEHICLE]
                origin=result['server_origin_ns']
                t=[(v['host_ns']-origin)/1e6 for v in trace]
                first=next(v for v in result['requests'] if v['segment']==1) if 'segment' in result['requests'][0] else None
                anchor=first['release_ms'] if first else min(v['release_ms'] for v in result['requests'] if v['model'] in (28,30))
                ys=[100*(v['position'][1]-reference(c['layouts'][0],v['position'][0]/5)[1]) for v in trace]
                x=np.asarray(t)-anchor
                bounded=(x>=-500)&(x<=1250)
                ax.plot(x[bounded],np.asarray(ys)[bounded],color=COLORS[i],lw=1.6,label=f'模型 {row[("first","second")[i]]}')
                receipts=read(p/'adoption_audit.json')[VEHICLE]['events']
                if first:
                    evt=next((e for e in receipts if e['id']==first['tag']),None)
                    if evt:ax.axvline((evt['adopted_ns']-origin)/1e6-anchor,color=COLORS[i],ls=':')
            ax.axvline(0,ls='--',lw=.9,color='.5',label='首条差异化请求发布')
            ax.set(xlabel='相对分支计划时刻 (ms)',ylabel='相对参考线横偏 (cm)',title='同一起飞配置下的最早合格实时配对')
            ax.legend()
            save(fig,dest,'02_首次换模前后横偏')
    if not (audit/'formal_commands.csv').exists():return
    chosen=next(((p,r) for p,r,_,s in retained(out,'formal') if s=='formal' and r['arm']=='route'
                 and (p/'result.json').exists()),None)
    if not chosen:return
    path,row=chosen
    measured=[q for q in data(audit/'formal_commands.csv') if q['trial']==row['id'] and q['adopt_ms']]
    clear=[x for x in data(audit/'formal_gates.csv') if x['trial']==row['id'] and x['gate'] in ('2','3')]
    trial=next(x for x in data(audit/'formal_trials.csv') if x['trial']==row['id'])
    bend=ast.literal_eval(trial['bend_spans']) if trial.get('bend_spans') else []
    fig,ax=plt.subplots(figsize=(8.7,3.2),layout='constrained')
    for c,m in zip(COLORS,(25,28,30)):
        times=[float(x['adopt_ms'])/1000 for x in measured if x['model']==str(m)]
        if times:ax.scatter(times,[m]*len(times),s=13,color=c,label=f'实际采用 {m}')
    for g in clear:
        if g['before_contact_cross_ms']:
            k=int(g['gate'])-2
            err=bend[k].get('equivalent_cm') if k<len(bend) else None
            label=f"门 {g['gate']}，净空 {float(g['margin_cm']):.1f} cm"
            if err is not None:label+=f"\n该弯横偏 {err:.1f} cm"
            x=float(g['before_contact_cross_ms'])/1000
            ax.axvline(x,color='.4',ls='--')
            ax.annotate(label,(x,30.4),xytext=(2,2),textcoords='offset points',fontsize=9)
    ax.set(xlabel='从统一发布基准起 (s)',ylabel='DNN 模型 ID',yticks=(25,28,30),ylim=(24,32),
           title='一架飞机连续两弯 · 从实际飞控采用记录复算')
    ax.legend(loc='lower right',ncol=3,fontsize=8)
    save(fig,dest,'03_连续两弯换模与穿门时间轴')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--audit',type=Path)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    plot(a.out,a.audit or a.out/'analysis/flights',a.dest or a.out/'figures')
