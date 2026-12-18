"""Chinese evidence figures for the model 19 flight and capacity contrasts."""
import argparse
from pathlib import Path

import numpy as np

from .gate_rescue19_figures import COLORS, OUTCOMES, legend, load, save, setup, status
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

LABEL={'A':'全程 106 ms','B53':'仅难段 53 ms','F60':'全程 60 ms','F82':'全程 82 ms','Equal':'近等实耗均匀表'}
DECISION={'unknown':'配对或证据不足','rescue':'严格救回','both_pass':'双方通过',
          'both_contact':'双方碰杆','new_contact':'严格新增碰杆'}
DEVICE={'f106':'全程 106','f99':'全程 99','f82':'全程 82','f60':'全程 60','f53':'全程 53',
        'stagger':'局部 53 错峰','overlap':'局部 53 全重叠'}
WIND={'-1':'反风','0':'无风','1':'正风'}
STATUS={'on_time':('#147B66','|','按期结果'),'completed_late':('#BA542B','x','完成但晚于期限'),
        'expired_before_service':('#51468A','v','开算前过期'),'other':('#666666','s','异常或缺失')}


def flight_grid(planes,pairs,manifest,dest):
    n=len(manifest)
    fig,(ax,b)=plt.subplots(1,2,figsize=(12.5,9.5),layout='constrained',gridspec_kw={'width_ratios':[2.1,1]})
    ytick=[]
    for y,r in enumerate(manifest):
        slot=r['slot']; ytick.append(f"{int(slot):02d}　φ {r['phase_ms']} ms　{WIND[r['wind']]}")
        own=sorted((p for p in planes if p['slot']==slot),key=lambda p:p['aircraft'])
        for j,p in enumerate(own):
            color,marker,_=OUTCOMES[status(p)]
            ax.scatter(j,y,color=color,marker=marker,s=56)
            ax.text(j+.12,y,LABEL[p['role']],fontsize=8,va='center')
        for j,p in enumerate(q for q in pairs if q['slot']==slot and q['candidate']=='B53'):
            code=p['outcome']; x=j*.5
            color={'rescue':'#147B66','new_contact':'#B23A33','unknown':'#747474'}.get(code,'#333333')
            strong=p['reference']=='A'
            suffix='比原表' if strong else '比 '+LABEL[p['reference']].replace('全程 ','')
            b.text(x,y,f'{suffix}\n{DECISION.get(code,code)}',color=color,fontsize=7.5,va='center')
        if int(slot) in (6,10,12):
            for a in (ax,b):a.axhline(y+.5,color='#BBBBBB',lw=.6)
    for a in (ax,b):
        a.set(ylim=(n-.3,-.7)); a.set_yticks(range(n)); a.tick_params(axis='both',length=0)
        for z in a.spines.values():z.set_visible(False)
    ax.set(xlim=(-.16,3.17),yticklabels=ytick,xticks=[0,1,2],xticklabels=['无人机 1','无人机 2','无人机 3'],
           title='模型 19 的 18 场三机首跑')
    ax.xaxis.tick_top()
    b.set(xlim=(-.05,.98),yticklabels=[],xticks=[],title='局部加频同场配对判定')
    ax.legend(handles=legend(),loc='lower center',bbox_to_anchor=(.53,-.07),ncol=3,frameon=False)
    save(fig,dest,'01_三机首跑与配对')


def examples(planes,pairs,paths,commands,manifest,dest):
    primary=[r for r in pairs if r['reference']=='A' and r['candidate']=='B53' and r['strict']=='True']
    favorable=next((r for r in primary if r['outcome']=='rescue'),None)
    opposite=next((r for r in primary if r['outcome']=='new_contact'),None)
    flat=next((r for r in primary if r['outcome']=='both_contact'),next((r for r in primary if r['outcome']=='both_pass'),None))
    items=[p for p in (favorable,opposite or flat) if p]
    if not items:return
    fig,axes=plt.subplots(2,len(items),figsize=(7*len(items),7.5),layout='constrained',squeeze=False)
    for col,pair in enumerate(items):
        slot=pair['slot']; a,b=axes[:,col]
        r=next(r for r in manifest if r['slot']==slot)
        for target in (-96,81):
            a.add_patch(Rectangle((-.075,target),.15,15,color='#5A5A5A',label='实体杆' if target==-96 else None))
        a.axvline(0,color='#999999',ls=':',lw=.8)
        for y in (-28.5,28.5):a.axhline(y,color='#999999',ls=':',lw=.8)
        for y,t,k in ((0,'A',0),(1,'B53',1)):
            p=next(z for z in planes if z['slot']==slot and z['role']==t)
            trace=[z for z in paths if z['slot']==slot and z['role']==t]
            a.plot([float(z['along_m']) for z in trace],[100*float(z['right_m']) for z in trace],color=COLORS[k],
                   lw=1.9,ls='-' if not k else '--',label=LABEL[t])
            limit=float(p['contact_ms_lo']) if p.get('contact_ms_lo') else 10100
            if p.get('contact_along_m'):
                a.scatter(float(p['contact_along_m']),float(p['contact_right_cm']),color='#B23A33',marker='X',s=80,zorder=4)
                b.axvspan(limit/1000,float(p['contact_ms_hi'])/1000,color='#B23A33',alpha=.18)
            q=[z for z in commands if z['slot']==slot and z['role']==t and z['sample_relative_ms']
               and z.get('adopted_ms') and 8400<=float(z['adopted_ms'])<=limit]
            for e in q:
                x0=float(e['sample_relative_ms'])/1000; x1=float(e['adopted_ms'])/1000
                b.plot((x0,x1),(y-.16,y+.10),color=COLORS[k],lw=.6,alpha=.55)
            b.scatter([float(e['sample_relative_ms'])/1000 for e in q],[y-.16]*len(q),color=COLORS[k],marker='.',s=21)
            b.scatter([float(e['adopted_ms'])/1000 for e in q],[y+.10]*len(q),color=COLORS[k],marker='|',s=50)
            extra=[e for e in q if e['extra']=='True']
            b.scatter([float(e['adopted_ms'])/1000 for e in extra],[y+.10]*len(extra),marker='+',color='#333333',s=32)
        for idx,x in enumerate(r['wind_returns_ms'].split(';')[1:]):
            b.axvline(float(x)/1000,color='#655F9E',alpha=.6,ls='--',lw=.8,label='风调用返回' if idx==0 else None)
        a.set(xlim=(-2.5,.65),ylim=(-100,100),xlabel='相对第三门纵向距离 (m)',ylabel='相对门中心横向距离 (cm)',
              title=f"首跑 {slot}　{DECISION[pair['outcome']]}")
        a.legend(loc='upper left',frameon=False,fontsize=8); a.grid(alpha=.12)
        b.set(xlim=(8.4,10.03),ylim=(-.42,1.62),yticks=[0,1],yticklabels=[LABEL['A'],LABEL['B53']],
              xlabel='距发布原点 (s)',title='采样与实际采用')
        handles=[Line2D([0],[0],color='#333333',marker=m,ls='None',label=l)
                 for m,l in (('.','机侧采样'),('|','飞控采用'),('+','新增命令采用'))]
        handles+=b.get_legend_handles_labels()[0]
        b.legend(handles=handles,loc='upper center',ncol=4,frameon=False,fontsize=8)
        b.grid(axis='x',alpha=.15)
    save(fig,dest,'02_阵风采样采用与碰前轨迹')


def chosen_stream(streams,requests):
    selected=[r for r in streams if r['scenario']=='n60_f60_buffered1' and r['labels']=='stagger' and r['scope']=='difficulty']
    repeated=[r for r in selected if r.get('first_consecutive_release_us')]
    if repeated:
        return min(repeated,key=lambda r:(int(r['first_consecutive_release_us']),int(r['stream'])))
    spans={r['stream']:r for r in selected}
    measured=[j for j in requests if j['scenario']=='n60_f60_buffered1' and j['vehicle'] in spans and j.get('end_us')
              and int(spans[j['vehicle']]['from_us'])<=int(j['release_us'])<int(spans[j['vehicle']]['to_us'])]
    if not measured: return None
    j=min(measured,key=lambda j:(int(j['device_due_us'])-int(j['end_us']),int(j['vehicle'])))
    return spans[j['vehicle']]


def device_figure(data,streams,requests,dest):
    fig,axes=plt.subplots(2,2,figsize=(13.5,9.1),layout='constrained')
    ax,b,c,z=axes.flat
    order=list(DEVICE); values=[45,48,60]; colors=['#3969AC','#818581','#DC8534']
    for k,n in enumerate(values):
        for source in (1,2):
            rows={r['arm']:r for r in data if int(r['n'])==n and int(r['source'])==source and r.get('on_time_pct')}
            if not rows:continue
            xs=np.arange(len(order))+(k-1)*.23+(.035 if source==1 else -.035)
            y=[float(rows[a]['on_time_pct']) if a in rows else np.nan for a in order]
            ax.scatter(xs,y,marker='o' if source==1 else '+',color=colors[k],s=45)
            v=[float(rows[a]['stagger_difficulty_max_run']) if a in rows else np.nan for a in order]
            b.scatter(xs,v,marker='o' if source==1 else '+',color=colors[k],s=45)
    ax.set(ylabel='设备按期完成率 (%)',ylim=(-4,105),title='全部逻辑流的真板结果')
    b.set(ylabel='同一路连续失约最大条数',title='同一套错峰难段标记')
    for a in (ax,b):
        a.set_xticks(range(len(order)),[DEVICE[x] for x in order],rotation=25,ha='right')
        a.grid(axis='y',alpha=.16)
    ax.legend(handles=[Line2D([0],[0],ls='None',marker='o',color=colors[i],label=f'{n} 路') for i,n in enumerate(values)]
              +[Line2D([0],[0],ls='None',marker=m,color='#333333',label=f'来源 {i}') for i,m in enumerate(('o','+'),1)],
              loc='lower left',ncol=2,frameon=False,fontsize=8)
    sixty=[r for r in data if r['n']=='60' and r['arm'] in ('f60','f53','overlap','stagger') and r.get('extra_planned')]
    arms=['f60','f53','overlap','stagger']
    for i,arm in enumerate(arms):
        q=sorted([r for r in sixty if r['arm']==arm],key=lambda r:r['source'])
        for j,r in enumerate(q):
            x=i+(j-.5)*.28
            base=int(r['base_missed']); extra=int(r['extra_missed'])
            c.bar(x,base,.23,color='#B23A33')
            c.bar(x,extra,.23,bottom=base,color='#E1A765',hatch='//')
            if base+extra==0:
                c.annotate('0',(x,0),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
    c.set(ylabel='设备失约条数',title='60 路基础与额外更新（左、右为来源 1、2）',
          xticks=range(4),xticklabels=[DEVICE[a] for a in arms])
    c.legend(handles=[Rectangle((0,0),1,1,color='#B23A33',label='基础／固定请求'),
                      Rectangle((0,0),1,1,color='#E1A765',hatch='//',label='局部新增请求')],
             frameon=False,fontsize=8)
    selected=chosen_stream(streams,requests)
    if selected:
        v=selected['stream']; a0=int(selected['from_us']); b0=int(selected['to_us'])
        r0=[r for r in requests if r['vehicle']==v and a0-250000<=int(r['release_us'])<=b0+250000]
        for row,arm in enumerate(('f106','f82','stagger','overlap','f60','f53')):
            ss=[r for r in r0 if r['scenario']==f'n60_{arm}_buffered1' and r['received_log']=='True']
            for code,(color,mark,_) in STATUS.items():
                points=[int(r['release_us'])/1e6 for r in ss if r['status']==code]
                z.scatter(points,[row]*len(points),color=color,marker=mark,s=23)
        z.axvspan(a0/1e6,b0/1e6,color='#DDDDDD',alpha=.45,zorder=0)
        criterion='首个难段连续失约' if selected.get('first_consecutive_release_us') else '最小期限余量'
        z.set(xlabel='请求发布时间 (s)',yticks=range(6),yticklabels=[DEVICE[a] for a in ('f106','f82','stagger','overlap','f60','f53')],
              title=f"来源 1，流 {v} · {criterion}")
        z.legend(handles=[Line2D([0],[0],color=col,ls='None',marker=m,label=l) for col,m,l in STATUS.values()],
                 frameon=False,fontsize=7,ncol=2,loc='lower center',bbox_to_anchor=(.5,-.38))
    else:
        z.text(.5,.5,'60 路例尚无板端记录',transform=z.transAxes,ha='center')
    save(fig,dest,'03_真板容量与连续失约')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('out',type=Path)
    out=p.parse_args().out; d=out/'analysis'; dest=out/'figures'; dest.mkdir(exist_ok=True); setup()
    flight=[load(d/f'{f}.csv') for f in ('flight_planes','flight_pairs','flight_manifest')]
    flight_grid(*flight,dest)
    examples(*flight[:2],load(d/'flight_paths.csv'),load(d/'adoptions.csv'),flight[2],dest)
    device_figure(*(load(d/f'{f}.csv') for f in ('capacity','per_stream_gaps','sixty_source_one')),dest)


if __name__=='__main__':main()
