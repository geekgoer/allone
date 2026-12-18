"""Chinese figures for frozen Gate 3 rescue data. No geometry-only collisions."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib import font_manager
import numpy as np

def load(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

COLORS=['#3969AC','#DA7C30','#008D77']
OUTCOMES={'clean':('#16816C','o','无接触完赛'),'contact':('#B23A33','X','真实碰杆'),
          'invalid':('#747474','s','证据或时序不足')}


def label(action):
    if action=='A': return '原表 19/106'
    if action=='A2': return '同表 19/106'
    if action=='Equal': return '全程近等次数'
    if action.startswith('M'): return '难段模型 '+action[1:]
    if action.startswith('B'): return '难段 '+action[1:]+' ms' if '/' not in action else '难段 '+action[1:]
    if action.startswith('F'): return '全程 '+action[1:]+' ms' if '/' not in action else '全程 '+action[1:]
    return action


def status(row):
    if row.get('first_rod'): return 'contact'
    if row.get('clean_finish')=='True' and row.get('admitted_valid')=='True': return 'clean'
    return 'invalid'


def setup():
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':150})


def save(fig,out,name):
    fig.savefig(out/f'{name}.png',dpi=240)
    fig.savefig(out/f'{name}.pdf')
    plt.close(fig)


def legend():
    return [Line2D([0],[0],marker=m,color=c,linestyle='None',label=l,markersize=9)
            for c,m,l in OUTCOMES.values()]


def trials(planes,manifest,out):
    n=len(manifest)
    grouped={int(r['slot']):[p for p in planes if p['slot']==r['slot']] for r in manifest}
    fig,ax=plt.subplots(figsize=(10,max(4,1.8+.35*n)),layout='constrained')
    tick=[]; wind={'-1':'反向风','0':'无风','1':'正向风'}
    for y,r in enumerate(manifest):
        slot=int(r['slot'])
        tick.append(f"{slot:02d}  {wind.get(r.get('wind'),'未知')}  φ={r.get('phase_ms','?')} ms")
        items=sorted(grouped[slot],key=lambda p:(p['role']!='A',p['role'].startswith('M'),p['role']))
        for j,p in enumerate(items):
            c,m,_=OUTCOMES[status(p)]
            ax.scatter(j,y,c=c,marker=m,s=75)
            text=label(p['role'])
            if p.get('third_cm'):
                text+=f"  {float(p['third_cm']):.1f} cm"
            if p.get('admitted_valid')=='False':
                text+='（时序未全过）'
            ax.text(j+.12,y,text,va='center',fontsize=8.5)
        if r['slot'] in ('2','14','16'):
            ax.axhline(y+.5,c='#AAAAAA',lw=.7)
    ax.set(xlim=(-.25,3.0),ylim=(n-.4,-.6),yticks=range(n),yticklabels=tick,
           xticks=[0,1,2],xticklabels=['共同原表','对照动作一','对照动作二'],
           title='每次独立启动的碰杆和完赛情况（数字为第三门几何净空）')
    ax.xaxis.tick_top(); ax.tick_params(axis='both',length=0)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.legend(handles=legend(),loc='lower center',bbox_to_anchor=(.5,-.085),ncol=3,frameon=False)
    save(fig,out,'01_全部首跑')


def trajectories(planes,pairs,paths,commands,out):
    valid=[r for r in pairs if r['strict']=='True']
    rescues=[r for r in valid if r['outcome']=='rescue']
    good=next((r for r in rescues if r['stage']=='confirmation'),rescues[0] if rescues else None)
    local=next((r for r in rescues if r['action'].startswith(('M','B')) and r!=good),None)
    other=next((r for r in valid if r['stage']=='confirmation' and r['outcome']=='new_contact'),
               next((r for r in valid if r['outcome']=='both_contact'),next((r for r in valid if r['outcome']=='both_pass'),None)))
    examples=[r for r in (good,local,other) if r is not None]
    if not examples: return
    fig,axes=plt.subplots(2,len(examples),figsize=(5.4*len(examples),7.2),layout='constrained',squeeze=False)
    for col,pair in enumerate(examples):
        slot=pair['slot']; a=axes[0,col]; b=axes[1,col]
        # Actual gate inner edges and 15-cm rods, shown in signed gate coordinates.
        for side in (-96,81):
            a.add_patch(Rectangle((-.075,side),.15,15,color='#555555',alpha=.85,label='门杆' if side==-96 else None))
        a.axvline(0,color='#AAAAAA',lw=.7,ls=':')
        a.axhline(-28.5,color='#777777',lw=.7,ls=':',label='净空计算的机心边界')
        a.axhline(28.5,color='#777777',lw=.7,ls=':')
        for j,role in enumerate(('A',pair['action'])):
            r=next(p for p in planes if p['slot']==slot and p['role']==role)
            pts=[p for p in paths if p['slot']==slot and p['role']==role]
            a.plot([float(p['along_m']) for p in pts],[100*float(p['right_m']) for p in pts],
                   color=COLORS[j],lw=1.8,label=label(role),ls='-' if j==0 else '--')
            if r.get('contact_along_m'):
                a.scatter(float(r['contact_along_m']),float(r['contact_right_cm']),marker='X',s=85,color='#B23A33',
                          zorder=5,label='碰杆回调时机心')
            adoption=[c for c in commands if c['slot']==slot and c['role']==role and c['adopted_ms']
                      and 8400<=float(c['adopted_ms'])<=10100
                      and (not r.get('contact_ms_lo') or float(c['adopted_ms'])<float(r['contact_ms_lo']))]
            b.scatter([float(c['adopted_ms'])/1000 for c in adoption],[j]*len(adoption),color=COLORS[j],marker='|' if j==0 else '+',s=50)
            if r.get('contact_ms_lo'):
                b.axvspan(float(r['contact_ms_lo'])/1000,float(r['contact_ms_hi'])/1000,color='#B23A33',alpha=.14)
            if r.get('third_plane_ms') and (not r.get('contact_ms_lo') or float(r['third_plane_ms'])<=float(r['contact_ms_lo'])):
                b.scatter(float(r['third_plane_ms'])/1000,j,color=COLORS[j],marker='D',s=28)
        outcome={'rescue':'救回','both_contact':'同样碰杆','both_pass':'同样通过','new_contact':'新增碰杆'}[pair['outcome']]
        a.set(xlim=(-2.4,.8),ylim=(-100,100),xlabel='相对门面的纵向距离 (m)',ylabel='相对门中心横向距离 (cm)',
              title=f"首跑 {slot} | {outcome}")
        a.grid(alpha=.15); a.legend(loc='upper left',fontsize=8,frameon=False)
        b.set(xlim=(8.4,10.1),ylim=(-.45,1.45),yticks=[0,1],yticklabels=['原表',label(pair['action'])],
              xlabel='相对发布原点的时间 (s)',title='实际采用时刻（菱形为门面交叉）')
        b.grid(axis='x',alpha=.15)
    save(fig,out,'02_碰杆前轨迹与实际采用')


def cost(planes,capacity,out):
    fig,(a,cax,b)=plt.subplots(1,3,figsize=(15.5,5.3),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.25]})
    data=[r for r in planes if r.get('window_dpu_us') and r.get('third_cm')]
    for role in sorted({r['role'] for r in data}):
        group=[r for r in data if r['role']==role]
        for r in group:
            c,m,_=OUTCOMES[status(r)]
            a.scatter(float(r['window_dpu_us'])/1000,float(r['third_cm']),s=46,marker=m,color=c,alpha=.8)
        if role in ('B53','M24','A'):
            a.annotate(label(role),(np.median([float(r['window_dpu_us'])/1000 for r in group]),
                       np.median([float(r['third_cm']) for r in group])),xytext=(5,7),textcoords='offset points',fontsize=8)
    a.set(xlabel='窗口真实 DPU API 累计 (ms)',ylabel='第三门几何净空 (cm)',title='同一窗的实耗和飞行结果')
    a.grid(alpha=.15); a.legend(handles=legend(),loc='best',fontsize=8,frameon=False)
    eligible=[r for r in data if r['role']=='M24']
    for i,m in enumerate(eligible):
        group=[next(r for r in data if r['slot']==m['slot'] and r['role']==role) for role in ('A','B53','M24')]
        for j,r in enumerate(group):
            value=float(r['window_dpu_us'])/1000
            color,marker,_=OUTCOMES[status(r)]
            x=i*1.4+j*.36
            cax.bar(x,value,color=COLORS[j],width=.31,alpha=.85)
            cax.scatter(x,value+.65,marker=marker,color=color,s=45)
            cax.text(x,value+2.05,f'{value:.1f}',ha='center',fontsize=8)
    cax.set(xticks=[i*1.4+.36 for i in range(len(eligible))],xticklabels=[f"首跑 {r['slot']}" for r in eligible],
            xlabel='两次 19 与一次 24 的同场比较',ylabel='窗口真实 DPU API 累计 (ms)',
            ylim=(0,max([float(r['window_dpu_us'])/1000 for r in data]+[40])+8),title='接近等实耗的周期与模型')
    cax.legend(handles=[Line2D([0],[0],color=COLORS[j],lw=5,label=x) for j,x in enumerate(('原表','难段 19/53','难段 24/106'))],
               loc='upper left',fontsize=8,frameon=False)
    names=['A','F90','F60','F57','F53','B53_overlap9','B53_overlap45']
    selected=[r for name in names for r in capacity if r['basis']=='observed median estimate' and r['scenario']==name]
    y=np.arange(len(selected)); demand=[float(r['service_demand_pct']) for r in selected]
    b.barh(y,demand,color=['#3969AC' if x<=100 else '#B23A33' for x in demand],height=.6)
    b.axvline(100,color='#333333',ls='--',lw=1)
    base_labels={'A':'全员 19/106','F90':'全员 19/90','F60':'全员 19/60','F57':'全员 19/57','F53':'全员 19/53',
                 'B53_overlap9':'难段 53，最多 9 机','B53_overlap45':'难段 53，全部重叠'}
    for i,(r,x) in enumerate(zip(selected,demand)):
        b.text(103 if 90<=x<100 else x+1,i,f"{x:.1f}% / 失约 {r['misses']}",va='center',fontsize=8)
    b.set(xlim=(0,max(demand+[100])+47),yticks=y,yticklabels=[base_labels[r['scenario']] for r in selected],
          xlabel='整趟串行服务需求 / 航程时长 (%)',title='45 路离线设备估算')
    b.invert_yaxis(); b.grid(axis='x',alpha=.15)
    save(fig,out,'03_控制收益与计算代价')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('out',type=Path)
    root=p.parse_args().out; d=root/'analysis'; folder=root/'figures'; folder.mkdir(exist_ok=True)
    setup()
    planes=load(d/'per_plane.csv'); pairs=load(d/'paired_outcomes.csv')
    trials(planes,load(d/'trial_manifest.csv'),folder)
    trajectories(planes,pairs,load(d/'path_samples.csv'),load(d/'command_adoptions.csv'),folder)
    cost(planes,load(d/'capacity.csv'),folder)


if __name__=='__main__': main()
