"""Recompute the control-boundary evidence and export three Chinese figures."""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
import numpy as np

from .control_boundary_plan import PERIODS
from .control_boundary_study import board_us, paired
from .fullroute_plan import write_json
from .gate_guard_audit import frame, rotation
from .run_fullroute import read


OUTCOMES={'bar_contact':('碰杆','#b83d38','×'),'clean_pass':('无接触通过','#2d7966','✓'),
          'other_contact':('其他接触','#8e5b73','!'),'technical_or_control_failure':('中断','#daa554','!'),
          'incomplete':('未完整通过','#d9c590','△'),'unknown':('接触不明','#cbc4b8','?')}
NAMES={'left':'左杆','right':'右杆','top':'上杆','bottom':'下杆'}


def records(out):
    return {p.parent.name:read(p) for p in sorted(out.glob('*/report.json'))}


def geometry_plot(g, freeze, out):
    fig,(ax,margin)=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    _,basis=frame(freeze['case'])
    nominal=g['nominal']; worst=g['expanded']; xy=np.array([m['local'] for m in nominal])
    for bar in g['bars']:
        x,y,_=bar['center']; dx,dy,_=bar['half']; side=bar['name'] in ('left','right')
        ax.add_patch(Rectangle((x-dx,y-dy),2*dx,2*dy,facecolor='#2b3843' if side else 'none',
                     edgecolor='#7b8190',lw=1.4,linestyle='-' if side else '--'))
        if side:
            ax.text(x+.105,y,NAMES[bar['name']],va='center')
    ax.plot(xy[:,0],xy[:,1],color='#276e9a',lw=2,label='参考机心')
    for r,color,alpha in ((worst,'#bc4130',.55),(nominal[g['plane_ms']-17600],'#276e9a',.40)):
        signs=np.array([(x,y,z) for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        # Project the three-dimensional body corners. Connecting a 2-D hull
        # avoids drawing the larger axis-aligned envelope as the actual body.
        from scipy.spatial import ConvexHull
        points=((signs*g['body_half'])@rotation(r['q']).T@basis.T+np.array(r['local']))[:,:2]
        ax.add_patch(Polygon(points[ConvexHull(points).vertices],facecolor=color,edgecolor=color,alpha=alpha))
    ax.set(xlim=(-1.8,1.25),ylim=(-1.05,1.05),xlabel='机心距门面（米）',ylabel='横向位置，向右为正（米）',aspect='equal',title='参考机身与四根门杆的俯视图')
    ax.legend(handles=[Line2D([],[],color='#276e9a',label='参考机心'),Line2D([],[],color='#bc4130',lw=6,label='最紧时的机身包络'),
                       Line2D([],[],color='#7b8190',ls='--',label='上下杆的重叠投影')],loc='lower left',fontsize=9)
    t=np.array([r['t_ms'] for r in nominal])/1000
    margin.plot(t,[r['unexpanded']*100 for r in nominal],color='#276e9a',label='原尺寸包络')
    margin.plot(t,[r['expanded']*100 for r in nominal],color='#bc4130',label='加经验外扩')
    margin.axhline(0,color='#7b8190',ls='--',lw=1); margin.axvline(g['plane_ms']/1000,color='#7b8190',ls=':',lw=1)
    margin.axvspan(g['front_ms']/1000,g['rear_ms']/1000,color='#cfd8e1',alpha=.24)
    margin.set(xlim=(18.7,20.5),ylim=(-15,55),xlabel='参考时间（秒）',ylabel='包络与最近门杆的有符号距离（厘米）',title='负值表示包络重叠，碰杆需看引擎回调')
    margin.legend(loc='upper right',fontsize=9)
    fig.savefig(out/'01_参考机身与四根门杆.png',dpi=180); plt.close(fig)


def matrix_plot(cells,out):
    bands=(('M5',4),('M5',3),('M5',2),('M5',0),('M5',-4),('Q3.5',4),('Q3.5',3),('Q3.5',2),('Q3.5',0),('Q3.5',-4))
    added=sorted({(c,w) for b,c,p,w in cells if c not in {'M5','Q3.5'}},
                 key=lambda v: (v[0][0],int(v[0][1:]) if v[0][1:].isdigit() else 99,v[1]))
    bands+=tuple(added)
    labels={'M5':'板端模型 5','Q3.5':'原教师','Q7':'增益 7 教师','Q10':'增益 10 教师','Qgate':'门框约束教师'}
    fig,axs=plt.subplots(1,2,figsize=(11.8,1.7+.36*len(bands)),layout='constrained',sharey=True)
    for ax,b in zip(axs,('b01','b03')):
        for i,(c,w) in enumerate(bands):
            for j,p in enumerate(PERIODS):
                r=cells.get((b,c,p,w)); did=r and r['outcome']
                qualifying=bool(r and r['timing_valid'])
                legend=OUTCOMES.get(did,('未试','#f3f5f7','—'))
                ax.add_patch(Rectangle((j-.48,i-.47),.96,.94,facecolor=legend[1],edgecolor='white',
                                       alpha=1 if qualifying or not r else .50))
                text=legend[2] if not r or qualifying else '!'
                ax.text(j,i,text,ha='center',va='center',fontsize=11,color='white' if qualifying and did in ('clean_pass','bar_contact') else '#28323a')
        ax.set(xticks=range(len(PERIODS)),xticklabels=PERIODS,yticks=range(len(bands)),
               yticklabels=[f'{labels.get(c,c.replace("M","板端模型 "))}  {w:+d} 米/秒' for c,w in bands],
               xlabel='控制周期（毫秒）',title=f'初态 {b.upper()}',xlim=(-.55,6.55),ylim=(len(bands)-.45,-.55))
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle('风力、控制周期和真实碰杆记录　✓ 无接触通过　× 碰杆　! 中断或时序不合格　— 未试')
    fig.savefig(out/'02_风力周期与真实碰杆.png',dpi=180); plt.close(fig)


def trajectory_plot(a,b,out):
    fig,(ax,times)=plt.subplots(2,1,figsize=(10.8,6.2),layout='constrained',sharex=True)
    colors=('#257498','#b64f3d')
    labels={'M5':'板端模型 5','Q3.5':'原教师','Q7':'增益 7 教师','Q10':'增益 10 教师','Qgate':'门框约束教师'}
    def label(r,default):
        if not r:
            return default
        s=r['spec']
        return f'{labels.get(s["controller"],s["controller"])}、{s["period"]} 毫秒'
    series=[(a,label(a,'固定配置')),(b,label(b,'候选动作'))]
    if a:
        s=a['spec']; wind=f'{s["wind"]:+d} 米/秒' if s['wind'] else '无风'
        fig.suptitle(f'初态 {s["block"].upper()}　{wind}　对照命令采用和过门结果')
    for i,(r,label) in enumerate(series):
        if not r or not r.get('local_track',{}).get('rows'):
            continue
        trace=np.array(r['local_track']['rows']); time=trace[:,0]/1000
        ax.plot(time,trace[:,2]*100,label=label,color=colors[i]); ax.plot(time,trace[:,7]*100,color=colors[i],ls='--',alpha=.6)
        lines=[c['adopted_before_ms']/1000 for c in r['commands'] if c['planned_ms'] is not None and 'adopted_before_ms' in c]
        times.eventplot(lines,lineoffsets=i,colors=colors[i],linelengths=.52)
        marker=r.get('first_contact_ms') or r.get('tail_clear_ms')
        if marker is not None:
            for axis in (ax,times):
                axis.axvline(marker/1000,color=colors[i],alpha=.65,ls=':')
            times.scatter(marker/1000,i,color=colors[i],marker='x' if r.get('contacts') else 'o',zorder=5)
    if not ax.lines:
        ax.text(.5,.5,'尚无可复算的新闭环轨迹',ha='center',va='center',transform=ax.transAxes)
    else:
        ax.legend(loc='best',fontsize=9)
    if not b:
        times.text(.99,.90,'候选轨迹缺测',ha='right',va='top',transform=times.transAxes,color='#6b7781')
    ax.set(ylabel='横向位置／包络距离（厘米）',title='实线为机心横向位置，虚线为门杆包络距离')
    ax.axhline(0,color='#a1a9af',lw=.8)
    times.set(xlim=(17.6,20.8),ylim=(-.65,1.65),yticks=(0,1),yticklabels=[label for _,label in series],
              xlabel='仿真参考时间（秒）',title='飞控确认采用的时刻　× 首碰　● 机尾离门')
    fig.savefig(out/'03_采用时刻与碰前轨迹.png',dpi=180); plt.close(fig)


def aligned_track(a,b):
    rows=[r.get('local_track',{}).get('rows') for r in (a,b)]
    if not all(rows):
        return None
    traces=[np.array(r) for r in rows]
    # The reference gates are approached in increasing normal distance. Stop at
    # the first reversal so interpolation cannot mix an inward and outward pass.
    def approach(trace):
        index=np.where(np.diff(trace[:,1])<=0)[0]
        return trace[:index[0]+1] if index.size else trace
    traces=[approach(r) for r in traces]
    limit=min(r[-1,1] for r in traces)
    lower=max(r[0,1] for r in traces)
    fields={0:'ms',2:'lateral_m',5:'lateral_velocity_mps',7:'envelope_m',9:'roll_rad',10:'yaw_rad'}
    return [dict(advance_m=d,base={name:float(np.interp(d,traces[0][:,1],traces[0][:,i])) for i,name in fields.items()},
                 edit={name:float(np.interp(d,traces[1][:,1],traces[1][:,i])) for i,name in fields.items()})
            for d in (-.8,-.5,limit) if lower<=d<=limit]


def report(out,attempt):
    freeze,geometry=(read(out/x) for x in ('freeze.json','geometry.json'))
    default=out/'first_runs'; active=out/'technical'/attempt if attempt else default
    runs=records(active); cells={(s['block'],s['controller'],s['period'],s['wind']):r for n,r in runs.items()
                                for s in (r['spec'],) if s.get('stage') in {'baseline','period','wind','wind60','teacher','model'}
                                and not n.endswith('_4_2')}
    _,basis=frame(freeze['case'])
    all_attempts=[default,*sorted(p for p in (out/'technical').glob('*') if p.is_dir())]
    manifest=[dict(file=str(base/name/'report.json'),trial=name,spec=r['spec'],outcome=r['outcome'],
                   timing_valid=r['timing_valid'],dpu_us=board_us(r),adopted=len([c for c in r['commands'] if 'adopted_wall_ns' in c]),
                   saturated_messages=sum(c.get('details',{}).get('saturated_input_channels',0)>0 for c in r['commands']),
                   first_contact_ms=r.get('first_contact_ms'),tail_clear_ms=r.get('tail_clear_ms'),error=r.get('error'))
              for base in all_attempts for name,r in records(base).items()]
    comparisons=[]
    for (block,c,p,w),r in cells.items():
        base=cells.get((block,'M5',80,w))
        if not base or base is r:
            continue
        match=paired(base,r,basis)
        comparisons.append(dict(block=block,controller=c,period=p,wind=w,baseline=base['outcome'],
                                comparison=r['outcome'],dpu_delta_us=board_us(r)-board_us(base),
                                aligned_pre_contact=aligned_track(base,r),**match))
    holdout=[]
    for name,edit in runs.items():
        if not name.endswith('_candidate') or not name.startswith(('r','delay_r')):
            continue
        base_name=name.removesuffix('_candidate')+'_base'
        if base_name not in runs:
            continue
        base=runs[base_name]
        holdout.append(dict(base=base_name,edit=name,wind=edit['spec']['wind'],offset_m=edit['spec']['offset_m'],
                            delay_steps=edit['spec']['delay_steps'],base_outcome=base['outcome'],edit_outcome=edit['outcome'],
                            dpu_delta_us=board_us(edit)-board_us(base),aligned_pre_contact=aligned_track(base,edit),
                            **paired(base,edit,basis)))
    interrupted=[str(p.parent) for p in sorted((out/'interruptions').glob('*/context.txt'))]
    write_json(out/'analysis_summary.json',dict(active=str(active),first_runs=sum(1 for r in manifest if 'first_runs' in r['file']),
                    active_outcomes=Counter(r['outcome'] for r in runs.values()),manifest=manifest,pairs=comparisons,
                    holdout_pairs=holdout,interruption_directories=interrupted))
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10,
                         'axes.titleweight':'medium','savefig.facecolor':'white'})
    geometry_plot(geometry,freeze,out); matrix_plot(cells,out)
    a,b=cells.get(('b01','M5',80,4)),cells.get(('b01','M5',20,4))
    decision=active/'decision.json'
    if decision.exists():
        first=next((p for p in read(decision).get('holdout_pairs',[]) if p['rescue']),None)
        if first:
            a,b=(runs[first[k]] for k in ('base','edit'))
    trajectory_plot(a,b,out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--attempt')
    a=p.parse_args(); report(a.out,a.attempt)
