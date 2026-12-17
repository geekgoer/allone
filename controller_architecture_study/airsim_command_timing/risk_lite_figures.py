"""Paired physical outcomes and real aircraft adoption, in Chinese."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator

from .fullroute_plan import write_json
from .gate_risk import gate_frame, truth
from .run_fullroute import read
from .run_single_period_contrast import digest


def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    for suffix in ('png','pdf'):
        fig.savefig(out/f'{name}.{suffix}',dpi=240)
    plt.close(fig)


def paired(out, rows):
    fig, axes=plt.subplots(3,1,figsize=(8.5,7.2),sharex=True,layout='constrained')
    scales=(('third_rod','第三门碰杆架数',1),('cm','全队最紧净空（厘米）',1),('dpu_us','DPU 实耗（秒）',1e-6))
    for ax,(key,title,factor) in zip(axes,scales):
        for i,r in enumerate(rows,1):
            values=[float(r[f'{a}_{key}'])*factor if r[f'{a}_{key}'] else None for a in 'ac']
            points=(i-.14,i+.14)
            if None not in values:
                ax.plot(points,values,color='.58',lw=1.2,zorder=1)
            for k,(x,y,c,m) in enumerate(zip(points,values,('#16597d','#ae471d'),('o','s'))):
                if y is None:
                    ax.annotate('缺',xy=(x,.88),xycoords=('data','axes fraction'),ha='center',fontsize=8,color='.35')
                else:
                    ax.scatter(x,y,color=c,marker=m,s=34,zorder=3,
                               label=('全程固定 A','现场加频 C')[k] if i==1 else None)
        ax.set_ylabel(title)
        ax.grid(axis='y',alpha=.2)
        ax.set_xlim(.57,len(rows)+.43)
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylim(bottom=-.35)
    handles,labels=axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(handles,labels,loc='upper left',ncol=2,framealpha=.9)
    conditions={'calm':'无风','wind+':'正向突风','wind-':'反向突风'}
    layouts='XYYYXX'
    axes[-1].set_xticks(range(1,len(rows)+1),[f"{layouts[int(r['block'])-1]} · {conditions[r['condition']]}" for r in rows])
    versions=[r.get('budget_version') for r in rows]
    if 'old' in versions and 'fixed' in versions:
        edge=versions.index('fixed')+.5
        for ax in axes:
            ax.axvline(edge,color='.5',linestyle=':',lw=1)
        axes[0].text(.01,1.02,'前四对：预算受误限',transform=axes[0].transAxes,fontsize=9)
        axes[0].text(.75,1.02,'后两对：已修正',transform=axes[0].transAxes,fontsize=9)
    fig.suptitle('45 机首跑配对 · 第三门内宽 162.0 厘米',fontsize=15)
    save(fig,out,'01_首跑配对')


def door_events(root, run, vehicle):
    path=root/'formal'/run
    case=read(path/'config.json')['case']
    origin=read(path/'start_clock.json')['release_origin_ns']
    plane=case['vehicles'].index(vehicle)
    state=read(path/'tracks.json')[vehicle]
    cross=truth(state,origin,gate_frame(case,plane,3))
    hits=[e for e in read(path/'measurement.json').get('bar_events',[])
          if e['vehicle']==vehicle and e['object_name'].startswith(f'FullRoute_{vehicle}_3_')]
    hit=min(hits,key=lambda e:e['sim_ns']) if hits else None
    contact=None
    if hit:
        t=hit['sim_ns']
        lo=max((x for x in state if x['sim_ns']<t),key=lambda x:x['sim_ns'],default=None)
        hi=min((x for x in state if x['sim_ns']>=t),key=lambda x:x['sim_ns'],default=None)
        if lo and hi:
            fraction=(t-lo['sim_ns'])/(hi['sim_ns']-lo['sim_ns'])
            contact=(lo['host_ns']+fraction*(hi['host_ns']-lo['host_ns'])-origin)/1e6
    return (1000*cross[2] if cross else None),contact,hit


def proof(root, data, figures):
    actions=table(data/'risk_actions.csv')
    rows=table(data/'paired_aircraft.csv')
    indexed={(r['c'],r['vehicle']):r for r in rows}
    observed=sorted((a for a in actions if a['adopted_ms']),key=lambda a:(a['run'],float(a['adopted_ms'])))
    if not observed:
        return
    def improves(a):
        q=indexed.get((a['run'],a['vehicle']),{})
        return q.get('a_third_rod')=='True' and q.get('c_third_rod')=='False' and q.get('c_reached')=='True'

    first=next((a for a in observed if improves(a)),observed[0])
    failure=next((a for a in observed if indexed.get((a['run'],a['vehicle']),{}).get('c_third_rod')=='True'),None)
    rejected=next((a for a in actions if a['run']==first['run'] and a['plan_status'] in ('screen_rank','planning_window')
                   and a['next_adopted_ms']),None)
    rejected=rejected or next((a for a in actions if a['run']==first['run'] and a['plan_status']=='screen_no_response'
                                and a['next_adopted_ms']),None)
    examples=[(first,'首次同时记录到采用与仅 A 碰杆' if improves(first) else '最早实际采用')]
    if failure:
        examples.append((failure,'采用额外更新后仍碰杆'))
    elif rejected:
        examples.append((rejected,'一次保留原表'))
    fig, grid=plt.subplots(len(examples),1,figsize=(8.5,2.05*len(examples)+.7),squeeze=False,layout='constrained')
    checked=[]
    for ax,(r,title) in zip(grid[:,0],examples):
        crossing,contact,hit=door_events(root,r['run'],r['vehicle'])
        origin=float(r['release_ms'])
        times=[]
        for col,label,marker,c,divisor,y in (
                ('detail_visible_ns','状态到达','o','#16597d',1e6,.82),
                ('state_visible_ns','粗筛状态','o','#16597d',1e6,.82),
                ('commit_ns','安装','D','#427050',1e6,.32),
                ('check_start_ns','检查','D','#555555',1e6,.32),
                ('adopted_ms','采用额外命令','^','#ae471d',1,.60),
                ('next_adopted_ms','采用下一基础命令','s','#74507d',1,.32)):
            if not r[col] or float(r[col])<=0:
                continue
            if col=='state_visible_ns' and r['detail_visible_ns'] or col=='check_start_ns' and r['commit_ns']:
                continue
            times.append((float(r[col])/divisor,label,marker,c,y))
        if crossing is not None:
            times.append((crossing,'通过第三门平面','x','#222222',.82))
        if contact is not None:
            times.append((contact,'实体碰杆（估计时刻）','v','#a32b32',.50))
        if times:
            level=[t[0]-origin for t in times]
            ax.hlines(.13,min(level)-12,max(level)+12,color='.78',lw=1)
            for t,label,m,c,y in times:
                offset=t-origin
                ax.vlines(offset,.13,y-.07,color=c,alpha=.62,lw=.9)
                ax.scatter(offset,.13,color=c,marker=m,s=36,zorder=3)
                ax.text(offset,y,label,ha='center',va='bottom',color=c,fontsize=9)
            ax.set_xlim(min(level)-50,max(level)+65)
        if crossing is None:
            ax.text(.98,.68,'缺第三门平面通过时间',transform=ax.transAxes,ha='right',color='.33',fontsize=9)
        ax.set_ylim(.02,.96)
        ax.set_yticks([])
        ax.set_xlabel('相对额外更新的原定发布时间（毫秒）')
        ax.set_title(f"{title} · {r['run'].replace('formal_','')} · {r['vehicle']}",loc='left',fontsize=11)
        checked.append(dict(trial=r['run'],vehicle=r['vehicle'],tag=r['tag'],gate_cross_ms=crossing,
                            native_contact=hit,contact_host_ms_est=contact,
                            timestamps_ms={t[1]:t[0] for t in times},position_origin_ms=origin,
                            plane_after_extra_ms=crossing-float(r['adopted_ms']) if crossing is not None and r['adopted_ms'] else None,
                            observed_outcomes=indexed.get((r['run'],r['vehicle']))))
    save(fig,figures,'02_实际采用时序')
    write_json(figures/'timeline_sources.json',checked)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--previous',type=Path)
    a=p.parse_args()
    source=a.out/('recompute' if a.verify else 'analysis')/'formal'
    out=a.out/'figures'; out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name(),
                         'axes.unicode_minus':False,'pdf.fonttype':42})
    rows=table(source/'primary_pairs.csv')
    provenance={f.name:digest(f) for f in source.glob('*.csv')}
    if a.previous:
        old=a.previous/('recompute' if a.verify else 'analysis')/'formal'
        trials={r['id']:r['state'] for r in table(old/'first_attempts.csv')}
        prev=[r for r in table(old/'primary_pairs.csv') if any(trials[r[k]]!='not_run' for k in 'ac')]
        assert not {r['block'] for r in prev}&{r['block'] for r in rows}
        rows=[dict(r,budget_version='old') for r in prev]+[dict(r,budget_version='fixed') for r in rows]
        provenance['previous/primary_pairs.csv']=digest(old/'primary_pairs.csv')
    paired(out,rows)
    proof(a.out,source,out)
    write_json(out/'sources.json',dict(python=__import__('sys').version.split()[0],matplotlib=matplotlib.__version__,
        source_sha256=provenance,dpi=240,formats=['png','pdf'],
        unit_of_replication='paired trials; only two layouts; missing measurements shown without connection'))


if __name__=='__main__':
    main()
