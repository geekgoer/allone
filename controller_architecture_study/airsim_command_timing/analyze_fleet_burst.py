"""Recompute flight pairs, resource use and installation evidence for a frozen matrix."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

from .run_fleet_burst import paired, score
from .run_single_dnn_actions import geometry, route, scene, state_at
from .run_central_admission import VEHICLES


POLICIES = ('static','global','local')
LABELS = ('调优静态','全队动态','局部动态')
COLORS = ('#555555','#C25400','#006BA6')


def analyze(folder):
    recorded=json.loads((folder/'summary.json').read_text())
    pairs=[]
    outside={}
    for key,arms in recorded.items():
        for arm,original in arms.items():
            root=folder/f'{key}_{arm}'
            if not (root/'result.json').exists():
                continue
            raw=json.loads((root/'result.json').read_text())
            config=json.loads((root/'config.json').read_text())
            assert score(raw,arm,config['cfg']['budget_us'])==original, (key,arm)
            rows=raw['requests']
            assert all(a['reserved_end_ns']<=b['reserved_begin_ns'] for a,b in zip(rows,rows[1:])), (key,arm)
            versions=dict.fromkeys(VEHICLES,0)
            for r in rows:
                name=r['vehicle']
                assert versions[name]==r['previous_tag']
                if r['status']=='adopted':
                    versions[name]=r['tag']
                if name==VEHICLES[2]:
                    slot=(r['reserved_begin_ns'],r['reserved_end_ns'],r['model'])
                    assert outside.setdefault(r['release_ns'],slot)==slot
            tracks=json.loads((root/'tracks.json').read_text())
            direction=config['case']['direction']
            layout=route(direction)
            for name,phase in zip(VEHICLES,('exit','exit','straight')):
                _,_,gate,angle=scene(layout,phase,direction,False)
                measured=geometry(tracks[name],gate,angle,1.8,layout,())
                assert measured['gate_body_margin_m']==raw['flight'][name]['gate_body_margin_m']
        static=arms['static']
        for arm in POLICIES[1:]:
            current=arms[arm]
            valid=paired(static,current)
            pairs.append(dict(key=key,arm=arm,matched=valid,
                gain_cm=100*(current['minimum']-static['minimum']) if valid else None,
                individual_cm=[100*(v-u) for u,v in zip(static['margins'],current['margins'])] if valid else None,
                extra_dpu_us=current['dpu_us']-static['dpu_us'] if valid else None))
    return recorded,pairs


def figures(folder, records, pairs):
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
    keys=list(records)
    fig,(flight,delta)=plt.subplots(1,2,figsize=(11,5.4),sharey=True,layout='constrained')
    offsets=(-.18,0,.18)
    for index,key in enumerate(keys):
        for j,arm in enumerate(POLICIES):
            row=records[key][arm]
            if row['minimum'] is not None:
                flight.scatter(row['minimum']*100,index+offsets[j],marker=['o','^','s'][j],
                    facecolor='none' if row['issues'] else COLORS[j],edgecolor=COLORS[j])
        for p in (p for p in pairs if p['key']==key and p['matched']):
            j=POLICIES.index(p['arm'])
            delta.scatter(p['gain_cm'],index+offsets[j],marker=['o','^','s'][j],color=COLORS[j])
    ticks=[key.replace('predictable','名义').replace('vary','偏差变化').replace('mirror','反向弯').replace('_',' ') for key in keys]
    flight.set(yticks=range(len(keys)),yticklabels=ticks,xlabel='全队最小穿门净空（cm）',title='每点为一次三机短飞')
    flight.invert_yaxis()
    delta.axvline(0,color='#444444',ls='--',lw=.8)
    delta.axvspan(-1,1,color='#EBEBEB',zorder=0)
    delta.set(xlabel='相对同区组静态的净空变化（cm）',title='通过时序和初态核对的配对')
    for j,label in enumerate(LABELS):
        flight.scatter([],[],color=COLORS[j],label=label,marker=['o','^','s'][j])
    fig.legend(*flight.get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    fig.suptitle('三机同预算对照 · 空心点为时序验收未通过，缺净空不画点')
    fig.savefig(folder/'flight.png',dpi=200)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,3.7),layout='constrained')
    for j,arm in enumerate(POLICIES):
        rows=[records[key][arm] for key in keys]
        for ax,field in zip(axes[:2],['dpu_us','decision_ms']):
            for k,row in enumerate(rows):
                val=row.get(field)
                if val is not None:
                    ax.scatter(j+(k-5.5)*.019,val,s=23,facecolor='none' if row['issues'] else COLORS[j],edgecolor=COLORS[j])
        actual=sum(r.get('reason')=='installed' for r in rows)
        executed=sum(r.get('reason')=='installed' and not r.get('issues') for r in rows)
        axes[2].bar(j-.15,actual,width=.3,color='#AAAAAA',label='已选用短周期表' if j==0 else None)
        axes[2].bar(j+.15,executed,width=.3,color=COLORS[j],label='整场按表采用' if j==0 else None)
    axes[0].axhline(4000,ls='--',lw=.8,color='#666666')
    axes[0].set_ylabel('DPU 实际累计用时（µs）')
    axes[1].set_ylabel('读状态、检查与装表（ms）')
    axes[2].set_ylabel('场次（共 12 场）')
    axes[2].set_ylim(0,13)
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(range(3),LABELS)
        ax.set_ylim(bottom=0)
        ax.spines[['right','top']].set_visible(False)
    fig.suptitle('同一 4,000 µs 预约上限下的设备开销与配置执行')
    fig.savefig(folder/'timing.png',dpi=200)
    plt.close(fig)

    local=[p for p in pairs if p['matched'] and p['arm']=='local']
    if local:
        middle=median(p['gain_cm'] for p in local)
        representative=min(local,key=lambda p:abs(p['gain_cm']-middle))
        worst=min(local,key=lambda p:p['gain_cm'])
        examples=[representative] if representative==worst else [representative,worst]
        fig,axes=plt.subplots(len(examples),3,figsize=(10,2.8*len(examples)),
                              squeeze=False,layout='constrained')
        for line,p in enumerate(examples):
            key=p['key']
            for col,v in enumerate(VEHICLES):
                ax=axes[line,col]
                for arm in ('static','local'):
                    root=folder/f'{key}_{arm}'
                    conf=json.loads((root/'config.json').read_text())
                    track=json.loads((root/'tracks.json').read_text())[v]
                    layout=route(conf['case']['direction'])
                    gx=conf['cfg']['gate_x'][col]
                    points=[(x-gx,100*(y-state_at(layout,x/1.6)[0][1]))
                            for r in track for x,y,_ in [r['position']] if gx-.8<=x<=gx+.25]
                    if points:
                        ax.plot(*zip(*points),color=COLORS[POLICIES.index(arm)],
                                ls='--' if arm=='static' else '-',label=LABELS[POLICIES.index(arm)])
                ax.axvline(0,lw=.7,color='#666666')
                ax.set_title(f'{v} · {key}')
                ax.set_xlabel('相对门面的路线 x 坐标（m）')
                if col==0:
                    ax.set_ylabel('横向跟踪误差（cm）')
                    ax.legend(frameon=False)
        fig.suptitle('局部动态对静态 · 选取接近中位效果和效果最差的合格区组')
        fig.savefig(folder/'trajectories.png',dpi=200)
        plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    records,pairs=analyze(args.folder)
    (args.folder/'pairs.json').write_text(json.dumps(pairs,indent=2)+'\n')
    figures(args.folder,records,pairs)
    for arm in POLICIES[1:]:
        gains=[p['gain_cm'] for p in pairs if p['arm']==arm and p['matched']]
        print(arm,len(gains),'paired; median cm',median(gains) if gains else None)
