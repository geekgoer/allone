"""Regenerate whole-route results from the frozen configurations and raw logs."""

import argparse
from math import acos, dist
from pathlib import Path

import numpy as np

from .fullroute_plan import VEHICLES, reference, write_json
from .run_fullroute import read, summarize


def comparisons(folder, rows, selection):
    pairs=[]
    for i in range(1,7):
        keys=[f'pair_{i:02}_{arm}' for arm in ('a','b')]
        if not all(key in rows for key in keys):
            continue
        a,b=(rows[k] for k in keys)
        cfg_a,cfg_b=(read(folder/key/'config.json') for key in keys)
        assert cfg_a['case']==cfg_b['case'] and cfg_a['budget_us']==cfg_b['budget_us']
        record=dict(pair=i,complete_a=a['complete'],complete_b=b['complete'],
                    qualified=False)
        if a['qualified'] and b['qualified']:
            requests=[read(folder/k/'result.json')['requests'] for k in keys]
            starts=[{v:next(r for r in seq if r['vehicle']==v) for v in VEHICLES} for seq in requests]
            deltas={}
            for v in VEHICLES:
                left,right=(s[v] for s in starts)
                angle=2*acos(min(1.,abs(sum(q*r for q,r in zip(left['quaternion'],right['quaternion'])))))
                deltas[v]=[dist(left['position'],right['position']),dist(left['velocity'],right['velocity']),angle]
            record['initial_sample_difference']=deltas
            record['qualified']=all(p<=.035 and v<=.18 and a<=.09 for p,v,a in deltas.values())
        if record['qualified']:
            spend_diff=b['dpu_us']-a['dpu_us']
            margin_diff=b['min_margin_m']-a['min_margin_m']
            rmse_diff=b['rmse_m']-a['rmse_m']
            record.update(dpu_delta_us=spend_diff, min_margin_delta_m=margin_diff,rmse_delta_m=rmse_diff,
                comparable_cost=abs(spend_diff)<=a['dpu_us']*selection['spent_tolerance_fraction'],
                within_quality=all(b['aircraft'][v]['min_margin_m']>=a['aircraft'][v]['min_margin_m']-selection['net_tolerance_m'] and
                    b['aircraft'][v]['rmse_m']<=a['aircraft'][v]['rmse_m']+selection['rmse_tolerance_m'] for v in VEHICLES),
                aircraft={v:{metric:b['aircraft'][v][metric]-a['aircraft'][v][metric]
                             for metric in ('min_margin_m','rmse_m','bend_rmse_m','cross_track_rmse_m',
                                            'bend_cross_track_rmse_m')} for v in VEHICLES})
        pairs.append(record)
    return pairs


def plots(folder,pairs,output):
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    figure,axes=plt.subplots(1,3,figsize=(11,3.2),layout='constrained')
    fields=('min_margin_delta_m','rmse_delta_m','dpu_delta_us')
    labels=('全队最小净空 Δ（cm）','全程跟踪 RMSE Δ（cm）','设备接口运行时间 Δ（µs）')
    for ax,key,label,scale in zip(axes,fields,labels,(100,100,1)):
        shown=[p for p in pairs if p['qualified']]
        ax.scatter([p['pair'] for p in shown],[p[key]*scale for p in shown],color='#006BA6')
        ax.axhline(0,color='.5',lw=.8)
        ax.set(xlabel='配对区组',ylabel=label,xticks=range(1,7))
    figure.suptitle(f'B 减 A · {sum(p["qualified"] for p in pairs)}/{len(pairs)} 对通过飞行与时序检查')
    figure.savefig(output/'pairs.png',dpi=200)
    plt.close(figure)
    complete=[p for p in pairs if p['qualified']]
    if not complete:
        return
    med=np.median([p['min_margin_delta_m'] for p in complete])
    pair=min(complete,key=lambda p:abs(p['min_margin_delta_m']-med))['pair']
    figure,axes=plt.subplots(5,1,figsize=(12,9),sharex=True,layout='constrained')
    for arm,c in (('a','#555555'),('b','#006BA6')):
        root=folder/f'pair_{pair:02}_{arm}'
        cfg,raw,tracks=[read(root/f'{x}.json') for x in ('config','result','tracks')]
        case=cfg['case']
        for i,name in enumerate(VEHICLES):
            t=np.array([(p['host_ns']-raw['server_origin_ns'])*1e-9 for p in tracks[name]])
            present=(0<=t)&(t<=24)
            pos=np.array([p['position'] for p in tracks[name]])[present]
            ref=np.array([reference(case['layouts'][i],s) for s in t[present]])
            axes[i].plot(t[present],np.linalg.norm(pos-ref,axis=1),color=c,label=arm.upper())
            axes[i].set_ylabel(name+'（m）')
        # Each timestamp uses the model's actual adoption, never its release.
        for i,name in enumerate(VEHICLES):
            t=np.array([(r['adopt_server_ns']-raw['server_origin_ns'])*1e-9 for r in raw['requests']
                        if r['vehicle']==name and 'adopt_server_ns' in r])
            axes[3].scatter(t[1:],np.diff(t)*1000,s=7,color=c,marker=['o','x','^'][i])
        bins=np.arange(25)
        t=[r['dpu_start_ns']*1e-9 for r in raw['requests'] if 'dpu_run_us' in r]
        values=[r['dpu_run_us'] for r in raw['requests'] if 'dpu_run_us' in r]
        axes[4].stairs(np.histogram(t,bins,weights=values)[0],bins,color=c,label=arm.upper())
    for i,ax in enumerate(axes):
        if i<3:
            for a,b in case['bends'][i]:
                ax.axvspan(a,b,color='#DCDCDC',zorder=0)
        else:
            ax.axvspan(17,18,color='#DCDCDC',zorder=0)
    axes[0].legend()
    axes[3].set_ylabel('采用间隔（ms）')
    for i,name in enumerate(VEHICLES):
        axes[3].scatter([],[],s=12,color='#444444',marker=['o','x','^'][i],label=name)
    axes[3].legend(ncol=3,loc='upper right',fontsize=8)
    axes[4].set(xlabel='航程时间（s）',ylabel='每秒 DPU（µs）',xlim=(0,24))
    figure.suptitle(f'合格配对 {pair} · 逐机跟踪、采用间隔与设备开销')
    figure.savefig(output/'aligned.png',dpi=200)
    plt.close(figure)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    rows={d.name:summarize(d) for d in sorted(args.folder.iterdir()) if (d/'config.json').exists()}
    pairs=comparisons(args.folder,rows,read(args.selection))
    args.output.mkdir(parents=True)
    write_json(args.output/'trials.json',rows)
    write_json(args.output/'pairs.json',pairs)
    plots(args.folder,pairs,args.output)


if __name__=='__main__':
    main()
