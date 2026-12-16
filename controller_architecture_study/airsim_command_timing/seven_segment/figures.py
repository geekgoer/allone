"""Publication plots regenerated from archived timing and receipt analyses."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..run_fullroute import read
from ..time_joint_trials import NAMES


def save(fig, folder, name):
    fig.savefig(folder/f'{name}.png',dpi=190,bbox_inches='tight')
    fig.savefig(folder/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)


def data(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def exchange_figure(out,folder):
    audit=out/'analysis/development/time_joint_audit.json'
    if not audit.exists():
        return
    swaps=[r for r in read(audit)['actions'] if r['kind']=='c_swap' and not r['fixture']]
    if not swaps:
        return
    action=swaps[0]
    run=out/'development'/action['run']
    reference=run.with_name(f"{run.name.rsplit('_',1)[0]}_P")
    if not (reference/'measurement.json').exists():
        return
    board=read(run/'result.json')
    records=[board['requests'][action[key]-1] for key in ('tag','donor_tag')]
    joined=read(run/'adoption_audit.json')
    min_from_origin=action['release_ms']
    tracked=[r['vehicle'] for r in records]
    fig,ax=plt.subplots(1,2,figsize=(10,3.6),gridspec_kw={'width_ratios':[3,2]})
    for i,r in enumerate(records):
        start,end=(r[key]/1e6-min_from_origin for key in ('dpu_api_start_ns','dpu_api_end_ns'))
        at=next(e['adopted_ns'] for e in joined[r['vehicle']]['events'] if e['id']==r['tag'])
        end_to_end=(at-board['server_origin_ns'])/1e6-min_from_origin
        ax[0].barh(i,end-start,left=start,height=.36,color=('#176b84','#c05637')[i])
        ax[0].annotate(f"模型 {r['inferred_model']}",(start,i),xytext=(0,13),
                       textcoords='offset points')
        ax[0].scatter(end_to_end,i,marker='D',color='#222222',zorder=3,
                      label='飞控采用' if i==0 else None)
    ax[0].set_yticks([0,1],tracked)
    ax[0].set_ylim(-.55,1.55)
    ax[0].set_xlabel(f'相对本次首次发布 {min_from_origin} ms / ms')
    ax[0].set_title('在线交换后，板上实际执行与采用')
    ax[0].legend(frameon=False,loc='lower right')
    x=np.arange(2)
    for i,p in enumerate((reference,run)):
        gate={r['vehicle']:r['cm'] for r in read(p/'measurement.json')['gate_points'] if r['gate']==3}
        ax[1].bar(x+(.32*i-.16),[gate.get(v,np.nan) for v in tracked],.32,
                  label=('预排','现场选模')[i],color=('#778896','#176b84')[i])
    ax[1].set_xticks(x,tracked)
    ax[1].set_ylabel('第三门净空 / cm')
    ax[1].set_title('相同布局，两场飞行各自实测')
    ax[1].legend(frameon=False)
    save(fig,folder,'08_现场换模的两架飞机')


def load_figure(out,folder):
    audit=out/'analysis/formal/time_joint_audit.json'
    if not audit.exists():
        return
    runs={r['id']:r for r in read(audit)['runs']}
    pairs=[p for p in data(out/'analysis/formal/pairs.csv')
           if (p['reference'],p['arm'],p['comparable'])==('A','C','True')]
    if not pairs:
        return
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    pairs=[(runs[f"formal_{p['block']}_{NAMES[p['condition']]}_A"],
            runs[f"formal_{p['block']}_{NAMES[p['condition']]}_C"]) for p in pairs]
    for ax,(metric,units) in zip(axes,(('on_time','整场按时采用的命令数'),
                                     ('dpu_us','整场 DPU API 用时 / s'),
                                     ('peak_api_180_pct','最忙 180 ms API 占用 / %'))):
        factor=1e6 if metric=='dpu_us' else 1
        for a,c in pairs:
            ax.plot([0,1],[a[metric]/factor,c[metric]/factor],'.-',color='#176b84',alpha=.4)
        ax.set_xticks([0,1],['全程固定','现场联合'])
        ax.set_ylabel(units)
    fig.tight_layout()
    save(fig,folder,'09_命令频率与忙段负载')


def boundary_figure(out,folder):
    path=out/'segmentation/boundary_replay/device_pairs.csv'
    if not path.exists():
        return
    rows=[r for r in data(path) if r['head_due_us']=='4450']
    if len(rows)!=4:
        return
    fig,ax=plt.subplots(figsize=(8.5,3.5))
    for y,r in enumerate(sorted(rows,key=lambda r:int(r['method']))):
        finish=[float(r[k])/1000 for k in ('head_end_us','peer_end_us')]
        ax.scatter(finish[0],y,marker='s',color='#176b84',label='长任务完成' if y==0 else None)
        ax.scatter(finish[1],y,marker='o',color='#c05637',label='短任务完成' if y==0 else None)
    ax.axvline(1.2,color='.5',linestyle=':',label='短输入就绪')
    ax.axvline(3.1,color='#c05637',linestyle='--',label='短任务期限')
    ax.axvline(4.45,color='#176b84',linestyle='--',label='长任务期限')
    ax.legend(frameon=False,loc='lower left',ncol=2)
    ax.set_xlim(0,5)
    ax.set_yticks(range(4),['整网立即','整网有限等待','两段连续','段间让行'])
    ax.set_ylim(-.45,3.45)
    ax.set_xlabel('从回放开始起的实际设备时间 / ms')
    ax.set_title('同两条真实控制输入，使用构造期限')
    save(fig,folder,'10_真板设备期限边界')


def make(out):
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
                         'axes.unicode_minus':False,'pdf.fonttype':42})
    folder=out/'figures'
    folder.mkdir(exist_ok=True)
    path=out/'offline/matched_summary.csv'
    if path.exists():
        choices=[r for r in data(path) if r['cheap']=='19' and r['dear']=='22']
        x=np.arange(len(choices)); fig,ax=plt.subplots(figsize=(8,4))
        ax.bar(x-.16,[float(r['direct_mean']) for r in choices],.32,label='高档给目标状态')
        ax.bar(x+.16,[float(r['reverse_mean']) for r in choices],.32,label='交换两次推理的使用者')
        labels={'single_out':'单项偏离','single_in':'单项回正','single_neutral':'单项平缓',
                'multi_out':'多项偏离','multi_in':'多项回正','multi_neutral':'多项平缓'}
        ax.set_xticks(x,[labels.get(r['target'],r['target'])+'\n'+r['n']+' 对' for r in choices])
        ax.set_ylabel('归一化教师误差'); ax.legend(frameon=False)
        save(fig,folder,'01_等成本模型分配')
    for name,pair in (('models',('R','P')),('allocation',('L','H')),('confirmation',('P','E')),
                      ('formal',('A','C'))):
        f=out/'analysis'/name/'pairs.csv'
        if not f.exists():
            continue
        rows=[r for r in data(f) if (r['reference'],r['arm'])==pair
              and (name=='formal' or r['comparable']=='True')]
        if not rows:
            continue
        fig,axes=plt.subplots(3,1,figsize=(9,6),sharex=True)
        labels={'calm':'无风','wind+':'正风','wind-':'反风'}
        for ax,key,unit in zip(axes,('cm_gain','bend_improvement_cm','dpu_percent'),
                               ('最紧净空增量 / cm','整弯横偏减少 / cm','设备实耗变化 / %')):
            ax.bar([r['block']+' '+labels.get(r['condition'],r['condition']) for r in rows],
                   [float(r[key]) if r[key] else np.nan for r in rows],
                   color=['#776589' if key=='dpu_percent' else '#176b84' if r[key] and float(r[key])>=0
                          else '#c05637' for r in rows])
            missing=[i for i,r in enumerate(rows) if not r[key]]
            if missing:
                ax.scatter(missing,[0]*len(missing),marker='x',color='.35',label='不满足配对标准',zorder=4)
                if ax is axes[0]:ax.legend(frameon=False,loc='upper right')
            ax.axhline(0,color='.4',linewidth=.8); ax.set_ylabel(unit)
        if len(rows)>6:
            axes[-1].tick_params(axis='x',rotation=45)
        save(fig,folder,{'models':'02_固定模型换人','allocation':'03_一次慢算与两次快算',
                         'confirmation':'04_按状态换人与预排','formal':'06_四十五机全程配对'}[name])
        if name=='formal':
            usable=[r for r in rows if r.get('worst_delta_cm')]
            if usable:
                fig,ax=plt.subplots(figsize=(8,4))
                ax.scatter([float(r['cm_gain']) for r in usable],
                           [float(r['worst_delta_cm']) for r in usable])
                ax.axhline(0,color='.4',linewidth=.8)
                ax.set_xlabel('全队最紧净空增量 / cm'); ax.set_ylabel('最不利单机门前净空变化 / cm')
                save(fig,folder,'07_全队和最不利同伴')
    summary=out/'segmentation/segment_flight_audit.json'
    live=False
    if summary.exists():
        events=[e for r in read(summary)['rows'] for e in r['yields'] if e['both_adopted']]
        if events:
            live=True
            e=events[0]
            a,b=e['segments']
            head,peer=e['head_event'],e['peer_event']
            t=a['api_start_ns']; rel=lambda x:(x-t)/1e6
            fig,ax=plt.subplots(figsize=(8,3))
            for y,start,end,color in ((1,a['api_start_ns'],a['api_end_ns'],'#176b84'),
                                      (1,b['api_start_ns'],b['api_end_ns'],'#176b84'),
                                      (0,peer['api_start_ns'],peer['api_end_ns'],'#c05637')):
                ax.barh(y,rel(end)-rel(start),left=rel(start),height=.25,color=color)
            for y,r in enumerate((peer,head)):
                ax.scatter(rel(r['adopted_ns']),y,marker='D',color='#222222',zorder=4)
            ax.axvline(rel(peer['visible_ns']),linestyle='--',color='.5',label='短任务输入可见')
            ax.set_yticks([0,1],['短整网','长任务两段']); ax.set_xlabel('相对前段开始 / ms')
            ax.legend(frameon=False); save(fig,folder,'05_段间让行与飞控采用')
    probe=out/'segmentation/probe_development.csv'
    if not live and probe.exists():
        choices={r['method']:r for r in data(probe) if
                 (r['model'],r['cut'],r['row_id'])==('22','4','0') and
                 r['method'] in ('whole','split','insert19')}
        if len(choices)==3:
            fig,ax=plt.subplots(figsize=(8,3.5))
            for y,key in enumerate(('insert19','split','whole')):
                row=choices[key]
                t=int(row['front_begin_ns'])
                for part,color in (('front','#176b84'),('tail','#176b84'),('peer','#c05637')):
                    start,end=(int(row[f'{part}_{p}_ns']) for p in ('api_begin','api_end'))
                    if start and end:
                        ax.barh(y,(end-start)/1e6,left=(start-t)/1e6,height=.35,color=color)
                ends=max(int(row[f'{k}_end_ns']) for k in ('front','tail','peer'))
                ax.scatter((ends-t)/1e6,y,marker='D',color='#222222',zorder=3)
            ax.set_yticks([0,1,2],['段间插入 19','两段连续执行','整网 22'])
            ax.set_xlabel('相对前段或整网提交 / ms')
            ax.set_title('同一组真实飞行输入的板端区间')
            save(fig,folder,'05_真板整网与分段时间线')
    exchange_figure(out,folder)
    load_figure(out,folder)
    boundary_figure(out,folder)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    make(p.parse_args().out)
