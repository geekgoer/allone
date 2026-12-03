"""Build the action table from frozen short-flight records without filling unknowns."""

import argparse
from collections import Counter
import csv
from math import dist
from pathlib import Path
from statistics import median

from .analyze_fleet_burst import analyze
from .fullroute_plan import write_json
from .run_fullroute import read, summarize


VEHICLES = ('Drone1','Drone2','Drone3')
SINGLE = 'central_dnn_actions_20261201_001'
TIMING = 'central_partial_offload_20261201_004/paired'
DESCRIPTIONS = {
    'period':'模型 5，540 ms 内的三个 180 ms 间隔改为四个 135 ms 间隔',
    'model':'固定 180 ms，整场九次从模型 5 换至 11',
    'longer':'模型 5，整场从 180 ms 放宽至 216 ms',
    'combined':'缩短四个间隔，同时整场十次改用模型 11',
}


def status(run):
    if run.get('infrastructure_error'):
        return run['infrastructure_error']
    return next((str(r['status'])+(' DPU='+str(r['dpu_status']) if 'dpu_status' in r else '')
                 for r in run['requests'] if r['status']!='adopted'),None)


def counts(rows):
    return dict(Counter(str(r['model']) for r in rows if 'dpu_run_us' in r or 'dpu_reported_us' in r))


def outcome_deltas(base, action, field):
    direction=-100 if field=='offset' else 100
    return {v:None if base[v] is None or action[v] is None else direction*(action[v]-base[v])
            for v in VEHICLES}


def single(root):
    for folder in ('formal_validated','holdout_reverse_exit','straight_longer','exit_nominal_combined'):
        for state,cell in read(root/SINGLE/folder/'summary.json').items():
            for action,group in cell['actions'].items():
                pairs=[]
                for i,pair in enumerate(group['pairs'],1):
                    paths=[f'{SINGLE}/{folder}/{state}_{i}_{arm}.json' for arm in ('reference',action)]
                    base,new=(read(root/p) for p in paths)
                    ready=next((r for r in base['requests'] if r.get('position')), {})
                    first_state={k:ready[k] for k in ('position','velocity','sample_server_ns','ready_ns')
                                 if k in ready}
                    age=[(r['adopt_server_ns']-r['sample_server_ns'])/1e6
                         for r in new['requests'] if 'adopt_server_ns' in r]
                    before,after=pair['dpu_run_us']
                    pairs.append(dict(qualified=pair['matched'] and pair['clearance_gain_m'] is not None,
                        target_delta_cm=None if pair['clearance_gain_m'] is None else 100*pair['clearance_gain_m'],
                        default_cm=None if cell['reference_margins_m'][i-1] is None else 100*cell['reference_margins_m'][i-1],
                        dpu_us=[before,after],device_counts=[counts(r['requests']) for r in (base,new)],
                        adoption_skew_ms=pair.get('adoption_skew_ms'),
                        first_four_intervals_ms=pair['first_four_intervals_ms'], sample_age_ms=age,
                        first_ps_sample=first_state, direction=base.get('direction'),
                        failure=[status(base),status(new)], peer_delta_cm=None, paths=paths))
                yield dict(source=folder,state=state,action=action,scope=DESCRIPTIONS[action],
                           metric='机体穿门净空',noise_cm=100*cell['threshold_m'] if cell['threshold_m'] is not None else None,
                           cost_scope='DPU API',pairs=pairs)


def timing(root):
    data=read(root/TIMING/'timing_summary.json')
    for phase,k in (('approach',4),('correction',7)):
        pairs=[]
        for row in (r for r in data if r['phase']==phase):
            paths=[f'{TIMING}/{phase}_{row["pair"]}_{order}.json' for order in (40,0)]
            late,early=(read(root/p) for p in paths)
            offsets=lambda run:{v:run['passage_metrics'][v]['abs_lateral_at_plane_m'] for v in VEHICLES}
            changes=outcome_deltas(offsets(late),offsets(early),'offset')
            pairs.append(dict(qualified=row['matched'] and row['identical_command'],target_delta_cm=changes['Drone2'],
                default_cm=None,default_abs_offset_cm=row['late_offset_m']*100,
                peer_delta_cm={v:changes[v] for v in ('Drone1','Drone3')},
                dpu_us=None, rpc_infer_total_us=[sum(r['dpu_reported_us'] for r in run['requests']) for run in (late,early)],
                device_counts=[counts(r['requests']) for r in (late,early)],adoption_skew_ms=row['delay_observed_ms'],
                first_ps_sample={key:late['requests'][k][key] for key in ('position','velocity','ready_ns','sample_server_ns')},
                failure=[None,None], paths=paths))
        yield dict(source='matched_command',state=phase, action='earlier',scope='同一结果早发约 40 ms，发布和派发相同',
                   metric='虚拟截面横向余量变化',noise_cm=None,cost_scope='仅有推理包装时间',pairs=pairs)
    yield dict(source='gap',state='相同模型和发布，两机同时就绪',action='order',
               scope='单独互换设备开始顺序',metric='机体穿门净空',noise_cm=None,cost_scope='未知',pairs=[])


def fleet(root):
    for tag in ('001','002'):
        folder=f'central_burst_20261202_{tag}/formal'
        pairs=[]
        runs,matches=analyze(root/folder)
        matched={r['key'] for r in matches if r['arm']=='local' and r['matched']}
        for case,arms in runs.items():
            paths=[f'{folder}/{case}_{arm}/result.json' for arm in ('static','local')]
            base,new=(read(root/p) if (root/p).exists() else None for p in paths)
            target=arms['local'].get('target')
            if target is None or target<0 or not new or not base:
                pairs.append(dict(case=case,qualified=False,target_delta_cm=None,dpu_us=None,peer_delta_cm=None,
                                  paths=paths,failure=[arms['static']['issues'],arms['local']['issues']]))
                continue
            target=VEHICLES[target]
            margins=lambda run:{v:run['flight'][v]['gate_body_margin_m'] for v in VEHICLES}
            changes=outcome_deltas(margins(base),margins(new),'margin')
            pairs.append(dict(case=case,target=target,qualified=case in matched,target_delta_cm=changes[target],
                peer_delta_cm={v:changes[v] for v in VEHICLES if v!=target},
                dpu_us=[arms[arm]['dpu_us'] for arm in ('static','local')],
                device_counts=[counts(r['requests']) for r in (base,new)],
                default_cm=None if margins(base)[target] is None else 100*margins(base)[target],
                failure=[arms['static']['issues'],arms['local']['issues']], paths=paths))
        yield dict(source=tag,state='两机出弯、第三机直段',action='fleet_short',
                   scope='局部短周期表对调优静态表；目标期相同行让位及初态等因素混合',
                   metric='机体穿门净空',noise_cm=None, cost_scope='DPU API',pairs=pairs)


def order_probe(folder):
    pairs=[]
    for i in range(1,4):
        folders=[folder/f'order_{i:02}_{arm}' for arm in ('keep','swap')]
        paths=[str(p/'result.json') for p in folders]
        if not all((p/'result.json').exists() for p in folders):
            pairs.append(dict(paths=paths,qualified=False,target_delta_cm=None,default_cm=None,dpu_us=None,
                              peer_delta_cm=None,failure=['board_result_missing']))
            continue
        results=[read(p/'result.json') for p in folders]
        scores=[summarize(p) for p in folders]
        jobs=[sorted((r for r in data['requests'] if r['release_ms']==17310),key=lambda r:r['vehicle'])
              for data in results]
        matched=all(r['qualified'] for r in scores) and all(
            data['order_probe']['both_ready'] and len(rows)==2 and
            all(r.get('status')=='adopted' for r in rows) and
            sorted(rows,key=lambda r:r['dpu_start_ns'])[0]['vehicle']==('Drone1','Drone3')[index]
            for index,(data,rows) in enumerate(zip(results,jobs)))
        offsets=[[dist(a[key],b[key]) for key in ('position','velocity')]
                 for a,b in zip(*jobs)] if all(len(rows)==2 and all('position' in r for r in rows) for rows in jobs) else []
        matched=matched and bool(offsets) and all(p<=.035 and v<=.18 for p,v in offsets)
        margins=[{v:s['aircraft'][v]['margin_by_gate_m'][gate]
                  for v,gate in zip(VEHICLES,(4,3,3))} for s in scores]
        changes=outcome_deltas(*margins,'margin')
        skew=[[(b['adoption_upper_ns']-a['adoption_upper_ns'])/1e6,
               (b['dpu_start_ns']-a['dpu_start_ns'])/1e6] for a,b in zip(*jobs)] if matched else None
        pairs.append(dict(qualified=matched,paths=paths,target_delta_cm=changes['Drone3'],
            default_cm=None if margins[0]['Drone3'] is None else 100*margins[0]['Drone3'],
            peer_delta_cm={v:changes[v] for v in ('Drone1','Drone2')},paired_state_dist=offsets,
            sample_commands=jobs,order_events=[d['order_probe'] for d in results],adoption_and_start_delta_ms=skew,
            dpu_us=[s['dpu_us'] for s in scores],failure=[s['status'] for s in scores]))
    return dict(source='real_ready_order',state='17.310 秒两机同时就绪',action='order',
                scope='Drone3 先运行对 Drone1 先运行，周期和模型固定',
                metric='相同下一道门的包络净空',noise_cm=1.30,cost_scope='DPU API',pairs=pairs)


def recap(cell):
    good=[p for p in cell['pairs'] if p['qualified']]
    gain=[p['target_delta_cm'] for p in good]
    dpu=[p['dpu_us'][1]-p['dpu_us'][0] for p in good if p['dpu_us'] is not None]
    default=[p['default_cm'] for p in good if p['default_cm'] is not None]
    peer={v:[p['peer_delta_cm'][v] for p in good if p['peer_delta_cm'] and p['peer_delta_cm'].get(v) is not None]
          for v in VEHICLES}
    u=max((abs(g-median(gain)) for g in gain),default=None)
    admitted=(len(gain)>=3 and min(gain)>0 and cell['noise_cm'] is not None and median(gain)>cell['noise_cm'])
    return dict(**cell, usable=len(gain), attempted=len(cell['pairs']), observed_gain_cm=gain,
                default_cm=median(default) if default else None,
                delta_dpu_us=dpu, peer_delta_cm=peer, error_allowance_cm=u, short_screen_pass=admitted)


def plot(rows,path):
    import matplotlib.pyplot as plt

    examples=[next(x for x in rows if x['source']==src and x['state']==state and x['action']==arm)
              for src,state,arm in [('formal_validated','exit_nominal','period'),
                                   ('formal_validated','exit_nominal','model'),
                                   ('matched_command','approach','earlier'),
                                   ('gap','相同模型和发布，两机同时就绪','order')]]
    names=['出弯 · 多一次更新','出弯 · 整场换模型','较早阶段 · 同一命令早发','两机就绪 · 只换先后']
    actual=next((row for row in rows if row['source']=='real_ready_order'),None)
    if actual:
        examples[-1]=actual
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    fig,(left,right)=plt.subplots(1,2,figsize=(10,4.2),sharey=True,layout='constrained')
    for i,row in enumerate(examples):
        left.scatter(row['observed_gain_cm'],[i]*row['usable'],color='#006BA6')
        for j,deltas in enumerate(row['peer_delta_cm'].values()):
            if deltas:
                left.scatter(deltas,[i+.13+.10*j]*len(deltas),color='#B34E00',marker='x')
        if not any(row['peer_delta_cm'].values()):
            left.text(.97,i+.19,'同伴未知',transform=left.get_yaxis_transform(),ha='right',fontsize=8)
        if row['delta_dpu_us']:
            right.scatter([t/1000 for t in row['delta_dpu_us']],[i]*row['usable'],color='#006BA6')
        else:
            right.text(.5,i,'设备时间未知',transform=right.get_yaxis_transform(),ha='center')
    left.set(yticks=range(4),yticklabels=names,ylim=(3.55,-.45),xlabel='动作后的净空或截面余量变化（cm）')
    left.scatter([],[],color='#006BA6',label='目标机')
    left.scatter([],[],color='#B34E00',marker='x',label='同伴')
    fig.legend(*left.get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
    right.set_xlabel('整场 DPU 接口运行时间变化（ms）')
    for ax in (left,right):
        ax.axvline(0,c='.5',lw=.8)
        ax.grid(axis='x',alpha=.24)
    fig.suptitle('配对动作证据 · 早发试验使用虚拟截面，其余使用实体门框')
    fig.savefig(path,dpi=200)
    plt.close(fig)


def plot_order(probe,path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    pair=next((p for p in probe['pairs'] if p['qualified']),None)
    if pair is None:
        return
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(10,4.9),layout='constrained')
    colors={'Drone1':'#006BA6','Drone3':'#B34E00'}
    for ax,label,rows,decision in zip(axes,('Drone1 先','Drone3 先'),pair['sample_commands'],pair['order_events']):
        release=rows[0]['release_ns']
        for y,r in enumerate(rows):
            def relative(key):
                return (r[key]-release)/1e6
            color=colors[r['vehicle']]
            ax.hlines(y,relative('ready_ns'),relative('adoption_upper_ns'),colors=color,alpha=.28)
            ax.hlines(y,relative('dpu_start_ns'),relative('dpu_done_ns'),colors=color,lw=7)
            for key,mark in [('ready_ns','o'),('dpu_start_ns','|'),('command_send_ns','^'),('adoption_upper_ns','D')]:
                ax.scatter(relative(key),y,c=color,marker=mark,s=35,zorder=3)
            ax.axvline(relative('cutoff_ns'),c=color,ls=':',lw=.8)
        ax.axvline((decision['decided_ns']-release)/1e6,c='#333333',ls='--')
        ax.set(title=label,yticks=[0,1],yticklabels=[r['vehicle'] for r in rows],ylim=(-.55,1.55))
    axes[-1].set_xlabel('相对共同发布时刻（ms）')
    legend=[Line2D([0],[0],color='#444444',ls='',marker=m,label=label) for m,label in
            [('o','状态就绪'),('|','DPU 开始'),('^','命令发送'),('D','飞控采用上界')]]
    fig.legend(handles=legend,ncol=4,loc='outside lower center',frameon=False)
    fig.suptitle('换序配对 · 竖虚线标出两份状态均就绪后的派发决定')
    fig.savefig(path,dpi=200)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--order-probe',type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True)
    data=[recap(r) for r in (*single(args.results),*timing(args.results),*fleet(args.results))]
    if args.order_probe:
        data.append(recap(order_probe(args.order_probe)))
        plot_order(data[-1],args.output/'order_trace.png')
    write_json(args.output/'actions.json',data)
    fields=('source','state','action','scope','metric','usable','attempted','default_cm','observed_gain_cm',
            'error_allowance_cm','noise_cm','delta_dpu_us','peer_delta_cm','cost_scope','short_screen_pass')
    with (args.output/'actions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fields,extrasaction='ignore')
        out.writeheader()
        out.writerows(data)
    plot(data,args.output/'actions.png')


if __name__=='__main__':
    main()
