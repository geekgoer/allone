"""Summarize first runs and draw the same-call Q7 comparison in Chinese."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .q7_update_study import n_calls
from .fullroute_plan import reference, write_json
from .q7_update_flight import evaluate, q7
from .q7_update_plan import slots
from .gate_duration_teacher import native_window, raw
from .run_fullroute import read


LABELS={'A':'固定 A','Bsave':'分段省算','Bequal':'分段等次','AN':'均匀同次'}
COLORS={'Bsave':'#268773','Bequal':'#82548b','AN':'#cb7836','A':'#4877a7'}


def summarize(out):
    frozen=read(out/'freeze.json')
    first={p.parent.name:read(p) for p in sorted((out/'flights').glob('*/report.json'))}
    stages=[p for p in sorted(out.glob('*_freeze.json')) if p.stem in {
        'preflight_freeze','fixed_freeze','fixed_extra_freeze','partition_and_equal_freeze',
        'partition_and_equal_whole_bend_freeze','holdout_freeze','midpoint_freeze'}]
    expected={s['id']:s for p in stages for s in read(p)}
    rows=[]; teacher=q7(); rechecked=0
    for name,run in first.items():
        s=run['spec']; assert name in expected and expected[name]==s
        if run['outcome']!='technical_failure':
            route_plan=frozen['routes'][s['route']][s['speed']]
            measured=evaluate(route_plan,run)
            assert all(measured[k]==run[k] for k in ('gates','outcome','finished','score_cm','worst_cm')),name
            planned=[(t,kind) for _,t,kind in slots(route_plan['horizon_ms'],s['table'])]
            done=[(c['planned_ms'],c['kind']) for c in run['commands']]
            assert (done==planned if run['finished'] else done==planned[:len(done)]),name
            if run['timing_valid']:
                receipt=run['receipt']; commands=run['commands']
                assert len(receipt)==len(commands),name
                assert all(a['accepted'] and a['id']==c['id'] and a['previous']==c['previous']
                           and a['adopted_ns']==c['adopted_wall_ns']
                           and a['received_ns']<=a['taken_ns']<=a['adopted_ns']<a['expires_ns']
                           for a,c in zip(receipt,commands)),name
                track={r['t_ms']:r for r in run['track']}
                window=native_window(route_plan['layout'])
                probes=[c for c in commands if c['kind']=='route']
                for c in [commands[0],probes[len(probes)//2],commands[-1]]:
                    t=c['sample_ms']; refs=window.window((track[t]['sim_ns']-run['epoch_ns'])/1e9,include_body_rates=False)
                    rebuilt=teacher.query(raw(track[t]),refs)[0]
                    np.testing.assert_allclose(rebuilt,c['output'],atol=1.e-6,rtol=0.,err_msg=name)
                    rechecked+=1
        cmds=run['commands']; actual=[r for r in cmds if 'adopted_ms' in r]; route=[r for r in cmds if r['kind']=='route']
        ms=[r['adopted_ms']-r['sample_ms'] for r in actual]
        comparison=('partial_bend' if name.startswith('dev_') and not name.startswith('dev_whole_bend_') else 'primary')
        rows.append(dict(id=name,route=s['route'],speed=s['speed'],initial=s['initial'],wind=s['wind'],label=s['label'],comparison=comparison,
                         planned=len(s['table']),published=sum(bool(c.get('submitted')) for c in route),adopted=n_calls(run),
                         complete=run['finished'],timely=run['timing_valid'],outcome=run['outcome'],
                         contacts=[z['object_name'] for z in run['contacts']],scored=run.get('score_cm'),
                         worst_cm=run.get('worst_cm'),clearance_cm=run.get('min_gate_cm'),gates=run.get('gates',[]),
                         route_cpu_us=sum(r['cpu_us'] for r in route),route_qp_us=sum(r['qp_us'] for r in route),
                         warm_adopted=sum(r['kind']=='warm' for r in actual),tail_adopted=sum(r['kind']=='tail' for r in actual),
                         max_adoption_ms=max(ms,default=None),adopted_within_deadline=sum(t<=55. for t in ms),error=run.get('error'),
                         report=str(out/'flights'/name/'report.json')))
    groups=defaultdict(list)
    for r in rows:
        if not r['id'].startswith('preflight'):
            groups[(r['comparison'],r['route'],r['speed'],r['label'])].append(r)
    by_group=[]
    for (comparison,route,speed,label),part in sorted(groups.items()):
        good=[r for r in part if r['complete'] and r['timely']]
        good_quality=[r for r in good if r['worst_cm'] is not None]
        by_group.append(dict(comparison=comparison,route=route,speed=speed,label=label,n=len(part),planned=part[0]['planned'],
                             finishes=sum(r['complete'] for r in part),timely=sum(r['timely'] for r in part),
                             contacts=sum(bool(r['contacts']) for r in part), outcomes=Counter(r['outcome'] for r in part),
                             complete_median_score_cm=median(r['worst_cm'] for r in good_quality) if good_quality else None,
                             complete_median_cpu_us=median(r['route_cpu_us'] for r in good) if good else None,
                             complete_median_qp_us=median(r['route_qp_us'] for r in good) if good else None,
                             complete_median_net_clearance_cm=median(r['clearance_cm'] for r in good) if good else None))
    summary=dict(first_runs=len(rows),recomputed_q7_commands=rechecked,teacher_signature=teacher.signature(),
                 missing=sorted(expected.keys()-first.keys()),outcomes=Counter(r['outcome'] for r in rows),
                 previous_interrupted=sorted(str(p) for p in (out/'interruptions').glob('*/context.txt')),
                 by_group=by_group,rows=rows)
    write_json(out/'analysis_summary.json',summary)
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10})
    route_plot(out,frozen)
    quality_plot(out,[r for r in rows if r['comparison']=='primary'])
    adoption_plot(out,frozen,first)
    return summary


def route_plot(out,frozen):
    fig,axs=plt.subplots(2,2,sharex='col',figsize=(11.2,5.4),layout='constrained')
    for k,name in enumerate(('dev','holdout')):
        r=frozen['routes'][name]['1.0']; base=r['original']; t=np.linspace(0,24,601)
        x,y,_=np.stack([reference(base,v) for v in t]).T
        v=np.stack([reference(base,a,1) for a in t]); a=np.stack([reference(base,b,2) for b in t])
        curvature=(v[:,0]*a[:,1]-v[:,1]*a[:,0])/np.linalg.norm(v[:,:2],axis=1)**3
        axs[0,k].plot(x,y,color='#356a93',lw=2.)
        axs[1,k].plot(x,curvature,color='#356a93',lw=1.8)
        for ax in axs[:,k]:
            for b,c in r['score_spans_m'][1:]:
                ax.axvspan(b,c,color='#8abfba',alpha=.18)
            for g in r['gates']:
                ax.axvline(g['center'][0],ls='--',color=('#a94e3d' if g['index']==3 else '#838a91'),lw=.9)
        axs[0,k].set(title=('开发路线（原 Drone2）' if k==0 else '留出路线（原 Drone1）'),ylim=(-.83,.83))
        axs[1,k].set(xlabel='前进位置（米）',ylim=(-.84,.84))
    axs[0,0].set_ylabel('横向参考位置（米）')
    axs[1,0].set_ylabel('曲率（每米）')
    fig.suptitle('路线预先冻结　阴影为两个评分弯段，深色虚线为窄门')
    fig.savefig(out/'00_开发与留出路线.png',dpi=180); plt.close(fig)


def quality_plot(out,rows):
    cases=[r for r in rows if not r['id'].startswith('preflight')]
    if not cases:
        return
    routes=sorted({r['route'] for r in cases}); speeds=sorted({r['speed'] for r in cases})
    max_score=max((r['worst_cm'] for r in cases if r['worst_cm'] is not None and r['complete'] and r['timely']),default=5.)
    fig,axs=plt.subplots(len(routes)*2,len(speeds),sharex='col',squeeze=False,figsize=(12,4.8*len(routes)),layout='constrained',
                         gridspec_kw={'height_ratios':[4,1]*len(routes)})
    for i,route in enumerate(routes):
        for j,speed in enumerate(speeds):
            top,bottom=axs[i*2,j],axs[i*2+1,j]
            group=[r for r in cases if r['route']==route and r['speed']==speed]
            labels=sorted({r['label'] for r in group}); height=max(len(labels),1)
            marks={'Bsave':'s','Bequal':'D','AN':'^','A':'o'}
            for k,tag in enumerate(labels):
                label=LABELS.get(tag,f'{tag[1:]} 毫秒固定')
                picks=[r for r in group if r['label']==tag]; ok=[r for r in picks if r['complete'] and r['timely'] and r['worst_cm'] is not None]
                color=COLORS.get(tag,'#4877a7'); marker=marks.get(tag,'o')
                top.scatter([r['adopted'] for r in ok],[r['worst_cm'] for r in ok],s=34,alpha=.56,color=color,marker=marker,label=f'{label}（{len(ok)}/{len(picks)}）')
                blocked=Counter((r['planned'],bool(r['contacts'])) for r in picks if r not in ok)
                for (calls,contact),n in blocked.items():
                    bottom.scatter(calls,k,s=40,color='#b94240' if contact else '#6b7280',marker='x' if contact else '1')
                    bottom.annotate(str(n),(calls,k),xytext=(-8,0),textcoords='offset points',ha='right',va='center',fontsize=7)
            top.set_title(f'{"开发" if route=="dev" else "留出"}路线 · {float(speed):g} 倍速')
            top.set_ylim(0.,1.12*max_score)
            if labels:
                top.legend(fontsize=7,loc='best')
            top.grid(alpha=.20); bottom.set(yticks=range(len(labels)),yticklabels=[LABELS.get(x,x) for x in labels], ylim=(-.5,height-.5))
            bottom.set_xlabel('航程内更新次数'); bottom.tick_params(axis='y',labelsize=6)
            if not j:
                top.set_ylabel('较差弯道的等效横偏（厘米）'); bottom.set_ylabel('失败方案')
    fig.suptitle('同增益单机对照　上方为按时无接触完赛（实际次数）　下方为失败或缺评分（计划次数）')
    fig.savefig(out/'01_更新次数与整弯评分.png',dpi=180); plt.close(fig)


def adoption_plot(out,frozen,first):
    choices=out/'fixed_choices.json'; table_path=out/'schedule_tables_whole_bend_freeze.json'
    if not choices.exists() or not table_path.exists():
        return
    chosen=read(choices)['chosen']; tables=read(table_path)
    fig,axs=plt.subplots(len(chosen),1,squeeze=False,figsize=(11,2.65*len(chosen)),layout='constrained')
    for (s,item),ax in zip(chosen.items(),axs[:,0]):
        r=frozen['routes']['dev'][s]; tag=f'F{item["period"]}'; names=['A','Bsave','Bequal','AN']
        for a,b in r['score_spans_m'][1:]:
            ax.axvspan(a,b,color='#8abfba',alpha=.22)
        for g in r['gates']:
            ax.axvline(g['center'][0],color='#7b8492',lw=1.,ls='--')
        for y,label in enumerate(names):
            reused=False
            source=next((v for k,v in first.items() if (k.startswith('dev_whole_bend_') if label!='A' else k.startswith(('fixed_','extra_')))
                         and v['spec']['route']=='dev'
                         and v['spec']['speed']==s and v['spec']['label']==(tag if label=='A' else label)
                         and v['spec']['initial']==1 and v['spec']['wind']==0),None)
            if source is None and label!='A' and tables[s][label]['times_ms']==tables[s]['A']['times_ms']:
                source=next((v for k,v in first.items() if not k.startswith('preflight') and v['spec']['route']=='dev'
                             and v['spec']['speed']==s and v['spec']['label']==tag and v['spec']['initial']==1 and v['spec']['wind']==0),None)
                reused=source is not None
            if source:
                track=source['track']
                t=[c['adopted_ms'] for c in source['commands'] if c['kind']=='route' and 'adopted_ms' in c]
                xs=np.interp(t,[r['t_ms'] for r in track],[r['position'][0] for r in track]) if track else []
                ax.eventplot(xs,lineoffsets=y,linelengths=.68,linewidths=.55,colors=COLORS[label])
                planned=len(source['spec']['table']); note='（同表）' if reused else ''
                actual=f'{len(xs)}/{planned} 碰杆' if source['contacts'] else f'{len(xs)}{note}'
                ax.text(38.7,y,actual,va='center',fontsize=8)
            else:
                ax.text(0.,y,'缺测',va='center',color='#808080')
        ax.set(yticks=range(4),yticklabels=[LABELS[x] for x in names],title=f'{float(s):g} 倍速 · 第一起点 · 无风',
               xlim=(-.4,42.2),ylim=(3.55,-.62),xlabel='飞控采用时的前进位置（米，轨迹插值）')
    fig.suptitle('已被飞控采用的命令　每条竖线是一条采用记录，阴影是评分弯段，虚线是门面')
    fig.savefig(out/'02_命令实际采用与路段.png',dpi=180); plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('out',type=Path)
    a=p.parse_args(); s=summarize(a.out); print(s['first_runs'],s['outcomes'])
