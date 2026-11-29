"""Extract and plot the physical trajectories and device-side measurements."""

from collections import defaultdict
from math import sin
from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


INK, MUTED, GRID = '#15263D', '#4F647C', '#DFE8EF'
BLUE, TEAL, RUST = '#1C5B97', '#087467', '#A24425'
SHORT, LONG = '#A9BED1', '#5D6E8A'
LEVELS = ('low', 'medium', 'high')
PLOT_POLICIES = {'complete_boundary': ('Task boundary', RUST, '--'),
                 'edf_latest': ('EDF + reservation', BLUE, ':'),
                 'complete_latest': ('Sequence + reservation', TEAL, '-')}


def extract(root, summary_path):
    sources = []

    def load(path):
        sources.append(path)
        return json.loads((root/path).read_text(encoding='utf-8-sig'))

    study = summary_path.parent
    design = load(study/'design.json')
    groups = load(study/'groups.json')
    paired = [g for g in groups if all(arm['comparable'] for arm in g['arms'].values())]
    trajectories = {'gate_x': 9.45, 'body_limit_cm': 77.5, 'half_depth_m': .60, 'range_m': [-2.03,.18],
                    'case': 'medium_1', 'aircraft': {}, 'paired_margins': []}
    gate_x = trajectories['gate_x']
    for number, amplitude in enumerate((.57,-.57,.535),1):
        name = f'Drone{number}'
        gate_y = amplitude*sin(.6*gate_x)
        outward = 1 if gate_y >= 0 else -1
        x0,x1 = (gate_x + x for x in trajectories['range_m'])
        arms = {}
        for key in ('edf_latest','complete_latest'):
            folder = study/f'medium_1_{key}'
            raw = load(folder/f'{name}.json')
            file = load(folder/'report.json')
            # Select a contiguous time segment, retaining the order and all recorded points.
            first = next(i for i,row in enumerate(raw) if row[1]>=x0)
            end = next((i for i in range(first,len(raw)) if raw[i][1]>x1),len(raw))
            points = [[round(row[1]-gate_x,6), round(100*outward*(row[2]-gate_y),4), int(row[4]==3)]
                      for row in raw[first:end]]
            arms[key] = dict(points=points, contact=bool(file[name]['contact']))
        trajectories['aircraft']['ABC'[number-1]] = arms
    for case in paired:
        paths = [study/f"{case['load']}_{case['rep']}_{arm}"/'deadline_report.json'
                 for arm in ('edf_latest','complete_latest')]
        edf, sequence = (load(path)['by_gate_m'] for path in paths)
        for v in edf:
            old,new = edf[v]['gate3'],sequence[v]['gate3']
            trajectories['paired_margins'].append(dict(load=case['load'], rep=case['rep'], aircraft='ABC'[int(v[-1])-1],
                edf_mm=None if old is None else old*1000, sequence_mm=None if new is None else new*1000))

    waits = {level:{key:[] for key in PLOT_POLICIES} for level in LEVELS}
    timeline = {'horizon_ms':design['horizon_us']/1000,'profiles':{},'case':'high_1'}
    for case in paired:
        level, rep = case['load'],case['rep']
        tape = next(r['jobs'] for r in design['cases'] if r['load']==level and r['rep']==rep)
        for key in PLOT_POLICIES:
            report = load(study/f'{level}_{rep}_{key}'/'native_ps.json')
            queue = sorted(report['background_queue'],key=lambda j:j['id'])
            assert len(queue)==len(tape)
            origin = queue[0]['release_us']-tape[0]['release_us']
            waits[level][key].extend(round((raw['timing'][0]-raw['release_us'])/1000,3) for raw in queue)
            if (level,rep)==('high',1) and key!='edf_latest':
                jobs = [dict(model=raw['model'], release=(raw['release_us']-origin)/1000,
                    dispatch=(raw['timing'][0]-origin)/1000,
                    start=(raw['timing'][2]-origin)/1000, end=(raw['timing'][3]-origin)/1000) for raw in queue]
                correction = [[(t-origin)/1000 for t in req['dpu_interval_us']]
                              for req in report['requests'] if 'dpu_interval_us' in req]
                timeline['profiles'][key] = dict(jobs=jobs,correction=correction)

    board = load(Path('onboard_device_booking_20261127_001/deadline_bench/board.json'))
    cohorts = defaultdict(dict)
    for row in board['trials']:
        k = row['model'],row['release_us']/1000,row['rep']
        foreground = row['foreground'][1]-row['origin_us']+board['post_budget_us']
        background = (row['background'][1]-row['origin_us'])/1000
        cohorts[k][row['arm']] = (foreground<=board['deadline_us'],background)
    board_data = {}
    for (model,release,_), arms in cohorts.items():
        key = str(model)
        phase = str(release)
        results = board_data.setdefault(key,{}).setdefault(phase,{'timely':defaultdict(int),'samples':0,'added':defaultdict(list)})
        results['samples'] += 1
        for policy,(on_time,bg) in arms.items():
            results['timely'][policy] += on_time
            results['added'][policy].append(round(bg-arms['boundary'][1],3))
    return dict(trajectory=trajectories,timeline=timeline,waits=waits,device_bench=board_data),list(dict.fromkeys(sources))


def trajectory(data):
    spec = data['trajectory']
    fig, axes = plt.subplots(2,2,figsize=(10.25,6.0))
    fig.subplots_adjust(left=.08,right=.98,bottom=.15,top=.93,wspace=.30,hspace=.50)
    limit = spec['body_limit_cm']
    shown_end = spec['range_m'][1]
    for panel,(name,arms) in zip(axes.flat,spec['aircraft'].items()):
        panel.set_title(f'{name}   Aircraft {name} approaches gate 3',loc='left',fontweight='bold')
        panel.axvspan(-spec['half_depth_m'], shown_end, color='#F6EDE7',lw=0)
        panel.axvline(0,color=MUTED,lw=.8)
        panel.hlines(limit,-spec['half_depth_m'],shown_end,color=RUST,linestyle=':',lw=1.15)
        for key,color,style in (('edf_latest',BLUE,'--'),('complete_latest',TEAL,'-')):
            x,y,adopted = np.array(arms[key]['points']).T
            panel.plot(x,y,color=color,ls=style,lw=1.7)
            hit = adopted==1
            panel.scatter(x[hit],y[hit],s=40,marker='o' if key=='edf_latest' else 'D',color=color,
                          edgecolors='white',linewidths=.64,zorder=5)
        panel.set(xlim=spec['range_m'],ylim=(18,84),ylabel='Outward offset (cm)',xlabel='Forward position relative to gate (m)')
        panel.grid(axis='y',color=GRID,lw=.6)
    ax = axes[1,1]
    ax.set_title('D   Paired change in gate clearance',loc='left',fontweight='bold')
    marks = {'low':'o','medium':'s','high':'^'}
    all_values = []
    for y,v in enumerate('ABC'):
        rows = [m for m in spec['paired_margins'] if m['aircraft']==v and m['edf_mm'] is not None and m['sequence_mm'] is not None]
        delta = [m['sequence_mm']-m['edf_mm'] for m in rows]
        all_values.extend(delta)
        for i,(row,x) in enumerate(zip(rows,delta)):
            ax.scatter(x,y+(.042*(i-(len(rows)-1)/2)),marker=marks[row['load']],color=MUTED,s=24,alpha=.79)
        if delta:
            ax.vlines(np.median(delta),y-.20,y+.20,color=TEAL,lw=2.4)
        ax.text(.99,y,f'n={len(rows)}',transform=ax.get_yaxis_transform(),va='center',ha='right',fontsize=8,color=MUTED)
    radius = max(2,max(map(abs,all_values))*1.22)
    ax.axvline(0,color=GRID,lw=1.35)
    ax.invert_yaxis()
    ax.set(yticks=range(3),yticklabels=['Aircraft A','Aircraft B','Aircraft C'],xlim=(-radius,radius),
           xlabel='Sequence minus EDF clearance (mm)')
    legend = [Line2D([0],[0],color=BLUE,ls='--',marker='o',label='EDF + reservation'),
              Line2D([0],[0],color=TEAL,marker='D',label='Sequence + reservation'),
              Line2D([0],[0],color=RUST,ls=':',label='Estimated body limit'),
              Line2D([0],[0],color=MUTED,marker='o',ls='None',label='Correction adopted'),
              Line2D([0],[0],color=TEAL,marker='|',ls='None',markersize=9,label='Paired median (D)')]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.008),ncol=3,frameon=False,fontsize=8.2)
    return fig


def workload(data):
    spec = data['timeline']
    fig,(ax,bx) = plt.subplots(2,1,figsize=(10.15,4.50),sharex=True,gridspec_kw={'height_ratios':[.9,1.25]})
    fig.subplots_adjust(left=.15,right=.97,bottom=.22,top=.89,hspace=.42)
    horizon = spec['horizon_ms']
    for panel in (ax,bx):
        panel.set_xlim(0,horizon)
        for t in (0,125,250):
            panel.axvspan(t+22,t+30,color='#E4F2F0',lw=0)
    ylabels = []
    for i,(key,label) in enumerate((('complete_latest','With reservation'),('complete_boundary','At task boundary'))):
        row = spec['profiles'][key]
        jobs = row['jobs']
        for model,color in ((11,SHORT),(6,LONG)):
            ax.broken_barh([(j['start'],j['end']-j['start']) for j in jobs if j['model']==model],(i-.23,.46),
                           facecolors=color,edgecolors='white',linewidth=.28)
        ax.broken_barh([(a,b-a) for a,b in row['correction']],(i-.23,.46),facecolors=TEAL)
        spans = [(j['start'],j['end']) for j in jobs] + [tuple(v) for v in row['correction']]
        utilization = sum(max(0,min(end,horizon)-max(start,0)) for start,end in spans)/horizon
        ylabels.append(f'{label}\n{utilization:.1%} DPU busy')
        change = defaultdict(int)
        for job in jobs:
            change[job['release']] += 1
            change[job['dispatch']] -= 1
        t = sorted(k for k in change if 0<=k<=horizon)
        next_q = np.cumsum([change[k] for k in t]).tolist()
        bx.step([0,*t,horizon],[0,*next_q,next_q[-1]],where='post',color=(TEAL,RUST)[i],
                ls=('-','--')[i],lw=1.45,label=label)
    ax.set_title('A   DPU execution during the same overloaded arrival trace',loc='left',fontweight='bold')
    ax.set(yticks=[0,1],yticklabels=ylabels,ylim=(-.45,1.45))
    bx.set_title('B   Waiting background jobs',loc='left',fontweight='bold')
    bx.set(xlabel='Time from trial start (ms)',ylabel='Waiting jobs',ylim=(0,None))
    bx.grid(axis='y',color=GRID,lw=.6)
    bx.legend(frameon=False,loc='upper left',fontsize=8,ncol=2)
    fig.legend(handles=[Patch(facecolor=SHORT,label='Short background DNN'),Patch(facecolor=LONG,label='Long background DNN'),
        Patch(facecolor=TEAL,label='Correction DNN'),Patch(facecolor='#E4F2F0',label='Correction window')],
        loc='lower center',bbox_to_anchor=(.5,.022),ncol=4,frameon=False,fontsize=8.3)
    return fig


def microbench(data):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.25,3.65))
    fig.subplots_adjust(left=.075,right=.98,bottom=.25,top=.86,wspace=.27)
    phases = data['device_bench']['6']
    keys = sorted(phases,key=float)
    t = list(map(float,keys))
    for policy,label,color,style,mark in (('boundary','Task boundary',MUTED,':','x'),
            ('protected','Reserve from input ready',BLUE,'--','o'),('latest','Reserve by latest start',TEAL,'-','D')):
        scores = [phases[k]['timely'][policy]/phases[k]['samples']*100 for k in keys]
        ax.plot(t,scores,color=color,ls=style,marker=mark,markersize=4.3,markerfacecolor='white',label=label,lw=1.45)
        if policy!='boundary':
            extra = np.array([np.percentile(phases[k]['added'][policy],[25,50,75]) for k in keys])
            bx.plot(t,extra[:,1],color=color,ls=style,marker=mark,markersize=4.3,markerfacecolor='white',lw=1.45)
            bx.fill_between(t,extra[:,0],extra[:,2],color=color,alpha=.15,lw=0)
    ax.set_title('A   Correction deadline proxy',loc='left',fontweight='bold')
    bx.set_title('B   Delay added to background work',loc='left',fontweight='bold')
    ax.set(ylabel='On time (%)',ylim=(-4,105))
    bx.set(ylabel='Paired completion delay (ms)')
    bx.axhline(0,color=GRID,lw=.9)
    for panel in (ax,bx):
        panel.set(xlabel='Long background release (ms)',xlim=(3,25),xticks=t)
        panel.grid(axis='y',color=GRID,lw=.6)
    handles,labels = ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.01),ncol=3,frameon=False,fontsize=8.1,
               title='Zynq device-only benchmark · 20 paired trials per release phase',title_fontsize=8.2)
    return fig


def queue_tails(data):
    fig,axes = plt.subplots(1,3,figsize=(10.4,3.65),sharey=True)
    fig.subplots_adjust(left=.08,right=.98,bottom=.24,top=.85,wspace=.20)
    for letter,level,ax in zip('ABC',LEVELS,axes):
        waiting = data['waits'][level]
        if not any(waiting.values()):
            ax.text(.5,.5,'No paired data',transform=ax.transAxes,ha='center',color=MUTED)
            continue
        n = len(waiting['complete_latest'])
        upper = max(max(v) for v in waiting.values())*1.08
        for key,(label,color,style) in PLOT_POLICIES.items():
            sorted_values = sorted(waiting[key])
            cdf = 100*np.arange(1,len(sorted_values)+1)/len(sorted_values)
            ax.step([0,*sorted_values,upper],[0,*cdf,100],where='post',ls=style,color=color,label=label,
                    lw=.90 if key=='edf_latest' else 1.6,zorder=4 if key=='edf_latest' else 3)
        ax.axhline(95,color=GRID,lw=1)
        ax.set(xlim=(0,upper),ylim=(0,103),xlabel='Queue wait (ms)')
        ax.set_title(f'{letter}   {level.title()} load (n={n})',loc='left',fontweight='bold')
    axes[0].set_ylabel('Jobs dispatched by this time (%)')
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.014),ncol=3,frameon=False,fontsize=8.2)
    return fig
