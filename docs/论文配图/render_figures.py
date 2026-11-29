"""Render Route B manuscript figures from the archived flight records."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import extended_figures


INK, MUTED, EDGE = '#15263D', '#4F647C', '#CAD6E1'
BLUE, TEAL, RUST = '#1C5B97', '#087467', '#A24425'
GRAY, LIGHT = '#67798E', '#E8EFF4'
VEHICLES = {'Drone1': 'A', 'Drone2': 'B', 'Drone3': 'C'}


def read(root, path):
    return json.loads((root/path).read_text(encoding='utf-8-sig'))


def save(fig, out, name):
    for extension in ('svg', 'pdf', 'png'):
        path = out/f'{name}.{extension}'
        metadata = {'Date': None} if extension == 'svg' else {'CreationDate': None} if extension == 'pdf' else None
        fig.savefig(path, dpi=300, facecolor='white', metadata=metadata)
        if extension == 'svg':
            lines = path.read_text(encoding='utf-8').splitlines()
            path.write_text('\n'.join(line.rstrip() for line in lines)+'\n', encoding='utf-8')
    plt.close(fig)


def block(ax, x, y, w, h, title, detail='', color=BLUE, fill='white'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08,rounding_size=.16',
                               edgecolor=color,facecolor=fill,linewidth=1.05))
    ax.text(x+w/2,y+h*(.67 if detail else .50),title,ha='center',va='center',weight='bold',color=color)
    if detail:
        ax.text(x+w/2,y+h*.26,detail,ha='center',va='center',fontsize=8,color=INK,linespacing=1.2)


def arrow(ax, a, b, color=GRAY):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,lw=1.15,color=color))


def frame(ax, xlim, ylim):
    ax.set(xlim=xlim,ylim=ylim)
    ax.axis('off')


def architecture():
    fig, ax = plt.subplots(figsize=(10.5,5.0),layout='constrained')
    frame(ax,(0,16),(0,7.4))
    for y,h,fill,title in ((4.55,2.60,'#EDF6F3','AirSim  /  Windows CPU'),
                           (1.15,2.68,'#EDF3F9','Zynq  /  PS scheduling and shared PL accelerator')):
        ax.add_patch(FancyBboxPatch((.18,y),15.55,h,boxstyle='round,pad=.08,rounding_size=.22',
                                   edgecolor=EDGE,facecolor=fill,lw=.8))
        ax.text(.55,y+h-.20,title,va='top',weight='bold',fontsize=10.5,color=INK)
    xs = (1.,4.45,7.90,11.35)
    upper = (('State estimate','Position and velocity'),('Onboard tracking','Feedforward + P · 20 ms nominal'),
             ('Command arbitration','Fresh DPU or local target'),('SimpleFlight','Firmware and simulated motion'))
    lower = (('Detect demand','Phase and outward speed'),('Schedule a sequence','Choose the next aircraft'),
             ('Reserve DPU time','Check background deadlines'),('Shared DPU','DNN inference on the PL'))
    for y, nodes, color in ((5.20,upper,TEAL),(1.78,lower,BLUE)):
        for i,(title,detail) in enumerate(nodes):
            block(ax,xs[i],y,2.88,1.16,title,detail,color)
            if i < 3:
                arrow(ax,(xs[i]+2.95,y+.58),(xs[i+1]-.12,y+.58),color)
    ax.text(2.53,4.20,'PS samples aircraft state',va='center',fontsize=8.5,color=BLUE)
    arrow(ax,(2.43,5.10),(2.43,2.98),BLUE)
    ax.plot([12.79,12.79,9.34],[3.03,4.32,4.32],color=BLUE,lw=1.12)
    arrow(ax,(9.34,4.32),(9.34,5.07),BLUE)
    ax.text(11.09,4.44,'PS formats and sends correction by RPC',ha='center',va='bottom',fontsize=8.4,color=BLUE)
    block(ax,8.07,.11,2.54,.49,'Background releases',color=RUST)
    arrow(ax,(9.34,.74),(9.34,1.67),RUST)
    ax.text(.58,4.83,'Repeated per aircraft',color=TEAL,fontsize=8.5)
    ax.text(.58,1.43,'Logical partition used in the closed-loop experiments',color=MUTED,fontsize=8.5)
    return fig


def demand(data):
    fig, (ax,bx) = plt.subplots(1,2,figsize=(10.3,3.75),layout='constrained')
    fig.set_constrained_layout_pads(wspace=.08)
    ax.set_title('A   Correction value changes with flight phase',loc='left',weight='bold')
    for i, (name,color,mark) in enumerate((('A',BLUE,'o'),('B',TEAL,'s'))):
        for x,phase in enumerate(('early','near')):
            values = data['pulse'][phase][name]
            offset = (-.11,.11)[i]
            ax.scatter([x+offset+q for q in (-.035,0,.035)], values, color=color,marker=mark,s=24,alpha=.58,
                       label=f'Aircraft {name}' if x==0 else None)
            ax.hlines(median(values),x+offset-.073,x+offset+.073,color,lw=2.5)
    ax.set(xlim=(-.4,1.4),ylim=(0,9.6),xticks=[0,1],xticklabels=['Earlier','Near the gate'],
           ylabel='Paired clearance gain (mm)')
    ax.legend(frameon=False,loc='upper right',fontsize=8)
    bx.set_title('B   A second command can change the outcome',loc='left',weight='bold')
    bx.axhline(0,color=GRAY,lw=.85)
    for x,(key,label) in enumerate((('none','None'),('early','Early only'),('late','Late only'),('both','Both'))):
        entry = data['dose'][key]
        values = entry['margin']
        color = TEAL if entry['passes'] else RUST
        bx.scatter([x+q for q in (-.075,-.025,.025,.075)],values,color=color,marker='s' if entry['passes'] else 'o',s=24,alpha=.55)
        bx.hlines(median(values),x-.21,x+.21,color,lw=2.8)
        bx.text(x,6.55,f"{entry['passes']}/{len(values)}",ha='center',color=color,weight='bold')
    bx.set(xlim=(-.55,3.55),ylim=(-11.7,9.2),xticks=range(4),xticklabels=['None','Early only','Late only','Both'],
           ylabel='Estimated clearance at gate 3 (mm)')
    bx.text(1.5,8,'Contact-free passes / trials',ha='center',color=MUTED,fontsize=8.7)
    return fig


def sequences(data):
    fig, ax = plt.subplots(figsize=(10.1,4.45),layout='constrained')
    frame(ax,(0,14.5),(0,6.6))
    colors = {'A':BLUE,'B':RUST,'C':TEAL}
    ax.text(6.23,6.30,'DPU opportunities',ha='center',color=MUTED,weight='bold')
    for x,t in zip((4.35,6.20,8.05),(0,125,250)):
        ax.text(x,5.89,f'{t} ms',ha='center',fontsize=9,color=MUTED)
    ax.text(10.45,6.04,'Gate outcome',ha='center',color=MUTED,weight='bold')
    for x,v in zip((9.68,10.44,11.19),('A','B','C')):
        ax.text(x,5.71,v,ha='center',weight='bold',color=colors[v])
    ax.text(13.15,6.04,'Aircraft passed',ha='center',color=MUTED,weight='bold')
    rows = [(4.8,'EDF with reservation',data['sequence']['soft_last']['edf_latest']),
            (3.75,'Sequence with reservation',data['sequence']['soft_last']['complete_latest']),
            (1.95,'Fixed table with reservation',data['sequence']['relaxed_a']['static_latest']),
            (.91,'Online with reservation',data['sequence']['relaxed_a']['complete_latest'])]
    ax.text(.32,5.55,'A and B each need two corrections',color=INK,weight='bold')
    ax.text(.32,2.69,'A can fly on its onboard controller',color=INK,weight='bold')
    for y,label,row in rows:
        ax.hlines(y-.49,.28,14.05,color=EDGE,lw=.65)
        ax.text(.36,y,label,va='center',fontsize=9,color=INK)
        ax.plot([4.35,8.05],[y,y],color=EDGE,lw=1.9)
        for x,v in zip((4.35,6.20,8.05),row['adopted']):
            ax.scatter(x,y,color=colors[v],s=490,zorder=3)
            ax.text(x,y,v,ha='center',va='center',color='white',weight='bold')
        for x,v in zip((9.68,10.44,11.19),('A','B','C')):
            passed = row['passed'][v]
            ax.scatter(x,y,marker='o' if passed else 'x',s=58,linewidths=1.7,color=TEAL if passed else RUST)
        ax.text(13.15,y,str(sum(row['passed'].values()))+' / 3',ha='center',va='center',weight='bold',color=INK)
    ax.text(.36,.07,'Observed closed-loop sequences  ·  circle: passed  ·  cross: contact',color=MUTED,fontsize=8.5)
    return fig


def device(data):
    fig, ax = plt.subplots(figsize=(10.3,3.65),layout='constrained')
    ax.set_title('The accelerator becomes free before the command reaches the aircraft',loc='left',weight='bold')
    for x,label,color,top in ((20,'Background arrives',RUST,2.86),(25.5,'Latest correction start',BLUE,2.54),
                              (37,'Background deadline',RUST,2.86)):
        ax.axvline(x,ymax=.79,color=color,ls='--',lw=1.05)
        ax.text(x,top,label,ha='center',va='center',color=color,fontsize=8.2)
    for y,key in ((1.82,'full'),(.71,'device')):
        trace = data['device'][key]
        start,end = trace['background']
        ax.barh(y,end-start,left=start,height=.36,color=RUST,label='Background DNN' if key=='full' else None)
        ax.text(end+.24,y,f'{end:.2f} ms',va='center',color=RUST,fontsize=8.8)
        if trace['foreground']:
            a,b = trace['foreground']
            ax.barh(y,b-a,left=a,height=.36,color=BLUE,label='Correction DNN')
            ax.text((a+b)/2,y-.42,f'Free at {b:.2f} ms',ha='center',color=BLUE,fontsize=8.3)
        else:
            ax.text(20,y-.39,'Correction missed',ha='left',color=MUTED,fontsize=8.5)
    ax.set(xlim=(17,41),ylim=(.13,3.2),yticks=[1.82,.71],yticklabels=['Budget until command delivery','Budget until DPU release'],
           xlabel='Time from window start (ms)')
    ax.legend(loc='upper right',bbox_to_anchor=(1.01,-.05),frameon=False,ncol=2,fontsize=8.4)
    return fig


def load_result(data):
    fig, (ax,bx) = plt.subplots(1,2,figsize=(10.0,3.65))
    fig.subplots_adjust(left=.085,right=.985,bottom=.29,top=.89,wspace=.25)
    items = [('edf_boundary','EDF',GRAY,'x'),('edf_latest','EDF + reservation',BLUE,'o'),
             ('complete_boundary','Sequence',RUST,'s'),('complete_latest','Sequence + reservation',TEAL,'D'),
             ('static_latest','Fixed table + reservation','#6F5382','^')]
    levels = ('low','medium','high')
    offsets = (-.23,-.115,0,.115,.23)
    for offset,(key,label,color,mark) in zip(offsets,items):
        for x,level in enumerate(levels):
            group = data['queue'][level]
            n = group['paired']
            if n == 0:
                continue
            score = group['arms'][key]
            ax.scatter(x+offset,score['passed']/(n*3)*100,s=40,marker=mark,color=color,
                       label=label if x==next(i for i,l in enumerate(levels) if data['queue'][l]['paired']) else None)
            bx.scatter(x+offset,score['late']/score['background_jobs']*100,s=40,marker=mark,color=color,
                       clip_on=False)
    labels = [f'{level.title()}\n(n={data["queue"][level]["paired"]})' for level in levels]
    late_max = max((row['late']/row['background_jobs'] for c in data['queue'].values() if c['paired']
                    for row in c['arms'].values()),default=0)*100
    for panel,y,title,top in ((ax,'Aircraft passed (%)','A   Gate completion',104),
                              (bx,'Late background jobs (%)','B   Deadline misses',max(5, min(105, late_max*1.2)))):
        panel.set_title(title,loc='left',weight='bold')
        panel.set(xlim=(-.43,2.43),xticks=range(3),xticklabels=labels,ylim=(0,top),ylabel=y)
        panel.set_axisbelow(True)
        panel.grid(axis='y',color=LIGHT,lw=.65)
        for x,level in enumerate(levels):
            if data['queue'][level]['paired'] == 0:
                panel.text(x,top*.5,'No paired data',ha='center',va='center',rotation=90,color=MUTED,fontsize=8.8)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles,names,frameon=False,fontsize=8.2,loc='lower center',bbox_to_anchor=(.5,.012),ncol=3,
               title='Background load  ·  n = paired blocks',title_fontsize=8.1)
    return fig


def source_data(root, queue):
    pulse = Path('onboard_single_pulse_20261126_001/boundary/paired.json')
    dose = Path('onboard_critical_timing_20261126_001/study/rounds.json')
    groups = Path('onboard_live_arrivals_20261128_001/study/groups.json')
    guard = Path('onboard_live_arrivals_20261128_001')
    source = [pulse, dose, groups]
    triplets = read(root,pulse)['triplets']
    dose_rounds = read(root,dose).values()
    data = dict(pulse={phase:{lab:[v['margin_delta_m'][0]*1000 for v in triplets
                if v['valid'] and v['case']==f'mild_{phase}' and v['vehicle']==aircraft]
                for aircraft,lab in VEHICLES.items() if lab!='C'} for phase in ('early','near')},dose={},sequence={},device={})
    for key in ('none','early','late','both'):
        arms = [g[key] for g in dose_rounds if g[key]['comparable']]
        data['dose'][key] = dict(margin=[a['gate3_m']['Drone2']*1000 for a in arms],
                                passes=sum(a['pass_gates'] for a in arms))
    for g in read(root,groups):
        if g['rep'] != 1 or g['profile'] not in ('soft_last','relaxed_a'):
            continue
        data['sequence'][g['profile']] = {key:dict(adopted=[VEHICLES[arm['adopted'][str(i)]] for i in range(3)],
                passed={VEHICLES[v]:passed for v,passed in arm['passes'].items()})
                for key,arm in g['arms'].items() if key in ('edf_latest','complete_latest','static_latest')}
    for key in ('full','device'):
        path = guard/f'{key}_r1/r1_middle_deadline_complete_latest/native_ps.json'
        source.append(path)
        n = read(root,path)
        win = n['windows'][2]['device_booking']
        anchor = win['ready_target_us']-22_000
        row = next(r for r in n['requests'] if r['window']==2)
        data['device'][key] = dict(background=[(t-anchor)/1000 for t in win['background'][2:]],
                                   foreground=[(t-anchor)/1000 for t in row.get('dpu_interval_us',[])])
    if queue:
        source.append(queue)
        data['queue'] = read(root,queue)
        data['extended'], extended_sources = extended_figures.extract(root,queue)
        source.extend(extended_sources)
    data['sources_under_results'] = [s.as_posix() for s in source]
    data['source_sha256'] = {s.as_posix():hashlib.sha256((root/s).read_bytes()).hexdigest() for s in source}
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path)
    parser.add_argument('--queue',type=Path)
    parser.add_argument('--data',type=Path,help='Plot from an already extracted source-data JSON')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if (args.results is None)==(args.data is None):
        parser.error('Pass either --results or --data')
    data = source_data(args.results,args.queue) if args.results else read(args.data.parent,args.data.name)
    args.output.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':9.4,'axes.spines.top':False,
        'axes.spines.right':False,'axes.labelcolor':INK,'axes.titlecolor':INK,'text.color':INK,
        'xtick.color':INK,'ytick.color':INK,'svg.fonttype':'none','svg.hashsalt':'route-b','pdf.fonttype':42}):
        save(architecture(),args.output,'01_framework')
        save(demand(data),args.output,'02_phase_and_followup')
        save(sequences(data),args.output,'03_sequence_scheduling')
        save(device(data),args.output,'04_device_handoff')
        if 'queue' in data:
            save(load_result(data),args.output,'05_continuous_queue')
        if 'extended' in data:
            extra = data['extended']
            save(extended_figures.trajectory(extra),args.output,'06_trajectory_comparison')
            save(extended_figures.workload(extra),args.output,'07_dpu_workload_timeline')
            save(extended_figures.microbench(extra),args.output,'08_device_only_benchmark')
            save(extended_figures.queue_tails(extra),args.output,'09_queue_wait_distribution')
    (args.output/'figure_data.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
