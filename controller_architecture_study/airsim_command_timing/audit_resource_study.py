"""Export the decoded measurements and their source hashes for independent review."""
from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def hashes(out, phases):
    raw={}
    for phase in phases:
        paths=[out/f'{phase}_freeze.json',out/f'{phase}_summary.json']
        paths.extend(p for folder in (out/phase).glob('*') if folder.is_dir() for p in folder.iterdir() if p.is_file())
        for p in paths:
            if p.is_file():
                raw[p.relative_to(out).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    for name in ('arm_resources/SHA256SUMS.txt','board_resources_binary.txt','board_binary_verify.log',
                 'build_command.txt','build_console.log','blocks_dll.sha256.txt','flight_terminal.log','flight_stderr.log',
                 'phase_scan.json','order_replay.json'):
        if (out/name).is_file():
            raw[name]=hashlib.sha256((out/name).read_bytes()).hexdigest()
    (out/'evidence_sha256.json').write_text(json.dumps(raw,indent=2)+'\n',encoding='utf-8')


def scan_phases(previous, out):
    """Replay paired input-ready offsets from old whole-network dual flights."""
    cases=[]
    sources={}
    for p in sorted(previous.glob('*_whole/result.json')):
        rows=read(p)['requests']
        sources[p.as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
        agents={v:[r for r in rows if r['vehicle']==v and 'ready_ns' in r and 'dpu_done_ns' in r]
                for v in ('Drone1','Drone2')}
        cases.extend((a['ready_ns']-a['release_ns'],b['ready_ns']-b['release_ns'],
                      a['dpu_done_ns']-a['dpu_start_ns'],b['dpu_done_ns']-b['dpu_start_ns'])
                     for a,b in zip(*agents.values()))
    assert cases
    grid=[]
    for shift in (0,.5,1,2,3,5,10,20,45):
        waits=[]
        for first,second,x,y in cases:
            delta=second+shift*1e6-first
            waits.append(max(0,(x-delta) if delta>=0 else (y+delta))/1000)
        grid.append(dict(offset_ms=shift,n=len(waits),overlaps=sum(w>0 for w in waits),maximum_busy_us=max(waits)))
    (out/'phase_scan.json').write_text(json.dumps(dict(sources=sources,grid=grid),indent=2)+'\n',encoding='utf-8')


def replay_order(rows, policy):
    """Compare device dispatch on fixed ready times and measured durations."""
    incoming=sorted((r for r in rows if 'dpu_done_ns' in r),key=lambda r:r['visible_ns'])
    ready=[]
    result={}
    last=0
    i=0
    multi_ready=0
    while i<len(incoming) or ready:
        if not ready:
            last=max(last,incoming[i]['visible_ns'])
        while i<len(incoming) and incoming[i]['visible_ns']<=last:
            ready.append(incoming[i])
            i+=1
        multi_ready+=len(ready)>1
        chosen=min(ready,key=(lambda r:(r['cutoff_ns'],r['visible_ns'],r['tag'])) if policy=='edf'
                   else (lambda r:(r['visible_ns'],r['tag'])))
        ready.remove(chosen)
        last+=chosen['dpu_done_ns']-chosen['dpu_start_ns']
        result[chosen['tag']]=last
    return result,multi_ready


def order_audit(out):
    summary={}
    for p in sorted((out/'pipeline').glob('*/result.json')):
        rows=read(p)['requests']
        fifo,both_fifo=replay_order(rows,'fifo')
        edf,both_edf=replay_order(rows,'edf')
        delta=[(fifo[t]-edf[t])/1000 for t in fifo]
        summary[p.parent.name]=dict(multiple_ready_fifo=both_fifo,multiple_ready_edf=both_edf,n=len(delta),
                                    earlier=sum(d>0 for d in delta),later=sum(d<0 for d in delta),
                                    earliest_delta_us=max(delta,default=0),latest_delta_us=min(delta,default=0),
                                    source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    (out/'order_replay.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


def figures(recheck, experiments, destination):
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    font=Path('C:/Windows/Fonts/msyh.ttc')
    lang=font.is_file()
    if lang:
        from matplotlib import font_manager
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family']=FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    def label(chinese,english):
        return chinese if lang else english
    def save(fig,filename):
        for suffix in ('png','svg'):
            fig.savefig(experiments/f'{filename}.{suffix}',dpi=180,facecolor='white')
        if destination is not None:
            (destination/f'{filename}.png').write_bytes((experiments/f'{filename}.png').read_bytes())
        plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained',sharey=True)
    summary=read(recheck/'recheck_summary.json')['records']
    for ax,method in zip(axes,('immediate','delayed')):
        marks=defaultdict(list)
        index=0
        for name,trial in summary.items():
            if not name.endswith(method):
                continue
            for d in trial.get('decisions',[]):
                index+=1
                release=d['normal_release_ns']
                tag=d['expected']
                used=next((a for a in trial['all_adoptions'].values() if a['tag']==tag),{})
                for key,t in (('return',d['rpc_return_ns']),('adopted',used.get('adoption_upper_ns')),
                              ('first',d['first_review_ns']),('end',d['finished_ns']),
                              ('receipt',used.get('board_confirmed_ns'))):
                    if t is not None:
                        marks[key].append(((t-release)/1e6,index))
        for key,ch,en,color,marker in (
                ('return','命令接收返回','Command accepted','#555555','v'),
                ('adopted','飞控采用（校时上界）','Actual adoption, upper bound','#0072b2','o'),
                ('first','首次复核结束','First check ends','#999999','x'),
                ('end','候选复核结束','Candidate review ends','#d55e00','s'),
                ('receipt','PS 登记采用','PS sees adoption','#009e73','^')):
            pts=marks[key]
            if pts:
                ax.scatter(*zip(*pts),s=18,label=label(ch,en),color=color,marker=marker,alpha=.78)
        ax.set(xlabel=label('距该条命令发布（ms）','Time from current job release (ms)'),
               title=label('立即再读' if method=='immediate' else '延后再读',method),xlim=(0,195))
    axes[0].set_ylabel(label('影子候选编号','Shadow-candidate number'))
    if axes[0].collections:
        handles,names=axes[0].get_legend_handles_labels()
        fig.legend(handles,names,loc='outside upper center',ncols=5,fontsize=8)
    save(fig,'01_receipt')

    pipeline=read(experiments/'pipeline_summary.json')['records']
    choices=[(e['ready_busy_us'],name,e['tag']) for name,r in pipeline.items() for e in r.get('events',[])]
    if choices:
        wait,name,tag=max(choices)
        raw=read(experiments/'pipeline'/name/'result.json')
        subject=next(r for r in raw['requests'] if r['tag']==tag)
        origin=subject['release_ns']
        fig,ax=plt.subplots(figsize=(10,4.2),layout='constrained')
        stages=(('input_begin_ns','input_end_ns','取输入','Input','#0072b2'),
                ('visible_ns','dpu_start_ns','等待派发','Ready, waiting','#e69f00'),
                ('dpu_start_ns','dpu_done_ns','串行推理','DPU execution','#d55e00'),
                ('command_send_ns','command_rpc_return_ns','发命令','Command RPC','#009e73'),
                ('command_rpc_return_ns','receipt_ns','等待回执','Receipt','#6a51a3'))
        for a,b,ch,en,color in stages:
            entries=[(r['worker'],(r[a]-origin)/1e6,(r[b]-r[a])/1e6) for r in raw['requests']
                     if a in r and b in r and abs(r['release_ns']-origin)<=50e6 and r[b]>=r[a]]
            for i,(who,start,width) in enumerate(entries):
                ax.barh(who,width,left=start,height=.56,color=color,label=label(ch,en) if i==0 else None)
        ax.set(yticks=[0,1,2],yticklabels=['Drone1','Drone2','Drone3'],
               xlabel=label('距选中任务发布（ms）','Time from selected release (ms)'),
               title=label('真实等待最长的任务','Selected by maximum measured busy wait')+f'  {name} / #{tag} / {wait:.0f} µs')
        handles,names=ax.get_legend_handles_labels()
        fig.legend(handles,names,ncols=5,loc='outside upper center',fontsize=8)
        save(fig,'02_pipeline')

    fig,axes=plt.subplots(1,3,figsize=(11,4),layout='constrained',sharex=True,sharey=True)
    segments=read(experiments/'segments_summary.json')['records']
    styles=((9,180,'#0072b2','o'),(9,100,'#0072b2','s'),(15,180,'#d55e00','^'),(15,100,'#d55e00','D'))
    for ax,kind,ch in zip(axes,('straight','mild','hard'),('直段','普通弯','困难弯')):
        for model,period,color,marker in styles:
            for status in (True,False):
                points=[(w['dpu_us']/1000,w['equivalent_cm']) for name,r in segments.items()
                        if name.endswith(f'_m{model}_t{period}') and (r.get('actual_ontime')==r.get('planned'))==status
                        for w in r.get('segments',[]) if w['kind']==kind and 'equivalent_cm' in w]
                if points:
                    ax.scatter(*zip(*points),label=f'{model} / {period} ms' if status else None,
                               color=color if status else 'none',edgecolors=color,marker=marker,alpha=.76)
        ax.set(title=label(ch,kind),xlabel=label('路段 DPU 时间（ms）','DPU time in segment (ms)'))
        ax.grid(alpha=.2)
    axes[0].set_ylabel(label('等效横偏（cm，越低越好）','Equivalent lateral error (cm)'))
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=8)
    save(fig,'03_quality_cost')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('recheck',type=Path)
    p.add_argument('experiments',type=Path)
    p.add_argument('--figures-only',action='store_true')
    p.add_argument('--figure-output',type=Path)
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--scan-from',type=Path)
    args=p.parse_args()
    if args.scan_from:
        scan_phases(args.scan_from,args.experiments)
    if args.verify_only:
        for out in (args.recheck,args.experiments):
            manifest=read(out/'evidence_sha256.json')
            bad=[file for file,h in manifest.items() if hashlib.sha256((out/file).read_bytes()).hexdigest()!=h]
            if bad:
                p.error(f'{out}: evidence changed: {bad}')
            print(f'{out}: {len(manifest)} hashes verified')
    elif args.figures_only:
        if args.figure_output is not None:
            args.figure_output.mkdir(parents=True,exist_ok=True)
        figures(args.recheck,args.experiments,args.figure_output)
    else:
        from .run_resource_study import rescore

        order_audit(args.experiments)
        stages=('pipeline','segments')+ (('window',) if (args.experiments/'window_freeze.json').is_file() else ())
        for folder,phases in ((args.recheck,('recheck',)),(args.experiments,stages)):
            for phase in phases:
                rescore(folder,phase)
            hashes(folder,phases)
