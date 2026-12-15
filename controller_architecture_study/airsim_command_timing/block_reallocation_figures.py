"""Publication figures from the original flight and DPU logs, including null results."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from .fullroute_plan import reference
from .gust45_figures import save
from .run_fullroute import read


COLORS=('#375c9d','#15836b','#bc572f','#805a9e','#6e6e6e')
WIND={'calm':'无风','wind+':'正向阵风','wind-':'反向阵风'}


def axes_style(axes):
    for ax in axes.flat if getattr(axes,'ndim',0)>1 else axes:
        ax.grid(axis='y',alpha=.16)
        ax.spines[['top','right']].set_visible(False)


def actions(out, audited):
    fig,ax=plt.subplots(1,2,figsize=(11,4.4),layout='constrained',sharey=True)
    names={'00':'均关闭','10':'只开前半段','01':'只开后半段','11':'两段都开','repeat':'同表重复'}
    shape_names={'reverse':'反向双弯','single':'单弯（保留第二门共用更新）'}
    for panel,(shape,title) in zip(ax,shape_names.items()):
        # Center each start block on its own full-table flight.
        rows=[r for r in audited['runs'] if r['shape']==shape]
        def margin(r):
            return r.get('margin_lookup',{}).get(f"{r['target']}/3")
        keys=[k for k in names if any(r['arm']==k for r in rows)]
        n=Counter()
        for i,block in enumerate(sorted({r['block'] for r in rows})):
            q={r['arm']:r for r in rows if r['block']==block}
            zero=margin(q['11'])
            xs=[];ys=[]
            for j,k in enumerate(keys):
                m=margin(q[k])
                if m is None or zero is None or not q[k].get('timing'):
                    panel.scatter(j,.025,marker='x',color='#777',transform=panel.get_xaxis_transform())
                else:
                    xs.append(j);ys.append(m-zero);n[k]+=1
            color=COLORS[list(WIND).index(q['11']['condition'])]
            if xs:panel.plot(xs,ys,'o-',color=color,lw=.8,markersize=4,alpha=.68,
                             label=WIND[q['11']['condition']] if i<3 else None)
        panel.axhline(0,color='#555',lw=.7)
        panel.set(xticks=range(len(keys)),xticklabels=[names[k]+f'\n{n[k]} 场' for k in keys],title=title)
        if panel.get_legend_handles_labels()[0]:panel.legend(frameon=False,loc='best',fontsize=8)
    ax[0].set_ylabel('目标机第三门净空相对同区组全开（cm）')
    axes_style(ax);save(out,fig,'01_两段加频和同表波动')


def occupancy(out,flights,capacity,replay):
    fig,ax=plt.subplots(1,3,figsize=(12.5,4),layout='constrained')
    runs=flights['runs']
    incomplete=[]
    names={'Aeq':'全程固定','Bq':'路线预排','rotate':'等预算轮转'}
    for i,arm in enumerate(sorted({r['arm'] for r in runs})):
        q=[r for r in runs if r['arm']==arm and r.get('dpu_us') is not None and
           r.get('api_busy_180ms_percent') is not None]
        complete=[r for r in q if r.get('finished')]
        incomplete.extend((r,COLORS[i]) for r in q if not r.get('finished'))
        ax[0].scatter([r['dpu_us']/1000 for r in complete],[r['api_busy_180ms_percent'] for r in complete],
                      color=COLORS[i],s=20,alpha=.7,label=names.get(arm,arm))
    for i,(r,color) in enumerate(incomplete):
        ax[0].scatter(r['dpu_us']/1000,r['api_busy_180ms_percent'],color=color,marker='x',s=29,
                      label='未完赛' if i==0 else None)
    if ax[0].collections:
        ax[0].legend(frameon=False,fontsize=8)
    ax[0].set(xlabel='整场 DPU 实耗（ms）',ylabel='最忙 180 ms 的实际占用（%）',title='闭环首跑')
    sig=[r for r in capacity['variants'] if r['shape']=='single' and r['cohorts']==2]
    for i,(k,name) in enumerate((('base','受保护预约'),('full','四个中点全开'))):
        ax[1].scatter(range(len(sig)),[r[k]['min_slack_us']/1000 for r in sig],color=COLORS[i],label=name,s=24)
    ax[1].axhline(0,color='#555',lw=.7)
    ax[1].set(xlabel='两批单弯的相位与布局编号',ylabel='最小设备预约余量（ms）',title='固定顺序容量复算')
    if sig: ax[1].legend(frameon=False,fontsize=8)
    labels=['旧布局','两批全开','两批保留共享项']
    for i,prefix in enumerate(('old','full','protected')):
        a=[x for k,x in replay.get('outcomes',{}).items() if k.startswith(prefix+'_')]
        ax[2].scatter([i+.12*(j-(len(a)-1)/2) for j in range(len(a))],
                      [x['max_wait_us']/1000 for x in a],color=COLORS[i],s=32)
        if a:
            missed=sum(x['missed_device_plus_delivery'] for x in a)
            labels[i]+=f'\n超期 {missed:,}/{sum(x["requests"] for x in a):,}'
    if not replay.get('outcomes'):
        ax[2].text(.5,.5,'无可用完整回放',ha='center',transform=ax[2].transAxes)
    ax[2].set(xticks=range(3),xticklabels=labels,ylabel='单次回放最长排队（ms）',title='板端输入回放')
    ax[2].tick_params(axis='x',labelsize=8)
    axes_style(ax);save(out,fig,'02_峰值占用和设备争用')


def _panel(ax,stage,run,vehicle,t0,t1,donor=False):
    path=stage/run['id']
    config=read(path/'config.json')['case']
    index=config['vehicles'].index(vehicle)
    layout=config['layouts'][index]
    origin=read(path/'result.json')['server_origin_ns']
    track=[((r['host_ns']-origin)/1e6,r) for r in read(path/'tracks.json')[vehicle]]
    inside=[(t,r) for t,r in track if t0<=t<=t1]
    x0=reference(layout,0)[0]
    color=COLORS[1 if donor else 0]
    ax[0].plot([t for t,_ in inside],[100*(r['position'][1]-reference(layout,(r['position'][0]-x0)/5)[1])
                                    for _,r in inside],lw=1.3,color=color,
               label=f"{'让出方' if donor else '获益方'} {vehicle}")
    ax[0].set_ylabel('横向跟踪误差（cm）')
    offset=.14 if donor else -.14
    for j in run.get('block_adoptions',[]):
        if j['vehicle']!=vehicle or not t0<=j['release_ms']<=t1:
            continue
        ax[1].scatter(j['release_ms'],offset,color=color,marker='|',s=70)
        if j['dpu_start_ms'] is not None:
            ax[1].plot([j['dpu_start_ms'],j['dpu_end_ms']],[1+offset]*2,color=color,lw=4,solid_capstyle='butt')
        if j['adopt_ms'] is not None:
            ax[1].scatter(j['adopt_ms'],2+offset,color=color,marker='d',s=20)
    cross=run.get('crossings',{}).get(f'{vehicle}/3')
    if cross is not None:
        for a in ax:a.axvline(cross,color=color,lw=.8,ls=':')
    ax[1].set(xlim=(t0,t1),ylim=(-.35,2.35),yticks=[0,1,2],
              yticklabels=['计划中点','设备计算','飞控采用'],xlabel='距试验时钟原点（ms）')
    ax[0].set_xlim(t0,t1)


def flow(out,root,stage,tech,flights):
    fig,ax=plt.subplots(2,2,figsize=(11.2,6.3),layout='constrained')
    formal=[(r,c) for r in flights['runs'] for c in r.get('commitments',[]) if c['commands']]
    observed=[(r,c) for r in tech['runs'] for c in r.get('commitments',[]) if c['commands']]
    evidence=formal or observed
    if evidence:
        trial,c=evidence[0]
        d='formal' if formal else 'extension' if trial['arm'].startswith('auto_') else 'technical'
        v=c['commands'][0]['vehicle']
        anchor=next(x for x in trial['decisions'] if x['tag']==c['receiver_anchor'])
        donor=next(x for x in trial['decisions'] if x['tag']==c['donor_anchor'])
        start=anchor['freeze_ns']/1e6-50
        _panel(ax[:,1],root/d,trial,v,start,start+610)
        _panel(ax[:,1],root/d,trial,donor['vehicle'],start,start+610,donor=True)
        ax[0,1].set_title(trial['id']+('' if formal else '（技术演示）'))
        ax[0,1].legend(frameon=False,fontsize=8)
        for pane in ax[:,1]:
            pane.axvline(c['commit_ns']/1e6,color=COLORS[2],ls='--',lw=.75)
        ax[1,1].legend(handles=[plt.Line2D([],[],color=COLORS[2],ls='--',label='两条预约同时提交')],
                       frameon=False,fontsize=8)
    else:
        ax[0,1].text(.5,.5,'没有已安装且采用的动作',ha='center',transform=ax[0,1].transAxes)
    layers=Counter(x.get('status','未提交') for r in flights['runs'] for x in r.get('attempts',[]))
    counts=(sum(len(r.get('decisions',[])) for r in flights['runs']),
            sum(x.get('status')=='block_observed' for r in flights['runs'] for x in r.get('decisions',[])),
            sum(x.get('supported') is True for r in flights['runs'] for x in r.get('attempts',[])),
            layers['block_installed'])
    ax[0,0].barh(['触发观察','获得匹配状态','有对应收益数据','正式已安装'],counts,color=COLORS[:4])
    ax[0,0].invert_yaxis()
    ax[0,0].set_xlabel('记录数（观察按机计，候选按对计）')
    bad=[r for r in flights['runs'] if not r.get('timing') or not r.get('finished')]
    ax[1,0].axis('off')
    warning=(f"首个未达标场次：{bad[0]['id']}\n{bad[0].get('error') or bad[0].get('reason') or '时序或完赛检查未通过'}"
             if bad else '本图所用场次无未达标飞行')
    matched=[r for r in flights['pairs'] if r['valid'] and r['min_cm'] is not None]
    if matched:
        worst=min(matched,key=lambda r:r['min_cm'])
        warning+=f"\n最不利可比净空差：区组 {worst['block']}，{WIND[worst['condition']]}\n"
        warning+=f"{worst['contrast']} 为 {worst['min_cm']:+.2f} cm"
    line=('正式阶段未安装交换，右图为技术演示。' if not formal else
          '设备完成与飞控采用分别标在时间轴上。')
    ax[1,0].text(.02,.6,warning+'\n\n'+line,wrap=True,transform=ax[1,0].transAxes)
    axes_style(ax);save(out,fig,'03_状态观察与实际采用时间线')


def pairs_figure(out,d):
    fig,ax=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
    rows=d['pairs']; contrasts=sorted({p['contrast'] for p in rows})
    for p in rows:
        i=contrasts.index(p['contrast'])
        j=list(WIND).index(p['condition'])
        for a,k,factor in zip(ax,('min_cm','common_bend_cm','dpu_us'),(1.,1.,.001)):
            x=p['block']+.09*(j-1)+.12*i
            y=p[k]
            if y is None or not p['valid']:
                a.scatter(x,.03,marker='x',color=COLORS[i],transform=a.get_xaxis_transform())
            else:
                a.scatter(x,y*factor,marker=('o','s','^')[j],edgecolors=COLORS[i],
                          facecolors=COLORS[i] if p['strict'] else 'none',s=28)
    for a,k in zip(ax,('全队最紧净空差（cm）','共同弯道横偏差（cm）','DPU 实耗差（ms）')):
        a.axhline(0,color='#555',lw=.7);a.set(xlabel='冻结布局',ylabel=k)
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
    names={'Aeq':'固定','Bq':'预排','rotate':'轮转','Bfull':'全开','Bshort':'缩短',
           'Eonly':'仅前段','Lonly':'仅后段'}
    def describe(k):
        a,_,b=k.rpartition('-')
        return f'{names.get(a,a)}减{names.get(b,b)}'
    handles=[plt.Line2D([],[],color=COLORS[i],marker='o',ls='',label=describe(k)) for i,k in enumerate(contrasts)]
    handles.extend(plt.Line2D([],[],color='#555',marker=m,ls='',label=k) for m,k in zip(('o','s','^'),WIND.values()))
    if rows:fig.legend(handles=handles,loc='outside lower center',ncols=min(6,len(handles)),
                       frameon=False,fontsize=8)
    complete=sum(r.get('finished') is True for r in d['runs'])
    contact=sum(r.get('contact') is True for r in d['runs'])
    fig.suptitle(f'完赛 {complete}/{len(d["runs"])}，碰杆 {contact} 场 · 实心为严格配对，叉号为不可比')
    axes_style(ax);save(out,fig,'04_首跑配对净空横偏和成本')


def gains(out,development,replication):
    fig,ax=plt.subplots(1,2,figsize=(10.7,4.2),layout='constrained',sharey=True)
    for panel,shape in zip(ax,('reverse','single')):
        for i,phase in enumerate(('01->11','10->11')):
            for source,rows in (('开发',development['actions']),('复验',replication['actions'])):
                selected=[r for r in rows if r['shape']==shape and r['modes']==phase and
                          r['gate3_cm'] is not None and r['ey_m'] is not None and
                          r['vy_mps'] is not None and r['completed']]
                if not selected:continue
                panel.scatter([r['vy_mps']*(1 if r['ey_m']>=0 else -1) for r in selected],
                              [r['gate3_cm'] for r in selected],marker=('o','s')[i],s=39,
                              edgecolors=COLORS[i],facecolors=COLORS[i] if source=='复验' else 'none',
                              label=('加前半段' if i==0 else '加后半段')+' · '+source)
        panel.axhline(0,color='#555',lw=.7);panel.axvline(0,color='#555',lw=.7)
        panel.set(title='反向双弯' if shape=='reverse' else '单弯',xlabel='朝偏离方向的横向速度（m/s）')
        if panel.collections:panel.legend(frameon=False,fontsize=8)
    ax[0].set_ylabel('多两条更新后目标门净空差（cm）')
    axes_style(ax);save(out,fig,'05_现场横向运动与实际加频收益')


def allocation_timeline(out,root,stage,data):
    available=[r for r in data['runs'] if r.get('api_busy_180ms_percent') is not None]
    if not available:return
    focus=max(available,key=lambda r:r['api_busy_180ms_percent'])
    key=focus['block'],focus['condition']
    selected=sorted((r for r in available if (r['block'],r['condition'])==key),key=lambda r:r['arm'])
    rows=[]
    align=None
    for r in selected:
        q=[j for j in read(root/stage/r['id']/'result.json')['requests'] if 'dpu_api_end_ns' in j]
        if r is focus:
            # The densest region of arrivals identifies the common interval for all arms.
            starts=sorted(j['release_ms'] for j in q)
            k=max(range(len(starts)),key=lambda i:bisect_left(starts,starts[i]+180)-i)
            align=starts[k]
        rows.append(q)
    fig,ax=plt.subplots(len(selected),1,figsize=(10,2.05*len(selected)+.6),squeeze=False,
                        layout='constrained',sharex=True)
    for panel,r,jobs in zip(ax[:,0],selected,rows):
        left,right=align-180,align+360
        for j in jobs:
            a=j['dpu_api_start_ns']/1e6;b=j['dpu_api_end_ns']/1e6
            if a>right or b<left:continue
            v=int(j['vehicle'][5:])
            panel.plot([a-align,b-align],[v,v],lw=1.9,
                       color=COLORS[2 if j['period_ms']==90 else 0],solid_capstyle='butt')
        panel.axvspan(0,180,color='#ccc',alpha=.18)
        panel.set(title=f"{r['arm']} · 整场最忙 180 ms 占用 {r['api_busy_180ms_percent']:.1f}%",
                  ylabel='飞机编号',yticks=[1,15,30,45],xlim=(-180,360))
    ax[-1,0].set_xlabel(f'相对 {align/1000:.3f} s 的 DPU 时间（ms） · 蓝为基础任务，橙为 90 ms 加频')
    fig.suptitle(f'区组 {focus["block"]}，{WIND[focus["condition"]]} · 同一窗口中的真实设备使用')
    axes_style(ax);save(out,fig,'06_同一争用窗口的逐机设备占用')


def failure_timeline(out,data,service_ms):
    match=[f for r in data['runs'] for f in r.get('failed_requests',[])
           if f['status']=='late_before_dpu' and f['ready_ms'] is not None
           and f['dispatch_ms'] is not None and f['cutoff_ms'] is not None]
    if not match:return
    f=next((f for f in match if f['estimated_first_contact_ms'] is not None),match[0])
    start=f['release_ms']
    fig,ax=plt.subplots(2,1,figsize=(10,4.8),layout='constrained')
    q=f['ready_ms']-start;d=f['dispatch_ms']-start;end=f['cutoff_ms']-start
    points=[(0.,'任务发布'),(q,'输入准备好'),(d,'轮到派发'),(end,'命令截止')]
    for i,(t,label) in enumerate(points):
        ax[0].scatter(t,i%2,color=COLORS[i],zorder=3)
        ax[0].annotate(label,(t,i%2),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
    ax[0].axvspan(q,d,color=COLORS[2],alpha=.12,label=f'实际排队 {d-q:.2f} ms')
    ax[0].axvspan(end-6,end,color=COLORS[1],alpha=.12,label='预留交付 6 ms')
    ax[0].axvspan(d,d+service_ms,facecolor='none',edgecolor=COLORS[3],ls='--',
                  label=f'需预留推理 {service_ms:.3f} ms')
    ax[0].set(ylim=(-.3,1.65),yticks=[],xlabel='距任务发布时间（ms）',title='输入已经就绪，DPU 派发前超期')
    ax[0].legend(frameon=False,loc='lower right',fontsize=8)
    contact=f['estimated_first_contact_ms']
    ax[1].scatter(d,0,color=COLORS[2],marker='x',s=48,label='该条未进入 DPU')
    if contact is not None:
        ax[1].scatter(contact-start,0,color=COLORS[3],marker='s',s=33,label='第一条具名碰杆回调')
        ax[1].set_xlim(-.065*(contact-start),(contact-start)*1.15)
    ax[1].set(ylim=(-.25,.45),yticks=[],xlabel='距任务发布时间（ms）',title='同机事件先后')
    ax[1].legend(frameon=False,loc='upper center',fontsize=8)
    fig.suptitle(f"{f['run']} · {f['vehicle']} · 请求 {f['tag']}")
    axes_style(ax);save(out,fig,'07_一次正式首跑的推理前超期')


def main(root,stage,out=None):
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                         'pdf.fonttype':42,'axes.unicode_minus':False})
    out=out or root/'figures'
    out.mkdir(parents=True,exist_ok=True)
    load=lambda phase:read(root/'analysis'/phase/'block_audit.json')
    development=load('development')
    actions(out,development)
    if (root/'analysis/replication/block_audit.json').exists():
        gains(out,development,load('replication'))
    cap=read(root/'capacity/capacity_screen.json')
    replay=root/'capacity/device_replay/replay_summary.json'
    data=load(stage)
    tech=load('technical')
    if (root/'analysis/extension/block_audit.json').exists():
        tech['runs']+=load('extension')['runs']
    occupancy(out,data,cap,read(replay) if replay.exists() else {})
    flow(out,root,stage,tech,data)
    pairs_figure(out,data)
    allocation_timeline(out,root,stage,data)
    profile=read(root/stage/'profile/profile.json')
    failure_timeline(out,data,(profile['costs']['16']['service_us']+80)/1000)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--stage',default='formal',choices=('formal','preflight'))
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    main(a.out,a.stage,a.output)
