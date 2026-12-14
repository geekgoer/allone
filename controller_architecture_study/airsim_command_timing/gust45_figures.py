"""Plot observed 45-aircraft costs, paired outcomes and command timelines."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .fullroute_plan import reference
from .run_fullroute import read


COLOR={'A':'#315d80','Aeq':'#785296','B':'#008570','B+':'#8d6800','C2':'#b24d2b'}
POINT={'A':'s','Aeq':'v','B':'o','B+':'D','C2':'^'}


def save(out,fig,name):
    fig.savefig(out/(name+'.png'),dpi=225)
    fig.savefig(out/(name+'.pdf'))
    plt.close(fig)


def cost_figure(out,trials,stage):
    fig,axs=plt.subplots(1,2,figsize=(9.4,4.4),layout='constrained',sharex=True)
    eligible=[r for r in trials.values() if r['stage']==stage and r.get('finished')]
    fixed=[r['dpu_us']/1000 for r in eligible if r['arm'] in ('A','Aeq')]
    for ax,metric,label in zip(axs,('bend_cm','min_cm'),('全队整弯等效横偏（cm）','全队最紧过门净空（cm）')):
        if fixed:ax.axvspan(min(fixed),max(fixed),color=COLOR['A'],alpha=.10,label='固定组实耗范围')
        for arm in COLOR:
            for wind in ('calm','gust'):
                rows=[r for r in eligible if r['arm']==arm and r['condition']==wind and r.get(metric) is not None]
                if not rows:continue
                ax.scatter([r['dpu_us']/1000 for r in rows],[r[metric] for r in rows],marker=POINT[arm],
                           edgecolors=COLOR[arm],facecolors=COLOR[arm] if wind=='gust' else 'none',s=38,
                           label=f"{arm} {'突风' if wind=='gust' else '无风'}")
        ax.set(xlabel='每场 DPU 实耗（ms）',ylabel=label);ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:ax.legend(frameon=False,fontsize=8,ncols=2,loc='center')
        n_missing=sum(r.get(metric) is None for r in eligible)
        ax.set_title(f'完赛 {len(eligible)} 场，指标缺失 {n_missing} 场',fontsize=9)
    fig.suptitle('Zynq 真板与 AirSim 联仿 · '+{'formal':'正式首跑','dev':'开发场','technical':'同表资格检查'}[stage])
    save(out,fig,'01_整趟真板实耗与飞行表现')


def paired_figure(out,d):
    fig,axes=plt.subplots(1,3,figsize=(11,4.1),layout='constrained',sharey=True)
    for ax,condition in zip(axes[:2],('calm','gust')):
        has_rows=False
        for offset,name in ((-.10,'C2-B'),(.10,'C2-B+')):
            selected=[r for r in d['pairs'].get(name,[]) if r['condition']==condition]
            has_rows|=bool(selected)
            for i,p in enumerate(selected):
                cm=p['deltas']['target_min']; x=p['block']+offset;c=COLOR['B+' if name.endswith('+') else 'C2']
                word='现场减预排' if not name.endswith('+') else '现场减预排加 19 条'
                label=dict(label=word) if i==0 else {}
                if cm is None or not p['target_valid']:
                    ax.scatter(x,.06,color=c,marker='x',transform=ax.get_xaxis_transform(),**label)
                else:
                    ax.scatter(x,cm,edgecolors=c,facecolors=c if p['strict'] else 'none',s=45,**label)
        if not has_rows:ax.text(.5,.56,'该对照未启动',ha='center',transform=ax.transAxes)
        ax.axhline(0,lw=.8,color='#555');ax.grid(alpha=.2)
        ax.set(xlabel='冻结区组',title='无风' if condition=='calm' else '突风',xticks=range(1,7),xlim=(.6,6.4))
        if ax.get_legend_handles_labels()[0]:ax.legend(frameon=False,fontsize=8)
    axes[0].set_ylabel('目标 15 门中最紧净空差（cm）')
    ax=axes[-1]
    for block in range(1,7):
        s=d['gust_interaction'].get(str(block),{});delta=s.get('delta_cm')
        if delta is None:
            ax.scatter(block,.06,marker='x',color='#777',transform=ax.get_xaxis_transform())
        else:
            ax.scatter(block,delta,edgecolors=COLOR['C2'],facecolors=COLOR['C2'] if s['strict_qualified'] else 'none',s=45)
    ax.axhline(0,lw=.8,color='#555');ax.grid(alpha=.2)
    ax.set(title='突风差值减无风差值',xlabel='冻结区组',xticks=range(1,7),xlim=(.6,6.4))
    fig.suptitle('正式首跑 · 实心符合原起点标准，空心进入主对照，叉号缺失或无效')
    save(out,fig,'02_逐区组目标门配对')


def panel(out,axcol,selection):
    r,b,j=selection
    if r is None:
        for ax in axcol:ax.set_axis_off()
        axcol[0].text(.5,.5,'没有可用的突风与采用记录',ha='center',transform=axcol[0].transAxes)
        return
    v=j['vehicle'] if j else r['targets'][0]
    on=r['wind']['steps'][1]['return_ms']
    end=max(on+1000,j.get('gate_ms',on+1000) or on+1000) if j else on+1600
    begin=on-220.
    winds=r['wind']['steps'];axcol[0].step([z['return_ms']-on for z in winds],
                                   [z['vector'][1] for z in winds],where='post',color='#2e3439')
    for t,name in ((b,'B'),(r,'C2')):
        if t is None or 'origin_ns' not in t or not t['wind'].get('valid'):continue
        p=out/t['id'];reg=read(p/'config.json')['case'];idx=reg['vehicles'].index(v);layout=reg['layouts'][idx]
        x0=reference(layout,0)[0]
        track_onset=t['wind']['steps'][1]['return_ms']
        data=[((z['host_ns']-t['origin_ns'])/1e6-track_onset,z) for z in read(p/'tracks.json').get(v,[])
              if begin-on<=(z['host_ns']-t['origin_ns'])/1e6-track_onset<=end+120-on]
        ts=[];ey=[];vel=[]
        for delta,z in data:
            x,y,_=z['position'];vx,vy,_=z['velocity']; param=(x-x0)/5
            ts.append(delta);ey.append((y-reference(layout,param)[1])*100)
            vel.append(vy-reference(layout,param,1)[1]*vx/5)
        axcol[1].plot(ts,ey,color=COLOR[name],ls='-' if name=='C2' else '--',label=name)
        axcol[2].plot(ts,vel,color=COLOR[name],ls='-' if name=='C2' else '--')
        start=t['origin_ns'];events=read(p/'adoption_audit.json').get(v,{}).get('events',[])
        adopts=[(ev['adopted_ns']-start)/1e6-track_onset for ev in events if ev.get('accepted') and ev.get('adopted_ns')]
        axcol[3].scatter([x for x in adopts if begin-on<=x<=end+120-on],
                         [int(name=='C2') for x in adopts if begin-on<=x<=end+120-on],marker='|',s=75,color=COLOR[name])
    if j:
        p=j.get('proposal') or {}
        if 'sample_ns' in p and 'sample_latest_ns' in p:
            for ax in axcol:
                ax.axvspan(p['sample_ns']/1e6-on,p['sample_latest_ns']/1e6-on,color=COLOR['C2'],alpha=.15)
        for key,value in [('可见',p['visible_ns']/1e6 if p else None),
                          ('冻结',j['freeze_ns']/1e6 if j.get('freeze_ns') is not None else None),
                          ('独有采用',j.get('adopt_ms')),('穿门',j.get('gate_ms'))]:
            if value is None:continue
            for ax in axcol:ax.axvline(value-on,lw=.7,ls=':',color=COLOR['C2'],alpha=.7)
            if key in ('可见','冻结'):
                left=key=='可见'
                axcol[3].annotate(key,(value-on,1.08),xytext=(-6 if left else 6,18),
                                  textcoords='offset points',ha='right' if left else 'left',
                                  va='bottom',fontsize=7,
                                  arrowprops=dict(arrowstyle='-',color=COLOR['C2'],lw=.55))
            else:
                axcol[3].text(value-on,1.12,key,rotation=25,fontsize=7)
    text=f" · {j['status']}" if j and j.get('adopt_ms') is None else ''
    axcol[0].set_title(f"{r['id']} · {v}"+(' · 无独有采用' if not j else text))
    axcol[3].set(xlabel='距首个非零风台阶返回（ms）',yticks=[0,1],yticklabels=['B','C2'],ylim=(-.35,1.7),
                 xlim=(begin-on,end-on+175))
    for ax,label in zip(axcol,('横风（m/s）','带符号横偏（cm）','相对参考横速（m/s）','飞控采用')):
        ax.set_ylabel(label);ax.grid(alpha=.2)
    if axcol[1].get_legend_handles_labels()[0]:axcol[1].legend(frameon=False)


def timing_figure(out,trials):
    potential=[]
    for r in trials.values():
        if r['arm']!='C2' or r['condition']!='gust' or not r.get('wind',{}).get('valid'):continue
        base=trials.get(r['id'].split('_C2')[0]+'_B')
        if base is None or not base.get('finished'):continue
        choices=[j for j in r.get('unique',[]) if j['target_member'] and j['after_wind_before_gate'] and j['postwind_state']]
        j=min(choices,key=lambda x:x['adopt_ms']) if choices else None
        m=r.get('target_min')-base.get('target_min') if r.get('target_min') is not None and base.get('target_min') is not None else None
        potential.append((r,base,j,m))
    potential.sort(key=lambda p:(not p[0]['id'].startswith('formal'),p[0]['id']))
    example=next((p for p in potential if p[2]),None)
    negative=next((p for p in potential if p!=example and (not p[2] or p[3] is not None and p[3]<=0)),None)
    if negative and not negative[2]:
        r,b,_,m=negative
        raw=read(out/r['id']/'result.json')
        options=[j for j in raw['requests'] if j.get('rate_gate')==2 and j['vehicle'] in r['targets']]
        if options:
            j=max(options,key=lambda x:x.get('rate_proposal',{}).get('gain',-1))
            label={'gate_limit':'该门已有一次新增','no_request':'未达到申请条件','no_threshold':'缺少阈值',
                   'state_missing_or_stale':'状态未到或过期','calendar_rejected':'日历拒绝','installed':'已安装'}
            negative=(r,b,dict(vehicle=j['vehicle'],gate_ms=r['target_crossings_ms'][j['vehicle']],
                               status=label.get(j.get('rate_selection'),'无独有采用'),proposal=j.get('rate_proposal')),m)
    fig,axs=plt.subplots(4,2,figsize=(11,7),layout='constrained',sharex='col')
    for axes,item in zip(axs.T,(example,negative)):
        panel(out,axes,item[:3] if item else (None,None,None))
    fig.suptitle('突风、实际偏差与飞控采用 · 同布局各自以起风时刻对齐')
    save(out,fig,'03_风后状态与真板命令采用')


def sensitivity_figure(out,d):
    fig,axes=plt.subplots(1,2,figsize=(9.3,4.0),layout='constrained')
    from .gust45_continue import PREVIOUS
    natural={'bend_cm':[],'target_min':[]}
    prior=PREVIOUS/'audit.json'
    if prior.exists():
        t=read(prior)['trials']
        for revision in (0,1):
            for shape in (1,2):
                a,b=[t.get(f'technical_{revision}_{shape}_{i}',{}) for i in (1,2)]
                for k,ds in natural.items():
                    if a.get(k) is not None and b.get(k) is not None:ds.append(abs(b[k]-a[k]))
    for ax,(label,weather,k,title,color) in zip(axes,(('B-A','calm','bend_cm','无风 · 预排减全程固定',COLOR['B']),
                                                     ('C2-B','gust','target_min','突风 · 在线减预排',COLOR['C2']))):
        rows=[p for p in d['pairs'].get(label,[]) if p['condition']==weather and p['main'] and
              (k!='target_min' or p['target_valid']) and p['initial']['max_dx_cm'] is not None and p['deltas'][k] is not None]
        for p in rows:
            x=p['initial']['max_dx_cm'];y=p['deltas'][k]
            ax.scatter(x,y,edgecolors=color,facecolors=color if p['strict'] else 'none',s=45)
            ax.annotate(str(p['block']),(x,y),xytext=(4,4),textcoords='offset points')
        if natural[k]:
            h=max(natural[k]);ax.axhspan(-h,h,color='#77919b',alpha=.13,label=f'旧同表波动上沿，{len(natural[k])} 对')
            ax.legend(frameon=False,loc='best',fontsize=8)
        ax.axvline(3.5,ls='--',lw=.9,color='#999');ax.axhline(0,lw=.8,color='#555');ax.grid(alpha=.2)
        ax.set(xlabel='45 架中最大沿航向起点差（cm）',ylabel='整弯横偏差（cm）' if k=='bend_cm' else '目标最紧净空差（cm）',title=title)
        if not rows:ax.text(.5,.5,'无可用配对',ha='center',transform=ax.transAxes)
    fig.suptitle('每个点是一对首跑 · 实心满足 45 架原起点门槛')
    save(out,fig,'04_起点敏感性')


def startup_figures(out):
    p=out/'起点与物理帧诊断.json'
    if not p.exists():return
    runs=read(p)
    fig,ax=plt.subplots(figsize=(8.2,4),layout='constrained')
    x=list(range(1,len(runs)+1));labels=[]
    for i,r in zip(x,runs):
        raw=read(out/(r['sequence']+'.json'))[r['block']-1]['starts']['aircraft']
        v=sorted(float(j['position_m'])*100 for j in raw.values())
        ax.scatter([i+(.25*(j/max(1,len(v)-1)-.5)) for j in range(len(v))],v,s=12,
                   color=COLOR['B'] if r['qualified'] else COLOR['C2'],alpha=.85)
        labels.append(f"{'原始' if '_0_' in r['sequence'] else '修正'} · {'单弯' if r['block']==1 else '双弯'}")
    ax.axhline(3.5,ls='--',color='#333',label='冻结门槛 3.5 cm')
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
    ax.set(xticks=x,xticklabels=labels,ylabel='45 架逐机起点位置差（cm）',
           title='同一张路线表反复飞行，为什么还要核对起点')
    save(out,fig,'02_同表重复的起点差')
    fig,axes=plt.subplots(2,1,figsize=(8.2,5.0),sharex=True,layout='constrained')
    labels=[]
    for r in runs:
        for trial,c in zip(r['ids'],r['clock']):
            labels.append(trial.replace('technical_',''))
            if c is None:continue
            i=len(labels)
            axes[0].plot([i,i],[c['request_ms'],c['return_ms']],color=COLOR['B'],lw=2)
            axes[0].scatter(i,c['request_ms'],marker='v',color=COLOR['B'])
            axes[0].scatter(i,c['return_ms'],marker='^',color=COLOR['B'])
            v=c['first_motion_sample_ms']
            if v['n']:
                axes[1].plot([i,i],v['interval'],color=COLOR['C2'],lw=2)
                axes[1].scatter(i,v['median'],marker='D',color=COLOR['C2'])
    for ax,y in zip(axes,('解除暂停 RPC（ms）','首次测得移动（ms）')):
        ax.set_ylabel(y);ax.axhline(0,ls='--',color='#444');ax.grid(alpha=.2)
    axes[-1].set(xticks=range(1,len(labels)+1),xticklabels=labels,xlabel='同表重复试次')
    fig.suptitle('以板端发布原点为零，显示 Windows 请求、返回和轨迹采样')
    save(out,fig,'03_启动时钟与首次移动')


def plot(out):
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42})
    d=read(out/'audit.json');trials=d['trials'];stage='formal' if any(r['stage']=='formal' for r in trials.values()) else (
        'dev' if any(r['stage']=='dev' for r in trials.values()) else 'technical')
    cost_figure(out,trials,stage)
    if stage=='formal':
        paired_figure(out,d)
        timing_figure(out,trials)
        sensitivity_figure(out,d)
    else:
        startup_figures(out)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('output',type=Path)
    plot(a.parse_args().output)
