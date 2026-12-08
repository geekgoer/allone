"""Draw the frozen A/C paired differences and the gate-3 trace."""
import argparse
import json
from math import hypot
from pathlib import Path

BLUE = '#08699a'
ORANGE = '#a94700'


def read(file):
    return json.loads(file.read_text(encoding='utf-8'))


def pairs_plot(data, out):
    fig,axes = plt.subplots(1,3,figsize=(11,4.8),sharey=True,layout='constrained')
    labels = (('margin_delta_cm','全队最紧过门净空 (cm)','向右，净空增加',1),
              ('bend_delta_cm','整弯等效横偏 (cm)','向左，路线跟踪更准',1),
              ('dpu_delta_us','全程 DPU 实耗 (ms)','向左，DPU 用时减少',.001))
    pairs = {(r['block'],r['condition']):r for r in data['pairs']}
    for ax,(key,title,note,scale) in zip(axes,labels):
        for i in range(1,7):
            rows = [pairs[i,c] for c in ('zero','gust')]
            v = [r.get(key) for r in rows]
            y = [i-.10,i+.10]
            if None not in v:
                ax.plot([x*scale for x in v],y,color='#8394a6',linewidth=1.5,zorder=1)
            for x,k,r,c,m in zip(v,y,rows,(BLUE,ORANGE),('o','D')):
                if x is None:
                    ax.text(.02,k,'缺记录',transform=ax.get_yaxis_transform(),color='#59636c',fontsize=8,va='center')
                else:
                    ax.plot(x*scale,k,marker=m if r['technical_ok'] else 'x',color=c,
                            markerfacecolor='white' if m=='o' else c,markersize=7,zorder=2)
        ax.axvline(0,color='#313a42',linewidth=.8)
        ax.grid(axis='x',color='#e0e5ea',linewidth=.8)
        ax.set(title=title,xlabel=note,yticks=range(1,7),ylim=(6.45,.55))
    axes[0].set_yticklabels([f'{i}（{s}向）' for i,s in enumerate('正反正反正反',1)])
    axes[0].set_ylabel('初态区组（阵风方向）')
    handles = [Line2D([],[],marker=m,color=c,linestyle='',label=label,markerfacecolor='white' if m=='o' else c)
               for m,c,label in (('o',BLUE,'无风'),('D',ORANGE,'突风'),('x','#59636c','风时序异常'))]
    axes[-1].legend(handles=handles,loc='best',fontsize=9)
    fig.suptitle('相同算力上限下，完整在线 C 相对全程固定 A 的差值',fontsize=15,weight='bold')
    fig.savefig(out,dpi=180)
    plt.close(fig)


def draw_track(ax, rows, column, scale, **style):
    # Break visual lines at missing intervals in the recorder.
    x,y = [],[]
    for r in rows:
        sec = r[0]/1000
        if x and sec-x[-1]>.07:
            x.append(sec)
            y.append(float('nan'))
        x.append(sec)
        y.append(scale*r[column])
    ax.plot(x,y,**style)


def timeline_plot(q, out):
    fig,axes = plt.subplots(3,1,sharex=True,figsize=(10,7),layout='constrained',height_ratios=[1,2,1.6])
    wind,track,ticks = axes
    steps = q['wind']['steps']
    wind.step([x['return_ms']/1000 for x in steps],[hypot(*x['vector'][:2]) for x in steps],
              where='post',color='#38495e',linewidth=2)
    wind.set_ylabel('风速 (m/s)')
    start,clear = steps[1]['return_ms']/1000,steps[-1]['return_ms']/1000
    for ax in axes:
        ax.axvspan(start,clear,color='#bbccdd',alpha=.30,zorder=0)
        ax.grid(axis='x',color='#e0e5ea',linewidth=.8)
    for arm,c,ls in (('A',BLUE,'--'),('C',ORANGE,'-')):
        if arm in q['tracking']:
            draw_track(track,q['tracking'][arm],1,1,color=c,linestyle=ls,linewidth=1.7,label=arm)
    track.axhline(0,color='#667482',linewidth=.8)
    track.set_ylabel('Drone2 有符号横偏 (cm)')
    track.legend(loc='best')
    action = q['action']
    receipt = action['receipt_ms']/1000
    sample = action['sample_ms']/1000
    ticks.plot(sample,2,'o',color=ORANGE)
    ticks.annotate(f"采样 #{action['source']}，\n判断用时 {action['decision_us']} µs",(sample,2),xytext=(-5,6),
                   textcoords='offset points',ha='right',fontsize=9)
    ticks.plot(receipt,2,marker='|',color='#204053',markersize=10)
    if q['dispatch']:
        first,other = [q['dispatch'][k] for k in ('first','edf_first')]
        when = first['device_ms']/1000
        ticks.plot([when,other['device_ms']/1000],[1,1],marker='^',color='#2d6c62',linewidth=1)
        ticks.annotate(f"{first['aircraft']} #{first['tag']} 先用 DPU\nEDF 原会选 {other['aircraft']} #{other['tag']}",
                       (when,1),xytext=(-5,9),textcoords='offset points',ha='right',fontsize=9)
    else:
        ticks.text(.02,1,'这一窗口没有可核实的 EDF 首发反转',transform=ticks.get_yaxis_transform(),fontsize=9)
    for i,r in enumerate(action['commands']):
        when = r['adopted_ms']/1000
        ticks.plot(when,0,'s',color=ORANGE)
        ticks.annotate(f"#{r['tag']}\n模型 {r['model']}",(when,0),xytext=((-4 if i==0 else 4),(-11 if i==0 else 9)),
                       textcoords='offset points',ha='right' if i==0 else 'left',va='top' if i==0 else 'bottom',fontsize=9)
    gate = q['target']['ms']/1000
    ticks.plot(gate,0,'D',color=ORANGE)
    ticks.annotate('C 穿第三门',(gate,0),xytext=(4,9),textcoords='offset points',fontsize=9)
    ticks.set(yticks=[0,1,2],yticklabels=['飞控采用','DPU 先后','采样与判断'],ylim=(-.8,2.6),
              xlabel='从板端航程起点算起 (s)')
    fig.suptitle(f"{q['trial'][:2]} 区组 · Drone2 第三门前的实际日志",fontsize=15,weight='bold')
    fig.savefig(out,dpi=180)
    plt.close(fig)


def export_technical(folder, out):
    from .fullroute_plan import SPEED, VEHICLES, reference, write_json
    audit = read(folder/'technical_audit.json')
    plan = read(folder/'route_gust_freeze.json')
    series = {}
    for trial in ('smoke_pos_C','smoke_neg_C'):
        traces = read(folder/trial/'tracks.json')
        origin = read(folder/trial/'result.json')['server_origin_ns']
        steps = audit['trials'][trial]['wind']['steps']
        state = dict(wind=[steps[1]['return_ms'],steps[-1]['return_ms']],vehicles={})
        for i,v in enumerate(VEHICLES):
            rows = []
            for r in traces[v]:
                t = (r['host_ns']-origin)/1e6
                if 17650<=t<=19650:
                    x,y,_ = r['position']
                    rows.append([t,y-float(reference(plan['case']['layouts'][i],max(0.,x/SPEED))[1]),r['velocity'][1]])
            state['vehicles'][v] = rows
        series[trial] = state
    write_json(out,series)


def technical_plot(data, out):
    fig,axes = plt.subplots(2,3,figsize=(11,6),sharex=True,sharey='row',layout='constrained')
    for trial,c,style,label in (('smoke_pos_C',ORANGE,'-','正向阵风'),('smoke_neg_C',BLUE,'--','反向阵风')):
        for i,(v,rows) in enumerate(data[trial]['vehicles'].items()):
            for row,scale in ((0,100),(1,1)):
                ax = axes[row,i]
                draw_track(ax,rows,row+1,scale,color=c,linestyle=style,linewidth=1.5,label=label)
                for when in data[trial]['wind']:
                    ax.axvline(when/1000,color=c,linestyle=style,linewidth=.8,alpha=.65)
            axes[0,i].set_title(v)
            axes[1,i].set_xlabel('航程时刻 (s)')
    axes[0,0].set_ylabel('有符号横偏 (cm)')
    axes[1,0].set_ylabel('世界 Y 方向速度 (m/s)')
    axes[0,0].legend(loc='best',fontsize=8)
    fig.suptitle('技术预飞 · 双向阵风前、期间和清零后的三机轨迹',fontsize=15,weight='bold')
    fig.savefig(out,dpi=180)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('audit',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--technical',type=Path)
    p.add_argument('--export-technical',action='store_true')
    args = p.parse_args()
    if args.export_technical:
        export_technical(args.audit,args.out)
        raise SystemExit(0)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    args.out.mkdir(parents=True,exist_ok=True)
    data = read(args.audit)
    pairs_plot(data,args.out/'六区组配对差值.png')
    if data['timeline']:
        timeline_plot(data['timeline'],args.out/'门前真板与飞控时间轴.png')
    if args.technical:
        technical_plot(read(args.technical),args.out/'双向阵风技术预飞.png')
