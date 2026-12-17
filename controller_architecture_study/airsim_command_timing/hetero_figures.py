"""Group-meeting plots with measured collisions separated from the geometric estimate."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch

from .run_fullroute import read


def paired_figure(source,folder):
    path=source/'hetero_width_pairs.csv'
    if not path.is_file():
        return
    labels=(('other_or_unknown','#e3e7ea','其他或未知'),
            ('both_clean_finished','#309587','两组无接触完赛'),('both_contact','#7a5151','两组接触'),
            ('only_A_contact','#4377b4','只有固定组接触'),('only_C_contact','#da8731','只有在线组接触'))
    with path.open(encoding='utf-8-sig',newline='') as stream:
        records={(r['stage'],int(r['block']),r['condition']=='calm'):r for r in csv.DictReader(stream)}
    if not records:
        return
    widths=('narrow','middle','wide')
    sizes={r['stage']:f'{float(r["width_m"])*100:g} 厘米' for r in records.values()}
    colors=['#ffffff',*(c for _,c,_ in labels)]
    indices={v:i for i,(v,_,_) in enumerate(labels,1)}
    fig,axes=plt.subplots(2,1,figsize=(11,5.8),layout='constrained')
    for ax,calm in zip(axes,(True,False)):
        grid=[]
        for stage in widths:
            layer=[records.get((stage,i,calm),{}) for i in range(1,7)]
            grid.append([indices[p['outcome']] if p.get('both_attempted')=='True' else 0 for p in layer])
        ax.imshow(grid,cmap=ListedColormap(colors),vmin=-.5,vmax=len(colors)-.5,aspect='auto')
        ax.set(title='无风' if calm else '阵风',xticks=range(6),xticklabels=range(1,7),yticks=range(3),
               yticklabels=[sizes.get(stage,'待测') for stage in widths])
        ax.set_xticks([i-.5 for i in range(7)],minor=True)
        ax.set_yticks([i-.5 for i in range(4)],minor=True)
        ax.grid(which='minor',color='white',linewidth=2)
        ax.tick_params(which='minor',bottom=False,left=False)
    axes[-1].set_xlabel('预先冻结的布局编号')
    axes[-1].legend(handles=[Patch(facecolor=c,label=t) for _,c,t in labels],
                    loc='upper center',bbox_to_anchor=(.5,-.28),ncol=len(labels),frameon=False)
    fig.suptitle('每格一对 45 机首跑，固定 A 与在线 C',fontsize=15)
    fig.savefig(folder/'03_各布局配对结果.png',dpi=220)
    plt.close(fig)


def figure(out,*,verify=False):
    folder=out/'figures'
    folder.mkdir(exist_ok=True)
    source=out/('recompute' if verify else 'analysis')
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams['font.family']=[font.get_name()]
    fig,(left,right)=plt.subplots(1,2,figsize=(13.8,4.7),layout='constrained')
    curve=read(out/'offline/width_proposal.json')['curve']
    right.step([q['extra_cm'] for q in curve],
        [q['projected_fleets_clear']/q['eligible_fleets'] for q in curve],where='post',color='#00719e',lw=2.4)
    right.set(title=f'同轨迹几何估计（{curve[0]["eligible_fleets"]} 场旧开发飞行）',
              xlabel='第三门内口比窄门基准增加（厘米）',ylabel='估计可容纳整队轨迹的比例',ylim=(-.04,1.08))
    right.text(.97,.10,'固定旧轨迹，未重新飞行',transform=right.transAxes,ha='right',color='#435b68')
    points=defaultdict(list)
    file=source/'hetero_first_runs.csv'
    if file.exists():
        with file.open(encoding='utf-8-sig',newline='') as stream:
            for q in csv.DictReader(stream):
                if q['stage'] in ('middle','narrow','wide') and q['arm'] in ('A','C'):
                    points[q['width_m'],q['arm'],q['condition']=='calm'].append(q)
    visual=False
    for arm,color in (('A','#46596b'),('C','#a64520')):
        for calm,shape in ((True,'o'),(False,'^')):
            x=[]; y=[]
            for (width,who,sky),rows in sorted(points.items(),key=lambda q:float(q[0][0])):
                if who!=arm or sky!=calm or not any(r['state']!='not_run' for r in rows):
                    continue
                attempted=[r for r in rows if r['state']!='not_run']
                named=sum(q['gate3_contact']=='True' for q in attempted)
                clean=sum(q['clean']=='True' for q in attempted)
                n=len(attempted)
                xpos=100*float(width)+(-.19 if arm=='A' else .19)+(-.05 if calm else .05)
                x.append(xpos); y.append(named/n)
                left.annotate(f'{named}/{n}',(xpos,named/n),xytext=(0,4),textcoords='offset points',fontsize=8)
                left.scatter(xpos,clean/n,marker=shape,edgecolors=color,facecolors='none',s=44)
                visual=True
            if x:
                left.plot(x,y,marker=shape,color=color,ls='-' if calm else '--',
                          label=f'{arm} / {"无风" if calm else "阵风"}')
    left.set(title='实体竖杆接触与无接触完赛',xlabel='第三门实际内宽（厘米）',ylabel='场次比例',ylim=(-.04,1.08))
    if visual:
        left.legend(loc='best',fontsize=8,title='实心：具名接触　空心：无接触完赛')
    else:
        left.text(.5,.5,'正式实体门宽数据待测',ha='center',transform=left.transAxes,color='#435b68')
    for axis in (left,right):
        axis.grid(axis='y',color='#e4eaf0')
        axis.spines[['top','right']].set_visible(False)
    fig.savefig(folder/'01_第三门宽与结果.png',dpi=220)
    plt.close(fig)
    paired_figure(source,folder)
    action_file=source/'technical/actions.csv'
    if not action_file.is_file():
        return
    with action_file.open(encoding='utf-8-sig',newline='') as stream:
        action=next((q for q in csv.DictReader(stream) if q['status']=='adopted' and q['previous_adopt_ms']
            and q['next_adopt_ms']),None)
    if action is None:
        return
    fig,ax=plt.subplots(figsize=(11,2.7),layout='constrained')
    before,at,after=(float(action[k]) for k in ('previous_adopt_ms','adopt_ms','next_adopt_ms'))
    ax.hlines(0,before,after,color='#7b8f9c')
    for t,name,color in ((before,'前一条基础命令','#46596b'),(at,'实际用上的额外命令','#a64520'),
                          (after,'下一条基础命令','#46596b')):
        ax.scatter(t,0,s=55,color=color)
        ax.annotate(name,(t,0),xytext=(0,13),textcoords='offset points',ha='center',color=color)
    for x,y in ((before,at),(at,after)):
        ax.text((x+y)/2,-.12,f'{y-x:.2f} 毫秒',ha='center')
    ax.set(xlabel='相对试飞起点的机侧采用时间（毫秒）',ylim=(-.35,.32),yticks=[],
           title=f'三机技术场 · {action["vehicle"]} 额外控制命令 #{action["tag"]}')
    ax.xaxis.get_major_formatter().set_useOffset(False)
    ax.spines[['top','right','left']].set_visible(False)
    fig.savefig(folder/'02_实际采用时间线.png',dpi=220)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--verify',action='store_true',help='Plot the independently recomputed outcomes')
    options=parser.parse_args()
    figure(options.out,verify=options.verify)
