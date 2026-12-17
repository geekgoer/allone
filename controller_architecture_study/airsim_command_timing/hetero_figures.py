"""Group-meeting plots with measured collisions separated from the geometric estimate."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from .run_fullroute import read


def figure(out):
    folder=out/'figures'
    folder.mkdir(exist_ok=True)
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
    file=out/'analysis/hetero_first_runs.csv'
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
    action_file=out/'analysis/technical/actions.csv'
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
    figure(parser.parse_args().out)
