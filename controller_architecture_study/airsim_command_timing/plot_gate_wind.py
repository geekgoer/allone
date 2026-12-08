"""Draw the wind and command-adoption timeline from an acceptance audit."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


def plot(path, output):
    audit=json.loads(path.read_text(encoding='utf-8'))
    # Use the first gust pair with an observed adoption, regardless of benefit.
    pairs=[p for p in audit['pairs'] if p['condition']=='gust' and 'target_delta_cm' in p]
    if not pairs:
        raise ValueError('no recorded gust pair')
    q=next((p for p in pairs if (p['first_changed'] or {}).get('adopted_ms')),pairs[0])
    labels={'B':'照表','P':'允许现场修正'}
    colors={'B':'#0874a8','P':'#a94c00'}
    styles={'B':'--','P':'-'}
    fig,axes=plt.subplots(3,1,sharex=True,figsize=(9,7),layout='constrained',height_ratios=[1,2,1.15])
    for a in ('B','P'):
        rt=audit['trials'][q['baseline'] if a=='B' else q['patch']]
        zr=audit['trials'][f"{q['block']:02d}_zero_{a}"]
        w=sorted(rt['wind_steps'].values(),key=lambda x:x[2])
        axes[0].step([r[2]/1000 for r in w],[sum(x*x for x in r[0])**.5 for r in w],
                     where='post',color=colors[a],linestyle=styles[a],label=labels[a])
        axes[1].plot([r[0]/1000 for r in rt['series']],[r[1] for r in rt['series']],
                     color=colors[a],linestyle=styles[a],label=f'{labels[a]} · 有风')
        if 'series' in zr:
            axes[1].plot([r[0]/1000 for r in zr['series']],[r[1] for r in zr['series']],
                         color=colors[a],linestyle=styles[a],alpha=.50,label=f'{labels[a]} · 无风')
        dc=rt['decision']
        if rt['decision_sample_ms'] is not None:
            axes[1].plot(rt['decision_sample_ms']/1000,100*dc['ey_m'],marker='o',color=colors[a])
        timeline=[(rt['gate_decision_ms'],'PS 核对','o'),(rt['gate_ms'],'穿门','D')]
        if rt['first_changed']:
            timeline.insert(1,(rt['first_changed']['adopted_ms'],'采用不同命令','s'))
        for t,label,marker in timeline:
            if t is not None:
                y=0 if a=='B' else 1
                axes[2].plot(t/1000,y,marker=marker,color=colors[a],markersize=7)
                before=marker=='o'
                axes[2].annotate(label,(t/1000,y),xytext=(-4 if before else 4,8),
                                 ha='right' if before else 'left',textcoords='offset points',fontsize=8)
    axes[0].set_ylabel('风速 (m/s)')
    axes[0].legend(loc='upper right',ncol=2)
    axes[1].set_ylabel('朝侧风方向为负\n相对路线的横偏 (cm)')
    axes[1].axhline(0,color='#77808a',linewidth=.7)
    axes[1].legend(ncol=2,loc='best',fontsize=8)
    axes[2].set_ylim(-.5,1.65)
    axes[2].set_yticks([0,1],[labels['B'],labels['P']])
    axes[2].set_xlabel('从板端航程起点算起 (s)')
    for ax in axes:
        ax.grid(axis='x',color='#d0d8df',linewidth=.7)
    fig.suptitle(f'区组 {q["block"]} · 风、偏差与实际采用记录',fontsize=15,weight='bold')
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=180)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    plot(a.audit,a.output)
