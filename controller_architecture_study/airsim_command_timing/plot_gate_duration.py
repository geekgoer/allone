"""Draw contact outcomes and paired pre-contact trajectories from saved audits."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


COLORS={'F':'#285c8d','S':'#ac651b','L':'#277b62'}
LABELS={'F':'固定 F','S':'短加频 S','L':'持续加频 L'}


def plot(out):
    report=json.loads((out/'duration_summary.json').read_text(encoding='utf-8'))
    blocks=report['blocks']
    fig,ax=plt.subplots(figsize=(9,4.1),layout='constrained')
    for i,(name,b) in enumerate(blocks.items()):
        for j,a in enumerate('FSL'):
            c=b['contact'][j]
            marker,color=('x','#b04437') if c is True else ('o','#207557') if b['complete'][j] else ('s','#575a60')
            ax.scatter(i,j,marker=marker,color=color,s=64)
        if not b['qualified']:
            ax.text(i,-.38,'未通过复核',ha='center',va='center',fontsize=8)
    for symbol,col,label in [('x','#b04437','碰杆'),('o','#207557','全队无接触完赛'),('s','#575a60','其他或未知')]:
        ax.scatter([],[],marker=symbol,color=col,label=label)
    ax.set(xticks=range(len(blocks)),xticklabels=[f"{n.upper()}\n{'正向风' if b['scenario']['direction']>0 else '反向风'}" for n,b in blocks.items()],
           yticks=[0,1,2],yticklabels=[LABELS[a] for a in 'FSL'],ylim=(-.6,2.75),title='每个区组的首跑碰杆与完赛')
    ax.legend(ncols=3,loc='upper center',fontsize=9)
    fig.savefig(out/'1_六组碰杆与完赛.png',dpi=160)
    plt.close(fig)

    cases=[name for name,b in blocks.items() if len(set(b['contact']))>1 or len(set(b['complete']))>1]
    if not cases and 'b03' in blocks:
        cases=['b03']
    for name in cases:
        b=blocks[name]
        parts={a:report['trials'][n] for a,n in b['results'].items()}
        fig,ax=plt.subplots(4,1,figsize=(10,8),sharex=True,layout='constrained')
        end=min((r['hit_ms'] for r in parts.values() if r.get('hit_ms') is not None),default=20320.)
        for a,p in parts.items():
            rows=[r for r in p.get('timeline',[]) if 18460<=r['t_ms']<=end]
            label=LABELS[a]
            x=[r['t_ms']/1000 for r in rows]
            for i,y,k in [(0,'lateral_m',100),(1,'lateral_speed_mps',1),(2,'rear_m',100)]:
                ax[i].plot(x,[r[y]*k for r in rows],label=label,color=COLORS[a],linestyle={'F':':','S':'--','L':'-'}[a])
            ax[2].plot(x,[r['front_m']*100 for r in rows],color=COLORS[a],alpha=.55,linestyle={'F':':','S':'--','L':'-'}[a])
            updates=[r['adopted_ms']/1000 for r in p.get('timing',[]) if r['adopted_ms'] is not None and r['adopted_ms']<=end]
            j='FSL'.index(a)
            ax[3].scatter(updates,[j]*len(updates),marker='|',color=COLORS[a])
        if end<20320:
            for panel in ax:
                panel.axvline(end/1000,linestyle='-.',color='#aa4034',lw=1)
            ax[0].text(end/1000,.98,'最早触杆',color='#aa4034',ha='right',va='top',transform=ax[0].get_xaxis_transform())
        ax[0].set(ylabel='横向位置（厘米）',title=f'{name.upper()} · 门前轨迹与采用时间')
        ax[0].legend(loc='best',ncols=3)
        ax[1].set_ylabel('横向速度（米／秒）')
        ax[2].set_ylabel('前缘与后缘（厘米）')
        ax[2].axhline(0,color='.4',lw=1)
        ax[2].text(.01,.96,'浅线表示前缘，深线表示后缘',transform=ax[2].transAxes,va='top',fontsize=9)
        ax[3].set(xlabel='航程时间（秒）',yticks=range(3),yticklabels=[LABELS[a] for a in 'FSL'],title='飞控实际采用')
        fig.savefig(out/f'2_{name}_碰前轨迹与采用.png',dpi=160)
        plt.close(fig)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('out',type=Path)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    plot(args.parse_args().out)
