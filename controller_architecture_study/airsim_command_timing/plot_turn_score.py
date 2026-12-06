"""Plot the paired spatial gains and observed DPU cost."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from .run_fullroute import read


LANES = ('straight','bend_1500')
COLORS = ('#0072B2','#D55E00')
LABELS = ('直道','弯道')


def plot(out):
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    result = read(out/'comparison.json')
    fig,axes = plt.subplots(1,2,figsize=(11,4.6),sharey=True,layout='constrained')
    for ax,(key,case) in zip(axes,result['contrasts'].items()):
        for block in case['blocks']:
            k = block['block']
            for lane,color,label,dx,marker in zip(LANES,COLORS,LABELS,(-.15,.15),('o','^')):
                p = block[lane]
                if p['eligible']:
                    ax.scatter(k+dx,p['gain_cm'],color=color,marker=marker,
                               label=label if label not in ax.get_legend_handles_labels()[1] else None)
                else:
                    ax.plot(k+dx,-.085,'x',color=color,transform=ax.get_xaxis_transform(),clip_on=False)
            if block['eligible']:
                ax.plot(k,block['interaction_cm'],'D',color='#484848',
                        label='弯道改善减直道改善' if '弯道改善减直道改善' not in ax.get_legend_handles_labels()[1] else None)
        slow,fast = key.split('_to_')
        ax.set(title=f'{slow} → {fast} ms · 完整区组 {case["complete_blocks"]}/{len(case["blocks"])}',
               xticks=[b['block'] for b in case['blocks']])
        ax.set_xlabel('试验区组（下方 × 表示对应配对未通过）',labelpad=20)
        ax.axhline(0,color='#666666',lw=.9)
        ax.axhline(result['delta_cm'],color='#999999',lw=.9,ls=':')
        if ax.get_legend_handles_labels()[1]:
            ax.legend(frameon=False,loc='best')
    axes[0].set_ylabel('整弯等效横偏减少量（cm）')
    fig.savefig(out/'block_gains.png',dpi=180)
    plt.close(fig)

    fig,axes = plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax,lane,color,label in zip(axes,LANES,COLORS,LABELS):
        attempts = {key:row for key,row in result['runs'].items() if f'_{lane}_' in key}
        complete, missing, labels = 0,[],{}
        for key,row in attempts.items():
            score = row.get('space',{}).get('equivalent_cm')
            block,rate = key[:2],key.rsplit('_',1)[1]
            if score is None:
                missing.append(f'{block}/{rate}')
                continue
            valid = row.get('delivery_ok') and row.get('flight_ok')
            complete += bool(valid)
            cost = row['window_dpu_us']/1000
            ax.scatter(cost,score,color=color,marker='o' if valid else 'x')
            labels.setdefault(rate,[]).append((score,cost,block))
        ax.set(title=f'{label} · 有完整有效结果 {complete}/{len(attempts)}',xlabel='窗口 DPU 实耗（ms）',
               ylabel='整弯等效横偏（cm）')
        if missing:
            ax.set_xlabel('窗口 DPU 实耗（ms）\n无完整空间分数 '+ '、'.join(missing))
        ax.margins(x=.28,y=.13)
        bottom,top = ax.get_ylim()
        for rate,points in labels.items():
            positions = []
            for score,_,_ in sorted(points):
                gap = .052*(top-bottom)
                positions.append(max(score,positions[-1]+gap) if positions else score)
            if positions[-1]>top:
                positions = [y-(positions[-1]-top) for y in positions]
            side = 1 if rate=='200' else -1
            for (score,cost,block),y in zip(sorted(points),positions):
                ax.annotate(f'{block}/{rate}',(cost,score),xytext=(cost+side*.17,y),fontsize=8,
                    va='center',ha='left' if side==1 else 'right',
                    arrowprops=dict(arrowstyle='-',color='#777777',lw=.6))
    fig.suptitle('每点一场，标记为「区组／周期 ms」，× 表示仅供描述的失败场（两图纵轴范围不同）')
    fig.savefig(out/'quality_vs_dpu.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    plot(parser.parse_args().out)
