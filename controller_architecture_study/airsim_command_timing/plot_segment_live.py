"""Plot observed split windows and the independent flight-controller latency."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


DARK='#0b678c'
ORANGE='#a74a09'


def timeline(data, output):
    results=list(data['results'].items())
    fig,(ax,end)=plt.subplots(1,2,figsize=(11,7),sharey=True,layout='constrained',width_ratios=[1.6,1])
    rows=[]
    offset=3760
    def pos(ns):
        return ns/1e6-offset
    for y,(name,r) in enumerate(results):
        parts=name.split('_')
        label=f'{parts[0][1:]} µs · 第 {parts[1]} 场' if parts[0].startswith('p') else f'第 {parts[0]} 组'
        rows.append(label+' · '+{'whole':'整网','split':'分段','defer':'暂缓'}[parts[-1]])
        if 'error' in r or not r['duel'].get('requests'):
            ax.text(.02,y,'原始记录不完整',transform=ax.get_yaxis_transform(),va='center',fontsize=8)
            continue
        donor,urgent=r['duel']['requests']
        if 'dpu_start_ns' in donor:
            seg=donor.get('segments')
            blocks=[(seg['prefix_kernel_start_ns'],seg['prefix_kernel_end_ns'],DARK),
                    (seg['suffix_kernel_start_ns'],seg['suffix_kernel_end_ns'],'#579ea5')] if seg else [
                    (donor['kernel_start_ns'],donor['kernel_end_ns'],DARK)]
            for start,stop,color in blocks:
                ax.barh(y,pos(stop)-pos(start),left=pos(start),height=.39,color=color)
        if 'visible_after_ns' in urgent:
            where=r['actual_arrival']
            ax.plot(pos(urgent['visible_after_ns']),y,marker='D' if where=='in_prefix' else 'o',
                    markerfacecolor=ORANGE if where=='in_prefix' else 'white',markeredgecolor=ORANGE,markersize=6)
        if r['commands']['urgent']:
            end.plot(r['commands']['urgent']['sample_to_adopt_ms'],y,marker='s',color=ORANGE)
    ax.set(yticks=list(range(len(rows))),yticklabels=rows,ylim=(len(rows)-.5,-.5),
           xlabel='相对第 3.760 秒（ms，板端同一时钟）',title='长模型内核与短输入真实就绪')
    end.set(xlabel='采样至飞控实际采用（ms，机侧同一时钟）',title='短命令采用延迟')
    for a in (ax,end):
        a.grid(axis='x',color='#dce2e8',lw=.7)
    ax.legend(handles=[Patch(facecolor=DARK,label='整网或前段内核运行'),Patch(facecolor='#579ea5',label='后段内核运行'),
                       Line2D([],[],ls='',marker='o',markerfacecolor='white',color=ORANGE,label='短输入可见'),
                       Line2D([],[],ls='',marker='D',color=ORANGE,label='短输入确在前段内可见')],
              loc='best',fontsize=8)
    fig.suptitle('真实双机预飞 · 排队变化能否传到飞控',fontsize=15,weight='bold')
    fig.savefig(output,dpi=175)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('audit',type=Path)
    p.add_argument('figure',type=Path)
    a=p.parse_args()
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    a.figure.parent.mkdir(exist_ok=True,parents=True)
    timeline(json.loads(a.audit.read_text(encoding='utf-8')),a.figure)
