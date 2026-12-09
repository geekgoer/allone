"""Draw the relative physical-step order from the frozen AirSim source audit."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch


def draw(out):
    fig, ax = plt.subplots(figsize=(15.8, 6.1), layout='constrained')
    ax.set(xlim=(0, 15.8),ylim=(0, 6.1))
    ax.axis('off')
    blue,green,ink = '#e9f0f8','#e3f3ea','#192d3e'

    def card(x, y, w, h, title, detail, color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.035,rounding_size=.1',
                                    facecolor=color,edgecolor='#9caeb9',linewidth=1))
        ax.text(x+.16,y+h-.19,title,ha='left',va='top',fontsize=12,color=ink,weight='bold')
        ax.text(x+.16,y+h-.60,detail,ha='left',va='top',fontsize=10.5,color=ink,linespacing=1.4)

    ax.text(.2,5.89,'命令到达后，哪一步最早用上新的推力？',fontsize=19,color=ink,weight='bold',va='top')
    ax.text(.2,5.36,'同一条有效命令在第 k 步的取命令点前已入队。列表示相对物理步，列内按调用顺序读。',
            fontsize=11.5,color=ink,va='top')
    xs=(1.85,5.3,8.75,12.20)
    for x, label in zip(xs,('第 k 步','第 k+1 步','第 k+2 步','第 k+3 步')):
        ax.text(x,4.94,label,fontsize=13,color=ink,weight='bold',va='top')
    ax.text(.2,4.35,'正常流程',fontsize=14,color=ink,weight='bold',va='top')
    ax.text(.2,2.47,'只增加通知',fontsize=14,color=ink,weight='bold',va='top')
    rows = (
        (3.16, [('旧推力先积分','积分后更新传感器。\n飞控取到命令，写入旋翼输入。'),
                ('这一步仍用旧推力','旋翼先写旧的力，再存旧滤波值。\n随后滤波才读到新输入。'),
                ('推力缓存得到新值','旋翼先写出旧的力。随后把新\n滤波值换算为推力并缓存。'),
                ('积分首次可能用到新推力','旋翼用缓存写出新的力。\n物理引擎读取并积分。')]),
        (1.35, [('合法取命令点仍在步末','到达只登记通知。\n飞控使用这一拍更新后的状态。'),
                ('新输入进入滤波','旋翼照常推进一次滤波。\n这一步积分读取先前的力。'),
                ('推力缓存得到新值','保持相同的滤波、输出和\n物理积分顺序。'),
                ('同一步生效','有可见推力变化时，积分\n仍在这里第一次用到。')]),
    )
    for y, cells in rows:
        for i,(x,(title, detail)) in enumerate(zip(xs,cells)):
            card(x,y,3.25,1.48,title,detail,green if i==3 else blue)
    ax.text(.2,.92,'两行都在第 k+3 步首次可能把新推力送进积分。若入队晚于第 k 步的取命令点，两行都顺延一步。',
            fontsize=11.5,color=ink,weight='bold',va='top')
    ax.text(.2,.46,'图示来自实际试验插件的源码顺序。旧预飞只记录了收到、取走和采用，没有记录物理步号或逐步推力。',
            fontsize=10.5,color='#3c576b',va='top')
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    draw(args.output)
