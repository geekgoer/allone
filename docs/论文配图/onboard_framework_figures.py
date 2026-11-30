"""Render the Route B continuous-queue prototype and its scheduling rules."""

import argparse
from pathlib import Path

from workload_offload_figures import (
    BLUE, GREEN, INK, LIGHT_BLUE, LIGHT_GREEN, LIGHT_ORANGE, MUTED,
    arrow, panel, plt, rounded_box, save, setup_font,
)


AMBER = "#895800"


def canvas(title, height):
    fig, ax = plt.subplots(figsize=(235 / 25.4, height / 25.4))
    fig.subplots_adjust(left=.014, right=.986, bottom=.018, top=.935)
    fig.suptitle(title, fontsize=15, weight="bold", y=.978)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")
    return fig, ax


def note(ax, x, y, text, *, color=MUTED, size=8, align="left"):
    ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color, linespacing=1.35)


def box(ax, x, y, w, h, title, detail, color=BLUE, fill=LIGHT_BLUE):
    rounded_box(ax, x, y, w, h, title, detail, edge=color, face=fill, title_size=9.1, detail_size=7.65)


def route(ax, *points, color=BLUE, linestyle="-"):
    if len(points) > 2:
        ax.plot(*zip(*points[:-1]), color=color, ls=linestyle, lw=1.2)
    arrow(ax, *points[-2:], color=color, linestyle=linestyle)


def overview():
    fig, ax = canvas("路线 B Framework · 本地基础控制与共享 DPU 纠偏", 155)
    panel(ax, 1, 81.8, 98, 17.2, "实验准备 · Windows 设置场景，板端加载模型", "#F5F7FA")
    for x, title, detail in (
        (4, "固定路线与对照条件", "同一起始条件、航门和负载发布清单"),
        (36, "用配对试飞校准纠偏需求", "比较零条、只早发、只晚发、前后两条"),
        (68, "加载与预热板端模型", "纠偏用 ID 11，实验后台用 ID 11 / 6"),
    ):
        box(ax, x, 84, 28, 8, title, detail, MUTED, "white")

    panel(ax, 1, 63, 98, 17.5, "Windows AirSim · 每架虚拟飞机有自己的本地控制状态", "#F1F8F5")
    for x, title, detail in (
        (4, "读取本机状态", "本地用位置，PS 另取完整状态"),
        (28, "本地基础控制", "名义 20 ms · 速度、航向、高度"),
        (52, "选择本次飞控目标", "额外命令有效时可短时优先"),
        (76, "SimpleFlight 执行", "更新姿态和电机，记录实际采用"),
    ):
        box(ax, x, 65.6, 20, 8.1, title, detail, GREEN, LIGHT_GREEN)
        if x != 76:
            route(ax, (x + 20.25, 69.65), (x + 23.75, 69.65), color=GREEN)
    route(ax, (86, 73.95), (86, 75.35), (14, 75.35), (14, 73.95), color="#116650", linestyle="--")
    note(ax, 94, 77.75, "下一仿真步回读本机状态", color="#116650", align="right")

    panel(ax, 1, 33.5, 98, 21, "Zynq PS · 额外纠偏与命令传输", "#F2F7FC")
    for x, title, detail in (
        (4, "窗口内采样", "经 RPC 取各机状态和采样时间"),
        (28, "成组选机（见图 13）", "根据已登记需求和已接收的命令选机"),
        (52, "取得设备后构造输入", "只给选中飞机生成参考和 237 维特征"),
        (76, "换算并发回命令", "推力换成油门\n附飞机名、序号和采样戳"),
    ):
        box(ax, x, 37.1, 20, 10.2, title, detail)
    route(ax, (24.22, 42.2), (27.78, 42.2))
    route(ax, (48.22, 42.2), (51.78, 42.2))
    route(ax, (14, 65.4), (14, 57.4), (1.65, 57.4), (1.65, 42.2), (3.85, 42.2))
    note(ax, 15.3, 59.7, "RPC 取状态", color=BLUE)
    route(ax, (86, 47.55), (86, 59), (62, 59), (62, 65.35))
    note(ax, 92.5, 59, "RPC 发命令", color=BLUE, align="center")

    panel(ax, 1, 14.3, 98, 17.8, "Zynq PS 管理设备交接 · Zynq PL 的共享 DPU 执行推理", "#F6F8FB")
    box(ax, 4, 16.8, 20, 9.3, "板端定时发布后台任务", "实验中按冻结清单陆续到达", AMBER, LIGHT_ORANGE)
    box(ax, 28, 16.8, 20, 9.3, "后台队列与留位", "按后台期限排序，和纠偏共用设备", AMBER, LIGHT_ORANGE)
    box(ax, 52, 16.8, 20, 9.3, "整网 DNN 推理", "每次执行一条，调用返回即交还设备")
    box(ax, 76, 16.8, 20, 9.3, "返回推力和角速度", "只将纠偏结果送回 PS 的命令路径")
    route(ax, (24.23, 21.45), (27.77, 21.45), color=AMBER)
    route(ax, (48.23, 21.45), (51.77, 21.45), color=AMBER)
    route(ax, (62, 36.9), (62, 26.3))
    route(ax, (72.23, 21.45), (75.77, 21.45))
    route(ax, (86, 26.3), (86, 36.85))

    note(ax, 4, 9.8, "飞行核验：配对板端发送和飞控采用，再看逐机轨迹、过门净空及接触。", color=INK, size=8.45)
    note(ax, 4, 6.6, "系统核验：分别记录 DPU 忙时、后台排队／超期、纠偏跳过以及实际采用时延。", color=INK, size=8.45)
    note(ax, 4, 3.4, "运行范围：三机连续后台队列试验，中央纠偏采用固定模型，基础控制运行在 Windows 主机 CPU 上。")
    return fig


def scheduling():
    fig, ax = canvas("一次纠偏窗口里，PS 怎样选机并安排 DPU", 170)
    panel(ax, 1, 18.6, 32, 80, "A  选谁 · 成组派发", "#F1F6FB")
    panel(ax, 34, 18.6, 32, 80, "B  谁先算 · 设备交接", "#FFF9EC")
    panel(ax, 67, 18.6, 32, 80, "C  怎样执行并核验命令", "#F1F8F5")

    columns = (
        (3, BLUE, LIGHT_BLUE, (
            ("到达一个纠偏窗口", "试验名义时刻：0、125、250 ms\nPS 逐架取状态和采样时间"),
            ("首窗确定谁需要帮助", "沿偏离方向的横向速度 ≥ 0.70 m/s\n进入预先校准的一条／两条需求"),
            ("看这次可以给谁", "按首条和补更的合法窗口筛选\n记未开始、等第二条或已完成"),
            ("向后看完剩余几个窗口", "为每个当前人选试排后续机会\n优先选能凑齐最多整组纠偏的安排"),
            ("选出本窗对象", "同分先看最早期限，再看是否已开始\n之后按固定编号；无人可选则推进窗口"),
        )),
        (36, AMBER, LIGHT_ORANGE, (
            ("实验后台任务到时进入队列", "已经发布的任务按最早截止时间排\n未到达的任务等其发布后才计入"),
            ("看看后台现在开跑会不会挡住纠偏", "窗口起点后 25.5 ms 是设备最晚交接线\n计算口径：30 ms 减去 4.5 ms 预留"),
            ("可能挡住时，再试排后台", "按名义就绪 22 ms ＋交还设备预算 2.1 ms\n续加当前已发布后台任务各自的耗时预算"),
            ("后台仍赶得上 → 暂缓启动", "已发布后台任务有任一预测超期\n则继续按后台顺序运行"),
            ("纠偏等待可用设备", "名义 22 ms 开始等在途推理结束\n超过最晚启动时刻就跳过本次纠偏"),
        )),
        (69, GREEN, LIGHT_GREEN, (
            ("拿到设备后检查剩余时间", "预算够才生成 237 维输入并跑 ID 11\n调用返回就将设备交回后台"),
            ("PS 换算控制结果并发送", "推理成功且无饱和，发送时仍在期限内\nRPC 提交角速度、油门及命令标识"),
            ("AirSim 接收并由飞控择机采用", "核对序号、指令范围及样本年龄 < 55 ms\n采用后角速度命令优先约 20 ms"),
            ("记下接收与实际采用两套记录", "在线按 RPC 接收更新纠偏进度\n实验复核飞控实际采用及 30 ms 目标"),
            ("失败分支 · 继续本地控制", "设备来不及、结果异常或命令过期\n下一窗口继续按进度选择"),
        )),
    )
    for x, color, fill, rows in columns:
        for i, (title, detail) in enumerate(rows):
            y = 82 - i * 14.9
            box(ax, x, y, 28, 10.2, title, detail, color, fill)
            if i < (3 if x == 69 else 4):
                route(ax, (x + 14, y - .15), (x + 14, y - 4.5), color=color)

    route(ax, (31.22, 27.5), (35.75, 27.5), color=BLUE)
    route(ax, (64.22, 27.5), (66.5, 27.5), (66.5, 87.1), (68.75, 87.1), color=AMBER)
    note(ax, 2, 14.8, "当前三机设置：A 只在首窗起步，可在第 2 或第 3 窗补；B 在第 1 或第 2 窗起步，只在第 3 窗补；C 在第 2 或第 3 窗发一次。", color=INK)
    note(ax, 2, 10.2, "例如先给 A 后，本窗若再给 B，末窗只够补一架。若本窗补完 A，末窗还可给 C，三次推理能完成两套纠偏。", color=INK)
    note(ax, 2, 5.6, "选机把后续名义窗口作为可用机会来估计。每个窗口能否兑现仍取决于实际后台、取设备时刻和飞控采用。")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    setup_font()
    save(overview(), output, "12_onboard_framework_zh")
    save(scheduling(), output, "13_onboard_scheduler_zh")
