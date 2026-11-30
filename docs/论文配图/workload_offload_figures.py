"""Draw Chinese mechanism diagrams for the Route-B workload split.

The figures are explanatory diagrams, not reconstructed execution traces.
Numbers are copied from reports cited in docs/1202组会汇报.md and are never
added together as one end-to-end latency.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


INK = "#172B3A"
MUTED = "#526777"
EDGE = "#B9C8D3"
BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#E69F00"
RED = "#D55E00"
PURPLE = "#9C5D9E"
LIGHT_BLUE = "#EAF3F8"
LIGHT_GREEN = "#E8F5EF"
LIGHT_ORANGE = "#FFF4DB"


def setup_font() -> None:
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(font_path)
        family = font_manager.FontProperties(fname=font_path).get_name()
    else:
        family = "DejaVu Sans"
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 9.2,
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "route-b-workload-offload",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    detail: str = "",
    *,
    edge: str = BLUE,
    face: str = "white",
    title_size: float = 9.0,
    detail_size: float = 7.5,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.18,rounding_size=0.65",
            linewidth=1.1,
            edgecolor=edge,
            facecolor=face,
        )
    )
    ax.text(
        x + w / 2,
        y + h * (0.64 if detail else 0.50),
        title,
        ha="center",
        va="center",
        color=INK,
        fontsize=title_size,
        weight="bold",
    )
    if detail:
        ax.text(
            x + w / 2,
            y + h * 0.27,
            detail,
            ha="center",
            va="center",
            color=MUTED,
            fontsize=detail_size,
            linespacing=1.25,
        )


def arrow(ax, start, end, *, color=MUTED, width=1.2, linestyle="-") -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=width,
            linestyle=linestyle,
            color=color,
            shrinkA=2,
            shrinkB=2,
        )
    )


def panel(ax, x: float, y: float, w: float, h: float, title: str, face: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.25,rounding_size=0.9",
            linewidth=0.9,
            edgecolor=EDGE,
            facecolor=face,
        )
    )
    ax.text(x + 1.2, y + h - 2.0, title, ha="left", va="top", color=INK, fontsize=10.4, weight="bold")


def architecture_figure():
    fig, ax = plt.subplots(figsize=(225 / 25.4, 139 / 25.4))
    fig.subplots_adjust(left=.012, right=.988, bottom=.05, top=.92)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.suptitle("路线 B 的工作量分工与在线调度", fontsize=15, weight="bold", y=.975)
    panel(ax, 1, 4, 60, 94, "A  旧版路线 B · Zynq 集中控制＋在线改配置", "#F6F8FB")
    panel(ax, 63, 4, 36, 94, "B  本地控制＋共享 DPU 额外纠偏", "#F3FAF7")

    ax.text(4, 87.5, "Zynq CPU（PS） · 每周期控制", color=BLUE, weight="bold", fontsize=8.7)
    ax.text(35.7, 87.5, "Zynq CPU（PS） · 独立规划线程", color=PURPLE, weight="bold", fontsize=8.7)
    control = [
        (75, "按周期发布 → 每机采样", "向 AirSim 读状态和碰撞信息（RPC）"),
        (63, "估算这次命令最晚何时要生效", "结合旧命令保持时间、周期和样本年龄"),
        (51, "准备 237 维 DNN 输入", "按各自期限登记输入已就绪的任务"),
    ]
    planner = [
        (75, "读取全组日历快照", "复制各机观测、在途任务和期限"),
        (63, "诊断瓶颈并试调 T、c、σ", "试改周期、模型或顺序，再检查全组"),
        (51, "提交前再核对", "检查日历及控制版本、期限和发布时间"),
    ]
    for x, w, nodes, color, fill in (
        (4, 25, control, BLUE, LIGHT_BLUE),
        (35.5, 22.8, planner, PURPLE, "#F6EFF7"),
    ):
        for y, title, detail in nodes:
            rounded_box(ax, x, y, w, 8.5, title, detail, edge=color, face=fill)
            if y > 51:
                arrow(ax, (x + w / 2, y - .1), (x + w / 2, y - 3.4), color=color)

    # The planner reads/writes calendar state. Only prepared control jobs enter the ready set.
    rounded_box(ax, 4, 35.7, 54.3, 10.4, "同一份任务日历和同一把锁",
                "各机就绪控制任务（期限有紧有松）在同一集合，默认取最早到期的任务",
                edge=RED, face="#FFF3E9", title_size=10.1, detail_size=8.0)
    arrow(ax, (16.5, 50.7), (16.5, 46.3), color=BLUE)
    arrow(ax, (46.9, 50.7), (46.9, 46.3), color=PURPLE, linestyle="--")
    ax.text(48.4, 48.6, "通过才写回", va="center", color=PURPLE, fontsize=7.2)
    ax.plot([30, 32.3, 32.3], [46.3, 46.3, 79.3], color=PURPLE, ls="--", lw=1.1)
    arrow(ax, (32.3, 79.3), (35.35, 79.3), color=PURPLE, linestyle="--")

    rounded_box(ax, 4, 22.8, 25, 8, "派发检查 → 共享 DPU", "取日历锁再选任务／模型，整次推理运行",
                edge=BLUE, face=LIGHT_BLUE)
    rounded_box(ax, 34.3, 22.8, 24, 8, "PS 下发 → AirSim 飞控", "推理后也查日历，换算和发送命令",
                edge=BLUE, face=LIGHT_BLUE)
    arrow(ax, (16.5, 35.5), (16.5, 31), color=BLUE)
    arrow(ax, (29.2, 26.8), (34.1, 26.8), color=BLUE)
    rounded_box(ax, 4, 7.8, 54.3, 10.1, "十二机实测 · 一次派发等锁已用完剩余时间",
                "离期限还剩 8.54 ms，取锁耗时 10.23 ms。规划快照在这段时间内构建。",
                edge=RED, face="#FFF3E9", title_size=9.5, detail_size=7.9)

    ax.text(66, 87.5, "Windows AirSim · 每架虚拟飞机", color=GREEN, weight="bold", fontsize=8.7)
    rounded_box(ax, 67, 75, 25.8, 8.5, "本地读状态并跟踪路线", "约每 20 ms 算速度、高度、航向目标",
                edge=GREEN, face=LIGHT_GREEN)
    rounded_box(ax, 67, 63, 25.8, 8, "飞控选择目标并执行", "有效的 DNN 命令可短时优先",
                edge=GREEN, face=LIGHT_GREEN)
    arrow(ax, (79.9, 74.8), (79.9, 71.2), color=GREEN)
    ax.hlines(59, 65.6, 97.4, colors=EDGE, linewidth=.75)
    ax.text(67, 55.2, "Zynq · 额外纠偏通道", color=BLUE, weight="bold", fontsize=8.7)
    rounded_box(ax, 67, 42, 25.8, 8.5, "PS 采样和选机", "RPC 取状态，给选中的飞机准备 237 维输入",
                edge=BLUE, face=LIGHT_BLUE)
    rounded_box(ax, 67, 29, 16, 8.5, "安排纠偏与留位", "看后续纠偏和后台期限",
                edge=BLUE, face=LIGHT_BLUE, title_size=8.4)
    rounded_box(ax, 86.3, 29, 10.5, 8.5, "实验后台", "额外推理请求", edge="#946600", face=LIGHT_ORANGE,
                title_size=8.3, detail_size=7.0)
    rounded_box(ax, 67, 16, 25.8, 8.5, "共享 DPU", "执行额外纠偏和实验后台推理",
                edge=BLUE, face=LIGHT_BLUE)
    arrow(ax, (75, 41.8), (75, 37.7), color=BLUE)
    arrow(ax, (86.1, 33.25), (83.2, 33.25), color="#946600")
    arrow(ax, (75, 28.8), (75, 24.7), color=BLUE)
    ax.plot([93, 97.8, 97.8], [20.25, 20.25, 67], color=BLUE, lw=1.15)
    arrow(ax, (97.8, 67), (93.1, 67), color=BLUE)
    ax.text(96.2, 48.9, "PS 将纠偏发回", color=BLUE, fontsize=7.1, rotation=90, ha="center", va="center")
    ax.text(66.8, 8.9, "基础更新直接交本机飞控，绕开共享链路。", color="#0C6C54", fontsize=7.8, weight="bold")

    fig.text(
        .5, .022,
        "流程示意。紫色虚线表示读取／写入日历。右图的本地控制运行在 Windows 主机 CPU 上。",
        ha="center", va="bottom", fontsize=8.0, color=MUTED,
    )
    return fig


def timeline_figure():
    fig, (left, right) = plt.subplots(1, 2, figsize=(190 / 25.4, 112 / 25.4))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.80, bottom=0.24, wspace=0.34)
    fig.suptitle("为什么旧方案容易排队，以及当前方案怎样把排队限制在额外纠偏上", fontsize=12.8, weight="bold", y=0.96)

    left.set_title("A  旧方案：慢阶段跨过下一周期", loc="left", weight="bold")
    left.set_xlim(-2, 82)
    left.set_ylim(-0.7, 3.75)
    left.set_xlabel("相对时间（ms）")
    left.set_yticks([2.9, 1.85, 0.75])
    left.set_yticklabels(["周期发布", "状态读取", "中央后续处理"])
    left.grid(axis="x", color="#DDE5EA", linewidth=0.7)
    for t in (0, 20, 40, 60, 80):
        left.axvline(t, color=GREEN if t else MUTED, linestyle="--", linewidth=0.9, zorder=0)
        if t < 80:
            left.scatter(t, 2.9, marker="v", s=45, color=GREEN, zorder=3)
            left.text(t + 0.8, 3.16, f"第 {t // 20 + 1} 轮", fontsize=6.6, color=GREEN)
    left.barh(1.85, 36.66, left=0, height=0.42, color=ORANGE, edgecolor=INK)
    left.text(18.33, 1.85, "状态 RPC：36.66 ms", ha="center", va="center", fontsize=7.2, color=INK)
    left.add_patch(Rectangle((20, 2.55), 16.66, 0.50, facecolor="#FCEDE8", edgecolor=RED, hatch="///", linewidth=0.9))
    left.text(28.33, 2.80, "下一轮已发布，前一请求未返回", ha="center", va="center", fontsize=6.2, color=RED)
    left.barh(0.75, 9.0, left=37.5, height=0.38, color=BLUE, edgecolor=INK)
    left.barh(0.75, 8.0, left=46.5, height=0.38, color=RED, edgecolor=INK)
    left.barh(0.75, 10.0, left=54.5, height=0.38, color=ORANGE, edgecolor=INK)
    left.text(42.0, 0.75, "准备", ha="center", va="center", fontsize=7.0, color="white", weight="bold")
    left.text(50.5, 0.75, "DPU", ha="center", va="center", fontsize=7.0, color="white", weight="bold")
    left.text(59.5, 0.75, "下发／确认", ha="center", va="center", fontsize=6.5, color=INK)
    for spine in ("top", "right", "left"):
        left.spines[spine].set_visible(False)
    left.tick_params(axis="y", length=0)

    right.set_title("B  当前方案：基础更新绕过 DPU", loc="left", weight="bold")
    right.set_xlim(-2, 82)
    right.set_ylim(-0.7, 4.25)
    right.set_xlabel("相对时间（ms）")
    right.set_yticks([3.5, 2.45, 1.35, 0.25])
    right.set_yticklabels(["本地更新", "无留位", "纠偏预留", "普通任务"])
    right.grid(axis="x", color="#DDE5EA", linewidth=0.7)
    for t in (0, 20, 40, 60, 80):
        right.axvline(t, color=GREEN, linestyle=":", linewidth=0.8, zorder=0)
        if t < 80:
            right.barh(3.5, 2.3, left=t, height=0.32, color=GREEN, edgecolor=GREEN)
    right.text(40, 3.86, "约每 20 ms 本地更新，不进入 DPU 队列", ha="center", fontsize=7.2, color=GREEN, weight="bold")
    right.barh(2.45, 11.9, left=20.0, height=0.42, color=ORANGE, edgecolor=INK)
    right.text(25.95, 2.45, "20→31.9", ha="center", va="center", fontsize=6.1, color=INK)
    right.text(19.5, 2.76, "普通长推理", ha="left", va="center", fontsize=6.8, color=INK)
    right.axvline(30, color=RED, linestyle="--", linewidth=1.3)
    right.text(31.5, 3.02, "30 ms 交付线", ha="center", va="bottom", fontsize=6.8, color=RED)
    right.scatter(30, 2.45, marker="x", s=70, linewidth=2.0, color=RED, zorder=4)
    right.text(36.0, 2.45, "急纠偏来不及", va="center", fontsize=6.9, color=RED, weight="bold")
    right.barh(1.35, 4.5, left=25.5, height=0.42, color=BLUE, edgecolor=INK, hatch="//")
    right.text(27.75, 1.02, "完整预留 4.5 ms", ha="center", va="center", fontsize=6.5, color=BLUE)
    right.axvline(25.5, ymin=0.30, ymax=0.55, color=BLUE, linestyle="--", linewidth=1.1)
    right.text(25.5, 1.82, "最晚 25.5 ms 启动", ha="center", fontsize=6.8, color=BLUE)
    right.scatter(30, 1.35, marker="o", s=50, facecolor=GREEN, edgecolor=INK, zorder=4)
    right.text(35.0, 1.35, "纠偏按时", va="center", fontsize=7.0, color=GREEN, weight="bold")
    right.barh(0.25, 11.9, left=30.0, height=0.42, color=ORANGE, edgecolor=INK)
    right.text(43.5, 0.25, "普通任务延后，并未删除", ha="left", va="center", fontsize=6.8, color=INK)
    right.annotate("", xy=(30.0, 0.57), xytext=(20.0, 0.57), arrowprops={"arrowstyle": "<->", "color": ORANGE, "linewidth": 1.1})
    right.text(25.0, 0.68, "用等待换关键窗口", ha="center", fontsize=6.8, color=ORANGE)
    for spine in ("top", "right", "left"):
        right.spines[spine].set_visible(False)
    right.tick_params(axis="y", length=0)
    fig.text(
        0.27, 0.055,
        "左：蓝、红、橙三段只表示后面还有工作，并非一条真实 trace。\n"
        "DPU 服务随模型约 1.32—11.77 ms；38—39 ms 是另一组旧确认样本。",
        ha="center", va="bottom", fontsize=6.9, color=MUTED, linespacing=1.25,
    )
    fig.text(
        0.76, 0.055,
        "右：20、25.5、30、31.9 ms 来自留位实验的机制例子。\n"
        "绿色短条只表示周期性本地更新，不按微秒级执行时间绘制。",
        ha="center", va="bottom", fontsize=6.9, color=MUTED, linespacing=1.25,
    )
    return fig


def save(fig, output: Path, stem: str) -> None:
    for extension in ("svg", "pdf", "png"):
        path = output / f"{stem}.{extension}"
        metadata = None
        if extension == "svg":
            metadata = {"Date": None, "Description": "Route B workload-offload mechanism diagram"}
        elif extension == "pdf":
            metadata = {"CreationDate": None, "Title": "Route B workload-offload mechanism diagram"}
        fig.savefig(path, dpi=300, metadata=metadata)
        if extension == "svg":
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup_font()
    save(architecture_figure(), args.output, "10_workload_offload_architecture")
    save(timeline_figure(), args.output, "11_queue_mechanism_before_after")


if __name__ == "__main__":
    main()
