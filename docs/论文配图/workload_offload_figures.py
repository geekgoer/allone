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


def arrow(ax, start, end, *, color=MUTED, width=1.2, style="-|>") -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=11,
            linewidth=width,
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
    fig, ax = plt.subplots(figsize=(190 / 25.4, 118 / 25.4), layout="constrained")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.suptitle("基础控制从共享链路移到每架飞机后，DPU 只处理额外纠偏", fontsize=12.8, weight="bold")

    panel(ax, 1.0, 5.0, 47.5, 88.0, "A  旧方案：每次更新都走中央链路", "#FFF9F3")
    panel(ax, 51.5, 5.0, 47.5, 88.0, "B  当前方案：日常控制留在本地", "#F3FAF7")

    for x, label in zip((4.5, 19.5, 36.5), ("无人机 1", "无人机 2", "无人机 N")):
        rounded_box(ax, x, 77.5, 8.0, 7.0, label, "每周期发布", edge=ORANGE, title_size=7.5, detail_size=6.4)
        arrow(ax, (x + 4.0, 77.3), (24.7, 69.8), color=ORANGE, width=1.0)
    rounded_box(
        ax, 13.7, 60.5, 22.0, 9.0, "跨机状态读取（RPC）", "代表性旧日志曾观测 36.66 ms",
        edge=ORANGE, face=LIGHT_ORANGE,
    )
    rounded_box(ax, 13.7, 46.7, 22.0, 8.5, "PS 构造参考与 237D 输入", "所有飞机都要经过", edge=BLUE, face=LIGHT_BLUE)
    rounded_box(ax, 13.7, 32.7, 22.0, 8.5, "共享 DPU 串行推理", "多架飞机的任务在同一设备排队", edge=RED, face="#FCEDE8")
    rounded_box(
        ax, 13.7, 18.7, 22.0, 8.5, "命令 RPC 与飞控采用", "另有确认返回 38—39 ms 的旧样本",
        edge=ORANGE, face=LIGHT_ORANGE,
    )
    for y1, y2 in ((60.3, 55.4), (46.5, 41.4), (32.5, 27.4)):
        arrow(ax, (24.7, y1), (24.7, y2), color=RED if y1 == 46.5 else MUTED)
    ax.text(
        24.7, 10.4,
        "日常跟踪和紧急纠偏共用整条路径\n上一批还没完成，下一周期的任务可能已经到达",
        ha="center", va="center", color=RED, fontsize=8.3, weight="bold",
    )

    for label, x in zip(("无人机 1", "无人机 2", "无人机 N"), (54.5, 68.0, 81.5)):
        rounded_box(ax, x, 77.5, 10.5, 7.0, label, "读取本机状态", edge=GREEN, title_size=7.7, detail_size=6.4)
        rounded_box(
            ax, x, 63.5, 10.5, 8.2, "本地基础控制", "约 20 ms 更新\n速度／高度／航向",
            edge=GREEN, face=LIGHT_GREEN, title_size=7.2, detail_size=6.0,
        )
        rounded_box(ax, x, 50.0, 10.5, 7.2, "SimpleFlight", "姿态与电机", edge=GREEN, title_size=7.2, detail_size=6.1)
        arrow(ax, (x + 5.25, 77.3), (x + 5.25, 71.9), color=GREEN)
        arrow(ax, (x + 5.25, 63.3), (x + 5.25, 57.4), color=GREEN)
    ax.text(73.2, 44.7, "日常更新不经过 PS、网线或 DPU", ha="center", va="center", color=GREEN, fontsize=8.2, weight="bold")

    rounded_box(
        ax, 54.5, 27.5, 18.5, 8.2, "PS 选择需要纠偏的飞机", "只为被选中的飞机准备 237D",
        edge=BLUE, face=LIGHT_BLUE, title_size=7.7, detail_size=6.4,
    )
    rounded_box(ax, 77.5, 27.5, 14.0, 8.2, "共享 DPU", "执行 DNN 纠偏", edge=RED, face="#FCEDE8", title_size=8.0, detail_size=6.5)
    rounded_box(
        ax, 54.5, 14.0, 18.5, 7.2, "普通 DPU 请求", "其他飞机或较不紧急的任务",
        edge=ORANGE, face=LIGHT_ORANGE, title_size=7.7, detail_size=6.4,
    )
    rounded_box(ax, 77.5, 14.0, 14.0, 7.2, "调度与留位", "决定谁先运行", edge=PURPLE, face="#F6EFF7", title_size=7.9, detail_size=6.4)
    arrow(ax, (73.2, 31.6), (77.3, 31.6), color=BLUE)
    arrow(ax, (73.2, 17.6), (77.3, 17.6), color=ORANGE)
    arrow(ax, (84.5, 21.4), (84.5, 27.3), color=PURPLE)
    arrow(ax, (77.3, 32.0), (73.2, 49.8), color=BLUE)

    fig.text(
        0.5, 0.015,
        "机制示意，不按面积表示计算量。36.66 ms 与 38—39 ms 来自不同诊断点，不能相加成一条请求的端到端时延。",
        ha="center", va="bottom", fontsize=7.5, color=MUTED,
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
