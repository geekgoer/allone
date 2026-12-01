# 路线 B 论文配图

图 1–9 使用英文，图 10–13 使用中文。以下是组会讲解和图注。SVG 保留可编辑文字，PDF 用于排版，PNG 为 300 dpi 的预览。图采用通用稿件版式。

| 图 | 讲什么 | 文件 |
| --- | --- | --- |
| 1 整体框架 | AirSim 内每架飞机自己维持基础飞行。Zynq PS 根据飞行状态和纠偏序列选机，随后检查 DPU 的留位能否与后台期限共存。真板 DPU 算出的额外修正经 RPC 回到飞控。 | [PDF](01_framework.pdf) · [SVG](01_framework.svg) · [PNG](01_framework.png) |
| 2 纠偏的时机和条数 | 左边是早一点和快到门时各发一条的配对净空增益，点是单次配对，线是中位数。右边固定初态和模型，分别给零条、只早发、只晚发、前后都发，点是单场净空，顶部数字是无接触过门数。 | [PDF](02_phase_and_followup.pdf) · [SVG](02_phase_and_followup.svg) · [PNG](02_phase_and_followup.png) |
| 3 成组派发和状态选机 | 上半图三架均受横向扰动，最早期限优先和成组派发分别过门一架、两架。下半图只撤掉 A 的扰动，B、C 仍受扰。原固定表仍发给 A、A、C，在线按期限派发和成组派发都改发给 B、C、B。四行共用同一纠偏模型和留位规则。图中取 50 场到达试验中预定的第一轮，完整统计见工程框架。 | [PDF](03_sequence_scheduling.pdf) · [SVG](03_sequence_scheduling.svg) · [PNG](03_sequence_scheduling.png) |
| 4 DPU 交接 | 37 ms 后台期限的首轮原始板端记录。横轴用板端时钟，色条画的是 DPU 实际执行区间。只按设备用完的时刻交接时，后台先于自己的期限结束，第三次纠偏也由飞控按时采用。 | [PDF](04_device_handoff.pdf) · [SVG](04_device_handoff.svg) · [PNG](04_device_handoff.png) |
| 5 连续队列闭环 | 左图为过门架次除以每种方法的总架次，右图为后台超期数除以该方法的后台任务数。各点是对应负载档位全部可比区组的汇总，图中注明区组数量。 | [PDF](05_continuous_queue.pdf) · [SVG](05_continuous_queue.svg) · [PNG](05_continuous_queue.png) |
| 6 实测轨迹与逐机净空 | 中负载第 1 组的三架飞机怎样接近第三道门。符号标出飞控实际采用纠偏的位置。下右图展示六组中每架飞机的配对净空变化。 | [PDF](06_trajectory_comparison.pdf) · [SVG](06_trajectory_comparison.svg) · [PNG](06_trajectory_comparison.png) |
| 7 DPU 执行与后台积压 | 固定高负载第 1 组的后台发布时间、期限和算子。上图显示真实 DPU 推理时间，下图显示有多少已发布的后台任务还没派发。 | [PDF](07_dpu_workload_timeline.pdf) · [SVG](07_dpu_workload_timeline.svg) · [PNG](07_dpu_workload_timeline.png) |
| 8 纯板端 DPU 基准 | 只看设备，扫描长后台何时到达。左图看纠偏能否在给定预算内完成，右图看这道保护给后台增加多少完成延迟。 | [PDF](08_device_only_benchmark.pdf) · [SVG](08_device_only_benchmark.svg) · [PNG](08_device_only_benchmark.png) |
| 9 后台排队尾延迟 | 横轴是从发布到派发的等待，纵轴是在这个时间内轮到的后台任务比例。三档横轴范围不同。 | [PDF](09_queue_wait_distribution.pdf) · [SVG](09_queue_wait_distribution.svg) · [PNG](09_queue_wait_distribution.png) |
| 10 卸载前后工作量 | 左侧画旧版路线 B 的周期控制、PS 在线规划、共享日历锁和 DPU 就绪任务。右侧画本地基础控制和中央额外纠偏。取锁个例与代码出处见[组会图解](../1202组会汇报.md#41-卸载前后工作量到底去了哪里)。 | [PDF](10_workload_offload_architecture.pdf) · [SVG](10_workload_offload_architecture.svg) · [PNG](10_workload_offload_architecture.png) |
| 11 排队机制时间轴 | 中文组会示意图。左边用 20 ms 发布与 36.66 ms 状态 RPC 解释跨周期等待；右边说明本地更新绕过 DPU，以及普通长推理如何挡住纠偏、最晚启动留位如何处理。 | [PDF](11_queue_mechanism_before_after.pdf) · [SVG](11_queue_mechanism_before_after.svg) · [PNG](11_queue_mechanism_before_after.png) |
| 12 当前机载框架 | 从实验准备到闭环核验，标出 Windows 本地控制、Zynq PS 和 DPU 各自的工作。 | [PDF](12_onboard_framework_zh.pdf) · [SVG](12_onboard_framework_zh.svg) · [PNG](12_onboard_framework_zh.png) |
| 13 当前在线调度 | 展开首窗需求判定、按序列选机、后台让位、DPU 交还与 AirSim 实际采用核验。 | [PDF](13_onboard_scheduler_zh.pdf) · [SVG](13_onboard_scheduler_zh.svg) · [PNG](13_onboard_scheduler_zh.png) |

图 2 的两组子图来自不同的试验。左图有 12 个可比飞机三元组，每个点使用立即采用臂减纯机载臂的门边净空，显示原始差值。右图有 16 场，空窗阈值和过门结果沿用原试验。图 3 与图 4 用特定试次解释机制，汇总数字和适用条件见[工程框架](../工程Framework.md)和[研究发现与证据](../../controller_architecture_study/docs/Route-B论文研究发现与证据.md)。

### 轨迹与系统图怎样读

- **图 6。** A–C 是 AirSim 的实际水平轨迹，以第三门的中心坐标为原点，纵轴正方向指向该架飞机在这个试验中偏离的外侧。着色区是净空评估区在图中显示的部分，水平点线为根据门宽和机体外廓估计的横向边界，竖线标记门平面。日志在接触后仍可能记录轨迹，图保留了这段记录。D 图是同留位下成组减 EDF 的净空差，按原有横向及高度中最紧的一维计算。圆、方、三角表示低、中、高负载，短竖线是逐机中位数。A、B、C 的中位变化分别为 **+0.77、−2.66、+1.81 mm**。同一个例子里，C 从 **−1.40 mm** 变为 **+2.00 mm**，B 的余量变小，能解释这次机会重新分给谁。
- **图 7。** 横轴是板端同一只单调时钟。浅蓝绿区域标出名义纠偏就绪到交付期限的时间。DPU 忙时按 305 ms 内的真实推理区间计算，等待数只含已发布、尚未派发的后台任务。到 305 ms 还没结束的后台依然继续执行。这一组在按任务边界交接时 DPU 忙时为 **97.2%**、三个窗口都未执行纠偏。加留位后忙时为 **96.1%**，三个窗口都执行了纠偏，同时排队更长。
- **图 8。** 这是独立于 AirSim 的真实 Zynq 基准。图用长模型 ID 6 的 420 条运行，每个相位含 20 次配对、每次三种调度。左图用实测的纠偏推理结束时刻加 2.5 ms 后续预留判定是否按时。右图以任务边界法为基准，线是配对延迟的中位数，阴影是四分位区间。长任务 20 ms 到达时，边界法 **0/20** 通过时序检查，两种留位均为 **20/20**。长任务 12 ms 到达时，三种都可通过；按最晚启动留位比从纠偏就绪时刻开始留位少约 **11.32 ms** 后台延迟。
- **图 9。** 这张图只读取后台发布与派发时戳，每个方法在三档分别有 33、53、81 个后台任务。点线与实线接近时，表示 EDF 加留位和成组加留位的后台等待分布接近。中档二者 P95 是 **6.18、6.14 ms**，高档成组加留位为 **47.11 ms**，无留位成组为 **36.99 ms**。横线辅助读取 P95。

![第三门前的三架飞机实测轨迹及逐机净空变化](06_trajectory_comparison.png)

![相同高负载下的 DPU 执行时间与后台积压](07_dpu_workload_timeline.png)

[figure_data.json](figure_data.json) 保存入图数值、原始路径和 SHA-256。[绘图源码](render_figures.py)既能从原日志抽取，也能直接使用图表数据复画。在仓库根目录执行下面的命令，新目录保存复画结果。

```powershell
python 'docs/论文配图/render_figures.py' --data 'docs/论文配图/figure_data.json' --output '.tmp/route_b_figures'
```

图 10–11 按源码与报告解释运行机制。图 10 引用一次旧版十二机派发的剩余时间和实测取锁等待。图 11 的 RPC、推理以及留位数字来自组会报告链接的多次历史诊断和设备试验，各数字适用于自己的测段。复画命令如下：

```powershell
python 'docs/论文配图/workload_offload_figures.py' --output 'docs/论文配图'
```

### 当前机载框架怎样读

图 12–13 对应三机连续后台队列原型。20 ms 是名义本地控制周期，0、125、250 ms 是中央纠偏机会，30 ms 是每窗采用目标。后台按试验设置单独生成并占用真实 DPU。图 13 各列从上往下读，右列底部说明各类失败后本地控制怎样继续。设备预算和飞控采用口径见[工程框架图解](../工程Framework.md#完整中文框架图)。

```powershell
python 'docs/论文配图/onboard_framework_figures.py' --output '.tmp/route_b_framework_figures'
```
