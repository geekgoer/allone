# 路线 B 论文配图

图内用英文，以下是组会讲解和图注。SVG 保留可编辑文字，PDF 用于排版，PNG 为 300 dpi 的预览。图采用通用稿件版式。

| 图 | 讲什么 | 文件 |
| --- | --- | --- |
| 1 整体框架 | AirSim 内每架飞机自己维持基础飞行。Zynq PS 根据飞行状态和纠偏序列选机，随后检查 DPU 的留位能否与后台期限共存。真板 DPU 算出的额外修正经 RPC 回到飞控。 | [PDF](01_framework.pdf) · [SVG](01_framework.svg) · [PNG](01_framework.png) |
| 2 纠偏的时机和条数 | 左边是早一点和快到门时各发一条的配对净空增益，点是单次配对，线是中位数。右边固定初态和模型，分别给零条、只早发、只晚发、前后都发，点是单场净空，顶部数字是无接触过门数。 | [PDF](02_phase_and_followup.pdf) · [SVG](02_phase_and_followup.svg) · [PNG](02_phase_and_followup.png) |
| 3 成组派发和状态选机 | 上半图三条命令都按时采用，EDF 与成组派发的过门数不同。下半图 A 已能靠本地正常飞行，在线方案把两个机会交给 B，另一个给 C。用的是 50 场到达试验中预定的第一轮，完整统计见工程框架。 | [PDF](03_sequence_scheduling.pdf) · [SVG](03_sequence_scheduling.svg) · [PNG](03_sequence_scheduling.png) |
| 4 DPU 交接 | 37 ms 后台期限的首轮原始板端记录。横轴用板端时钟，色条画的是 DPU 实际执行区间。只按设备用完的时刻交接时，后台先于自己的期限结束，第三次纠偏也由飞控按时采用。 | [PDF](04_device_handoff.pdf) · [SVG](04_device_handoff.svg) · [PNG](04_device_handoff.png) |
| 5 连续队列闭环 | 左图为过门架次除以每种方法的总架次，右图为后台超期数除以该方法的后台任务数。各点是对应负载档位全部可比区组的汇总，图中注明区组数量。 | [PDF](05_continuous_queue.pdf) · [SVG](05_continuous_queue.svg) · [PNG](05_continuous_queue.png) |

图 2 的两组子图来自不同的试验。左图有 12 个可比飞机三元组，每个点使用立即采用臂减纯机载臂的门边净空，显示原始差值。右图有 16 场，空窗阈值和过门结果沿用原试验。图 3 与图 4 用特定试次解释机制，汇总数字和适用条件见[工程框架](../工程Framework.md)和[研究发现与证据](../../controller_architecture_study/docs/Route-B论文研究发现与证据.md)。

[figure_data.json](figure_data.json) 保存入图数值、原始路径和 SHA-256。[绘图源码](render_figures.py)既能从原日志抽取，也能直接使用图表数据复画。在仓库根目录执行下面的命令，新目录保存复画结果。

```powershell
python 'docs/论文配图/render_figures.py' --data 'docs/论文配图/figure_data.json' --output '.tmp/route_b_figures'
```
