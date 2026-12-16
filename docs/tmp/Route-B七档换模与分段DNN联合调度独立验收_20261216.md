# Route B｜七档换模和分段 DNN 独立验收

中央 PS 调度使用原始 237 维输入，控制命令由同一块 Zynq DPU 生成。本轮分开验证同一笔计算给谁、少一次贵推理能否换成两次便宜反馈，以及长推理能否在合法段界保留激活并让出设备。[执行任务书](Route-B七档换模与分段DNN联合调度执行计划_20261216.md) · [原始结果](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/)

**45 机正式 48 场全部无接触完赛，332,286 条命令按时采用。** 把小模型的全程固定周期也按实际费用调好以后，在线组的领先缩小到了毫米量级。合格配对中最紧净空多 0.26 cm、整弯横偏少 0.23 cm，DPU 实耗多 1.39%。两种风向下的净空变化方向相反。

现场确实完成了两次等成本换模、一次换模并转移额外更新以及 757 次真实派发换序。三机联仿中 226 条分段命令被采用。构造的设备争用证明段间让行能在期限合适时救回短任务，45 机正式组的自然争用仍按整网调度。

## 七档整网和分段真板验证

| 模型 | 混合 API 中位 µs | 交付混合服务 P99 µs | 本轮准入服务预约 µs |
|---|---:|---:|---:|
| 19 | 1,249 | 1,273 | 1,355 |
| 20 | 1,679 | 1,701 | 1,784 |
| 16 | 2,022 | 2,044 | 2,374 |
| 21 | 2,110 | 2,132 | 2,219 |
| 22 | 2,383 | 2,409 | 2,489 |
| 24 | 2,541 | 2,567 | 2,648 |
| 23 | 2,743 | 2,770 | 2,850 |

从交付树核对 252 个文件、67,200 条验证记录和七档内核身份。PS 本地七档接口逐档重跑 32 条已知答案。另取 96 条以往飞行的原始输入，在同一块板上做 49 种有向组合与同模、每组 24 对，共 2,352 次。新混合回放测到服务最大值 1,285–2,780 µs，具体取决于模型。模型 16 的 2,374 µs 沿用 45 机忙段余量。预约使用实测经验参数，设备实际超支时仍以原截止检查为准。[黄金验证](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/runtime/golden_verification.json) · [混合逐条输出](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/device/mixed.jsonl) · [切换测量](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/device/cost_audit.json)

把量化后的冻结 Caffe 图按 ReLU 边界分成前后两个 B1152 内核。四个切口都使用 1,024 字节的 INT8 激活和六位小数定点边界。每切口 9,600 条验证输入中，整网、两段连续均逐输入匹配，四个切口合计 38,400 条分段结果。每个切口的 32 条黄金和 96 条飞行输入也验证了中间插入模型 19 或同一个模型的另一架飞机。把两份不同激活交错保存再恢复、错试次、错任务、错版本、重复占用和过期等检查都有记录。

| 切口 | 整网中位 µs | 前段中位 µs | 后段中位 µs |
|---|---:|---:|---:|
| 22，第四层后 | 2,399 | 1,312 | 1,108 |
| 22，第五层后 | 2,399 | 1,672 | 748 |
| 16，第三层后 | 2,039 | 952 | 1,109 |
| 16，第四层后 | 2,038 | 1,312 | 748 |

七份整网和八份段内核同进程加载成功。飞行技术场选 22 第四层及 16 第三层。主机和 ARM 各通过 15,000 个混合服务日历以及 15,000 个段间决策测试，激活所有权另在 ARM 验证 15,000 组。[编译身份](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/segmentation/evidence/cuts.json) · [板端数值及各阶段计时](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/segmentation/probe_summary.json) · [ARM 日历和派发回归](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/segmentation/flight_arm_tests.log)

## 选择器和反事实

```mermaid
flowchart LR
    S["各机采样并准备 237 维输入"] --> R["板端匹配上一条实际采用命令"]
    R --> C["发布前评估目标机和少数同伴"]
    C --> K["改模型或中点<br/>只重查受影响的日历"]
    C --> Q["保留已有预约"]
    K --> D["输入就绪后比较派发顺序"]
    Q --> D
    D --> I["同一块 DPU 推理"]
    I --> U["下发命令并记录飞控采用"]
    U --> R
```

发布前读取较需要资源的一侧及可能让出资源的邻居。只使用该时刻可见、未过期且与最后采用命令匹配的状态。入弯模型候选按门前剩余时间、横向位置误差和扣除参考转向后的横向误差增长筛选。模型替换的开发阈值是位置偏差和横向速度偏差至少 0.08 m 与 0.08 m/s，估计有效提前量在 100–650 ms。拟让出方还要满足 18 cm 预测余量、偏差方向和后继保持约束。原先按机号取模的选模限制已取消。候选包括保持原表、交换 19／22 而保留双方更新、交换一次中点，以及可排得下的中点和模型一并调整。任务的改动在局部日历检查通过后一次提交。

按状态等成本匹配中，多项偏差并向外发展的 283 对覆盖 111 条开发路线和六个环境。把 22 给偏离方，平均教师误差比反向分配低 19.09%，六个环境有五个同向。逐对是 138 胜、145 负。多项偏差但已回正组只有 55 对，交换方向上的平均差与向外发展的组相反。在线规则取实际位置、速度和可用时间。这个离线量化验证组参与过开发，计算的是教师输出误差。[分状态表](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/offline/state_error.csv) · [同成本逐对](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/offline/matched_summary.csv)

以平均误差、P99 误差、API P99 和串行服务 P99 四项共同筛选，得到下表。以板端验证集作候选筛查，样本少的格子只供下一轮开发参考。22 的平均误差常较低，19 在每个状态组都进入候选，原因是它占用设备最短。20 在向外发展的格子进入候选。23、24 仅在少数格子各保住至少一项优势。21 在所列状态中均被更便宜的候选覆盖。正式调度的预排和换模动作只用 16、19、22，20 另参加开发固定筛查。

| 开发状态 | 样本 | 四指标均不被另一档覆盖的型号 |
|---|---:|---|
| 正常跟踪 | 5,709 | 16、19、20 |
| 单项偏大且向外 | 164 | 19、20、22 |
| 单项偏大且回正 | 1,700 | 16、19、22 |
| 单项偏大、变化小 | 121 | 16、19、22 |
| 多项偏大且向外 | 284 | 19、20、22 |
| 多项偏大且回正 | 56 | 19、20、22、24 |
| 多项偏大、变化小 | 303 | 19、20、22、23 |
| 状态信号超出分组有效范围 | 1,263 | 在线保留原档 |

[七档条件误差与成本](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/offline/model_frontier.csv)

用 `e` 表示相同路线进度的横向偏差，`v` 是扣除参考转向后的相对横向速度。局部预测比较 `门口可用半宽 − |e + h·v|`，其中 `h` 取到门与到后续控制期限的较短时段。两个候选费用相同，且原先拿贵模型的飞机已在回正时，可以把贵模型交给仍在向外偏的飞机。若一边至少需要形成一次额外更新，就检查换出另一边的额外中点能否让两者的后继都按时。日历按 `完成时刻 = max(上一条完成时刻, 本条可用时刻) + 本条服务预留` 前推，直到与原后缀重新接上。正式实现用这些阈值和原有的保持保护触发动作，门前净空改善量由闭环实测给出。

上一轮 17 场完赛航程有 17,799 次短任务在别机 DPU API 中变为可见，剩余时间中位 281 µs。把新真板段长代入旧输入到达与截止，模型 16 第三层切口有 1,760 个中位服务估算的合法交接，第四层有 3,187 个。逐项比较整网立即开算与有界等待，只有第四层一个案例估计能提前至少 300 µs，两档均未救回设备期限。用 P99 段长时，两个切口均没有超过 300 µs 的例子。旧航程没有模型 22，这一复算只覆盖 16。[原始到达对齐](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/offline/overlap_summary.json) · [实测段长反事实](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/offline/measured_segment_counterfactual.csv)

## 小规模飞行

三机固定换模 12 场使用同一更新表。每个区组有一次全用 16，以及两种 19／22 等量分配。一次 22 相对两次 19 的三机对照另做 6 场。两次 19 的三对整弯横偏分别少 0.43、0.58、0.88 cm，最紧净空变化为 −0.66、+0.05、+1.24 cm，整趟实际 DPU 用时差都小于 0.07%。按状态换人与同表预排另做四对 8 场，在线规则评估了 16 次机会，选了原表 16 次，两组飞行差异不能归因于换模。[固定模型逐对](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/analysis/models/pairs.csv) · [一次慢算与两次快算](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/analysis/allocation/pairs.csv) · [按状态配对](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/analysis/confirmation/pairs.csv)

三机真实闭环另做整网立即、整网有限等待、两段连续和允许让行四种方式，每种三场。另有一场强制等成本换人技术对照。13 场都完赛且时序通过，226 条两段命令实际采用。允许让行的三场共检查 100 次，其中 82 次输入在前段内变为可见。100 次两种顺序均能按时，按门前权重比较后全部选择续跑，零自然让行。45 机主对照采用通过小规模门槛的整网在线方案。

段界上要为短任务的提前付出长任务的等待。例如模型 22 已经算完前段，让模型 19 先算，大致能让 19 少等一段 22 的后段，即约 1.11 ms。22 自己要等一条 19，约 1.25 ms。两架紧急程度相同时，先续跑通常更合适。只有短任务确实在前段内才就绪、插入后两架和后续任务都还排得下，且原顺序会失约或加权收益高于 300 µs 时，设备才让行。

另外取 48 对历史实际控制输入及原输入就绪间隔，在板上分别执行整网立即、整网等待、两段连续和允许让行四种方式。本次重放用长模型 22 与短模型 19，192 组设备比较的两个结果均与各自整网输出相符、设备期限全部通过。有限等待按已记录的到达间隔作比较，比立即整网早完成短任务 46 对，提前量中位 583 µs。允许让行策略零插入，短任务相对两种整网中较早的一种完成时刻中位晚 606 µs。这里测量的是设备完成时刻，事先掌握间隔的等待方案用于给出较强的对照。

另保留一组明确构造的紧期限例。短任务在 1.200 ms 到达，截止 3.100 ms。长任务截止 4.200 ms 时，带 350 µs 保护的控制器未批准让行，短任务约 3.69 ms 才完成。在同两条输入上做已预先记录的期限敏感性。长任务截止放到 4.450 ms 时，整网等待仍救不回短任务。段间让行使短任务在 2.580 ms 完成，比更快的整网组早 1.082 ms。长任务 3.690 ms 完成，双方都赶上设备期限，四轴输出与整网一致。两组构造窗口与历史组分开统计。[四种策略的真板逐对记录](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/segmentation/pair_audit.json) · [零飞控参与的期限敏感性](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/segmentation/boundary_replay/device_pairs.csv)

强制验证的第 184 条把 Drone1 从 19 换为 22，第 185 条把 Drone2 从 22 换为 19。双方在最早发布前完成同一笔提交，合计预约变化为 0 µs。Drone1、Drone2 分别在 10.269912 s 和 10.272902 s 实际采用。这个例子验的是两条真实控制能够成对提交和交付。[三机分段和换模采用链](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/segmentation/segment_flight_audit.json) · [逐条飞行日志](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/segment_flights/)

这次决策在板上只读了两架状态、重查两个日历位置。从冻结点到记录决定用时 275 µs，锁内 212 µs。独立脚本从同一时刻复算后续 209 条，未找到负余量。Drone2 的换档节省约 1,127 µs 的 API 预约，但它的预约排在 Drone1 后面，节省对 Drone1 的完成时刻贡献为 0 µs。Drone2 随后的第 188 条也在 10.362978 s 被采用。这说明整趟总费用可以配平，更早完成命令仍要看资源能否在目标任务开始前让出来。[逐动作复算](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/recompute/segment_flights/actions.csv)

## 45 机开发

三套开发场景各比较四个单模型固定方案、一张固定混配表、单模型加频 B、仅允许模型交换的 P 和现场联合选择 C。P 与 B 使用相同的加频时刻，P 预先放入少量 19／22 任务供现场交换。三个模型 19 固定首跑因命令序号超过原 8,192 个位置而在 READY 前退出。沿用同表，扩展七档试次的编号空间至 16,384，并在原试次之外单独记录技术补跑。旧 8,192 编号及回执因果检查保留。增加的回归核对本场第 9,600 条命令与上一场同序号的回执可正确区分。

三次模型 19 的 106 ms 技术补跑均完赛，共 28,200 条命令按时采用。三场实际平均约 12.717 秒 DPU API 用时，对应的 C 平均 11.908 秒，相差约 6.8%。正式冻结之前，按每条平均实耗约 1,353 µs 重新计算固定周期，得到 113 ms，每场计划 8,817 条。三场配平开发全部无接触完赛，26,451 条均按时采用，平均实耗 11.769 秒，比开发 C 低约 1.16%。固定 19 的开发最紧净空平均为 26.87 cm，优于固定混配 26.23 cm。这个校准只用开发记录，并保留两个周期的全部日志。[原周期补跑](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/development_dense/) · [配平开发](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/development_balanced/)

三场开发 C 共作 303 次发布前判断和 129 次实际换序。129 次换序双方均及时采用。只有一次自然换模安装，见反向突风的第三布局。PS 在 10.040 s 看到 Drone39 已向外偏 8.02 cm，且每秒继续向外偏 20.62 cm。相邻的 Drone40 偏 2.97 cm，正往回收。因此将 Drone39 第 2746 条由 19 换为 22，将 Drone40 第 2747 条由 22 换为 19。设备分别实耗 2,397 和 1,259 µs，两条分别在 10.060761 s 和 10.06379 s 被飞控采用。只读两架状态、重查八个日历位置、锁内 242 µs，同一前缀的独立全尾复算覆盖 3,076 个已承诺位置，未出现负余量。让出任务排在目标之后。将其恢复为 22 上机所需的预约，目标本身完成时刻不变。

对照同布局的 P，P 当场沿用了预先分配的模型。Drone39 的第三门净空由 28.10 降至 26.90 cm，Drone40 由 32.84 降至 32.26 cm，全队最紧净空由 25.27 增至 25.90 cm。两场的轨迹和普通派发也不同，不能把全队净空变化归给这一次换模。该例证实现场确实交换了模型，同时保留了两架第三门余量都变小的结果。[开发决策和逐条采用](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/analysis/development/) · [这次现场换模的原始日志](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/development/development_3_minus_C/)

![两架飞机换模后的实际设备执行、飞控采用和过门净空](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/figures/08_现场换模的两架飞机.png)

## 45 机留出对照

正式批次使用六个独立布局，每个布局分别测无风、正向突风和反向突风。每种条件各飞一场 A 和一场 C。六个预设位置另飞 B 和 P，因此共 48 个首跑位置。四组均使用同一机侧插件、集中式 DNN 外环和原保护条件。

| 组 | 发布与推理规则 |
|---|---|
| A | 由开发飞行选出的模型 19、113 ms 周期，45 架全程固定并错峰 |
| B | 模型 16，弯前按冻结表加频 |
| P | B 的加频时刻，部分基础任务用 19／22。允许现场等成本交换两档，派发仍按原预约 |
| C | 同 P 的初始发布表和模型，另允许转移额外中点、联合加频和换模，并在两条输入均已就绪时调整普通派发。分段让行在本批关闭 |

A 与 C 主比较使用实际 DPU API 时间配平。绝对预算上限为 12.969670 秒。两场都有具名接触记录、完赛、无碰杆且风时序合格时，才将连续评分纳入比较。整弯横偏取两场均有评分的弯，每弯按 480 个等距点复算，再按布局等权。严格起点单列，实际完成、接触、采用异常和零触发仍以全部首跑为分母。[冻结路线、风、试次次序和任务表](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/formal/gate3_freeze.json)

48 场全部无接触完赛，每场 45 架的控制交付均通过原时序检查。合计 332,286 条按时采用。A 平均比 C 每场多采用约 3,031 条命令，因为全程用的是快模型 19。C 把较少的命令集中在弯前，并以模型 16 为主。两组的真实开销接近，C 平均约 11.932 秒，A 约 11.776 秒。任何一对的差值都没有超过冻结的 3% 配平标准。

| 组 | 无接触完赛 | 按时采用 | 每场平均 DPU API 用时 |
|---|---:|---:|---:|
| A | 18／18 | 158,706 | 11.776 s |
| B | 6／6 | 34,716 | 11.949 s |
| P | 6／6 | 34,716 | 11.911 s |
| C | 18／18 | 104,148 | 11.932 s |

### 近等实耗下飞得怎样

表中净空和横偏均以正数表示改善，设备百分比为 C 相对 A 的变化。

| 情况 | 可比对 | 最紧净空增加 | 整弯横偏减少 | DPU API 用时变化 |
|---|---:|---:|---:|---:|
| 六布局等权 | 16／18 | +0.26 cm | +0.23 cm | +1.39% |
| 无风 | 5／6 | +0.40 cm | +0.17 cm | +1.35% |
| 正向突风 | 6／6 | +0.80 cm | +0.49 cm | +1.41% |
| 反向突风 | 5／6 | −0.54 cm | −0.08 cm | +1.42% |
| 严格起点子集，布局等权 | 7／18 | +0.01 cm | +0.22 cm | +1.41% |

两对因冻结的风调用时序检查排除连续配对。第二布局无风 A 的一次清零调用比计划晚约 91 ms，仍保持零风。第一布局反风 A 的最强风阶比计划晚约 197 ms。两对都保留完整首跑，四场都进入完赛和按时采用分母。16 个可比对最紧净空 9 正 7 负，范围 −1.37 至 +2.39 cm。13 个两组都有全体 90 个弯段评分的配对，按布局等权整弯横偏降低 0.18 cm。第三门逐机比对有 449 次净空增加、271 次减少。最不利的是第四布局正风的 Drone45，第四门净空少 5.71 cm，同场全队最紧净空却多 2.39 cm。

六个拆分位置里，B 相对 A 的净空少 0.29 cm、横偏少 0.12 cm，实耗多 1.59%。P 相对 B 的净空多 0.27 cm、横偏多 0.06 cm，实耗少 0.32%。P 现场零安装，所以这组主要测到预先分进去的少量 19／22 的影响。C 相对 P 净空只多 0.02 cm、横偏少 0.06 cm，实耗多 0.19%。两组同时改变中点决策与普通派发，单项收益用实际安装和派发逐条核对。

同样接近 12 秒 DPU 用时，A 每趟约 8,817 次便宜推理，C 约 5,786 次推理，后者少 34.4% 的命令交付。C 更集中地使用设备，最忙 180 ms 窗的 API 使用占比平均是 88.6%，A 为 57.1%。这两个数字描述该窗口内的 DPU API 用时。新模型池里，单模型和更新频率之间的取舍足以改变对比结果。上一轮对模型 16 固定组的厘米级改善，本轮在强固定 19 面前没有重现。

![四十五机逐对净空、横偏与 DPU 实耗](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/figures/06_四十五机全程配对.png)

### 现场动作怎样落实

C 有 1,803 次发布前判断，三次安装均由目标飞机按时采用。其中两次交换模型，一次换模并转移额外更新。三次都出现在反向突风。候选组合大多因状态还不需要交换而保留原计划。动作日志里有 1,870 次该类候选拒绝，72 次找不到匹配状态。一个决策可能看多个候选，因此这些数以候选为分母。以现场决策为分母，耗时中位 234 µs、P95 为 668 µs、P99 为 946 µs、最大 1,766 µs。单次最多读取 5 架，日历最多前推 19 项。三条已装动作单独从原时间点复算后续 3,046～3,345 项，均未出现负余量。

第二布局反风时，9.354 s 做决定。Drone26 横偏 9.50 cm、每秒继续向外偏 44.73 cm。相邻 Drone25 只偏 1.25 cm，正回到参考线。原本 9.366 s 给 Drone25 的额外模型 16 取消，省出 2,051 µs API 预约。9.370 s 给 Drone26 加一次模型 22，合计多用 334 µs API 预约。它在 9.382355 s 采用，距前一条约 93.02 ms。Drone25 的下一条在 9.475372 s 按时采用。在同一份已知状态与日历里加回 Drone25 的更新，Drone26 可用余量从 3,137 降至 1,037 µs，两种计划都还能赶上设备期限。这次转让增加了余量。按同布局 A 的真实飞行对照，Drone26 第三门净空少 0.55 cm，Drone25 多 1.53 cm。现场采用和实测净空出现了不同方向。

C 由真实就绪集合完成 757 次普通派发换序，757 次双方均按时采用。第一布局无风约 8.920 s，Drone2 和 Drone25 输入均就绪，短的模型 19 任务由 Drone25 先用 DPU，8.923537 s 被采用。随后 Drone2 的模型 16 在 8.926583 s 被采用。日志分别保存实际采用时刻和设备端估计的调序收益。技术、开发和正式场共 9 条实际换模后被采用的原始输入，已在真板分别用所选和原模型重跑。所选模型 9／9 重现四轴输出，原模型 9／9 可区分，正式场占其中 5 条。[逐动作](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/analysis/formal/actions.csv) · [实际派发](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/analysis/formal/dispatch.csv) · [同输入板端复跑](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/runner_proof_full/identity_result.csv) · [逐场、逐对、逐机](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/analysis/formal/)

正式 C 的实际输入到达再离线回放，共找到模型 16 的 16,292 次、模型 22 的 517 次相邻新输入重叠。真板段长中位下，16 第三层与 22 第四层分别有 1,627 和 140 次可在段界交接且双方仍能按时完成。四个切口用中位或 P99 实测段长重算，均没有在这里救回设备期限，也没有一次比最佳整网完成时刻提前达到 300 µs。当前证据给出了分段的使用边界。设备能够合法让行，实际飞控收益要有短任务来不及等整网、长任务又有余量的窗口。[正式到达时刻反事实](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/offline/formal_seven_segment_counterfactual.csv)

## 原始记录和复算

最初启动批次使用了旧板端校准文件的位置，该历史目录已经归档。重新部署前保留了 36 个标记失败的启动位置、1 个尚未写终态的位置及 37 份失败记录。它们均发生在 READY 和起飞之前。由本仓库重新生成校准文件，部署在本轮专用目录，并从 G 盘旧包取出原始配置比对，确认校准字段一致。[首次启动日志](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/startup_missing_calibration/) · [本轮生成的校准文件](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/runtime/fixed.json)

在项目根目录用 PowerShell 7 复算。

```powershell
& './controller_architecture_study/airsim_command_timing/verify_seven_trials.ps1' -Output './controller_architecture_study/results/central_45_seven_segment_20261216_001'
```

无板复算完成。114 场有原始飞行数据的试次与保存的评分完全一致，其中 48 场是正式首跑。三个编号空间不足的开发首跑标记为无飞行原始数据。独立复算与首次汇总的 48 场、42 个对照关系和 757 次换序逐条一致。正式冻结表中的程序、配置生成器、ARM 二进制和成本表的哈希均一致。[无板复算输出](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/recompute/) · [2,489 份原始文件的 SHA-256 索引](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/raw_sha256.csv)

查看逐场指标和图可以直接打开[四十五机逐场和逐对表](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/analysis/formal/)、[同伴与失败标记图](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/figures/07_全队和最不利同伴.pdf)、[每场命令数和设备忙段图](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/figures/09_命令频率与忙段负载.pdf)、[段间插入救回的设备算例](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/figures/10_真板设备期限边界.pdf)。图表同时提供 PNG 和 PDF。

另复核七档条件误差时，用同一 Python 环境从本地只读模型交付树重新读取原验证数据。

```powershell
& 'F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe' -m controller_architecture_study.airsim_command_timing.seven_segment.seven_state_study `
    --out './controller_architecture_study/results/central_45_seven_segment_20261216_001/offline'
```

板端续跑入口使用冻结表和原首跑登记。模型交付文件仍由独立模型工程供应，仓库记录脚本与源码。[联仿启动入口](../../controller_architecture_study/airsim_command_timing/run_seven_trials.ps1) · [切分编译](../../controller_architecture_study/airsim_command_timing/seven_segment/compile.sh) · [ARM 整网构建日志](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/runtime/flight-build.log) · [带段内核的飞行构建命令](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/segmentation/flight_weighted_build_command.txt)

试验结束后共享板锁已释放，板端未见本轮推理进程，Windows 两个 AirSim 端口均空闲。SD 卡使用率为 19%，剩余约 21.19 GiB。[板卡结束时状态](../../controller_architecture_study/results/central_45_seven_segment_20261216_001/runtime/final_board_idle.log)
