# 路线 B 集中 DNN 局部调度验收交接

日期 2026-12-01。验收范围为从 `4eaa3ae` 到 `6d0f624` 的四步实现。当前验证环境是 **Windows 上的 AirSim 虚拟无人机和 AXU3EGB 上的真实 Zynq DPU**。

请给每项记录「通过、失败、缺资料或超出本轮范围」，同时附所依据的文件和复算结果。优先核对三件事：规划器具体读取了哪几架飞机、提交之后实际执行了什么、时序提前是否也改善了飞行。

## 1. 系统怎样工作

1. Windows 的 AirSim 为每架虚拟飞机采样本机状态，并记录飞控上一次实际采用的命令编号和时刻。PS 请求输入时，Windows 侧按照该采样时刻算参考轨迹和原始 237 维特征。
2. Zynq PS 负责发布任务、管理预留时间、选择模型和派发顺序。DPU 计算每条新的航迹控制命令。机载侧使用 AirSim 原有 SimpleFlight 内环执行角速度和油门目标。计时开始前的起飞和初态设置属于实验准备。
3. Windows 先检查命令的有效期和前序编号，随后在实际飞控更新中再次核对并采用，记录采用时刻。PS 通过匹配编号的后续采样包确认采用。RPC 返回 `true` 只表示接收了请求。
4. 三机联合试验只有一个可调整的共同预留段。该段属于 Drone1、Drone2。规划时只读取这两架，Drone3 到自己正常控制时再采样。实验模式下，一个 PS 线程依次处理规划、提交与派发。提交后只有两个相关表项可改变，执行器重新从表里读取飞机和模型。

可编辑的两架目前由试验的固定预留表决定。通用的冲突集合发现、持续滚动改期和不依赖该预留布局的运行方式尚待实现。机载计算的载体是 Windows 主机，板端结果使用真实 DPU。

| 查什么 | 从哪里开始 |
| --- | --- |
| 两架状态从哪读，何时决定及安装 | [PS 的 inspect_pair](../../controller_architecture_study/airsim_command_timing/ps_central_admission.cpp#L83) |
| 安装之后实际执行哪个模型、向哪架发命令 | [PS 的 run](../../controller_architecture_study/airsim_command_timing/ps_central_admission.cpp#L178) |
| 特征编码、前序编号、滞留命令和过期检查 | [机载采样接口](../../controller_architecture_study/airsim_command_timing/feature_telemetry.hpp#L16) |
| 实际采用记录何时生成，60 ms 看门狗为何调整 | [独立 Blocks 生成器](../../controller_architecture_study/airsim_command_timing/prepare_feature_blocks.py#L11) |
| 如何抽取对照、计算截面偏差、配对同一条命令 | [Windows 试验驱动](../../controller_architecture_study/airsim_command_timing/run_central_admission.py#L41) |
| 历史日志中全队信息不齐、局部方案是否有空位 | [状态可用窗口](../../controller_architecture_study/ps_planner_repair/audit_local_snapshot.py) · [局部改期回放](../../controller_architecture_study/ps_planner_repair/replay_local_admission.py) |

## 2. 四步实现和应看到的结果

| 步骤 | 实际做了什么 | 预期复核结果 |
| --- | --- | --- |
| **A. 旧日志复算**  `4eaa3ae` | 十机旧故障按首个拒绝原因归因。在十二机旧时间线保留其他推理，复算局部换模型、改期和最多一条邻机重排。 | 十机 37 次改期，18 次的首个邻机单是下发预算就超出 20 ms，15 次目标机自己排不下，3 次邻机状态不可用，1 次无可编辑后继。十二机转弯窗口 1,035 条里历史漏更 4 条。固定时刻检查给出 0 条候选，按目标机前任收尾检查给出 2 条，另假设准备缩到 2 ms 时给出 3 条。 |
| **B. 单机安装真板初验**  `9ccad32` | 直线短测，在预设时刻只改 Drone1 的一条后续任务。 | 两固定两动态共 48/48 采用。两次动态的发布间隔都是 180→164 ms，实际模型 5→11。邻机 32/32 采用，原预约和模型一致。 |
| **C. 状态触发联合切换**  `6bbb4d9` | 从局部位置和速度得到预测横向偏差，选择一个候选并检查它能否排进两机共同预留。 | 两固定两动态共 84/84 在各自预留内采用。动态两轮都只读 Drone1、Drone2，Drone2 的间隔 180→137 ms、模型 5→11，派发 Drone1→Drone2 变为 Drone2→Drone1，其关键命令早 39.63～42.67 ms。Drone3 的 28 条和窗口外后继均按原表执行。 |
| **D. 同命令早晚试验**  `6d0f624` | 真板用冻结的同一条 RAW237 重跑模型 5。每对只把一条输出延迟约 40 ms。 | 六对共 12 轮，另 2 轮采样，294/294 按预约采用。第 2 次更新延后时，三对横向余量增加 0.83～2.64 cm。第 3 次更新的变化均在 0.33 cm 内，方向不一致。 |

历史回放中的 2 ms 准备和 1 ms 决策是试验假设，固定了旧日志中的 DPU 占用。四轮十二机共有 19,993 次规划唤醒、93 份原全队快照。用事先固定的轮换规则抽取两架时，有 9,500 个唤醒点具备两架各自的匹配证据且原全队快照缺失。它计的是状态可用性，真实安装要另看资源和提交时限。[历史回放报告](../../controller_architecture_study/docs/Route-B局部改期历史回放_20261201.md)

## 3. 请验收哪些证据

### A. 本地离线复算

原十机数据位于 `results/ps_pin_release_20261124_001/tmpfs_repeat/run_pin_release/trial/`。十二机数据位于 `results/ps_dispatch_tail_validation_20261123_001/live_TNuoHQ/runs/`。这里和下文的 `results/` 均指 `controller_architecture_study/results/`。

从工程根目录运行。使用新输出目录，切勿覆盖原始记录。

```powershell
$r = 'controller_architecture_study/results'
$audit = "$r/central_audit_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
$trials = "$r/ps_dispatch_tail_validation_20261123_001/live_TNuoHQ/runs"
python -m controller_architecture_study.ps_planner_repair.audit_local_snapshot $trials `
    --output "$audit/wake_evidence.json"
python -m controller_architecture_study.ps_planner_repair.replay_local_admission `
    --retime-trial "$r/ps_pin_release_20261124_001/tmpfs_repeat/run_pin_release/trial" `
    --dispatch-runs $trials --output "$audit/local_admission.json"
Get-FileHash -LiteralPath "$audit/wake_evidence.json","$audit/local_admission.json" -Algorithm SHA256
```

本机已留存的基准哈希如下。若环境导致序列化差异，再逐项比对 JSON 字段和数字。

| 原文件 | SHA-256 |
| --- | --- |
| `results/central_partial_offload_20261201_001/wake_evidence.json` | `85cf2c71974b380fa5916491b1ff262925396ff163f92e40bf3b6ff9a5cfeed7` |
| `results/central_partial_offload_20261201_001/local_admission.json` | `20c2ddb72b183825bdd8a2676565da925205ea26e334181442b7ff6f67746220` |

### B. 局部状态读取和真实联合派发

主要原件在 `results/central_partial_offload_20261201_003/drone2_crossed/`。优先看 `02_adaptive.json`、`03_adaptive.json`，并与该目录两份固定组记录逐项对照。

- **只读局部状态。** 对照 `inspect_pair()` 中的 RPC 调用与 `decisions[0].state_reads`。应为 Drone1、Drone2。另核对 `assessments[].applied_id` 依各机匹配上一条实际采用的 `requests[].tag`。日志的规划读取不含该函数以外的例行采样和采用回读。
- **实际联合切换。** 看两条实际任务 `requests[6:8]`，以 `vehicle` 认领任务。两动态轮必须按 Drone2、Drone1 执行，且 Drone2 使用模型 11。Drone2 的发布时间由 433 ms 改为 390 ms，相对本机前次发布为 137 ms。还应核对 `finished_ns < release_ns`，以及源码把日志所用的 `cell.model` 传给真实 `dpu.infer()`。
- **保护其他飞机。** 将固定组与动态组的窗口外任务逐条比对 `vehicle`、`release_ns`、`model` 与 `reserved_begin_ns`、`reserved_end_ns`。所有正式任务还应满足 `dpu_done_ns <= adoption_upper_ns <= cutoff_ns <= reserved_end_ns`，且 `receipt_ns <= reserved_end_ns`、`status == "adopted"`。按 `requests[].previous_tag` 和 `tag` 验证各机命令链。
- **拒绝分支。** `no_offset/` 应出现 `below_trigger`，`drone1_verified/` 的动态组应发现 Drone1 偏离，却因 `timing_guard` 维持原表。接收端超期和错误前序两项应拒绝。诊断失败 `pilot/` 和早期目标互换 `drone1_crossed/` 均留存，核对时与正式分母分开。
- **时序和飞行。** 主对照固定组相对设定响应期限晚 12.79、20.88 ms，动态组早 23.30、32.21 ms。响应该期限只是本轮试验口径。相同参考截面的绝对横向偏差约 0.60～0.61 m，未观察到改善。[联合切换报告](../../controller_architecture_study/docs/Route-B两机局部联合切换实测_20261201.md)

单机接线的原件在 `results/central_partial_offload_20261201_002/hold_crossed/`。这里的观测是机载数据与 PS 调度接口初验，可以检查两次提交距新发布时间约 14 ms。独立 Blocks 的看门狗设为 250 ms，以适配试验的 180 ms 周期和 PS 的 240 ms 保持上限。原有 60 ms 超时在 `pilot_validated/` 的失败日志中可见。[单机接线报告](../../controller_architecture_study/docs/Route-B集中DNN局部安装真板初验_20261201.md)

### C. 按相同指令复核早晚对照

读 `results/central_partial_offload_20261201_004/paired/`。用 `approach_<重复号>_0.json`、`approach_<重复号>_40.json` 配对第 2 次更新，使用 `correction_*` 配对第 3 次更新。分别检查 `requests[4]`、`requests[7]`。

- **相同命令。** 比较两侧 `timing_intervention.raw237`、`physical_output` 和 `command_wire`。同一对三项应完全相同。普通更新仍使用实时样本。两侧全部 21 条任务的模型、顺序、释放和预约应一致。
- **实际时差。** 对目标任务用 AirSim 同一时钟计算 `(adopt_server_ns - sample_server_ns) / 1e6`，然后求晚组减早组。六对为 38.98～42.06 ms，落在预设的 32～48 ms 区间。状态配对的门槛是位置差 2.5 cm 和速度差 0.12 m/s。
- **余量复算。** 在 Drone2 的逐次 `requests[].position` 里取跨过 $x=1.05$ m 的相邻两点。横向坐标线性插值，算与 $y=0.15$ m 的绝对偏差。早组偏差减晚组偏差，得到晚组横向余量增加量。该截面是虚拟参考面，未布置碰撞门框。两阶段只有同一初态的三次配对，结论适用范围限于已测条件。[早晚采用报告](../../controller_architecture_study/docs/Route-B同一DNN命令早晚生效对照_20261201.md)

## 4. 交给验收 Agent 的材料

| 验收条件 | 交付物 |
| --- | --- |
| **同机共享工作区** | 给此报告和当前 `main` 上包含 `6d0f624` 的版本。报告引用的原件已在本地 `results/`。 |
| **异机，只做读代码和逐条复算** | 给可读取该提交的 Git 来源，再另传上述十机、十二机的两个原始输入目录，以及 `central_partial_offload_20261201_001` 的两个基准 JSON、`002/hold_crossed`、`003/drone2_crossed`、`003/drone1_verified`、`003/no_offset`、`004/paired` 和 `004/joint_regression`。路径前缀与上文一致。 |
| **异机，需要复跑真板和仿真** | 再给兼容的 AirSim Blocks 工程与 `FalconEmpty` 地图、UE 4.27 构建环境、板端程序和同批场景 JSON，或给 SDK、DNNDK 库、release001 的 18 个 ELF、对应的 rpclib 头文件与运行包里的 `source/`、`build_deps/` 后重新交叉编译。这里直接调用板端本地 DNNDK。 |

原始日志和编译产物在 Git 忽略的 `results/`。最近这四项实现的提交已在本地存在。只给本次核对时的远程 `origin/main`（`96f5151`）拿不到新增内容。验收应记录源码提交和板端 SHA-256。此前未提交的 `probe_feature_packets.py` 和 `live/local_window*` 是早期地面探针与独立原型，当前正式试验使用本报告第 1 节所列入口。

### 快速复跑入口

使用 [协作复现指南](../协作复现指南.md)中的兼容工具链。独立 Blocks 用 [生成器](../../controller_architecture_study/airsim_command_timing/prepare_feature_blocks.py) 和 `configs/airsim_safety_12.json` 生成新的副本。启动 `/Game/FalconEmpty`，端口 `41593`，当前直连方式使 PS 访问 Windows 的 `192.168.77.1`。验收者按自己的环境换地址和路径。

| 已部署二进制 | 板端目录及配置 | SHA-256 |
| --- | --- | --- |
| 单机接线 | `/home/root/tcs_local_admission_20261201_002`，参数在 `specs_validated/` | `eb91e4bd44779a9b310fadebef440bd7c28e16ffcbbcdda262b541d40d6ec12c` |
| 联合切换 | `/home/root/tcs_local_admission_20261201_003/validated` | `2246c03f6052600c54d8ba34378eba718521e8842df103dccc2e658803ee2e57` |
| 同命令早晚 | `/home/root/tcs_local_admission_20261201_004` | `2c23d47900bc4ec6c2c949d4c5c137efa241863a82d1402f508dc2d9abe7d6c8` |

可用 `sha256sum -c SHA256SUMS.txt` 验证相应目录。Windows 驱动默认通过 `vitis-vm` 访问板端别名 `axu3egb`。用包含 AirSim 的 Python，从工程根目录运行。各次调用用不同输出目录。

```powershell
$py = 'F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$r = 'controller_architecture_study/results'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$joint = '/home/root/tcs_local_admission_20261201_003/validated'
$timing = '/home/root/tcs_local_admission_20261201_004'
& $py -m controller_architecture_study.airsim_command_timing.run_central_admission --joint `
    --remote-dir $joint --binary "$joint/ps_central_admission" --output "$r/accept_joint_$stamp"
& $py -m controller_architecture_study.airsim_command_timing.run_central_admission --timing `
    --remote-dir $timing --binary "$timing/ps_central_admission" --output "$r/accept_timing_$stamp"
```

重编使用 [构建脚本](../../controller_architecture_study/airsim_command_timing/build_ps_central_admission.sh) 的六个实参。依次提供板卡 SDK 环境脚本、DNNDK 链接库目录、release001 模型包、rpclib `include/`、带 `source/` 和 `build_deps/` 的 PS 运行包、全新构建目录。联合配置可由驱动的 `--joint --specs-only` 生成，早晚对照配置用 `--timing --specs-only` 生成。定时干预的内容由 Windows 每次通过试验启动行传给 PS。

## 5. 验收到什么程度

**已经实现并在真板加仿真验证**  三机短试验里，仅检查两个共享同一时段的飞机，就能在发布前安装一次新 $T,c,\sigma$，并看到 DPU 按新表执行以及飞控采用。时段外预约继续兑现。可重复对照还测到了同一条命令在两个阶段的时间效应差异。

**下一阶段要验证**  让调度器用旧命令短时保持的效果判断是否值得提前，并在独立路线、不同初始横向速度和明确的净空要求下做闭环复核。当前证据中的 21 ms 路径预留、240 ms 保持和先导选出的 395 ms 提前量都属于实验参数。没有最坏执行时间、物理安全期限或实机碰撞率的保证。局部调度的并发、预约超时后的恢复和十至十二机在线扩展需要单独验收。

本交接整理时，两个 Python 回放在新目录复跑，输出与基准哈希一致。从正式 JSON 重核了 594 条命令的编号链、采用上界和预留结束时刻，也重新插值复算了六对截面结果。这是交接前的检查，验收者仍可从原件独立重复。

## 6. 独立验收结论

按本地提交 `6d0f624` 的正式程序和保留的板端记录复核。本次重跑历史分析并检查原始闭环记录，板端二进制身份沿用交接记录，未重新部署试飞。两项回放 SHA-256 均与上表一致，输出在 `results/independent_central_review_20261201_222136/`。

| 验收项 | 结果与边界 |
| --- | --- |
| 机载只做采样、配对与特征准备 | 通过。正式外环命令来自 `dpu.infer(cell.model,input)`。PS 通过逐机 RPC 拉取机载编码的数据包，仍须计入读取时间。 |
| 在线局部安装并执行 | 通过。三机主对照 84/84 条均在预约内采用，窗口外 19 条/轮的预约、顺序和模型与固定组逐项一致。汇总所列六组目录共 594 条，逐机前序编号、DPU 返回、采用上界和收据均通过核对。 |
| 在线开销 | 两轮动态从开始读两架状态到决定结束为 2.735、2.567 ms，读完之后到结束为 29.76、30.21 µs，后者包含日志对象构造的一部分。计时从预设唤醒后开始。两轮距最早受影响的原定发布均约 29 ms。 |
| 通用连续调度 | 尚未覆盖。源码只在第 7 个表项前检查一次，两个所有者、候选时间和模型已给定。目标机相邻间隔为 180→137→223 ms，再回到 180 ms。两机都超预测偏差阈值时，候选只显式检查偏差较大者的预测响应期限；另一架仍有预约和保持检查。 |
| 相比固定配置更安全 | 本轮未显示。按同一虚拟截面独立插值，两轮固定偏差为 0.6033、0.6116 m，两轮动态为 0.6126、0.6091 m。该处没有碰撞门框。目标机固定组 DPU 调用耗时 93、94 µs，动态组均为 1326 µs。相同设备和总预约未保证实际算力消耗相同。 |
| 飞行阶段能否改变早晚效果 | 同命令对照通过。第 2 条更新晚约 40 ms 时，三对截面偏差分别减少 2.64、2.21、0.83 cm。第 3 条对应减少 0.17、0.20 cm、增加 0.33 cm。该干预测试只用模型 5，独立于联合切换的比较。 |

下一项验收可固定每轮模型 11 的使用次数和总设备时间预算，让两架可能偏离的飞机交换位置，用留出场景比较局部动态与预先调好的固定表。记录两机中最差的过门余量、接触及实际 DPU 忙时；如要检验取消全队屏障本身的收益，再让同一个候选生成器分别使用全队和局部状态门槛。
