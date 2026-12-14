# Route B 模型线计划 · Windows 训练与 Ubuntu 量化部署

2026-12-14 · 给新开的 Windows 执行聊天 · 配套[过门预测与联合调度主线](Route-B主线过门风险预测与联合调度执行计划_20261214.md)

**任务**　在 Windows 训练六个中等规模的同源网络，再训练少量有状态偏好的网络。由本聊天通过 SSH 到 Ubuntu 做旧版 Vitis-AI 量化、编译和板端验证。把能直接供主线链接的模型、成本、精度、失败记录交回来，等用户通知主聊天合并。不要在 Ubuntu 虚拟机里重跑 Windows 的 PyTorch 训练。

**怎样算做成**　最终提供真实的选择依据，例如在某类弯道状态下一个档位能减少控制误差，另一个档位在普通状态下用时更短。六个网络全部相似、量化抵消收益或一档始终最优，也要交付真实结果，不强迫每个模型都被选中。新模型能否改善过门由主线闭环对照回答。

## 两个分支共用的约定

- 主聊天在 `F:\FalconReproduction\airsim_control` 的 `main` 继续调度。模型聊天从包含两份计划的同一提交开独立分支 `codex/route-b-models-20261214`，用独立工作树，例如 `C:\Users\chen\.codex\worktrees\route-b-models-20261214\airsim_control`。聊天分叉本身不隔离磁盘。开工核对 `Get-Location`、`git status --short --branch`、`git rev-parse HEAD`。模型线可以从主目录只读打开被 Git 忽略的原数据和权重，所有新产物写在自己工作树的新目录。
- 两边各自按 `AGENTS.md` 认领、记日志、本地提交。保留原始首跑、失败记录、旧包和 `ubuntu_tras`。不要提交密码、私钥、模型大文件或整包日志。双方可以并行编程、离线分析和小样本验证。正式飞行期间暂停同一台 Windows 上的重训练和高占用工作，避免 GPU、CPU 或虚拟机抢占污染时延。
- 两边共用一块板。约板前在 Windows 主目录的 `controller_architecture_study/results/route_b_shared_board.lock` 用 `New-Item -ItemType Directory -ErrorAction Stop` 创建同一个绝对路径的目录锁，不加 `-Force`。持有方写入分支、用途、开始时间和预计结束时间。再核对板上 DPU 进程、端口、板上其他实验和 Windows 的 AirSim 41451 使用者。锁被占用或有别的实验时先做离线工作。仅由持有方在自己的服务退出、日志归档后释放。遇到遗留锁先核实归属。模型线仅在板测时占板，不接管 AirSim。
- 板上新建各自的 `/home/root/route_b_sched_*` 或 `/home/root/route_b_models_*`。不改动 `/home/root/board_package_requant18_release001/`、`/home/root/ps_migration_20261116_run001/`、`/home/root/tail_recovery_*`、`/home/root/tail_rpc_*`、`/home/root/tail_take_*`、`/run/tail_*`，不结束别人的服务。
- 唯一外环控制来自 Zynq DPU。机侧采样、构造原始 237 维特征、记录命令采用。模型契约 `decision_convex_local_relative_pv_237d_v1`，每个输入只标准化一次。输出按推力加速度（m/s²）、机体系角速度 wx、wy、wz（rad/s）排列。旧 ID 1–18 永远指旧权重。新逻辑 ID 暂留 19–24 和 25–27，开工先查冲突。内核、包内 ID 与逻辑 ID 由显式映射关联，不能按参数排名猜 ID。
- 模型线完成后交出 `handoff/manifest.json`，格式版本 `route_b_pool_v2`。配套字段和文件见本文末尾的交付清单。交付时给出 Windows 可读绝对路径、清单 SHA-256、Git 提交、Ubuntu 和板端新包路径。**用户通知主聊天后再合并**。主线可先用 16、3、7 做完全部独立工作。双方都不在对方分支直接改程序。

## 第一步　先把旧训练和部署对齐

### 1. Windows 文件在哪里

本次规划在主目录确认有 18 个 `best_model.pt`。下列路径从工程根目录开始。新工作树缺少大文件时用主目录绝对路径只读打开，先核对来源，再写新清单。

| 读取入口 | 能回答的问题 |
| --- | --- |
| [原批次脚本](../../archive/controller_architecture_study/run_convex_scenic_falcon18.py)、[归档训练器](../../archive/controller_architecture_study/train_controller.py) | 老批次是 12 个 SCENIC 架构加 6 个 FALCON 架构，统一使用隐藏层数，不把输出层或 ReLU 计入隐藏层 |
| [237 维投影](../../controller_architecture_study/convex_features.py)、[原特征构造](../../controller_architecture_study/decision_dataset.py)、[恢复样本](../../controller_architecture_study/convex_recovery.py)、[教师](../../controller_architecture_study/convex_teacher.py) | 从原特征中选 237 维，当前姿态与速度、局部位置和相对速度等参考信息都有明确顺序。教师默认姿态增益 3.5，复查原生成配置。本轮统一沿用原标签，禁止混入增益 7 诊断标签 |
| [模型定义](../../controller_architecture_study/models/plain_mlp.py)、[工厂](../../controller_architecture_study/models/factory.py)、[评测](../../controller_architecture_study/eval_offline.py) | 校验结构、读取旧权重、固定输入输出标准化和离线误差口径 |
| [完整数据目录](../../controller_architecture_study/results/decision_convex_recovery_v1/datasets/features_recovery/)、[18 个旧训练目录](../../controller_architecture_study/results/decision_convex_recovery_scenic_falcon18_v1/runs/) | `X`、`U`、样本来源、训练配置、最优检查点和验证记录。`plain_mlp_h6_w1024_seed0` 对应 ID 16 |
| [原导出注册表](../../ubuntu_transfer/falcon_independent_237d_dpu_pool_v1_20261016/model_registry.json)、[ID 16 训练配置](../../ubuntu_transfer/falcon_independent_237d_dpu_pool_v1_20261016/models/main18_plain_mlp_h6_w1024_seed0/provenance/config.json) | 交付时的 FP32 身份和原参数。仅取 main18 子集。导出包里的 4096 行只是校准子集，不能代替完整训练集 |
| [用户提供的 Ubuntu 交接](G:/shouxie/handnote/out/保育/WINDOWS_AGENT_HANDOFF_MAIN18_PTQ.md) | 已发布的 release001、SSH 后需要核对的目录和命令、量化修复、量化包身份及旧板测结果 |

**已经核验的内容**　18 份配置里的三个文件哈希均与当前数据相同。执行时对本工作树实际读取的文件再验一遍。

| 文件 | 数量或用途 | SHA-256 |
| --- | --- | --- |
| `train.npz` | 153,600 行，X 为 237 列，U 为 4 列 | `974e26269053bc9bda664c125332b69623818b8c0b9189470275fb32d37eb1f8` |
| `validation.npz` | 9,600 行 | `62da58b5ded2cfbf79e2f00d7ac526fad18b8004a936f2fe8073cb1ed3919a18` |
| `normalization.json` | 沿用原输入输出统计及特征顺序 | `fe9c44ee80aef1cf97138536a66a4ee3a126f459f2ef963370db354ada8f19ac` |

**有一处真实的版本差异。** 18 份配置记录的训练器哈希为 `db84b54a91af9fe82acc24dbec3a77e5d4dc1585c3fba4db2a5cfbdddeeda15f`，当前归档脚本为 `faf54301167f9c8ba10c36931f53b2059c0e991dc5d7dbd41db113e733139a1c`。已检查换行差异，仍不一致。模型工厂、MLP 定义和评测源码按 LF 内容能与旧配置对上。不要声称训练器逐字复现。旧脚本的相对导入也已随归档拆开，不直接运行旧批次覆盖旧结果。

1. 核对 Windows Python、PyTorch、CUDA、GPU 内存、磁盘余量及依赖。新建支持明确数据根、输出根和续训的新入口。复用旧模型与评测源码，按旧配置核对 Adam、损失、学习率、随机种子、裁剪和保存逻辑。保存新训练器版本、与可查旧版的差异以及运行命令。
2. 读取每个旧模型的配置、权重、验证指标。先用 16、3、7 再用全部 18 档重算同一验证集的 FP32 结果。逐行核对顺序和标准化，比较旧 `offline_metrics.json`。同环境 FP32 验证 MSE 建议绝对差不超过 $10^{-6}$，超出先查评测口径。用一个新架构跑 2 个 epoch，检查非空梯度、有限损失、断点恢复与保存后读回。短跑仅作检查，正式从头训练。无法恢复原训练器时将本轮标为同配方新实现，保留基线复算。
3. 从 Ubuntu 旧发布的请求文件取同一行号，对齐教师值、同源 FP32、量化导出和板端 INT8。按模型分别算对教师的归一化 MSE、INT8 对 FP32 的差和四轴物理单位 RMSE。分清 FP32 本身误差大、量化额外损失、上板与导出不一致三种情况。没有一一对应的行就分表。旧 `final480` 只做历史对账，不用于选新模型、挑架构、调尺度或挑状态标签。
4. 冻结 train、validation 与独立路线开发样本身份。正式标签只来自现有训练集，保留原 `split_manifest.json`。禁止读取 `test.npz` 做本轮筛选。已有 45 机正式记录不进入训练或 PTQ。与主线约定共享的开发输入必须另给来源、行号、可用用途和哈希，缺少此包时可先完成通用训练。

### 2. Ubuntu 先只读核查

使用 Windows 已有 SSH 配置，核对别名再登录。可先用 `ssh -G vitis-vm` 检查本机配置，只有确认对应 Vitis 虚拟机才使用。不要猜 IP 或将凭据写进脚本。登录后在 Ubuntu 执行以下只读检查。

```bash
cd /home/cwc/dpu_work/237D_work/main18_requant_20261111
pwd
ls -ld code data release_001 release_code execution_20261115_run001 results
sha256sum release_001/freeze.json
(cd board_package_requant18_release001 && sha256sum -c SHA256SUMS.txt)
```

先看 `MAIN18_RELEASE_RUNBOOK_20261115.md`、`FINAL_REPORT_AND_WINDOWS_HANDOFF_20261115.md`、`RELU_AUDIT_FIX_20261112.md`。从 `runtime.json`、`execution_20261115_run001/environment_before.json` 和 `post_commands.json` 复原容器、编译器、板型、日志及实际命令。冻结文件应与旧交接 SHA-256 `9214c4fff3d7d1c2eeeff72e4f5238f80e1ce2f67cddba086282440362a22f8d` 对上，若不一致先查发布身份。

| 目录 | 复用什么 |
| --- | --- |
| `code/`，`data/` | `prepare.py`、`main18_ptq.py`、`common.py`、`run.sh` 及 `frozen.json`、`plan.json`、`train_partitions.npz`、`final480_rows.json`。先验证旧脚本哪些 ID、数量、路径写死 |
| `models/<model>/ptq/attempt_NNN/` | 历史量化、尺度搜索、失败和 deploy 轨迹。允许读，不在原目录续写 |
| `release_001/tooling/release_code/` | 原冻结版本的评测、编译、打包、板测工具，优先用此版本核对。根部 `release_code/` 单独记录差异 |
| `board_package_requant18_release001/` | `dpu_model_registry.json`、`models.tsv`、静态链接 runner、归一化、黄金输入与服务协议 |
| `results/release001_board480/requests.csv` 和 `results/release001_board_goldens/` | 旧 18×480 逐请求数据和 18×32 条黄金核对 |
| `/home/cwc/dpu_work/237D_work/falcon_independent_237d_dpu_pool_v1_20261016`、同级 `pool237_main18_run2`、`/home/cwc/dpu_work/axu3egb_model_compile` | 原 FP32 bundle、历史导出和 B1152 编译资料 |

Windows 新结果建议 `controller_architecture_study/results/central_model_v2_<日期>_<序号>/`。Ubuntu 新根建议 `/home/cwc/dpu_work/237D_work/route_b_models_v2_<日期>_<序号>/`，用独立挂载和独立代码副本，容器内按原工具需要映射 `/workspace/requant`。不在旧发布树运行会写文件的脚本。若 SSH 暂不通，先在 Windows 做离线核对和训练，保留需核验的项。

## 第二步　在 Windows 补六个通用网络

用同一组样本、同一教师、同一输入输出归一化和训练预算，先比较结构。以下是建议的新架构，不是已训结果。参数量按含偏置的全连接层计算，$P=(237+1)w+(L-1)(w+1)w+4(w+1)$。不凭参数量决定板上成本。

| 临时逻辑 ID | 隐藏层数 × 宽度 | 想查清什么 |
| --- | --- | --- |
| 19 | 6×768 | 和 16 同深，减少宽度有多大影响 |
| 20 | 8×768 | 窄一些、深一些是否划算 |
| 21 | 10×768 | 增加深度后的精度与量化变化 |
| 22 | 7×1024 | 补 6×1024 和 9×1024 之间的空档 |
| 23 | 8×1024 | 同宽再加一层的边际变化 |
| 24 | 12×768 | 与接近大小的宽网络对照，检查深度开销 |

先用 768 和 1024 各一份试导出，确认实际工具链能映射整网、维度与内核名称合法，不能让未发现的 CPU 回落参与板时比较。可先做试编译，再跑长训练。若结构确实无法部署，记录编译错误后只在训练前更换对应结构并冻结新列表。试编译不算正式量化。

**训练配方**　plain MLP，ReLU，输入 237，输出 4，无残差。seed 0、batch 512、Adam、初始学习率 $10^{-4}$，按 epoch 余弦降至 $10^{-5}$，weight decay $10^{-5}$，梯度范数上限 1.0。按旧配置 600 个 epoch，min/max/patience 均为 600，每轮 300 批，共 180,000 次更新。用标准化后的四维均方误差训练，以验证集最优权重导出，保留最后权重、每轮日志、梯度、耗时、代码和数据哈希。中断从本次任务自己的状态续训。若改动配方，另立实验并标明。

逐个训练，先 19 和 22。已完成且通过检查的权重可以送 Ubuntu 排队，Windows 继续训练剩余档。每档交付 `config.json`、`best_model.pt`、历史曲线、`offline_metrics.json`、实际层次、权重及归一化 SHA-256。对照至少列 16、3、7 和全部新模型，另附 18 个旧模型的完整表。架构侧 FP32 表与部署侧 INT8 表分开。

## 第三步　用同一结构训练三个偏好不同的版本

先按开发验证指标与已取得的部署成本，从六个新通用模型中固定一个可部署、精度接近最佳且耗时较低的骨架。若板卡尚未空闲，可先用验证 MSE 最小者，平手取参数少者，在训练前记录选择口径。保留其通用版作为同结构对照，不能拿不同大小网络之间的差异解释训练偏好。

- **25，转弯版。** 沿用 237 维中保留的连续参考位置，按原特征定义还原曲率或航向变化，低速和零长度段排除。用训练集高转向量的上四分位标记重点行。
- **26，偏差仍在扩大版。** 从同进度参考位置与速度构成有符号横偏 $e_y$、横向速度误差 $v_y$。仅当方向一致且 $e_y v_y>0$ 时取增长较快的样本，门槛由训练集正值组上四分位确定。核对相对速度的符号，并用镜像测试。不能只用无符号的 `position_error` 判断回正或外偏。
- **27，恢复版。** 从原始增强清单和行号识别 recovery 数据。若来源映射不足，使用明确命名的“大位置误差版”，按训练集 `position_error` 上四分位标注。不能把普通增强自动称为真实阵风。缺失的标签保留未知，不据行号猜。

保留所有样本，重点样本初始权重 2，其余为 1。对标准化输出，令每条样本的四维 MSE 为 $L_i$，每批使用

$$
L=\frac{\sum_i w_i L_i}{\sum_i w_i}.
$$

训练步数、数据、初始化种子、教师和网络与通用版相同。先在开发数据检查各组样本量、重合率、两条人工核对例子和单位。若状态无法从已知特征可靠重构，停该标签并报告，其他版本继续。阈值冻结后复用到验证集。各版本同时报告全体、目标状态和其他状态，给出与通用版的配对差。恢复样本若仅存在于训练集，另需独立开发环境重建带教师标签的恢复样本。不能用训练损失宣称恢复能力。

## 第四步　Ubuntu 量化、编译与真板验收

### 4.1 从 FP32 到正式部署图

1. 从 Windows 导出独立冻结 bundle。带权重、结构、特征顺序、原归一化、原始 237 维校验输入、FP32 标准化与物理输出、行号、清单。SSH 上传到新根，双方比 SHA-256。旧版 Caffe 的首层按旧接口从 237 补到 240，后三维为零，并核对权重列。外部输入仍是原始 237 维。核对 Windows PyTorch 与 Ubuntu Caffe 每层形状、权重顺序、激活和端到端输出，先过 FP32 一致性再归因于量化。
2. 保留 Vitis-AI 1.2.1 Caffe PTQ。复用原 TRAIN4096 的固定分区并验证来自 train、三份行号不交叠。3,072 条校准，batch 64、48 个批次。512 条搜索，最小化相对同源 FP32 的误差。另 512 条选候选，沿用对教师的归一化 MSE。三个偏好版也保持同一量化选择规则，另列分阶段损失。检查训练器、映射和评测都只标准化一次。
3. 使用 `vai_q_caffe quantize` method 0、1，各保留原始与有限尺度搜索版。按旧工具检查 FixedNeuron 隐层相邻 ±1、输出 ±1 或 ±2，输入范围、shift 合法性及完整 4096 行越界保护不松动。保存未选方案。核对增量缓存与完整前向一致，再用官方 `vai_q_caffe deploy` 产物重算，特别检查 ReLU 后的定点位置传播。越界必须记录和拒绝，不静默裁剪。
4. 先固定每档选中的文件、代码、权重、行号和哈希，生成新 `freeze.json`。再在旧 `final480` 上统一评估，仅用于跨版本对账。复用后再调参应另开版本，不能将这 480 行称作新独立测试。用旧 B1152 的实际 DCF 和目标编译器生成 Caffe ELF，保存分图与编译日志。禁止混用 VART/XModel、超网或 300 维训练的产物。

### 4.2 让板端和主线都能加载

旧端口 5239，旧 wire tag `9253dd1fc87f8d7f`，旧 getter 为输入 16、输出 0.0625。它们只能识别旧包。新包要有唯一内核名、新注册表、重新计算的 tag、实读 scale 和核对空闲后选择的新端口，不借用旧身份。原 ELF 已静态链接进 `pool237_runner`，只拷几份 ELF 到原目录不会加载新网络。

1. 用旧发布脚本的隔离副本生成新 `models.tsv`、`dpu_model_registry.json`、相关 C++ 头文件、归一化、黄金数据、ARM DNNDK/N2Cube runner、SHA 清单。检查写死的模型数、ID 索引、协议范围、ELF 符号和板端装载内存。优先在新包同时带旧 16、3、7 和新模型。若无法同时常驻，明确可共存集合，主线只能在可同时装载的档位里在线切换。
2. 取得板锁后把完整包放到自己的新目录，板端核 SHA，先逐模型运行 32 条黄金输入，核对原始量化输出、反归一化误差及真实 getter。旧模型按旧包结果核对。新模型按冻结部署图核对，容差先从旧验收程序读出并冻结。失败单列，不混入可部署集合。再运行少量 UDP 请求，确认 tag、ID、错误码、输入与输出单位。结束时停止自己的服务。
3. 正式逐请求跑固定 480 条和与主线共享的开发状态组，所有行保留拒绝与原因。输出每轴误差、教师 nMSE、FP32→INT8 损失、越界率及分阶段结果。比较在相同行、相同标准化和相同分母上完成。
4. 在非联仿时段做同模型连续、交替 A→B→A、混合模型三种计时。建议独立预热 100 条，正式每档至少 1,000 次成功调用并报告总尝试和失败，记录 P50、P95、P99、最大值、内存和切换首条额外耗时。测量期间缓冲日志，结束再写盘。DPU API、整段服务和 UDP 往返分别计时，不用网络时间当预约成本。
5. 检查主线 [ARM 构建入口](../../controller_architecture_study/airsim_command_timing/build_resource_study.ps1) 和 [链接脚本](../../controller_architecture_study/airsim_command_timing/build_ps_central_admission.sh) 的依赖。旧脚本要求正好 18 个 ELF，且使用预编译的 `local_dpu.o`。在自己的验证入口按新注册表检查实际内核集合，核对封装内是否还有固定映射，交付可重定位的内核清单、包含路径、封装重建方法、链接命令和只调用模型的最小验证程序。不能靠凑满 18 个文件规避校验。模型线不替主线修改 `ps_central_admission` 的在线策略。板测和模型包通过，不代表 PS 主程序已接入或飞行有收益。

## 交给主聊天的文件

交付根为本轮 Windows 输出中的 `handoff/`。全部路径相对交付根解析，另在消息里给用户绝对路径。最少应含下列内容。

| 文件 | 必含内容 |
| --- | --- |
| `manifest.json` | `schema=route_b_pool_v2`、包 ID、Git 提交、原始 237 维契约、四输出顺序与单位、归一化哈希、freeze 哈希、工具环境、板型、wire tag、内核共存集合、拒绝原因和文件索引 |
| `models.csv` 及 `models.tsv` | 每档逻辑 ID、包内 ID、内核名、层数宽度、训练偏好、checkpoint 与 ELF 的相对路径和 SHA-256、实际输入输出 scale、量化候选、可用状态 |
| `quality_by_phase.csv`、`requests.csv` | 原始行号、来源与用途、阶段定义、样本量、误差、拒绝、与同结构通用版及 16、3、7 的结果。另交冻结行号和训练配置 |
| `timing.csv`、`switch_cost.csv` | 运行版本、前后模型、请求数、API 和服务微秒分位数、首条额外成本、失败与上板内存 |
| `board/`、`integration/`、`golden/` | 完整部署包、ELF、registry、头文件、静态链接方式、无飞行测试入口、原始输入和预期输出、板端实际结果 |
| `README.md`、`SHA256SUMS.txt` | Windows 复训、Ubuntu 量化编译、黄金验证、成本复测及失败复查命令。清单包括 manifest 及全部交付文件，排除校验文件本身 |

按开发数据列出每种状态下更快且误差不大的候选、额外耗时能换来明确精度收益的候选、被其他档同时比下去的模型。不要删除未入围模型或人为让误差随参数量单调。若没有可用的新档位，交完整负结果与原因，主线继续使用原库。模型线更新自己的看板和工程日志，本地提交。给出交付路径、哈希、通过数、失败与剩余风险后停止，等待用户通知合并。
