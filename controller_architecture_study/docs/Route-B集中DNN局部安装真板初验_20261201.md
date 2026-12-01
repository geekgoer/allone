# 集中 DNN 局部改期与换模的真板初验

2026-12-01。用三架虚拟飞机、AXU3EGB 的真实 DPU 和独立 AirSim 短场景验证一次局部调整能否完成闭环。Zynq PS 提前保留各架飞机的执行时间，等目标机的匹配采样回来后，只改它自己的预留时段。四轮都采用同一组初始状态、直线路线、标定和 DPU 模型池。

## 一条更新怎样走完

1. **虚拟飞机取本机状态。** SimpleFlight 每次更新时捕获状态和当前已经采用的 DPU 命令编号。Zynq 取包时，同一 Windows 侧接口按冻结路线生成参考和原始 237 维输入。一个包带齐飞机名、输入、采样时间和当前命令编号。每架的计算借用 Windows CPU，现阶段没有实机伴随计算机。
2. **PS 先排好原计划和一个备选。** 三架轮流得到自己的时段。平常用模型 5，每架名义更新周期 180 ms。第二次 Drone1 更新完成后，PS 在第三次预留开始前取一个匹配的新数据包。若版本、保持上限和提交截止均满足，就把第三次发布提前 16 ms，改用模型 11。下一次发布接回原预留。此版本的备选是事先设定的一次调整，便于核对安装和执行。
3. **DPU 产生新命令。** PS 选定机型和模型、等正确的采样，再在真板执行 DNN。输出经原标定转换为角速度和油门。AirSim 只采用这四个值，按本来底层飞控的方式转换成电机动作。若命令已经过期或前一条命令编号不匹配，接收端拒绝。
4. **按实际采用结算。** 读取飞控第一次使用该编号的时间，并用跨机时钟区间换算。每条记录有发布、输入就绪、DPU 调用结束和飞控采用上界。预留内送达并取得证据，才计为通过。

板端使用旧版独立模型 INT8 release001，wire tag 为 `9253dd1fc87f8d7f`。模型 5 是 2×128，模型 11 是 4×1024。实验只用两档，未对这两档作闭环控制质量排名。准备、推理、后续交付的静态预算分别为 12、5、12 ms。它们服务于这次小规模接线试验，实时执行期间仍检查实际时刻。对超出预留的情况，原型结束本次运行。

## 四次实际短测

| 试次 | Drone1 第三次发布相对上次 | 实际派发模型 | 飞控按时采用 | 提交完成距新发布 |
| --- | ---: | ---: | ---: | ---: |
| 固定 1 | 180 ms | 5 | 12/12 | — |
| 动态 1 | 164 ms | 11 | 12/12 | 14.250 ms |
| 动态 2 | 164 ms | 11 | 12/12 | 14.526 ms |
| 固定 2 | 180 ms | 5 | 12/12 | — |

两个动态试次中，从 PS 开始取用于决策的匹配数据到开始复核耗时 1.686 和 1.411 ms。收到数据后，已经备好的方案从检查到写入均约 0.48 µs。这个数只覆盖现有单线程原型的几次检查和赋值。目标两次模型 11 的实际 DPU 调用分别为 1.325 和 1.327 ms。全组 48 条记录从发布到输入就绪为 3.64～6.92 ms，到实际采用的保守上界为 5.50～10.81 ms。

两架邻机的发布时间、预留边界和模型四轮相同。两架的 32 条命令全部按时采用，最紧的一次取得采用凭据时，距它自己的预留结束还有 22.569 ms。四轮结束后各验证一次过期命令、错误前序编号，八次均被 AirSim 拒绝。

## 试飞时发现的三个接线问题

- Windows 管道默认发出 CRLF，Linux 板端会把启动行读成带 CR 的字符串。驱动已明确发送 LF。旧输出在 `pilot/01_fixed.log`。
- 初始测试的高度多项式少一个系数。AirSim 的冻结路线解析拒绝了它。已修正生成器，并把修改后的参数另存到 `specs_validated/`。旧输出在 `pilot_lf/01_fixed.log`。
- AirSim 原有外部命令看门狗是 60 ms。第一组可运行的固定、动态试次各完成三条真实推理，之后原指令已因超时被替换，下一轮等不到匹配版本。独立 Blocks 副本把这次试验的看门狗设为 250 ms，配合 PS 的 240 ms 保持上限和 180 ms 周期。在复位、切换 API 控制状态和解锁时恢复原设置。开始计时前，AirSim 仅负责试验准备和起飞，计时段的所有新航迹控制命令由真板 DNN 生成。诊断试次在 `pilot_validated/`。

这轮验证覆盖一处单机 (T,c) 切换以及邻机预留能够兑现。场景有意留出余量，后续才在拥挤时间窗里检查更短周期的成本、状态驱动的选模和 (sigma) 重排。这里的飞行是接线短测，没有比较过门或大模型的滞后控制收益。

## 复跑位置

- Windows 侧用[生成器](../airsim_command_timing/prepare_feature_blocks.py)从兼容 Blocks 构建独立副本，端口 41593，直连地址 192.168.77.1。使用十二机配置，试验只启用 Drone1、Drone2、Drone3。
- PS 用[构建脚本](../airsim_command_timing/build_ps_central_admission.sh)和原交叉编译依赖构建。板端已校验的本轮目录为 `/home/root/tcs_local_admission_20261201_002`，程序 SHA-256 为 `eb91e4bd44779a9b310fadebef440bd7c28e16ffcbbcdda262b541d40d6ec12c`。
- [试验驱动](../airsim_command_timing/run_central_admission.py)可以用 `--specs-only --output <目录>` 生成参数。上传到本轮板端目录再启动独立 Blocks。从工程根目录用带 AirSim 的 Python 复跑。下列输出目录需是新目录。

```powershell
$py = 'F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe'
$boardRun = '/home/root/tcs_local_admission_20261201_002'
$out = "controller_architecture_study/results/central_partial_offload_20261201_002/repeat_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
& $py -m controller_architecture_study.airsim_command_timing.run_central_admission `
    --remote-dir "$boardRun/specs_validated" --binary "$boardRun/ps_central_admission" --output $out
```

本轮逐条时间戳保存在 `controller_architecture_study/results/central_partial_offload_20261201_002/hold_crossed/`。
