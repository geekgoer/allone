param([Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$out=(Resolve-Path -LiteralPath $Output).Path
$rt="$out/runtime"
if(Test-Path -LiteralPath "$rt/arm_resources/ps_central_admission"){throw 'Keep the existing build. Use a new output for a different binary.'}
$bridge=@('-o','BatchMode=yes','-o','BindAddress=192.168.77.1','-o','HostName=192.168.77.3','-o','HostKeyAlias=192.168.125.185')
$hostDir=(ssh @bridge -o ConnectTimeout=6 vitis-vm 'mktemp -d /tmp/route_b_hetero_XXXXXX').Trim()
if($LASTEXITCODE -or $hostDir -notmatch '^/tmp/route_b_hetero_[A-Za-z0-9]+$'){throw 'Vitis directory unavailable'}
$hostDir | Set-Content -LiteralPath "$rt/build_host_path.txt" -Encoding ascii
$files=@(Get-ChildItem -LiteralPath $PSScriptRoot -File | Where-Object Extension -in '.cpp','.hpp','.sh' | ForEach-Object Name)
tar -cf "$rt/build_source.tar" -C $PSScriptRoot @files seven_segment
if($LASTEXITCODE){throw 'Could not archive sources'}
scp @bridge "$rt/build_source.tar" "vitis-vm:$hostDir/"
if($LASTEXITCODE){throw 'Could not upload sources'}
$build=@'
set -eu
pack=/home/cwc/dpu_work/237D_work/medium6_board_20261216_001/handoff
sdk=/home/cwc/dpu_work/axu3egb_sdk/environment-setup-aarch64-xilinx-linux
libs=/home/cwc/dpu_work/axu3egb_dpu/build/tmp/sysroots-components/aarch64/falcon-dnndk/usr/lib
rpc=/home/cwc/dpu_work/windows_framework/route_b_ps_handoff_20261116/third_party_reference/AirSim/external/rpclib/rpclib-2.3.0/include
runtime=/tmp/tcs_elastic_native_HyYyrS/ps_runtime
tar -xf build_source.tar
export LD_LIBRARY_PATH=""
export DNNDK_HEADERS=/home/cwc/dpu_work/vitis_ai_dnndk_axu3egb/n2cube/include
export FALCON_SEVEN_SEGMENTS=/home/cwc/dpu_work/237D_work/central_45_seven_segment_20261216_001_segmentation/compile_06
export FALCON_RESOURCE_PIPELINE=1 FALCON_SEVEN_MODEL_INTEGRATION="$pack/integration"
bash build_ps_central_admission.sh "$sdk" "$libs" "$pack/board" "$rpc" "$runtime" build_final
source "$sdk"
for test in hetero_window fleet24_calendar; do
    $CXX -O2 -std=c++14 -Wall -Wextra -pthread "${test}_test.cpp" -o "build_final/${test}_arm"
done
cd build_final
sha256sum *_arm >> SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
'@
[IO.File]::WriteAllText("$rt/vitis_build.sh",$build.Replace("`r`n","`n")+"`n",[Text.Encoding]::ASCII)
scp @bridge "$rt/vitis_build.sh" "vitis-vm:$hostDir/"
if($LASTEXITCODE){throw 'Could not upload build script'}
ssh @bridge vitis-vm "cd $hostDir && bash ./vitis_build.sh 2>&1" | Tee-Object -FilePath "$rt/build.log"
if($LASTEXITCODE){throw 'Vitis build failed'}
New-Item -ItemType Directory -Path "$rt/arm_resources" -Force | Out-Null
scp @bridge -r "vitis-vm:$hostDir/build_final/." "$rt/arm_resources/"
if($LASTEXITCODE){throw 'Could not collect ARM build'}
